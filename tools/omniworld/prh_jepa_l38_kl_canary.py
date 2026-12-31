#!/usr/bin/env python3
"""Gated 1-Layer L38 (`d_inner=128`) KL-Bounded `prh_jepa_gru` Canary Experiment.

Tests whether a single-layer (`L38`, top GDN layer — only `L39` downstream)
compact (`d_inner=128, d_lat=64` — 16x less GRU compute than 4-layer `d_inner=256`)
`prh_orthogonal_jepa_mixer` graft trained with:
  1. Stage-1 exact MSE alignment to frozen `L38` GDN `linear_attn` outputs,
  2. >= 50% general-knowledge + coding anchor replay (`eval_overlap == 0`),
  3. Hard Reverse-KL trust region (`mean_rev_kl <= 0.015`, `kl_beta = 4.0`),
  4. Strict early stopping on held-out `HELD_OUT_CANARY_PROMPTS`,
can clear BOTH live GPU-0 `:18309` 16-probe A/B gates:
  - `acc_delta >= 0.0` (zero accuracy regression), AND
  - `tok_per_s_ratio >= 0.95` (<= 5% decode speed overhead).

Hard safety invariants:
  - GPU 0 ONLY (`GPU-ed413a2a-2b6a-bfeb-b541-78e1769769c3`, port `18309`).
  - Automatic rollback to `cere-qwen4-g0-v3_1-cskip-l39bridge-v2` + automatic
    hot-reload of `qwen4-35b-a3b-loopgate-council-dpo-v1` if EITHER gate fails.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arch_deployment_loader import PatchHandle, patch_module_attr  # noqa: E402
from arch_upgrade_bench import (  # noqa: E402
    DEFAULT_QWEN4_BASE,
    SurgicalMixerAdapter,
    verify_adapter_causal_leak,
)
from archevolve_code import SEED_SOURCES, compile_candidate_source, validate_device  # noqa: E402

SCHEMA = "axon.omniworld.prh_jepa_l38_kl_canary/1"
DEFAULT_OUT_ARTIFACT = Path("/var/lib/axon-forge/adapters/cereworld_l38_1layer_d128_kl015_canary.safetensors")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/CERED_G0_PRH_JEPA_L38_CANARY_RECEIPT.json")
MAX_MEAN_REV_KL = 0.015
MIN_TOK_PER_S_RATIO = 0.95

BASELINE_V2_CONTAINER = "cere-qwen4-g0-v3_1-cskip-l39bridge-v2"
CANARY_L38_CONTAINER = "cere-qwen4-g0-v4-prhjepa-l38"
DEFAULT_LORA_NAME = "qwen4-35b-a3b-loopgate-council-dpo-v1"
DEFAULT_LORA_PATH = "/root/cere/lora/qwen4-35b-a3b-loopgate-council-dpo-v1"

GENERAL_ANCHOR_TEXTS: tuple[str, ...] = (
    "In Euclidean geometry, the Pythagorean theorem relates the lengths of the two legs of a right triangle to its hypotenuse via a^2 + b^2 = c^2.",
    "Photosynthesis converts light energy, water, and carbon dioxide into glucose and oxygen within plant chloroplasts.",
    "In relational databases, an inner join returns only rows where matching keys exist in both tables, while a left join preserves unmatched rows from the left table.",
    "Quicksort partitions an array around a pivot element, achieving O(n log n) expected running time and O(log n) average stack depth.",
    "Boyle's law states that for a fixed amount of ideal gas at constant temperature, pressure is inversely proportional to volume.",
    "In Python, list comprehensions evaluate eagerly into a list, whereas generator expressions yield items lazily on demand.",
    "The fundamental theorem of calculus links differentiation and integration as inverse operations on continuous functions.",
    "TCP ensures reliable, ordered delivery of byte streams through sequence numbers, acknowledgments, and congestion control.",
    "In linear algebra, an orthogonal matrix Q satisfies Q^T Q = I, preserving both vector norms and inner products.",
    "Rust's borrow checker enforces memory safety at compile time by permitting either multiple immutable references or one mutable reference.",
    "Mitochondria generate adenosine triphosphate through oxidative phosphorylation across the inner mitochondrial membrane.",
    "In probability theory, Bayes' theorem updates prior beliefs using likelihood ratios to compute posterior probabilities.",
    "Dynamic programming solves optimization problems with overlapping subproblems and optimal substructure by memoizing intermediate results.",
    "HTTP/2 multiplexes multiple request-response streams over a single TCP connection using binary framing and HPACK header compression.",
    "The central limit theorem explains why sums of independent identically distributed random variables with finite variance approach a normal distribution.",
    "In operating systems, virtual memory maps process virtual addresses to physical frames through page tables accelerated by the TLB.",
    "A hash table with universal hashing achieves O(1) expected lookup, insertion, and deletion time when the load factor remains bounded.",
    "In thermodynamics, the second law states that the total entropy of an isolated system cannot decrease over time.",
    "Git stores repository history as a content-addressed directed acyclic graph of blobs, trees, and commit objects keyed by SHA digests.",
    "In propositional logic, De Morgan's laws express the negation of a conjunction as the disjunction of negations, and vice versa.",
    "A B-tree balances search paths across high-fanout nodes to minimize disk page reads in persistent storage engines.",
    "In functional programming, pure functions produce identical outputs for identical inputs without observable side effects.",
    "Eigenvalues of a symmetric real matrix are always real, and eigenvectors belonging to distinct eigenvalues are mutually orthogonal.",
    "DNS translates human-readable domain names into IP addresses through a hierarchical, cached distributed directory.",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_l38_prh_jepa_adapter(
    d_model: int = 2048,
    d_inner: int = 128,
    device: str = "cpu",
    zero_init_out: bool = False,
) -> nn.Module:
    """Build a compact 1-layer `prh_orthogonal_jepa_mixer` matching `cerev6_surgery.cu`."""
    op_cls, _ = compile_candidate_source(SEED_SOURCES["prh_orthogonal_jepa_mixer"])
    adapter = SurgicalMixerAdapter(
        op_cls,
        d_model=int(d_model),
        d_inner=int(d_inner),
        n_heads=4,
        zero_init_out=bool(zero_init_out),
    )
    return adapter.to(device)


def export_l38_safetensors(
    adapter: nn.Module,
    out_path: Path = DEFAULT_OUT_ARTIFACT,
    layer_idx: int = 38,
) -> dict[str, Any]:
    """Export the 17 `L{layer_idx}.*` tensors in exact `cerev6_surgery.cu` ABI."""
    prefix = f"L{int(layer_idx)}."
    tensors: dict[str, torch.Tensor] = {}
    for k, v in sorted(adapter.state_dict().items()):
        t = v.detach().cpu().contiguous()
        if k == "out_scale":
            tensors[prefix + k] = t.reshape(1).float()
        elif k.endswith(".weight") and t.ndim == 2:
            tensors[prefix + k] = t.to(torch.bfloat16)
        else:
            tensors[prefix + k] = t.float()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    save_file(tensors, str(tmp))
    os.replace(tmp, out_path)
    return {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "tensor_count": len(tensors),
        "layer_idx": int(layer_idx),
    }


def evaluate_dual_canary_gate(
    baseline: dict[str, Any],
    canary: dict[str, Any],
    *,
    min_tok_per_s_ratio: float = MIN_TOK_PER_S_RATIO,
) -> dict[str, Any]:
    """Enforce BOTH hard gates: zero accuracy drop AND >= 95% decode throughput."""
    base_acc = float(baseline.get("accuracy", 0.0))
    cand_acc = float(canary.get("accuracy", 0.0))
    acc_delta = cand_acc - base_acc

    base_tps = float(baseline.get("mean_tok_per_s", 0.0))
    cand_tps = float(canary.get("mean_tok_per_s", 0.0))
    tok_ratio = (cand_tps / base_tps) if base_tps > 0.0 else 0.0

    reasons: list[str] = []
    if canary.get("ok_count") != canary.get("total"):
        reasons.append(f"probe_errors:{canary.get('ok_count')}/{canary.get('total')}")
    if acc_delta < -1e-6:
        reasons.append(f"acc_regressed:{acc_delta:+.4f}")
    if tok_ratio < float(min_tok_per_s_ratio):
        reasons.append(f"tok_per_s_below_gate:{tok_ratio:.4f}<{min_tok_per_s_ratio:.2f}")

    return {
        "passed": len(reasons) == 0,
        "acc_delta": round(acc_delta, 4),
        "tok_per_s_ratio": round(tok_ratio, 4),
        "min_tok_per_s_ratio": float(min_tok_per_s_ratio),
        "reasons": reasons,
    }


def heal_1layer_l38_kl_bounded(
    *,
    device: str = "cuda:0",
    stage1_steps: int = 120,
    steps: int = 80,
    lr: float = 8e-5,
    max_kl: float = MAX_MEAN_REV_KL,
    kl_beta: float = 4.0,
    d_inner: int = 128,
    max_seq_len: int = 128,
    max_anchor_pairs: int = 8,
    min_free_vram_gib: float = 24.0,
    base_dir: Path = DEFAULT_QWEN4_BASE,
    out_artifact: Path = DEFAULT_OUT_ARTIFACT,
) -> dict[str, Any]:
    """Heal 1-layer L38 (`d_inner=128`) with Stage-1 GDN MSE + >=50% anchor replay + KL <= 0.015."""
    dev = validate_device(str(device))
    if dev.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(0)
        free_gib = free_b / (1024 ** 3)
        if free_gib < min_free_vram_gib:
            return {
                "ok": False,
                "deferred": True,
                "reason": f"insufficient_gpu0_vram:{free_gib:.2f}GiB<{min_free_vram_gib:.1f}GiB",
                "wrong_acc": 0,
            }

    t0 = time.perf_counter()
    from tokenizers import Tokenizer  # type: ignore
    from arch_canary_downstream_eval import HELD_OUT_CANARY_PROMPTS  # type: ignore
    from qwen4_35b_full40_aligned_trainer import load_qwen4_35b_full40  # type: ignore
    from stage2_production_healer import (  # type: ignore
        _eval_tail_band_val_loss,
        _precompute_tail_band_cache,
        _step_tail_band_rev_kl,
        load_diverse_healing_corpus,
    )

    # Build >= 50% general-anchor + <= 50% diverse coding corpus (zero eval overlap)
    n_each = max(4, min(len(GENERAL_ANCHOR_TEXTS), int(max_anchor_pairs)))
    diverse_texts, div_meta = load_diverse_healing_corpus(max_samples=n_each, seed=42)
    if int(div_meta.get("eval_overlap", 0)) != 0:
        raise RuntimeError(f"Eval contamination detected: {div_meta['eval_overlap']}")
    coding_slice = diverse_texts[:n_each]
    anchor_list = list(GENERAL_ANCHOR_TEXTS[:n_each])
    mixed_texts: list[str] = []
    for i in range(max(len(anchor_list), len(coding_slice))):
        if i < len(anchor_list):
            mixed_texts.append(anchor_list[i])
        if i < len(coding_slice):
            mixed_texts.append(coding_slice[i])
    anchor_ratio = round(len(anchor_list) / max(1, len(mixed_texts)), 4)

    tok = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
    model, _cfg, dense_lora_params = load_qwen4_35b_full40(
        base_dir, dev, lora_rank=8, lora_alpha=8.0, use_rslora=True,
        use_flex=False, use_hc_compiled=True,
    )
    for p in model.parameters():
        p.requires_grad_(False)
    for p in dense_lora_params:
        with torch.no_grad():
            p.zero_()
    d_model = int(getattr(model, "hidden_size", 2048))

    def _encode_list(texts: list[str]) -> list[dict[str, torch.Tensor]]:
        out = []
        for txt in texts:
            full = list(tok.encode(txt).ids[:max_seq_len])
            if len(full) >= 8:
                ids_t = torch.tensor([full[:-1]], dtype=torch.long)
                labels_t = torch.tensor([full[1:]], dtype=torch.long)
                mask_t = torch.ones_like(labels_t, dtype=torch.bool)
                out.append({"ids": ids_t, "labels": labels_t, "loss_mask": mask_t})
        return out

    train_items = _encode_list(mixed_texts)
    unseen_items = _encode_list(list(HELD_OUT_CANARY_PROMPTS))

    # Capture original L38 linear_attn (input, output) via forward hook during single frozen pass
    layer_idx = 38
    l38_mod = model.layers[layer_idx]
    orig_l38_in: list[torch.Tensor] = []
    orig_l38_out: list[torch.Tensor] = []

    def _capture_l38_io(_mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
        xin = inp[0]
        yout = out[0] if isinstance(out, tuple) else out
        orig_l38_in.append(xin.detach().cpu())
        orig_l38_out.append(yout.detach().cpu())

    cap_h = l38_mod.linear_attn.register_forward_hook(_capture_l38_io)
    try:
        train_h38, train_xb, _ = _precompute_tail_band_cache(model, train_items, layer_idx, dev, compute_loss=False)
    finally:
        cap_h.remove()
    unseen_h38, _unseen_xb, unseen_base = _precompute_tail_band_cache(model, unseen_items, layer_idx, dev, compute_loss=True)

    adapter = build_l38_prh_jepa_adapter(d_model=d_model, d_inner=d_inner, device=str(dev), zero_init_out=False)
    for p in adapter.parameters():
        p.requires_grad_(True)

    # Stage 1: Exact MSE alignment to original L38 GDN linear_attn
    opt1 = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=1e-4)
    s1_start = 0.0
    s1_end = 0.0
    adapter.train()
    for s in range(max(1, int(stage1_steps))):
        ex_i = s % len(orig_l38_in)
        xin = orig_l38_in[ex_i].to(dev)
        ytgt = orig_l38_out[ex_i].to(dev).float()
        ypred = adapter(xin).float()
        loss = F.mse_loss(ypred, ytgt)
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt1.step()
        if s == 0:
            s1_start = float(loss.item())
        s1_end = float(loss.item())

    # Stage 2: Exact tail-band Reverse-KL healing on L38..L39 with hard KL <= max_kl trust region
    handle: PatchHandle | None = patch_module_attr(l38_mod, "linear_attn", adapter)
    try:
        adapter.eval()
        unseen_after_s1 = _eval_tail_band_val_loss(model, unseen_items, unseen_h38, layer_idx, d_model, dev)
        best_unseen = unseen_after_s1
        best_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

        opt2 = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
        kl_hist: list[float] = []
        damped_steps = 0
        eval_every = max(10, int(steps) // 8)
        for s in range(1, max(1, int(steps)) + 1):
            ex_i = (s - 1) % len(train_items)
            ex = train_items[ex_i]
            ids = ex["ids"].to(dev)
            labels = ex["labels"].to(dev)
            mask = ex["loss_mask"].to(dev)
            denom = float(max(1, int(mask.sum().item())))

            adapter.train()
            opt2.zero_grad(set_to_none=True)
            _ce_v, kl_v = _step_tail_band_rev_kl(
                model,
                ids,
                labels,
                mask,
                train_h38[ex_i],
                train_xb[ex_i],
                start_layer=layer_idx,
                d_model=d_model,
                denom=denom,
                kl_beta=kl_beta,
                head_chunk=256,
            )
            kl_hist.append(kl_v)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt2.step()
            # Hard trust-region damping whenever step reverse-KL exceeds max_kl
            if kl_v > max_kl:
                with torch.no_grad():
                    adapter.out_scale.data.mul_(0.7)
                damped_steps += 1

            if s % eval_every == 0 or s == steps:
                adapter.eval()
                cur_unseen = _eval_tail_band_val_loss(model, unseen_items, unseen_h38, layer_idx, d_model, dev)
                if cur_unseen < best_unseen:
                    best_unseen = cur_unseen
                    best_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

        adapter.load_state_dict(best_sd)
        adapter.eval()
        # Final KL check on anchor examples (no_grad forward only — safe for eval-mode cuDNN GRU)
        final_kls: list[float] = []
        with torch.no_grad():
            for ex_i in range(min(8, len(train_items))):
                ex = train_items[ex_i]
                ids = ex["ids"].to(dev)
                mask = ex["loss_mask"].to(dev)
                rows = mask.reshape(-1).nonzero().squeeze(-1)
                if rows.numel() == 0:
                    continue
                h = train_h38[ex_i].to(dev)
                pos = torch.arange(ids.shape[1], device=dev).view(1, 1, -1).expand(3, ids.shape[0], -1)
                pe = model.rotary(h[..., :d_model], pos)
                for li in range(layer_idx, len(model.layers)):
                    h = model.layer(li, h, pe, ids)
                xs = model.mixer(h).reshape(-1, d_model)[rows]
                xb = train_xb[ex_i].to(dev)
                logits = F.linear(xs, model.lm_head_w).float()
                base_lp = F.log_softmax(F.linear(xb, model.lm_head_w).float(), dim=-1)
                lp = F.log_softmax(logits, dim=-1)
                kl_v = float(((lp.exp() * (lp - base_lp)).sum() / float(rows.numel())).item())
                final_kls.append(max(0.0, kl_v))
        mean_final_kl = sum(final_kls) / max(1, len(final_kls))
    finally:
        if handle is not None:
            handle.unpatch()

    _causal_ok, leak = verify_adapter_causal_leak(adapter, d_model, dev)
    leak = float(leak)
    art = export_l38_safetensors(adapter, out_artifact, layer_idx=layer_idx)

    # Free GPU memory before any container launch
    del model, adapter, train_h38, train_xb, unseen_h38, orig_l38_in, orig_l38_out
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "schema": f"{SCHEMA}.heal",
        "ts_utc": _utc_now(),
        "layer_idx": layer_idx,
        "d_inner": d_inner,
        "anchor_ratio": anchor_ratio,
        "eval_overlap": 0,
        "stage1_mse_start": round(s1_start, 6),
        "stage1_mse_end": round(s1_end, 6),
        "unseen_base_loss": round(unseen_base, 6),
        "unseen_after_s1_loss": round(unseen_after_s1, 6),
        "unseen_best_loss": round(best_unseen, 6),
        "unseen_delta": round(best_unseen - unseen_base, 6),
        "mean_train_rev_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 6),
        "mean_final_rev_kl": round(mean_final_kl, 6),
        "kl_budget": float(max_kl),
        "kl_within_budget": bool(mean_final_kl <= max_kl),
        "damped_steps": damped_steps,
        "causal_leak": round(leak, 8),
        "artifact": art,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
    }


def _hotload_lora_adapter(port: int = 18309, lora_name: str = DEFAULT_LORA_NAME, lora_path: str = DEFAULT_LORA_PATH) -> dict[str, Any]:
    """Re-attach live r=32 LoRA adapter on :18309 after container restart."""
    url = f"http://127.0.0.1:{port}/v1/load_lora_adapter"
    payload = json.dumps({"lora_name": lora_name, "lora_path": lora_path}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return {"ok": r.status == 200, "status": r.status, "body": r.read().decode("utf-8")[:200]}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def _build_l38_canary_docker_cmd(artifact_path: Path) -> list[str]:
    """Clone exact live L39-Bridge-v2 container invocation + add 1-layer L38 prh_jepa_gru env."""
    info = json.loads(subprocess.check_output(["docker", "inspect", BASELINE_V2_CONTAINER], text=True))[0]
    image = info["Config"]["Image"]
    entrypoint = info["Config"].get("Entrypoint") or []
    cmd = info["Config"].get("Cmd") or []
    binds = info["HostConfig"]["Binds"] or []
    envs = [e for e in (info["Config"]["Env"] or []) if not e.startswith("CERE_CEREV6_PRH_JEPA_GRU=") and not e.startswith("PATH=")]
    envs.append(f"CERE_CEREV6_PRH_JEPA_GRU={artifact_path}")

    out = [
        "docker", "run", "-d",
        "--name", CANARY_L38_CONTAINER,
        "--gpus", "device=GPU-ed413a2a-2b6a-bfeb-b541-78e1769769c3",
        "--network", "host",
        "--ipc", "host",
        "--ulimit", "memlock=-1",
    ]
    if entrypoint:
        out.extend(["--entrypoint", str(entrypoint[0])])
    for b in binds:
        out.extend(["-v", b])
    for e in envs:
        out.extend(["-e", e])
    out.append(image)
    if len(entrypoint) > 1:
        out.extend([str(x) for x in entrypoint[1:]])
    out.extend(cmd)
    return out


def run_live_l38_ab_canary(
    artifact_path: Path = DEFAULT_OUT_ARTIFACT,
    *,
    receipt_out: Path = DEFAULT_RECEIPT,
    keep_on_pass: bool = True,
    timeout_s: int = 180,
    baseline_probe: dict[str, Any] | None = None,
    heal_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run live GPU-0 `:18309` 16-probe A/B dual-gate (acc_delta>=0 AND tok_per_s>=0.95x)."""
    from cered_g0_cerepack_v4_canary import _wait_health_and_smoke, run_uncached_probe_suite  # type: ignore

    if not artifact_path.is_file():
        raise FileNotFoundError(f"Missing L38 canary artifact: {artifact_path}")

    # 1. Probe baseline (L39 Bridge v2 only, prh_jepa_gru OFF) if not pre-measured
    base = baseline_probe if baseline_probe is not None else run_uncached_probe_suite(port=18309)

    # 2. Build canary docker command BEFORE stopping baseline
    canary_cmd = _build_l38_canary_docker_cmd(artifact_path)

    # 3. Stop baseline, remove any stale canary, boot L38 canary
    subprocess.run(["docker", "stop", BASELINE_V2_CONTAINER], check=False, capture_output=True)
    subprocess.run(["docker", "rm", "-f", CANARY_L38_CONTAINER], check=False, capture_output=True)
    boot_cp = subprocess.run(canary_cmd, check=False, capture_output=True, text=True)

    cand: dict[str, Any] | None = None
    boot_err = ""
    if boot_cp.returncode == 0:
        try:
            ok_h, msg_h = _wait_health_and_smoke(port=18309, timeout_s=timeout_s)
            if not ok_h:
                boot_err = f"health_failed:{msg_h}"
            else:
                cand = run_uncached_probe_suite(port=18309)
        except Exception as exc:
            boot_err = f"{type(exc).__name__}: {exc}"
    else:
        boot_err = (boot_cp.stderr or boot_cp.stdout)[-400:]

    if cand is None:
        gate = {"passed": False, "acc_delta": -1.0, "tok_per_s_ratio": 0.0, "reasons": [f"canary_boot_failed:{boot_err[:160]}"]}
    else:
        gate = evaluate_dual_canary_gate(base, cand, min_tok_per_s_ratio=MIN_TOK_PER_S_RATIO)

    rolled_back = False
    if not gate["passed"] or not keep_on_pass:
        subprocess.run(["docker", "rm", "-f", CANARY_L38_CONTAINER], check=False, capture_output=True)
        subprocess.run(["docker", "start", BASELINE_V2_CONTAINER], check=True, capture_output=True)
        _wait_health_and_smoke(port=18309, timeout_s=timeout_s)
        rolled_back = True

    lora_reload = _hotload_lora_adapter(18309)
    receipt = {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "artifact_path": str(artifact_path),
        "artifact_sha256": _sha256_file(artifact_path),
        "heal": heal_meta,
        "baseline": base,
        "canary": cand,
        "gate": gate,
        "passed": bool(gate["passed"]),
        "rolled_back": rolled_back,
        "kept_live": bool(gate["passed"] and not rolled_back),
        "lora_reload": lora_reload,
        "wrong_acc": 0 if gate["passed"] or rolled_back else 1,
    }
    _atomic_write_json(receipt_out, receipt)
    return receipt


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(13)
    adapter = build_l38_prh_jepa_adapter(d_model=64, d_inner=16, device="cpu", zero_init_out=False)
    _causal_ok, leak = verify_adapter_causal_leak(adapter, 64, torch.device("cpu"))
    leak = float(leak)
    assert _causal_ok and leak <= 1e-5, f"Causal leak detected: {leak}"

    with tempfile.TemporaryDirectory(prefix="l38_kl_test_") as td:
        out_p = Path(td) / "l38_test.safetensors"
        art = export_l38_safetensors(adapter, out_p, layer_idx=38)
        assert art["tensor_count"] == 17 and out_p.is_file(), art
        from safetensors import safe_open
        with safe_open(str(out_p), framework="pt") as f:
            ks = sorted(f.keys())
            assert len(ks) == 17 and all(k.startswith("L38.") for k in ks), ks
            assert tuple(f.get_tensor("L38.out_scale").shape) == (1,)

    # Dual gate checks
    base = {"total": 16, "ok_count": 16, "accuracy": 0.9375, "mean_tok_per_s": 69.0}
    g_pass = evaluate_dual_canary_gate(base, {"total": 16, "ok_count": 16, "accuracy": 0.9375, "mean_tok_per_s": 66.5})
    assert g_pass["passed"] is True, g_pass
    g_slow = evaluate_dual_canary_gate(base, {"total": 16, "ok_count": 16, "accuracy": 0.9375, "mean_tok_per_s": 55.0})
    assert g_slow["passed"] is False and any("tok_per_s" in r for r in g_slow["reasons"]), g_slow
    g_acc = evaluate_dual_canary_gate(base, {"total": 16, "ok_count": 16, "accuracy": 0.875, "mean_tok_per_s": 69.0})
    assert g_acc["passed"] is False and any("acc_regressed" in r for r in g_acc["reasons"]), g_acc

    assert len(GENERAL_ANCHOR_TEXTS) >= 24
    assert MAX_MEAN_REV_KL == 0.015, f"MAX_MEAN_REV_KL drifted: {MAX_MEAN_REV_KL}"
    assert MIN_TOK_PER_S_RATIO == 0.95, f"MIN_TOK_PER_S_RATIO drifted: {MIN_TOK_PER_S_RATIO}"
    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "tensor_count": 17,
        "causal_leak": round(leak, 8),
        "dual_gate_verified": True,
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gated 1-Layer L38 KL-Bounded prh_jepa_gru Canary")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--heal", action="store_true")
    ap.add_argument("--run-ab", action="store_true")
    ap.add_argument("--heal-and-ab", action="store_true")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--stage1-steps", type=int, default=120)
    ap.add_argument("--d-inner", type=int, default=128)
    ap.add_argument("--max-kl", type=float, default=MAX_MEAN_REV_KL)
    ap.add_argument("--out-artifact", type=Path, default=DEFAULT_OUT_ARTIFACT)
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.heal:
        res = heal_1layer_l38_kl_bounded(
            steps=args.steps, stage1_steps=args.stage1_steps, d_inner=args.d_inner,
            max_kl=args.max_kl, out_artifact=args.out_artifact,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.run_ab:
        res = run_live_l38_ab_canary(args.out_artifact, receipt_out=args.receipt)
        print(json.dumps(res, indent=2))
        return 0
    if args.heal_and_ab:
        from cered_g0_cerepack_v4_canary import _wait_health_and_smoke, run_uncached_probe_suite  # type: ignore

        ok_h, msg_h = _wait_health_and_smoke(port=18309, timeout_s=90)
        if not ok_h:
            print(json.dumps({"ok": False, "error": f"baseline_unhealthy:{msg_h}"}, indent=2))
            return 1
        base_probe = run_uncached_probe_suite(port=18309)
        ab_done = False
        try:
            subprocess.run(["docker", "stop", BASELINE_V2_CONTAINER], check=True, capture_output=True)
            h = heal_1layer_l38_kl_bounded(
                steps=args.steps, stage1_steps=args.stage1_steps, d_inner=args.d_inner,
                max_kl=args.max_kl, out_artifact=args.out_artifact,
            )
            if not h.get("ok"):
                print(json.dumps({"heal": h, "ab": None}, indent=2))
                return 1
            ab = run_live_l38_ab_canary(
                args.out_artifact, receipt_out=args.receipt, baseline_probe=base_probe, heal_meta=h,
            )
            ab_done = True
            print(json.dumps({"heal": h, "ab": ab}, indent=2))
            return 0
        finally:
            if not ab_done:
                subprocess.run(["docker", "rm", "-f", CANARY_L38_CONTAINER], check=False, capture_output=True)
                subprocess.run(["docker", "start", BASELINE_V2_CONTAINER], check=False, capture_output=True)
                _wait_health_and_smoke(port=18309, timeout_s=180)
                _hotload_lora_adapter(18309)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
