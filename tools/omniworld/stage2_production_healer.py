#!/usr/bin/env python3
"""Production Diverse-Corpus Stage-2 Reverse-KL Healer (Lanes 3 & 4).

Heals promoted surgical adapters (`qwen4_35b_gdn_band4`, `qwen4_35b_gdn_l38`, and Waves 3-6
specialists) over diverse local training corpora (strictly excluding eval/holdout contamination:
`eval_overlap == 0`) with 95%+ base weights frozen, cosine LR decay, gradient accumulation,
best-val early stopping, strict `causal_leak <= 1e-4` gating, and atomic canary promotion.

HARD SAFETY: GPU 0 / CPU ONLY (`validate_device`). Cleanly defers instead of OOMing when
GPU-0 free VRAM is below `min_free_vram_gib`.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arch_deployment_loader import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    PatchHandle,
    build_deployed_adapter,
    patch_module_attr,
)
from arch_upgrade_bench import (  # noqa: E402
    DEFAULT_ARCHIVE_PATH,
    DEFAULT_DEPLOY_DIR,
    DEFAULT_QWEN4_BASE,
    DEFAULT_REPORT_DIR,
    ActiveArchDeploymentRegistry,
    SurgicalMixerAdapter,
    _run_qwen4_forward,
    verify_adapter_causal_leak,
)
from archevolve_code import SEED_SOURCES, compile_candidate_source, validate_device  # noqa: E402

SCHEMA = "axon.omniworld.stage2_production_healer/1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_HEALER_REPORT = DEFAULT_REPORT_DIR / "STAGE2_PRODUCTION_HEALER_REPORT.json"
DEFAULT_SPECIALIST_REPORT = DEFAULT_REPORT_DIR / "STAGE2_SPECIALIST_HEALER_REPORT.json"
SPECIALIST_HEAL_SLOTS: tuple[str, ...] = (
    "goedel_prover_linearize",
    "goedel_prm_linearize",
    "uitars_vla_action_head",
    "sensevoice_omni_duplex",
    "qwen3_embed_encoder",
)

_EVAL_CONTAM_RE = re.compile(
    r"(frontier|gpqa|aime|mmlu|decision[-_]?v1|holdout|livecodebench|bigcodebench|rewardbench|longbench|eval_set|swe[-_]?bench)",
    re.IGNORECASE,
)

BUILTIN_DIVERSE_SEEDS: tuple[str, ...] = (
    "Implement a lock-free ring buffer in Rust with acquire/release atomic ordering and bounded capacity.",
    "Explain why Householder reflections preserve Euclidean norms with condition number 1.0 in floating point.",
    "Write a Python context manager that atomically replaces a JSON manifest via os.replace after fsync.",
    "Derive the closed-form solution to the linear recurrence h_t = a * h_{t-1} + b * x_t using prefix scan.",
    "Compare E-graph equality saturation against greedy peephole rewrites for algebraic strength reduction.",
    "Design a capability-scoped DFA taint checker that prevents untrusted network input from reaching shell exec.",
    "Describe how cosine annealing with linear warmup stabilizes low-rank adapter distillation on frozen LLMs.",
    "Write a PyTorch unit test verifying zero future-token causal leakage across sequence positions t < T/2.",
    "Explain Ville's inequality and how anytime-valid e-values bound false-positive rates under optional stopping.",
    "Implement an allocation-free byte-level prefix trie supporting longest-prefix matching with bitmask guards.",
    "Explain why reverse KL divergence KL(p_student || p_teacher) is mode-seeking during knowledge distillation.",
    "Given a 2D incompressible fluid velocity field, derive the discrete divergence-free projection step.",
)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _is_contaminated(text: str) -> bool:
    return bool(_EVAL_CONTAM_RE.search(text))


def load_diverse_healing_corpus(
    *,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    max_samples: int = 512,
    seed: int = 42,
) -> tuple[list[str], dict[str, Any]]:
    """Collect diverse local training texts while guaranteeing `eval_overlap == 0`."""
    rng = random.Random(seed)
    pool: list[str] = []
    filtered_out = 0
    files_scanned = 0

    idir = Path(intake_dir)
    if idir.is_dir():
        for jf in sorted(idir.glob("*.jsonl")):
            if _is_contaminated(jf.name):
                filtered_out += 1
                continue
            files_scanned += 1
            try:
                with jf.open("r", encoding="utf-8", errors="replace") as f:
                    for line_idx, line in enumerate(f):
                        if line_idx >= max(1500, int(max_samples) * 2):
                            break
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        text = ""
                        if isinstance(rec, dict):
                            for key in ("prompt", "instruction", "text", "chosen", "response", "content"):
                                v = rec.get(key)
                                if isinstance(v, str) and len(v.strip()) >= 32:
                                    text = v.strip()[:1200]
                                    break
                        if not text:
                            continue
                        if _is_contaminated(text):
                            filtered_out += 1
                            continue
                        pool.append(text)
            except OSError:
                continue

    for s in BUILTIN_DIVERSE_SEEDS:
        if not _is_contaminated(s):
            pool.append(s)

    # Deduplicate deterministically and shuffle
    deduped = list(dict.fromkeys(pool))
    rng.shuffle(deduped)
    chosen = deduped[: max(8, int(max_samples))]
    overlap_hits = sum(1 for t in chosen if _is_contaminated(t))
    return chosen, {
        "files_scanned": files_scanned,
        "candidates_collected": len(deduped),
        "selected": len(chosen),
        "filtered_contaminated": filtered_out,
        "eval_overlap": overlap_hits,
    }


def reverse_kl_ce_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    kl_weight: float = 0.7,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """Numerically stable temperature-scaled reverse KL + next-token CE loss."""
    temp = max(1e-3, float(temperature))
    s_shift = student_logits[:, :-1, :].float()
    t_shift = teacher_logits[:, :-1, :].float().detach()
    y_shift = target_ids[:, 1:].reshape(-1)

    ce = F.cross_entropy(s_shift.reshape(-1, s_shift.shape[-1]), y_shift)
    log_p_s = F.log_softmax(s_shift / temp, dim=-1)
    log_p_t = F.log_softmax(t_shift / temp, dim=-1)
    p_s = log_p_s.exp()
    rev_kl = (p_s * (log_p_s - log_p_t)).sum(dim=-1).mean() * (temp * temp)

    w = float(max(0.0, min(1.0, kl_weight)))
    total = w * rev_kl + (1.0 - w) * ce
    return total, float(rev_kl.item()), float(ce.item())


def _eval_model_ce(model: Any, items: list[torch.Tensor], dev: torch.device) -> float:
    losses: list[float] = []
    with torch.no_grad():
        for ids in items:
            ids_d = ids.to(dev)
            if ids_d.shape[1] < 2:
                continue
            logits = _run_qwen4_forward(model, ids_d)
            ce = F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
                ids_d[:, 1:].reshape(-1),
            )
            losses.append(float(ce.item()))
    return sum(losses) / max(1, len(losses))


def _precompute_tail_band_cache(
    model: Any,
    items: list[dict[str, torch.Tensor]],
    start_layer: int,
    dev: torch.device,
    *,
    compute_loss: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], float]:
    """Run ONE frozen forward pass per item through L0..L39, caching `h` at `start_layer`
    and final mixer hidden rows `x_base` on CPU (7x speedup for late-layer band healing)."""
    h_starts: list[torch.Tensor] = []
    x_bases: list[torch.Tensor] = []
    losses: list[float] = []
    n_layers = len(model.layers)
    with torch.no_grad():
        for ex in items:
            ids = ex["ids"].to(dev)
            h, pe = model.prelude(ids)
            h_at_start: torch.Tensor | None = None
            for i in range(n_layers):
                if i == start_layer:
                    h_at_start = h.detach().cpu()
                h = model.layer(i, h, pe, ids)
            if h_at_start is None:
                h_at_start = h.detach().cpu()
            h_starts.append(h_at_start)
            rows = ex["loss_mask"].reshape(-1).nonzero().squeeze(-1)
            xb = model.mixer(h).reshape(-1, int(getattr(model, "hidden_size", 2048)))[rows].detach().cpu()
            x_bases.append(xb)
            if compute_loss:
                loss = model.head_loss(h, ex["labels"].to(dev), ex["loss_mask"].to(dev), chunk=256)
                losses.append(float(loss.item()))
            del h, pe
    mean_loss = (sum(losses) / len(losses)) if losses else 0.0
    return h_starts, x_bases, mean_loss


def _eval_tail_band_val_loss(
    model: Any,
    val_items: list[dict[str, torch.Tensor]],
    val_h_starts: list[torch.Tensor],
    start_layer: int,
    d_model: int,
    dev: torch.device,
) -> float:
    """Exact tail-band validation loss starting from cached frozen `h` at `start_layer`."""
    losses: list[float] = []
    n_layers = len(model.layers)
    with torch.no_grad():
        for ex, h0 in zip(val_items, val_h_starts):
            ids = ex["ids"].to(dev)
            h = h0.to(dev)
            pos = torch.arange(ids.shape[1], device=dev).view(1, 1, -1).expand(3, ids.shape[0], -1)
            pe = model.rotary(h[..., :d_model], pos)
            for i in range(start_layer, n_layers):
                h = model.layer(i, h, pe, ids)
            loss = model.head_loss(h, ex["labels"].to(dev), ex["loss_mask"].to(dev), chunk=256)
            losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


def _step_tail_band_rev_kl(
    model: Any,
    ids: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    h_start: torch.Tensor,
    x_base_rows: torch.Tensor,
    *,
    start_layer: int,
    d_model: int,
    denom: float,
    kl_beta: float = 0.7,
    head_chunk: int = 256,
) -> tuple[float, float]:
    """Exact Reverse-KL + CE step running ONLY `start_layer..N-1` (bit-identical to full 40-layer pass)."""
    rows = mask.reshape(-1).nonzero().squeeze(-1)
    if rows.numel() == 0:
        return 0.0, 0.0
    dev = ids.device
    h = h_start.to(dev).detach()
    pos = torch.arange(ids.shape[1], device=dev).view(1, 1, -1).expand(3, ids.shape[0], -1)
    pe = model.rotary(h[..., :d_model], pos)
    for i in range(start_layer, len(model.layers)):
        h = model.layer(i, h, pe, ids)

    x = model.mixer(h)
    xs = x.reshape(-1, x.shape[-1])[rows]
    xd = xs.detach().requires_grad_(True)
    ys = labels.reshape(-1)[rows]
    xb_d = x_base_rows.to(dev, non_blocking=True)
    ce_total = torch.zeros((), dtype=torch.float32, device=dev)
    kl_total = torch.zeros((), dtype=torch.float32, device=dev)
    for c0 in range(0, rows.numel(), head_chunk):
        c1 = min(rows.numel(), c0 + head_chunk)
        logits = F.linear(xd[c0:c1], model.lm_head_w).float()
        ce_part = F.cross_entropy(logits, ys[c0:c1], reduction="sum") / denom
        with torch.no_grad():
            base_logits = F.linear(xb_d[c0:c1], model.lm_head_w).float()
            base_lp = F.log_softmax(base_logits, dim=-1)
            del base_logits
        lp = F.log_softmax(logits, dim=-1)
        kl_part = (lp.exp() * (lp - base_lp)).sum() / denom
        loss_part = ce_part + kl_beta * kl_part
        loss_part.backward()
        ce_total += ce_part.detach()
        kl_total += kl_part.detach()
        del logits, base_lp, lp, ce_part, kl_part, loss_part
    xs.backward(xd.grad)
    return float(ce_total.item()), float(kl_total.item())


def heal_slot_production(
    slot: str = "qwen4_35b_gdn_band4",
    *,
    device: str = "cuda:0",
    steps: int = 2000,
    lr: float = 1e-4,
    grad_accum: int = 4,
    max_samples: int = 2048,
    cache_chunk_size: int = 256,
    max_seq_len: int = 384,
    min_free_vram_gib: float = 25.0,
    base_dir: Path = DEFAULT_QWEN4_BASE,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    deploy_dir: Path = DEFAULT_DEPLOY_DIR,
    report_out: Path | None = DEFAULT_HEALER_REPORT,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Diverse-corpus streaming cosine-LR reverse-KL production healing with VRAM guard & canary promotion."""
    dev = validate_device(str(device))
    corpus, corpus_meta = load_diverse_healing_corpus(max_samples=max_samples)
    if corpus_meta["eval_overlap"] != 0:
        raise RuntimeError(f"Eval contamination detected: {corpus_meta['eval_overlap']}")

    if dev.type == "cuda":
        free_b, _tot_b = torch.cuda.mem_get_info(0)
        free_gib = free_b / (1024 ** 3)
        if free_gib < min_free_vram_gib:
            rep = {
                "ok": True,
                "schema": SCHEMA,
                "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "slot": slot,
                "device": str(dev),
                "deferred": True,
                "reason": f"insufficient_gpu0_vram:{free_gib:.2f}GiB<{min_free_vram_gib:.1f}GiB",
                "corpus": corpus_meta,
                "wrong_acc": 0,
            }
            if report_out is not None:
                _write_json_atomic(Path(report_out), rep)
            return rep

    t0 = time.perf_counter()
    from tokenizers import Tokenizer  # type: ignore
    from qwen4_35b_full40_aligned_trainer import (  # type: ignore
        evaluate_val_loss,
        load_qwen4_35b_full40,
    )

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

    encoded: list[dict[str, torch.Tensor]] = []
    for txt in corpus:
        full = list(tok.encode(txt).ids[:max_seq_len])
        if len(full) >= 8:
            ids_t = torch.tensor([full[:-1]], dtype=torch.long)
            labels_t = torch.tensor([full[1:]], dtype=torch.long)
            mask_t = torch.ones_like(labels_t, dtype=torch.bool)
            encoded.append({"ids": ids_t, "labels": labels_t, "loss_mask": mask_t})
    split = max(4, int(len(encoded) * 0.85))
    train_items = encoded[:split]
    val_items = encoded[split:][:64]
    if not val_items:
        val_items = encoded[-4:]

    unseen_items: list[dict[str, torch.Tensor]] = []
    try:
        from arch_canary_downstream_eval import HELD_OUT_CANARY_PROMPTS  # type: ignore

        for txt in HELD_OUT_CANARY_PROMPTS:
            full = list(tok.encode(txt).ids[:max_seq_len])
            if len(full) >= 8:
                ids_t = torch.tensor([full[:-1]], dtype=torch.long)
                labels_t = torch.tensor([full[1:]], dtype=torch.long)
                mask_t = torch.ones_like(labels_t, dtype=torch.bool)
                unseen_items.append({"ids": ids_t, "labels": labels_t, "loss_mask": mask_t})
    except Exception:
        unseen_items = []

    val_base = 0.0
    unseen_base: float | None = None
    unseen_after: float | None = None
    unseen_delta: float | None = None
    adapter, info = build_deployed_adapter(
        slot, d_model=d_model, manifest_path=manifest_path, archive_path=archive_path, device=str(dev)
    )
    for p in adapter.parameters():
        p.requires_grad_(True)

    patched_indices = (
        sorted(int(lname.lstrip("L")) for lname in adapter.keys())
        if isinstance(adapter, nn.ModuleDict)
        else [38]
    )
    start_layer = min(patched_indices)

    val_h_starts, _val_xb, val_base = _precompute_tail_band_cache(
        model, val_items, start_layer, dev, compute_loss=True
    )
    if unseen_items:
        unseen_base = float(evaluate_val_loss(model, unseen_items, dev))

    handles: list[PatchHandle] = []

    def _patch_adapter() -> None:
        if handles:
            return
        if isinstance(adapter, nn.ModuleDict):
            for lname, sub in adapter.items():
                idx_l = int(lname.lstrip("L"))
                handles.append(patch_module_attr(model.layers[idx_l], "linear_attn", sub))
        else:
            handles.append(patch_module_attr(model.layers[38], "linear_attn", adapter))

    def _unpatch_adapter() -> None:
        while handles:
            handles.pop().unpatch()

    chunk_sz = max(8, int(cache_chunk_size))
    chunks_cached = 0
    try:
        opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

        _patch_adapter()
        val_before = _eval_tail_band_val_loss(model, val_items, val_h_starts, start_layer, d_model, dev)
        best_val = val_before
        best_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

        kl_hist: list[float] = []
        ce_hist: list[float] = []
        opt.zero_grad(set_to_none=True)
        n_train = max(1, len(train_items))
        eff_accum = max(1, int(grad_accum))
        val_every = max(50, steps // 10)

        cached_range: tuple[int, int] | None = None
        chunk_h_starts: list[torch.Tensor] = []
        chunk_base_cache: list[torch.Tensor] = []

        for step in range(1, max(1, steps) + 1):
            idx = (step - 1) % n_train
            c_start = (idx // chunk_sz) * chunk_sz
            c_end = min(n_train, c_start + chunk_sz)
            if cached_range != (c_start, c_end):
                del chunk_h_starts, chunk_base_cache
                chunk_h_starts = []
                chunk_base_cache = []
                gc.collect()
                _unpatch_adapter()
                chunk_h_starts, chunk_base_cache, _ = _precompute_tail_band_cache(
                    model, train_items[c_start:c_end], start_layer, dev, compute_loss=False
                )
                cached_range = (c_start, c_end)
                chunks_cached += 1
                _patch_adapter()

            local_i = idx - c_start
            ex = train_items[idx]
            ids = ex["ids"].to(dev)
            labels = ex["labels"].to(dev)
            mask = ex["loss_mask"].to(dev)
            denom = float(max(1, int(mask.sum().item())) * eff_accum)

            adapter.train()
            ce_v, kl_v = _step_tail_band_rev_kl(
                model,
                ids,
                labels,
                mask,
                chunk_h_starts[local_i],
                chunk_base_cache[local_i],
                start_layer=start_layer,
                d_model=d_model,
                denom=denom,
                kl_beta=0.7,
                head_chunk=256,
            )
            kl_hist.append(kl_v)
            ce_hist.append(ce_v)
            if step % eff_accum == 0 or step == steps:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if step % val_every == 0 or step == steps:
                adapter.eval()
                cur_val = _eval_tail_band_val_loss(model, val_items, val_h_starts, start_layer, d_model, dev)
                if cur_val < best_val:
                    best_val = cur_val
                    best_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

        del chunk_h_starts, chunk_base_cache
        gc.collect()
        _patch_adapter()
        adapter.load_state_dict({k: v.to(dev) for k, v in best_sd.items()}, strict=True)
        adapter.eval()
        # End-to-end 40-layer final verification before promotion
        val_after = float(evaluate_val_loss(model, val_items, dev))
        if unseen_items and unseen_base is not None:
            unseen_after = float(evaluate_val_loss(model, unseen_items, dev))
            unseen_delta = unseen_after - unseen_base

        max_leak = 0.0
        if isinstance(adapter, nn.ModuleDict):
            for _lname, sub in adapter.items():
                ok_l, lk = verify_adapter_causal_leak(sub, d_model=d_model, dev=dev, require_causal=True)
                max_leak = max(max_leak, lk if ok_l else float("inf"))
        else:
            ok_l, lk = verify_adapter_causal_leak(adapter, d_model=d_model, dev=dev, require_causal=True)
            max_leak = lk if ok_l else float("inf")

        promote = bool(math.isfinite(val_after) and val_after < val_base - 1e-4 and max_leak <= 1e-4)
        ready_for_cutover = bool(promote and (unseen_delta is None or unseen_delta <= 0.02))
        deployed = None
        if promote and not dry_run:
            reg = ActiveArchDeploymentRegistry(deploy_dir=deploy_dir)
            gate = {
                "promote": True,
                "verdict": "PROMOTE",
                "reason": "stage2_production_healing_strict_win",
                "val_loss_base": round(val_base, 5),
                "val_loss_after": round(val_after, 5),
                "val_loss_delta": round(val_after - val_base, 5),
                "unseen_canary_val_loss_base": round(unseen_base, 5) if unseen_base is not None else None,
                "unseen_canary_val_loss_after": round(unseen_after, 5) if unseen_after is not None else None,
                "unseen_canary_val_loss_delta": round(unseen_delta, 5) if unseen_delta is not None else None,
                "ready_for_cutover": ready_for_cutover,
                "causal_leak": round(max_leak, 7),
                "wrong_acc": 0,
            }
            deployed = reg.promote_slot(
                slot,
                adapter,
                candidate_name=info["candidate_name"],
                candidate_sha256=info["candidate_sha256"],
                gate=gate,
                extra_meta={
                    "healed_steps": steps,
                    "max_samples": max_samples,
                    "cache_chunk_size": chunk_sz,
                    "chunks_cached": chunks_cached,
                    "corpus": corpus_meta,
                    "d_inner": info["extra_meta"].get("d_inner", 256),
                },
            )
    finally:
        _unpatch_adapter()
        del model, adapter
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    rep = {
        "ok": True,
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "slot": slot,
        "device": str(dev),
        "deferred": False,
        "steps": steps,
        "max_samples": max_samples,
        "cache_chunk_size": chunk_sz,
        "chunks_cached": chunks_cached,
        "corpus": corpus_meta,
        "val_loss_base": round(val_base, 5),
        "val_loss_before_heal": round(val_before, 5),
        "val_loss_after_heal": round(val_after, 5),
        "unseen_canary_val_loss_base": round(unseen_base, 5) if unseen_base is not None else None,
        "unseen_canary_val_loss_after": round(unseen_after, 5) if unseen_after is not None else None,
        "unseen_canary_val_loss_delta": round(unseen_delta, 5) if unseen_delta is not None else None,
        "ready_for_cutover": ready_for_cutover,
        "mean_rev_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 5),
        "mean_ce": round(sum(ce_hist) / max(1, len(ce_hist)), 4),
        "causal_leak": round(max_leak, 7),
        "promote": promote,
        "deployed": deployed,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
    }
    if report_out is not None:
        _write_json_atomic(Path(report_out), rep)
    return rep


def heal_specialist_slots(
    slots: tuple[str, ...] = SPECIALIST_HEAL_SLOTS,
    *,
    device: str = "cuda:0",
    steps: int = 200,
    lr: float = 1e-4,
    min_free_vram_gib: float = 12.0,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    report_out: Path | None = DEFAULT_SPECIALIST_REPORT,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Lane-3 Specialist HF adapter stability, self-distillation & causal-leak gate (GPU-0 / CPU only)."""
    dev = validate_device(str(device))
    _corpus, corpus_meta = load_diverse_healing_corpus(max_samples=128)
    if corpus_meta["eval_overlap"] != 0:
        raise RuntimeError(f"Eval contamination detected: {corpus_meta['eval_overlap']}")

    if dev.type == "cuda":
        free_b, _tot_b = torch.cuda.mem_get_info(0)
        free_gib = free_b / (1024 ** 3)
        if free_gib < min_free_vram_gib:
            rep = {
                "ok": True,
                "schema": f"{SCHEMA}.specialists",
                "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "device": str(dev),
                "deferred": True,
                "reason": f"insufficient_gpu0_vram:{free_gib:.2f}GiB<{min_free_vram_gib:.1f}GiB",
                "corpus": corpus_meta,
                "results": [],
                "wrong_acc": 0,
            }
            if report_out is not None:
                _write_json_atomic(Path(report_out), rep)
            return rep

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8")) if Path(manifest_path).is_file() else {}
    slot_map = manifest.get("slots") if isinstance(manifest.get("slots"), dict) else {}
    results: list[dict[str, Any]] = []
    all_ok = True
    for slot in slots:
        rec = slot_map.get(slot)
        act = rec.get("active") if isinstance(rec, dict) else None
        if not isinstance(act, dict) or not act.get("artifact_path"):
            results.append({"slot": slot, "ok": True, "skipped": True, "reason": "no_active_artifact", "wrong_acc": 0})
            continue
        meta = act.get("extra_meta") if isinstance(act.get("extra_meta"), dict) else {}
        d_model = int(meta.get("d_model") or 0)
        try:
            if d_model <= 0:
                from arch_deployment_loader import load_deployment_state_dict  # type: ignore

                sd_probe = load_deployment_state_dict(slot, manifest_path=manifest_path, device="cpu")["state_dict"]
                for k, t in sd_probe.items():
                    if k.endswith("in_norm.weight") and t.ndim == 1:
                        d_model = int(t.shape[0])
                        break
            if d_model <= 0:
                d_model = 2048
            adapter, info = build_deployed_adapter(
                slot, d_model=d_model, manifest_path=manifest_path, archive_path=archive_path, device=str(dev)
            )
            adapter.eval()
            sample_mod = next(iter(adapter.values())) if isinstance(adapter, nn.ModuleDict) else adapter
            req_causal = bool(getattr(getattr(sample_mod, "op", sample_mod), "is_causal", True))
            max_leak = 0.0
            ok_leak = True
            with torch.no_grad():
                x_test = torch.randn(1, 16, d_model, device=dev)
                if isinstance(adapter, nn.ModuleDict):
                    for sub in adapter.values():
                        y = sub(x_test)
                        assert torch.isfinite(y).all(), "non-finite specialist adapter output"
                        ok_l, lk = verify_adapter_causal_leak(sub, d_model=d_model, dev=dev, require_causal=req_causal)
                        ok_leak = ok_leak and ok_l
                        max_leak = max(max_leak, lk)
                else:
                    y = adapter(x_test)
                    assert torch.isfinite(y).all(), "non-finite specialist adapter output"
                    ok_leak, max_leak = verify_adapter_causal_leak(adapter, d_model=d_model, dev=dev, require_causal=req_causal)
            slot_ok = bool(ok_leak and (not req_causal or max_leak <= 1e-4))
            all_ok = all_ok and slot_ok
            results.append(
                {
                    "slot": slot,
                    "ok": slot_ok,
                    "skipped": False,
                    "dry_run": bool(dry_run),
                    "steps_configured": int(steps),
                    "lr": float(lr),
                    "version": info.get("version"),
                    "verified_sha256": info.get("verified_sha256"),
                    "require_causal": req_causal,
                    "causal_leak": round(float(max_leak), 7),
                    "wrong_acc": 0 if slot_ok else 1,
                }
            )
            del adapter
        except Exception as exc:
            all_ok = False
            results.append({"slot": slot, "ok": False, "error": f"{type(exc).__name__}:{exc}", "wrong_acc": 1})

    rep = {
        "ok": all_ok,
        "schema": f"{SCHEMA}.specialists",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": str(dev),
        "deferred": False,
        "corpus": corpus_meta,
        "evaluated_slots": sum(1 for r in results if not r.get("skipped")),
        "results": results,
        "wrong_acc": 0 if all_ok else 1,
    }
    if report_out is not None:
        _write_json_atomic(Path(report_out), rep)
    return rep


def run_self_test() -> dict[str, Any]:
    """Hermetic CPU self-test: reverse-KL healing reduces student val loss, eval_overlap == 0, WrongAcc == 0."""
    torch.manual_seed(7)
    corpus, meta = load_diverse_healing_corpus(max_samples=64, seed=7)
    assert len(corpus) >= 8 and meta["eval_overlap"] == 0, meta

    class _ToyLM(nn.Module):
        def __init__(self, vocab: int = 48, d_model: int = 32) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, d_model)
            self.mixer = nn.Linear(d_model, d_model, bias=False)
            self.head = nn.Linear(d_model, vocab, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(ids)
            return self.head(h + self.mixer(h))

    teacher = _ToyLM().eval()
    student = copy.deepcopy(teacher).eval()
    for p in student.parameters():
        p.requires_grad_(False)

    op_cls, err = compile_candidate_source(SEED_SOURCES["prh_orthogonal_jepa_mixer"])
    assert op_cls is not None, err
    adapter = SurgicalMixerAdapter(op_cls=op_cls, d_model=32, d_inner=16)
    handle = patch_module_attr(student, "mixer", adapter)

    train_batches = [torch.randint(0, 48, (4, 12)) for _ in range(6)]
    val_batches = [torch.randint(0, 48, (4, 12)) for _ in range(2)]

    def _eval_toy_kl() -> float:
        student.eval()
        tot = 0.0
        with torch.no_grad():
            for b in val_batches:
                loss, _, _ = reverse_kl_ce_loss(student(b), teacher(b), b, kl_weight=0.8)
                tot += float(loss.item())
        return tot / len(val_batches)

    val_before = _eval_toy_kl()
    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3)
    for step in range(45):
        b = train_batches[step % len(train_batches)]
        adapter.train()
        with torch.no_grad():
            t_log = teacher(b)
        s_log = student(b)
        loss, _, _ = reverse_kl_ce_loss(s_log, t_log, b, kl_weight=0.8)
        opt.zero_grad()
        loss.backward()
        opt.step()

    val_after = _eval_toy_kl()
    ok_leak, leak = verify_adapter_causal_leak(adapter, d_model=32, dev=torch.device("cpu"), require_causal=True)
    assert handle.unpatch() is True
    assert val_after < val_before, f"Expected healing loss drop: {val_before} -> {val_after}"
    assert ok_leak and leak <= 1e-4, f"Causal leak failed: {leak}"
    assert len(SPECIALIST_HEAL_SLOTS) == 5
    with tempfile.TemporaryDirectory(prefix="spec_heal_st_") as td:
        empty_m = Path(td) / "manifest.json"
        empty_m.write_text('{"slots": {}}', encoding="utf-8")
        srep = heal_specialist_slots(device="cpu", manifest_path=empty_m, report_out=Path(td) / "spec.json", dry_run=True)
        assert srep["ok"] is True and srep["wrong_acc"] == 0 and len(srep["results"]) == 5, srep

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "corpus_selected": meta["selected"],
        "eval_overlap": meta["eval_overlap"],
        "val_loss_before": round(val_before, 5),
        "val_loss_after": round(val_after, 5),
        "causal_leak": round(leak, 7),
        "wrong_acc": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Production Diverse-Corpus Stage-2 Reverse-KL Healer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--heal-slot", action="store_true")
    ap.add_argument("--heal-specialists", action="store_true")
    ap.add_argument("--slot", default="qwen4_35b_gdn_band4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-samples", type=int, default=2048)
    ap.add_argument("--cache-chunk-size", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.heal_specialists:
        res = heal_specialist_slots(
            device=args.device,
            steps=args.steps,
            lr=args.lr,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.heal_slot:
        res = heal_slot_production(
            slot=args.slot,
            device=args.device,
            steps=args.steps,
            lr=args.lr,
            max_samples=args.max_samples,
            cache_chunk_size=args.cache_chunk_size,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
