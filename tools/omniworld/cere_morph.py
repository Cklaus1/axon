#!/usr/bin/env python3
r"""cere_morph: CereMorph — progressive plank-by-plank cross-architecture model conversion.

Inspired by the Ship of Theseus / Network of Theseus (arXiv:2512.04198): the training
architecture and the deployment architecture are decoupled. A frozen *guide* teacher model
is converted into a pure *target* deployment architecture one plank (block) at a time. At
each plank i, a target-architecture block is grafted into a live working copy of the guide
model and trained (with internal hidden-state MSE + Cosine + Linear CKA alignment +
downstream KL/CE) while all other planks stay frozen. After all L planks are swapped, the
morphed planks (and Engram table, when present) are copied onto a 100% pure target model
(inheriting the target's smaller KV cache and faster forward pass) and briefly polished.

STRICT SAFETY:
  - GPU 0 ONLY. `assert_gpu0_only_safe` refuses `cuda:1`, `gpu1`, `cere-t4`, `:18307`,
    `:18308` (and any explicit CUDA device index > 0).
  - Holdout-B sealed: any reference matching `holdout[\s_-]*b(?![a-z0-9])` is refused.
  - Frozen baselines are strictly read-only; `_check_forbidden_write` blocks any mutation.

Usage:
  python3 cere_morph.py --self-test --json
  python3 cere_morph.py --guide-arch nanogpt_vanilla \
      --target-arch falcon_h1_parallel_mamba2_swa_mla_engram \
      --profile frontier-50m-bpe --device cuda:0 --write --json
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

BENCH_DIR = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval")
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from smallmodel_arch_bench import (  # noqa: E402
    ARCH_PRESETS,
    DEFAULT_AXON_REPO,
    DEFAULT_TELEMETRY_DIR,
    FORBIDDEN_WRITE_PATHS,
    PROFILES,
    Profile,
    SmallArchModel,
    _decode_ms_per_tok,
    _evaluate,
    _now_et,
    assert_gpu0_only,
    build_split,
    load_corpus,
    make_batches,
)

SCHEMA_VERSION = "axon.omniworld.cere_morph/1"
DEFAULT_OUT_MD = DEFAULT_TELEMETRY_DIR / "CEREMORPH_BENCH_LEADERBOARD.md"
DEFAULT_OUT_JSON = DEFAULT_TELEMETRY_DIR / "CEREMORPH_BENCH_RECEIPT.json"

_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


# ----------------------------------------------------------------------------------
# Safety Guards
# ----------------------------------------------------------------------------------
def _check_forbidden_write(path: Path) -> None:
    """Refuse writes to frozen baseline files."""
    name = Path(path).name
    if name in FORBIDDEN_WRITE_PATHS:
        raise ValueError(f"cere_morph refuses to write frozen baseline: {name!r}")


def assert_not_holdout_b(value: Any) -> None:
    """Raise ValueError if any path/token references sealed Holdout-B."""
    if _HOLDOUT_B_RE.search(str(value or "")):
        raise ValueError(f"cere_morph refuses sealed Holdout-B reference: {value!r}")


def assert_gpu0_only_safe(target: str) -> None:
    """Enforce GPU-0-only isolation + Holdout-B sealing."""
    assert_gpu0_only(target)
    assert_not_holdout_b(target)


def _atomic_write_text(path: Path, text: str) -> None:
    _check_forbidden_write(path)
    assert_not_holdout_b(path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------
# Representation Alignment Primitives (Differentiable Linear CKA + Cosine + MSE)
# ----------------------------------------------------------------------------------
def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Differentiable Linear CKA between activations x (target) and y (frozen guide).

    Flattens [B, T, D] -> [N, D] (or keeps [N, D]), centers columns, and computes:
        CKA = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F)
    Using D x D Gram matrices makes complexity O(N D^2) instead of O(N^2 D) and keeps
    gradients flowing cleanly through x while detaching y. Invariant to isotropic scaling.
    """
    x2 = x.float().reshape(-1, x.shape[-1])
    y2 = y.detach().float().reshape(-1, y.shape[-1])
    xc = x2 - x2.mean(dim=0, keepdim=True)
    yc = y2 - y2.mean(dim=0, keepdim=True)
    xy = xc.T @ yc
    xx = xc.T @ xc
    yy = yc.T @ yc
    num = (xy * xy).sum()
    den = (xx * xx).sum().clamp_min(1e-12).sqrt() * (yy * yy).sum().clamp_min(1e-12).sqrt()
    return (num / den).clamp(0.0, 1.0)


def compute_rep_alignment_loss(
    h_target: torch.Tensor,
    h_guide: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined representational alignment loss: MSE + (1 - Cosine) + (1 - Linear CKA)."""
    ht = h_target.float()
    hg = h_guide.detach().float()
    mse = F.mse_loss(ht, hg)
    cos = F.cosine_similarity(ht.reshape(-1, ht.shape[-1]), hg.reshape(-1, hg.shape[-1]), dim=-1).mean()
    cka = linear_cka(ht, hg)
    loss = mse + (1.0 - cos) + (1.0 - cka)
    return loss, {
        "mse": round(float(mse.detach()), 6),
        "cosine": round(float(cos.detach()), 6),
        "cka": round(float(cka.detach()), 6),
    }


def _autocast_ctx(device: str):
    return torch.autocast(
        device_type="cuda" if device.startswith("cuda") else "cpu",
        dtype=torch.bfloat16,
        enabled=device.startswith("cuda"),
    )


def _forward_capturing_block(
    model: SmallArchModel,
    ids: torch.Tensor,
    block_idx: int,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Run model(ids) and capture the output activation tensor of blocks[block_idx]."""
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        captured["h"] = out[0] if isinstance(out, tuple) else out

    handle = model.blocks[block_idx].register_forward_hook(_hook)
    try:
        out = model(ids)
    finally:
        handle.remove()
    if "h" not in captured:
        raise RuntimeError(f"block capture hook did not fire for block {block_idx}")
    return out, captured["h"]


def _kl_logits(logits_student: torch.Tensor, logits_teacher: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    v = logits_student.shape[-1]
    ls = (logits_student.float() / temp).reshape(-1, v)
    lt = (logits_teacher.detach().float() / temp).reshape(-1, v)
    return F.kl_div(F.log_softmax(ls, dim=-1), F.softmax(lt, dim=-1), reduction="batchmean") * (temp * temp)


def _set_trainable(model: SmallArchModel, roots: tuple[str, ...]) -> list[torch.nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if any(name == r or name.startswith(r + ".") for r in roots):
            p.requires_grad_(True)
            trainable.append(p)
    return trainable


def _train_model_standard(
    model: SmallArchModel,
    train_batches: list[torch.Tensor],
    steps: int,
    device: str,
    lr: float = 3e-3,
    teacher: SmallArchModel | None = None,
    kl_weight: float = 0.5,
) -> float:
    """Train a model for `steps` steps (pure CE if teacher is None, else KL + CE distillation)."""
    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    model.train()
    if teacher is not None:
        teacher.eval()
    for step in range(steps):
        batch = train_batches[step % len(train_batches)]
        inp, tgt = batch[:, :-1], batch[:, 1:]
        opt.zero_grad(set_to_none=True)
        with _autocast_ctx(device):
            out = model(inp, tgt)
            ce = out["loss"]
            if teacher is not None:
                with torch.no_grad():
                    out_g = teacher(inp)
                kl = _kl_logits(out["logits"], out_g["logits"])
                loss = kl_weight * kl + (1.0 - kl_weight) * ce
            else:
                loss = ce
            if model.use_mtp and "mtp_loss" in out:
                loss = loss + 0.2 * out["mtp_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return round(time.perf_counter() - t0, 3)


# ----------------------------------------------------------------------------------
# Progressive Plank-by-Plank CereMorph Conversion
# ----------------------------------------------------------------------------------
def cere_morph_progressive(
    guide_model: SmallArchModel,
    target_arch: str,
    cfg: Profile,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    device: str,
    steps_per_layer: int = 20,
    polish_steps: int = 20,
    lr: float = 3e-3,
    polish_lr: float = 1e-3,
    seed: int = 42,
    rep_weight: float = 0.5,
    kl_weight: float = 0.3,
    ce_weight: float = 0.2,
) -> tuple[SmallArchModel, dict[str, Any]]:
    """Progressively convert `guide_model` into `target_arch` plank-by-plank."""
    assert_gpu0_only_safe(device)
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    if target_arch not in ARCH_PRESETS:
        raise ValueError(f"unknown target arch {target_arch!r}; valid: {list(ARCH_PRESETS)}")

    t_start = time.perf_counter()
    for p in guide_model.parameters():
        p.requires_grad_(False)
    guide_model.eval()

    # Build target_model and initialize compatible shared embedding/output manifold from guide_model
    target_model = SmallArchModel(cfg, target_arch, use_cuda=device.startswith("cuda")).to(device)
    if len(guide_model.blocks) != len(target_model.blocks):
        raise ValueError(
            f"plank count mismatch: guide={len(guide_model.blocks)} vs target={len(target_model.blocks)}"
        )
    n_planks = len(target_model.blocks)

    copied_keys: list[str] = []
    with torch.no_grad():
        g_sd = guide_model.state_dict()
        t_sd = target_model.state_dict()
        for key in ("wte.weight", "lm_head.weight", "ln_final.weight", "ln_final.bias"):
            if key in g_sd and key in t_sd and g_sd[key].shape == t_sd[key].shape:
                t_sd[key].copy_(g_sd[key])
                copied_keys.append(key)

    # Zero-seam working hybrid: target_model's exact outer shell (engram/VE/HC4/ln_final)
    # populated initially with frozen guide_model blocks, so swapping planks 0..L-1 yields
    # a 100% pure target_model with ZERO shell-mismatch seam shock!
    target_planks = [copy.deepcopy(blk).to(device) for blk in target_model.blocks]
    working_model = target_model
    for i in range(n_planks):
        working_model.blocks[i] = copy.deepcopy(guide_model.blocks[i]).to(device)
    for p in working_model.parameters():
        p.requires_grad_(False)

    grafted_engram = bool(working_model.use_engram and hasattr(working_model, "engram") and working_model.engram is not None)

    trace: dict[str, Any] = {
        "guide_arch": guide_model.arch,
        "target_arch": target_arch,
        "copied_keys": copied_keys,
        "grafted_engram": grafted_engram,
        "n_planks": n_planks,
        "planks_swapped": 0,
        "planks": [],
    }

    # --- Plank-by-plank replacement & representational alignment ---
    for i in range(n_planks):
        working_model.blocks[i] = target_planks[i]
        root_list: list[str] = [f"blocks.{i}"]
        if i == 0:
            if grafted_engram:
                root_list.append("engram")
            if working_model.use_ve and working_model.ve_embeds is not None:
                root_list.append("ve_embeds")
        if i == n_planks - 1:
            if working_model.use_hc:
                root_list.extend(["hc_mix", "hc_inject"])
            if working_model.use_mhc:
                root_list.extend(["mhc_logits", "mhc_read", "mhc_write"])
            root_list.append("ln_final")
        trainable = _set_trainable(working_model, tuple(root_list))
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

        working_model.train()
        last_rep: dict[str, float] = {"mse": 0.0, "cosine": 0.0, "cka": 0.0}
        for step in range(steps_per_layer):
            batch = train_batches[(i * steps_per_layer + step) % len(train_batches)]
            inp, tgt = batch[:, :-1], batch[:, 1:]
            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device):
                out_w, h_work = _forward_capturing_block(working_model, inp, i)
                with torch.no_grad():
                    out_g, h_guide = _forward_capturing_block(guide_model, inp, i)
                rep_loss, last_rep = compute_rep_alignment_loss(h_work, h_guide)
                kl = _kl_logits(out_w["logits"], out_g["logits"])
                ce = F.cross_entropy(
                    out_w["logits"].float().reshape(-1, cfg.vocab_size), tgt.reshape(-1)
                )
                loss = rep_weight * rep_loss + kl_weight * kl + ce_weight * ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

        working_model.eval()
        plank_val, _ = _evaluate(working_model, val_batches, device, False)
        trace["planks"].append({
            "plank": i,
            "cka": last_rep["cka"],
            "cosine": last_rep["cosine"],
            "mse": last_rep["mse"],
            "working_val_loss": round(float(plank_val), 5),
            "trainable_params": sum(p.numel() for p in trainable),
        })
        trace["planks_swapped"] = i + 1

    # working_model is now 100% pure target_model (all L target blocks + target shell)
    # --- Joint KL + CE polish on pure target model to heal any cross-layer seam ---
    polish_s = _train_model_standard(
        working_model,
        train_batches,
        steps=polish_steps,
        device=device,
        lr=polish_lr,
        teacher=guide_model,
        kl_weight=0.5,
    )

    working_model.eval()
    final_val, _ = _evaluate(working_model, val_batches, device, working_model.use_mtp)
    mean_cka = round(sum(p["cka"] for p in trace["planks"]) / max(1, len(trace["planks"])), 5)
    trace["mean_layer_cka"] = mean_cka
    trace["polish_wall_s"] = polish_s
    trace["total_wall_s"] = round(time.perf_counter() - t_start, 3)
    trace["final_val_loss"] = round(float(final_val), 5)
    return working_model, trace


# ----------------------------------------------------------------------------------
# Controlled 4-Way Iso-Budget Benchmark & Leaderboard Renderer
# ----------------------------------------------------------------------------------
def render_morph_leaderboard(receipt: dict[str, Any], out_md: Path, out_json: Path) -> None:
    md = [
        "# CereMorph Cross-Architecture Conversion Leaderboard",
        "",
        f"- Schema: `{receipt['schema']}` | Generated: `{receipt['generated_et']}`",
        f"- Profile: `{receipt['profile']}` | Device: `{receipt['device']}` | Corpus: `{receipt['corpus_mode']}`",
        f"- Conversion: **`{receipt['guide_arch']}` → `{receipt['target_arch']}`** (KV compression: **`{receipt['kv_compression_x']:.2f}×`**, `{receipt['guide_kv_b_tok']}` → `{receipt['target_kv_b_tok']} B/tok`)",
        f"- Iso-budget target steps: `{receipt['total_morph_steps']}` (`{receipt['n_layer']}×{receipt['steps_per_layer']}` plank + `{receipt['polish_steps']}` polish) | `WrongAcc == {receipt['wrong_acc']}`",
        "",
        "| Method | Arch | Val Loss | Val BPB | KV B/tok | Decode (ms) | Mean CKA | Wall (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in receipt["methods"]:
        cka_str = f"{row['mean_layer_cka']:.4f}" if row.get("mean_layer_cka") is not None else "—"
        md.append(
            f"| `{row['method']}` | `{row['arch']}` | {row['val_loss']:.4f} | {row['val_bpb']:.4f} | "
            f"{row['kv_bytes_per_tok']:,} | {row['decode_ms']:.2f} | {cka_str} | {row['wall_s']:.2f} |"
        )
    md.extend([
        "",
        f"- **CereMorph vs From-Scratch Delta:** `{receipt['ceremorph_vs_scratch_loss_delta']:+.4f}` loss",
        f"- **CereMorph vs E2E-Distill Delta:** `{receipt['ceremorph_vs_distill_loss_delta']:+.4f}` loss",
        "",
    ])
    _atomic_write_text(out_md, "\n".join(md))
    _atomic_write_text(out_json, json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def run_morph_comparison(
    *,
    guide_arch: str,
    target_arch: str,
    profile_name: str,
    device: str = "cpu",
    corpus_mode: str = "byte",
    tokenizer_path: Path | None = None,
    repo_root: Path = DEFAULT_AXON_REPO,
    guide_steps: int = 80,
    steps_per_layer: int = 12,
    polish_steps: int = 24,
    lr: float = 3e-3,
    seed: int = 42,
    out_md: Path = DEFAULT_OUT_MD,
    out_json: Path = DEFAULT_OUT_JSON,
    write: bool = False,
) -> dict[str, Any]:
    """Run controlled iso-budget 4-way showdown: Guide vs Scratch vs E2E-Distill vs CereMorph."""
    assert_gpu0_only_safe(device)
    assert_not_holdout_b(repo_root)
    if tokenizer_path is not None:
        assert_not_holdout_b(tokenizer_path)
    if guide_arch not in ARCH_PRESETS:
        raise ValueError(f"unknown guide arch: {guide_arch!r}")
    if target_arch not in ARCH_PRESETS:
        raise ValueError(f"unknown target arch: {target_arch!r}")
    if profile_name not in PROFILES:
        raise ValueError(f"unknown profile: {profile_name!r}")

    base_cfg = PROFILES[profile_name]
    eff_vocab = base_cfg.vocab_size
    if corpus_mode == "bpe" and tokenizer_path is not None and Path(tokenizer_path).is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore
            eff_vocab = max(eff_vocab, int(Tokenizer.from_file(str(tokenizer_path)).get_vocab_size()))
        except Exception:
            pass
    cfg = dataclasses.replace(base_cfg, vocab_size=eff_vocab)
    raw_bytes = load_corpus(repo_root, max_bytes=2_000_000 if profile_name != "smoke" else 120_000)
    split = build_split(raw_bytes, cfg, corpus_mode, tokenizer_path)

    if device.startswith("cuda"):
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    train_batches = make_batches(split.train, cfg.seq_len, cfg.batch_size, device, True, seed)
    val_batches = make_batches(split.val, cfg.seq_len, cfg.batch_size, device, False, seed)
    val_batches = val_batches[: max(1, min(8, len(val_batches)))]

    total_morph_steps = cfg.n_layer * steps_per_layer + polish_steps
    bpt = max(1e-6, split.bytes_per_token)
    to_bpb = lambda vl: round(float(vl) / (math.log(2.0) * bpt), 5)

    # 1. Train Guide Teacher
    torch.manual_seed(seed)
    guide_model = SmallArchModel(cfg, guide_arch, use_cuda=device.startswith("cuda")).to(device)
    guide_wall = _train_model_standard(guide_model, train_batches, steps=guide_steps, device=device, lr=lr)
    guide_val, _ = _evaluate(guide_model, val_batches, device, guide_model.use_mtp)
    guide_kv = guide_model.analytical_kv_bytes_per_tok()
    guide_dec = round(_decode_ms_per_tok(guide_model, device, steps=8), 3)

    # 2. Target From Scratch (exact same total_morph_steps)
    torch.manual_seed(seed + 1)
    scratch_model = SmallArchModel(cfg, target_arch, use_cuda=device.startswith("cuda")).to(device)
    scratch_wall = _train_model_standard(
        scratch_model, train_batches, steps=total_morph_steps, device=device, lr=lr
    )
    scratch_val, _ = _evaluate(scratch_model, val_batches, device, scratch_model.use_mtp)
    target_kv = scratch_model.analytical_kv_bytes_per_tok()
    scratch_dec = round(_decode_ms_per_tok(scratch_model, device, steps=8), 3)

    # 3. Target End-to-End KL+CE Distillation (exact same total_morph_steps)
    torch.manual_seed(seed + 1)
    distill_model = SmallArchModel(cfg, target_arch, use_cuda=device.startswith("cuda")).to(device)
    distill_wall = _train_model_standard(
        distill_model,
        train_batches,
        steps=total_morph_steps,
        device=device,
        lr=lr,
        teacher=guide_model,
        kl_weight=0.5,
    )
    distill_val, _ = _evaluate(distill_model, val_batches, device, distill_model.use_mtp)
    distill_dec = round(_decode_ms_per_tok(distill_model, device, steps=8), 3)

    # 4. Progressive Plank-by-Plank CereMorph (exact same total_morph_steps)
    morphed_model, morph_trace = cere_morph_progressive(
        guide_model=guide_model,
        target_arch=target_arch,
        cfg=cfg,
        train_batches=train_batches,
        val_batches=val_batches,
        device=device,
        steps_per_layer=steps_per_layer,
        polish_steps=polish_steps,
        lr=lr,
        polish_lr=lr * 0.5,
        seed=seed + 1,
    )
    morph_val = float(morph_trace["final_val_loss"])
    morph_dec = round(_decode_ms_per_tok(morphed_model, device, steps=8), 3)

    methods = [
        {
            "method": "guide_teacher",
            "arch": guide_arch,
            "val_loss": round(float(guide_val), 5),
            "val_bpb": to_bpb(guide_val),
            "kv_bytes_per_tok": guide_kv,
            "decode_ms": guide_dec,
            "mean_layer_cka": 1.0,
            "wall_s": guide_wall,
        },
        {
            "method": "target_ceremorph",
            "arch": target_arch,
            "val_loss": round(morph_val, 5),
            "val_bpb": to_bpb(morph_val),
            "kv_bytes_per_tok": target_kv,
            "decode_ms": morph_dec,
            "mean_layer_cka": morph_trace["mean_layer_cka"],
            "wall_s": morph_trace["total_wall_s"],
        },
        {
            "method": "target_e2e_distill",
            "arch": target_arch,
            "val_loss": round(float(distill_val), 5),
            "val_bpb": to_bpb(distill_val),
            "kv_bytes_per_tok": target_kv,
            "decode_ms": distill_dec,
            "mean_layer_cka": None,
            "wall_s": distill_wall,
        },
        {
            "method": "target_from_scratch",
            "arch": target_arch,
            "val_loss": round(float(scratch_val), 5),
            "val_bpb": to_bpb(scratch_val),
            "kv_bytes_per_tok": target_kv,
            "decode_ms": scratch_dec,
            "mean_layer_cka": None,
            "wall_s": scratch_wall,
        },
    ]

    kv_comp = round(float(guide_kv) / float(max(1, target_kv)), 3)
    wrong_acc = 0
    if morph_trace["planks_swapped"] != cfg.n_layer:
        wrong_acc += 1
    if not all(math.isfinite(m["val_loss"]) for m in methods):
        wrong_acc += 1

    receipt: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_et": _now_et(),
        "profile": profile_name,
        "device": device,
        "corpus_mode": split.mode_used,
        "vocab_size": cfg.vocab_size,
        "n_layer": cfg.n_layer,
        "guide_arch": guide_arch,
        "target_arch": target_arch,
        "guide_steps": guide_steps,
        "steps_per_layer": steps_per_layer,
        "polish_steps": polish_steps,
        "total_morph_steps": total_morph_steps,
        "guide_kv_b_tok": guide_kv,
        "target_kv_b_tok": target_kv,
        "kv_compression_x": kv_comp,
        "ceremorph_vs_scratch_loss_delta": round(morph_val - float(scratch_val), 5),
        "ceremorph_vs_distill_loss_delta": round(morph_val - float(distill_val), 5),
        "methods": methods,
        "morph_trace": morph_trace,
        "wrong_acc": wrong_acc,
    }

    if write:
        render_morph_leaderboard(receipt, out_md, out_json)
    return receipt


# ----------------------------------------------------------------------------------
# Hermetic CPU Self-Test (WrongAcc == 0)
# ----------------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    wrong_acc = 0

    # 1. GPU-1 isolation guard
    bad_devs = ("cuda:1", "gpu1", "cere-t4", "http://127.0.0.1:18307", ":18308", "cuda:2")
    refused_gpu = 0
    for bad in bad_devs:
        try:
            assert_gpu0_only_safe(bad)
        except ValueError:
            refused_gpu += 1
    if refused_gpu != len(bad_devs):
        wrong_acc += 1

    # 2. Holdout-B sealing guard (including boundary check against false positives)
    bad_hb = ("holdout-b", "holdout_b", "HOLDOUT B", "data/holdout-b/corpus", "HoldOut_B")
    refused_hb = 0
    for ref in bad_hb:
        try:
            assert_not_holdout_b(ref)
        except ValueError:
            refused_hb += 1
    if refused_hb != len(bad_hb):
        wrong_acc += 1
    assert_not_holdout_b("holdout-baseline")
    assert_not_holdout_b("holdout-a")

    # 3. Frozen baseline write refusal
    refused_bl = 0
    for fn in FORBIDDEN_WRITE_PATHS:
        try:
            _check_forbidden_write(Path("/var/lib/axon-forge/telemetry") / fn)
        except ValueError:
            refused_bl += 1
    if refused_bl != len(FORBIDDEN_WRITE_PATHS):
        wrong_acc += 1

    # 4. Linear CKA isotropic scale invariance + gradient flow check
    torch.manual_seed(0)
    a = torch.randn(4, 8, 16, requires_grad=True)
    b = (a.detach() * 2.5) + 0.0
    cka_val = linear_cka(a, b)
    if float(cka_val.detach()) < 0.9999:
        wrong_acc += 1
    loss_test, _ = compute_rep_alignment_loss(a, torch.randn_like(a))
    loss_test.backward()
    if a.grad is None or float(a.grad.abs().sum()) <= 0.0:
        wrong_acc += 1

    # 5. Full 4-layer hermetic CPU smoke morph: llama3_dense_gqa -> falcon_h1_parallel_mamba2_swa_mla_engram
    with tempfile.TemporaryDirectory(prefix="ceremorph_test_") as tmp:
        tmp_path = Path(tmp)
        out_md = tmp_path / "CEREMORPH_BENCH_LEADERBOARD.md"
        out_json = tmp_path / "CEREMORPH_BENCH_RECEIPT.json"
        rec = run_morph_comparison(
            guide_arch="llama3_dense_gqa",
            target_arch="falcon_h1_parallel_mamba2_swa_mla_engram",
            profile_name="smoke",
            device="cpu",
            corpus_mode="byte",
            guide_steps=48,
            steps_per_layer=3,
            polish_steps=8,
            lr=5e-3,
            seed=7,
            out_md=out_md,
            out_json=out_json,
            write=True,
        )
        if rec["wrong_acc"] != 0:
            wrong_acc += 1
        if rec["kv_compression_x"] <= 1.0:
            wrong_acc += 1
        if rec["morph_trace"]["planks_swapped"] != 4:
            wrong_acc += 1
        if rec["ceremorph_vs_scratch_loss_delta"] >= 0.0:
            wrong_acc += 1
        if not out_md.is_file() or not out_json.is_file():
            wrong_acc += 1

    return {
        "schema": SCHEMA_VERSION,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "gpu1_refused": refused_gpu == len(bad_devs),
        "holdout_b_sealed": refused_hb == len(bad_hb),
        "frozen_baselines_protected": refused_bl == len(FORBIDDEN_WRITE_PATHS),
        "cka_scale_invariance": round(float(cka_val.detach()), 6),
        "smoke_kv_compression_x": rec["kv_compression_x"],
        "smoke_ceremorph_vs_scratch_delta": rec["ceremorph_vs_scratch_loss_delta"],
        "smoke_mean_layer_cka": rec["morph_trace"]["mean_layer_cka"],
        "wrong_acc": wrong_acc,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="CereMorph — Progressive Plank-by-Plank Cross-Architecture Conversion"
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--guide-arch", default="nanogpt_vanilla")
    ap.add_argument("--target-arch", default="falcon_h1_parallel_mamba2_swa_mla_engram")
    ap.add_argument("--profile", default="frontier-50m-bpe")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--corpus-mode", default="byte", choices=("byte", "bpe"))
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_AXON_REPO)
    ap.add_argument("--guide-steps", type=int, default=80)
    ap.add_argument("--steps-per-layer", type=int, default=12)
    ap.add_argument("--polish-steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["wrong_acc"] == 0 else 1

    rec = run_morph_comparison(
        guide_arch=args.guide_arch,
        target_arch=args.target_arch,
        profile_name=args.profile,
        device=args.device,
        corpus_mode=args.corpus_mode,
        tokenizer_path=args.tokenizer_path,
        repo_root=args.repo_root,
        guide_steps=args.guide_steps,
        steps_per_layer=args.steps_per_layer,
        polish_steps=args.polish_steps,
        lr=args.lr,
        seed=args.seed,
        out_md=args.out_md,
        out_json=args.out_json,
        write=args.write,
    )
    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        print(f"CereMorph {rec['guide_arch']} -> {rec['target_arch']} complete (WrongAcc == {rec['wrong_acc']})")
    return 0 if rec["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
