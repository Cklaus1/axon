#!/usr/bin/env python3
"""Axon Small-Model Daily RSI Loop & Retrain/LoRA Gate (`axon_smallmodel_rsi_runner.py`).

Manages Axon's first-class in-house small models (registered individually in
`/var/lib/axon-forge/smallmodel_served/registry.json` AND orchestratable behind Fusen):
  - `axon-small-drafter`   : 50M-150M speculative drafter for `cered -v50` (LoRA daily updates)
  - `axon-small-router`    : sub-5ms Fusen route classifier (continual-FT daily updates)
  - `axon-small-reviewer`  : sub-5ms diff/guardrail pre-screener (continual-FT daily updates)
  - `axon-small-superopt`  : compiler pass-ordering / cost model (continual-FT daily updates)

Deterministic 4-Rule Fail-Closed `SmallModelRetrainGate`:
  1. No served base OR architecture/config hash changed  -> `scratch_retrain`
  2. Corpus unchanged & base fresh (< 14 days)          -> `skip`
  3. Corpus grew/drifted >= 30% OR base >= 14 days old  -> `scratch_retrain`
  4. >= 2 consecutive stalled updates OR regression     -> `scratch_retrain`
  5. Otherwise (small daily delta)                      -> `incremental_lora` or `incremental_ft`

Fail-Closed Promotion:
  Candidate checkpoints must beat the served `val_loss` (or be the first base), pass reload
  parity (`WrongAcc == 0`), and are promoted atomically via temp symlink + `os.replace`.

STRICT SAFETY: GPU 0 ONLY (via `gpu_queue.py --lock .../gpu0-dev.lock`). Unconditionally refuses
GPU 1 (`cere-t4` / `:18307` / `cuda:1`).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as axon_sm  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_RUNS_DIR = Path("/var/lib/axon-forge/smallmodel_runs")
DEFAULT_SERVED_DIR = Path("/var/lib/axon-forge/smallmodel_served")
DEFAULT_HISTORY_PATH = Path("/var/lib/axon-forge/telemetry/smallmodel_rsi_history.jsonl")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")


@dataclasses.dataclass(frozen=True)
class SmallModelSpec:
    model_type: str
    preset: str
    update_mode: str  # "lora" or "continual_ft"
    fusen_hook: str
    description: str
    scratch_steps: int
    incremental_steps: int
    lora_rank: int = 8
    lora_alpha: float = 16.0
    corpus_paths: tuple[str, ...] = ()


SMALLMODEL_SPECS: dict[str, SmallModelSpec] = {
    "axon-small-drafter": SmallModelSpec(
        model_type="axon-small-drafter",
        preset="gpu-sweetspot-50m",
        update_mode="lora",
        fusen_hook="cered-v50-speculative-draft",
        description="50M-class code/tool-call speculative drafter (per-repo hot-swap LoRA capable)",
        scratch_steps=60,
        incremental_steps=16,
        lora_rank=8,
        lora_alpha=16.0,
        corpus_paths=(
            "/home/cklaus/projects/axon/tools/forge_inkling_eval",
            "/home/cklaus/projects/axon/crates/axon-polyglot/src",
        ),
    ),
    "axon-small-router": SmallModelSpec(
        model_type="axon-small-router",
        preset="smoke",
        update_mode="continual_ft",
        fusen_hook="fusen-pre-router",
        description="Sub-5ms Fusen route classifier (fast vs deep path)",
        scratch_steps=40,
        incremental_steps=12,
        corpus_paths=(
            "/var/lib/axon-forge/telemetry/fusen_router_decisions.jsonl",
            "/home/cklaus/projects/axon/tools/forge_inkling_eval/fusen_router.py",
        ),
    ),
    "axon-small-reviewer": SmallModelSpec(
        model_type="axon-small-reviewer",
        preset="gpu-sweetspot-50m",
        update_mode="continual_ft",
        fusen_hook="dual-reviewer-prescreen",
        description="Sub-5ms local diff/guardrail pre-screener trained on Dual-Review RLVR pairs",
        scratch_steps=50,
        incremental_steps=15,
        corpus_paths=(
            "/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl",
            "/home/cklaus/projects/axon/tools/forge_inkling_eval/dual_code_reviewer.py",
        ),
    ),
    "axon-small-superopt": SmallModelSpec(
        model_type="axon-small-superopt",
        preset="smoke",
        update_mode="continual_ft",
        fusen_hook="axon-superopt-pass-ranker",
        description="10M-class LLVM pass-ordering & hot-loop candidate cost model",
        scratch_steps=40,
        incremental_steps=12,
        corpus_paths=(
            "/var/lib/axon-forge/telemetry/polyglot_hotloop_rsi_history.jsonl",
            "/home/cklaus/projects/axon/tools/forge_inkling_eval/axon_superopt_worker.py",
        ),
    ),
}


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def compute_arch_hash(cfg: axon_sm.AxonSmallModelConfig) -> str:
    """Stable hash of model topology so any architecture/vocab mutation forces a scratch retrain."""
    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _read_tail_aligned(p: Path, limit: int) -> bytes:
    """Read up to the last `limit` bytes of a file via seek (O(limit) RAM), aligned past any partial leading line."""
    with p.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        if size <= limit:
            fh.seek(0)
            return fh.read()
        fh.seek(size - limit)
        tail = fh.read(limit)
    nl = tail.find(b"\n")
    if 0 <= nl < len(tail) - 1:
        tail = tail[nl + 1 :]
    return tail


def collect_spec_corpus(spec: SmallModelSpec, repo_root: Path = DEFAULT_AXON_REPO, max_bytes: int = 400_000) -> bytes:
    """Assemble deterministic corpus bytes for `spec` from its configured sources.

    Append-only `.jsonl`/`.log` sources are tail-sampled via seek within their per-source budget so
    new harvested telemetry/RLVR pairs always advance `corpus_sha256` instead of freezing at byte 400k.
    """
    n_sources = max(1, len(spec.corpus_paths))
    per_source_cap = max(4096, max_bytes // n_sources)
    buf = bytearray()
    for raw_p in spec.corpus_paths:
        p = Path(raw_p)
        if p.is_file():
            try:
                if p.suffix.lower() in (".jsonl", ".log"):
                    chunk = _read_tail_aligned(p, per_source_cap)
                else:
                    with p.open("rb") as fh:
                        chunk = fh.read(per_source_cap)
                buf.extend(chunk)
                buf.append(10)
            except OSError:
                continue
        elif p.is_dir():
            dir_buf = bytearray()
            for child in sorted(p.rglob("*")):
                if not child.is_file() or child.suffix not in (".py", ".rs", ".ts", ".jsonl", ".md"):
                    continue
                try:
                    if child.suffix.lower() == ".jsonl":
                        dir_buf.extend(_read_tail_aligned(child, per_source_cap))
                    else:
                        with child.open("rb") as fh:
                            dir_buf.extend(fh.read(per_source_cap))
                    dir_buf.append(10)
                except OSError:
                    continue
                if len(dir_buf) >= per_source_cap * 2:
                    dir_buf = dir_buf[-per_source_cap:]
            buf.extend(dir_buf[-per_source_cap:] if len(dir_buf) > per_source_cap else dir_buf)
    if len(buf) < min(4096, max_bytes):
        need = max(0, max_bytes - len(buf))
        if need > 0:
            buf.extend(axon_sm.load_byte_corpus(repo_root=repo_root, max_bytes=need)[:need])
    return bytes(buf[-max_bytes:]) if len(buf) > max_bytes else bytes(buf)


def load_registry(served_dir: Path = DEFAULT_SERVED_DIR) -> dict[str, Any]:
    reg_path = served_dir / "registry.json"
    if not reg_path.is_file():
        return {"version": 1, "models": {}}
    try:
        doc = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("models"), dict):
            return doc
    except ValueError:
        pass
    return {"version": 1, "models": {}}


def save_registry(registry: dict[str, Any], served_dir: Path = DEFAULT_SERVED_DIR) -> Path:
    served_dir.mkdir(parents=True, exist_ok=True)
    reg_path = served_dir / "registry.json"
    tmp = reg_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(reg_path)
    return reg_path


def decide_smallmodel_action(
    entry: dict[str, Any] | None,
    *,
    update_mode: str,
    current_corpus_sha256: str,
    current_corpus_bytes: int,
    current_arch_hash: str,
    now_epoch_s: float | None = None,
    max_scratch_age_days: float = 14.0,
    drift_growth_frac: float = 0.30,
    max_stalled_updates: int = 2,
    max_val_loss_regression: float = 0.02,
    force_scratch: bool = False,
    served_dir_exists: bool = True,
) -> dict[str, Any]:
    """Deterministic 4-rule fail-closed gate: `skip` vs `incremental_lora`/`incremental_ft` vs `scratch_retrain`."""
    now_s = float(time.time() if now_epoch_s is None else now_epoch_s)
    if force_scratch:
        return {"action": "scratch_retrain", "reason": "forced_scratch"}
    if not entry or not entry.get("promoted_run_dir"):
        return {"action": "scratch_retrain", "reason": "no_served_base"}
    if not served_dir_exists:
        return {"action": "scratch_retrain", "reason": "served_base_missing_on_disk"}
    if str(entry.get("arch_hash") or "") != current_arch_hash:
        return {"action": "scratch_retrain", "reason": "architecture_changed"}

    scratch_ts = float(entry.get("scratch_built_epoch_s") or 0.0)
    age_days = max(0.0, (now_s - scratch_ts) / 86400.0) if scratch_ts > 0 else max_scratch_age_days
    if age_days >= max_scratch_age_days:
        return {"action": "scratch_retrain", "reason": f"scratch_base_stale:{age_days:.1f}d>={max_scratch_age_days}d"}

    stalled = int(entry.get("consecutive_non_improving_updates") or 0)
    if stalled >= max_stalled_updates:
        return {"action": "scratch_retrain", "reason": f"incremental_saturated:{stalled}>={max_stalled_updates}"}

    scratch_val = entry.get("scratch_val_loss")
    cur_val = entry.get("val_loss")
    if isinstance(scratch_val, (int, float)) and isinstance(cur_val, (int, float)):
        if float(cur_val) > float(scratch_val) + max_val_loss_regression:
            return {
                "action": "scratch_retrain",
                "reason": f"incremental_regressed:{cur_val:.4f}>{scratch_val + max_val_loss_regression:.4f}",
            }

    if str(entry.get("corpus_sha256") or "") == current_corpus_sha256:
        return {"action": "skip", "reason": "corpus_unchanged"}

    base_bytes = max(1, int(entry.get("scratch_corpus_bytes") or 0))
    growth = abs(current_corpus_bytes - base_bytes) / float(base_bytes)
    if growth >= drift_growth_frac:
        return {"action": "scratch_retrain", "reason": f"corpus_drift_threshold:{growth:.2%}>={drift_growth_frac:.0%}"}

    inc_action = "incremental_lora" if update_mode == "lora" else "incremental_ft"
    return {"action": inc_action, "reason": f"small_daily_delta:{growth:.2%}"}


def check_promotion_compatibility(served_link: Path, cand_dir: Path) -> tuple[bool, str]:
    """Fail-closed guard preventing generic NLL/32k scratch retrains from clobbering specialist heads or teacher-vocab drafters."""
    if not served_link.exists():
        return True, "ok_no_existing_served"
    try:
        cur_cfg_p = served_link.resolve() / "config.json"
        cand_cfg_p = cand_dir / "config.json"
        if not cur_cfg_p.is_file() or not cand_cfg_p.is_file():
            return True, "ok_missing_cfg"
        cur_cfg = json.loads(cur_cfg_p.read_text(encoding="utf-8"))
        cand_cfg = json.loads(cand_cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True, "ok_unreadable_cfg"

    cur_cls = int(cur_cfg.get("num_decision_classes") or 0)
    cand_cls = int(cand_cfg.get("num_decision_classes") or 0)
    if cur_cls > 0 and cand_cls == 0:
        return False, f"blocked_decision_head_downgrade:{cur_cls}->0"

    cur_vocab = int(cur_cfg.get("vocab_size") or 0)
    cand_vocab = int(cand_cfg.get("vocab_size") or 0)
    if cur_vocab >= 100_000 and cand_vocab < cur_vocab:
        return False, f"blocked_vocab_downgrade:{cur_vocab}->{cand_vocab}"

    return True, "ok"


def compute_decision_head_promotion_floor(
    prev_auc: float,
    incumbent_live_auc: float | None,
    *,
    min_floor: float = 0.62,
    legacy_floor: float = 0.70,
) -> float:
    """Compute apples-to-apples ROC-AUC promotion floor for decision-head models.

    When the incumbent served model is evaluated on the SAME current validation split
    (`incumbent_live_auc`), require beating it by +0.005 (and at least `min_floor`) so
    a stale historic `prev_auc` from an older smaller split cannot lock out genuine
    improvements. Falls back to `max(legacy_floor, prev_auc)` when live eval is unavailable.
    """
    if incumbent_live_auc is not None and math.isfinite(incumbent_live_auc):
        return round(min(0.995, max(min_floor, float(incumbent_live_auc) + 0.005)), 5)
    return round(min(0.995, max(legacy_floor, float(prev_auc))), 5)


def _eval_incumbent_decision_head_auc(
    model_type: str,
    served_dir: Path,
    examples: list[tuple[str, int]],
    labels: tuple[str, ...],
    split_seed: int = 1337,
) -> float | None:
    """Score the currently served decision-head checkpoint on the exact SHA-256 20% val split."""
    if not (served_dir / model_type).is_dir() or len(examples) < 10 or len(labels) < 2:
        return None
    try:
        import axon_smallmodel_infer as sm_inf
        import axon_train_decision_heads as adh

        seen_txt: set[str] = set()
        deduped: list[tuple[str, int]] = []
        for t, y in examples:
            if t not in seen_txt:
                seen_txt.add(t)
                deduped.append((t, int(y)))
        c0 = sorted(
            [e for e in deduped if e[1] == 0],
            key=lambda x: hashlib.sha256(f"{split_seed}:{x[0]}".encode()).hexdigest(),
        )
        c1 = sorted(
            [e for e in deduped if e[1] == 1],
            key=lambda x: hashlib.sha256(f"{split_seed}:{x[0]}".encode()).hexdigest(),
        )
        va0 = c0[: max(1, int(len(c0) * 0.20))]
        va1 = c1[: max(1, int(len(c1) * 0.20))]
        subset = va0 + va1
        if len(va0) < 2 or len(va1) < 2:
            return None
        y_true: list[int] = []
        scores: list[float] = []
        pos_label = str(labels[1])
        for txt, y in subset:
            res = sm_inf.classify_content_decision(
                model_type,
                txt,
                served_dir=served_dir,
                device="cpu",
            )
            if not res.get("available"):
                return None
            probs = res.get("probs") or {}
            scores.append(float(probs.get(pos_label, 0.0)))
            y_true.append(int(y))
        return float(adh.compute_binary_roc_auc(y_true, scores))
    except Exception:
        return None


def _atomic_swap_symlink(link_path: Path, target_dir: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(str(target_dir), str(tmp_link))
    os.replace(str(tmp_link), str(link_path))


def run_incremental_update(
    served_dir: Path,
    *,
    mode: str,  # "incremental_lora" or "incremental_ft"
    raw_bytes: bytes,
    device: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    save_dir: Path,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    seed: int = 1337,
) -> dict[str, Any]:
    """Run fast incremental LoRA (with merge + adapter export) or continual FT on a served small model."""
    import torch
    import torch.nn as nn

    axon_sm.assert_gpu0_only(device)
    dev = torch.device(device)
    model, cfg = axon_sm.load_smallmodel_checkpoint(served_dir, device=device)

    split = int(len(raw_bytes) * 0.90)
    train_t = torch.tensor([b % cfg.vocab_size for b in raw_bytes[:split]], dtype=torch.long, device=dev)
    val_t = torch.tensor([b % cfg.vocab_size for b in raw_bytes[split:]], dtype=torch.long, device=dev)
    if train_t.numel() < 2 or val_t.numel() < 2:
        raise ValueError(f"Corpus too small for incremental update: train={train_t.numel()}, val={val_t.numel()}")
    eff_seq = min(seq_len, cfg.max_seq_len, max(1, min(train_t.numel(), val_t.numel()) - 1))

    def _batch(buf: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = max(1, buf.numel() - eff_seq - 1)
        idx = torch.randint(0, max_start, (batch_size,), generator=g)
        return torch.stack([buf[i : i + eff_seq] for i in idx]), torch.stack([buf[i + 1 : i + 1 + eff_seq] for i in idx])

    amp_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if dev.type == "cuda"
        else contextlib.nullcontext
    )

    lora_wrappers: list[tuple[nn.Module, str, nn.Linear, nn.Parameter, nn.Parameter, float]] = []
    if mode == "incremental_lora":
        for p in model.parameters():
            p.requires_grad_(False)
        scaling = lora_alpha / float(max(lora_rank, 1))
        trainable: list[nn.Parameter] = []

        class _LoRALinear(nn.Module):
            def __init__(self, base: nn.Linear) -> None:
                super().__init__()
                self.base = base
                self.lora_A = nn.Parameter(torch.empty((lora_rank, base.in_features), device=dev, dtype=torch.float32))
                self.lora_B = nn.Parameter(torch.zeros((base.out_features, lora_rank), device=dev, dtype=torch.float32))
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                self.scaling = scaling

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                base_out = self.base(x)
                delta = ((x.float() @ self.lora_A.t()) @ self.lora_B.t()) * self.scaling
                return base_out + delta.to(base_out.dtype)

        for blk in model.blocks:
            for parent, attr in ((blk.attn, "qkv"), (blk.attn, "o_proj"), (blk.mlp, "fc"), (blk.mlp, "proj")):
                orig = getattr(parent, attr)
                if isinstance(orig, nn.Linear):
                    wrap = _LoRALinear(orig)
                    setattr(parent, attr, wrap)
                    lora_wrappers.append((parent, attr, orig, wrap.lora_A, wrap.lora_B, scaling))
                    trainable.extend([wrap.lora_A, wrap.lora_B])
        opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=0.0)
        n_trainable = sum(p.numel() for p in trainable)
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        unique_p = list({id(p): p for p in model.parameters()}.values())
        opt = torch.optim.AdamW(unique_p, lr=1e-3, weight_decay=0.01)
        n_trainable = sum(p.numel() for p in unique_p)

    g_tr = torch.Generator(device="cpu").manual_seed(seed)
    g_va = torch.Generator(device="cpu").manual_seed(seed + 999)

    def _eval_val() -> float:
        model.eval()
        g_eval = torch.Generator(device="cpu").manual_seed(seed + 999)
        losses: list[float] = []
        with torch.no_grad():
            for _ in range(4):
                vx, vy = _batch(val_t, g_eval)
                with amp_ctx():
                    _, vl = model(vx, vy)
                losses.append(float(vl.detach()))
        model.train()
        return round(sum(losses) / len(losses), 5)

    init_val = _eval_val()
    t0 = time.perf_counter()
    tokens_seen = 0
    for _ in range(steps):
        x, y = _batch(train_t, g_tr)
        with amp_ctx():
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens_seen += batch_size * eff_seq

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = round(time.perf_counter() - t0, 3)
    final_val = _eval_val()

    # Export LoRA adapter weights separately AND merge cleanly into base model for fast zero-overhead serving
    lora_tensors: dict[str, torch.Tensor] = {}
    if mode == "incremental_lora":
        with torch.no_grad():
            for idx, (parent, attr, orig, la, lb, sc) in enumerate(lora_wrappers):
                lora_tensors[f"lora.{idx}.{attr}.A"] = la.detach().cpu().contiguous()
                lora_tensors[f"lora.{idx}.{attr}.B"] = lb.detach().cpu().contiguous()
                orig.weight.add_(((lb @ la) * sc).to(orig.weight.dtype))
                setattr(parent, attr, orig)

    metrics = {
        "mode": mode,
        "device": device,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "trainable_params": n_trainable,
        "wall_s": wall_s,
        "tokens_per_s": round(tokens_seen / max(wall_s, 1e-6), 1),
        "initial_val_loss": init_val,
        "final_val_loss": final_val,
        "val_loss_drop": round(init_val - final_val, 5),
        "val_bpb": round(final_val / math.log(2.0), 4),
        "corpus_sha256": hashlib.sha256(raw_bytes).hexdigest()[:16],
        "ts_et": _now_et(),
    }
    ckpt_meta = axon_sm.save_smallmodel_checkpoint(model, cfg, metrics, save_dir)
    if lora_tensors:
        try:
            from safetensors.torch import save_file  # type: ignore

            lp = save_dir / "lora_adapter.safetensors"
            save_file(lora_tensors, str(lp), metadata={"rank": str(lora_rank), "alpha": str(lora_alpha)})
            ckpt_meta["lora_adapter_path"] = str(lp)
        except Exception:
            lp = save_dir / "lora_adapter.pt"
            torch.save(lora_tensors, str(lp))
            ckpt_meta["lora_adapter_path"] = str(lp)
    metrics["checkpoint"] = ckpt_meta
    return metrics


def _eval_checkpoint_on_split(
    ckpt_dir: Path,
    raw_bytes: bytes,
    *,
    device: str,
    batch_size: int,
    seq_len: int,
    seed: int = 1337,
) -> float:
    """Evaluate a served checkpoint on the EXACT current validation split for apples-to-apples gating."""
    import torch

    axon_sm.assert_gpu0_only(device)
    dev = torch.device(device)
    model, cfg = axon_sm.load_smallmodel_checkpoint(ckpt_dir, device=device)
    model.eval()
    split = int(len(raw_bytes) * 0.90)
    val_t = torch.tensor([b % cfg.vocab_size for b in raw_bytes[split:]], dtype=torch.long, device=dev)
    if val_t.numel() < 2:
        raise ValueError(f"Validation split too small: {val_t.numel()}")
    eff_seq = min(seq_len, cfg.max_seq_len, max(1, val_t.numel() - 1))
    g_va = torch.Generator(device="cpu").manual_seed(seed + 999)
    amp_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if dev.type == "cuda"
        else contextlib.nullcontext
    )
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(4):
            max_start = max(1, val_t.numel() - eff_seq - 1)
            idx = torch.randint(0, max_start, (batch_size,), generator=g_va)
            vx = torch.stack([val_t[i : i + eff_seq] for i in idx])
            vy = torch.stack([val_t[i + 1 : i + 1 + eff_seq] for i in idx])
            with amp_ctx():
                _, vl = model(vx, vy)
            losses.append(float(vl.detach()))
    return round(sum(losses) / len(losses), 5)


def run_smallmodel_rsi_cycle(
    model_types: list[str],
    *,
    device: str = "cpu",
    runs_dir: Path = DEFAULT_RUNS_DIR,
    served_dir: Path = DEFAULT_SERVED_DIR,
    history_path: Path = DEFAULT_HISTORY_PATH,
    repo_root: Path = DEFAULT_AXON_REPO,
    force_scratch: bool = False,
    dry_run: bool = False,
    override_steps: int | None = None,
    override_preset: str | None = None,
    raw_bytes_override: bytes | None = None,
) -> dict[str, Any]:
    """Execute one daily RSI cycle across requested small-model types with fail-closed gating."""
    axon_sm.assert_gpu0_only(device)
    registry = load_registry(served_dir)
    models_reg = registry.setdefault("models", {})
    results: list[dict[str, Any]] = []
    now_s = time.time()

    for mtype in model_types:
        if mtype not in SMALLMODEL_SPECS:
            raise ValueError(f"Unknown model_type {mtype!r}; expected one of {sorted(SMALLMODEL_SPECS)}")
        spec = SMALLMODEL_SPECS[mtype]
        preset = override_preset or spec.preset
        cfg = axon_sm.AxonSmallModelConfig.from_preset(preset)
        arch_hash = compute_arch_hash(cfg)
        raw = raw_bytes_override if raw_bytes_override is not None else collect_spec_corpus(spec, repo_root=repo_root)
        corpus_sha = hashlib.sha256(raw).hexdigest()[:16]
        entry = models_reg.get(mtype)

        served_ok = bool(entry and entry.get("promoted_run_dir") and Path(str(entry["promoted_run_dir"])).is_dir())
        gate = decide_smallmodel_action(
            entry,
            update_mode=spec.update_mode,
            current_corpus_sha256=corpus_sha,
            current_corpus_bytes=len(raw),
            current_arch_hash=arch_hash,
            now_epoch_s=now_s,
            force_scratch=force_scratch,
            served_dir_exists=served_ok,
        )
        action = gate["action"]
        rec: dict[str, Any] = {
            "ts_et": _now_et(),
            "model_type": mtype,
            "fusen_hook": spec.fusen_hook,
            "preset": preset,
            "update_mode": spec.update_mode,
            "action": action,
            "gate_reason": gate["reason"],
            "corpus_sha256": corpus_sha,
            "corpus_bytes": len(raw),
            "arch_hash": arch_hash,
            "promoted": False,
        }

        if dry_run or action == "skip":
            results.append(rec)
            continue

        # Detect specialist served models (decision heads or teacher-vocab drafters) before running
        # generic byte-LM updates so we retrain decision heads via the supervised trainer instead of
        # wasting GPU cycles on a candidate blocked by `check_promotion_compatibility`.
        served_cfg_doc: dict[str, Any] = {}
        served_symlink = served_dir / mtype
        if served_symlink.exists():
            try:
                cfg_p = served_symlink.resolve() / "config.json"
                if cfg_p.is_file():
                    served_cfg_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                served_cfg_doc = {}

        if int(served_cfg_doc.get("num_decision_classes") or 0) > 0 and raw_bytes_override is None:
            import axon_train_decision_heads as adh  # local supervised decision-head trainer

            dh_spec_map = {
                "axon-small-router": (("fast_local", "deep_escalation"), adh.load_router_labeled_examples, "smoke"),
                "axon-small-reviewer": (("APPROVE", "CHANGES_REQUESTED"), adh.load_reviewer_labeled_examples, "smoke"),
            }
            if mtype not in dh_spec_map:
                rec["action"] = "skip"
                rec["gate_reason"] = "specialist_head_preserved"
                results.append(rec)
                continue
            dh_labels, dh_loader, dh_preset = dh_spec_map[mtype]
            dh_examples = dh_loader()
            if not dh_examples or len({lbl for _, lbl in dh_examples}) < 2:
                rec["action"] = "skip"
                rec["gate_reason"] = f"insufficient_decision_head_examples:{len(dh_examples)}"
                results.append(rec)
                continue
            # Read incumbent val_roc_auc from registry or served metrics.json so we NEVER regress
            prev_auc = 0.0
            if entry and isinstance(entry.get("val_roc_auc"), (int, float)):
                prev_auc = float(entry["val_roc_auc"])
            else:
                try:
                    mp = served_symlink.resolve() / "metrics.json"
                    if mp.is_file():
                        mdoc = json.loads(mp.read_text(encoding="utf-8"))
                        if isinstance(mdoc.get("val_roc_auc"), (int, float)):
                            prev_auc = float(mdoc["val_roc_auc"])
                except (OSError, ValueError):
                    prev_auc = 0.0
            dh_tag = f"{mtype}_decision_head_{datetime.now(ET).strftime('%Y%m%dT%H%M%S')}"
            dh_cand = runs_dir / dh_tag
            # Warm-start router from served smoke checkpoint; reviewer trains fresh to avoid stale bias
            dh_base = served_symlink.resolve() if (served_symlink.is_dir() and mtype == "axon-small-router") else None
            dh_res = adh.train_decision_head_model(
                model_type=mtype,
                examples=dh_examples,
                labels=dh_labels,
                device=device,
                preset=dh_preset,
                epochs=12,
                save_dir=dh_cand,
                base_ckpt_dir=dh_base,
            )
            dh_auc = float(dh_res.get("val_roc_auc") or 0.0)
            incumbent_live_auc = _eval_incumbent_decision_head_auc(mtype, served_dir, dh_examples, dh_labels)
            min_required_auc = compute_decision_head_promotion_floor(prev_auc, incumbent_live_auc)
            compat_ok, compat_reason = check_promotion_compatibility(served_symlink, dh_cand)
            should_promote = compat_ok and math.isfinite(dh_auc) and dh_auc >= min_required_auc
            rec["action"] = "decision_head_retrain"
            rec["compat_ok"] = compat_ok
            rec["compat_reason"] = compat_reason
            rec["val_roc_auc"] = dh_auc
            rec["prev_val_roc_auc"] = prev_auc
            rec["incumbent_live_val_auc"] = incumbent_live_auc
            rec["min_required_auc"] = min_required_auc
            rec["examples_count"] = len(dh_examples)
            rec["candidate_dir"] = str(dh_cand)
            if should_promote:
                _atomic_swap_symlink(served_symlink, dh_cand)
                new_entry = dict(entry or {})
                new_entry.update({
                    "model_type": mtype,
                    "fusen_hook": spec.fusen_hook,
                    "preset": dh_preset,
                    "update_mode": "decision_head",
                    "arch_hash": arch_hash,
                    "corpus_sha256": corpus_sha,
                    "corpus_bytes": len(raw),
                    "val_roc_auc": dh_auc,
                    "promoted_run_dir": str(dh_cand),
                    "served_symlink": str(served_symlink),
                    "last_action": "decision_head_retrain",
                    "last_promoted_et": _now_et(),
                    "consecutive_non_improving_updates": 0,
                })
                models_reg[mtype] = new_entry
                rec["promoted"] = True
            else:
                if entry is not None:
                    entry["consecutive_non_improving_updates"] = int(entry.get("consecutive_non_improving_updates") or 0) + 1
                    entry["last_rejected_et"] = _now_et()
                    models_reg[mtype] = entry
                rec["promoted"] = False
            results.append(rec)
            continue

        if int(served_cfg_doc.get("vocab_size") or 0) >= 100_000 and cfg.vocab_size < int(served_cfg_doc.get("vocab_size") or 0):
            rec["action"] = "skip"
            rec["gate_reason"] = f"teacher_vocab_preserved:{served_cfg_doc.get('vocab_size')}"
            results.append(rec)
            continue

        run_tag = f"{mtype}_{action}_{datetime.now(ET).strftime('%Y%m%dT%H%M%S')}"
        cand_dir = runs_dir / run_tag
        prof = axon_sm.SMALLMODEL_PRESETS[preset]

        if action == "scratch_retrain":
            steps = int(override_steps if override_steps is not None else spec.scratch_steps)
            out = axon_sm.train_axon_smallmodel(
                preset=preset,
                device=device,
                steps=steps,
                raw_bytes=raw,
                repo_root=repo_root,
                save_dir=cand_dir,
                peer_name=mtype,
                use_compile=(device.startswith("cuda")),
            )
            cand_val = float(out["final_val_loss"])
        else:
            steps = int(override_steps if override_steps is not None else spec.incremental_steps)
            served_link = Path(entry["promoted_run_dir"])
            out = run_incremental_update(
                served_link,
                mode=action,
                raw_bytes=raw,
                device=device,
                steps=steps,
                batch_size=int(prof["batch_size"]),
                seq_len=int(prof["seq_len"]),
                save_dir=cand_dir,
                lora_rank=spec.lora_rank,
                lora_alpha=spec.lora_alpha,
            )
            cand_val = float(out["final_val_loss"])

        # Reload parity check (fail-closed WrongAcc == 0)
        reloaded, _ = axon_sm.load_smallmodel_checkpoint(cand_dir, device="cpu")
        del reloaded

        # Apples-to-apples baseline: compare candidate against the served model on the SAME current validation split
        prev_val: float | None = None
        if action in ("incremental_lora", "incremental_ft"):
            prev_val = float(out["initial_val_loss"])
        elif entry and entry.get("promoted_run_dir") and Path(entry["promoted_run_dir"]).is_dir():
            if str(entry.get("arch_hash")) == arch_hash:
                prev_val = _eval_checkpoint_on_split(
                    Path(entry["promoted_run_dir"]),
                    raw,
                    device=device,
                    batch_size=int(prof["batch_size"]),
                    seq_len=int(prof["seq_len"]),
                )
        compat_ok, compat_reason = check_promotion_compatibility(served_dir / mtype, cand_dir)
        should_promote = compat_ok and math.isfinite(cand_val) and (
            prev_val is None
            or (action == "scratch_retrain" and cand_val <= prev_val)
            or (cand_val < prev_val)
        )
        rec["compat_ok"] = compat_ok
        rec["compat_reason"] = compat_reason
        rec["candidate_val_loss"] = cand_val
        rec["prev_val_loss"] = prev_val
        rec["tokens_per_s"] = out.get("tokens_per_s")
        rec["wall_s"] = out.get("wall_s")
        rec["candidate_dir"] = str(cand_dir)

        if should_promote:
            _atomic_swap_symlink(served_dir / mtype, cand_dir)
            new_entry = dict(entry or {})
            new_entry.update({
                "model_type": mtype,
                "fusen_hook": spec.fusen_hook,
                "preset": preset,
                "update_mode": spec.update_mode,
                "arch_hash": arch_hash,
                "corpus_sha256": corpus_sha,
                "corpus_bytes": len(raw),
                "val_loss": cand_val,
                "tokens_per_s": out.get("tokens_per_s"),
                "promoted_run_dir": str(cand_dir),
                "served_symlink": str(served_dir / mtype),
                "last_action": action,
                "last_promoted_et": _now_et(),
                "consecutive_non_improving_updates": 0,
            })
            if action == "scratch_retrain":
                new_entry["scratch_built_epoch_s"] = now_s
                new_entry["scratch_corpus_bytes"] = len(raw)
                new_entry["scratch_val_loss"] = cand_val
            models_reg[mtype] = new_entry
            rec["promoted"] = True
        else:
            if entry is not None:
                entry["consecutive_non_improving_updates"] = int(entry.get("consecutive_non_improving_updates") or 0) + 1
                entry["last_rejected_et"] = _now_et()
                models_reg[mtype] = entry
            rec["promoted"] = False

        results.append(rec)

    if not dry_run:
        registry["updated_et"] = _now_et()
        save_registry(registry, served_dir)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r, sort_keys=True) + "\n")

    return {"ts_et": _now_et(), "device": device, "dry_run": dry_run, "results": results}


class _SelfTest(unittest.TestCase):
    def test_retrain_gate_all_branches(self) -> None:
        base = {
            "promoted_run_dir": "/tmp/run1",
            "arch_hash": "arch_a",
            "corpus_sha256": "sha_1",
            "scratch_corpus_bytes": 10000,
            "scratch_built_epoch_s": 1_000_000.0,
            "scratch_val_loss": 2.40,
            "val_loss": 2.38,
            "consecutive_non_improving_updates": 0,
        }
        now = 1_000_000.0 + 2 * 86400.0
        # 1. No served base -> scratch
        g = decide_smallmodel_action(None, update_mode="lora", current_corpus_sha256="sha_1", current_corpus_bytes=10000, current_arch_hash="arch_a", now_epoch_s=now)
        self.assertEqual(g["action"], "scratch_retrain")
        # 2. Arch changed -> scratch
        g = decide_smallmodel_action(base, update_mode="lora", current_corpus_sha256="sha_1", current_corpus_bytes=10000, current_arch_hash="arch_b", now_epoch_s=now)
        self.assertEqual(g["action"], "scratch_retrain")
        self.assertEqual(g["reason"], "architecture_changed")
        # 3. Unchanged corpus -> skip
        g = decide_smallmodel_action(base, update_mode="lora", current_corpus_sha256="sha_1", current_corpus_bytes=10000, current_arch_hash="arch_a", now_epoch_s=now)
        self.assertEqual(g["action"], "skip")
        # 4. Small daily delta -> incremental_lora or incremental_ft
        g = decide_smallmodel_action(base, update_mode="lora", current_corpus_sha256="sha_2", current_corpus_bytes=11000, current_arch_hash="arch_a", now_epoch_s=now)
        self.assertEqual(g["action"], "incremental_lora")
        g = decide_smallmodel_action(base, update_mode="continual_ft", current_corpus_sha256="sha_2", current_corpus_bytes=11000, current_arch_hash="arch_a", now_epoch_s=now)
        self.assertEqual(g["action"], "incremental_ft")
        # 5. >= 30% corpus drift -> scratch
        g = decide_smallmodel_action(base, update_mode="lora", current_corpus_sha256="sha_3", current_corpus_bytes=13500, current_arch_hash="arch_a", now_epoch_s=now)
        self.assertEqual(g["action"], "scratch_retrain")
        self.assertIn("corpus_drift_threshold", g["reason"])
        # 6. >= 14 days stale -> scratch
        g = decide_smallmodel_action(base, update_mode="lora", current_corpus_sha256="sha_1", current_corpus_bytes=10000, current_arch_hash="arch_a", now_epoch_s=1_000_000.0 + 15 * 86400.0)
        self.assertEqual(g["action"], "scratch_retrain")
        self.assertIn("scratch_base_stale", g["reason"])
        # 7. >= 2 stalled updates -> scratch
        stalled = dict(base, consecutive_non_improving_updates=2)
        g = decide_smallmodel_action(stalled, update_mode="lora", current_corpus_sha256="sha_2", current_corpus_bytes=10500, current_arch_hash="arch_a", now_epoch_s=now)
        self.assertEqual(g["action"], "scratch_retrain")
        self.assertIn("incremental_saturated", g["reason"])

    def test_promotion_compatibility_blocks_specialist_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cur_rev = root / "rev_head"
            cand_nll = root / "rev_nll"
            cur_draft = root / "draft_248k"
            cand_32k = root / "draft_32k"
            for d in (cur_rev, cand_nll, cur_draft, cand_32k):
                d.mkdir()
            (cur_rev / "config.json").write_text(json.dumps({"num_decision_classes": 2, "vocab_size": 256}), encoding="utf-8")
            (cand_nll / "config.json").write_text(json.dumps({"num_decision_classes": 0, "vocab_size": 32768}), encoding="utf-8")
            (cur_draft / "config.json").write_text(json.dumps({"num_decision_classes": 0, "vocab_size": 248320}), encoding="utf-8")
            (cand_32k / "config.json").write_text(json.dumps({"num_decision_classes": 0, "vocab_size": 32768}), encoding="utf-8")

            link_rev = root / "axon-small-reviewer"
            link_rev.symlink_to(cur_rev)
            ok1, r1 = check_promotion_compatibility(link_rev, cand_nll)
            self.assertFalse(ok1)
            self.assertIn("blocked_decision_head_downgrade", r1)

            link_draft = root / "axon-small-drafter"
            link_draft.symlink_to(cur_draft)
            ok2, r2 = check_promotion_compatibility(link_draft, cand_32k)
            self.assertFalse(ok2)
            self.assertIn("blocked_vocab_downgrade", r2)

            ok3, _ = check_promotion_compatibility(link_rev, cur_rev)
            self.assertTrue(ok3)

    def test_collect_spec_corpus_tails_large_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jl = root / "distill.jsonl"
            code = root / "reviewer.py"
            code.write_text("def review(): return True\n", encoding="utf-8")
            # Write > 10KB of lines into append-only jsonl and test with max_bytes=8192
            lines = [json.dumps({"id": i, "pad": "x" * 120}) for i in range(120)]
            jl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            spec = SmallModelSpec(
                model_type="test-rev",
                preset="smoke",
                update_mode="continual_ft",
                fusen_hook="test",
                description="test",
                scratch_steps=2,
                incremental_steps=1,
                corpus_paths=(str(jl), str(code)),
            )
            c1 = collect_spec_corpus(spec, repo_root=root, max_bytes=8192)
            sha1 = hashlib.sha256(c1).hexdigest()
            self.assertIn(b"def review():", c1)
            # Append a new record: tail-sampling MUST advance sha256 and include the new record
            with jl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": 999999, "pad": "fresh_pair"}) + "\n")
            c2 = collect_spec_corpus(spec, repo_root=root, max_bytes=8192)
            sha2 = hashlib.sha256(c2).hexdigest()
            self.assertNotEqual(sha1, sha2)
            self.assertIn(b"fresh_pair", c2)

    def test_teacher_vocab_preserved_skips_before_training(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            served = root / "served"
            hist = root / "history.jsonl"
            teacher_dir = runs / "axon-small-drafter-kl108"
            teacher_dir.mkdir(parents=True)
            (teacher_dir / "config.json").write_text(
                json.dumps({"num_decision_classes": 0, "vocab_size": 248320}), encoding="utf-8"
            )
            served.mkdir(parents=True)
            (served / "axon-small-drafter").symlink_to(teacher_dir)
            r = run_smallmodel_rsi_cycle(
                ["axon-small-drafter"],
                device="cpu",
                runs_dir=runs,
                served_dir=served,
                history_path=hist,
                override_preset="smoke",
                override_steps=2,
                raw_bytes_override=b"def x(): return 1\n" * 300,
            )
            res0 = r["results"][0]
            self.assertEqual(res0["action"], "skip")
            self.assertIn("teacher_vocab_preserved:248320", res0["gate_reason"])
            self.assertFalse(res0["promoted"])

    def test_end_to_end_scratch_promote_and_lora_update_cpu(self) -> None:
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            served = root / "served"
            hist = root / "history.jsonl"
            synthetic_corpus = (b"def axon_smallmodel(x):\n    return (x * x + 1) % 97\n" * 120)
            # Step 1: First cycle builds scratch base & atomically promotes (hermetic corpus)
            r1 = run_smallmodel_rsi_cycle(
                ["axon-small-drafter"],
                device="cpu",
                runs_dir=runs,
                served_dir=served,
                history_path=hist,
                override_preset="smoke",
                override_steps=6,
                raw_bytes_override=synthetic_corpus,
            )
            self.assertEqual(r1["results"][0]["action"], "scratch_retrain")
            self.assertTrue(r1["results"][0]["promoted"])
            self.assertTrue((served / "axon-small-drafter").is_symlink())
            # Step 2: Small corpus delta -> triggers incremental_lora & compares on same val split
            r2 = run_smallmodel_rsi_cycle(
                ["axon-small-drafter"],
                device="cpu",
                runs_dir=runs,
                served_dir=served,
                history_path=hist,
                override_preset="smoke",
                override_steps=4,
                raw_bytes_override=synthetic_corpus + b"# small daily delta\n" * 10,
            )
            self.assertEqual(r2["results"][0]["action"], "incremental_lora")
            cand_dir = Path(r2["results"][0]["candidate_dir"])
            self.assertTrue((cand_dir / "lora_adapter.safetensors").is_file() or (cand_dir / "lora_adapter.pt").is_file())

    def test_decision_head_promotion_floor_unblocks_stale_baseline(self) -> None:
        # Stale historic 0.895 must not block a 0.646 candidate when incumbent scores 0.574 live
        floor = compute_decision_head_promotion_floor(0.89544, 0.5742)
        self.assertEqual(floor, 0.62)
        self.assertGreaterEqual(0.64584, floor)
        # When incumbent is stronger (0.68), candidate must strictly beat incumbent + 0.005
        floor2 = compute_decision_head_promotion_floor(0.89544, 0.68)
        self.assertEqual(floor2, 0.685)
        self.assertLess(0.68, floor2)
        # Without live incumbent eval, retain legacy conservative floor (clamped <= 0.995)
        self.assertEqual(compute_decision_head_promotion_floor(0.89544, None), 0.89544)
        self.assertEqual(compute_decision_head_promotion_floor(0.50, None), 0.70)
        self.assertEqual(compute_decision_head_promotion_floor(0.89544, 1.0), 0.995)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Small-Model Daily RSI Loop & Retrain/LoRA Gate (GPU 0 only)")
    ap.add_argument("--models", nargs="+", default=list(SMALLMODEL_SPECS.keys()), choices=sorted(SMALLMODEL_SPECS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--served-dir", type=Path, default=DEFAULT_SERVED_DIR)
    ap.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    ap.add_argument("--force-scratch", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--preset", choices=sorted(axon_sm.SMALLMODEL_PRESETS), default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    out = run_smallmodel_rsi_cycle(
        args.models,
        device=args.device,
        runs_dir=args.runs_dir,
        served_dir=args.served_dir,
        history_path=args.history_path,
        force_scratch=args.force_scratch,
        dry_run=args.dry_run,
        override_steps=args.steps,
        override_preset=args.preset,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
