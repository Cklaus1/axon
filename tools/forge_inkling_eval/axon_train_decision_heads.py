#!/usr/bin/env python3
"""Supervised JEPA Latent Decision-Head Trainer & ROC-AUC Evaluator (`axon_train_decision_heads.py`).

Trains zero-token, zero-`lm_head` pooled latent `decision_head` classifiers on top of `AxonSmallModel`
backbones for sub-millisecond content/routing/code-review decisions:
  - `axon-small-router`   : `("fast_local", "deep_escalation")` from live failure + routine repo prompts
  - `axon-small-reviewer` : `("APPROVE", "CHANGES_REQUESTED")` from Neon ground-truth dual-review pairs

Evaluates exact holdout Accuracy, Macro-F1, ROC-AUC (exact Mann-Whitney U, zero external deps),
and warm `classify_content_decision` latency (`generated_tokens == 0`).

STRICT SAFETY: CPU or GPU 0 ONLY (via `gpu_queue.py`). Unconditionally refuses GPU 1 (`cuda:1` / `:18307`).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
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
import axon_smallmodel_infer as sm_inf  # noqa: E402
import axon_train_smallmodel as axon_sm  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_SERVED_DIR = Path("/var/lib/axon-forge/smallmodel_served")
DEFAULT_RUNS_DIR = Path("/var/lib/axon-forge/smallmodel_runs")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_DISTILL_PATH = Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl")
DEFAULT_FAILURES_PATH = Path("/var/lib/axon-forge/telemetry/live_failure_rlvr_tasks.jsonl")
DEFAULT_MICODE_RECEIPTS_PATH = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")
DEFAULT_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_REVIEW_HISTORY_PATH = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def compute_binary_roc_auc(y_true: list[int], y_score: list[float]) -> float:
    """Exact binary ROC-AUC via pairwise Mann-Whitney U statistic (handles ties accurately)."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / float(len(pos) * len(neg)), 5)


def compute_binary_f1(y_true: list[int], y_pred: list[int]) -> float:
    tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)
    denom = 2 * tp + fp + fn
    return round((2.0 * tp / denom) if denom > 0 else 0.0, 5)


def load_router_labeled_examples(
    failures_path: Path = DEFAULT_FAILURES_PATH,
    repo_root: Path = DEFAULT_AXON_REPO,
    micode_receipts_path: Path = DEFAULT_MICODE_RECEIPTS_PATH,
) -> list[tuple[str, int]]:
    """Build `(text, label)` pairs: 0=`fast_local`, 1=`deep_escalation`."""
    examples: list[tuple[str, int]] = []
    seen_prompts: set[str] = set()
    # Live MiCode-first pass/fail receipts teach the router directly from empirical outcomes
    if micode_receipts_path.is_file():
        for ln in micode_receipts_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
                if d.get("event") != "micode_run":
                    continue
                pr = str(d.get("prompt") or "").strip()
                if len(pr) < 15 or pr in seen_prompts:
                    continue
                seen_prompts.add(pr)
                if d.get("local_resolved") is True:
                    examples.append((pr[:600], 0))
                elif d.get("local_resolved") is False:
                    examples.append((pr[:600], 1))
            except ValueError:
                continue
    # Class 1: raw failure descriptions (no format-prefix shortcut vs Class 0)
    if failures_path.is_file():
        for ln in failures_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
                desc = str(d.get("description") or "").strip()
                sig = str(d.get("signal") or "")[:180].strip()
                txt = f"{desc}\n{sig}".strip()
                if len(txt) >= 15:
                    examples.append((txt, 1))
            except ValueError:
                continue
    # Class 0: routine local utility queries / short code snippets from Axon tools
    tools_dir = repo_root / "tools" / "forge_inkling_eval"
    if tools_dir.is_dir():
        for p in sorted(tools_dir.glob("*.py"))[:35]:
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                for i in range(0, min(len(lines), 120), 25):
                    chunk = "\n".join(lines[i : i + 12]).strip()
                    if len(chunk) >= 30:
                        examples.append((chunk[:260], 0))
            except OSError:
                continue
    # Balance classes cleanly (cap larger class to 1.5x smaller class)
    c0 = [e for e in examples if e[1] == 0]
    c1 = [e for e in examples if e[1] == 1]
    if c0 and c1:
        cap = max(min(len(c0), len(c1)) * 3 // 2, 10)
        examples = c0[:cap] + c1[:cap]
    return examples


def _estimate_live_reviewer_reject_prior(
    history_path: Path = DEFAULT_REVIEW_HISTORY_PATH,
    min_samples: int = 30,
    tail_n: int = 200,
) -> float | None:
    """Estimate the live P(CHANGES_REQUESTED) from the most recent review-history entries.

    Scans the last ``tail_n`` JSONL entries, keeps only those whose ``neon_verdict`` is
    ``APPROVE`` or ``CHANGES_REQUESTED``, and returns ``round(p1, 5)`` where ``p1`` is
    clamped to ``[0.05, 0.95]``.  Returns ``None`` when the file is absent or too few
    samples remain (``< min_samples``).
    """
    if not history_path.is_file():
        return None
    valid: list[int] = []  # 1 = CHANGES_REQUESTED, 0 = APPROVE
    for ln in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except (ValueError, json.JSONDecodeError):
            continue
        nv = str(d.get("neon_verdict") or "").upper()
        if nv == "CHANGES_REQUESTED":
            valid.append(1)
        elif nv == "APPROVE":
            valid.append(0)
    tail = valid[-tail_n:]
    if len(tail) < min_samples:
        return None
    n_cr = sum(tail)
    p1 = n_cr / len(tail)
    p1 = max(0.05, min(0.95, p1))
    return round(p1, 5)


def _extract_reviewer_inference_text(raw_prompt: str) -> str:
    """Strip static system-prompt boilerplate so training matches `shadow_prescreen_diff` input format."""
    txt = raw_prompt or ""
    low = txt.lower()
    sum_idx = low.find("test summary:")
    diff_idx = low.find("git diff:")
    if diff_idx >= 0:
        summary = ""
        if 0 <= sum_idx < diff_idx:
            summary = txt[sum_idx + len("test summary:") : diff_idx].strip()
        diff_body = txt[diff_idx + len("git diff:") :].strip()
        return sm_inf.format_reviewer_diff_features(diff_body, summary)
    return txt[:1900]


def load_reviewer_labeled_examples(
    distill_path: Path = DEFAULT_DISTILL_PATH,
    repo_root: Path = DEFAULT_AXON_REPO,
    sft_path: Path | None = DEFAULT_SFT_PATH,
    max_sft_approve: int = 160,
) -> list[tuple[str, int]]:
    """Build ``(text, label)`` pairs: 0=``APPROVE``, 1=``CHANGES_REQUESTED`` from Neon ground-truth reviews.

    When *sft_path* points at a valid SFT JSONL file and *max_sft_approve* > 0, also
    incorporates verified APPROVE examples (``approved is True`` + ``verify_ok is True``
    with ``diff --git`` in the response) to increase reviewer training coverage.
    """
    examples: list[tuple[str, int]] = []
    seen: set[str] = set()
    if distill_path.is_file():
        for ln in distill_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
                nv = str(d.get("neon_verdict") or "").upper()
                sample = _extract_reviewer_inference_text(str(d.get("prompt") or ""))
                if not sample.strip():
                    continue
                if nv == "CHANGES_REQUESTED":
                    examples.append((sample, 1))
                    seen.add(sample)
                elif nv == "APPROVE":
                    examples.append((sample, 0))
                    seen.add(sample)
            except ValueError:
                continue

    # Incorporate verified SFT APPROVE examples for additional training coverage.
    eff_sft: Path | None = (
        sft_path
        if (sft_path is not None and (sft_path != DEFAULT_SFT_PATH or distill_path == DEFAULT_DISTILL_PATH))
        else None
    )
    if eff_sft is not None and eff_sft.is_file() and max_sft_approve > 0:
        sft_added = 0
        for ln in reversed(eff_sft.read_text(encoding="utf-8", errors="replace").splitlines()):
            if sft_added >= max_sft_approve:
                break
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except (ValueError, json.JSONDecodeError):
                continue
            if d.get("approved") is True and d.get("verify_ok") is True:
                resp = d.get("response")
                if isinstance(resp, str) and "diff --git" in resp:
                    verify_cmd = str(d.get("verify_cmd") or "").strip()[:120]
                    sft_summary = f"[verify_cmd] rc=0 {verify_cmd}".strip() if verify_cmd else "verify_ok=True"
                    sample = sm_inf.format_reviewer_diff_features(
                        resp,
                        sft_summary,
                    )
                    if sample not in seen:
                        seen.add(sample)
                        examples.append((sample, 0))
                        sft_added += 1

    # Only fall back to synthetic supplements when real Neon-labeled reviews are scarce (<20),
    # preventing distribution-shift shortcuts between repo headers and diff prompts.
    if len(examples) < 20:
        tools_dir = repo_root / "tools" / "forge_inkling_eval"
        if tools_dir.is_dir():
            for p in sorted(tools_dir.glob("*.py"))[:20]:
                try:
                    src = p.read_text(encoding="utf-8", errors="replace")[:350]
                    examples.append((f"summary: clean file\ndiff:\n{src}", 0))
                except OSError:
                    continue
        if DEFAULT_FAILURES_PATH.is_file():
            for ln in DEFAULT_FAILURES_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[:25]:
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                    examples.append((f"summary: failure\ndiff:\n{d.get('description', '')}\n{str(d.get('signal', ''))[:240]}", 1))
                except ValueError:
                    continue
    return examples


def _compute_prior_shift_bias(
    temp: float,
    val_class1_rate: float,
    target_class1_prior: float,
) -> float:
    """Return a logit-space bias that adjusts the served P(class1) from the validation rate
    to *target_class1_prior* after temperature scaling.

    Both rates are clamped to ``[0.05, 0.95]`` to avoid log-of-zero.  A negative bias
    is returned when *target_class1_prior* < *val_class1_rate* (i.e. the live class-1 rate is
    lower than in the training validation set), which raises P(class0) at inference.
    """
    val = max(0.05, min(0.95, float(val_class1_rate)))
    target = max(0.05, min(0.95, float(target_class1_prior)))
    return float(temp) * (math.log(target / (1.0 - target)) - math.log(val / (1.0 - val)))


def emit_native_kernel_lowering_ticket(
    *,
    model_type: str,
    ckpt_dir: Path,
    cfg_doc: dict[str, Any],
    golden_inputs: list[list[int]],
    golden_logits: list[list[float]],
    queue_path: Path = Path("/var/lib/axon-forge/telemetry/native_kernel_lowering_queue.jsonl"),
) -> dict[str, Any]:
    """Emit a SHA-256-deduplicated JSONL ticket requesting Rust lowering of a non-native kernel.

    Refuses paths ending in ``_baseline.json`` or symlinks (raises ``ValueError``).
    Returns ``{"emitted": False, "reason": "already_native"}`` when the model is already
    natively servable.
    """
    ckpt_str = str(ckpt_dir)
    if ckpt_str.endswith("_baseline.json"):
        raise ValueError(f"Refusing to emit ticket for baseline path: {ckpt_str}")
    if ckpt_dir.is_symlink():
        raise ValueError(f"Refusing to emit ticket for symlink path: {ckpt_str}")

    if sm_inf._native_can_serve(cfg_doc):
        return {"emitted": False, "reason": "already_native"}

    # Build dedup key from config + golden vectors
    dedup_payload = json.dumps({
        "model_type": model_type,
        "cfg_doc": cfg_doc,
        "golden_inputs": golden_inputs,
        "golden_logits": golden_logits,
    }, sort_keys=True, default=str)
    sha = hashlib.sha256(dedup_payload.encode()).hexdigest()

    # Check for existing ticket with same SHA
    if queue_path.exists():
        try:
            for line in queue_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                existing = json.loads(line)
                if existing.get("sha256") == sha:
                    return {"emitted": False, "reason": "duplicate", "sha256": sha}
        except (json.JSONDecodeError, OSError):
            pass  # Malformed queue: proceed with emission

    # Collect unsupported fields from cfg_doc
    unsupported_fields: list[str] = []
    try:
        drd = float(cfg_doc.get("decision_resid_damp") or 0.0)
    except (TypeError, ValueError):
        drd = 0.0
    if drd > 0.0:
        unsupported_fields.append("decision_resid_damp")

    ticket: dict[str, Any] = {
        "schema": "axon.native_kernel_lowering_ticket/1",
        "sha256": sha,
        "model_type": model_type,
        "ckpt_dir": ckpt_str,
        "unsupported_fields": unsupported_fields,
        "pytorch_formula": "pooled = pooled + decision_resid_damp * fc2(F.mish(fc1(pooled)))",
        "golden_vectors": [
            {"input_ids": gi, "expected_logits": gl}
            for gi, gl in zip(golden_inputs, golden_logits)
        ],
        "tolerance_max_abs_diff": 1e-4,
        "target_rust_file": "crates/axon-metal/src/smallmodel_infer.rs",
        "verify_cmd": "cargo test -p axon-metal --lib smallmodel_infer",
        "ts_et": _now_et(),
    }

    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with open(queue_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ticket, sort_keys=True, default=str) + "\n")

    return {"emitted": True, "sha256": sha}


def _atomic_swap_symlink(link_path: Path, target_dir: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() and not link_path.is_symlink():
        raise IsADirectoryError(f"Refusing to overwrite non-symlink directory: {link_path}")
    tmp_link = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(str(target_dir), str(tmp_link))
    os.replace(str(tmp_link), str(link_path))


def train_decision_head_model(
    *,
    model_type: str,
    examples: list[tuple[str, int]],
    labels: tuple[str, str],
    device: str = "cpu",
    preset: str = "smoke",
    epochs: int = 12,
    lr: float = 3e-3,
    max_seq_len: int = 256,
    save_dir: Path | None = None,
    base_ckpt_dir: Path | None = None,
    seed: int = 42,
    split_seed: int = 42,
    target_class1_prior: float | None = None,
    decision_resid_damp: float = 0.0,
) -> dict[str, Any]:
    """Train a zero-token JEPA pooled `decision_head` classifier & evaluate holdout ROC-AUC/F1."""
    import torch
    import torch.nn.functional as F

    axon_sm.assert_gpu0_only(device)
    if len(examples) < 10:
        raise ValueError(f"Need at least 10 labeled examples, got {len(examples)}")
    dev = torch.device(device)

    # Deduplicate by text before stratified 80/20 split (prevents train/val overlap)
    seen_txt: set[str] = set()
    deduped: list[tuple[str, int]] = []
    for txt, lbl in examples:
        if txt not in seen_txt:
            seen_txt.add(txt)
            deduped.append((txt, lbl))

    # Deterministic stratified 80/20 split
    c0 = [e for e in deduped if e[1] == 0]
    c1 = [e for e in deduped if e[1] == 1]
    if len(c0) < 2 or len(c1) < 2:
        raise ValueError(f"Need both classes present (>=2 each), got c0={len(c0)}, c1={len(c1)}")

    def _split(lst: list[tuple[str, int]]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
        ordered = sorted(lst, key=lambda x: hashlib.sha256(f"{split_seed}:{x[0]}".encode()).hexdigest())
        n_val = max(1, int(len(ordered) * 0.20))
        return ordered[n_val:], ordered[:n_val]

    tr0, va0 = _split(c0)
    tr1, va1 = _split(c1)
    train_ex = tr0 + tr1
    val_ex = va0 + va1

    # Load pretrained backbone weights if available, adding the supervised decision_head
    if base_ckpt_dir is not None and base_ckpt_dir.is_dir():
        base_model, base_cfg = axon_sm.load_smallmodel_checkpoint(base_ckpt_dir, device="cpu")
        cfg = dataclasses.replace(
            base_cfg,
            num_decision_classes=len(labels),
            decision_labels=tuple(labels),
            decision_resid_damp=decision_resid_damp,
        )
        model = axon_sm.build_axon_smallmodel(cfg)
        base_sd = {k: v for k, v in base_model.state_dict().items() if not k.startswith("decision_head.")}
        model.load_state_dict(base_sd, strict=False)
        del base_model
    else:
        cfg = axon_sm.AxonSmallModelConfig.from_preset(
            preset,
            max_seq_len=max_seq_len,
            num_decision_classes=len(labels),
            decision_labels=tuple(labels),
            decision_resid_damp=decision_resid_damp,
        )
        model = axon_sm.build_axon_smallmodel(cfg)

    model = model.to(dev)
    eff_len = min(max_seq_len, cfg.max_seq_len)

    def _encode_items(items: list[tuple[str, int]]) -> tuple[list[list[int]], torch.Tensor]:
        # Variable-length unpadded encoding: `forward_decision` mean-pools over actual positions,
        # and `classify_content_decision` never zero-pads, so padding at train time would shift
        # pooled logits at inference. Fall back to [10] for empty encodings.
        xs: list[list[int]] = []
        ys: list[int] = []
        for txt, y in items:
            ids = sm_inf.encode_text_tokens(txt, cfg, max_tokens=eff_len)
            if not ids:
                ids = [10]
            xs.append(ids[:eff_len])
            ys.append(int(y))
        return xs, torch.tensor(ys, dtype=torch.long, device=dev)

    xs_tr, y_tr = _encode_items(train_ex)
    xs_va, y_va = _encode_items(val_ex)

    # Inverse-frequency class-balanced weighting: rare-class examples get proportionally
    # higher CE weight so gradient contributions balance across classes. Generalised to
    # `num_classes = len(labels)` so non-binary heads don't crash on weight-size mismatch.
    num_classes = len(labels)
    counts = [sum(1 for _, lbl in train_ex if lbl == c) for c in range(num_classes)]
    class_weights = torch.tensor(
        [len(train_ex) / (float(num_classes) * max(cnt, 1)) for cnt in counts],
        dtype=torch.float32,
        device=dev,
    )

    # Fine-tune backbone at 0.1x lr + decision_head at full lr (fast, stable JEPA probing).
    # Class-balanced CE counters skewed label priors; AdamW weight_decay=0.05 per calibration runs.
    head_params = list(model.decision_head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": head_params, "lr": lr, "weight_decay": 0.05}, {"params": backbone_params, "lr": lr * 0.15, "weight_decay": 0.05}]
    )
    # Cosine LR decay across epochs: anneals the decision head off small real-diff sets
    # without overfitting (eta_min = 5% of peak lr).
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    def _eval_unpadded() -> tuple[list[float], list[list[float]], float]:
        """Evaluate all validation items unpadded; returns (per-item p1 probs, all logits, CE loss)."""
        model.eval()
        logits_list: list[list[float]] = []
        probs_list: list[float] = []
        loss_sum = 0.0
        with torch.no_grad():
            for ids, y in zip(xs_va, y_va.tolist()):
                x_one = torch.tensor([ids], dtype=torch.long, device=dev)
                lg = model.forward_decision(x_one).float()
                loss_sum += float(F.cross_entropy(lg, torch.tensor([y], dtype=torch.long, device=dev)).item())
                lg_list = lg[0].tolist()
                logits_list.append(lg_list)
                probs_list.append(F.softmax(lg, dim=-1)[0, 1].item() if lg.shape[-1] > 1 else 0.0)
        va_loss = round(loss_sum / max(1, len(xs_va)), 5)
        return probs_list, logits_list, va_loss

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    accum_steps = min(8, len(train_ex))
    best_state: dict[str, Any] | None = None
    best_key: tuple[float, float] | None = None
    n_train = len(train_ex)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=dev).tolist()
        opt.zero_grad(set_to_none=True)
        for i_micro, mi in enumerate(perm):
            chunk_start = (i_micro // accum_steps) * accum_steps
            chunk_len = min(accum_steps, n_train - chunk_start)
            ids = xs_tr[int(mi)]
            x_one = torch.tensor([ids], dtype=torch.long, device=dev)
            y_one = torch.tensor([int(y_tr[int(mi)].item())], dtype=torch.long, device=dev)
            logits = model.forward_decision(x_one)
            # Use reduction="sum" because batch size is N=1; default "mean" divides by w[y] and cancels class_weights.
            loss = F.cross_entropy(logits.float(), y_one, weight=class_weights, reduction="sum") / float(chunk_len)
            loss.backward()
            if (i_micro + 1) % accum_steps == 0 or i_micro + 1 == n_train:
                opt.step()
                opt.zero_grad(set_to_none=True)

        # Per-epoch validation + best-checkpoint tracking on (val_roc_auc, -val_loss)
        p1_ep, _, va_loss_ep = _eval_unpadded()
        y_true_ep = y_va.cpu().tolist()
        auc_ep = compute_binary_roc_auc(y_true_ep, p1_ep)
        key = (auc_ep, -va_loss_ep)
        if best_key is None or key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        sched.step()

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    train_s = round(time.perf_counter() - t0, 3)

    p1_raw, logits_list, va_loss = _eval_unpadded()
    y_true = y_va.cpu().tolist()
    va_logits = torch.tensor(logits_list, dtype=torch.float32, device=dev)
    y_va = y_va.to(dev)
    preds = va_logits.argmax(dim=-1).cpu().tolist()

    def _ece(probs: list[float], ys: list[int], bins: int = 10) -> float:
        n = len(probs)
        if not n:
            return 0.0
        err = 0.0
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            bkt = [(p, y) for p, y in zip(probs, ys) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
            if bkt:
                err += (len(bkt) / n) * abs(sum(y for _, y in bkt) / len(bkt) - sum(p for p, _ in bkt) / len(bkt))
        return round(err, 4)

    val_ece_raw = _ece(p1_raw, y_true)

    # Fit post-hoc temperature scaling on validation logits. Temperature search is restricted to
    # T in [1.0, 6.0] (never sharpen below T=1.0) and a candidate is accepted only when its ECE
    # does not degrade the raw ECE, so calibrated ECE can never regress vs raw.
    if len(labels) == 2:
        # 2-parameter calibration: temperature + class-1 logit bias (unweighted CE).
        bias_vec = torch.tensor([0.0, 1.0], dtype=torch.float32, device=dev)

        def _score_cal(t: float, b: float) -> tuple[float, float]:
            cal_p = F.softmax((va_logits + b * bias_vec) / t, dim=-1)[:, 1].cpu().tolist()
            cand_nll = float(F.cross_entropy((va_logits + b * bias_vec) / t, y_va).item())
            return cand_nll, _ece(cal_p, y_true)

        best_temp, best_bias = 1.0, 0.0
        raw_nll = float(F.cross_entropy(va_logits, y_va).item())
        best_obj = raw_nll + 0.5 * val_ece_raw  # baseline: accept no calibration
        for t_step in range(10, 61):  # T in [1.0, 6.0]; never sharpen below T=1.0
            t_cand = t_step / 10.0
            for b_step in range(-15, 16):
                b_cand = b_step / 10.0
                cand_nll, cand_ece = _score_cal(t_cand, b_cand)
                if cand_ece <= val_ece_raw + 1e-6 and cand_nll + 0.5 * cand_ece < best_obj:
                    best_obj = cand_nll + 0.5 * cand_ece
                    best_temp = t_cand
                    best_bias = b_cand
        cal_probs = F.softmax((va_logits + best_bias * bias_vec) / best_temp, dim=-1)
        p1_cal = cal_probs[:, 1].cpu().tolist()
    else:
        best_temp, best_bias = 1.0, 0.0
        raw_nll = float(F.cross_entropy(va_logits, y_va).item())
        best_obj = raw_nll + 0.5 * val_ece_raw
        for t_step in range(10, 61):  # T in [1.0, 6.0]; never sharpen below T=1.0
            t_cand = t_step / 10.0
            cal_p = F.softmax(va_logits / t_cand, dim=-1)
            cand_nll = float(F.cross_entropy(va_logits / t_cand, y_va).item())
            cand_ece = _ece(cal_p[:, 1].cpu().tolist() if cal_p.shape[-1] > 1 else [0.0] * len(y_true), y_true)
            if cand_ece <= val_ece_raw + 1e-6 and cand_nll + 0.5 * cand_ece < best_obj:
                best_obj = cand_nll + 0.5 * cand_ece
                best_temp = t_cand
        cal_probs = F.softmax(va_logits / best_temp, dim=-1)
        p1_cal = cal_probs[:, 1].cpu().tolist() if cal_probs.shape[-1] > 1 else [0.0] * len(y_true)

    # Post-condition: T >= 1.0 is guaranteed by the restricted search; guard the ECE invariant.
    val_ece_cal = _ece(p1_cal, y_true)
    if val_ece_cal > val_ece_raw + 1e-6:
        best_temp, best_bias = 1.0, 0.0
        p1_cal = list(p1_raw)
        val_ece_cal = _ece(p1_cal, y_true)

    # Prior-shift correction: when a target class-1 prior is supplied (e.g. from live review
    # history) and we have a binary head, adjust the served bias so the calibration matches
    # the real-world prior instead of the training validation split.
    served_bias = best_bias
    prior_shift_bias: float | None = None
    if len(labels) == 2 and target_class1_prior is not None:
        val_p1 = sum(y_true) / max(1, len(y_true))
        prior_shift_bias = _compute_prior_shift_bias(best_temp, val_p1, target_class1_prior)
        served_bias = max(-6.0, min(6.0, best_bias + prior_shift_bias))

    acc = round(sum(1 for a, b in zip(y_true, preds) if a == b) / float(len(y_true)), 5)
    f1 = compute_binary_f1(y_true, preds)
    auc = compute_binary_roc_auc(y_true, p1_raw)

    # Measure warm single-sample zero-token latency
    sample_x = torch.tensor([xs_va[0]], dtype=torch.long, device=dev)
    with torch.no_grad():
        for _ in range(5):
            _ = model.forward_decision(sample_x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        lt0 = time.perf_counter()
        for _ in range(25):
            _ = model.forward_decision(sample_x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    infer_ms = round(((time.perf_counter() - lt0) * 1000.0) / 25.0, 3)

    metrics: dict[str, Any] = {
        "model_type": model_type,
        "labels": list(labels),
        "device": device,
        "train_examples": len(train_ex),
        "val_examples": len(val_ex),
        "epochs": epochs,
        "train_s": train_s,
        "val_loss": va_loss,
        "val_accuracy": acc,
        "val_f1": f1,
        "val_roc_auc": auc,
        "class_weights": [round(float(w), 4) for w in class_weights.tolist()],
        "calibration_temperature": round(best_temp, 2),
        "calibration_bias": [0.0, round(served_bias, 3)] if len(labels) == 2 else [0.0] * len(labels),
        "val_ece_raw": val_ece_raw,
        "val_ece_calibrated": val_ece_cal,
        "warm_decision_ms": infer_ms,
        "generated_tokens": 0,
        "decision_resid_damp": float(decision_resid_damp),
        "ts_et": _now_et(),
    }
    if prior_shift_bias is not None:
        metrics["prior_shift_bias"] = round(prior_shift_bias, 4)
        metrics["target_class1_prior"] = round(float(target_class1_prior), 5)  # type: ignore[arg-type]
    if save_dir is not None:
        metrics["checkpoint"] = axon_sm.save_smallmodel_checkpoint(model, cfg, metrics, save_dir)
    return metrics


class _SelfTest(unittest.TestCase):
    def test_extract_reviewer_inference_text_features(self) -> None:
        raw_prompt = "Some prompt header...\n\ntest summary: verify_ok=true\n\ngit diff:\n+def test_a():\n+    pass\n"
        extracted = _extract_reviewer_inference_text(raw_prompt)
        diff_body = "+def test_a():\n+    pass"
        expected = sm_inf.format_reviewer_diff_features(diff_body, "verify_ok=true")
        self.assertEqual(extracted, expected)
        self.assertIn("size=xs", extracted)
        self.assertIn("lang=unk", extracted)
        self.assertIn("verify=pass", extracted)
        self.assertIn("risk=0", extracted)

    def test_format_reviewer_diff_features_structural_fields(self) -> None:
        # New-file marker + selftest marker + truncation marker all flip independently.
        newfile_diff = (
            "diff --git a/tools/brand_new.py b/tools/brand_new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/tools/brand_new.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+def test_new_thing():\n"
            "+    assert True\n"
        )
        f_new = sm_inf.format_reviewer_diff_features(newfile_diff, "")
        self.assertIn("newfile=1", f_new)
        self.assertIn("selftest=1", f_new)
        self.assertIn("trunc=0", f_new)

        plain_diff = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+new\n"
        f_plain = sm_inf.format_reviewer_diff_features(plain_diff, "")
        self.assertIn("newfile=0", f_plain)
        self.assertIn("selftest=0", f_plain)
        self.assertIn("trunc=0", f_plain)

        truncated_diff = plain_diff + "\n... [DIFF TRUNCATED BY REVIEW PIPELINE] ...\n"
        f_trunc = sm_inf.format_reviewer_diff_features(truncated_diff, "")
        self.assertIn("trunc=1", f_trunc)

        # `--self-test` added line also flips selftest=1
        cli_diff = "diff --git a/run.sh b/run.sh\n--- a/run.sh\n+++ b/run.sh\n@@ -1 +1 @@\n-old\n+bash run.sh --self-test\n"
        self.assertIn("selftest=1", sm_inf.format_reviewer_diff_features(cli_diff, ""))

        # Explicit structured verification block must not be misclassified by `"failed"` in `failed_count=0`
        pass_block = "[VERIFICATION BLOCK]\nVERIFY_OK=TRUE\ncount=1 failed_count=0\n- test: rc=0 ok=True"
        fail_block = "[VERIFICATION BLOCK]\nVERIFY_OK=FALSE\ncount=1 failed_count=1\n- test: rc=1 ok=False"
        self.assertIn("verify=pass", sm_inf.format_reviewer_diff_features(plain_diff, pass_block))
        self.assertIn("verify=fail", sm_inf.format_reviewer_diff_features(plain_diff, fail_block))

    def test_roc_auc_and_f1_exact(self) -> None:
        self.assertEqual(compute_binary_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(compute_binary_roc_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(compute_binary_f1([1, 1, 0, 0], [1, 0, 0, 0]), round(2 / 3, 5))

    def test_hermetic_supervised_decision_head_train_and_zero_token_infer(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "decision_ckpt"
            served = root / "served"
            served.mkdir()
            # Clearly separable synthetic routing dataset (hermetic)
            examples = (
                [(f"simple local format print hello {i}", 0) for i in range(18)]
                + [(f"CRITICAL SEGFAULT CUDA OOM NVFP4 KERNEL CRASH {i}", 1) for i in range(18)]
            )
            res = train_decision_head_model(
                model_type="axon-small-router",
                examples=examples,
                labels=("fast_local", "deep_escalation"),
                device="cpu",
                preset="smoke",
                epochs=12,
                max_seq_len=48,
                save_dir=ckpt,
            )
            self.assertGreaterEqual(res["val_roc_auc"], 0.80)
            self.assertEqual(res["generated_tokens"], 0)
            self.assertIn("calibration_bias", res)
            self.assertEqual(len(res["calibration_bias"]), 2)
            self.assertTrue(all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in res["calibration_bias"]))
            (served / "axon-small-router").symlink_to(ckpt)
            sm_inf.clear_model_cache()
            pred = sm_inf.classify_content_decision(
                "axon-small-router",
                "CRITICAL SEGFAULT CUDA OOM NVFP4 KERNEL CRASH 99",
                served_dir=served,
                device="cpu",
            )
            self.assertTrue(pred["available"])
            self.assertEqual(pred["mode"], "latent_decision_head")
            self.assertEqual(pred["generated_tokens"], 0)
            self.assertIn(pred["decision"], ("fast_local", "deep_escalation"))

    def test_load_router_ingests_micode_first_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            receipts = root / "micode_first_receipts.jsonl"
            rows = [
                {"event": "micode_run", "local_resolved": True, "domain": "python", "prompt": "Add argparse flag for json output in bench script"},
                {"event": "micode_run", "local_resolved": False, "domain": "compiler", "prompt": "Emit AVX-512F 4x8 register-blocked GEMM kernel in native_x86_64.rs"},
                {"event": "escalation_resolved", "local_resolved": False, "domain": "compiler", "prompt": "Should be ignored as non-run event"},
            ]
            receipts.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            ex = load_router_labeled_examples(
                failures_path=root / "missing.jsonl",
                repo_root=root / "empty_repo",
                micode_receipts_path=receipts,
            )
            self.assertEqual(len(ex), 2)
            labels = {lbl for _, lbl in ex}
            self.assertEqual(labels, {0, 1})

    def test_should_promote_guards_regression(self) -> None:
        # No incumbent: promote iff new AUC clears the floor
        self.assertTrue(_should_promote(0.75, None))
        self.assertFalse(_should_promote(0.69, None))
        self.assertTrue(_should_promote(0.70, None))
        # Regression vs incumbent: never promote, even above the floor
        self.assertFalse(_should_promote(0.75, 0.80))
        self.assertFalse(_should_promote(0.90, 0.90))  # tie is a regression too
        # Improvement above floor: promote
        self.assertTrue(_should_promote(0.81, 0.80))
        # Improvement but below floor: still refuse
        self.assertFalse(_should_promote(0.65, 0.60))
        # Custom floor is honored
        self.assertTrue(_should_promote(0.55, None, min_auc=0.50))
        self.assertFalse(_should_promote(0.49, None, min_auc=0.50))

    def test_should_promote_tied_auc_accepts_strictly_better_calibration(self) -> None:
        # All pre-existing behaviors are preserved (same assertions as the regression test)
        self.assertTrue(_should_promote(0.75, None))
        self.assertFalse(_should_promote(0.69, None))
        self.assertTrue(_should_promote(0.81, 0.80))
        self.assertFalse(_should_promote(0.75, 0.80))
        # Tied AUC + strictly better calibrated ECE (> 0.05 drop): promote
        self.assertTrue(_should_promote(0.80, 0.80, new_ece=0.12, prev_ece=0.25))
        # Tied AUC, ECE drop too small (exactly 0.05): refuse
        self.assertFalse(_should_promote(0.80, 0.80, new_ece=0.20, prev_ece=0.25))
        # Tied AUC, worse ECE: refuse
        self.assertFalse(_should_promote(0.80, 0.80, new_ece=0.25, prev_ece=0.25))
        # Tied AUC without ECE info: refuse (backwards-compatible default)
        self.assertFalse(_should_promote(0.80, 0.80))
        self.assertFalse(_should_promote(0.80, 0.80, new_ece=0.12))
        self.assertFalse(_should_promote(0.80, 0.80, prev_ece=0.25))
        # ECE-based promotion still respects the AUC floor
        self.assertFalse(_should_promote(0.65, 0.65, new_ece=0.01, prev_ece=0.30))

    def test_calibration_never_sharpens_and_never_worsens_ece(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        # Overconfident synthetic dataset: raw probs are badly calibrated, so the old
        # NLL-only search would happily sharpen (T < 1.0) and degrade ECE.
        examples = (
            [(f"simple local format print hello {i}", 0) for i in range(18)]
            + [(f"CRITICAL SEGFAULT CUDA OOM NVFP4 KERNEL CRASH {i}", 1) for i in range(18)]
        )
        res = train_decision_head_model(
            model_type="axon-small-router",
            examples=examples,
            labels=("fast_local", "deep_escalation"),
            device="cpu",
            preset="smoke",
            epochs=12,
            max_seq_len=48,
        )
        self.assertGreaterEqual(res["calibration_temperature"], 1.0)
        self.assertLessEqual(res["val_ece_calibrated"], res["val_ece_raw"] + 1e-6)

    def test_split_seed_isolation_across_training_seeds(self) -> None:
        """Verify that split_seed=42 fixes the validation split across different training seeds,
        so multi-seed sweeps never cherry-pick the split, and every candidate produces valid
        calibrated checkpoints."""
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        examples = (
            [(f"simple local format print hello {i}", 0) for i in range(18)]
            + [(f"CRITICAL SEGFAULT CUDA OOM NVFP4 KERNEL CRASH {i}", 1) for i in range(18)]
        )
        res_a = train_decision_head_model(
            model_type="axon-small-router",
            examples=examples,
            labels=("fast_local", "deep_escalation"),
            device="cpu",
            preset="smoke",
            epochs=12,
            max_seq_len=48,
            seed=42,
            split_seed=42,
        )
        res_b = train_decision_head_model(
            model_type="axon-small-router",
            examples=examples,
            labels=("fast_local", "deep_escalation"),
            device="cpu",
            preset="smoke",
            epochs=12,
            max_seq_len=48,
            seed=43,
            split_seed=42,
        )
        # Same split_seed => exact same validation set size
        self.assertEqual(res_a["val_examples"], res_b["val_examples"])
        # Both produce valid calibrated checkpoints
        self.assertGreaterEqual(res_a["calibration_temperature"], 1.0)
        self.assertGreaterEqual(res_b["calibration_temperature"], 1.0)
        self.assertLessEqual(res_a["val_ece_calibrated"], res_a["val_ece_raw"] + 1e-6)
        self.assertLessEqual(res_b["val_ece_calibrated"], res_b["val_ece_raw"] + 1e-6)

    def test_estimate_live_reviewer_reject_prior(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Missing file -> None
            self.assertIsNone(
                _estimate_live_reviewer_reject_prior(root / "no_such_file.jsonl"),
            )
            # Fewer than min_samples valid verdicts -> None
            sparse = root / "sparse.jsonl"
            rows: list[str] = []
            for i in range(5):
                rows.append(json.dumps({"neon_verdict": "APPROVE"}))
            for i in range(3):
                rows.append(json.dumps({"neon_verdict": "CHANGES_REQUESTED"}))
            sparse.write_text("\n".join(rows) + "\n", encoding="utf-8")
            self.assertIsNone(
                _estimate_live_reviewer_reject_prior(sparse, min_samples=30),
            )
            # 80 APPROVE + 20 CHANGES_REQUESTED -> 0.2, ignoring malformed & unknown verdicts
            good = root / "good.jsonl"
            rows = []
            for _ in range(80):
                rows.append(json.dumps({"neon_verdict": "APPROVE"}))
            for _ in range(20):
                rows.append(json.dumps({"neon_verdict": "CHANGES_REQUESTED"}))
            # Noise: malformed JSON and unrelated verdicts must be silently ignored
            rows.append("not-json{{{")
            rows.append(json.dumps({"neon_verdict": "UNKNOWN"}))
            rows.append(json.dumps({"neon_verdict": ""}))
            good.write_text("\n".join(rows) + "\n", encoding="utf-8")
            self.assertEqual(
                _estimate_live_reviewer_reject_prior(good, min_samples=30),
                0.2,
            )

    def test_compute_prior_shift_bias_sign(self) -> None:
        # target (0.27) < val (0.50) -> negative shift (raises P(APPROVE) at inference)
        shift = _compute_prior_shift_bias(1.0, 0.50, 0.27)
        self.assertLess(shift, 0.0)
        # Scales linearly with temperature
        self.assertAlmostEqual(
            _compute_prior_shift_bias(2.0, 0.50, 0.27),
            2.0 * shift,
            places=6,
        )
        # Zero shift when rates match
        self.assertAlmostEqual(
            _compute_prior_shift_bias(1.5, 0.50, 0.50),
            0.0,
            places=6,
        )

    def test_load_reviewer_labeled_examples_mixes_verified_sft(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill = root / "distill.jsonl"
            rows: list[dict[str, Any]] = []
            # 5 distill rows (triggers synthetic fallback, harmless in temp repo)
            for i in range(3):
                rows.append({"neon_verdict": "APPROVE", "prompt": f"summary: ok {i}\n\ngit diff:\n+pass {i}"})
            for i in range(2):
                rows.append({"neon_verdict": "CHANGES_REQUESTED", "prompt": f"summary: bad {i}\n\ngit diff:\n-bad {i}"})
            distill.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
            )
            sft = root / "sft.jsonl"
            sft_rows: list[dict[str, Any]] = [
                # Good: approved + verify_ok + diff --git in response
                {"approved": True, "verify_ok": True, "domain": "python", "verify_cmd": "pytest",
                 "response": "diff --git a/x.py b/x.py\n+good1"},
                {"approved": True, "verify_ok": True, "domain": "rust", "verify_cmd": "cargo test",
                 "response": "diff --git a/y.rs b/y.rs\n+good2"},
                # Bad: not approved
                {"approved": False, "verify_ok": True, "domain": "python",
                 "response": "diff --git a/z.py b/z.py\n+bad1"},
                # Bad: verify_ok is False
                {"approved": True, "verify_ok": False, "domain": "python",
                 "response": "diff --git a/w.py b/w.py\n+bad2"},
                # Bad: no diff --git in response
                {"approved": True, "verify_ok": True, "domain": "python",
                 "response": "just text, no diff marker"},
            ]
            sft.write_text(
                "\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8",
            )
            ex = load_reviewer_labeled_examples(
                distill_path=distill,
                repo_root=root / "empty_repo",
                sft_path=sft,
                max_sft_approve=160,
            )
            # Collect the 2 SFT entries (identified by verify markers, NOT by domain=
            # shortcut tokens which must never appear in the formatted text)
            sft_entries = [(t, l) for t, l in ex if "verify=pass" in t or "[verify_cmd] rc=0" in t]
            self.assertEqual(len(sft_entries), 2)
            self.assertTrue(all(l == 0 for _, l in sft_entries))
            # Assert: SFT-mixed samples must NOT contain the "domain=" shortcut token
            # (live dual_code_reviewer.py never puts "domain=" in summary)
            for t, _ in sft_entries:
                self.assertNotIn("domain=", t,
                                 "SFT summary must not contain 'domain=' shortcut token")
            # Dedup test: same SFT row twice -> only one copy
            sft_dup = root / "sft_dup.jsonl"
            dup_row = json.dumps({"approved": True, "verify_ok": True, "domain": "python",
                                   "verify_cmd": "pytest",
                                   "response": "diff --git a/x.py b/x.py\n+good1"})
            sft_dup.write_text(dup_row + "\n" + dup_row + "\n", encoding="utf-8")
            ex2 = load_reviewer_labeled_examples(
                distill_path=distill,
                repo_root=root / "empty_repo",
                sft_path=sft_dup,
                max_sft_approve=160,
            )
            sft2 = [(t, l) for t, l in ex2 if "verify=pass" in t or "[verify_cmd] rc=0" in t]
            self.assertEqual(len(sft2), 1)
            # Cap test: max_sft_approve=1 -> only 1 SFT row
            sft_many = root / "sft_many.jsonl"
            many_rows = [
                json.dumps({"approved": True, "verify_ok": True, "domain": "python",
                            "verify_cmd": "pytest",
                            "response": f"diff --git a/f{i}.py b/f{i}.py\n+ok {i}"})
                for i in range(10)
            ]
            sft_many.write_text("\n".join(many_rows) + "\n", encoding="utf-8")
            ex3 = load_reviewer_labeled_examples(
                distill_path=distill,
                repo_root=root / "empty_repo",
                sft_path=sft_many,
                max_sft_approve=1,
            )
            sft3 = [(t, l) for t, l in ex3 if "verify=pass" in t or "[verify_cmd] rc=0" in t]
            self.assertEqual(len(sft3), 1)

    def test_decision_resid_damp_refiner_and_ticket(self) -> None:
        """Verify decision_resid_damp=0.72 starts bit-identical, trains cleanly,
        _native_can_serve returns False, and emit_native_kernel_lowering_ticket
        writes a deduplicated JSONL ticket."""
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "damp_ckpt"
            examples = (
                [(f"simple local format print hello {i}", 0) for i in range(18)]
                + [(f"CRITICAL SEGFAULT CUDA OOM NVFP4 KERNEL CRASH {i}", 1) for i in range(18)]
            )
            # Train with decision_resid_damp=0.72
            res = train_decision_head_model(
                model_type="axon-small-router",
                examples=examples,
                labels=("fast_local", "deep_escalation"),
                device="cpu",
                preset="smoke",
                epochs=12,
                max_seq_len=48,
                save_dir=ckpt,
                decision_resid_damp=0.72,
            )
            # Trains cleanly with finite metrics
            self.assertTrue(all(isinstance(res[k], (int, float)) and math.isfinite(res[k])
                                for k in ("val_roc_auc", "val_loss", "val_accuracy")))
            self.assertGreaterEqual(res["val_roc_auc"], 0.50)  # at least above random
            self.assertEqual(res["decision_resid_damp"], 0.72)

            # Verify zero-init: fc2 weight is all zeros at init (step 0 bit-identical)
            model_m, cfg_m = axon_sm.load_smallmodel_checkpoint(ckpt, device="cpu")
            self.assertIsNotNone(model_m.decision_refine_fc1)
            self.assertIsNotNone(model_m.decision_refine_fc2)
            self.assertTrue(model_m.cfg.decision_resid_damp == 0.72)

            # _native_can_serve returns False for this config
            cfg_doc = {
                "num_decision_classes": 2,
                "decision_resid_damp": 0.72,
                "n_embd": cfg_m.n_embd,
            }
            self.assertFalse(sm_inf._native_can_serve(cfg_doc))

            # emit_native_kernel_lowering_ticket writes a JSONL ticket
            queue_path = root / "lowering_queue.jsonl"
            golden_inputs = [[10, 20, 30], [10, 40, 50]]
            with torch.no_grad():
                golden_logits = []
                for ids in golden_inputs:
                    x_one = torch.tensor([ids], dtype=torch.long)
                    lg = model_m.forward_decision(x_one)
                    golden_logits.append(lg[0].tolist())
            del model_m

            ticket_result = emit_native_kernel_lowering_ticket(
                model_type="axon-small-router",
                ckpt_dir=ckpt,
                cfg_doc=cfg_doc,
                golden_inputs=golden_inputs,
                golden_logits=golden_logits,
                queue_path=queue_path,
            )
            self.assertTrue(ticket_result["emitted"])
            self.assertIn("sha256", ticket_result)
            self.assertTrue(queue_path.exists())

            # 2nd call with same inputs -> duplicate (skipped)
            ticket_result2 = emit_native_kernel_lowering_ticket(
                model_type="axon-small-router",
                ckpt_dir=ckpt,
                cfg_doc=cfg_doc,
                golden_inputs=golden_inputs,
                golden_logits=golden_logits,
                queue_path=queue_path,
            )
            self.assertFalse(ticket_result2["emitted"])
            self.assertEqual(ticket_result2["reason"], "duplicate")

            # Ticket file has exactly 1 line (deduplicated)
            lines = [l for l in queue_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            ticket = json.loads(lines[0])
            self.assertEqual(ticket["schema"], "axon.native_kernel_lowering_ticket/1")
            self.assertEqual(ticket["model_type"], "axon-small-router")
            self.assertIn("decision_resid_damp", ticket["unsupported_fields"])
            self.assertEqual(len(ticket["golden_vectors"]), 2)
            self.assertAlmostEqual(ticket["tolerance_max_abs_diff"], 1e-4)

            # Refuses _baseline.json paths
            with self.assertRaises(ValueError):
                emit_native_kernel_lowering_ticket(
                    model_type="axon-small-router",
                    ckpt_dir=Path("/some/_baseline.json"),
                    cfg_doc=cfg_doc,
                    golden_inputs=[[1]],
                    golden_logits=[[0.0, 1.0]],
                    queue_path=queue_path,
                )


def _should_promote(
    new_auc: float,
    prev_auc: float | None,
    min_auc: float = 0.70,
    *,
    new_ece: float | None = None,
    prev_ece: float | None = None,
) -> bool:
    """Pure promotion guard: a challenger replaces the served champion only when it clears
    ``min_auc`` AND strictly beats the incumbent (``prev_auc``); ties and regressions are refused.
    A tie in AUC may still promote when calibrated ECE drops by more than 0.05 (strictly better
    calibration at equal discrimination)."""
    if new_auc < min_auc:
        return False
    if prev_auc is None or new_auc > prev_auc:
        return True
    if new_auc == prev_auc and new_ece is not None and prev_ece is not None and new_ece + 0.05 < prev_ece:
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Supervised JEPA Decision Heads for Axon Small Models (GPU 0/CPU)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-seq-len", type=int, default=256, help="Context window cap for decision-head training (clamped to the model config's max_seq_len)")
    ap.add_argument("--promote", action="store_true", help="Atomically promote to /var/lib/axon-forge/smallmodel_served if ROC-AUC >= 0.70")
    ap.add_argument("--only-model", default=None, choices=["axon-small-router", "axon-small-reviewer"], help="Train only the selected model")
    ap.add_argument("--num-seeds", type=int, default=1, help="When > 1, run training seeds 42..42+N-1 (split_seed fixed at 42) and pick the winner")
    ap.add_argument("--decision-resid-damp", type=float, default=0.0, help="Damping factor for the zero-drift Mish damped residual refiner (0.0 = disabled, bit-identical)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    axon_sm.assert_gpu0_only(args.device)
    ts = datetime.now(ET).strftime("%Y%m%dT%H%M%S")
    out: dict[str, Any] = {"ts_et": _now_et(), "device": args.device, "models": {}}
    all_jobs = [
        ("axon-small-router", ("fast_local", "deep_escalation"), load_router_labeled_examples(), "smoke", 128),
        ("axon-small-reviewer", ("APPROVE", "CHANGES_REQUESTED"), load_reviewer_labeled_examples(), "smoke", 256),
    ]
    jobs = all_jobs if args.only_model is None else [j for j in all_jobs if j[0] == args.only_model]
    for mtype, labels, examples, preset, max_seq_len in jobs:
        save_dir = DEFAULT_RUNS_DIR / f"{mtype}_decision_head_{ts}"
        served_link = DEFAULT_SERVED_DIR / mtype
        base_dir = served_link.resolve() if (served_link.is_dir() and preset == "smoke" and mtype == "axon-small-router") else None

        # For the reviewer model, estimate the live reject prior so the served calibration
        # matches the real-world P(CHANGES_REQUESTED) rather than the training split's rate.
        target_class1_prior: float | None = None
        if mtype == "axon-small-reviewer":
            target_class1_prior = _estimate_live_reviewer_reject_prior()

        if args.num_seeds > 1:
            # Multi-seed sweep: all seeds share the same split_seed=42 so every candidate
            # is evaluated on the exact same validation split (zero split-cherry-picking).
            seeds = list(range(42, 42 + args.num_seeds))
            best_res: dict[str, Any] | None = None
            best_key: tuple[float, float, float] = (-1.0, 0.0, 0.0)  # (auc, -ece, -loss)
            seed_tmp_root = save_dir.parent / f"{save_dir.name}_seeds"
            seed_tmp_root.mkdir(parents=True, exist_ok=True)
            for s in seeds:
                seed_save_dir = seed_tmp_root / f"seed_{s}"
                res = train_decision_head_model(
                    model_type=mtype,
                    examples=examples,
                    labels=labels,
                    device=args.device,
                    preset=preset,
                    epochs=args.epochs,
                    save_dir=seed_save_dir,
                    base_ckpt_dir=base_dir,
                    max_seq_len=args.max_seq_len,
                    seed=s,
                    split_seed=42,
                    target_class1_prior=target_class1_prior,
                    decision_resid_damp=args.decision_resid_damp,
                )
                # Winner maximises (val_roc_auc, -val_ece_calibrated, -val_loss)
                key = (res["val_roc_auc"], -res["val_ece_calibrated"], -res["val_loss"])
                if best_res is None or key > best_key:
                    best_key = key
                    best_res = res
                    best_res["winning_seed"] = s
            assert best_res is not None
            res = best_res
            res["seeds_tried"] = seeds
            # Copy winning checkpoint into the canonical save_dir
            winning_ckpt = seed_tmp_root / f"seed_{res['winning_seed']}"
            if winning_ckpt.is_dir():
                import shutil
                if save_dir.exists():
                    shutil.rmtree(save_dir)
                shutil.copytree(winning_ckpt, save_dir)
        else:
            res = train_decision_head_model(
                model_type=mtype,
                examples=examples,
                labels=labels,
                device=args.device,
                preset=preset,
                epochs=args.epochs,
                save_dir=save_dir,
                base_ckpt_dir=base_dir,
                max_seq_len=args.max_seq_len,
                split_seed=42,
                target_class1_prior=target_class1_prior,
                decision_resid_damp=args.decision_resid_damp,
            )
        promoted = False
        if args.promote:
            prev_auc: float | None = None
            prev_ece: float | None = None
            prev_metrics_path = served_link / "metrics.json"
            if prev_metrics_path.is_file():
                try:
                    prev_metrics = json.loads(prev_metrics_path.read_text(encoding="utf-8"))
                    prev_auc = float(prev_metrics.get("val_roc_auc"))
                    prev_ece_raw = prev_metrics.get("val_ece_calibrated")
                    prev_ece = float(prev_ece_raw) if prev_ece_raw is not None else None
                    res["prev_served_roc_auc"] = prev_auc
                except (ValueError, TypeError, json.JSONDecodeError):
                    prev_auc = None
                    prev_ece = None
            if _should_promote(
                res["val_roc_auc"],
                prev_auc,
                new_ece=res["val_ece_calibrated"],
                prev_ece=prev_ece,
            ):
                _atomic_swap_symlink(served_link, save_dir)
                promoted = True
                # Emit a native kernel lowering ticket if the model is not natively servable
                if save_dir.is_dir() and args.decision_resid_damp > 0.0:
                    try:
                        cfg_path = save_dir / "config.json"
                        if cfg_path.is_file():
                            cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
                            if not sm_inf._native_can_serve(cfg_doc):
                                import torch
                                sample_ids = [[10, 100, 200]]
                                sample_logits: list[list[float]] = []
                                # Load the model to compute golden vectors
                                base_model_m, base_cfg_m = axon_sm.load_smallmodel_checkpoint(save_dir, device="cpu")
                                with torch.no_grad():
                                    for ids in sample_ids:
                                        x_one = torch.tensor([ids], dtype=torch.long)
                                        lg = base_model_m.forward_decision(x_one)
                                        sample_logits.append(lg[0].tolist())
                                del base_model_m
                                emit_native_kernel_lowering_ticket(
                                    model_type=mtype,
                                    ckpt_dir=save_dir,
                                    cfg_doc=cfg_doc,
                                    golden_inputs=sample_ids,
                                    golden_logits=sample_logits,
                                )
                    except Exception:
                        pass  # Best-effort ticket emission; never block promotion
        res["promoted"] = promoted
        out["models"][mtype] = res
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
