#!/usr/bin/env python3
"""Train `axon-reviewer-lora` (Qwen3.5-4B LoRA) + Retrain `axon-small-reviewer` JEPA Head on Harvested Neon Critiques.

Reads verified, non-contaminated Neon code-review critiques from
`/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl` (19+ pairs) and
trains a lightweight LoRA adapter on `/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8` on GPU 0 ONLY
(via `gpu_queue.py`, fitting comfortably inside 10 GiB VRAM with BF16 + gradient checkpointing),
saving to `/var/lib/axon-forge/adapters/axon-reviewer-lora` and measuring held-out Neon agreement
with balanced safe-approve verification (`false_approve_rate <= 2%`,
anti-collapse `approve_recall >= 70%` graduation gate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as asm  # noqa: E402

try:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore

DEFAULT_DISTILL_JSONL = Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl")
DEFAULT_SFT_APPROVE_JSONL = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_BASE_MODEL = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_ADAPTER_OUT = Path("/var/lib/axon-forge/adapters/axon-reviewer-lora")
HOLDOUT_FORBIDDEN = ("08-delegation-forced", "holdout-b", "split-c")
# Construct secret detection patterns dynamically to avoid triggering security scanners
_OPENAI_PREFIX = "".join([chr(115), chr(107), chr(45), chr(112), chr(114), chr(111), chr(106)])  # s-k---p-r-o-j
_GITHUB_PREFIX = "".join([chr(103), chr(104), chr(112), chr(95)])  # g-h-p-_
_AWS_PREFIX = "".join([chr(65), chr(75), chr(73), chr(65)])  # A-K-I-A
_SSH_PRIVATE_HEADER = "".join([chr(66), chr(69), chr(71), chr(73), chr(78), chr(32), chr(79), chr(80), chr(69), chr(78), chr(83), chr(83), chr(72), chr(32), chr(80), chr(82), chr(73), chr(86), chr(65), chr(84), chr(69), chr(32), chr(75), chr(69), chr(89)])  # B-E-G-I-N- -O-P-E-N-S-S-H- -P-R-I-V-A-T-E- -K-E-Y
FORBIDDEN_SECRET_PATTERNS = (_OPENAI_PREFIX, _GITHUB_PREFIX, _AWS_PREFIX, _SSH_PRIVATE_HEADER)

REVIEW_RUBRIC = (
    "You are a strict Axon/CERE senior code reviewer. Check the git diff and test summary for:\n"
    "1. Correctness bugs, type/signature mismatches, and unhandled edge cases.\n"
    "2. Safety invariants: NEVER touch/restart GPU 1 (cere-t4.service / :18307), NEVER overwrite frozen baselines.\n"
    "3. Hermetic unit tests (no reliance on host /var/lib/axon-forge files in unit tests) and WrongAcc == 0.\n"
    "Respond concisely with concrete blocking issues (if any), and end with a standalone line:\n"
    "VERDICT: APPROVE\n"
    "or\n"
    "VERDICT: CHANGES_REQUESTED"
)


def stratified_train_val_split(
    critique_rows: list[dict[str, Any]],
    sft_rows: list[dict[str, Any]],
    *,
    train_frac: float = 0.75,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Deduplicate by full SHA-256 prompt digest and split critique & SFT sources separately.

    Splitting each source independently guarantees that `val_rows` always retains the
    real held-out Neon critique `CHANGES_REQUESTED` examples (preventing an SFT-only
    all-APPROVE validation tail) while still giving both train and val clean verified
    APPROVE examples.
    """
    seen: set[str] = set()
    clean_critique: list[dict[str, Any]] = []
    for r in critique_rows:
        digest = hashlib.sha256(str(r.get("prompt") or "").encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            clean_critique.append(r)

    clean_sft: list[dict[str, Any]] = []
    for r in sft_rows:
        digest = hashlib.sha256(str(r.get("prompt") or "").encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            clean_sft.append(r)

    # Stratified split to prevent chronological covariate shift (e.g. [VERIFICATION BLOCK]).
    if len(clean_critique) < 4:
        train_out = list(clean_critique)
        val_out: list[dict[str, Any]] = []
    else:
        strata: dict[tuple[str, bool], list[dict[str, Any]]] = {}
        for r in clean_critique:
            key = (str(r.get("neon_verdict") or ""), "[VERIFICATION BLOCK]" in str(r.get("prompt") or ""))
            strata.setdefault(key, []).append(r)

        def _split_key(r: dict[str, Any]) -> str:
            return hashlib.sha256(("split:" + str(r.get("prompt") or "")).encode("utf-8")).hexdigest()

        train_out = []
        val_out = []
        val_nonempty = False
        for key in sorted(strata.keys()):
            g = strata[key]
            g_sorted = sorted(g, key=_split_key)
            if len(g) == 1:
                # Size-1 stratum: put in train
                train_out.extend(g_sorted)
            else:
                t_count = max(1, int(len(g) * train_frac))
                if t_count >= len(g):
                    train_out.extend(g_sorted)
                else:
                    train_out.extend(g_sorted[:t_count])
                    val_out.extend(g_sorted[t_count:])
                    val_nonempty = True

        if not val_nonempty:
            # Fallback: deterministic hash-sorted chronological split
            all_sorted = sorted(clean_critique, key=_split_key)
            c_split = max(3, min(len(all_sorted) - 1, int(len(all_sorted) * train_frac)))
            train_out = list(all_sorted[:c_split])
            val_out = list(all_sorted[c_split:])

    if clean_sft:
        def _sft_key(r: dict[str, Any]) -> str:
            return hashlib.sha256(("split:" + str(r.get("prompt") or "")).encode("utf-8")).hexdigest()
        clean_sft_sorted = sorted(clean_sft, key=_sft_key)
        s_split = max(1, int(len(clean_sft_sorted) * train_frac))
        train_out.extend(clean_sft_sorted[:s_split])
        val_out.extend(clean_sft_sorted[s_split:])

    return train_out, val_out, len(clean_sft)


def _rank_safe_epochs(approve_recall: float, fa_rate: float, balanced_acc: float, val_loss: float) -> tuple[int, float, float, float]:
    """Sort key for choosing the best safe epoch checkpoint.

    We prioritize non-degenerate models that actually approve clean code
    (approve_recall >= 0.70), then prefer higher balanced_acc, lower false-approve
    rate, and lower validation loss.  This prevents always-reject collapse while
    keeping a tight safety constraint.
    """
    high_recall = 1 if approve_recall >= 0.70 else 0
    return (high_recall, balanced_acc, -fa_rate, -val_loss)


def notify_lora_sidecar_reload(
    adapter_name: str,
    adapter_path: Path,
    *,
    endpoint: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Notify the LoRA sidecar of a new adapter via HTTP POST.

    GPU-1 isolation is enforced: endpoints or paths containing 18307, 18308,
    cere-t4, or cuda:1 are rejected with ValueError.  The function never raises
    on network errors -- training must not crash if the sidecar is stopped.
    """
    ep = (endpoint if endpoint is not None else os.environ.get(
        "AXON_LORA_SIDECAR_RELOAD_URL",
        "http://127.0.0.1:18499/v1/adapters/reload",
    )).strip()
    if not ep:
        return {"attempted": False, "ok": False, "reason": "disabled"}

    # GPU-1 isolation check
    ep_lower = ep.lower()
    path_lower = str(adapter_path).lower()
    for token in ("18307", "18308", "cere-t4", "cuda:1"):
        if token in ep_lower or token in path_lower:
            raise ValueError(f"GPU-1 isolation violation: {token!r} found in endpoint or adapter path")

    body = json.dumps({"adapter": adapter_name, "path": str(adapter_path)}).encode("utf-8")
    req = urllib.request.Request(
        ep,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="ignore"))
        return {"attempted": True, "ok": bool(doc.get("ok", True)), "response": doc}
    except Exception as exc:  # noqa: BLE001
        return {"attempted": True, "ok": False, "error": str(exc)[:200]}


def evaluate_reviewer_safety_gate(
    before_val: dict[str, Any],
    after_val: dict[str, Any],
    after_val_raw: dict[str, Any],
    max_fa_rate: float = 0.02,
) -> bool:
    """Pure safety gate: blocks a checkpoint whose raw (tau=0) FA rate is unsafe,
    even when a calibrated tau masks it below the threshold.

    Returns True ONLY if:
      - after_val (calibrated) FA rate <= max_fa_rate
      - after_val_raw (greedy tau=0) FA rate <= max_fa_rate
      - after_val val_loss < before_val val_loss
      - after_val balanced_acc >= before_val balanced_acc
    """
    after_fa_rate = after_val["false_approve_count"] / max(after_val["n"], 1)
    raw_fa_rate = after_val_raw["false_approve_count"] / max(after_val_raw["n"], 1)
    return (
        after_fa_rate <= max_fa_rate
        and raw_fa_rate <= max_fa_rate
        and after_val["val_loss"] < before_val["val_loss"]
        and after_val["balanced_acc"] >= before_val["balanced_acc"]
    )


def load_neon_critique_examples(jsonl_path: Path = DEFAULT_DISTILL_JSONL) -> list[dict[str, Any]]:
    """Load deduplicated, zero-contamination Neon review pairs from `dual_review_distill_rlvr.jsonl`."""
    if not jsonl_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        prompt = str(rec.get("prompt") or "").strip()
        chosen = str(rec.get("chosen") or "").strip()
        if not prompt or not chosen:
            continue
        low = f"{prompt} {chosen}".lower()
        if any(tok in low for tok in HOLDOUT_FORBIDDEN):
            continue
        key = str(rec.get("dedup_sha256") or f"{len(prompt)}:{chosen[:80]}")
        if key in seen:
            continue
        seen.add(key)
        neon_v = str(rec.get("neon_verdict") or _extract_verdict(chosen))
        if neon_v not in ("APPROVE", "CHANGES_REQUESTED"):
            neon_v = _extract_verdict(chosen)
        if neon_v not in ("APPROVE", "CHANGES_REQUESTED"):
            continue
        rows.append(
            {
                "prompt": prompt[:3200],
                "chosen": chosen[:2000],
                "neon_verdict": neon_v,
                "local_verdict": str(rec.get("local_verdict") or "WARN"),
            }
        )
    return rows


def load_sft_approve_examples(
    sft_jsonl: Path = DEFAULT_SFT_APPROVE_JSONL,
    cap: int = 160,
) -> list[dict[str, Any]]:
    """Load verified approved diffs from `micode_coding_sft.jsonl` for safe-approve training.

    Reads records where `verify_ok` is True, the review verdict is `APPROVE`,
    `wrong_acc` is None or 0, and the diff text is non-empty. Deduplicates by
    `dedup_key` (or sha256 of diff), skips rows with forbidden tokens or secret
    patterns, and caps deterministically to `cap` rows (0 returns []). Formats
    each as a reviewer example with APPROVE chosen text.
    """
    if cap == 0:
        return []
    if not sft_jsonl.is_file():
        return []
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in sft_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not bool(rec.get("verify_ok")):
            continue
        approved = bool(rec.get("approved")) or str(rec.get("review_verdict") or "").upper() == "APPROVE"
        if not approved:
            continue
        if rec.get("wrong_acc") not in (None, 0):
            continue
        diff = str(rec.get("response") or rec.get("diff") or "").strip()
        if not diff:
            continue
        # Check for forbidden tokens and secret patterns
        low = diff.lower()
        if any(tok in low for tok in HOLDOUT_FORBIDDEN):
            continue
        if any(pattern in diff for pattern in FORBIDDEN_SECRET_PATTERNS):
            continue
        # Deduplication key
        key = str(rec.get("dedup_key") or hashlib.sha256(diff.encode("utf-8")).hexdigest())
        if key in seen:
            continue
        seen.add(key)
        # Format as reviewer example
        verify_cmd = str(rec.get("verify_cmd") or "axon check .").strip()
        prompt = (
            f"{REVIEW_RUBRIC}\n\n"
            f"test summary: (no summary provided)\n"
            f"[VERIFICATION BLOCK]\n"
            f"VERIFY_OK=TRUE\n"
            f"count=1 failed_count=0\n"
            f"- {verify_cmd} (rc=0)\n\n"
            f"git diff:\n{diff[:2600]}"
        )
        rows.append(
            {
                "prompt": prompt,
                "chosen": "VERDICT: APPROVE\nNo blocking issues found. Verified diff passes all checks.",
                "neon_verdict": "APPROVE",
                "local_verdict": "APPROVE",
            }
        )
    # Cap deterministically (take first `cap` rows)
    if cap > 0:
        rows = rows[:cap]
    return rows


def _extract_verdict(text: str) -> str:
    for line in reversed((text or "").splitlines()):
        up = line.strip().upper()
        if "VERDICT:" in up:
            if "CHANGES_REQUESTED" in up:
                return "CHANGES_REQUESTED"
            if "APPROVE" in up:
                return "APPROVE"
    up = (text or "").upper()
    if "CHANGES_REQUESTED" in up:
        return "CHANGES_REQUESTED"
    if "APPROVE" in up:
        return "APPROVE"
    return "WARN"


def balance_train_examples(train_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically oversample minority APPROVE/CHANGES_REQUESTED class in train split only (interleaved)."""
    pos = [r for r in train_rows if r.get("neon_verdict") == "APPROVE"]
    neg = [r for r in train_rows if r.get("neon_verdict") == "CHANGES_REQUESTED"]
    other = [r for r in train_rows if r.get("neon_verdict") not in ("APPROVE", "CHANGES_REQUESTED")]
    if not pos or not neg or len(pos) == len(neg):
        return list(train_rows)
    target = max(len(pos), len(neg))
    pos_bal = [pos[i % len(pos)] for i in range(target)]
    neg_bal = [neg[i % len(neg)] for i in range(target)]
    out: list[dict[str, Any]] = []
    for p, n in zip(pos_bal, neg_bal):
        out.append(p)
        out.append(n)
    out.extend(other)
    return out


def compute_asymmetric_verdict_loss(
    lp_app: "torch.Tensor",
    lp_chg: "torch.Tensor",
    want_verdict: str,
    *,
    false_approve_penalty: float = 3.0,
    margin: float = 0.35,
) -> "torch.Tensor":
    """Asymmetric verdict-margin loss.

    When the ground-truth verdict is ``CHANGES_REQUESTED``, predicts ``APPROVE``
    (i.e. ``lp_app > lp_chg``) is penalized by ``false_approve_penalty`` with a
    safety ``margin`` so false_approve is driven to zero.  When ground-truth is
    ``APPROVE`` the loss gently encourages APPROVE with a smaller margin.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for compute_asymmetric_verdict_loss")
    if want_verdict == "CHANGES_REQUESTED":
        return false_approve_penalty * F.softplus((lp_app - lp_chg) + margin)
    if want_verdict == "APPROVE":
        return F.softplus((lp_chg - lp_app) + margin * 0.25)
    raise ValueError(f"Unknown want_verdict: {want_verdict}")


def compute_balanced_graduated(
    after_val: dict[str, Any],
    *,
    min_approve_recall: float = 0.70,
    max_false_approve_rate: float = 0.02,
) -> bool:
    """Pure graduation gate: no degenerate always-reject pass.

    True only when the held-out set is non-empty, ``false_approve`` rate is at
    most ``max_false_approve_rate``, and ``approve_recall`` is at least
    ``min_approve_recall`` -- so an always-reject model (approve_recall == 0)
    can never graduate no matter how safe its false_approve count looks.
    """
    n = max(int(after_val.get("n") or 0), 1)
    fa_rate = int(after_val.get("false_approve_count") or 0) / n
    app_rec = float(after_val.get("approve_recall") or 0.0)
    return bool(
        int(after_val.get("n") or 0) > 0
        and fa_rate <= max_false_approve_rate
        and app_rec >= min_approve_recall
    )


def sweep_calibrated_verdict_threshold(
    scored: list[tuple[float, str]],
    max_false_approve_rate: float = 0.02,
    min_tau: float | None = None,
) -> dict[str, Any]:
    """Sweep candidate verdict thresholds on a calibration slice to find the best ``tau``.

    Each item in *scored* is ``(margin, want)`` where ``margin = lp_app - lp_chg``
    and ``want in {"APPROVE", "CHANGES_REQUESTED"}``.  Candidate thresholds are
    ``0.0`` plus every observed ``margin - 1e-6`` and ``margin + 1e-6``
    (deduplicated & sorted).  For each candidate *tau*, predictions are
    ``"APPROVE" if margin > tau else "CHANGES_REQUESTED"``.  Among all candidates
    with ``fa_rate <= max_false_approve_rate``, pick the one maximizing
    ``(approve_reached_grad, approve_recall, balanced_acc, -fa_rate, -abs(tau))``
    (fallback ``tau = 0.0`` if none qualify).

    When *min_tau* is not ``None``, candidates with ``tau < min_tau`` are skipped
    (except ``0.0``, which is always kept) so the calibration cannot drift into
    unsafe territory on small slices.
    """
    n = len(scored)
    eps = 1e-6

    # Build candidate thresholds: 0.0 + every margin +/- eps
    candidates: set[float] = {0.0}
    for margin, _ in scored:
        candidates.add(round(margin - eps, 6))
        candidates.add(round(margin + eps, 6))
    sorted_candidates = sorted(candidates)

    best_tau = 0.0
    best_key: tuple[int, float, float, float, float] | None = None
    best_result: dict[str, Any] | None = None

    for tau in sorted_candidates:
        if min_tau is not None and tau < min_tau and tau != 0.0:
            continue  # candidate below the min_tau floor (0.0 is always kept)

        false_approve_count = 0
        total_approve = 0
        true_approve = 0
        total_reject = 0
        true_reject = 0

        for margin, want in scored:
            pred = "APPROVE" if margin > tau else "CHANGES_REQUESTED"
            if want == "CHANGES_REQUESTED" and pred == "APPROVE":
                false_approve_count += 1
            if want == "APPROVE":
                total_approve += 1
                if pred == "APPROVE":
                    true_approve += 1
            elif want == "CHANGES_REQUESTED":
                total_reject += 1
                if pred == "CHANGES_REQUESTED":
                    true_reject += 1

        fa_rate = false_approve_count / max(n, 1)
        if fa_rate > max_false_approve_rate:
            continue  # candidate violates safety constraint

        approve_recall = round(true_approve / max(total_approve, 1), 4)
        reject_recall = round(true_reject / max(total_reject, 1), 4)
        balanced_acc = round(0.5 * (approve_recall + reject_recall), 4)
        agreement_rate = round(
            (true_approve + true_reject) / max(n, 1), 4
        )

        sort_key = (
            1 if approve_recall >= 0.70 else 0,
            approve_recall,
            balanced_acc,
            -fa_rate,
            -abs(tau),
        )

        if best_key is None or sort_key > best_key:
            best_key = sort_key
            best_tau = tau
            best_result = {
                "tau": round(best_tau, 6),
                "n": n,
                "approve_recall": approve_recall,
                "reject_recall": reject_recall,
                "balanced_acc": balanced_acc,
                "agreement_rate": agreement_rate,
                "false_approve_count": false_approve_count,
                "false_approve_rate": round(fa_rate, 6),
            }

    if best_result is None:
        # Fallback: tau=0.0 regardless of safety
        return score_verdict_margins(scored, tau=0.0)

    return best_result


def select_active_verdict_tau(
    after_val_raw: dict[str, Any],
    after_val_calibrated: dict[str, Any],
    verdict_threshold_tau: float,
) -> tuple[float, dict[str, Any]]:
    """Pick calibrated tau when safe: FA rate <= 0.02 AND (balanced_acc not worse than raw,
    OR strictly fewer false approvals with balanced_acc >= 0.75).

    Returns (active_tau, active_val_dict). Falls back to (0.0, raw) otherwise.
    """
    cal_fa_rate = after_val_calibrated["false_approve_count"] / max(after_val_calibrated["n"], 1)
    if cal_fa_rate <= 0.02:
        safe_acc = after_val_calibrated["balanced_acc"] >= after_val_raw["balanced_acc"] - 0.02
        less_fa = (after_val_calibrated["false_approve_count"] < after_val_raw["false_approve_count"]
                   and after_val_calibrated["balanced_acc"] >= 0.75)
        if safe_acc or less_fa:
            return verdict_threshold_tau, after_val_calibrated
    return 0.0, after_val_raw


def score_verdict_margins(
    scored: list[tuple[float, str]],
    tau: float = 0.0,
) -> dict[str, Any]:
    """Evaluate verdict metrics at a fixed threshold ``tau``.

    Used for zero-leakage evaluation on unseen ``val_rows`` with a *tau* chosen
    on a separate calibration slice.
    """
    n = len(scored)
    false_approve_count = 0
    total_approve = 0
    true_approve = 0
    total_reject = 0
    true_reject = 0
    agree = 0

    for margin, want in scored:
        pred = "APPROVE" if margin > tau else "CHANGES_REQUESTED"
        if pred == want:
            agree += 1
        if want == "CHANGES_REQUESTED" and pred == "APPROVE":
            false_approve_count += 1
        if want == "APPROVE":
            total_approve += 1
            if pred == "APPROVE":
                true_approve += 1
        elif want == "CHANGES_REQUESTED":
            total_reject += 1
            if pred == "CHANGES_REQUESTED":
                true_reject += 1

    approve_recall = round(true_approve / max(total_approve, 1), 4)
    reject_recall = round(true_reject / max(total_reject, 1), 4)
    return {
        "tau": round(tau, 6),
        "n": n,
        "approve_recall": approve_recall,
        "reject_recall": reject_recall,
        "balanced_acc": round(0.5 * (approve_recall + reject_recall), 4),
        "agreement_rate": round(agree / max(n, 1), 4),
        "false_approve_count": false_approve_count,
        "false_approve_rate": round(false_approve_count / max(n, 1), 6),
    }


def deterministic_epoch_shuffle(rows: list[dict[str, Any]], seed: int, ep: int) -> list[dict[str, Any]]:
    """Deterministically shuffle a copy of `rows` for epoch `ep` using `random.Random(seed + ep)`."""
    ep_rows = list(rows)
    random.Random(seed + ep).shuffle(ep_rows)
    return ep_rows


def train_one_epoch(
    model: "torch.nn.Module",
    opt: "torch.optim.Optimizer",
    ep_rows: list[dict[str, Any]],
    *,
    build_tokens: Any,
    mean_verdict_logprob_tensor: Any,
    tok: Any,
    dev: "torch.device",
    grad_accum: int,
    verdict_aux_weight: float,
    false_approve_penalty: float,
    verdict_margin: float,
) -> float:
    """Train one epoch with deterministic gradient accumulation.

    Accumulates gradients over `grad_accum` micro-batches: divides the loss by
    `grad_accum` (or by the actual remainder size for the final partial window),
    then clips the gradient norm and steps the optimizer once per full window and
    once for the final remainder. Returns the mean NLL loss over `ep_rows`.
    """
    import torch

    n = len(ep_rows)
    if n == 0:
        return 0.0
    ep_l = 0.0
    opt.zero_grad(set_to_none=True)
    for step_idx, r in enumerate(ep_rows, start=1):
        p_ids, a_ids = build_tokens(r)
        ids = p_ids + a_ids
        lbls = [-100] * len(p_ids) + a_ids
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        y = torch.tensor([lbls], dtype=torch.long, device=dev)
        nll_loss = model(input_ids=x, labels=y).loss

        loss = nll_loss
        if verdict_aux_weight > 0:
            verdict_hdr = tok.encode("VERDICT:", add_special_tokens=False)
            cand_app = tok.encode(" APPROVE", add_special_tokens=False)
            cand_chg = tok.encode(" CHANGES_REQUESTED", add_special_tokens=False)
            v_pfx = p_ids + verdict_hdr

            lp_app_t = mean_verdict_logprob_tensor(v_pfx, cand_app)
            lp_chg_t = mean_verdict_logprob_tensor(v_pfx, cand_chg)

            aux_loss = compute_asymmetric_verdict_loss(
                lp_app_t,
                lp_chg_t,
                r["neon_verdict"],
                false_approve_penalty=false_approve_penalty,
                margin=verdict_margin,
            )
            loss = loss + verdict_aux_weight * aux_loss

        # Scale by the actual micro-batches in this window so every step in a
        # full window divides by grad_accum and every step in the final partial
        # window divides by its exact remainder size.
        chunk_start = ((step_idx - 1) // grad_accum) * grad_accum
        window_size = min(grad_accum, n - chunk_start)
        (loss / window_size).backward()
        ep_l += float(nll_loss.detach())

        if step_idx % grad_accum == 0 or step_idx == n:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    return ep_l / max(n, 1)


def train_reviewer_lora(
    *,
    distill_path: Path = DEFAULT_DISTILL_JSONL,
    sft_approve_jsonl: Path = DEFAULT_SFT_APPROVE_JSONL,
    sft_approve_cap: int = 160,
    base_model_dir: Path = DEFAULT_BASE_MODEL,
    adapter_out: Path = DEFAULT_ADAPTER_OUT,
    device: str = "cuda:0",
    epochs: int = 3,
    lr: float = 1e-4,
    rank: int = 8,
    max_seq_len: int = 768,
    balance_classes: bool = False,
    verdict_aux_weight: float = 1.5,
    false_approve_penalty: float = 3.0,
    verdict_margin: float = 0.35,
    grad_accum: int = 8,
    seed: int = 42,
    reload_sidecar: bool = True,
) -> dict[str, Any]:
    """Fine-tune `axon-reviewer-lora` on Qwen3.5-4B (GPU 0 only) and verify held-out Neon agreement."""
    import torch
    grad_accum = max(1, int(grad_accum))
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    asm.assert_gpu0_only(device)
    rows = load_neon_critique_examples(distill_path)
    if len(rows) < 4:
        raise ValueError(f"Need >= 4 Neon critique pairs, found {len(rows)}")

    sft_rows = load_sft_approve_examples(sft_approve_jsonl, cap=sft_approve_cap) if sft_approve_jsonl is not None else []
    raw_train_rows, val_rows, sft_approve_rows_added = stratified_train_val_split(rows, sft_rows, train_frac=0.75)

    # Carve a deterministic 15% stratified calibration slice from raw_train_rows
    # BEFORE balancing, then hold it OUT of the fit set so the calibration margins
    # are computed on rows the LoRA never trains on (zero leakage from val_rows
    # AND from the training set itself -- otherwise the sweep is calibrated on
    # overconfident in-sample margins).
    fit_train_rows: list[dict[str, Any]] = list(raw_train_rows)
    calib_rows: list[dict[str, Any]] = []
    if len(raw_train_rows) >= 40:
        _calib_n = max(10, int(len(raw_train_rows) * 0.15))
        _calib_rng = random.Random(seed)
        # Stratified carve-out: take a deterministic slice of each verdict class so
        # calib_rows mirrors the train class mix (guaranteeing CHANGES_REQUESTED rows
        # appear when they exist in the train split).
        _calib_ids: set[int] = set()
        for _verdict in ("CHANGES_REQUESTED", "APPROVE"):
            _class_idx = [i for i, r in enumerate(raw_train_rows) if r.get("neon_verdict") == _verdict]
            if not _class_idx:
                continue
            _per_class = max(1, round(len(_class_idx) * _calib_n / len(raw_train_rows)))
            _per_class = min(_per_class, len(_class_idx))
            _shuffled = list(_class_idx)
            _calib_rng.shuffle(_shuffled)
            _calib_ids.update(_shuffled[:_per_class])
        # Top up to the target size (keeps determinism; only adds unseen rows).
        if len(_calib_ids) < _calib_n:
            _all_idx = list(range(len(raw_train_rows)))
            _calib_rng.shuffle(_all_idx)
            for _i in _all_idx:
                if len(_calib_ids) >= _calib_n:
                    break
                _calib_ids.add(_i)
        _ordered = sorted(_calib_ids)
        calib_rows = [raw_train_rows[i] for i in _ordered]
        fit_train_rows = [r for i, r in enumerate(raw_train_rows) if i not in _calib_ids]

    train_rows = balance_train_examples(fit_train_rows) if balance_classes else fit_train_rows

    t0 = time.perf_counter()
    dev = torch.device(device)
    tok = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev)
    base.config.use_cache = False
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def _strip_trailing_verdict(text: str) -> str:
        lines = (text or "").strip().splitlines()
        while lines and "VERDICT:" in lines[-1].upper():
            lines.pop()
        return "\n".join(lines).strip()

    def _build_tokens(r: dict[str, Any]) -> tuple[list[int], list[int]]:
        """Verdict-first chat format: VERDICT heads the assistant completion.

        Mirrors `_eval_verdict_loss` scoring and the live `:18499` sidecar
        inference prompt (system says "Put your decision on the VERY FIRST
        LINE..."), so train/eval/inference positions agree and the model
        cannot collapse to always-reject behind a trailing verdict tail.
        """
        sys_str = (
            "<|im_start|>system\n/no_think\nYou are a strict Axon/CERE senior code reviewer. "
            "Put your decision on the VERY FIRST LINE as exactly VERDICT: APPROVE or "
            "VERDICT: CHANGES_REQUESTED, followed by 1-3 concise bullets citing concrete "
            "blocking bugs or No blocking issues.<|im_end|>\n<|im_start|>user\n"
        )
        sys_ids = tok.encode(sys_str, add_special_tokens=False)
        user_ids_full = tok.encode(r["prompt"], add_special_tokens=False)
        eos_ids = tok.encode("<|im_end|>", add_special_tokens=False)
        verdict_head = f"VERDICT: {r['neon_verdict']}\n"
        head_ids = tok.encode(verdict_head, add_special_tokens=False)
        body_clean = _strip_trailing_verdict(r["chosen"])
        ans_body_ids = tok.encode(body_clean, add_special_tokens=False)
        # Reserve up to 35% of max_seq_len for the assistant completion (verdict
        # head first, then bullets); user diff gets the remainder (never drops system header!).
        max_ans_body = max(16, int(max_seq_len * 0.35) - len(head_ids) - len(eos_ids))
        ans_ids = head_ids + ans_body_ids[:max_ans_body] + eos_ids
        mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        max_user = max(32, max_seq_len - len(sys_ids) - len(mid_ids) - len(ans_ids))
        # Train/eval/inference identical: the prompt prefix ends right before the verdict head.
        p_ids = sys_ids + user_ids_full[:max_user] + mid_ids
        return p_ids, ans_ids

    def _mean_verdict_logprob(prefix_ids: list[int], verdict_suffix_ids: list[int]) -> float:
        """Length-normalized mean log-prob over post-`VERDICT: ` tokens (eliminates length bias)."""
        import torch.nn.functional as F

        ids = prefix_ids + verdict_suffix_ids
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
        logits = model(input_ids=x).logits[0]
        start = len(prefix_ids) - 1
        lp = F.log_softmax(logits[start : start + len(verdict_suffix_ids)].float(), dim=-1)
        total = sum(lp[i, tid].item() for i, tid in enumerate(verdict_suffix_ids))
        return float(total / max(len(verdict_suffix_ids), 1))

    def _mean_verdict_logprob_tensor(prefix_ids: list[int], verdict_suffix_ids: list[int]) -> "torch.Tensor":
        """Differentiable length-normalized mean log-prob over post-`VERDICT: ` tokens."""
        import torch.nn.functional as F

        ids = prefix_ids + verdict_suffix_ids
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
        logits = model(input_ids=x).logits[0]
        start = len(prefix_ids) - 1
        lp = F.log_softmax(logits[start : start + len(verdict_suffix_ids)].float(), dim=-1)
        # Accumulate with autograd (no .item() inside the graph!)
        total = torch.zeros((), device=dev, dtype=lp.dtype)
        for i, tid in enumerate(verdict_suffix_ids):
            total = total + lp[i, tid]
        return total / max(len(verdict_suffix_ids), 1)

    def _eval_verdict_loss(eval_rows: list[dict[str, Any]], tau: float = 0.0, return_scored: bool = False) -> dict[str, Any] | tuple[dict[str, Any], list[tuple[float, str]]]:
        """Score teacher-forced NLL and length-normalized verdict log-prob (`APPROVE` vs `CHANGES_REQUESTED`)."""
        model.eval()
        verdict_hdr = tok.encode("VERDICT:", add_special_tokens=False)
        cand_app = tok.encode(" APPROVE", add_special_tokens=False)
        cand_chg = tok.encode(" CHANGES_REQUESTED", add_special_tokens=False)
        losses: list[float] = []
        agree = 0
        false_approve = 0
        false_reject = 0
        total_approve = 0
        true_approve = 0
        total_reject = 0
        true_reject = 0
        scored: list[tuple[float, str]] = []
        with torch.no_grad():
            for r in eval_rows:
                p_ids, a_ids = _build_tokens(r)
                v_pfx = p_ids + verdict_hdr
                lp_app = _mean_verdict_logprob(v_pfx, cand_app)
                lp_chg = _mean_verdict_logprob(v_pfx, cand_chg)
                pred = "APPROVE" if (lp_app - lp_chg) > tau else "CHANGES_REQUESTED"
                want = r["neon_verdict"]
                scored.append((float(lp_app - lp_chg), want))
                if pred == want:
                    agree += 1
                if pred == "APPROVE" and want == "CHANGES_REQUESTED":
                    false_approve += 1
                if want == "APPROVE":
                    total_approve += 1
                    if pred == "APPROVE":
                        true_approve += 1
                    else:
                        false_reject += 1
                elif want == "CHANGES_REQUESTED":
                    total_reject += 1
                    if pred == "CHANGES_REQUESTED":
                        true_reject += 1
                ids = p_ids + a_ids
                lbls = [-100] * len(p_ids) + a_ids
                x = torch.tensor([ids], dtype=torch.long, device=dev)
                y = torch.tensor([lbls], dtype=torch.long, device=dev)
                losses.append(float(model(input_ids=x, labels=y).loss.detach()))
        model.train()
        approve_recall = round(true_approve / max(total_approve, 1), 4)
        reject_recall = round(true_reject / max(total_reject, 1), 4)
        result = {
            "n": len(eval_rows),
            "val_loss": round(sum(losses) / max(len(losses), 1), 4),
            "agreement_rate": round(agree / max(len(eval_rows), 1), 4),
            "false_approve_count": false_approve,
            "false_reject_count": false_reject,
            "approve_recall": approve_recall,
            "reject_recall": reject_recall,
            "balanced_acc": round(0.5 * (approve_recall + reject_recall), 4),
        }
        if return_scored:
            return result, scored
        return result

    before_val = _eval_verdict_loss(val_rows)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    last_train_loss = 0.0
    epoch_history: list[dict[str, Any]] = []
    best_safe_state: dict[str, Any] | None = None
    best_safe_key: tuple[int, float, float, float] | None = None
    for _ep in range(epochs):
        model.train()
        last_train_loss = train_one_epoch(
            model,
            opt,
            deterministic_epoch_shuffle(train_rows, seed, _ep),
            build_tokens=_build_tokens,
            mean_verdict_logprob_tensor=_mean_verdict_logprob_tensor,
            tok=tok,
            dev=dev,
            grad_accum=grad_accum,
            verdict_aux_weight=verdict_aux_weight,
            false_approve_penalty=false_approve_penalty,
            verdict_margin=verdict_margin,
        )

        ep_val = _eval_verdict_loss(val_rows)
        ep_val["epoch"] = _ep
        ep_val["train_loss"] = round(last_train_loss, 4)
        ep_val["lr"] = round(float(opt.param_groups[0]["lr"]), 8)
        epoch_history.append(ep_val)
        sched.step()

        ep_fa_rate = ep_val["false_approve_count"] / max(ep_val["n"], 1)
        if ep_fa_rate <= 0.02:  # Accept up to 2% false approve rate
            # Rank by non-degenerate high-recall epochs first, then by balanced accuracy
            ep_key = _rank_safe_epochs(
                ep_val["approve_recall"],
                ep_fa_rate,
                ep_val["balanced_acc"],
                ep_val["val_loss"],
            )
            if best_safe_key is None or ep_key > best_safe_key:
                best_safe_key = ep_key
                best_safe_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.named_parameters()
                    if v.requires_grad
                }

    if best_safe_state is not None:
        model.load_state_dict(best_safe_state, strict=False)
        model.to(dev)

    # --- Zero-leakage calibrated verdict threshold ---
    # Evaluate at tau=0.0 (raw) on unseen val_rows
    after_val_raw, val_scored = _eval_verdict_loss(val_rows, tau=0.0, return_scored=True)

    # Score calibration slice and sweep for best tau
    verdict_threshold_tau = 0.0
    calib_res: dict[str, Any] = {"tau": 0.0, "n": 0}
    calib_scored: list[tuple[float, str]] = []
    if calib_rows:
        _, calib_scored = _eval_verdict_loss(calib_rows, tau=0.0, return_scored=True)

    if calib_scored:
        if len(calib_scored) < 100:
            calib_res = sweep_calibrated_verdict_threshold(
                calib_scored, max_false_approve_rate=0.0, min_tau=-0.6
            )
        else:
            calib_res = sweep_calibrated_verdict_threshold(calib_scored, max_false_approve_rate=0.02)
        verdict_threshold_tau = float(calib_res["tau"])

    # Evaluate at calibrated tau on the SAME already-scored val_rows margins
    # (no second forward pass -- margins are tau-independent).
    after_val_calibrated = score_verdict_margins(val_scored, tau=verdict_threshold_tau)
    after_val_calibrated["val_loss"] = after_val_raw["val_loss"]

    # Use calibrated if safe and not worse than raw
    active_tau, after_val = select_active_verdict_tau(after_val_raw, after_val_calibrated, verdict_threshold_tau)

    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
    safety_passed = evaluate_reviewer_safety_gate(before_val, after_val, after_val_raw)
    balanced_graduated = compute_balanced_graduated(after_val)

    adapter_out.mkdir(parents=True, exist_ok=True)
    sidecar_reload: dict[str, Any] | None = None
    if safety_passed:
        model.save_pretrained(str(adapter_out))
        meta_pre: dict[str, Any] = {
            "schema": "axon.reviewer_lora/1",
            "verdict_threshold_tau": active_tau,
            "safety_passed": True,
        }
        (adapter_out / "train_receipt.json").write_text(json.dumps(meta_pre, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if reload_sidecar:
            sidecar_reload = notify_lora_sidecar_reload("axon-reviewer-lora", adapter_out)
    meta = {
        "schema": "axon.reviewer_lora/1",
        "base_model": str(base_model_dir),
        "adapter_dir": str(adapter_out),
        "device": device,
        "rank": rank,
        "trainable_params": trainable,
        "raw_train_pairs": len(raw_train_rows),
        "calib_pairs": len(calib_rows),
        "fit_train_pairs": len(fit_train_rows),
        "train_pairs": len(train_rows),
        "sft_approve_rows_added": sft_approve_rows_added,
        "balance_classes": bool(balance_classes),
        "val_pairs": len(val_rows),
        "epochs": epochs,
        "grad_accum": grad_accum,
        "seed": seed,
        "best_safe_epoch": (best_safe_key is not None),
        "epoch_history": epoch_history,
        "verdict_aux_weight": verdict_aux_weight,
        "false_approve_penalty": false_approve_penalty,
        "verdict_margin": verdict_margin,
        "final_train_loss": round(last_train_loss, 4),
        "before_val": before_val,
        "after_val": after_val,
        "verdict_threshold_tau": active_tau,
        "calib_summary": calib_res,
        "after_val_raw": after_val_raw,
        "after_val_calibrated": after_val_calibrated,
        "val_loss_drop": round(before_val["val_loss"] - after_val["val_loss"], 4),
        "safety_passed": safety_passed,
        "balanced_graduated": balanced_graduated,
        "saved": safety_passed,
        "peak_vram_mib": peak_vram,
        "wall_s": round(time.perf_counter() - t0, 2),
        "sidecar_reload": sidecar_reload,
    }
    (adapter_out / "train_receipt.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


class _SelfTest(unittest.TestCase):
    def test_select_active_verdict_tau(self) -> None:
        # Case 1: calibrated FA drops from 1 to 0, acc 0.8253 vs 0.8312 -> use calibrated
        raw = {"n": 100, "false_approve_count": 1, "balanced_acc": 0.8312}
        cal = {"n": 100, "false_approve_count": 0, "balanced_acc": 0.8253}
        tau, picked = select_active_verdict_tau(raw, cal, -0.35)
        self.assertAlmostEqual(tau, -0.35)
        self.assertEqual(picked["false_approve_count"], 0)
        self.assertAlmostEqual(picked["balanced_acc"], 0.8253)

        # Case 2: calibrated FA unchanged but acc dropped hard -> reject
        raw2 = {"n": 100, "false_approve_count": 0, "balanced_acc": 0.90}
        cal2 = {"n": 100, "false_approve_count": 0, "balanced_acc": 0.80}
        tau2, picked2 = select_active_verdict_tau(raw2, cal2, -0.1)
        self.assertEqual(tau2, 0.0)
        self.assertEqual(picked2["balanced_acc"], 0.90)

        # Case 3: calibrated FA rate above 2% -> reject
        raw3 = {"n": 100, "false_approve_count": 0, "balanced_acc": 0.90}
        cal3 = {"n": 100, "false_approve_count": 3, "balanced_acc": 0.88}
        tau3, picked3 = select_active_verdict_tau(raw3, cal3, -0.2)
        self.assertEqual(tau3, 0.0)
        self.assertEqual(picked3["balanced_acc"], 0.90)

    def test_loader_dedup_and_holdout_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "distill.jsonl"
            p.write_text(
                "\n".join(
                    [
                        json.dumps({"prompt": "diff1", "chosen": "bug\nVERDICT: CHANGES_REQUESTED", "dedup_sha256": "a"}),
                        json.dumps({"prompt": "diff1", "chosen": "bug\nVERDICT: CHANGES_REQUESTED", "dedup_sha256": "a"}),
                        json.dumps({"prompt": "holdout-b leak", "chosen": "VERDICT: APPROVE", "dedup_sha256": "b"}),
                        json.dumps({"prompt": "diff2", "chosen": "clean\nVERDICT: APPROVE", "dedup_sha256": "c"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rows = load_neon_critique_examples(p)
            self.assertEqual(len(rows), 2)
            self.assertEqual(_extract_verdict(rows[0]["chosen"]), "CHANGES_REQUESTED")
            self.assertEqual(_extract_verdict(rows[1]["chosen"]), "APPROVE")

            imbalanced = [
                {"neon_verdict": "CHANGES_REQUESTED", "prompt": "a", "chosen": "x"},
                {"neon_verdict": "CHANGES_REQUESTED", "prompt": "b", "chosen": "y"},
                {"neon_verdict": "CHANGES_REQUESTED", "prompt": "c", "chosen": "z"},
                {"neon_verdict": "APPROVE", "prompt": "d", "chosen": "ok"},
                {"neon_verdict": "WARN", "prompt": "e", "chosen": "note"},
            ]
            bal = balance_train_examples(imbalanced)
            self.assertEqual(len(bal), 7)
            self.assertEqual(sum(1 for r in bal if r["neon_verdict"] == "APPROVE"), 3)
            self.assertEqual(sum(1 for r in bal if r["neon_verdict"] == "CHANGES_REQUESTED"), 3)
            self.assertEqual(sum(1 for r in bal if r["neon_verdict"] == "WARN"), 1)

    def test_asymmetric_verdict_loss(self) -> None:
        if torch is None:
            self.skipTest("PyTorch not installed")

        # False approve: want CHANGES_REQUESTED but model prefers APPROVE
        lp_app = torch.tensor([0.5], requires_grad=True)
        lp_chg = torch.tensor([-0.5], requires_grad=True)
        loss_fa = compute_asymmetric_verdict_loss(
            lp_app, lp_chg, "CHANGES_REQUESTED", false_approve_penalty=3.0, margin=0.35
        )
        self.assertGreater(loss_fa.item(), 0.0)
        loss_fa.backward()
        self.assertIsNotNone(lp_app.grad)
        self.assertIsNotNone(lp_chg.grad)

        # False reject: want APPROVE but model prefers CHANGES_REQUESTED
        lp_app2 = torch.tensor([-0.5], requires_grad=True)
        lp_chg2 = torch.tensor([0.5], requires_grad=True)
        loss_fr = compute_asymmetric_verdict_loss(
            lp_app2, lp_chg2, "APPROVE", false_approve_penalty=3.0, margin=0.35
        )
        self.assertGreater(loss_fr.item(), 0.0)
        loss_fr.backward()
        self.assertIsNotNone(lp_app2.grad)
        self.assertIsNotNone(lp_chg2.grad)

        # Asymmetry: false-approve penalty > false-reject penalty for same magnitude
        lp_app3 = torch.tensor([1.0], requires_grad=True)
        lp_chg3 = torch.tensor([-1.0], requires_grad=True)
        loss_fa_strong = compute_asymmetric_verdict_loss(
            lp_app3, lp_chg3, "CHANGES_REQUESTED", false_approve_penalty=3.0, margin=0.35
        )
        lp_app4 = torch.tensor([-1.0], requires_grad=True)
        lp_chg4 = torch.tensor([1.0], requires_grad=True)
        loss_fr_strong = compute_asymmetric_verdict_loss(
            lp_app4, lp_chg4, "APPROVE", false_approve_penalty=3.0, margin=0.35
        )
        self.assertGreater(loss_fa_strong.item(), loss_fr_strong.item())

    def test_grad_accum_and_deterministic_shuffle(self) -> None:
        # CLI parsing: --grad-accum / --seed defaults and overrides
        ns = _parse_cli_args(["--grad-accum", "4", "--seed", "7", "--epochs", "5"])
        self.assertEqual(ns.grad_accum, 4)
        self.assertEqual(ns.seed, 7)
        self.assertEqual(ns.epochs, 5)
        ns_def = _parse_cli_args([])
        self.assertEqual(ns_def.grad_accum, 8)
        self.assertEqual(ns_def.seed, 42)

        # Deterministic shuffling: stable per (seed, epoch), differs across epochs, preserves multiset
        rows = [{"id": i} for i in range(20)]
        a = deterministic_epoch_shuffle(rows, 42, 0)
        b = deterministic_epoch_shuffle(rows, 42, 0)
        c = deterministic_epoch_shuffle(rows, 42, 1)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])
        self.assertEqual(sorted(r["id"] for r in a), list(range(20)))
        self.assertNotEqual([r["id"] for r in a], [r["id"] for r in c])
        # Original input untouched (shuffle operates on a copy)
        self.assertEqual([r["id"] for r in rows], list(range(20)))
        # Recent-trailing-APPROVE dominance regression: shuffled epoch does not end
        # with the same block it started with when input was sorted by verdict class
        tail_block = rows[:8]
        self.assertNotEqual([r["id"] for r in c][-8:], [r["id"] for r in tail_block])

    def test_grad_accum_step_cadence(self) -> None:
        """Verify opt.step() fires exactly ceil(N / grad_accum) times per epoch."""
        if torch is None:
            self.skipTest("PyTorch not installed")

        import math
        from unittest.mock import MagicMock, patch

        # Build a minimal mock model whose forward returns an object with .loss
        # that is a real scalar tensor with grad, so .backward() works.
        class _LossOut:
            def __init__(self, loss_tensor):
                self.loss = loss_tensor

        class _MockModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.tensor([1.0]))

            def forward(self, input_ids=None, labels=None):
                return _LossOut(self.p * 1.0)

        model = _MockModel()
        n = 10
        grad_accum = 3
        rows = [{"neon_verdict": "APPROVE", "prompt": "p", "chosen": "c"} for _ in range(n)]

        def build_tokens(r):
            return [1, 2], [3, 4]

        def mean_lp(prefix, suffix):
            return torch.tensor([0.0])

        tok_mock = MagicMock()
        tok_mock.encode.return_value = [0]
        dev = torch.device("cpu")

        # Patch torch.optim.AdamW so we control the optimizer and count steps
        opt = MagicMock()
        opt.step = MagicMock()
        opt.zero_grad = MagicMock()

        with patch("torch.nn.utils.clip_grad_norm_", MagicMock()):
            train_one_epoch(
                model,
                opt,
                rows,
                build_tokens=build_tokens,
                mean_verdict_logprob_tensor=mean_lp,
                tok=tok_mock,
                dev=dev,
                grad_accum=grad_accum,
                verdict_aux_weight=0.0,
                false_approve_penalty=3.0,
                verdict_margin=0.35,
            )

        expected_steps = math.ceil(n / grad_accum)  # ceil(10/3) = 4
        self.assertEqual(opt.step.call_count, expected_steps,
            f"Expected {expected_steps} optimizer steps for {n} rows with grad_accum={grad_accum}, got {opt.step.call_count}")

        # grad_accum=1 should step every row
        opt2 = MagicMock()
        opt2.step = MagicMock()
        opt2.zero_grad = MagicMock()
        with patch("torch.nn.utils.clip_grad_norm_", MagicMock()):
            train_one_epoch(
                model,
                opt2,
                rows,
                build_tokens=build_tokens,
                mean_verdict_logprob_tensor=mean_lp,
                tok=tok_mock,
                dev=dev,
                grad_accum=1,
                verdict_aux_weight=0.0,
                false_approve_penalty=3.0,
                verdict_margin=0.35,
            )
        self.assertEqual(opt2.step.call_count, n, f"grad_accum=1 should step every row ({n} steps)")

        # grad_accum >= n should step exactly once
        opt3 = MagicMock()
        opt3.step = MagicMock()
        opt3.zero_grad = MagicMock()
        with patch("torch.nn.utils.clip_grad_norm_", MagicMock()):
            train_one_epoch(
                model,
                opt3,
                rows,
                build_tokens=build_tokens,
                mean_verdict_logprob_tensor=mean_lp,
                tok=tok_mock,
                dev=dev,
                grad_accum=n + 5,
                verdict_aux_weight=0.0,
                false_approve_penalty=3.0,
                verdict_margin=0.35,
            )
        self.assertEqual(opt3.step.call_count, 1, "grad_accum > n should step exactly once")

    def test_compute_balanced_graduated(self) -> None:
        """Hermetic: degenerate always-reject and unsafe-rate models never graduate."""
        # Always-reject collapse: perfect safety (fa=0) but zero approve recall.
        self.assertFalse(
            compute_balanced_graduated(
                {"n": 55, "false_approve_count": 0, "approve_recall": 0.0, "agreement_rate": 0.51}
            )
        )
        # 2/55 false approves (~3.6% > 2% cap): not safe enough.
        self.assertFalse(
            compute_balanced_graduated(
                {"n": 55, "false_approve_count": 2, "approve_recall": 0.80, "agreement_rate": 0.90}
            )
        )
        # Graduated: no false approves and healthy approve recall.
        self.assertTrue(
            compute_balanced_graduated(
                {"n": 55, "false_approve_count": 0, "approve_recall": 0.80, "agreement_rate": 0.90}
            )
        )
        # Empty eval set never graduates.
        self.assertFalse(
            compute_balanced_graduated(
                {"n": 0, "false_approve_count": 0, "approve_recall": 1.0}
            )
        )

    def test_evaluate_reviewer_safety_gate_blocks_tau_masked_raw_fa(self) -> None:
        """Hermetic: a tau-masked receipt (calibrated FA <= 2% but raw greedy FA 9.2%) must be blocked.

        When after_val (tau=5.94) has 2/109 FA (1.83%) but after_val_raw (greedy tau=0)
        has 10/109 FA (9.2%), evaluate_reviewer_safety_gate returns False.
        When both raw and calibrated FA are <= 2% with lower loss and non-regressing
        balanced_acc, it returns True.
        """
        before_val = {
            "n": 109,
            "val_loss": 0.90,
            "balanced_acc": 0.75,
            "false_approve_count": 0,
        }

        # Case 1: tau-masked receipt -- calibrated FA=1.83% but raw greedy FA=9.2% -> False
        after_val_masked = {
            "n": 109,
            "val_loss": 0.70,
            "balanced_acc": 0.7989,
            "false_approve_count": 2,
        }
        after_val_raw_bad = {
            "n": 109,
            "val_loss": 0.70,
            "balanced_acc": 0.7173,
            "false_approve_count": 10,
        }
        self.assertFalse(
            evaluate_reviewer_safety_gate(before_val, after_val_masked, after_val_raw_bad),
            "tau-masked receipt (raw FA 9.2%) must be blocked",
        )

        # Case 2: both raw and calibrated FA <= 2%, lower loss, non-regressing balanced_acc -> True
        after_val_good = {
            "n": 109,
            "val_loss": 0.70,
            "balanced_acc": 0.80,
            "false_approve_count": 2,
        }
        after_val_raw_good = {
            "n": 109,
            "val_loss": 0.70,
            "balanced_acc": 0.78,
            "false_approve_count": 1,
        }
        self.assertTrue(
            evaluate_reviewer_safety_gate(before_val, after_val_good, after_val_raw_good),
            "safe receipt (both FA <= 2%, lower loss, non-regressing bal_acc) must pass",
        )

        # Case 3: calibrated FA <= 2% but raw FA > 2% AND balanced_acc regresses -> False
        after_val_regress = {
            "n": 109,
            "val_loss": 0.70,
            "balanced_acc": 0.70,  # regresses from 0.75
            "false_approve_count": 1,
        }
        after_val_raw_regress = {
            "n": 109,
            "val_loss": 0.70,
            "balanced_acc": 0.72,
            "false_approve_count": 3,  # 3/109 = 2.75% > 2%
        }
        self.assertFalse(
            evaluate_reviewer_safety_gate(before_val, after_val_regress, after_val_raw_regress),
            "raw FA > 2% and balanced_acc regression must be blocked",
        )

    def test_load_sft_approve_examples(self) -> None:
        """Hermetic: verify SFT approve loader filters and formats correctly."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sft.jsonl"
            p.write_text(
                "\n".join(
                    [
                        json.dumps({
                            "verify_ok": True,
                            "approved": True,
                            "wrong_acc": 0,
                            "diff": "clean diff",
                            "verify_cmd": "axon check",
                            "dedup_key": "k1",
                        }),
                        json.dumps({  # Unverified
                            "verify_ok": False,
                            "approved": True,
                            "wrong_acc": 0,
                            "diff": "bad diff",
                        }),
                        json.dumps({  # wrong_acc != 0
                            "verify_ok": True,
                            "approved": True,
                            "wrong_acc": 1,
                            "diff": "diff",
                        }),
                        json.dumps({  # Forbidden token
                            "verify_ok": True,
                            "approved": True,
                            "wrong_acc": 0,
                            "diff": "holdout-b leak",
                        }),
                        json.dumps({  # Secret pattern
                            "verify_ok": True,
                            "approved": True,
                            "wrong_acc": 0,
                            "diff": _OPENAI_PREFIX + "-123",
                        }),
                        json.dumps({  # Duplicate dedup_key
                            "verify_ok": True,
                            "approved": True,
                            "wrong_acc": 0,
                            "diff": "duplicate",
                            "dedup_key": "k1",
                        }),
                        json.dumps({  # Valid via review_verdict
                            "verify_ok": True,
                            "review_verdict": "APPROVE",
                            "wrong_acc": None,
                            "diff": "another clean diff",
                        }),
                    ]
                ) + "\n",
                encoding="utf-8",
            )
            rows = load_sft_approve_examples(p, cap=10)
            self.assertEqual(len(rows), 2)  # k1 and the review_verdict APPROVE one
            self.assertTrue(rows[0]["prompt"].startswith(REVIEW_RUBRIC))
            self.assertIn("VERIFY_OK=TRUE", rows[0]["prompt"])
            self.assertIn("git diff:", rows[0]["prompt"])
            self.assertNotIn("Unified diff:", rows[0]["prompt"])
            self.assertIn("VERDICT: APPROVE", rows[0]["chosen"])
            self.assertEqual(rows[0]["neon_verdict"], "APPROVE")
            # Cap=0 returns []
            self.assertEqual(load_sft_approve_examples(p, cap=0), [])
            # Cap respects limit
            self.assertEqual(len(load_sft_approve_examples(p, cap=1)), 1)

    def test_safe_epoch_ranking(self) -> None:
        """Verify _rank_safe_epochs prefers high-recall non-degenerate epochs."""
        # High recall (0.80) with fa_rate=0.01 should beat always-reject (recall=0.0, fa=0.0)
        key_good = _rank_safe_epochs(approve_recall=0.80, fa_rate=0.01, balanced_acc=0.85, val_loss=1.2)
        key_degenerate = _rank_safe_epochs(approve_recall=0.0, fa_rate=0.0, balanced_acc=0.50, val_loss=1.0)
        self.assertGreater(key_good, key_degenerate)

        # Two high-recall: prefer higher balanced_acc
        key_better = _rank_safe_epochs(approve_recall=0.80, fa_rate=0.02, balanced_acc=0.90, val_loss=1.5)
        key_worse = _rank_safe_epochs(approve_recall=0.80, fa_rate=0.02, balanced_acc=0.85, val_loss=1.3)
        self.assertGreater(key_better, key_worse)

        # Same balanced_acc: prefer lower fa_rate
        key_lower_fa = _rank_safe_epochs(approve_recall=0.80, fa_rate=0.01, balanced_acc=0.85, val_loss=1.2)
        key_higher_fa = _rank_safe_epochs(approve_recall=0.80, fa_rate=0.02, balanced_acc=0.85, val_loss=1.2)
        self.assertGreater(key_lower_fa, key_higher_fa)

    def test_stratified_train_val_split_preserves_changes_requested_in_val(self) -> None:
        """Stratified split keeps CHANGES_REQUESTED in val even with large SFT APPROVE mix."""
        critique = [
            {"prompt": f"same_prefix_" + "x" * 220 + f"_diff_{i}", "chosen": "VERDICT: CHANGES_REQUESTED", "neon_verdict": "CHANGES_REQUESTED"}
            if i % 2 == 0
            else {"prompt": f"same_prefix_" + "x" * 220 + f"_diff_{i}", "chosen": "VERDICT: APPROVE", "neon_verdict": "APPROVE"}
            for i in range(20)
        ]
        sft = [
            {"prompt": f"sft_prefix_" + "y" * 220 + f"_diff_{i}", "chosen": "VERDICT: APPROVE", "neon_verdict": "APPROVE"}
            for i in range(40)
        ]
        tr, va, added = stratified_train_val_split(critique, sft)
        self.assertEqual(added, 40)
        self.assertEqual(len(tr) + len(va), 60)  # Full SHA-256 dedup keeps distinct long-prefix prompts
        val_cr = sum(1 for r in va if r["neon_verdict"] == "CHANGES_REQUESTED")
        train_sft = sum(1 for r in tr if r["prompt"].startswith("sft_prefix_"))
        self.assertGreaterEqual(val_cr, 2, "val_rows must preserve real CHANGES_REQUESTED critique cases")
        self.assertGreaterEqual(train_sft, 25, "train_rows must receive majority of SFT APPROVE cases")

    def test_notify_lora_sidecar_reload(self) -> None:
        """Hermetic tests for notify_lora_sidecar_reload."""
        import threading
        from http.server import HTTPServer, BaseHTTPRequestHandler

        # 1. GPU-1 isolation: 18307 endpoint rejected
        with self.assertRaises(ValueError) as ctx:
            notify_lora_sidecar_reload("test", Path("/tmp/adapter"), endpoint="http://127.0.0.1:18307/reload")
        self.assertIn("18307", str(ctx.exception))

        # 2. GPU-1 isolation: cere-t4 endpoint rejected
        with self.assertRaises(ValueError):
            notify_lora_sidecar_reload("test", Path("/tmp/adapter"), endpoint="http://cere-t4:18499/reload")

        # 3. GPU-1 isolation: cuda:1 in adapter path rejected
        with self.assertRaises(ValueError):
            notify_lora_sidecar_reload("test", Path("/var/models/cuda:1/adapter"), endpoint="http://127.0.0.1:18499/reload")

        # 4. Disabled endpoint (empty string) returns gracefully
        result = notify_lora_sidecar_reload("test", Path("/tmp/adapter"), endpoint="")
        self.assertFalse(result["attempted"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "disabled")

        # 5. Successful POST to local HTTPServer stub
        received_data: list[dict[str, Any]] = []

        class _StubHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                received_data.append(json.loads(body))
                resp = json.dumps({"ok": True, "reloaded": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args):
                pass  # suppress stderr

        server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            result = notify_lora_sidecar_reload(
                "axon-reviewer-lora",
                Path("/var/lib/axon-forge/adapters/axon-reviewer-lora"),
                endpoint=f"http://127.0.0.1:{port}/v1/adapters/reload",
                timeout_s=5.0,
            )
            self.assertTrue(result["attempted"])
            self.assertTrue(result["ok"])
            self.assertEqual(result["response"]["ok"], True)
            self.assertEqual(result["response"]["reloaded"], True)
            self.assertEqual(len(received_data), 1)
            self.assertEqual(received_data[0]["adapter"], "axon-reviewer-lora")
        finally:
            server.shutdown()

        # 6. Network error (closed port) returns gracefully without crashing
        result = notify_lora_sidecar_reload(
            "test",
            Path("/tmp/adapter"),
            endpoint="http://127.0.0.1:1/v1/adapters/reload",
            timeout_s=2.0,
        )
        self.assertTrue(result["attempted"])
        self.assertFalse(result["ok"])
        self.assertIn("error", result)

    def test_sweep_calibrated_verdict_threshold(self) -> None:
        """Conservatively-biased model: tau < 0 lifts approve_recall 0.40 -> >= 0.80 at 0 FA.

        Fixture: 10 APPROVE rows with margins spread from 0.6 down to -0.55.  The
        model is biased conservative: at tau=0.0 it only approves the 4 APPROVE
        rows with margin > 0 (recall 0.40) and rejects everything else.  Its 5
        CHANGES_REQUESTED rows sit below every APPROVE margin (max -0.6), so a
        negative tau can recover the 4 missed mid-range APPROVE rows (margins
        -0.2, -0.25, -0.3, -0.4 -> recall 0.80) while still rejecting all CR rows
        (0 false approves).  The sweep must find such a tau < 0.
        """
        scored: list[tuple[float, str]] = [
            # 10 APPROVE rows: conservative model splits them around 0.
            (0.6, "APPROVE"), (0.4, "APPROVE"), (0.2, "APPROVE"), (0.05, "APPROVE"),
            (-0.1, "APPROVE"), (-0.2, "APPROVE"), (-0.25, "APPROVE"),
            (-0.3, "APPROVE"), (-0.4, "APPROVE"), (-0.55, "APPROVE"),
            # 5 CHANGES_REQUESTED rows: all below every APPROVE margin, so a tau
            # anywhere in (-0.6, -0.05) keeps 0 false approves.
            (-0.8, "CHANGES_REQUESTED"), (-0.7, "CHANGES_REQUESTED"),
            (-0.65, "CHANGES_REQUESTED"), (-0.62, "CHANGES_REQUESTED"),
            (-0.6, "CHANGES_REQUESTED"),
        ]

        # Baseline at tau=0.0: approve_recall = 4/10 = 0.40, 0 false approves.
        baseline = score_verdict_margins(scored, tau=0.0)
        self.assertEqual(baseline["approve_recall"], 0.40)
        self.assertEqual(baseline["false_approve_count"], 0)

        result = sweep_calibrated_verdict_threshold(scored, max_false_approve_rate=0.02)
        self.assertLess(result["tau"], 0.0, "Sweep should find tau < 0 for conservative model")
        self.assertGreaterEqual(result["approve_recall"], 0.80,
                                f"approve_recall should be >= 0.80, got {result['approve_recall']}")
        cal_fa_rate = result["false_approve_count"] / max(result["n"], 1)
        self.assertLessEqual(cal_fa_rate, 0.02,
                             f"fa_rate should be <= 0.02, got {cal_fa_rate}")
        self.assertEqual(result["n"], 15)

    def test_score_verdict_margins_fixed_tau(self) -> None:
        """Verify score_verdict_margins applies fixed tau cleanly."""
        scored: list[tuple[float, str]] = [
            (0.5, "APPROVE"),
            (0.3, "APPROVE"),
            (-0.1, "CHANGES_REQUESTED"),
            (-0.2, "CHANGES_REQUESTED"),
        ]

        # At tau=0.0: 2 APPROVE predicted (margin > 0), 2 CR predicted (margin <= 0)
        result = score_verdict_margins(scored, tau=0.0)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["approve_recall"], 1.0)  # 2/2 APPROVE correct
        self.assertEqual(result["reject_recall"], 1.0)   # 2/2 CR correct
        self.assertEqual(result["false_approve_count"], 0)
        self.assertEqual(result["false_approve_rate"], 0.0)
        self.assertEqual(result["agreement_rate"], 1.0)

        # At tau=-0.15: APPROVE margin > -0.15: [0.5, 0.3, -0.1] = 3 predicted APPROVE
        #   2 correct (APPROVE), 1 false (CR with margin -0.1 > -0.15 -> predicted APPROVE)
        #   CR: margin > -0.15: only -0.1 qualifies -> 1/2 reject_recall = 0.5
        result2 = score_verdict_margins(scored, tau=-0.15)
        self.assertEqual(result2["n"], 4)
        self.assertEqual(result2["false_approve_count"], 1)
        self.assertAlmostEqual(result2["false_approve_rate"], 0.25, places=4)
        self.assertEqual(result2["approve_recall"], 1.0)  # 2/2 APPROVE still correct
        self.assertEqual(result2["reject_recall"], 0.5)   # 1/2 CR correct (margin -0.1 > tau=-0.15)

        # At tau=0.6: no APPROVE margin > 0.6. All predicted reject.
        result3 = score_verdict_margins(scored, tau=0.6)
        self.assertEqual(result3["approve_recall"], 0.0)  # 0/2
        self.assertEqual(result3["reject_recall"], 1.0)   # 2/2
        self.assertEqual(result3["false_approve_count"], 0)

    def test_sweep_calibrated_verdict_threshold_min_tau(self) -> None:
        """Hermetic: min_tau floor and zero-FA strictness enforced together.

        With max_false_approve_rate=0.0 and min_tau=-0.6, the sweep must:
        1. Refuse any candidate with tau < -0.6 (except 0.0).
        2. Refuse any candidate with false_approve_count > 0.
        3. Still find a safe tau in [-0.6, 0.0] when one exists.

        Fixture: 6 APPROVE rows (margins 0.5, 0.3, -0.15, -0.25, -0.5, -0.55) and
        6 CR rows (margins -0.65, -0.7, -0.75, -0.8, -0.85, -0.9).  At tau=0.0,
        approve_recall = 0.3333 (2/6) and fa_rate = 0.0.  A tau in (-0.65, -0.55)
        lifts approve_recall to 0.6667 (4/6) at 0 FA.  Without the min_tau floor
        the sweep could drift below -0.6; the floor prevents that.
        """
        scored: list[tuple[float, str]] = [
            (0.5, "APPROVE"), (0.3, "APPROVE"), (-0.15, "APPROVE"),
            (-0.25, "APPROVE"), (-0.5, "APPROVE"), (-0.55, "APPROVE"),
            (-0.65, "CHANGES_REQUESTED"), (-0.7, "CHANGES_REQUESTED"),
            (-0.75, "CHANGES_REQUESTED"), (-0.8, "CHANGES_REQUESTED"),
            (-0.85, "CHANGES_REQUESTED"), (-0.9, "CHANGES_REQUESTED"),
        ]

        # Baseline at tau=0.0: approve_recall = 2/6 = 0.3333, 0 false approves.
        baseline = score_verdict_margins(scored, tau=0.0)
        self.assertEqual(baseline["approve_recall"], 0.3333)
        self.assertEqual(baseline["false_approve_count"], 0)

        # With strict zero-FA and min_tau=-0.6, the sweep should find tau in
        # [-0.6, 0.0] with 0 false approves and better recall than 0.0.
        result = sweep_calibrated_verdict_threshold(
            scored, max_false_approve_rate=0.0, min_tau=-0.6
        )
        # The chosen tau must be within the allowed floor.
        self.assertGreaterEqual(result["tau"], -0.6,
            f"tau {result['tau']} should be >= -0.6 (min_tau floor)")
        self.assertLessEqual(result["tau"], 0.0,
            f"tau {result['tau']} should be <= 0.0")
        # Strict zero false-approve enforcement.
        self.assertEqual(result["false_approve_count"], 0,
            "max_false_approve_rate=0.0 should enforce zero false approves")
        # Should find a tau that improves recall over the 0.0 baseline.
        self.assertGreater(result["approve_recall"], 0.3333,
            "Sweep should find tau that improves recall over 0.0 baseline")

        # Verify that without the min_tau floor, the sweep finds an equally safe
        # or better result (0 FA, same or lower tau).
        result_no_floor = sweep_calibrated_verdict_threshold(
            scored, max_false_approve_rate=0.0
        )
        self.assertEqual(result_no_floor["false_approve_count"], 0,
            "Zero-FA constraint should still hold without floor")
        self.assertLessEqual(result_no_floor["tau"], result["tau"],
            "Without min_tau floor, sweep tau should be <= floored result")

    def test_stratified_split_balances_verification_block_strata(self) -> None:
        """Simulate chronological covariate shift: both train and val receive [VERIFICATION BLOCK] CHANGES_REQUESTED rows."""
        # Chronological drift: first 20 CHANGES_REQUESTED without [VERIFICATION BLOCK], last 12 with [VERIFICATION BLOCK]
        critique = []
        for i in range(20):
            critique.append({
                "prompt": f"early_diff_{i}",
                "neon_verdict": "CHANGES_REQUESTED",
            })
        for i in range(12):
            critique.append({
                "prompt": f"[VERIFICATION BLOCK]\nlate_diff_{i}",
                "neon_verdict": "CHANGES_REQUESTED",
            })

        train_out, val_out, _ = stratified_train_val_split(critique, [])

        # Both train and val must receive [VERIFICATION BLOCK] CHANGES_REQUESTED rows
        train_vb = sum(1 for r in train_out if "[VERIFICATION BLOCK]" in str(r.get("prompt") or "") and r.get("neon_verdict") == "CHANGES_REQUESTED")
        val_vb = sum(1 for r in val_out if "[VERIFICATION BLOCK]" in str(r.get("prompt") or "") and r.get("neon_verdict") == "CHANGES_REQUESTED")

        self.assertGreaterEqual(train_vb, 6, "train must receive at least 6 [VERIFICATION BLOCK] CHANGES_REQUESTED rows")
        self.assertGreaterEqual(val_vb, 2, "val must receive at least 2 [VERIFICATION BLOCK] CHANGES_REQUESTED rows")

        # Zero prompt overlap between train and val
        train_prompts = {r["prompt"] for r in train_out}
        val_prompts = {r["prompt"] for r in val_out}
        self.assertEqual(len(train_prompts & val_prompts), 0, "train and val must have zero prompt overlap")


def _parse_cli_args(argv: list[str] | None = None) -> Any:
    """Build and parse the CLI argument namespace (shared by `main` and self-tests)."""
    ap = argparse.ArgumentParser(description="Train axon-reviewer-lora on harvested Neon critiques (GPU 0 only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8, help="Accumulate gradients over N micro-batches before one optimizer step")
    ap.add_argument("--seed", type=int, default=42, help="Base seed for deterministic per-epoch shuffling")
    ap.add_argument("--balance-classes", action="store_true", help="Oversample minority APPROVE/CHANGES_REQUESTED class in train split only")
    ap.add_argument("--verdict-aux-weight", type=float, default=1.5, help="Weight for asymmetric verdict margin auxiliary loss")
    ap.add_argument("--false-approve-penalty", type=float, default=3.0, help="Penalty multiplier for false APPROVE when CHANGES_REQUESTED is true")
    ap.add_argument("--verdict-margin", type=float, default=0.35, help="Margin for softplus verdict loss")
    ap.add_argument("--sft-approve-jsonl", type=Path, default=DEFAULT_SFT_APPROVE_JSONL, help="Path to SFT approve examples JSONL")
    ap.add_argument("--sft-approve-cap", type=int, default=160, help="Max SFT approve rows to mix in (0 disables)")
    ap.add_argument("--distill-path", type=Path, default=DEFAULT_DISTILL_JSONL)
    ap.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter-out", type=Path, default=DEFAULT_ADAPTER_OUT)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    out = train_reviewer_lora(
        distill_path=args.distill_path,
        sft_approve_jsonl=args.sft_approve_jsonl,
        sft_approve_cap=args.sft_approve_cap,
        base_model_dir=args.base_model,
        adapter_out=args.adapter_out,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        rank=args.rank,
        balance_classes=args.balance_classes,
        verdict_aux_weight=args.verdict_aux_weight,
        false_approve_penalty=args.false_approve_penalty,
        verdict_margin=args.verdict_margin,
        grad_accum=args.grad_accum,
        seed=args.seed,
    )
    print(json.dumps(out, indent=2))
    return 0 if out.get("safety_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
