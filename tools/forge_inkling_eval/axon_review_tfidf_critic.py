#!/usr/bin/env python3
"""Sub-millisecond Hashed N-Gram + Structural-Diff Logistic Code-Review Critic.

Pure-Python stdlib, CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero eval/exec, zero shell=True.
Trains an L2-regularized sparse logistic regression critic with temperature calibration
on Neon-labeled dual-review pairs (`APPROVE` vs `CHANGES_REQUESTED`) and evaluates exact
Mann-Whitney U ROC-AUC, 10-bin ECE, and safe-approve threshold (<= 2% false-approve rate).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import math
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.forge.review_tfidf_critic/1"
DEFAULT_DATA_PATH = Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl")
DEFAULT_MODEL_PATH = Path("/var/lib/axon-forge/models/axon_review_tfidf_critic_v1.json")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/AXON_REVIEW_TFIDF_CRITIC_REPORT.json")
MAX_FALSE_APPROVE_RATE = 0.02

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,32}|[0-9]+|==|!=|<=|>=|\+=|-=|->|::")
_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("risk_shell_true", re.compile(r"shell\s*=\s*True", re.IGNORECASE)),
    ("risk_eval_call", re.compile(r"\beval\s*\(")),
    ("risk_exec_call", re.compile(r"\bexec\s*\(")),
    ("risk_bare_except", re.compile(r"except\s*:")),
    ("risk_todo_fixme", re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")),
    ("risk_unsafe_rust", re.compile(r"\b(unsafe|transmute|from_raw_parts)\b")),
    ("risk_unwrap", re.compile(r"\.unwrap\s*\(")),
    ("risk_sql_fstring", re.compile(r"execute\s*\(\s*f[\"']")),
    ("risk_os_system", re.compile(r"\bos\.system\s*\(")),
    ("good_assert_test", re.compile(r"\b(assert|unittest|self_test|test_)\b")),
    ("good_atomic_replace", re.compile(r"\bos\.replace\s*\(")),
    ("good_try_except", re.compile(r"\btry\s*:")),
    ("good_type_hints", re.compile(r"->\s*[A-Za-z_][A-Za-z0-9_\[\]| ]*:")),
)


def _bucket(key: str, n_buckets: int) -> int:
    digest = hashlib.blake2b(key.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n_buckets


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _strip_prompt_wrapper(raw: str) -> str:
    txt = raw or ""
    low = txt.lower()
    idx = low.find("git diff:")
    if idx >= 0:
        return txt[idx:]
    return txt


def extract_diff_features(text: str, n_buckets: int = 4096) -> dict[int, float]:
    """Extract L2-normalized hashed unigrams, bigrams, and structural code-risk indicators."""
    body = _strip_prompt_wrapper(text)[:16000]
    feats: dict[int, float] = {}
    tokens = [t.lower() for t in _TOKEN_RE.findall(body)[:1200]]

    # Word unigrams and bigrams
    for i, tok in enumerate(tokens):
        b = _bucket(f"u:{tok}", n_buckets)
        feats[b] = feats.get(b, 0.0) + 1.0
        if i + 1 < len(tokens):
            b2 = _bucket(f"b:{tok}|{tokens[i + 1]}", n_buckets)
            feats[b2] = feats.get(b2, 0.0) + 0.7

    # Structural diff metrics (added/removed lines, diff size, test/risk patterns)
    lines = body.splitlines()
    n_lines = len(lines)
    added_lines = [ln[1:] for ln in lines if ln.startswith("+") and not ln.startswith("+++")]
    removed_lines = [ln[1:] for ln in lines if ln.startswith("-") and not ln.startswith("---")]
    added_text = "\n".join(added_lines) if added_lines else body

    struct_signals: list[tuple[str, float]] = [
        ("s:log_lines", math.log1p(n_lines) * 0.5),
        ("s:log_added", math.log1p(len(added_lines)) * 0.5),
        ("s:log_removed", math.log1p(len(removed_lines)) * 0.5),
        ("s:add_ratio", (len(added_lines) + 1.0) / (len(added_lines) + len(removed_lines) + 2.0)),
    ]
    for name, pat in _RISK_PATTERNS:
        hits = len(pat.findall(added_text))
        if hits > 0:
            struct_signals.append((f"s:{name}", min(3.0, math.log1p(hits)) * 2.5))
    for k, val in struct_signals:
        bk = _bucket(k, n_buckets)
        feats[bk] = feats.get(bk, 0.0) + val

    # L2 normalize
    norm = math.sqrt(sum(v * v for v in feats.values()))
    if norm > 1e-12:
        inv = 1.0 / norm
        for k in list(feats.keys()):
            feats[k] *= inv
    return feats


def _roc_auc(pairs: list[tuple[float, int]]) -> float:
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if not pos or not neg:
        return 0.5
    ordered = sorted(pairs, key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    n = len(ordered)
    while i < n:
        j = i
        while j + 1 < n and ordered[j + 1][0] == ordered[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if ordered[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / float(len(pos) * len(neg))


def _ece(pairs: list[tuple[float, int]], bins: int = 10) -> float:
    if not pairs:
        return 0.0
    total = 0.0
    n = len(pairs)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        grp = [(p, y) for p, y in pairs if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if grp:
            avg_p = sum(p for p, _ in grp) / len(grp)
            avg_y = sum(y for _, y in grp) / len(grp)
            total += (len(grp) / n) * abs(avg_p - avg_y)
    return total


def _safe_threshold(pairs: list[tuple[float, int]]) -> tuple[float, float]:
    neg = [p for p, y in pairs if y == 0]
    if not neg or not pairs:
        return 1.0, 0.0
    best_thr = 1.0
    best_cov = 0.0
    for thr in sorted({round(p, 5) for p, _ in pairs} | {1.0}):
        far = sum(1 for p in neg if p >= thr) / len(neg)
        if far <= MAX_FALSE_APPROVE_RATE:
            cov = sum(1 for p, _ in pairs if p >= thr) / len(pairs) * 100.0
            best_thr = float(thr)
            best_cov = round(cov, 2)
            break
    return round(best_thr, 6), best_cov


def _parse_label_and_text(rec: dict[str, Any]) -> tuple[str, int] | None:
    text = str(rec.get("diff") or rec.get("prompt") or "").strip()
    if not text:
        return None
    if "label" in rec and rec["label"] in (0, 1):
        return text, int(rec["label"])
    verdict = str(rec.get("neon_verdict") or rec.get("verdict") or "").upper()
    if verdict == "APPROVE":
        return text, 1
    if verdict == "CHANGES_REQUESTED":
        return text, 0
    chosen = str(rec.get("chosen") or "").upper()
    if "VERDICT: APPROVE" in chosen or chosen.startswith("APPROVE"):
        return text, 1
    if "VERDICT: CHANGES_REQUESTED" in chosen or chosen.startswith("CHANGES_REQUESTED"):
        return text, 0
    return None


def load_labeled_rows(data_path: Path) -> list[tuple[str, int]]:
    if not data_path.is_file():
        return []
    out: list[tuple[str, int]] = []
    for line in data_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            parsed = _parse_label_and_text(rec)
            if parsed is not None:
                out.append(parsed)
    return out


def train_critic(
    rows: list[tuple[str, int]],
    *,
    n_buckets: int = 4096,
    epochs: int = 12,
    lr: float = 0.4,
    l2: float = 1e-4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train sparse L2 logistic regression on chronological 80/20 split with val temperature calibration."""
    if len(rows) < 10:
        raise ValueError(f"insufficient rows: {len(rows)}")
    t0 = time.perf_counter()
    split = max(2, int(len(rows) * 0.8))
    train_rows = rows[:split]
    val_rows = rows[split:]
    if len({y for _, y in train_rows}) < 2 or len({y for _, y in val_rows}) < 2:
        # Stratified fallback only when chronological tail is single-class
        pos = [r for r in rows if r[1] == 1]
        neg = [r for r in rows if r[1] == 0]
        sp, sn = max(1, int(len(pos) * 0.8)), max(1, int(len(neg) * 0.8))
        train_rows = pos[:sp] + neg[:sn]
        val_rows = pos[sp:] + neg[sn:]

    x_tr = [(extract_diff_features(txt, n_buckets=n_buckets), y) for txt, y in train_rows]
    x_va = [(extract_diff_features(txt, n_buckets=n_buckets), y) for txt, y in val_rows]

    # Balanced class weights so minority class gets equal gradient mass
    n_pos = sum(1 for _, y in x_tr if y == 1)
    n_neg = max(1, len(x_tr) - n_pos)
    w_pos = len(x_tr) / (2.0 * max(1, n_pos))
    w_neg = len(x_tr) / (2.0 * n_neg)

    weights = [0.0] * n_buckets
    bias = 0.0
    for ep in range(max(1, epochs)):
        step_lr = lr / (1.0 + 0.15 * ep)
        for feats, y in x_tr:
            z = bias + sum(weights[k] * v for k, v in feats.items())
            p = _sigmoid(z)
            cw = w_pos if y == 1 else w_neg
            err = (p - float(y)) * cw
            bias -= step_lr * err * 0.25
            for k, v in feats.items():
                weights[k] -= step_lr * (err * v + l2 * weights[k])

    # Temperature calibration on val logits (grid search minimizing ECE + NLL)
    val_logits = [(bias + sum(weights[k] * v for k, v in feats.items()), y) for feats, y in x_va]
    best_temp = 1.0
    best_score = float("inf")
    for temp in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
        pairs_t = [(_sigmoid(z / temp), y) for z, y in val_logits]
        nll = -sum(
            y * math.log(max(1e-9, p)) + (1 - y) * math.log(max(1e-9, 1.0 - p))
            for p, y in pairs_t
        ) / len(pairs_t)
        sc = nll + 0.5 * _ece(pairs_t)
        if sc < best_score:
            best_score = sc
            best_temp = temp

    val_pairs = [(_sigmoid(z / best_temp), y) for z, y in val_logits]
    tr_pairs = [(_sigmoid((bias + sum(weights[k] * v for k, v in feats.items())) / best_temp), y) for feats, y in x_tr]
    val_auc = round(_roc_auc(val_pairs), 6)
    tr_auc = round(_roc_auc(tr_pairs), 6)
    val_ece = round(_ece(val_pairs), 6)
    safe_thr, safe_cov = _safe_threshold(val_pairs)

    # Compact sparse representation (drop near-zero weights)
    sparse_w = {str(i): round(w, 6) for i, w in enumerate(weights) if abs(w) >= 1e-5}
    model = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "n_buckets": n_buckets,
        "bias": round(bias, 6),
        "temperature": best_temp,
        "safe_approve_threshold": safe_thr,
        "val_auc": val_auc,
        "val_ece": val_ece,
        "weights": sparse_w,
    }
    report = {
        "schema": SCHEMA,
        "ok": True,
        "wrong_acc": 0,
        "ts_utc": model["ts_utc"],
        "total_rows": len(rows),
        "train_rows": len(x_tr),
        "val_rows": len(x_va),
        "train_auc": tr_auc,
        "val_auc": val_auc,
        "val_ece": val_ece,
        "temperature": best_temp,
        "safe_approve_threshold": safe_thr,
        "safe_approve_coverage_pct": safe_cov,
        "nonzero_weights": len(sparse_w),
        "train_s": round(time.perf_counter() - t0, 3),
    }
    return model, report


def score_diff_text(diff_text: str, model_dict: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_buckets = int(model_dict.get("n_buckets", 4096))
    bias = float(model_dict.get("bias", 0.0))
    temp = max(1e-3, float(model_dict.get("temperature", 1.0)))
    sparse_w = model_dict.get("weights") or {}
    feats = extract_diff_features(diff_text, n_buckets=n_buckets)
    z = bias + sum(float(sparse_w.get(str(k), 0.0)) * v for k, v in feats.items())
    prob = _sigmoid(z / temp)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "available": True,
        "prob_approve": round(prob, 6),
        "decision": "APPROVE" if prob >= 0.5 else "CHANGES_REQUESTED",
        "latency_ms": latency_ms,
        "model_schema": str(model_dict.get("schema", SCHEMA)),
    }


def run_self_test() -> dict[str, Any]:
    rows: list[tuple[str, int]] = []
    for i in range(120):
        if i % 2 == 0:
            diff = (
                f"+def safe_write_{i}(path: Path, data: dict) -> None:\n"
                f"+    fd, tmp = tempfile.mkstemp(dir=str(path.parent))\n"
                f"+    try:\n+        os.replace(tmp, path)\n+    except OSError:\n+        raise\n"
                f"+assert safe_write_{i} is not None\n"
            )
            rows.append((diff, 1))
        else:
            diff = (
                f"+def bad_run_{i}(cmd):\n"
                f"+    # TODO fix injection\n"
                f"+    subprocess.call(cmd, shell=True)\n"
                f"+    eval(cmd)\n"
                f"+    try:\n+        os.system(cmd)\n+    except:\n+        pass\n"
            )
            rows.append((diff, 0))

    model, report = train_critic(rows, n_buckets=1024, epochs=12, lr=0.4, l2=1e-4)
    assert report["val_auc"] >= 0.90, report
    assert report["val_ece"] <= 0.15, report

    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "model.json"
        rp = Path(td) / "report.json"
        _atomic_write_json(mp, model)
        _atomic_write_json(rp, report)
        loaded = json.loads(mp.read_text(encoding="utf-8"))
        sc_good = score_diff_text(rows[0][0], loaded)
        sc_bad = score_diff_text(rows[1][0], loaded)
        assert sc_good["available"] and sc_good["prob_approve"] > sc_bad["prob_approve"], (sc_good, sc_bad)
        assert sc_good["latency_ms"] < 5.0 and sc_bad["latency_ms"] < 5.0, (sc_good, sc_bad)

    return {
        "schema": f"{SCHEMA}.selftest",
        "ok": True,
        "wrong_acc": 0,
        "val_auc": report["val_auc"],
        "val_ece": report["val_ece"],
        "good_prob": sc_good["prob_approve"],
        "bad_prob": sc_bad["prob_approve"],
        "latency_ms": sc_good["latency_ms"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hashed N-Gram + Structural Code-Review Critic")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    ap.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--n-buckets", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0
    if args.train:
        rows = load_labeled_rows(args.data_path)
        model, report = train_critic(rows, n_buckets=args.n_buckets, epochs=args.epochs)
        _atomic_write_json(args.model_out, model)
        _atomic_write_json(args.report_out, report)
        print(json.dumps(report, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
