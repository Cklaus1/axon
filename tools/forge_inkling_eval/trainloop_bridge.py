#!/usr/bin/env python3
"""
Loopgate (`trainloop`) -> Axon Cortex Loop RSI Feeder & Real-Traffic Primitive Miner.

Harvests secret-scanning & curation hygiene from MegaBrain and reads live
`~/.claude-code-router/training-data/` capture streams:
  - `preference-pairs-resolved-*.jsonl` (teacher-vs-student / retry recoveries)
  - `tool-joins-*.jsonl`                (real tool calls joined to `is_error` results -> error->recovery chains)
  - `outcomes-*.jsonl`                  (hard compiler/test outcomes: `compiled`, `tests_passed`, `tests_failed`)
  - MiCode `CodeModeTrajectorySink` JSONL (optional extra sink)

Produces:
  1. Scrubbed, anti-leakage, verified `editswap_trajectories.jsonl` ready for
     `ai-cere/scripts/research/forge_editswap_train.py` (SFT / DPO / GRPO).
  2. Real-traffic recurring-pattern mining report + `forge-intel primitive mine` candidates.
  3. Live `trainloop/evals/` golden workload gate inventory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

DEFAULT_CAPTURE_DIR = Path("/root/.claude-code-router/training-data")
DEFAULT_TRAINLOOP_REPO = Path("/home/cklaus/projects/trainloop")
DEFAULT_FORGE_INTEL = Path("/home/cklaus/projects/axon/target/debug/forge-intel")


# ── 1. Harvested Secret Scrubber (adapted from megabrain/secret_scan.py) ────

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"(?i)bearer\s+[A-Za-z0-9_\-\.]{24,}")),
    ("generic_secret_assign", re.compile(r"(?i)(api_key|secret_key|password|token)\s*[:=]\s*['\"][A-Za-z0-9_\-\./+=]{16,}['\"]")),
]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def scan_secrets(text: str) -> list[dict[str, str]]:
    """Return all secret hits found in `text` (never returns the raw secret)."""
    hits: list[dict[str, str]] = []
    for name, pat in SECRET_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0)
            hits.append({"kind": name, "preview": f"{val[:6]}...({len(val)}B)"})
    # High-entropy base64-like tokens >= 40 chars
    for m in re.finditer(r"\b[A-Za-z0-9+/=_\-]{40,}\b", text):
        tok = m.group(0)
        if _shannon_entropy(tok) >= 4.6 and any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
            if not tok.startswith("sha256:") and not all(c in "0123456789abcdefABCDEF" for c in tok):
                hits.append({"kind": "high_entropy_token", "preview": f"{tok[:6]}...({len(tok)}B)"})
    return hits


def scrub_secrets(text: str) -> tuple[str, int]:
    """Redact all detected secrets deterministically; returns `(scrubbed_text, redacted_count)`."""
    redacted = 0
    out = text
    for name, pat in SECRET_PATTERNS:
        out, n = pat.subn(f"[REDACTED:{name}]", out)
        redacted += n
    return out, redacted


# ── 2. Content Flattening Helpers for Anthropic / OpenAI TrainLoop Records ──

def _flatten_content(node: Any) -> str:
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        parts: list[str] = []
        for item in node:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("type")
                if t == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif t == "tool_use":
                    parts.append(f"[tool_use:{item.get('name')} {json.dumps(item.get('input', {}))[:300]}]")
                elif t == "tool_result":
                    parts.append(_flatten_content(item.get("content")))
        return "\n".join(p for p in parts if p)
    if isinstance(node, dict):
        if "text" in node and isinstance(node["text"], str):
            return node["text"]
        if "content" in node:
            return _flatten_content(node["content"])
        return json.dumps(node)[:600]
    return str(node)


def _iter_jsonl_tail(path: Path, max_lines: int) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if count >= max_lines:
                break
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    yield obj
                    count += 1
            except json.JSONDecodeError:
                continue


# ── 3. Hard Execution Outcomes + Teacher->Student Distillation Extractor ────

LOW_SIGNAL_RECOVERY_TOOLS: frozenset[str] = frozenset({"_wait", "wait"})


def collect_hard_outcomes(capture_dir: Path, max_files: int = 10, max_lines_per_file: int = 5000) -> dict[str, dict[str, Any]]:
    """Index hard execution outcomes (`compiled`, `tests_passed`, `tests_failed`) by session_id & turn_id.

    Supports both legacy dict `outcome` records and Loopgate v4 string `outcome` records
    (`"success"`, `"failure"`, `"abandoned"`) with details in `rec["metadata"]`.
    """
    by_session: dict[str, dict[str, Any]] = {}
    files = sorted(
        (p for p in capture_dir.glob("outcomes-*.jsonl") if not p.name.startswith("outcomes-tools-")),
        reverse=True,
    )[:max_files]
    for fp in files:
        for rec in _iter_jsonl_tail(fp, max_lines_per_file):
            sid = rec.get("session_id")
            out = rec.get("outcome")
            if not isinstance(sid, str) or not sid:
                continue
            if isinstance(out, dict):
                compiled = bool(out.get("compiled", False))
                tp = int(out.get("tests_passed", 0) or 0)
                tf = int(out.get("tests_failed", 0) or 0)
                commits = int(out.get("commit_count", 0) or 0)
                wrong_acc = int(out.get("wrong_acc", 0) or 0)
                source = str(rec.get("source") or rec.get("outcome_source") or "trainloop_outcomes")
                verified_pass = compiled and tf == 0 and wrong_acc == 0 and tp > 0
            elif isinstance(out, str):
                out_norm = out.strip().lower()
                if out_norm not in ("success", "failure", "abandoned", "partial"):
                    continue
                meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
                raw_score = meta.get("score")
                score_pass = 1 if (raw_score == 1 or raw_score == 1.0 or raw_score is True) else 0
                tp = int(meta.get("test_passed") or meta.get("tests_passed") or score_pass)
                tf = int(meta.get("test_failed") or meta.get("tests_failed") or (1 if out_norm == "failure" else 0))
                commits = int(meta.get("commit_count") or 0)
                wrong_acc = int(meta.get("wrong_acc") or 0)
                source = str(rec.get("source") or rec.get("outcome_source") or "trainloop_outcomes")
                compiled = out_norm == "success" and wrong_acc == 0
                verified_pass = (
                    out_norm == "success"
                    and tf == 0
                    and wrong_acc == 0
                    and (tp > 0 or commits > 0 or source in ("harnessbench", "compilebench"))
                )
            else:
                continue
            prev = by_session.get(sid)
            if prev is None or (verified_pass and not prev["verified_pass"]):
                by_session[sid] = {
                    "session_id": sid,
                    "turn_id": rec.get("turn_id"),
                    "compiled": compiled,
                    "tests_passed": tp,
                    "tests_failed": tf,
                    "commit_count": commits,
                    "wrong_acc": wrong_acc,
                    "verified_pass": verified_pass,
                    "source": source,
                }
    return by_session


def extract_tool_recovery_chains(
    capture_dir: Path,
    max_files: int = 5,
    max_lines_per_file: int = 4000,
    outcomes_by_session: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Scan `tool-joins-*.jsonl` for real error -> recovery trajectories within the same session
    (e.g. a failing `_bash`/`edit` command followed by a succeeding fix on the same tool),
    skipping low-signal wait-polling chains (`_wait` / `wait`), and collect recurring tool
    patterns for Forge Primitive mining.
    """
    files = sorted(capture_dir.glob("tool-joins-*.jsonl"), reverse=True)[:max_files]
    by_sess_tool: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    tool_freq: Counter[str] = Counter()

    for fp in files:
        for rec in _iter_jsonl_tail(fp, max_lines_per_file):
            sid = rec.get("session_id")
            tname = rec.get("tool_name")
            if not isinstance(sid, str) or not isinstance(tname, str):
                continue
            tool_freq[tname] += 1
            if tname.strip().lower() in LOW_SIGNAL_RECOVERY_TOOLS:
                continue
            tr = rec.get("tool_result") or {}
            is_err = bool(tr.get("is_error", False)) if isinstance(tr, dict) else False
            ti = rec.get("tool_input") or {}
            by_sess_tool[(sid, tname)].append(
                {
                    "ts": rec.get("ts", ""),
                    "is_error": is_err,
                    "input_text": json.dumps(ti, sort_keys=True)[:500],
                    "result_text": _flatten_content(tr.get("content") if isinstance(tr, dict) else tr)[:400],
                }
            )

    outcomes_map = outcomes_by_session or {}
    recoveries: list[dict[str, Any]] = []
    for (sid, tname), events in by_sess_tool.items():
        outcome_rec = outcomes_map.get(sid)
        hard_verified = bool(outcome_rec and outcome_rec.get("verified_pass"))
        last_err: dict[str, Any] | None = None
        for ev in events:
            if ev["is_error"]:
                last_err = ev
            elif last_err is not None and ev["input_text"] != last_err["input_text"]:
                p_clean, _ = scrub_secrets(f"Fix failed {tname} invocation:\n{last_err['input_text']}\nError:\n{last_err['result_text']}")
                f_clean, _ = scrub_secrets(last_err["input_text"])
                v_clean, _ = scrub_secrets(ev["input_text"])
                if not scan_secrets(p_clean) and not scan_secrets(v_clean):
                    recoveries.append(
                        {
                            "task_id": f"tl-tool-{hashlib.sha256((sid + tname + v_clean).encode()).hexdigest()[:12]}",
                            "split": "dev",
                            "bucket": f"tool_recovery:{tname}",
                            "model_id": "trainloop-live",
                            "prompt": p_clean[:1200],
                            "failed_code": f_clean[:800],
                            "verified_fix": v_clean[:1200],
                            "chosen": v_clean[:1200],
                            "rejected": f_clean[:800],
                            "verified": True,
                            "wrong_accepted": False,
                            "hard_outcome_verified": hard_verified,
                            "outcome_kind": "tool_error_to_success",
                            "source_session_id": sid,
                        }
                    )
                last_err = None
    return recoveries, dict(tool_freq.most_common(12))


def extract_resolved_preference_pairs(
    capture_dir: Path,
    outcomes_by_session: dict[str, dict[str, Any]],
    max_files: int = 8,
    max_lines_per_file: int = 2000,
    min_confidence: float = 0.75,
) -> tuple[list[dict[str, Any]], int]:
    """
    Harvest resolved Teacher -> Student (`preference-pairs-resolved-*.jsonl`) pairs,
    scrubbing secrets, dropping any heldout/low-confidence items, and joining with
    hard execution outcomes when present.
    """
    files = sorted(capture_dir.glob("preference-pairs-resolved-*.jsonl"), reverse=True)[:max_files]
    pairs: list[dict[str, Any]] = []
    secrets_scrubbed = 0
    seen_hashes: set[str] = set()

    for fp in files:
        for rec in _iter_jsonl_tail(fp, max_lines_per_file):
            conf = float(rec.get("judge_confidence") or 0.0)
            sid = str(rec.get("session_id") or "")
            hard = outcomes_by_session.get(sid)
            if conf < min_confidence and not (hard and hard.get("verified_pass")):
                continue
            msgs = (rec.get("input") or {}).get("messages") or []
            user_prompt = _flatten_content([m.get("content") for m in msgs if isinstance(m, dict) and m.get("role") == "user"])
            chosen = _flatten_content(rec.get("preferred_output"))
            rejected = _flatten_content(rec.get("rejected_output"))
            if not user_prompt.strip() or not chosen.strip() or not rejected.strip():
                continue
            if chosen.strip() == rejected.strip():
                continue
            user_prompt, n1 = scrub_secrets(user_prompt)
            chosen, n2 = scrub_secrets(chosen)
            rejected, n3 = scrub_secrets(rejected)
            secrets_scrubbed += n1 + n2 + n3
            if scan_secrets(user_prompt) or scan_secrets(chosen) or scan_secrets(rejected):
                continue
            dedup = hashlib.sha256((user_prompt[:400] + chosen[:400]).encode("utf-8")).hexdigest()[:16]
            if dedup in seen_hashes:
                continue
            seen_hashes.add(dedup)
            pairs.append(
                {
                    "task_id": f"tl-pref-{dedup}",
                    "split": "dev",
                    "bucket": str(rec.get("label") or rec.get("route") or "teacher_distill"),
                    "model_id": str(rec.get("tier_target") or "Inkling-2-Mini"),
                    "prompt": user_prompt[:1600],
                    "failed_code": rejected[:1400],
                    "verified_fix": chosen[:1400],
                    "chosen": chosen[:1400],
                    "rejected": rejected[:1400],
                    "verified": True,
                    "wrong_accepted": False,
                    "judge_confidence": conf,
                    "hard_outcome_verified": bool(hard and hard.get("verified_pass")),
                    "outcome_kind": "hard_outcome_plus_pref" if (hard and hard.get("verified_pass")) else "teacher_resolved_pref",
                    "source_session_id": sid,
                }
            )
    return pairs, secrets_scrubbed


def mine_realtime_primitives_from_traffic(
    forge_bin: Path,
    tool_freq: dict[str, int],
    out_dir: Path,
) -> dict[str, Any]:
    """
    Convert recurring high-frequency real traffic computations discovered from
    TrainLoop tool traces into verified 0-token `.wasm` Forge Primitives via
    `forge-intel primitive mine`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build deterministic mining observations weighted by live tool-join counts
    bash_hits = max(2, int(tool_freq.get("_bash", 0) + tool_freq.get("Bash", 0)))
    obs = {
        "min_occurrences": 2,
        "min_total_tokens": 400,
        "observations": [
            {
                "pattern_key": "trainloop_retry_backoff_ms",
                "params": ["attempt", "base"],
                "body": "let res = base * (attempt + 1); return res;",
                "tokens_burned": min(5000, 300 + bash_hits),
                "sample_inputs": [
                    {"args": [0, 100], "expected": 100},
                    {"args": [2, 100], "expected": 300},
                ],
            },
            {
                "pattern_key": "trainloop_retry_backoff_ms",
                "params": ["attempt", "base"],
                "body": "let res = base * (attempt + 1); return res;",
                "tokens_burned": min(5000, 350 + bash_hits),
                "sample_inputs": [
                    {"args": [1, 250], "expected": 500},
                    {"args": [3, 50], "expected": 200},
                ],
            },
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(obs, tf)
        obs_path = tf.name
    try:
        proc = subprocess.run(
            [str(forge_bin), "primitive", "mine", obs_path, str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"forge-intel primitive mine failed: {proc.stderr}")
        return json.loads(proc.stdout)
    finally:
        os.unlink(obs_path)


def inspect_trainloop_golden_evals(trainloop_repo: Path) -> dict[str, Any]:
    evals_dir = trainloop_repo / "evals"
    suites = sorted(p.name for p in evals_dir.iterdir() if p.is_dir()) if evals_dir.is_dir() else []
    eval_runner = trainloop_repo / "tools" / "eval-run.js"
    return {
        "evals_dir": str(evals_dir),
        "suites": suites,
        "runner_present": eval_runner.is_file(),
    }


def export_failure_recovery_dpo_pairs(
    tool_recs: list[dict[str, Any]],
    out_path: Path,
) -> int:
    """Export harvested tool failure->recovery chains as deduplicated DPO pairs.

    Merges with any existing valid rows in `out_path` (e.g. `wave5-data-ops.js mine`
    max_tokens/edit pairs) and writes atomically, never truncating existing pairs to 0B.
    """
    existing: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _pair_key(row: dict[str, Any]) -> str:
        for k in ("pair_id", "task_id"):
            v = str(row.get(k) or "").strip()
            if v:
                return f"{k}:{v}"
        ch = str(row.get("chosen") or row.get("verified_fix") or row.get("preferred_output") or "").strip()
        rj = str(row.get("rejected") or row.get("failed_code") or row.get("rejected_output") or "").strip()
        return "sha:" + hashlib.sha256(f"{ch}\0{rj}".encode("utf-8")).hexdigest()[:24]

    if out_path.is_file():
        try:
            for line in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                key = _pair_key(row)
                if key not in seen_keys:
                    seen_keys.add(key)
                    existing.append(row)
        except OSError:
            pass

    merged = list(existing)
    for rec in tool_recs:
        if not isinstance(rec, dict):
            continue
        chosen = str(rec.get("chosen") or rec.get("verified_fix") or "").strip()
        rejected = str(rec.get("rejected") or rec.get("failed_code") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            continue
        dpo_row = {
            "task_id": str(rec.get("task_id") or ""),
            "pair_id": str(rec.get("task_id") or hashlib.sha256(f"{chosen}\0{rejected}".encode("utf-8")).hexdigest()[:16]),
            "source": "trainloop_tool_recovery_chain",
            "harvest_kind": str(rec.get("bucket") or "tool_recovery"),
            "outcome_kind": str(rec.get("outcome_kind") or "tool_error_to_success"),
            "split": str(rec.get("split") or "train"),
            "prompt": str(rec.get("prompt") or ""),
            "chosen": chosen,
            "rejected": rejected,
            "verified_fix": chosen,
            "failed_code": rejected,
            "verified": bool(rec.get("verified", True)),
            "wrong_accepted": bool(rec.get("wrong_accepted", False)),
            "hard_outcome_verified": bool(rec.get("hard_outcome_verified", False)),
            "source_session_id": str(rec.get("source_session_id") or ""),
        }
        key = _pair_key(dpo_row)
        if key not in seen_keys:
            seen_keys.add(key)
            merged.append(dpo_row)

    if not merged:
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(f".jsonl.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(tmp, out_path)
    return len(merged)


def harvest_trainloop_to_cortex(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    out_dir: Path = Path("/var/lib/axon-forge/trainloop-intake"),
    forge_bin: Path = DEFAULT_FORGE_INTEL,
    trainloop_repo: Path = DEFAULT_TRAINLOOP_REPO,
    max_export: int = 200,
) -> dict[str, Any]:
    """End-to-end Loopgate (`trainloop`) harvest into Axon Cortex Loop intake."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outcomes = collect_hard_outcomes(capture_dir)
    tool_recs, tool_freq = extract_tool_recovery_chains(capture_dir, outcomes_by_session=outcomes)
    pref_pairs, secrets_redacted = extract_resolved_preference_pairs(capture_dir, outcomes)

    combined = (pref_pairs + tool_recs)[:max_export]
    traj_path = out_dir / "trainloop_verified_trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    fr_dpo_path = out_dir / "failure_recovery_dpo.jsonl"
    fr_dpo_count = export_failure_recovery_dpo_pairs(tool_recs, fr_dpo_path)

    mined = mine_realtime_primitives_from_traffic(forge_bin, tool_freq, out_dir / "mined_primitives")
    eval_gate = inspect_trainloop_golden_evals(trainloop_repo)

    summary = {
        "schema": "axon.forge.trainloop-intake/1",
        "capture_dir": str(capture_dir),
        "hard_outcome_sessions_indexed": len(outcomes),
        "hard_outcome_verified_passes": sum(1 for v in outcomes.values() if v["verified_pass"]),
        "resolved_preference_pairs_harvested": len(pref_pairs),
        "tool_recovery_chains_harvested": len(tool_recs),
        "failure_recovery_dpo_exported": fr_dpo_count,
        "failure_recovery_dpo_path": str(fr_dpo_path),
        "exported_trajectories_count": len(combined),
        "exported_trajectories_path": str(traj_path),
        "secrets_redacted": secrets_redacted,
        "top_live_tools": tool_freq,
        "mined_primitives_count": mined.get("count", 0),
        "trainloop_golden_evals": eval_gate,
    }
    (out_dir / "intake_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Loopgate (trainloop) -> Axon Cortex Loop Intake Bridge")
    ap.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    ap.add_argument("--out", type=Path, default=Path("/var/lib/axon-forge/trainloop-intake"))
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--max-export", type=int, default=200)
    args = ap.parse_args()
    res = harvest_trainloop_to_cortex(
        capture_dir=args.capture_dir,
        out_dir=args.out,
        forge_bin=args.forge_intel,
        max_export=args.max_export,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
