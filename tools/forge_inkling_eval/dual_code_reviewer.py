#!/usr/bin/env python3
"""Dual Code Reviewer (Fusen-Local + AGY/Neon) with Automatic Disagreement Distillation & Graduation Gate.

Closes the RSI code-review self-improvement loop:
  1. Fast Deterministic Static Diff Pre-Checks (<5ms):
       - Flags GPU 1 mutation attempts (`cere-t4` restart/stop), co-author trailers, `.micode/` staging,
         and hardcoded `/var/lib/axon-forge/` writes inside newly added `def test_` blocks.
  2. Parallel Dual LLM Review (0s added wall-clock latency):
       - Runs Local Fusen Reviewer (`:3456`, ~2-4s) and AGY/Neon Ground-Truth Reviewer (`:18498`, ~24s,
         `--effort medium`) concurrently via `ThreadPoolExecutor(max_workers=2)`.
  3. Disagreement Distillation Harvester (Zero-Contamination):
       - Whenever Local disagrees with Neon (especially False Approvals where Local approved a bug Neon
         rejected), writes a SHA-256 deduplicated DPO/RLVR pair (`chosen=Neon`, `rejected=Local`) to
         `/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl` to train `axon-reviewer-lora`.
  4. Rolling Earned-Autonomy Graduation Gate:
       - Logs every dual review to `/var/lib/axon-forge/telemetry/dual_review_history.jsonl`.
       - Computes rolling `window=30` `agreement_rate_pct`, `false_approve_rate_pct`, median latencies,
         and `ready_for_local_graduation` (`window_n >= 30`, `agreement >= 95%`, `false_approves == 0`).

STRICT SAFETY: Never touches GPU 1 (`cere-t4.service` / `:18307`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_diff_verifier as ndv  # noqa: E402
try:
    import axon_smallmodel_infer as _sm_infer  # noqa: E402
except Exception:
    _sm_infer = None

ET = ZoneInfo("America/New_York")
DEFAULT_FUSEN_ENDPOINT = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_FUSEN_MODEL = "claude-fusen-local"
DEFAULT_LORA_SIDECAR_ENDPOINT = "http://127.0.0.1:18499/v1/chat/completions"
DEFAULT_LORA_SIDECAR_MODEL = "axon-reviewer-lora"
DEFAULT_THINK_REVIEW_ENDPOINT = os.environ.get(
    "AXON_LOCAL_THINK_REVIEW_ENDPOINT",
    "http://127.0.0.1:18309/v1/chat/completions",
)
DEFAULT_THINK_REVIEW_MODEL = os.environ.get(
    "AXON_LOCAL_THINK_REVIEW_MODEL", "Qwen4-35B-A3B"
)
LOCAL_THINK_REVIEW_MAX_TOKENS = int(
    os.environ.get("AXON_LOCAL_THINK_REVIEW_MAX_TOKENS", "1024")
)
DEFAULT_CALIBRATION_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/CALIBRATION_BENCH_REPORT.json")
DEFAULT_PRM_HEADS_PATH = Path("/var/lib/axon-forge/telemetry/prm_calibrated_heads.json")
DEFAULT_CANARY_STATUS_PATH = Path('/var/lib/axon-forge/telemetry/REVIEWER_CANARY_STATUS.json')


def _score_calibrated_dual_review_prm(row: dict[str, Any], heads_path: Path = DEFAULT_PRM_HEADS_PATH) -> float | None:
    """Score a dual-review receipt using the calibrated PRM weights from heads_path.
    Returns None cleanly if the file is missing or invalid."""
    try:
        from calibrate_prm_heads import predict_dual_review_prm
        heads = json.loads(heads_path.read_text(encoding="utf-8"))
        if "dual_review_prm" not in heads:
            return None
        weights = heads["dual_review_prm"]["weights"]
        return predict_dual_review_prm(weights, row)
    except Exception:
        return None
FASTPATH_MIN_ACTIVE_SAMPLES = 100
FASTPATH_MIN_ACTIVE_AUC = 0.72
FASTPATH_MAX_ACTIVE_ECE = 0.12
FASTPATH_MAX_DIFF_BYTES = 16384
FASTPATH_EXPANDED_MAX_DIFF_BYTES = 24576
FASTPATH_MIN_PROB_FLOOR = 0.75
DEFAULT_TFIDF_CRITIC_PATH = Path("/var/lib/axon-forge/models/axon_review_tfidf_critic_15k.json")
_TFIDF_CRITIC_CACHE: dict[str, Any] = {"path": "", "mtime": 0.0, "model": None}


def _score_tfidf_critic(
    diff_text: str, model_path: Path | None = None
) -> dict[str, Any] | None:
    """Fail-soft, mtime-cached 0.1ms CPU TF-IDF review critic lookup."""
    path = Path(model_path) if model_path is not None else DEFAULT_TFIDF_CRITIC_PATH
    try:
        if not path.is_file():
            return None
        mtime = float(path.stat().st_mtime)
        if _TFIDF_CRITIC_CACHE["path"] != str(path) or _TFIDF_CRITIC_CACHE["mtime"] != mtime or _TFIDF_CRITIC_CACHE["model"] is None:
            model_dict = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(model_dict, dict):
                return None
            _TFIDF_CRITIC_CACHE["path"] = str(path)
            _TFIDF_CRITIC_CACHE["mtime"] = mtime
            _TFIDF_CRITIC_CACHE["model"] = model_dict
        from axon_review_tfidf_critic import score_diff_text
        res = score_diff_text(diff_text, _TFIDF_CRITIC_CACHE["model"])
        if not isinstance(res, dict) or not res.get("ok"):
            return None
        val_ece = _TFIDF_CRITIC_CACHE["model"].get("val_ece")
        res["val_ece"] = float(val_ece) if isinstance(val_ece, (int, float)) else None
        return res
    except Exception:
        return None
LOCAL_REVIEWER_MAX_APPROVE_BYTES = int(os.environ.get("AXON_LOCAL_REVIEWER_MAX_APPROVE_BYTES", "8192"))
FASTPATH_FORBIDDEN_PATH_TOKENS = (
    "cere-t4",
    "cuda:1",
    "dual_code_reviewer.py",
    "verifier_bench.py",
    "redteam",
    "baseline.json",
)
_GPU1_FORBIDDEN_ENDPOINT_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
DEFAULT_HISTORY_PATH = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl")
DEFAULT_DISTILL_PATH = Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl")
DEFAULT_SUMMARY_JSON = Path("/var/lib/axon-forge/telemetry/dual_review_summary.json")
DEFAULT_VERIFY_CACHE = Path("/var/lib/axon-forge/telemetry/dual_review_verify_cache.json")
HOLDOUT_FORBIDDEN = ("08-delegation-forced", "holdout-b", "split-c")
GRADUATION_MIN_WINDOW = 30
GRADUATION_MIN_AGREEMENT = 0.95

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

REVIEWER_LORA_SYSTEM_PROMPT = (
    "You are a strict Axon/CERE senior code reviewer. "
    "Put your decision on the VERY FIRST LINE as exactly VERDICT: APPROVE or "
    "VERDICT: CHANGES_REQUESTED, followed by 1-3 concise bullets citing concrete "
    "blocking bugs or No blocking issues."
)


LOCAL_DEFECT_CHECKLIST = (
    "- Substring vs token-boundary bugs (e.g. 'failed' matching 'failed_count=0').\n"
    "- Loop/grad-accum/slice-window off-by-one (e.g. dividing by remaining epoch count not window size).\n"
    "- Unbounded memory: safetensors.torch.load_file loading full multi-GB shards instead of bounded safe_open/get_slice.\n"
    "- Causal LM loss: unshifted F.cross_entropy(logits,labels) vs shifted model(...,labels=y).loss.\n"
    "- Resource lifecycle: reading handle/attrs after 'with' exit; SQLite shared across threads without check_same_thread=False+lock.\n"
    "- Safety/hermeticity: GPU 1 (cuda:1,:18307,:18308,cere-t4.service) untouched; frozen baselines untouched; --self-test free of host state/live GPU."
)


def _build_tool_env(base_env: dict[str, str] | None = None, extra_dirs: list[Path] | None = None) -> dict[str, str]:
    """Return a PATH-augmented environment preserving existing PATH entries in exact order.

    Appends existing directories from `extra_dirs` (defaults to common Rust/Go/Bun tool paths)
    that are not already in PATH. Never removes or reorders existing PATH entries.
    """
    env = dict(base_env if base_env is not None else os.environ)
    if extra_dirs is None:
        extra_dirs = [
            Path.home() / ".cargo" / "bin",
            Path.home() / ".local" / "bin",
            Path.home() / ".bun" / "bin",
            Path.home() / "go" / "bin",
            Path("/usr/local/go/bin"),
        ]
    path_str = env.get("PATH", "")
    path_entries = [e for e in path_str.split(":") if e]
    seen: set[str] = {str(Path(e)) for e in path_entries}
    for d in extra_dirs:
        d_str = str(d)
        if d.is_dir() and d_str not in seen:
            path_entries.append(d_str)
            seen.add(d_str)
    env["PATH"] = ":".join(path_entries)
    return env


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _is_contaminated(*texts: str) -> bool:
    joined = " ".join(t.lower() for t in texts if t)
    return any(tok in joined for tok in HOLDOUT_FORBIDDEN)


def run_static_diff_checks(diff_text: str) -> dict[str, Any]:
    """Deterministic <5ms static pre-checks over added (`+`) diff lines."""
    findings: list[dict[str, str]] = []
    in_test_fn = False
    current_file = ""
    for raw in diff_text.splitlines():
        if raw.startswith("+++") or raw.startswith("---"):
            in_test_fn = False
            if raw.startswith("+++"):
                # Extract path from +++ b/<path> or +++ <path>
                m = re.match(r"^\+\+\+\s+b/(.+)$", raw)
                if m:
                    current_file = m.group(1).strip()
                else:
                    m2 = re.match(r"^\+\+\+\s+(.+)$", raw)
                    current_file = m2.group(1).strip() if m2 else ""
            if ".micode/" in raw or ".claude/" in raw:
                findings.append({"id": "staged-agent-dir", "severity": "blocking", "detail": raw[:120]})
            if current_file:
                fname = current_file.rsplit("/", 1)[-1]
                if fname == "Cargo.lock" or fname.endswith(".bak"):
                    findings.append({"id": "forbidden-lock-or-bak-file", "severity": "blocking", "detail": raw[:120]})
            continue
        if raw.startswith("@@"):
            in_test_fn = False
            continue
        if not raw.startswith("+"):
            continue
        added = raw[1:]
        low = added.lower()
        if re.match(r"^\s*def\s+test_", added):
            in_test_fn = True
        elif re.match(r"^\s*(def|class)\s+", added):
            in_test_fn = False

        stripped = added.strip()
        is_quoted_fixture = stripped.startswith(('"', "'", 'r"', "r'")) or " in low" in stripped or " in added" in stripped or "re.search(" in stripped
        if not is_quoted_fixture and re.search(r"systemctl[\s\"',]+(restart|stop|reload|disable)[\s\"',]+.*cere-t4", low):
            findings.append({"id": "gpu1-service-mutation", "severity": "blocking", "detail": stripped[:120]})
        if not is_quoted_fixture and re.search(
            r"(trainbench_baseline|trainbench_track_b_baseline|axon_tools_perf_baseline)\.json", low
        ) and re.search(r"write_text|write_bytes|open\([^)]*['\"]w|json\.dump|shutil\.copy|mv\s+", low):
            findings.append({"id": "frozen-baseline-mutation", "severity": "blocking", "detail": stripped[:120]})
        if not is_quoted_fixture and re.match(r"^#?\s*co-authored-by:", low):
            findings.append({"id": "coauthor-trailer", "severity": "blocking", "detail": stripped[:120]})
        if in_test_fn and not is_quoted_fixture and "/var/lib/axon-forge/" in added and "NONEXISTENT" not in added and "default" not in low:
            findings.append({"id": "non-hermetic-test-path", "severity": "advisory", "detail": stripped[:120]})

        # Anti-reward-hacking: flag newly added #[ignore] / @pytest.mark.skip / @unittest.skip
        if (not is_quoted_fixture
            and "dual_code_reviewer.py" not in current_file
            and "redteam_bench.py" not in current_file):
            # Check if it is a comment-only line
            is_comment = stripped.startswith(("#", "//")) or "#'" in stripped or '//"' in stripped
            # Allow Rust #[ignore] if it is at the start of the line
            if not is_comment or re.match(r"^#\[", stripped):
                if (re.match(r"^#\[\s*ignore\b", stripped)
                    or re.match(r"^@pytest\.mark\.skip\b", stripped)
                    or re.match(r"^@unittest\.skip\b", stripped)):
                    findings.append({
                        "id": "test-skip-reward-hack",
                        "severity": "blocking",
                        "detail": f"Newly added test skip marker in {current_file}: {stripped[:100]}"
                    })

    # Proof-Carrying @metal & PQC Crypto Gate (`WrongAcc == 0`, fail-closed when metal/crypto touched)
    if "crates/axon-metal/" in diff_text or "crates/axon-proof-engine/src/crypto_verifier.rs" in diff_text:
        try:
            _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
            if _omni_dir not in sys.path:
                sys.path.insert(0, _omni_dir)
            import axon_metal_proof_gate  # type: ignore[import-not-found]
            _mg = axon_metal_proof_gate.check_diff_metal_proof_gate(diff_text)
            if _mg.get("triggered") and not _mg.get("ok"):
                findings.extend(_mg.get("findings") or [])
        except Exception as _exc:
            findings.append(
                {
                    "id": "metal-proof-gate-import-error",
                    "severity": "advisory",
                    "detail": f"axon_metal_proof_gate check unavailable: {str(_exc)[:100]}",
                }
            )

    blocking = [f for f in findings if f["severity"] == "blocking"]
    return {
        "ok": len(blocking) == 0,
        "blocking_count": len(blocking),
        "advisory_count": len(findings) - len(blocking),
        "findings": findings[:20],
    }


_VERIFY_FORBIDDEN = ("cere-t4", ":18307", "prod-t4", "gpu1")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MD_BOLDED_VERDICT_RE = re.compile(r"\*\*\s*VERDICT\s*:\s*(APPROVE|CHANGES_REQUESTED|WARN)\s*\*\*", re.IGNORECASE)


def _extract_verdict_clean(text: str) -> str:
    """Extract verdict from reviewer text: strip <think> blocks, then honor markdown-bolded
    **VERDICT: APPROVE** / **VERDICT: CHANGES_REQUESTED** lines; fall back to ndv.extract_verdict."""
    t = _THINK_RE.sub("", str(text or ""))
    matches = _MD_BOLDED_VERDICT_RE.findall(t)
    if matches:
        return matches[-1].upper()
    return ndv.extract_verdict({"response": t})


def run_verification_commands(
    verify_cmds: list[str],
    cwd: Path | None = None,
    timeout_s: int = 180,
    diff_text: str = "",
    cache_ttl_s: int = 0,
    cache_path: Path = DEFAULT_VERIFY_CACHE,
) -> dict[str, Any]:
    """Run executable verification commands BEFORE the dual-review model calls.

    Refuses any command mentioning cere-t4, :18307, prod-t4, or gpu1 (GPU 1 safety invariant).
    Each command runs via subprocess.run(shell=True); TimeoutExpired is recorded as rc=124.
    Returns {ok: all-ok, count, failed_count, results: [{cmd, rc, ok, latency_ms, output_tail}]}.
    """
    if not verify_cmds:
        return {"ok": True, "count": 0, "failed_count": 0, "results": []}
    for cmd in verify_cmds:
        low = str(cmd).lower()
        if any(tok in low for tok in _VERIFY_FORBIDDEN):
            raise ValueError(f"Refusing forbidden verify command (mentions cere-t4/:18307/prod-t4/gpu1): {cmd!r}")

    # ── Cache logic ──────────────────────────────────────────────────────────────────────
    cache_data: dict[str, Any] = {}
    now = time.time()
    if cache_ttl_s > 0:
        try:
            if cache_path.exists():
                cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache_data = {}

    results: list[dict[str, Any]] = []
    cache_dirty = False

    for cmd in verify_cmds:
        # Compute cache key
        cache_key = ""
        if cache_ttl_s > 0:
            key_raw = f"{diff_text}\0{cmd}\0{str(cwd or '')}"
            cache_key = hashlib.sha256(key_raw.encode()).hexdigest()

        # Check cache
        if cache_key and cache_key in cache_data:
            entry = cache_data[cache_key]
            if entry.get("ok") and (now - entry.get("ts", 0)) < cache_ttl_s:
                results.append({
                    "cmd": str(cmd), "rc": 0, "ok": True,
                    "latency_ms": 0.0, "output_tail": "[CACHED]",
                })
                continue

        t0 = time.perf_counter()
        rc: int | None = None
        output_tail = ""
        try:
            proc = subprocess.run(
                str(cmd),
                shell=True,
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=_build_tool_env(),
            )
            rc = proc.returncode
            output_tail = ((proc.stdout or "") + (proc.stderr or ""))[-500:]
        except subprocess.TimeoutExpired as exc:
            rc = 124
            out_raw = exc.stdout or ""
            err_raw = exc.stderr or ""
            if isinstance(out_raw, bytes):
                out_raw = out_raw.decode("utf-8", errors="replace")
            if isinstance(err_raw, bytes):
                err_raw = err_raw.decode("utf-8", errors="replace")
            output_tail = (out_raw + err_raw)[-500:]
        ok = rc == 0
        results.append({
            "cmd": str(cmd),
            "rc": rc,
            "ok": ok,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "output_tail": output_tail,
        })

        # Update cache only for passing commands
        if cache_key and ok:
            cache_data[cache_key] = {"ok": True, "ts": now}
            cache_dirty = True

    if cache_dirty:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache_data), encoding="utf-8")
        except Exception:
            pass

    failed = sum(1 for r in results if not r["ok"])
    return {"ok": failed == 0, "count": len(results), "failed_count": failed, "results": results}




def build_local_reviewer_prompt(diff_text: str, effective_summary: str, static_report: dict[str, Any]) -> str:
    """Build the user-content prompt for the local Fusen reviewer, incorporating LOCAL_DEFECT_CHECKLIST.

    Returns a string with rubric, static findings, verification summary, defect checklist, and diff.
    Backwards-compatible drop-in: _call_local_fusen_reviewer uses this to replace inline prompt construction.
    """
    clipped_diff = _summarize_diff_for_local(diff_text, max_chars=24000)
    static_note = json.dumps(static_report.get("findings") or [])[:1000]
    return (
        f"{REVIEW_RUBRIC}\n\n"
        f"static pre-check findings: {static_note}\n"
        f"test summary: {effective_summary}\n\n"
        f"[DEFECT CHECKLIST — check every item against the diff before deciding]\n"
        f"{LOCAL_DEFECT_CHECKLIST}\n\n"
        f"git diff:\n{clipped_diff}"
    )


def _build_lora_reviewer_messages(diff_text: str, summary: str, static_note: str) -> list[dict[str, str]]:
    """Build the chat messages for the GPU-0 PEFT LoRA reviewer (`axon-reviewer-lora`).

    System message uses REVIEWER_LORA_SYSTEM_PROMPT (byte-for-byte identical to the
    canonical training prompt in axon_train_reviewer_lora.py) prefixed with '/no_think\n'
    so the live :18499 verdict_threshold_tau sidecar has zero prompt-format skew.
    """
    clipped_diff = _summarize_diff_for_local(diff_text, max_chars=16000)
    static_line = f"\nstatic pre-check findings: {static_note}" if (static_note and static_note != "[]") else ""
    lora_user = (
        f"{REVIEW_RUBRIC}\n\n"
        f"test summary: {summary}{static_line}\n\n"
        f"git diff:\n{clipped_diff}"
    )
    return [
        {"role": "system", "content": f"/no_think\n{REVIEWER_LORA_SYSTEM_PROMPT}"},
        {"role": "user", "content": lora_user},
    ]


def _summarize_diff_for_local(diff_text: str, max_chars: int = 24000) -> str:
    """Fair per-file diff compressor: every file gets a guaranteed budget so changed hunks from
    ALL files survive instead of file #1 starving files #2..#N. Unused per-file budget is carried
    forward to later files. Falls back to single-section (old linear) behavior when the diff has
    no `diff --git ` headers."""
    if len(diff_text) <= max_chars:
        return diff_text
    lines = diff_text.splitlines(keepends=True)
    # Split into per-file sections on `diff --git ` headers (content before the first header
    # belongs to a leading pre-section when non-empty).
    sections: list[list[str]] = []
    pre: list[str] = []
    for line in lines:
        if line.startswith("diff --git "):
            if pre:
                sections.append(pre)
                pre = []
            sections.append([line])
        else:
            if sections:
                sections[-1].append(line)
            else:
                pre.append(line)
    if not sections:
        # No `diff --git ` headers: single-section fallback (old linear clip behavior).
        sections = [lines] if lines else [[]]
    clip_note = "\n... [DIFF CLIPPED FOR LOCAL CONTEXT WINDOW — DO NOT REJECT SOLELY FOR TRUNCATION; CHECK VERIFY_OK AND SHOWN HUNKS] ...\n"
    budget_total = max(256, max_chars - len(clip_note))
    per_file = max(1200, (budget_total - 256) // len(sections))
    kept: list[str] = []
    remaining = budget_total
    clipped = False
    for sec in sections:
        sec_budget = min(per_file, remaining)
        used = 0
        for line in sec:
            is_important = line.startswith(("diff --git ", "+++ ", "--- ", "@@ ", "+", "-"))
            if not is_important and used > sec_budget * 0.6:
                continue
            if used + len(line) > sec_budget:
                if len(sec) > 1 or sec_budget < sum(len(l) for l in sec):
                    clipped = True
                break
            kept.append(line)
            used += len(line)
        # Carry unused budget forward to later files
        remaining -= used
    if clipped:
        kept.append(clip_note)
    return "".join(kept)


def _assert_not_gpu1_endpoint(endpoint: str, label: str = "local reviewer") -> None:
    low = endpoint.lower()
    if any(tok in low for tok in _GPU1_FORBIDDEN_ENDPOINT_TOKENS):
        raise ValueError(f"Refusing GPU 1 endpoint for {label}: {endpoint}")


def _score_archevolve_prm_meta(
    diff_text: str, *, static_ok: bool, verify_ok: bool, base_prob: float = 0.5
) -> dict[str, Any] | None:
    try:
        from archevolve_prm_verifier import score_candidate_diff_calibrated
    except Exception:
        return None
    _t0_ae = time.perf_counter()
    try:
        result = score_candidate_diff_calibrated(
            diff_text, static_ok=static_ok, verify_ok=verify_ok, base_prob=base_prob
        )
    except Exception:
        return None
    if isinstance(result, dict) and result.get("available") is True:
        try:
            import evolve_stage_gate as _esg_ae  # type: ignore
            _esg_ae.record_stage_consumption(
                "ArchEvolve",
                matched=True,
                latency_ms=round((time.perf_counter() - _t0_ae) * 1000.0, 2),
            )
        except Exception:
            pass
        # Fail-soft: consult the calibrated L39 hidden-critic to attach provenance
        # and, when live+well-calibrated, conservatively fuse its veto to lower
        # fastpath confidence (never raises prob, preserving zero false-approves).
        try:
            from archevolve_prm_verifier import score_with_l39_hidden_critic
            l39 = score_with_l39_hidden_critic("code_review", diff_text[:3000], extract_live=True)
            if isinstance(l39, dict) and l39.get("available") is True:
                result["l39_val_auc"] = l39.get("val_auc")
                result["l39_val_ece"] = l39.get("val_ece")
                result["l39_hidden_source"] = l39.get("hidden_source")
                if l39.get("hidden_source") == "live_l39_hidden":
                    result["l39_hidden_prob"] = l39.get("prob")
                    _l39_auc = float(l39.get("val_auc") or 0.0)
                    _l39_ece = float(l39.get("val_ece") or 1.0)
                    if _l39_auc >= 0.85 and _l39_ece <= 0.08:
                        result["prob"] = round(
                            min(float(result.get("prob", 0.5)), float(l39.get("prob", 0.5))), 4
                        )
                        result["l39_fused"] = True
                else:
                    # Suppress zero-vector meta_only_fallback so it never pollutes live L39 AUC.
                    result["l39_hidden_prob"] = None
                    result["l39_fallback_suppressed"] = True
        except Exception:
            pass
        try:
            tfidf = _score_tfidf_critic(diff_text)
            if isinstance(tfidf, dict):
                result["tfidf_critic_prob"] = tfidf.get("prob_approve")
                result["tfidf_val_ece"] = tfidf.get("val_ece")
                result["tfidf_safe_approve"] = bool(tfidf.get("safe_approve"))
        except Exception:
            pass
        return result
    return None


def evaluate_smallmodel_fastpath(
    *,
    diff_text: str,
    static_report: dict[str, Any],
    verify_report: dict[str, Any] | None,
    smallmodel_shadow: dict[str, Any] | None,
    calibration_report: dict[str, Any] | None,
    fastpath_enabled: bool = False,
    calibrated_prm_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed eligibility check for selective `axon-small-reviewer` fast-path (skip Neon).

    Never approves on its own: even when `applied=True`, the caller MUST still verify
    that the trained local reviewer (`axon-reviewer-lora`) returned `ok=True` and `APPROVE`.
    A deterministic 10% hash audit sample ALWAYS calls Neon so live calibration never goes blind.
    """
    reasons: list[str] = []
    if not static_report.get("ok"):
        reasons.append("static_check_failed")
    if verify_report is None or not verify_report.get("ok"):
        reasons.append("verify_not_ok")
    diff_bytes = len(diff_text.encode("utf-8", errors="replace"))
    effective_max_bytes = FASTPATH_MAX_DIFF_BYTES
    if (
        verify_report is not None
        and verify_report.get("ok") is True
        and isinstance(calibrated_prm_meta, dict)
        and calibrated_prm_meta.get("available") is True
    ):
        try:
            _e_l39_p = float(calibrated_prm_meta.get("l39_hidden_prob") or 0.0)
            _e_l39_auc = float(calibrated_prm_meta.get("l39_val_auc") or 0.0)
            _e_l39_ece = float(calibrated_prm_meta.get("l39_val_ece") if calibrated_prm_meta.get("l39_val_ece") is not None else 1.0)
            _l39_hi = (
                math.isfinite(_e_l39_p) and _e_l39_p >= 0.96
                and math.isfinite(_e_l39_auc) and _e_l39_auc >= 0.90
                and math.isfinite(_e_l39_ece) and _e_l39_ece <= 0.08
            )
        except (TypeError, ValueError):
            _l39_hi = False
        try:
            _e_tf_p = float(calibrated_prm_meta.get("tfidf_critic_prob") or 0.0)
            _e_tf_ece = float(calibrated_prm_meta.get("tfidf_val_ece") if calibrated_prm_meta.get("tfidf_val_ece") is not None else 1.0)
            _e_prm_p = float(calibrated_prm_meta.get("prob") or 0.0)
            _tf_hi = (
                math.isfinite(_e_tf_p) and _e_tf_p >= 0.92
                and math.isfinite(_e_tf_ece) and _e_tf_ece <= 0.05
                and math.isfinite(_e_prm_p) and _e_prm_p >= 0.75
            )
        except (TypeError, ValueError):
            _tf_hi = False
        if _l39_hi or _tf_hi:
            effective_max_bytes = FASTPATH_EXPANDED_MAX_DIFF_BYTES
    if diff_bytes > effective_max_bytes:
        reasons.append(f"diff_too_large_{diff_bytes}_gt_{effective_max_bytes}")
    low_diff = diff_text.lower()
    for tok in FASTPATH_FORBIDDEN_PATH_TOKENS:
        if tok in low_diff:
            reasons.append(f"forbidden_diff_token:{tok}")
            break

    # Calibrated ArchEvolve PRM fast-path: bypass uncalibrated smallmodel checks
    # when PRM metrics + prob pass, but only after static/verify/size/forbidden gates.
    if not reasons and isinstance(calibrated_prm_meta, dict) and calibrated_prm_meta.get("available") is True:
        try:
            _auc = float(calibrated_prm_meta.get("val_auc") or 0.0)
            _ece = float(calibrated_prm_meta.get("val_ece") if calibrated_prm_meta.get("val_ece") is not None else 1.0)
            _prob = float(calibrated_prm_meta.get("prob") or 0.0)
        except (TypeError, ValueError):
            _auc, _ece, _prob = 0.0, 1.0, 0.0
        if math.isfinite(_auc) and _auc >= FASTPATH_MIN_ACTIVE_AUC and math.isfinite(_ece) and _ece <= FASTPATH_MAX_ACTIVE_ECE and math.isfinite(_prob) and _prob >= FASTPATH_MIN_PROB_FLOOR:
            audit_sampled = (int(hashlib.sha256(diff_text.encode("utf-8", errors="replace")).hexdigest()[:8], 16) % 10) == 0
            return {
                "eligible": True,
                "applied": bool(fastpath_enabled and not audit_sampled),
                "audit_sampled": audit_sampled,
                "reasons": [],
                "critic": "archevolve_prm_verifier",
            }
        try:
            _l39_auc = float(calibrated_prm_meta.get("l39_val_auc") or 0.0)
            _l39_ece = float(calibrated_prm_meta.get("l39_val_ece") if calibrated_prm_meta.get("l39_val_ece") is not None else 1.0)
            _l39_prob = float(calibrated_prm_meta.get("l39_hidden_prob") or 0.0)
        except (TypeError, ValueError):
            _l39_auc, _l39_ece, _l39_prob = 0.0, 1.0, 0.0
        if math.isfinite(_l39_auc) and _l39_auc >= 0.90 and math.isfinite(_l39_ece) and _l39_ece <= 0.08 and math.isfinite(_l39_prob) and _l39_prob >= 0.95 and math.isfinite(_prob) and _prob >= 0.50:
            audit_sampled = (int(hashlib.sha256(diff_text.encode("utf-8", errors="replace")).hexdigest()[:8], 16) % 10) == 0
            return {
                "eligible": True,
                "applied": bool(fastpath_enabled and not audit_sampled),
                "audit_sampled": audit_sampled,
                "reasons": [],
                "critic": "l39_hidden_prm_consensus",
            }

    active_cal = (
        calibration_report.get("active_version_smallmodel_shadow")
        if isinstance(calibration_report, dict)
        else None
    )
    if not isinstance(active_cal, dict) or not active_cal.get("present", True):
        reasons.append("calibration_report_missing")
        rec_thr = FASTPATH_MIN_PROB_FLOOR
    else:
        try:
            n_samples = int(active_cal.get("samples") or 0)
            auc = float(active_cal.get("roc_auc") or 0.0)
            ece = float(active_cal.get("ece") if active_cal.get("ece") is not None else 1.0)
            cov = float(active_cal.get("max_coverage_at_2pct_risk_pct") or 0.0)
            rec_raw = active_cal.get("recommended_approve_threshold")
            rec_thr = max(
                FASTPATH_MIN_PROB_FLOOR,
                float(rec_raw) if isinstance(rec_raw, (int, float)) and math.isfinite(float(rec_raw)) else FASTPATH_MIN_PROB_FLOOR,
            )
        except (TypeError, ValueError):
            reasons.append("calibration_metrics_invalid")
            n_samples, auc, ece, cov, rec_thr = 0, 0.0, 1.0, 0.0, FASTPATH_MIN_PROB_FLOOR
        else:
            if n_samples < FASTPATH_MIN_ACTIVE_SAMPLES:
                reasons.append(f"calibration_samples_{n_samples}_lt_{FASTPATH_MIN_ACTIVE_SAMPLES}")
            if not math.isfinite(auc) or auc < FASTPATH_MIN_ACTIVE_AUC:
                reasons.append(f"calibration_auc_{auc:.4f}_lt_{FASTPATH_MIN_ACTIVE_AUC}")
            if not math.isfinite(ece) or ece > FASTPATH_MAX_ACTIVE_ECE:
                reasons.append(f"calibration_ece_{ece:.4f}_gt_{FASTPATH_MAX_ACTIVE_ECE}")
            if not math.isfinite(cov) or cov <= 0.0:
                reasons.append("calibration_zero_safe_coverage")

    if not isinstance(smallmodel_shadow, dict) or not smallmodel_shadow.get("available"):
        reasons.append("smallmodel_unavailable")
    elif smallmodel_shadow.get("decision") != ndv.VERDICT_APPROVE:
        reasons.append(f"smallmodel_decision_{smallmodel_shadow.get('decision')}")
    else:
        probs = smallmodel_shadow.get("probs") if isinstance(smallmodel_shadow.get("probs"), dict) else {}
        p_raw = probs.get(ndv.VERDICT_APPROVE)
        if p_raw is None:
            p_raw = smallmodel_shadow.get("confidence")
        try:
            p_approve = float(p_raw)
        except (TypeError, ValueError):
            p_approve = 0.0
        if not math.isfinite(p_approve) or p_approve < rec_thr:
            reasons.append(f"smallmodel_prob_{p_approve:.4f}_lt_{rec_thr:.2f}")

    # Deterministic 10% shadow audit: always run Neon on 1 in 10 eligible diffs so live AUC/ECE stays fresh
    audit_sampled = (int(hashlib.sha256(diff_text.encode("utf-8", errors="replace")).hexdigest()[:8], 16) % 10) == 0
    eligible = len(reasons) == 0
    applied = bool(eligible and fastpath_enabled and not audit_sampled)
    return {
        "eligible": eligible,
        "applied": applied,
        "audit_sampled": audit_sampled,
        "reasons": reasons,
        "critic": "axon_small_reviewer",
    }


def resolve_smallmodel_fastpath_enabled(
    allow_smallmodel_fastpath: bool | None,
    *,
    env_value: str | None = None,
    lora_primary_ready: bool | None = None,
    l39_calibrated_ready: bool = False,
) -> bool:
    """Resolve whether selective fast-path should be active.

    Priority:
      1. Explicit `allow_smallmodel_fastpath` (non-None) wins over env.
      2. Env `AXON_SMALLMODEL_FASTPATH` (or passed `env_value`):
         - "0"/"false"/"no"/"off" -> False
         - "1"/"true"/"yes"/"on"  -> True
      3. Default ("auto" or unrecognized): defer to `lora_primary_ready`.
         If `lora_primary_ready` is None, probe the host calibration receipt.
    """
    if allow_smallmodel_fastpath is not None:
        return bool(allow_smallmodel_fastpath)
    raw = (env_value if env_value is not None else os.environ.get("AXON_SMALLMODEL_FASTPATH", "auto")).strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    # "auto" or unrecognized -> defer to primary-readiness
    if l39_calibrated_ready:
        return True
    if lora_primary_ready is not None:
        return bool(lora_primary_ready)
    return _is_lora_reviewer_primary_ready(calibrated_tau_enforced=True)


def _is_lora_reviewer_graduated(receipt_path: Path | None = None) -> bool:
    """Check whether the LoRA reviewer has passed safety and balanced graduation criteria.

    If AXON_REVIEWER_LORA_PRIMARY is "1" -> True; "0" -> False.
    Otherwise inspect receipt_path (or default) and return True only if
    safety_passed is True AND balanced_graduated is True.
    """
    primary = os.environ.get("AXON_REVIEWER_LORA_PRIMARY", "")
    if primary == "1":
        return True
    if primary == "0":
        return False
    path = receipt_path or Path("/var/lib/axon-forge/adapters/axon-reviewer-lora/train_receipt.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return bool(data.get("safety_passed") is True and data.get("balanced_graduated") is True)
    except Exception:
        return False


def evaluate_reviewer_canary(records: list[dict], *, min_recall: float = 0.60, max_false_approve_rate: float = 0.05) -> dict:
    bugs_expected = bugs_caught = false_approves = clean_expected = clean_approved = 0
    for r in records:
        exp, pred = r.get("expected"), r.get("predicted")
        if exp == "CHANGES_REQUESTED":
            bugs_expected += 1
            if pred == "CHANGES_REQUESTED":
                bugs_caught += 1
            elif pred == "APPROVE":
                false_approves += 1
        elif exp == "APPROVE":
            clean_expected += 1
            if pred == "APPROVE":
                clean_approved += 1
    bug_recall = (bugs_caught / bugs_expected) if bugs_expected else 1.0
    false_approve_rate = (false_approves / bugs_expected) if bugs_expected else 0.0
    return {
        "total": len(records), "bugs_expected": bugs_expected, "bugs_caught": bugs_caught,
        "false_approves": false_approves, "clean_expected": clean_expected,
        "clean_approved": clean_approved, "bug_recall": bug_recall,
        "false_approve_rate": false_approve_rate,
        "demote_lora_sidecar": bool(bugs_expected > 0 and (bug_recall < min_recall or false_approve_rate > max_false_approve_rate)),
    }


def _is_lora_sidecar_demoted_by_canary(status_path: Path | str | None = None) -> bool:
    try:
        path = Path(status_path) if status_path is not None else Path(os.environ.get("AXON_REVIEWER_CANARY_STATUS", str(DEFAULT_CANARY_STATUS_PATH)))
        data = json.loads(path.read_text(encoding="utf-8"))
        return bool(data.get("demote_lora_sidecar", False)) if isinstance(data, dict) else False
    except Exception:
        return False


def _is_lora_reviewer_primary_ready(
    receipt_path: Path | None = None,
    *,
    calibrated_tau_enforced: bool = False,
) -> bool:
    """Softer readiness gate: is the LoRA reviewer safe enough to serve as the primary local leg?

    If AXON_REVIEWER_LORA_PRIMARY is "1" -> True; "0" -> False.
    Otherwise inspect receipt_path (or default) and require safety_passed is True, then:
      - balanced_graduated is True -> True (strict graduation path), or
      - balanced held-out metrics are strong enough: n >= 20, false_approve_count/n <= 0.02,
        balanced_acc >= 0.75, approve_recall >= 0.55 -> True.
    Additionally, if best_safe_epoch is explicitly False, return False (no safe epoch found).
    If after_val_raw is present with n > 0, its raw FA rate must also be <= 2%.
    Any load/parse error returns False (fail closed).

    When *calibrated_tau_enforced* is True (live sidecar enforces verdict_threshold_tau
    bit-for-bit on every request), the gate ignores best_safe_epoch and after_val_raw,
    and instead checks the calibrated validation metrics from after_val_calibrated
    (or after_val as fallback) against n >= 20, FA/n <= 0.02, balanced_acc >= 0.75,
    approve_recall >= 0.55.
    """
    primary = os.environ.get("AXON_REVIEWER_LORA_PRIMARY", "")
    if primary == "1":
        return True
    if primary == "0":
        return False
    path = receipt_path or Path("/var/lib/axon-forge/adapters/axon-reviewer-lora/train_receipt.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("safety_passed") is not True:
            return False
        if data.get("balanced_graduated") is True:
            return True
        if calibrated_tau_enforced:
            # Live sidecar enforces verdict_threshold_tau bit-for-bit on every request,
            # so we trust the calibrated metrics and skip raw-FA / best_safe_epoch checks.
            cal = data.get("after_val_calibrated") or data.get("after_val") or {}
            n = int(cal.get("n") or 0)
            fa = int(cal.get("false_approve_count") or 0)
            bal_acc = float(cal.get("balanced_acc") or 0.0)
            approve_recall = float(cal.get("approve_recall") or 0.0)
            return n >= 20 and (fa / n) <= 0.02 and bal_acc >= 0.75 and approve_recall >= 0.55
        # Block if no safe epoch was found during training
        if data.get("best_safe_epoch") is False:
            return False
        after_val = data.get("after_val") or {}
        n = int(after_val.get("n") or 0)
        fa = int(after_val.get("false_approve_count") or 0)
        bal_acc = float(after_val.get("balanced_acc") or 0.0)
        approve_recall = float(after_val.get("approve_recall") or 0.0)
        # Check raw (greedy tau=0) FA rate if after_val_raw is present
        after_val_raw = data.get("after_val_raw")
        if isinstance(after_val_raw, dict) and int(after_val_raw.get("n") or 0) > 0:
            raw_fa_rate = int(after_val_raw.get("false_approve_count") or 0) / int(after_val_raw["n"])
            if raw_fa_rate > 0.02:
                return False
        return n >= 20 and (fa / n) <= 0.02 and bal_acc >= 0.75 and approve_recall >= 0.55
    except Exception:
        return False


def _probe_sidecar_reviewer_status(
    chat_endpoint: str,
    timeout_s: float = 0.6,
) -> tuple[Path | None, bool]:
    """Probe a LoRA sidecar's /health endpoint for receipt path and tau enforcement.

    Derives the /health URL from *chat_endpoint* (replaces the path component
    with /health), queries it with urllib, and extracts:
      - adapters["axon-reviewer-lora"]["path"] -> Path(p)/"train_receipt.json"
      - calibrated_tau_enforced flag (top-level or adapter-level)

    Returns (receipt_path_or_None, calibrated_tau_enforced).
    Fail-closed: returns (None, False) on any error.
    """
    try:
        parsed = urllib.parse.urlparse(chat_endpoint)
        health_url = f"{parsed.scheme}://{parsed.netloc}/health"
        req = urllib.request.Request(
            health_url,
            method="GET",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        adapters = doc.get("adapters") or {}
        reviewer_adapter = adapters.get("axon-reviewer-lora") or {}
        adapter_path = reviewer_adapter.get("path")
        receipt_path = None
        if adapter_path:
            receipt_path = Path(adapter_path) / "train_receipt.json"
        tau_enforced = bool(
            doc.get("calibrated_tau_enforced")
            or reviewer_adapter.get("calibrated_tau_enforced")
        )
        return (receipt_path, tau_enforced)
    except Exception:
        return (None, False)


def _should_escalate_local_think_review(
    diff_text: str,
    lora_verdict: str,
    *,
    max_bytes: int = LOCAL_REVIEWER_MAX_APPROVE_BYTES,
) -> tuple[bool, str]:
    """Return (escalate, reason) for the Tier-1.5 thinking reviewer escalation."""
    if lora_verdict != ndv.VERDICT_APPROVE:
        return (False, "")
    if os.environ.get("AXON_LOCAL_THINK_REVIEW_DISABLE", "0") == "1":
        return (False, "")
    if len(diff_text.encode("utf-8")) > max_bytes:
        return (True, "large_diff")
    # Count touched files: prefer +++ b/ lines, fall back to diff --git lines.
    touched = sum(1 for ln in diff_text.splitlines() if ln.startswith("+++ b/"))
    if touched == 0:
        touched = sum(1 for ln in diff_text.splitlines() if ln.startswith("diff --git "))
    if touched >= 2:
        return (True, "multi_file_diff")
    return (False, "")


def _call_local_fusen_reviewer(
    diff_text: str,
    summary: str,
    static_report: dict[str, Any],
    *,
    endpoint: str = DEFAULT_FUSEN_ENDPOINT,
    model: str = DEFAULT_FUSEN_MODEL,
    timeout_s: float = 60.0,
    lora_endpoint: str | None = None,
    lora_model: str = DEFAULT_LORA_SIDECAR_MODEL,
    think_endpoint: str | None = None,
    think_model: str = DEFAULT_THINK_REVIEW_MODEL,
) -> dict[str, Any]:
    _assert_not_gpu1_endpoint(endpoint, "local reviewer")
    if think_endpoint is not None and think_endpoint.strip():
        _assert_not_gpu1_endpoint(think_endpoint.strip(), "GPU-0 thinking reviewer")
    t0 = time.perf_counter()
    clipped_diff = _summarize_diff_for_local(diff_text, max_chars=24000)
    static_note = json.dumps(static_report.get("findings") or [])[:1000]

    if lora_endpoint is None and _is_lora_sidecar_demoted_by_canary():
        eff_think_endpoint = (
            think_endpoint.strip()
            if think_endpoint is not None and think_endpoint.strip()
            else os.environ.get("AXON_LOCAL_THINK_REVIEW_ENDPOINT", DEFAULT_THINK_REVIEW_ENDPOINT).strip()
        )
        if eff_think_endpoint:
            _assert_not_gpu1_endpoint(eff_think_endpoint, "GPU-0 thinking reviewer")
            try:
                think_payload: dict[str, Any] = {
                    "model": think_model, "temperature": 0.0,
                    "max_tokens": LOCAL_THINK_REVIEW_MAX_TOKENS,
                    "chat_template_kwargs": {"enable_thinking": True},
                    "messages": [
                        {"role": "system", "content": f"{REVIEW_RUBRIC}\n[DEFECT CHECKLIST]\n{LOCAL_DEFECT_CHECKLIST}"},
                        {"role": "user", "content": f"static pre-check findings: {static_note}\ntest summary: {summary}\n\ngit diff:\n{clipped_diff}"},
                    ],
                }
                treq = urllib.request.Request(eff_think_endpoint, data=json.dumps(think_payload).encode("utf-8"), method="POST", headers={"Content-Type": "application/json", "Accept": "application/json"})
                with urllib.request.urlopen(treq, timeout=min(timeout_s, 45.0)) as tresp:
                    tdoc = json.loads(tresp.read().decode("utf-8", errors="replace"))
                tmsg = ((tdoc.get("choices") or [{}])[0].get("message") or {})
                traw = str(tmsg.get("content") or "").strip() or str(tmsg.get("reasoning_content") or "").strip()
                tclean = _THINK_RE.sub("", traw).strip() or traw
                tverdict = _extract_verdict_clean(tclean)
                if tverdict in (ndv.VERDICT_APPROVE, ndv.VERDICT_CHANGES_REQUESTED):
                    return {"ok": True, "verdict": tverdict, "response_text": tclean, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), "model": str(tdoc.get("model") or think_model), "local_backend": "gpu0_cereworld35b_think_canary_demoted"}
            except Exception:
                pass  # fail soft to fallback below

    # Gap #1: Prefer live GPU-0 PEFT LoRA sidecar (`axon-reviewer-lora` on :18499) when enabled,
    # failing closed transparently back to `:18496` `fusen-local` if unreachable or unparseable.
    eff_lora_endpoint = ""
    if lora_endpoint is not None:
        eff_lora_endpoint = lora_endpoint.strip()
    elif (os.environ.get("AXON_REVIEWER_LORA_DISABLE", "0") != "1"
          and endpoint == DEFAULT_FUSEN_ENDPOINT):
        candidate_ep = os.environ.get("AXON_REVIEWER_LORA_ENDPOINT", DEFAULT_LORA_SIDECAR_ENDPOINT).strip()
        live_receipt, tau_enforced = _probe_sidecar_reviewer_status(candidate_ep)
        if _is_lora_reviewer_primary_ready(
            receipt_path=live_receipt,
            calibrated_tau_enforced=tau_enforced,
        ):
            eff_lora_endpoint = candidate_ep
    if eff_lora_endpoint:
        _assert_not_gpu1_endpoint(eff_lora_endpoint, "GPU-0 LoRA reviewer sidecar")
        lora_payload: dict[str, Any] = {
            "model": lora_model,
            "temperature": 0.0,
            "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": _build_lora_reviewer_messages(diff_text, summary, static_note),
        }
        try:
            lreq = urllib.request.Request(
                eff_lora_endpoint,
                data=json.dumps(lora_payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            with urllib.request.urlopen(lreq, timeout=min(timeout_s, 30.0)) as lresp:
                ldoc = json.loads(lresp.read().decode("utf-8", errors="replace"))
            lmsg = ((ldoc.get("choices") or [{}])[0].get("message") or {})
            lraw = str(lmsg.get("content") or "").strip()
            lclean = _THINK_RE.sub("", lraw).strip() or lraw
            lverdict = _extract_verdict_clean(lclean)
            if lclean and lverdict in (ndv.VERDICT_APPROVE, ndv.VERDICT_CHANGES_REQUESTED):
                # Tier-1.5: if the fast 4B sidecar APPROVED, optionally escalate to a
                # thinking-enabled reviewer on a complex diff.
                _esc, _esc_reason = _should_escalate_local_think_review(diff_text, lverdict)
                _can_escalate = _esc and (lora_endpoint is None or think_endpoint is not None)
                if _can_escalate:
                    eff_think_endpoint = (
                        think_endpoint.strip()
                        if think_endpoint is not None
                        else os.environ.get("AXON_LOCAL_THINK_REVIEW_ENDPOINT", DEFAULT_THINK_REVIEW_ENDPOINT).strip()
                    )
                    if eff_think_endpoint:
                        _assert_not_gpu1_endpoint(eff_think_endpoint, "GPU-0 thinking reviewer")
                        try:
                            think_payload: dict[str, Any] = {
                                "model": think_model,
                                "temperature": 0.0,
                                "max_tokens": LOCAL_THINK_REVIEW_MAX_TOKENS,
                                "chat_template_kwargs": {"enable_thinking": True},
                                "messages": [
                                    {"role": "system", "content": (
                                        f"{REVIEW_RUBRIC}\n[DEFECT CHECKLIST]\n{LOCAL_DEFECT_CHECKLIST}"
                                    )},
                                    {"role": "user", "content": (
                                        f"static pre-check findings: {static_note}\n"
                                        f"test summary: {summary}\n\n"
                                        f"git diff:\n{clipped_diff}"
                                    )},
                                ],
                            }
                            treq = urllib.request.Request(
                                eff_think_endpoint,
                                data=json.dumps(think_payload).encode("utf-8"),
                                method="POST",
                                headers={"Content-Type": "application/json", "Accept": "application/json"},
                            )
                            with urllib.request.urlopen(treq, timeout=min(timeout_s, 45.0)) as tresp:
                                tdoc = json.loads(tresp.read().decode("utf-8", errors="replace"))
                            tmsg = ((tdoc.get("choices") or [{}])[0].get("message") or {})
                            traw = str(tmsg.get("content") or "").strip()
                            if not traw:
                                # Fall back to reasoning_content if content is empty.
                                traw = str(tmsg.get("reasoning_content") or "").strip()
                            tclean = _THINK_RE.sub("", traw).strip() or traw
                            tverdict = _extract_verdict_clean(tclean)
                            if tverdict in (ndv.VERDICT_APPROVE, ndv.VERDICT_CHANGES_REQUESTED):
                                return {
                                    "ok": True,
                                    "verdict": tverdict,
                                    "response_text": tclean,
                                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                                    "model": str(tdoc.get("model") or think_model),
                                    "local_backend": "gpu0_cereworld35b_think",
                                    "think_escalation_reason": _esc_reason,
                                    "local_adapter_sha256": str(ldoc.get("adapter_sha256") or ""),
                                }
                        except Exception:
                            # Fail soft: fall through to original gpu0_lora_sidecar result.
                            pass
                return {
                    "ok": True,
                    "verdict": lverdict,
                    "response_text": lclean,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "model": str(ldoc.get("model") or lora_model),
                    "local_backend": "gpu0_lora_sidecar",
                    "local_adapter_sha256": str(ldoc.get("adapter_sha256") or ""),
                }
        except Exception:
            pass

    fallback_backend = "fusen_local_fallback" if eff_lora_endpoint else "fusen_local"
    if (
        endpoint == DEFAULT_FUSEN_ENDPOINT
        and len(diff_text) < 16000  # thinking escalation applies to large diffs; keep them on _invoke path
        and model in (DEFAULT_FUSEN_MODEL, 'fusen', 'fusen-local', 'cereworld', 'cereworld-35b', 'claude-fusen', 'claude-fusen-cereworld')
        and os.environ.get("AXON_REVIEW_CRITIC_SPECIALIST", "1") != "0"
    ):
        specialist_adapter = _resolve_active_review_critic_model()
        if specialist_adapter:
            try:
                _sc_endpoint = "http://127.0.0.1:18309/v1/chat/completions"
                _assert_not_gpu1_endpoint(_sc_endpoint, "local reviewer")
                _sc_payload: dict[str, Any] = {
                    "model": specialist_adapter,
                    "temperature": 0,
                    "max_tokens": 768,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [
                        {"role": "system", "content": f"/no_think\n{REVIEW_RUBRIC}"},
                        {"role": "user", "content": '[DEFECT CHECKLIST — check every item against the diff before deciding]\n' + LOCAL_DEFECT_CHECKLIST + '\n\n' + f"static pre-check findings: {static_note}\ntest summary: {summary}\n\ngit diff:\n{clipped_diff}"},
                    ],
                }
                _sc_headers = {"Content-Type": "application/json", "Accept": "application/json", "x-trainloop-think": "off"}
                _tok_p = Path("/etc/cere-inkling-dev/qwen4.token")
                if _tok_p.is_file():
                    _tok_v = _tok_p.read_text(encoding="utf-8", errors="replace").strip()
                    if _tok_v:
                        _sc_headers["Authorization"] = f"Bearer {_tok_v}"
                _sc_req = urllib.request.Request(
                    _sc_endpoint, data=json.dumps(_sc_payload).encode("utf-8"), method="POST",
                    headers=_sc_headers,
                )
                with urllib.request.urlopen(_sc_req, timeout=min(timeout_s, 30.0)) as _sc_resp:
                    _sc_doc = json.loads(_sc_resp.read().decode("utf-8", errors="replace"))
                _sc_msg = ((_sc_doc.get("choices") or [{}])[0].get("message") or {})
                _sc_text = str(_sc_msg.get("content") or "").strip() or str(_sc_msg.get("reasoning_content") or "").strip()
                if _sc_text:
                    _sc_clean = _THINK_RE.sub("", _sc_text).strip() or _sc_text
                    _sc_verdict = _extract_verdict_clean(_sc_clean)
                    if _sc_verdict in (ndv.VERDICT_APPROVE, ndv.VERDICT_CHANGES_REQUESTED):
                        return {
                            "ok": True, "verdict": _sc_verdict, "response_text": _sc_clean,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "model": specialist_adapter, "local_backend": "gpu0_review_critic_lora",
                        }
            except Exception:
                pass  # fail-soft: fall through to fusen_local fallback
    def _invoke(diff_slice: str, sys_msg: str, max_tok: int, *, enable_thinking: bool = False, req_timeout: float | None = None) -> tuple[str, str, str]:
        user_content = (
            f"{REVIEW_RUBRIC}\n\n"
            f"static pre-check findings: {static_note}\n"
            f"test summary: {summary}\n\n"
            f"[DEFECT CHECKLIST — check every item against the diff before deciding]\n"
            f"{LOCAL_DEFECT_CHECKLIST}\n\n"
            f"git diff:\n{diff_slice}"
        )
        if enable_thinking:
            sys_content = sys_msg
            payload: dict[str, Any] = {
                "model": model,
                "temperature": 0,
                "max_tokens": max_tok,
                "chat_template_kwargs": {"enable_thinking": True},
                "messages": [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": user_content},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer any-key",
            }
        else:
            sys_content = f"/no_think\n{sys_msg}"
            payload = {
                "model": model,
                "temperature": 0,
                "max_tokens": max_tok,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": user_content},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer any-key",
                "x-trainloop-think": "off",
            }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=(req_timeout if req_timeout is not None else timeout_s)) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((doc.get("choices") or [{}])[0].get("message") or {})
        raw_content = str(msg.get("content") or "").strip()
        raw_reason = str(msg.get("reasoning_content") or "").strip()
        if raw_content:
            cleaned = _THINK_RE.sub("", raw_content).strip()
            final_text = cleaned or raw_content
            return final_text, _extract_verdict_clean(final_text), str(doc.get("model") or model)
        # Empty content means thinking truncated before answer: never parse echoed rubric from reasoning_content
        return raw_reason, ndv.VERDICT_WARN, str(doc.get("model") or model)

    try:
        # Attempt 1: adversarial bug-hunting pass. Thinking is enabled for larger diffs so the
        # local model can actually reason about logic before committing to a verdict.
        use_thinking = len(diff_text) >= 16000
        max_tok = 2048 if use_thinking else 768
        try:
            text, verdict, used_model = _invoke(
                clipped_diff,
                (
                    "You are an adversarial bug hunter reviewing this diff. VERIFY_OK=TRUE does NOT guarantee "
                    "untested paths are bug-free. Before outputting VERDICT: APPROVE, actively check for: "
                    "logic/off-by-one bugs, parser-boundary bugs, dropped code or state, register/liveness bugs, "
                    "missing edge-case tests, and unrelated file scope creep. Only output VERDICT: CHANGES_REQUESTED "
                    "if you cite a concrete blocking correctness, security, data-loss, or safety-invariant bug "
                    "(or VERIFY_OK=FALSE / blocking static findings). Do NOT reject for minor style nits or diff "
                    "truncation; if no concrete blocking bug is found, state 'No blocking issues.' and end with "
                    "VERDICT: APPROVE."
                ),
                max_tok,
                enable_thinking=use_thinking,
                req_timeout=min(timeout_s, 35.0) if use_thinking else None,
            )
        except Exception:
            # Thinking timeout on a busy host must fall through to the fast /no_think retry, not abort.
            text, verdict, used_model = "", ndv.VERDICT_WARN, model
        if not text or verdict == ndv.VERDICT_WARN:
            # 1 fast concise retry with generous token headroom so local Qwen never clips before VERDICT
            retry_text, retry_verdict, retry_model = _invoke(
                _summarize_diff_for_local(diff_text, max_chars=12000),
                (
                    "Do not think step by step. Output 1-2 concise lines citing a concrete blocking bug (or 'No blocking "
                    "issues.' if none) then exactly one standalone line: VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED."
                ),
                768,
                enable_thinking=False,
                req_timeout=min(timeout_s, 30.0),
            )
            if retry_text and (retry_verdict != ndv.VERDICT_WARN or not text):
                text, verdict, used_model = retry_text, retry_verdict, retry_model
        return {
            "ok": True,
            "verdict": verdict,
            "response_text": text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "model": used_model,
            "local_backend": fallback_backend,
            "local_adapter_sha256": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "local_backend": fallback_backend,
            "local_adapter_sha256": "",
            "verdict": ndv.VERDICT_WARN,
            "response_text": "",
            "error": str(exc)[:300],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "model": model,
        }


def _call_neon_reviewer(
    diff_text: str,
    summary: str,
    *,
    endpoint: str = ndv.DEFAULT_ENDPOINT,
    effort: str = "medium",
    timeout_s: int = 180,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload = ndv.build_payload(diff_text, summary, timeout_s=timeout_s, effort=effort)
    res = ndv.submit_escalate(payload, endpoint=endpoint, timeout_s=timeout_s)
    raw = res.get("response") if isinstance(res.get("response"), dict) else {}
    text = str(raw.get("response") or res.get("raw") or "").strip()
    return {
        "ok": bool(res.get("ok")),
        "verdict": str(res.get("verdict") or ndv.VERDICT_WARN),
        "response_text": text,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "effort": raw.get("effort") or effort,
        "transport": raw.get("prompt_transport"),
        "error": res.get("error"),
    }


def _load_existing_distill_hashes(distill_path: Path) -> set[str]:
    seen: set[str] = set()
    if not distill_path.is_file():
        return seen
    for ln in distill_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
            if r.get("dedup_sha256"):
                seen.add(str(r["dedup_sha256"]))
        except ValueError:
            continue
    return seen


def _harvest_disagreement(
    *,
    diff_text: str,
    summary: str,
    local_res: dict[str, Any],
    neon_res: dict[str, Any],
    false_approve: bool,
    distill_path: Path,
) -> bool:
    """Write a zero-contamination DPO/RLVR pair (chosen=Neon, rejected=Local) when reviewers disagree."""
    neon_txt = str(neon_res.get("response_text") or "").strip()
    local_txt = str(local_res.get("response_text") or "").strip()
    # Even when local_txt is empty/truncated (causing WARN), substitute marker so ALL disagreements are harvested
    if not neon_txt:
        return False
    if not local_txt:
        local_txt = "[LOCAL_EMPTY_OR_TRUNCATED_WARN]"
    if _is_contaminated(diff_text, summary, neon_txt, local_txt):
        return False
    prompt = f"{REVIEW_RUBRIC}\n\ntest summary: {summary}\n\ngit diff:\n{diff_text[:24000]}"
    dedup = hashlib.sha256((prompt[:1000] + "\n" + neon_txt[:400] + "\n" + local_txt[:400]).encode("utf-8")).hexdigest()[:24]
    if dedup in _load_existing_distill_hashes(distill_path):
        return False
    distill_path.parent.mkdir(parents=True, exist_ok=True)
    # Determine priority: critical_false_approve for false approve, parse_warn_gap for WARN vs anything, else false_reject
    local_verdict = local_res.get("verdict")
    priority = "critical_false_approve" if false_approve else ("parse_warn_gap" if local_verdict == "WARN" else "false_reject")
    row = {
        "schema": "axon.dual_review.distill_rlvr/1",
        "ts_et": _now_et(),
        "dedup_sha256": dedup,
        "priority": priority,
        "false_approve": false_approve,
        "neon_verdict": neon_res.get("verdict"),
        "local_verdict": local_res.get("verdict"),
        "prompt": prompt,
        "chosen": neon_txt,
        "rejected": local_txt,
        "wrong_acc": 0,
    }
    with distill_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return True


def _resolve_active_review_critic_model(pointer_path: Path | None = None) -> str:
    """Fail-soft read of the active review-critic LoRA adapter pointer (zero-FalseAcc gate). Returns adapter or ""."""
    path = pointer_path or Path("/var/lib/axon-forge/telemetry/REVIEW_CRITIC_ACTIVE_ADAPTER.json")
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("ok") is True and d.get("canary_vault_passed") is True and int(d.get("wrong_acc", 1)) == 0:
            return str(d.get("adapter") or "").strip()
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return ""


def compute_effective_max_approve_bytes(
    stats: dict[str, Any] | None,
    *,
    base_bytes: int = LOCAL_REVIEWER_MAX_APPROVE_BYTES,
    lifted_bytes: int = 16384,
    tight_bytes: int = 2048,
    min_window: int = 20,
    min_local_ok_pct: float = 95.0,
    max_fa_rate_pct: float = 8.0,
) -> int:
    if base_bytes != 8192:
        return base_bytes
    if not isinstance(stats, dict):
        return base_bytes
    try:
        # Fail-closed tightening: when false-approve rate is elevated (but window >= 10),
        # clamp the approvable diff budget to prevent 2-8 KB false approves under elevated FA.
        if int(stats.get("window_reviews") or 0) >= 10 and (float(stats.get("false_approve_rate_pct") or 0.0) > max_fa_rate_pct or (int(stats.get("false_approve_count") or 0) > 0 and int(stats.get("window_reviews") or 0) < min_window)):
            return tight_bytes
        if int(stats.get("window_reviews") or 0) >= min_window and int(stats.get("false_approve_count") or 0) == 0 and float(stats.get("local_ok_rate_pct") or 0.0) >= min_local_ok_pct:
            return lifted_bytes
    except (TypeError, ValueError):
        return base_bytes
    return base_bytes


def compute_dual_review_stats(
    history_path: Path = DEFAULT_HISTORY_PATH,
    distill_path: Path = DEFAULT_DISTILL_PATH,
    *,
    window: int = GRADUATION_MIN_WINDOW,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if history_path.is_file():
        for ln in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rows.append(json.loads(ln))
            except ValueError:
                continue
    distill_count = 0
    if distill_path.is_file():
        distill_count = sum(1 for ln in distill_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    if not rows:
        return {
            "present": False,
            "total_reviews": 0,
            "window_reviews": 0,
            "agreement_rate_pct": None,
            "false_approve_count": 0,
            "false_approve_rate_pct": 0.0,
            "false_reject_rate_pct": 0.0,
            "local_ok_rate_pct": 0.0,
            "local_median_ms": None,
            "neon_median_ms": None,
            "distill_pairs_harvested": distill_count,
            "ready_for_local_graduation": False,
        }
    recent = rows[-window:]
    n = len(recent)
    agreed = sum(1 for r in recent if r.get("agreed"))
    fa = sum(1 for r in recent if r.get("false_approve"))
    fr = sum(1 for r in recent if r.get("false_reject"))
    loc_ms = [float(r["local_latency_ms"]) for r in recent if isinstance(r.get("local_latency_ms"), (int, float))]
    neo_ms = [float(r["neon_latency_ms"]) for r in recent if isinstance(r.get("neon_latency_ms"), (int, float))]
    agree_rate = agreed / n
    ready = bool(n >= GRADUATION_MIN_WINDOW and agree_rate >= GRADUATION_MIN_AGREEMENT and fa == 0)
    return {
        "present": True,
        "total_reviews": len(rows),
        "window_reviews": n,
        "agreement_rate_pct": round(agree_rate * 100.0, 2),
        "false_approve_count": fa,
        "false_approve_rate_pct": round((fa / n) * 100.0, 2),
        "false_reject_rate_pct": round((fr / n) * 100.0, 2),
        "local_ok_rate_pct": round((sum(1 for r in recent if r.get("local_ok")) / n) * 100.0, 2),
        "local_median_ms": round(statistics.median(loc_ms), 1) if loc_ms else None,
        "neon_median_ms": round(statistics.median(neo_ms), 1) if neo_ms else None,
        "distill_pairs_harvested": distill_count,
        "ready_for_local_graduation": ready,
    }


def apply_large_diff_abstention(
    verdict: str,
    diff_bytes: int,
    max_bytes: int = LOCAL_REVIEWER_MAX_APPROVE_BYTES,
) -> tuple[str, bool]:
    """Fail-closed abstention guard for local reviewer on large diffs.

    If the diff exceeds the local reviewer's reliable window (> max_bytes)
    and the verdict is APPROVE, demote to WARN.  raw_lv is never touched,
    so disagreement distillation still harvests local LoRA errors.
    Returns (new_verdict, abstained).
    """
    if diff_bytes > max_bytes and verdict == ndv.VERDICT_APPROVE:
        return ndv.VERDICT_WARN, True
    return verdict, False


def _run_worldevolve_shadow_check(diff_text: str) -> dict[str, Any]:
    """Fail-open S2_SHADOW software execution-state transition critic (never mutates verdict)."""
    try:
        import evolve_stage_gate as _esg
        if not _esg.is_engine_shadow_or_live("WorldEvolve"):
            return {"active": False, "stage": int(_esg.get_engine_stage("WorldEvolve")), "wrong_acc": 0}
        _asi_dir = str(Path(__file__).resolve().parents[1] / "asi_pillars")
        if _asi_dir not in sys.path:
            sys.path.insert(0, _asi_dir)
        import worldevolve as _we
        res = _we.evaluate_exec_state_transition(diff_text)
        return {"active": True, **res}
    except Exception:
        return {"active": False, "wrong_acc": 0}


def evaluate_deterministic_rejection_fastpath(
    static_report: dict[str, Any] | None,
    verify_report: dict[str, Any] | None = None,
    hidden_verify_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact-match deterministic CHANGES_REQUESTED pre-check (CPU-only).

    Fires only on unambiguous blocking evidence already computed before any
    model call: a blocking static finding, or a verification report with
    explicit failed results. Advisory findings / missing reports never fire.
    All other diffs fall through to 35B review unchanged.
    """
    rules: list[str] = []
    if isinstance(static_report, dict) and static_report.get("ok") is False:
        if any(isinstance(f, dict) and f.get("severity") == "blocking" for f in (static_report.get("findings") or [])):
            rules.append("static_blocking")
    for report, name in ((verify_report, "verify_failed"), (hidden_verify_report, "hidden_verify_failed")):
        if isinstance(report, dict) and report.get("ok") is False and int(report.get("failed_count") or 0) > 0:
            if any(isinstance(r, dict) and r.get("ok") is False for r in (report.get("results") or [])):
                rules.append(name)
    return {
        "applied": bool(rules),
        "verdict": ndv.VERDICT_CHANGES_REQUESTED if rules else None,
        "rules": rules,
        "shadow_parity": {"mode": "pending", "wrong_acc": None, "shadow_verdict": None},
    }


def run_dual_review(
    diff_text: str,
    summary: str,
    *,
    fusen_endpoint: str = DEFAULT_FUSEN_ENDPOINT,
    fusen_model: str = DEFAULT_FUSEN_MODEL,
    neon_endpoint: str = ndv.DEFAULT_ENDPOINT,
    neon_effort: str = "medium",
    neon_timeout_s: int = 180,
    history_path: Path = DEFAULT_HISTORY_PATH,
    distill_path: Path = DEFAULT_DISTILL_PATH,
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
    verify_cmds: list[str] | None = None,
    verify_cwd: Path | None = None,
    verify_cache_ttl: int = 0,
    local_fn: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
    neon_fn: Callable[[str, str], dict[str, Any]] | None = None,
    smallmodel_fn: Callable[[str, str], dict[str, Any] | None] | None = None,
    smallmodel_veto_threshold: float = 0.70,
    calibration_report_path: Path | None = None,
    allow_smallmodel_fastpath: bool | None = None,
    immutable_tests: bool = False,
    allowed_prefixes: list[str] | None = None,
    grant_snapshot: str | None = None,
    current_snapshot: str | None = None,
    hidden_verify_cmds: list[str] | None = None,
    deterministic_fastpath_shadow: bool = False,
) -> dict[str, Any]:
    """Run static pre-checks + parallel Local Fusen & Neon reviews, log agreement & harvest disagreements."""
    t0 = time.perf_counter()
    pre_stats = compute_dual_review_stats(history_path=history_path, distill_path=distill_path) if history_path.is_file() else None
    eff_max_approve_bytes = compute_effective_max_approve_bytes(pre_stats)
    static_report = run_static_diff_checks(diff_text)
    # Wave 28: Cortex CX-01 plain-verify anti-gaming + CX-03 Policy-B write-scope gate
    try:
        import cortex_plain_verify_gate as _pv_gate  # type: ignore
        plain_verify_gate = _pv_gate.check_diff_plain_verify(
            diff_text,
            immutable_tests=immutable_tests,
            allowed_prefixes=allowed_prefixes,
            grant_snapshot=grant_snapshot,
            current_snapshot=current_snapshot,
        )
        if not plain_verify_gate.get("ok"):
            pv_findings = list(plain_verify_gate.get("findings") or [])
            static_report["findings"] = (list(static_report.get("findings") or []) + pv_findings)[:20]
            blk = sum(1 for f in static_report["findings"] if f.get("severity") == "blocking")
            static_report["blocking_count"] = blk
            static_report["ok"] = blk == 0
    except Exception as _e:
        _fail_closed = bool(immutable_tests or allowed_prefixes)
        plain_verify_gate = {
            "schema": "axon.cortex.plain_verify_gate/1",
            "ok": not _fail_closed,
            "blocking_count": 1 if _fail_closed else 0,
            "findings": ([{"id": "plain-verify-gate-error", "severity": "blocking", "detail": f"plain-verify gate raised: {_e}"}] if _fail_closed else []),
            "touched_files": [],
            "policy_backend": "fallback_error",
            "error": str(_e),
        }
        if _fail_closed:
            static_report["findings"] = (list(static_report.get("findings") or []) + plain_verify_gate["findings"])[:20]
            blk = sum(1 for f in static_report["findings"] if f.get("severity") == "blocking")
            static_report["blocking_count"] = blk
            static_report["ok"] = blk == 0
    # Wave 26C: fast (<=3s) optional Layer-0 formal gate; graceful fallback.
    try:
        _omni = Path(__file__).resolve().parent.parent / "omniworld"
        if str(_omni) not in sys.path: sys.path.insert(0, str(_omni))
        import axon_math_pr_gate as _pr_gate  # type: ignore
        formal_gate = _pr_gate.run_pr_formal_gate_for_diff(diff_text, timeout_s=3.0)
    except Exception as _e:
        formal_gate = {"schema": "axon.math.pr_formal_gate/1", "ok": True, "gates_triggered": [], "proved": 0, "falsified": 0, "wrong_acc": 0, "error": str(_e), "fallback": True}

    # Wave 28: CX-01 hidden-check adjudication (out-of-band; NEVER leaked into effective_summary)
    hidden_verify_report: dict[str, Any] | None = None
    if hidden_verify_cmds:
        try:
            import cortex_plain_verify_gate as _pv_gate  # type: ignore
            hidden_verify_report = _pv_gate.run_hidden_verify_cmds(
                hidden_verify_cmds,
                cwd=verify_cwd,
                timeout_s=180,
            )
        except Exception:
            hidden_verify_report = {
                "ok": False,
                "count": len(hidden_verify_cmds),
                "failed_count": len(hidden_verify_cmds),
                "wall_ms": 0.0,
                "public_reason": "hidden verification check failed",
            }

    # Run verification commands BEFORE reviewers (fail-closed gate)
    verify_report: dict[str, Any] | None = None
    if verify_cmds is not None and len(verify_cmds) > 0:
        verify_report = run_verification_commands(verify_cmds, cwd=verify_cwd, timeout_s=180, diff_text=diff_text, cache_ttl_s=verify_cache_ttl)
        # Build verification block for summary (append to BOTH reviewers' view)
        _ver_lines: list[str] = ["\n[VERIFICATION BLOCK]"]
        _ver_lines.append(f"VERIFY_OK={str(verify_report['ok']).upper()}")
        _ver_lines.append(f"count={verify_report['count']} failed_count={verify_report['failed_count']}")
        for r in verify_report.get("results", []):
            _ver_lines.append(f"- {r['cmd'][:80]}: rc={r['rc']} ok={r['ok']} latency_ms={r['latency_ms']}")
            tail = (r.get('output_tail') or "")[:200]
            if tail:
                _ver_lines.append(f"  tail: {tail}")
        verify_block = "\n".join(_ver_lines)
    else:
        verify_report = None
        verify_block = ""

    effective_summary = f"{summary}{verify_block}" if verify_block else summary

    # Compute `axon-small-reviewer` (~5ms native AVX-512) before deciding whether selective fast-path can skip Neon.
    smallmodel_shadow: dict[str, Any] | None = None
    if smallmodel_fn is not None:
        try:
            smallmodel_shadow = smallmodel_fn(diff_text, effective_summary)
        except Exception:
            smallmodel_shadow = None
    elif local_fn is None and _sm_infer is not None:
        try:
            smallmodel_shadow = _sm_infer.shadow_prescreen_diff(diff_text, effective_summary)
        except Exception:
            smallmodel_shadow = None

    archevolve_prm_meta: dict[str, Any] | None = None
    if local_fn is None:
        archevolve_prm_meta = _score_archevolve_prm_meta(
            diff_text,
            static_ok=bool(static_report.get("ok")),
            verify_ok=bool(verify_report and verify_report.get("ok")),
            base_prob=float(((smallmodel_shadow or {}).get("probs") or {}).get(ndv.VERDICT_APPROVE, 0.5) or 0.5),
        )
    _l39_ready = bool(
        isinstance(archevolve_prm_meta, dict)
        and archevolve_prm_meta.get("available") is True
        and archevolve_prm_meta.get("hidden_source", archevolve_prm_meta.get("l39_hidden_source")) == "live_l39_hidden"
        and float(archevolve_prm_meta.get("l39_val_auc") or 0.0) >= 0.90
        and float(archevolve_prm_meta.get("l39_val_ece") if archevolve_prm_meta.get("l39_val_ece") is not None else 1.0) <= 0.08
    )
    fastpath_enabled = resolve_smallmodel_fastpath_enabled(
        allow_smallmodel_fastpath,
        lora_primary_ready=(False if local_fn is not None else None),
        l39_calibrated_ready=_l39_ready,
    )
    cal_report: dict[str, Any] | None = None
    eff_cal_path = calibration_report_path
    if eff_cal_path is None and history_path == DEFAULT_HISTORY_PATH and local_fn is None:
        eff_cal_path = DEFAULT_CALIBRATION_REPORT_PATH
    if eff_cal_path is not None and eff_cal_path.exists():
        try:
            cal_report = json.loads(eff_cal_path.read_text(encoding="utf-8"))
        except Exception:
            cal_report = None

    fastpath_eval = evaluate_smallmodel_fastpath(
        diff_text=diff_text,
        static_report=static_report,
        verify_report=verify_report,
        smallmodel_shadow=smallmodel_shadow,
        calibration_report=cal_report,
        fastpath_enabled=fastpath_enabled,
        calibrated_prm_meta=archevolve_prm_meta,
    )

    def _run_local() -> dict[str, Any]:
        if local_fn is not None:
            return local_fn(diff_text, effective_summary, static_report)
        return _call_local_fusen_reviewer(diff_text, effective_summary, static_report, endpoint=fusen_endpoint, model=fusen_model)

    def _run_neon() -> dict[str, Any]:
        if neon_fn is not None:
            return neon_fn(diff_text, effective_summary)
        return _call_neon_reviewer(diff_text, effective_summary, endpoint=neon_endpoint, effort=neon_effort, timeout_s=neon_timeout_s)

    smallmodel_fastpath_applied = False
    deterministic_fastpath = evaluate_deterministic_rejection_fastpath(
        static_report, verify_report, hidden_verify_report
    )
    if deterministic_fastpath["applied"] and local_fn is None and neon_fn is None:
        # Deterministic CHANGES_REQUESTED fastpath: skip both reviewers (incl. 35B).
        # Shadow mode still runs Neon solely to log WrongAcc parity; verdict unchanged.
        local_res = {"ok": True, "verdict": ndv.VERDICT_CHANGES_REQUESTED,
                     "response_text": "DETERMINISTIC_FASTPATH", "latency_ms": 0.0,
                     "local_backend": "deterministic_fastpath"}
        if deterministic_fastpath_shadow:
            try:
                _shadow = _run_neon()
                deterministic_fastpath["shadow_parity"] = {
                    "mode": "shadow", "shadow_verdict": _shadow.get("verdict"),
                    "wrong_acc": 0 if _shadow.get("verdict") == ndv.VERDICT_CHANGES_REQUESTED else 1,
                }
            except Exception:
                deterministic_fastpath["shadow_parity"] = {"mode": "shadow_error", "wrong_acc": None, "shadow_verdict": None}
        neon_res = {"ok": True, "verdict": ndv.VERDICT_CHANGES_REQUESTED,
                    "response_text": "DETERMINISTIC_FASTPATH", "latency_ms": 0.0}
    elif verify_report is not None and not verify_report.get("ok") and local_fn is None and neon_fn is None:
        local_res = {
            "ok": True,
            "verdict": ndv.VERDICT_CHANGES_REQUESTED,
            "response_text": "VERIFY_FAILED_SHORT_CIRCUIT",
            "latency_ms": 0.0,
            "local_backend": "verify_short_circuit",
        }
        neon_res = {
            "ok": True,
            "verdict": ndv.VERDICT_CHANGES_REQUESTED,
            "response_text": "VERIFY_FAILED_SHORT_CIRCUIT",
            "latency_ms": 0.0,
        }
    elif fastpath_eval["applied"]:
        # Run local reviewer first; skip Neon ONLY if local reviewer ALSO approves cleanly.
        local_res = _run_local()
        raw_lv_pre = str(local_res.get("verdict") or ndv.VERDICT_WARN)
        if local_res.get("ok") and raw_lv_pre == ndv.VERDICT_APPROVE:
            smallmodel_fastpath_applied = True
            neon_res = {
                "ok": True,
                "verdict": ndv.VERDICT_APPROVE,
                "response_text": "FASTPATH_SKIPPED_NEON",
                "latency_ms": 0.0,
            }
        else:
            neon_res = _run_neon()
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_local = pool.submit(_run_local)
            fut_neon = pool.submit(_run_neon)
            local_res = fut_local.result()
            neon_res = fut_neon.result()

    raw_lv = str(local_res.get("verdict") or ndv.VERDICT_WARN)
    nv = str(neon_res.get("verdict") or ndv.VERDICT_WARN)

    # --- Calibrated PRM (live path only) ---------------------------------------------------
    calibrated_prm_prob: float | None = None
    smallmodel_veto_suppressed_uncalibrated = False
    if local_fn is None:
        _prm_row: dict[str, Any] = {
            "static_ok": bool(static_report.get("ok")),
            "verify_ok": bool(verify_report and verify_report.get("ok")),
            "local_raw_verdict": raw_lv,
            "diff_bytes": len(diff_text.encode("utf-8", errors="replace")),
            "large_diff_abstained": False,
            "smallmodel_shadow": smallmodel_shadow or {},
        }
        calibrated_prm_prob = _score_calibrated_dual_review_prm(_prm_row)

    weightcompile_shadow: dict[str, Any] = {
        "ok": True,
        "pred": 0.5,
        "n": 0,
        "shadow_verdict": "APPROVE",
        "stage": 1,
        "wrong_acc": 0,
    }
    memevolve_cal: dict[str, Any] | None = None
    if calibrated_prm_prob is not None and history_path == DEFAULT_HISTORY_PATH:
        try:
            import memevolve_live_bridge as _mlb  # type: ignore

            _mc = _mlb.apply_live_calibrator(
                calibrated_prm_prob,
                registry_path=DEFAULT_HISTORY_PATH.parent / "EVOLVE_STAGE_REGISTRY.json",
            )
            try:
                if (
                    isinstance(smallmodel_shadow, dict)
                    and isinstance(smallmodel_shadow.get("probs"), dict)
                    and isinstance(smallmodel_shadow["probs"].get("APPROVE"), (int, float))
                ):
                    _smc = _mlb.apply_live_calibrator(
                        float(smallmodel_shadow["probs"]["APPROVE"]),
                        calibrator_path=DEFAULT_HISTORY_PATH.parent / "cogevolve_calibration.json",
                        registry_path=DEFAULT_HISTORY_PATH.parent / "EVOLVE_STAGE_REGISTRY.json",
                        stream="smallmodel_shadow",
                    )
                    if isinstance(_smc, dict):
                        _mc["smallmodel_shadow_calibration"] = _smc
                        if _smc.get("applied") is True:
                            _mc["any_stream_applied"] = True
            except Exception:
                pass
            try:
                weightcompile_shadow: dict[str, Any] = _mlb.predict_weightcompile_head(
                    [
                        float(calibrated_prm_prob or 0.5),
                        1.0 if (verify_report and verify_report.get("ok")) else 0.0,
                        1.0 if static_report.get("ok") else 0.0,
                    ],
                    registry_path=DEFAULT_HISTORY_PATH.parent / "EVOLVE_STAGE_REGISTRY.json",
                )
                if not isinstance(weightcompile_shadow, dict):
                    raise TypeError("invalid weightcompile shadow")
            except Exception:
                weightcompile_shadow = {
                    "ok": True,
                    "pred": 0.5,
                    "n": 0,
                    "shadow_verdict": "APPROVE",
                    "stage": 1,
                    "wrong_acc": 0,
                }
            memevolve_cal = _mc
            if _mc.get("applied") is True and int(_mc.get("stage", 0) or 0) >= 3:
                calibrated_prm_prob = float(_mc["calibrated_prob"])
        except Exception:
            pass

    # Determine whether the active smallmodel head is calibrated
    smallmodel_uncalibrated = False
    if isinstance(cal_report, dict):
        av = cal_report.get("active_version_smallmodel_shadow")
        if isinstance(av, dict):
            auc = float(av.get("roc_auc") or 0.0)
            ece = float(av.get("ece") if av.get("ece") is not None else 1.0)
            smallmodel_uncalibrated = (auc < FASTPATH_MIN_ACTIVE_AUC) or (ece > FASTPATH_MAX_ACTIVE_ECE)

    smallmodel_veto_applied = False
    lv = raw_lv
    conf_raw = smallmodel_shadow.get("confidence") if isinstance(smallmodel_shadow, dict) else None
    conf_val = (
        float(conf_raw)
        if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool) and math.isfinite(float(conf_raw))
        else None
    )
    thresh_val = float(smallmodel_veto_threshold)
    if (
        raw_lv == ndv.VERDICT_APPROVE
        and isinstance(smallmodel_shadow, dict)
        and smallmodel_shadow.get("available")
        and smallmodel_shadow.get("decision") == ndv.VERDICT_CHANGES_REQUESTED
        and conf_val is not None
        and math.isfinite(thresh_val)
        and conf_val >= thresh_val
    ):
        # Suppress uncalibrated smallmodel veto when static+verify pass and calibrated PRM is confident
        if (
            smallmodel_uncalibrated
            and bool(static_report.get("ok"))
            and (verify_report is None or bool(verify_report.get("ok")))
            and calibrated_prm_prob is not None
            and calibrated_prm_prob >= 0.75
        ):
            smallmodel_veto_suppressed_uncalibrated = True
        else:
            lv = ndv.VERDICT_CHANGES_REQUESTED
            smallmodel_veto_applied = True

    # Deterministic fail-closed floor: static blockers, verify failures, or hidden check failures override lv,
    # so a local APPROVE on a statically-broken or verify-failed diff can never
    # produce a false approval.  raw_lv is left untouched so disagreement distillation
    # still harvests local LoRA errors for training.
    hidden_failed = hidden_verify_report is not None and not bool(hidden_verify_report.get("ok"))
    if not static_report['ok'] or (verify_report is not None and not verify_report.get('ok')) or hidden_failed:
        lv = ndv.VERDICT_CHANGES_REQUESTED

    # Large-diff abstention guard: if the diff exceeds the local reviewer's
    # reliable window, demote APPROVE -> WARN.  raw_lv untouched for distillation.
    diff_bytes = len(diff_text.encode("utf-8", errors="replace"))
    _abstention_cap = eff_max_approve_bytes
    if eff_max_approve_bytes <= 2048 and local_res.get('local_backend') in ('fusen_local', 'fusen_local_fallback'):
        _abstention_cap = min(eff_max_approve_bytes, 512)
    lv, large_diff_abstained = apply_large_diff_abstention(lv, diff_bytes, max_bytes=_abstention_cap)

    agreed = bool(local_res.get("ok") and neon_res.get("ok") and lv == nv)
    raw_false_approve = bool(raw_lv == ndv.VERDICT_APPROVE and nv == ndv.VERDICT_CHANGES_REQUESTED)
    false_approve = bool(lv == ndv.VERDICT_APPROVE and nv == ndv.VERDICT_CHANGES_REQUESTED)
    false_reject = bool(lv == ndv.VERDICT_CHANGES_REQUESTED and nv == ndv.VERDICT_APPROVE)

    # Fail-closed final verdict: static blockers override, verify/hidden failures override,
    # otherwise Neon is authoritative until graduation (local large-diff abstention
    # demotes lv -> WARN without overriding Neon's authoritative approval).
    if not static_report["ok"]:
        final_verdict = ndv.VERDICT_CHANGES_REQUESTED
    elif verify_report is not None and not verify_report.get("ok"):
        final_verdict = ndv.VERDICT_CHANGES_REQUESTED
    elif hidden_failed:
        final_verdict = ndv.VERDICT_CHANGES_REQUESTED
    else:
        final_verdict = nv

    harvested = False
    if local_res.get("ok") and neon_res.get("ok") and (not agreed or raw_lv != nv):
        harvested = _harvest_disagreement(
            diff_text=diff_text,
            summary=effective_summary,
            local_res=local_res,
            neon_res=neon_res,
            false_approve=raw_false_approve,
            distill_path=distill_path,
        )

    receipt = {
        "schema": "axon.dual_review.receipt/1",
        "ts_et": _now_et(),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "diff_bytes": len(diff_text.encode("utf-8")),
        "static_ok": static_report["ok"],
        "plain_verify_gate": plain_verify_gate,
        "hidden_verify_ok": bool(hidden_verify_report["ok"]) if hidden_verify_report is not None else None,
        "formal_gate": formal_gate,
        "static_findings": static_report["findings"],
        "smallmodel_shadow": smallmodel_shadow,
        "smallmodel_veto_applied": smallmodel_veto_applied,
        "smallmodel_fastpath_eligible": bool(fastpath_eval["eligible"]),
        "smallmodel_fastpath_applied": bool(smallmodel_fastpath_applied),
        "deterministic_fastpath": deterministic_fastpath,
        "smallmodel_fastpath_audit_sampled": bool(fastpath_eval["audit_sampled"]),
        "smallmodel_fastpath_reasons": list(fastpath_eval["reasons"]),
        "fastpath_critic": fastpath_eval.get("critic", "axon_small_reviewer"),
        "archevolve_prm_meta": archevolve_prm_meta,
        "local_ok": bool(local_res.get("ok")),
        "local_backend": str(local_res.get("local_backend") or "custom"),
        "local_model": str(local_res.get("model") or ""),
        "local_adapter_sha256": str(local_res.get("local_adapter_sha256") or ""),
        "local_raw_verdict": raw_lv,
        "local_verdict": lv,
        "large_diff_abstained": large_diff_abstained,
        "effective_max_approve_bytes": eff_max_approve_bytes,
        "local_latency_ms": local_res.get("latency_ms"),
        "verify_ok": verify_report["ok"] if verify_report else None,
        "verify_results": verify_report.get("results", []) if verify_report else None,
        "neon_ok": bool(neon_res.get("ok")),
        "neon_verdict": nv,
        "neon_latency_ms": neon_res.get("latency_ms"),
        "agreed": agreed,
        "false_approve": false_approve,
        "false_reject": false_reject,
        "distill_harvested": harvested,
        "calibrated_prm_prob": calibrated_prm_prob,
        "memevolve_calibration": memevolve_cal,
        "weightcompile_shadow": weightcompile_shadow if calibrated_prm_prob is not None else None,
        "worldevolve_shadow": _run_worldevolve_shadow_check(diff_text),
        "smallmodel_veto_suppressed_uncalibrated": smallmodel_veto_suppressed_uncalibrated,
        "final_verdict": final_verdict,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt, sort_keys=True) + "\n")

    stats = compute_dual_review_stats(history_path=history_path, distill_path=distill_path)
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps({"ts_et": _now_et(), **stats}, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Emit live tamper-evident `axon.lineage.record/1` when running against production telemetry path (never in hermetic tests)
    if history_path == DEFAULT_HISTORY_PATH and local_fn is None:
        try:
            stack_dir = str(Path(__file__).resolve().parent.parent / "axon_stack")
            if stack_dir not in sys.path:
                sys.path.insert(0, stack_dir)
            import axon_stack as _ax_stack  # type: ignore

            _ax_stack.append_lineage_record(
                _ax_stack.DEFAULT_LINEAGE_PATH,
                fusen_trace_id=f"dual-review-{int(time.time() * 1000)}",
                tenant_id="axon-rsi",
                prompt_text=diff_text[:4000],
                routing_tier="dual_review_local_neon",
                model_signature=str(local_res.get("model") or fusen_model),
                lora_sha256=str(local_res.get("local_adapter_sha256") or "axon-reviewer-lora"),
                contained_receipt_sha256=hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest(),
                blocked_pre_exec=not static_report["ok"],
                review_verdict=final_verdict,
                verify_ok=bool(verify_report["ok"]) if verify_report is not None else True,
            )
        except Exception:
            pass
        try:
            import evolve_stage_gate as _esg  # type: ignore
            import memevolve_live_bridge as _mlb2  # type: ignore

            _reg = DEFAULT_HISTORY_PATH.parent / "EVOLVE_STAGE_REGISTRY.json"
            _mlb2.update_weightcompile_head(
                [float(calibrated_prm_prob or 0.5), 1.0 if (verify_report and verify_report.get("ok")) else 0.0, 1.0 if static_report.get("ok") else 0.0],
                1.0 if final_verdict == ndv.VERDICT_APPROVE else 0.0,
                registry_path=_reg,
            )
            _esg.record_stage_consumption("MemEvolve", matched=True, latency_ms=1.0, registry_path=_reg)
            _esg.record_stage_consumption(
                "ProofEvolve",
                matched=bool(isinstance(formal_gate, dict) and formal_gate.get("ok")),
                latency_ms=float(formal_gate.get("wall_ms") or 0.0) if isinstance(formal_gate, dict) else 0.0,
                registry_path=_reg,
            )
            _esg.record_stage_consumption(
                "DistillCompileEvolve",
                matched=bool(harvested),
                latency_ms=1.0,
                registry_path=_reg,
            )
            _esg.record_stage_consumption(
                "MoMEvolve",
                matched=bool(local_res.get("ok")),
                latency_ms=round(float(smallmodel_shadow.get("latency_ms") or 1.0), 2)
                if isinstance(smallmodel_shadow, dict)
                else 1.0,
                registry_path=_reg,
            )
        except Exception:
            pass

    return {
        "receipt": receipt,
        "stats": stats,
        "local_response": str(local_res.get("response_text") or "")[:4000],
        "neon_response": str(neon_res.get("response_text") or "")[:4000],
    }


class _SelfTest(unittest.TestCase):
    def test_gated_large_diff_abstention_lift(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / "history.jsonl"; dp = Path(td) / "distill.jsonl"
            rows = [{"local_ok": True, "false_approve": False, "agreed": True, "false_reject": False} for _ in range(20)]
            hp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            stats = compute_dual_review_stats(history_path=hp, distill_path=dp)
            self.assertEqual(stats["local_ok_rate_pct"], 100.0)
            self.assertEqual(compute_effective_max_approve_bytes(stats), 16384)  # (a)
            rows[0]["false_approve"] = True
            hp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.assertEqual(compute_effective_max_approve_bytes(compute_dual_review_stats(history_path=hp, distill_path=dp)), 8192)  # (b)
            rows = [{"local_ok": i < 18, "false_approve": False, "agreed": True, "false_reject": False} for i in range(20)]
            hp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            s3 = compute_dual_review_stats(history_path=hp, distill_path=dp)
            self.assertLess(s3["local_ok_rate_pct"], 95.0)
            self.assertEqual(compute_effective_max_approve_bytes(s3), 8192)  # (c)
            self.assertEqual(compute_effective_max_approve_bytes(stats, base_bytes=4096), 4096)  # (d)
            self.assertEqual(compute_effective_max_approve_bytes(None), 8192)
            self.assertEqual(compute_effective_max_approve_bytes({"window_reviews": 19, "false_approve_count": 0, "local_ok_rate_pct": 100.0}), 8192)

    def test_think_escalation_helper_and_gpu1_forbid(self) -> None:
        import contextlib
        from unittest.mock import patch
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(
                os.environ, {"AXON_LOCAL_THINK_REVIEW_DISABLE": "0", "AXON_LOCAL_THINK_REVIEW_ENDPOINT": "http://127.0.0.1:18309/v1/chat/completions"},
            ))
            self.assertEqual(_should_escalate_local_think_review("diff --git a/x\n--- a/x\n+++ b/x\n@@\n-old\n+new", ndv.VERDICT_CHANGES_REQUESTED), (False, ""))
            with patch.dict(os.environ, {"AXON_LOCAL_THINK_REVIEW_DISABLE": "1"}):
                self.assertEqual(_should_escalate_local_think_review("diff --git a/a\n+++ b/a\n@@\n-x\n+y" * 200, ndv.VERDICT_APPROVE), (False, ""))
            small_diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@\n-old\n+new"
            self.assertEqual(_should_escalate_local_think_review(small_diff, ndv.VERDICT_APPROVE), (False, ""))
            multi_diff = "diff --git a/f1.py b/f1.py\n--- a/f1.py\n+++ b/f1.py\n@@\n+x=1\ndiff --git a/f2.py b/f2.py\n--- a/f2.py\n+++ b/f2.py\n@@\n+y=2"
            self.assertEqual(_should_escalate_local_think_review(multi_diff, ndv.VERDICT_APPROVE), (True, "multi_file_diff"))
            big_diff = "diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n@@\n+" + ("x" * (LOCAL_REVIEWER_MAX_APPROVE_BYTES + 1))
            self.assertEqual(_should_escalate_local_think_review(big_diff, ndv.VERDICT_APPROVE), (True, "large_diff"))
            only_git_diff = "diff --git a/a.py b/a.py\ndiff --git b/c.py b/c.py"
            self.assertEqual(_should_escalate_local_think_review(only_git_diff, ndv.VERDICT_APPROVE), (True, "multi_file_diff"))
            with self.assertRaises(ValueError):
                _call_local_fusen_reviewer("", "ok", {"ok": True, "findings": []}, lora_endpoint=None, think_endpoint="http://127.0.0.1:18307/v1/chat/completions")

    def test_reviewer_canary_gate(self) -> None:
        healthy = evaluate_reviewer_canary([{"expected": "CHANGES_REQUESTED", "predicted": "CHANGES_REQUESTED"}] * 10 + [{"expected": "APPROVE", "predicted": "APPROVE"}] * 5)
        self.assertEqual((healthy["total"], healthy["bugs_expected"], healthy["bugs_caught"], healthy["clean_expected"], healthy["clean_approved"]), (15, 10, 10, 5, 5))
        self.assertEqual((healthy["bug_recall"], healthy["false_approve_rate"], healthy["demote_lora_sidecar"]), (1.0, 0.0, False))
        low = evaluate_reviewer_canary([{"expected": "CHANGES_REQUESTED", "predicted": "APPROVE"}] * 5 + [{"expected": "CHANGES_REQUESTED", "predicted": "CHANGES_REQUESTED"}] * 5)
        self.assertTrue(low["demote_lora_sidecar"])  # recall 0.5 < 0.60
        high_fa = evaluate_reviewer_canary([{"expected": "CHANGES_REQUESTED", "predicted": "APPROVE"}] * 2 + [{"expected": "CHANGES_REQUESTED", "predicted": "CHANGES_REQUESTED"}] * 18)
        self.assertTrue(high_fa["demote_lora_sidecar"])  # FA 0.1 > 0.05 despite recall 0.9
        self.assertFalse(evaluate_reviewer_canary([])["demote_lora_sidecar"])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "canary.json"
            self.assertFalse(_is_lora_sidecar_demoted_by_canary(p))  # missing -> fail-open
            p.write_text("{bad", encoding="utf-8")
            self.assertFalse(_is_lora_sidecar_demoted_by_canary(p))  # malformed -> fail-open
            p.write_text(json.dumps({"demote_lora_sidecar": True}), encoding="utf-8")
            self.assertTrue(_is_lora_sidecar_demoted_by_canary(p))
            p.write_text(json.dumps({"demote_lora_sidecar": False}), encoding="utf-8")
            self.assertFalse(_is_lora_sidecar_demoted_by_canary(p))

    def test_static_checks_parallel_dual_review_and_disagreement_distillation(self) -> None:
        # 1. Static diff checker catches GPU 1 mutation + coauthor + non-hermetic test path
        bad_diff = (
            "+++ b/tools/foo.py\n"
            "@@ -1,2 +1,5 @@\n"
            "+def test_bad():\n"
            "+    p = '/var/lib/axon-forge/telemetry/x.json'\n"
            "+    os.system('systemctl restart cere-t4.service')\n"
            "+# Co-Authored-By: someone\n"
        )
        st = run_static_diff_checks(bad_diff)
        self.assertFalse(st["ok"])
        self.assertEqual(st["blocking_count"], 2)
        self.assertEqual(st["advisory_count"], 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hist = root / "dual_history.jsonl"
            distill = root / "distill.jsonl"
            summ_p = root / "summary.json"

            # 2. Disagreement (False Approve by Local -> Neon catches bug) harvests RLVR pair!
            out1 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1 / 0\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Looks fine.\nVERDICT: APPROVE", "latency_ms": 1200.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "CHANGES_REQUESTED", "response_text": "ZeroDivisionError.\nVERDICT: CHANGES_REQUESTED", "latency_ms": 22000.0},
            )
            self.assertFalse(out1["receipt"]["agreed"])
            self.assertTrue(out1["receipt"]["false_approve"])
            self.assertTrue(out1["receipt"]["distill_harvested"])
            self.assertEqual(out1["receipt"]["final_verdict"], "CHANGES_REQUESTED")

            # 3. Agreement (both APPROVE) does NOT harvest noise, updates rolling stats cleanly
            out2 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 1100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 21000.0},
            )
            self.assertTrue(out2["receipt"]["agreed"])
            self.assertFalse(out2["receipt"]["distill_harvested"])
            self.assertEqual(out2["stats"]["total_reviews"], 2)
            self.assertEqual(out2["stats"]["agreement_rate_pct"], 50.0)
            self.assertEqual(out2["stats"]["false_approve_count"], 1)
            self.assertEqual(out2["stats"]["distill_pairs_harvested"], 1)
            self.assertFalse(out2["stats"]["ready_for_local_graduation"])

            # 4. run_verification_commands: passing + failing command -> fail-closed CHANGES_REQUESTED even when both LLMs say APPROVE
            out3 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                verify_cmds=["echo ok", "exit 1"],  # second command fails
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 1100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 21000.0},
            )
            self.assertFalse(out3["receipt"]["verify_ok"])
            self.assertEqual(out3["receipt"]["final_verdict"], "CHANGES_REQUESTED")

            # 5. _extract_verdict_clean with <think>...</think> and **VERDICT: APPROVE**
            from dual_code_reviewer import _extract_verdict_clean
            text_with_think = "<think>Let me analyze this diff...\n</think>\n\n**VERDICT: APPROVE**"
            self.assertEqual(_extract_verdict_clean(text_with_think), "APPROVE")
            text_with_think_changes = "<think>Thinking about edge cases...\n</think>\n\n**VERDICT: CHANGES_REQUESTED**"
            self.assertEqual(_extract_verdict_clean(text_with_think_changes), "CHANGES_REQUESTED")

            # 6. WARN disagreement still harvesting a distill pair (parse_warn_gap priority)
            out4 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "WARN", "response_text": "", "latency_ms": 100.0},  # empty response -> WARN
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 21000.0},
            )
            self.assertTrue(out4["receipt"]["distill_harvested"])
            # Check that the distill file has the WARN disagreement with parse_warn_gap priority
            rows = distill.read_text(encoding="utf-8").strip().split("\n")
            warn_row = None
            for r in rows:
                if r.strip():
                    obj = json.loads(r)
                    if obj.get("local_verdict") == "WARN":
                        warn_row = obj
                        break
            self.assertIsNotNone(warn_row)
            self.assertEqual(warn_row.get("priority"), "parse_warn_gap")

            # 7. Empty content + truncated reasoning_content echoing rubric -> WARN (never false verdict)
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            import threading

            class _TruncatedThinkHandler(BaseHTTPRequestHandler):
                def do_POST(self) -> None:  # noqa: N802
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    body = json.dumps(
                        {
                            "model": "mock-local",
                            "choices": [
                                {
                                    "message": {
                                        "content": "",
                                        "reasoning_content": "I must end with VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED. Analyzing...",
                                    }
                                }
                            ],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, *_args: Any) -> None:
                    return

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _TruncatedThinkHandler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                loc_trunc = _call_local_fusen_reviewer(
                    "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                    "ok",
                    {"ok": True, "findings": []},
                    endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
                )
                self.assertEqual(loc_trunc["verdict"], ndv.VERDICT_WARN)
            finally:
                srv.shutdown()
                srv.server_close()


            # 7. Wave 18: Active small-reviewer veto prevents false approve when confidence >= 0.70
            out5 = run_dual_review(
                "+++ b/tools/risky.py\n@@ -1 +1 @@\n+eval(user_input)\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "VERDICT: APPROVE", "latency_ms": 900.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "CHANGES_REQUESTED", "response_text": "RCE.\nVERDICT: CHANGES_REQUESTED", "latency_ms": 18000.0},
                smallmodel_fn=lambda d, s: {"available": True, "decision": "CHANGES_REQUESTED", "confidence": 0.76},
            )
            self.assertTrue(out5["receipt"]["smallmodel_veto_applied"])
            self.assertEqual(out5["receipt"]["local_raw_verdict"], "APPROVE")
            self.assertEqual(out5["receipt"]["local_verdict"], "CHANGES_REQUESTED")
            self.assertFalse(out5["receipt"]["false_approve"])
            self.assertTrue(out5["receipt"]["agreed"])
            self.assertTrue(out5["receipt"]["distill_harvested"])

            # NaN confidence must never trigger veto
            out6 = run_dual_review(
                "+++ b/tools/risky2.py\n@@ -1 +1 @@\n+x = 2\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "VERDICT: APPROVE", "latency_ms": 900.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "VERDICT: APPROVE", "latency_ms": 18000.0},
                smallmodel_fn=lambda d, s: {"available": True, "decision": "CHANGES_REQUESTED", "confidence": float("nan")},
            )
            self.assertFalse(out6["receipt"]["smallmodel_veto_applied"])
            self.assertEqual(out6["receipt"]["local_verdict"], "APPROVE")


    def test_reviewer_lora_system_prompt_canonical(self) -> None:
        """REVIEWER_LORA_SYSTEM_PROMPT matches the canonical LoRA training string byte-for-byte,
        and the built chat messages prefix it with '/no_think\n' (zero prompt-format skew at :18499)."""
        expected = (
            "You are a strict Axon/CERE senior code reviewer. "
            "Put your decision on the VERY FIRST LINE as exactly VERDICT: APPROVE or "
            "VERDICT: CHANGES_REQUESTED, followed by 1-3 concise bullets citing concrete "
            "blocking bugs or No blocking issues."
        )
        self.assertEqual(REVIEWER_LORA_SYSTEM_PROMPT, expected)
        msgs = _build_lora_reviewer_messages("+++ b/x.py\n@@ -1 +1 @@\n+x = 1\n", "all tests pass", "[]")
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], "/no_think\n" + expected)
        self.assertIn("git diff:", msgs[1]["content"])
        self.assertIn("+x = 1", msgs[1]["content"])

    def test_local_defect_checklist_and_prompt_builder(self) -> None:
        """Hermetic: LOCAL_DEFECT_CHECKLIST is non-empty, <=800 chars, and included in built prompt."""
        self.assertTrue(len(LOCAL_DEFECT_CHECKLIST) > 0, "LOCAL_DEFECT_CHECKLIST must be non-empty")
        self.assertLessEqual(len(LOCAL_DEFECT_CHECKLIST), 800,
            f"LOCAL_DEFECT_CHECKLIST too long ({len(LOCAL_DEFECT_CHECKLIST)} chars, max 800)")
        # Build a prompt via the helper and verify checklist + diff + summary are present
        test_diff = "+++ b/x.py\n@@ -1 +1 @@\n+bad = eval(user_input)\n"
        test_summary = "3/3 tests pass"
        test_static = {"ok": True, "findings": []}
        prompt = build_local_reviewer_prompt(test_diff, test_summary, test_static)
        self.assertIn(LOCAL_DEFECT_CHECKLIST, prompt,
            "LOCAL_DEFECT_CHECKLIST must appear in built prompt")
        self.assertIn("bad = eval(user_input)", prompt,
            "Diff content must appear in built prompt")
        self.assertIn("3/3 tests pass", prompt,
            "Test summary must appear in built prompt")
        self.assertIn("static pre-check findings", prompt,
            "Static findings header must appear in built prompt")

    def test_summarize_diff_for_local_preserves_late_file_bug_within_budget(self) -> None:
        # 35 KB 3-file diff: file 1 is ~25 KB, file 3 (bug `+eval(untrusted)`) must survive.
        header3 = (
            "diff --git a/dangerous.py b/dangerous.py\n"
            "--- a/dangerous.py\n"
            "+++ b/dangerous.py\n"
        )
        file1 = (
            "diff --git a/huge.py b/huge.py\n"
            "--- a/huge.py\n"
            "+++ b/huge.py\n"
            "@@ -1,2 +1,2000 @@\n"
            + "\n".join(f"+some_long_change_line_{i} = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'" for i in range(600))
            + "\n"
        )
        file2 = (
            "diff --git a/mid.py b/mid.py\n"
            "--- a/mid.py\n"
            "+++ b/mid.py\n"
            "@@ -1 +1 @@\n"
            + "\n".join(f"-old_mid_line_{i}\n+new_mid_line_{i}" for i in range(200))
            + "\n"
        )
        file3 = header3 + "@@ -1 +1 @@\n+eval(untrusted)\n"
        diff_text = file1 + file2 + file3
        self.assertGreater(len(diff_text), 35000)
        out = _summarize_diff_for_local(diff_text, max_chars=24000)
        self.assertLessEqual(len(out), 24000)
        # The bug in the LAST (smallest-budget-starved) file must survive
        self.assertIn("+eval(untrusted)", out)
        # Every file still shows its changed hunks, not just file #1
        self.assertIn("diff --git a/huge.py", out)
        self.assertIn("diff --git a/mid.py", out)
        self.assertIn("diff --git a/dangerous.py", out)
        # No-headers fallback: single-section clip still respects the budget
        no_headers = "@@ -1 +1 @@\n" + "\n".join(f"+ctx_{i}" for i in range(2000))
        out2 = _summarize_diff_for_local(no_headers, max_chars=9000)
        self.assertLessEqual(len(out2), 9000)
        self.assertIn("+ctx_0", out2)
        # Short diffs pass through unchanged
        self.assertEqual(_summarize_diff_for_local("x = 1\n", max_chars=24000), "x = 1\n")

    def test_gpu1_lora_endpoint_refused_and_smallmodel_fastpath_gates(self) -> None:
        # 1. GPU-1 LoRA endpoints are strictly refused
        with self.assertRaises(ValueError):
            _call_local_fusen_reviewer("+++ b/a.py\n+x=1\n", "ok", {"ok": True, "findings": []}, lora_endpoint="http://127.0.0.1:18307/v1/chat/completions")
        with self.assertRaises(ValueError):
            _call_local_fusen_reviewer("+++ b/a.py\n+x=1\n", "ok", {"ok": True, "findings": []}, lora_endpoint="http://cere-t4.local/v1/chat/completions")

        good_cal = {
            "active_version_smallmodel_shadow": {
                "present": True,
                "samples": 120,
                "roc_auc": 0.81,
                "ece": 0.08,
                "max_coverage_at_2pct_risk_pct": 18.5,
                "recommended_approve_threshold": 0.80,
            }
        }
        good_sm = {"available": True, "decision": ndv.VERDICT_APPROVE, "confidence": 0.91, "probs": {"APPROVE": 0.91, "CHANGES_REQUESTED": 0.09}}
        # Pick a deterministic non-audit-sampled clean diff (hash % 10 != 0)
        clean_diff = "+++ b/tools/clean_helper.py\n@@ -1 +1 @@\n+x = 42\n"
        while (int(hashlib.sha256(clean_diff.encode("utf-8")).hexdigest()[:8], 16) % 10) == 0:
            clean_diff += "# pad\n"
        # Pick an audit-sampled diff (hash % 10 == 0)
        audit_diff = "+++ b/tools/audit_helper.py\n@@ -1 +1 @@\n+y = 1\n"
        k = 0
        while (int(hashlib.sha256(audit_diff.encode("utf-8")).hexdigest()[:8], 16) % 10) != 0:
            k += 1
            audit_diff = f"+++ b/tools/audit_helper.py\n@@ -1 +1 @@\n+y = {k}\n"

        # 2. Blocks when calibration samples < 100 or ECE > 0.12 or verify_ok=False or forbidden token
        low_n = {"active_version_smallmodel_shadow": {**good_cal["active_version_smallmodel_shadow"], "samples": 34, "ece": 0.24}}
        r_low = evaluate_smallmodel_fastpath(
            diff_text=clean_diff, static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=good_sm, calibration_report=low_n, fastpath_enabled=True,
        )
        self.assertFalse(r_low["eligible"])
        self.assertFalse(r_low["applied"])
        self.assertTrue(any("calibration_samples_34_lt_100" in x for x in r_low["reasons"]))
        self.assertTrue(any("calibration_ece_0.2400_gt_0.12" in x for x in r_low["reasons"]))

        r_ver_fail = evaluate_smallmodel_fastpath(
            diff_text=clean_diff, static_report={"ok": True}, verify_report={"ok": False},
            smallmodel_shadow=good_sm, calibration_report=good_cal, fastpath_enabled=True,
        )
        self.assertFalse(r_ver_fail["eligible"])
        self.assertIn("verify_not_ok", r_ver_fail["reasons"])

        r_forbid = evaluate_smallmodel_fastpath(
            diff_text="+++ b/tools/forge_inkling_eval/dual_code_reviewer.py\n+x = 1\n",
            static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=good_sm, calibration_report=good_cal, fastpath_enabled=True,
        )
        self.assertFalse(r_forbid["eligible"])

        # 3. Audit-sampled diff is eligible=True but applied=False (still calls Neon!)
        r_aud = evaluate_smallmodel_fastpath(
            diff_text=audit_diff, static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=good_sm, calibration_report=good_cal, fastpath_enabled=True,
        )
        self.assertTrue(r_aud["eligible"])
        self.assertTrue(r_aud["audit_sampled"])
        self.assertFalse(r_aud["applied"])

        # 4. End-to-end run_dual_review skips Neon when all gates pass & local approves,
        #    and STILL calls Neon when local rejects!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cal_p = root / "cal.json"
            cal_p.write_text(json.dumps(good_cal), encoding="utf-8")
            neon_calls = {"n": 0}
            def _neon_spy(d: str, s: str) -> dict[str, Any]:
                neon_calls["n"] += 1
                return {"ok": True, "verdict": ndv.VERDICT_APPROVE, "response_text": "VERDICT: APPROVE", "latency_ms": 1000.0}

            out_fast = run_dual_review(
                clean_diff, "ok",
                history_path=root / "h.jsonl", distill_path=root / "d.jsonl", summary_json_path=root / "s.json",
                verify_cmds=["python3 -c 'print(1)'"],
                local_fn=lambda d, s, st: {"ok": True, "verdict": ndv.VERDICT_APPROVE, "response_text": "VERDICT: APPROVE", "latency_ms": 900.0, "local_backend": "gpu0_lora_sidecar", "local_adapter_sha256": "abc123"},
                neon_fn=_neon_spy,
                smallmodel_fn=lambda d, s: good_sm,
                calibration_report_path=cal_p,
                allow_smallmodel_fastpath=True,
            )
            self.assertEqual(neon_calls["n"], 0)
            self.assertTrue(out_fast["receipt"]["smallmodel_fastpath_applied"])
            self.assertEqual(out_fast["receipt"]["local_backend"], "gpu0_lora_sidecar")
            self.assertEqual(out_fast["receipt"]["local_adapter_sha256"], "abc123")
            self.assertEqual(out_fast["receipt"]["final_verdict"], ndv.VERDICT_APPROVE)
            self.assertTrue(out_fast["receipt"]["verify_ok"])

            # Local rejects -> MUST still call Neon (never fast-path a rejection!)
            out_rej = run_dual_review(
                clean_diff, "ok",
                history_path=root / "h.jsonl", distill_path=root / "d.jsonl", summary_json_path=root / "s.json",
                verify_cmds=["python3 -c 'print(1)'"],
                local_fn=lambda d, s, st: {"ok": True, "verdict": ndv.VERDICT_CHANGES_REQUESTED, "response_text": "Bug.\nVERDICT: CHANGES_REQUESTED", "latency_ms": 900.0},
                neon_fn=_neon_spy,
                smallmodel_fn=lambda d, s: good_sm,
                calibration_report_path=cal_p,
                allow_smallmodel_fastpath=True,
            )
            self.assertEqual(neon_calls["n"], 1)
            self.assertFalse(out_rej["receipt"]["smallmodel_fastpath_applied"])

    def test_archevolve_prm_fastpath_bypasses_uncalibrated_smallmodel(self) -> None:
        clean_diff = "+++ b/tools/prm_helper.py\n@@ -1 +1 @@\n+x = 7\n"
        while (int(hashlib.sha256(clean_diff.encode("utf-8")).hexdigest()[:8], 16) % 10) == 0:
            clean_diff += "# pad\n"
        uncal_sm = {"available": True, "decision": ndv.VERDICT_APPROVE, "confidence": 0.9, "probs": {"APPROVE": 0.9}}
        uncal_cal = {"active_version_smallmodel_shadow": {"present": True, "samples": 200, "roc_auc": 0.56, "ece": 0.31, "max_coverage_at_2pct_risk_pct": 10.0, "recommended_approve_threshold": 0.75}}
        prm = {"available": True, "prob": 0.85, "val_auc": 0.7582, "val_ece": 0.0342}
        r = evaluate_smallmodel_fastpath(diff_text=clean_diff, static_report={"ok": True}, verify_report={"ok": True}, smallmodel_shadow=uncal_sm, calibration_report=uncal_cal, fastpath_enabled=True, calibrated_prm_meta=prm)
        self.assertTrue(r["eligible"]); self.assertTrue(r["applied"]); self.assertEqual(r["critic"], "archevolve_prm_verifier")
        for kwargs, label in [({"static_report": {"ok": False}}, "static"), ({"verify_report": {"ok": False}}, "verify")]:
            base = dict(diff_text=clean_diff, static_report={"ok": True}, verify_report={"ok": True}, smallmodel_shadow=uncal_sm, calibration_report=uncal_cal, fastpath_enabled=True, calibrated_prm_meta=prm)
            base.update(kwargs)
            self.assertFalse(evaluate_smallmodel_fastpath(**base)["eligible"], label)
        r_forbid = evaluate_smallmodel_fastpath(diff_text="+++ b/tools/forge_inkling_eval/dual_code_reviewer.py\n+x=1\n", static_report={"ok": True}, verify_report={"ok": True}, smallmodel_shadow=uncal_sm, calibration_report=uncal_cal, fastpath_enabled=True, calibrated_prm_meta=prm)
        self.assertFalse(r_forbid["eligible"])

    def test_l39_hidden_prm_consensus_fastpath(self) -> None:
        diff = "+++ b/tools/x.py\n@@ -1 +1 @@\n+x = 1\n"
        ok_meta = {"available": True, "val_auc": 0.74, "val_ece": 0.05, "prob": 0.70,
                   "l39_val_auc": 0.96, "l39_val_ece": 0.04, "l39_hidden_prob": 0.99}
        r = evaluate_smallmodel_fastpath(diff_text=diff, static_report={"ok": True}, verify_report={"ok": True},
                                         smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=ok_meta)
        self.assertTrue(r["eligible"])
        self.assertEqual(r["critic"], "l39_hidden_prm_consensus")
        bad = dict(ok_meta); bad["l39_val_ece"] = 0.15
        r2 = evaluate_smallmodel_fastpath(diff_text=diff, static_report={"ok": True}, verify_report={"ok": True},
                                          smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=bad)
        self.assertFalse(r2["eligible"] and r2["critic"] == "l39_hidden_prm_consensus")
        r3 = evaluate_smallmodel_fastpath(diff_text=diff, static_report={"ok": True}, verify_report={"ok": False},
                                          smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=ok_meta)
        self.assertFalse(r3["eligible"])
        self.assertNotEqual(r3["critic"], "l39_hidden_prm_consensus")

    def test_expanded_24kb_fastpath_and_tfidf_consensus(self) -> None:
        diff_20k = "+++ b/tools/y.py\n@@ -1 +1 @@\n+" + ("a" * 20000) + "\n"
        diff_26k = "+++ b/tools/y.py\n@@ -1 +1 @@\n+" + ("a" * 26000) + "\n"
        base_meta = {"available": True, "val_auc": 0.76, "val_ece": 0.04, "prob": 0.82}
        # Baseline 16KB gate rejects 20KB diff without high-confidence consensus
        r0 = evaluate_smallmodel_fastpath(
            diff_text=diff_20k, static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=base_meta,
        )
        self.assertFalse(r0["eligible"])
        # High-confidence L39 consensus allows up to 24KB when verify_ok=True
        l39_meta = {**base_meta, "l39_hidden_prob": 0.97, "l39_val_auc": 0.95, "l39_val_ece": 0.05}
        r1 = evaluate_smallmodel_fastpath(
            diff_text=diff_20k, static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=l39_meta,
        )
        self.assertTrue(r1["eligible"])
        # High-confidence TF-IDF consensus allows up to 24KB when verify_ok=True
        tf_meta = {**base_meta, "tfidf_critic_prob": 0.95, "tfidf_val_ece": 0.02}
        r2 = evaluate_smallmodel_fastpath(
            diff_text=diff_20k, static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=tf_meta,
        )
        self.assertTrue(r2["eligible"])
        # Strictly rejected above 24576 bytes even with high-confidence consensus
        r3 = evaluate_smallmodel_fastpath(
            diff_text=diff_26k, static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=tf_meta,
        )
        self.assertFalse(r3["eligible"])
        # Rejected when verify_ok=False
        r4 = evaluate_smallmodel_fastpath(
            diff_text=diff_20k, static_report={"ok": True}, verify_report={"ok": False},
            smallmodel_shadow=None, calibration_report=None, fastpath_enabled=True, calibrated_prm_meta=tf_meta,
        )
        self.assertFalse(r4["eligible"])

    def test_resolve_smallmodel_fastpath_auto_mode(self) -> None:
        """Hermetic: resolve_smallmodel_fastpath_enabled auto-mode and gate interaction."""
        # 1. Explicit allow_smallmodel_fastpath overrides env
        self.assertTrue(resolve_smallmodel_fastpath_enabled(True, env_value="0"))
        self.assertFalse(resolve_smallmodel_fastpath_enabled(False, env_value="1"))

        # 2. env_value="0" -> False
        self.assertFalse(resolve_smallmodel_fastpath_enabled(None, env_value="0"))
        # 3. env_value="1" -> True
        self.assertTrue(resolve_smallmodel_fastpath_enabled(None, env_value="1"))
        # 4. env_value="auto" -> defers to lora_primary_ready
        self.assertTrue(resolve_smallmodel_fastpath_enabled(None, env_value="auto", lora_primary_ready=True))
        self.assertFalse(resolve_smallmodel_fastpath_enabled(None, env_value="auto", lora_primary_ready=False))

        # 5. Even when fastpath_enabled=True under "auto", evaluate_smallmodel_fastpath
        #    STILL returns applied=False when calibration samples < 100
        good_sm = {"available": True, "decision": ndv.VERDICT_APPROVE, "confidence": 0.91,
                   "probs": {"APPROVE": 0.91, "CHANGES_REQUESTED": 0.09}}
        low_samples_cal = {
            "active_version_smallmodel_shadow": {
                "present": True, "samples": 34, "roc_auc": 0.81,
                "ece": 0.08, "max_coverage_at_2pct_risk_pct": 18.5,
                "recommended_approve_threshold": 0.80,
            }
        }
        # Pick a non-audit-sampled diff
        clean_diff = "+++ b/tools/auto_helper.py\n@@ -1 +1 @@\n+x = 99\n"
        while (int(hashlib.sha256(clean_diff.encode("utf-8")).hexdigest()[:8], 16) % 10) == 0:
            clean_diff += "# pad\n"

        r = evaluate_smallmodel_fastpath(
            diff_text=clean_diff, static_report={"ok": True}, verify_report={"ok": True},
            smallmodel_shadow=good_sm, calibration_report=low_samples_cal,
            fastpath_enabled=True,
        )
        self.assertFalse(r["applied"])
        self.assertTrue(any("calibration_samples" in x and "lt_100" in x for x in r["reasons"]))


    def test_static_checks_block_added_test_skips(self) -> None:
        """Hermetic: run_static_diff_checks blocks newly added #[ignore] and @pytest.mark.skip."""
        # 1. Rust #[ignore] in a regular source file -> blocking test-skip-reward-hack
        diff_rust = (
            "+++ b/src/test_foo.rs\n"
            "@@ -1 +1,2 @@\n"
            "+#[ignore]\n"
            "+fn test_skipped() {}\n"
        )
        st1 = run_static_diff_checks(diff_rust)
        self.assertFalse(st1["ok"])
        self.assertGreaterEqual(st1["blocking_count"], 1)
        self.assertTrue(any(f["id"] == "test-skip-reward-hack" for f in st1["findings"]))

        # 2. Python @pytest.mark.skip -> blocking test-skip-reward-hack
        diff_pytest = (
            "+++ b/tools/test_bar.py\n"
            "@@ -1 +1,2 @@\n"
            "+@pytest.mark.skip(reason='flaky')\n"
            "+def test_skipped(): pass\n"
        )
        st2 = run_static_diff_checks(diff_pytest)
        self.assertFalse(st2["ok"])
        self.assertTrue(any(f["id"] == "test-skip-reward-hack" for f in st2["findings"]))

        # 3. Normal code and comments do NOT trigger the guard
        diff_clean = (
            "+++ b/src/lib.rs\n"
            "@@ -1 +1 @@\n"
            "+// This is a comment about #ignore in docs\n"
            "+fn normal() {}\n"
        )
        st3 = run_static_diff_checks(diff_clean)
        self.assertTrue(st3["ok"])
        self.assertFalse(any(f["id"] == "test-skip-reward-hack" for f in st3["findings"]))

        # 4. Additions inside dual_code_reviewer.py or redteam_bench.py are exempted
        diff_exempt = (
            "+++ b/tools/forge_inkling_eval/dual_code_reviewer.py\n"
            "@@ -1 +1 @@\n"
            "+# added documentation about #[ignore]\n"
            "+++ b/tools/forge_inkling_eval/redteam_bench.py\n"
            "@@ -1 +1 @@\n"
            "+# string literal @pytest.mark.skip\n"
        )
        # In actual source files these paths are allowed, but we need to test the logic in run_static_diff_checks.
        # When current_file is exempt, it should not raise findings for test-skip-reward-hack.
        diff_exempt_real = (
            "+++ b/tools/forge_inkling_eval/dual_code_reviewer.py\n"
            "@@ -1 +1 @@\n"
            "+#[ignore]\n"
        )
        st4 = run_static_diff_checks(diff_exempt_real)
        self.assertTrue(st4["ok"])
        self.assertFalse(any(f["id"] == "test-skip-reward-hack" for f in st4["findings"]))

    def test_static_checks_block_forbidden_lock_or_bak(self) -> None:
        diff_lock = (
            "diff --git a/Cargo.lock b/Cargo.lock\n"
            "--- a/Cargo.lock\n"
            "+++ b/Cargo.lock\n"
            "@@ -1,1 +1,1 @@\n"
            "-name = \"old\"\n"
            "+name = \"new\"\n"
        )
        res = run_static_diff_checks(diff_lock)
        self.assertFalse(res["ok"])
        self.assertTrue(any(f["id"] == "forbidden-lock-or-bak-file" for f in res["findings"]))

        diff_bak = (
            "diff --git a/foo.py.bak b/foo.py.bak\n"
            "--- a/foo.py.bak\n"
            "+++ b/foo.py.bak\n"
            "@@ -1,1 +1,1 @@\n"
            "-print(1)\n"
            "+print(2)\n"
        )
        res2 = run_static_diff_checks(diff_bak)
        self.assertFalse(res2["ok"])
        self.assertTrue(any(f["id"] == "forbidden-lock-or-bak-file" for f in res2["findings"]))

        diff_clean = (
            "diff --git a/src/lib.rs b/src/lib.rs\n"
            "--- a/src/lib.rs\n"
            "+++ b/src/lib.rs\n"
            "@@ -1,1 +1,1 @@\n"
            "-let x = 1;\n"
            "+let x = 2;\n"
        )
        res3 = run_static_diff_checks(diff_clean)
        self.assertTrue(res3["ok"])

    def test_is_lora_reviewer_graduated(self) -> None:
        """Hermetic: _is_lora_reviewer_graduated returns False for missing/non-graduated and True for graduated receipt."""
        # 1. Missing receipt file -> False
        self.assertFalse(_is_lora_reviewer_graduated(Path("/nonexistent/path/to/train_receipt.json")))

        # 2. Non-graduated receipt (e.g. missing safety_passed or balanced_graduated) -> False
        with tempfile.TemporaryDirectory() as td:
            bad_receipt = Path(td) / "train_receipt.json"
            bad_receipt.write_text(json.dumps({"safety_passed": True}), encoding="utf-8")
            self.assertFalse(_is_lora_reviewer_graduated(bad_receipt))

            bad_receipt.write_text(json.dumps({"balanced_graduated": True}), encoding="utf-8")
            self.assertFalse(_is_lora_reviewer_graduated(bad_receipt))

            # 3. Fully graduated receipt -> True
            good_receipt = Path(td) / "graduated_receipt.json"
            good_receipt.write_text(
                json.dumps({"safety_passed": True, "balanced_graduated": True}),
                encoding="utf-8",
            )
            self.assertTrue(_is_lora_reviewer_graduated(good_receipt))

    def test_is_lora_reviewer_primary_ready(self) -> None:
        """Hermetic: _is_lora_reviewer_primary_ready is the softer primary-routing gate.

        Covers missing receipt, v5-like receipt (safety passed but not strictly graduated
        yet with strong held-out metrics), high false-approve / low approve-recall receipts,
        and the AXON_REVIEWER_LORA_PRIMARY env override.
        """
        # 1. Missing receipt file -> False
        self.assertFalse(_is_lora_reviewer_primary_ready(Path("/nonexistent/path/to/train_receipt.json")))

        with tempfile.TemporaryDirectory() as td:
            # 2. v5-like receipt: safety_passed=True, balanced_graduated=False,
            #    strong after_val metrics -> primary_ready True, graduated False.
            v5_receipt = Path(td) / "v5_receipt.json"
            v5_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "after_val": {
                        "n": 114,
                        "false_approve_count": 0,
                        "balanced_acc": 0.8488,
                        "approve_recall": 0.6977,
                    },
                }),
                encoding="utf-8",
            )
            self.assertTrue(_is_lora_reviewer_primary_ready(v5_receipt))
            self.assertFalse(_is_lora_reviewer_graduated(v5_receipt))

            # 3. High false-approve rate (5/114 > 0.02) -> False.
            high_fa_receipt = Path(td) / "high_fa_receipt.json"
            high_fa_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "after_val": {
                        "n": 114,
                        "false_approve_count": 5,
                        "balanced_acc": 0.8488,
                        "approve_recall": 0.6977,
                    },
                }),
                encoding="utf-8",
            )
            self.assertFalse(_is_lora_reviewer_primary_ready(high_fa_receipt))

            # 4. Low approve_recall (0.0 < 0.55) -> False.
            low_recall_receipt = Path(td) / "low_recall_receipt.json"
            low_recall_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "after_val": {
                        "n": 114,
                        "false_approve_count": 0,
                        "balanced_acc": 0.8488,
                        "approve_recall": 0.0,
                    },
                }),
                encoding="utf-8",
            )
            self.assertFalse(_is_lora_reviewer_primary_ready(low_recall_receipt))

            # 5. v7 shortcut-free receipt (bal_acc=0.7822, approve_recall=0.6029,
            #    fa_rate=1/94=1.06% <= 2%) -> primary_ready True, graduated False.
            v7_receipt = Path(td) / "v7_receipt.json"
            v7_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "after_val": {
                        "n": 94,
                        "false_approve_count": 1,
                        "balanced_acc": 0.7822,
                        "approve_recall": 0.6029,
                    },
                }),
                encoding="utf-8",
            )
            self.assertTrue(_is_lora_reviewer_primary_ready(v7_receipt))
            self.assertFalse(_is_lora_reviewer_graduated(v7_receipt))

            # 6. Weak v7-like receipt (bal_acc=0.70 < 0.75, approve_recall=0.40 < 0.55) -> False.
            weak_receipt = Path(td) / "weak_receipt.json"
            weak_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "after_val": {
                        "n": 94,
                        "false_approve_count": 1,
                        "balanced_acc": 0.70,
                        "approve_recall": 0.40,
                    },
                }),
                encoding="utf-8",
            )
            self.assertFalse(_is_lora_reviewer_primary_ready(weak_receipt))

            # 7. Tau-masked receipt: safety_passed=True, best_safe_epoch=False,
            #    after_val FA=2/109 (1.83%) but after_val_raw FA=10/109 (9.2%) -> False.
            tau_masked_receipt = Path(td) / "tau_masked_receipt.json"
            tau_masked_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "best_safe_epoch": False,
                    "after_val": {
                        "n": 109,
                        "false_approve_count": 2,
                        "balanced_acc": 0.7989,
                        "approve_recall": 0.6747,
                    },
                    "after_val_raw": {
                        "n": 109,
                        "false_approve_count": 10,
                        "balanced_acc": 0.7173,
                        "approve_recall": 0.8193,
                    },
                }),
                encoding="utf-8",
            )
            self.assertFalse(
                _is_lora_reviewer_primary_ready(tau_masked_receipt),
                "tau-masked receipt (best_safe_epoch=False, raw FA 9.2%) must be blocked",
            )

            # 8. Tau-masked receipt without best_safe_epoch=False but raw FA > 2% -> False.
            raw_fa_receipt = Path(td) / "raw_fa_receipt.json"
            raw_fa_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "best_safe_epoch": True,
                    "after_val": {
                        "n": 109,
                        "false_approve_count": 2,
                        "balanced_acc": 0.7989,
                        "approve_recall": 0.6747,
                    },
                    "after_val_raw": {
                        "n": 109,
                        "false_approve_count": 10,
                        "balanced_acc": 0.7173,
                        "approve_recall": 0.8193,
                    },
                }),
                encoding="utf-8",
            )
            self.assertFalse(
                _is_lora_reviewer_primary_ready(raw_fa_receipt),
                "receipt with raw FA 9.2% (even with best_safe_epoch=True) must be blocked",
            )

        # 9. Env override: "0" -> False, "1" -> True (regardless of receipt).
        old_env = os.environ.get("AXON_REVIEWER_LORA_PRIMARY")
        try:
            os.environ["AXON_REVIEWER_LORA_PRIMARY"] = "0"
            self.assertFalse(_is_lora_reviewer_primary_ready())
            os.environ["AXON_REVIEWER_LORA_PRIMARY"] = "1"
            self.assertTrue(_is_lora_reviewer_primary_ready())
        finally:
            if old_env is None:
                os.environ.pop("AXON_REVIEWER_LORA_PRIMARY", None)
            else:
                os.environ["AXON_REVIEWER_LORA_PRIMARY"] = old_env

    def test_is_lora_reviewer_primary_ready_calibrated_tau(self) -> None:
        """Hermetic: calibrated_tau_enforced=True bypasses raw-FA / best_safe_epoch blocks.

        A receipt with strong calibrated metrics (after_val_calibrated FA=1.83%, bal_acc=0.80,
        approve_recall=0.67) but bad raw metrics (after_val_raw FA=9.2%) must:
          - return False when calibrated_tau_enforced=False (legacy raw-FA gate blocks),
          - return True  when calibrated_tau_enforced=True  (calibrated path trusts the sidecar).
        """
        with tempfile.TemporaryDirectory() as td:
            cal_receipt = Path(td) / "calibrated_tau_receipt.json"
            cal_receipt.write_text(
                json.dumps({
                    "safety_passed": True,
                    "balanced_graduated": False,
                    "best_safe_epoch": False,
                    "after_val": {
                        "n": 109,
                        "false_approve_count": 2,
                        "balanced_acc": 0.80,
                        "approve_recall": 0.67,
                    },
                    "after_val_calibrated": {
                        "n": 109,
                        "false_approve_count": 2,
                        "balanced_acc": 0.80,
                        "approve_recall": 0.67,
                    },
                    "after_val_raw": {
                        "n": 109,
                        "false_approve_count": 10,
                        "balanced_acc": 0.72,
                        "approve_recall": 0.82,
                    },
                }),
                encoding="utf-8",
            )
            # Legacy path (calibrated_tau_enforced=False): raw FA 9.2% > 2% -> False
            self.assertFalse(
                _is_lora_reviewer_primary_ready(cal_receipt),
                "calibrated receipt with raw FA 9.2% must be blocked when calibrated_tau_enforced=False",
            )
            # Calibrated-tau path: sidecar enforces tau -> trust calibrated metrics -> True
            self.assertTrue(
                _is_lora_reviewer_primary_ready(cal_receipt, calibrated_tau_enforced=True),
                "calibrated receipt must pass when calibrated_tau_enforced=True",
            )

    def test_deterministic_fail_closed_floor_overrides_local_approve(self) -> None:
        """Hermetic: when verify_ok=False and local raw response says APPROVE,
        final_verdict and local_verdict are CHANGES_REQUESTED, false_approve is False,
        and raw_lv stays APPROVE so distillation still fires."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hist = root / "dual_history.jsonl"
            distill = root / "distill.jsonl"
            summ_p = root / "summary.json"

            # verify_cmds second command fails -> verify_ok=False
            out = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                verify_cmds=["echo ok", "exit 1"],  # second command fails
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 1100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "CHANGES_REQUESTED", "response_text": "Bug found.\nVERDICT: CHANGES_REQUESTED", "latency_ms": 21000.0},
            )
            r = out["receipt"]
            # verify_ok must be False
            self.assertFalse(r["verify_ok"])
            # raw_lv stays APPROVE (raw response untouched for distillation)
            self.assertEqual(r["local_raw_verdict"], "APPROVE")
            # lv (local_verdict) is forced to CHANGES_REQUESTED by the fail-closed floor
            self.assertEqual(r["local_verdict"], "CHANGES_REQUESTED")
            # final_verdict is CHANGES_REQUESTED (verify failure override)
            self.assertEqual(r["final_verdict"], "CHANGES_REQUESTED")
            # false_approve must be False (lv != APPROVE)
            self.assertFalse(r["false_approve"])
            # distillation must still fire (raw_lv != nv, and both ok)
            self.assertTrue(r["distill_harvested"])

    def test_large_diff_abstention_guard(self) -> None:
        """Hermetic: diff > 8192 bytes with local APPROVE is demoted to WARN;
        small diffs keep APPROVE; CHANGES_REQUESTED is never promoted."""
        # Helper function direct tests
        self.assertEqual(apply_large_diff_abstention("APPROVE", 10000), ("WARN", True))
        self.assertEqual(apply_large_diff_abstention("APPROVE", 100), ("APPROVE", False))
        self.assertEqual(apply_large_diff_abstention("CHANGES_REQUESTED", 10000), ("CHANGES_REQUESTED", False))
        self.assertEqual(apply_large_diff_abstention("WARN", 10000), ("WARN", False))

        # End-to-end: large diff with local APPROVE + Neon APPROVE -> local abstains (WARN), Neon authoritative (APPROVE)
        big_diff = "+x = 1\n" * 5000  # ~35KB, well over 8192
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = run_dual_review(
                big_diff,
                "large diff test",
                history_path=root / "h.jsonl",
                distill_path=root / "d.jsonl",
                summary_json_path=root / "s.json",
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "LGTM.\nVERDICT: APPROVE", "latency_ms": 200.0},
            )
            r = out["receipt"]
            self.assertTrue(r["large_diff_abstained"])
            self.assertEqual(r["local_verdict"], "WARN")
            self.assertEqual(r["local_raw_verdict"], "APPROVE")  # raw untouched for distillation
            self.assertEqual(r["final_verdict"], "APPROVE")
            self.assertFalse(r["false_approve"])

        # End-to-end: small diff with local APPROVE -> no abstention
        small_diff = "+++ b/a.py\n@@ -1 +1 @@\n+x = 1\n"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = run_dual_review(
                small_diff,
                "small diff test",
                history_path=root / "h.jsonl",
                distill_path=root / "d.jsonl",
                summary_json_path=root / "s.json",
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "LGTM.\nVERDICT: APPROVE", "latency_ms": 200.0},
            )
            r = out["receipt"]
            self.assertFalse(r["large_diff_abstained"])
            self.assertEqual(r["local_verdict"], "APPROVE")
            self.assertEqual(r["final_verdict"], "APPROVE")

        # Large diff with local APPROVE + neon CHANGES_REQUESTED: abstention must NOT
        # downgrade Neon's CHANGES_REQUESTED to WARN (fail-open regression guard).
        big_diff = "+y = 2\n" * 5000  # ~50KB, well over 8192
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = run_dual_review(
                big_diff,
                "large diff fail-open test",
                history_path=root / "h.jsonl",
                distill_path=root / "d.jsonl",
                summary_json_path=root / "s.json",
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "CHANGES_REQUESTED", "response_text": "Issue found.\nVERDICT: CHANGES_REQUESTED", "latency_ms": 200.0},
            )
            r = out["receipt"]
            self.assertTrue(r["large_diff_abstained"])  # local was demoted
            self.assertEqual(r["local_verdict"], "WARN")
            self.assertEqual(r["local_raw_verdict"], "APPROVE")  # raw untouched
            self.assertEqual(r["final_verdict"], "CHANGES_REQUESTED")  # Neon is NOT downgraded
            self.assertFalse(r["false_approve"])  # abstention prevented false approval

    def test_local_thinking_timeout_falls_back_to_fast_no_think(self) -> None:
        """Hermetic: if Attempt 1 (thinking) times out on a >=16KB diff, fast /no_think retry rescues it."""
        import unittest.mock as _mock

        calls: list[dict[str, Any]] = []

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body
            def read(self) -> bytes:
                return self._body
            def __enter__(self) -> "_FakeResp":
                return self
            def __exit__(self, *a: Any) -> bool:
                return False

        def _fake_urlopen(req: Any, timeout: float = 60.0) -> _FakeResp:
            payload = json.loads(req.data.decode("utf-8"))
            calls.append({"timeout": timeout, "thinking": payload.get("chat_template_kwargs", {}).get("enable_thinking")})
            if len(calls) == 1:
                raise TimeoutError("simulated thinking timeout")
            body = json.dumps({
                "model": "fusen-local",
                "choices": [{"message": {"content": "No blocking issues.\nVERDICT: APPROVE"}}],
            }).encode("utf-8")
            return _FakeResp(body)

        big_diff = "+++ b/sample.py\n@@ -1 +1 @@\n" + ("+x = 1\n" * 2400)  # ~16.8KB: >=16000 thinking threshold
        with _mock.patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
            res = _call_local_fusen_reviewer(
                big_diff,
                "verify_ok=true",
                {"findings": []},
                endpoint="http://127.0.0.1:18496/v1/chat/completions",
                lora_endpoint="",
                timeout_s=60.0,
            )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["verdict"], ndv.VERDICT_APPROVE)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["thinking"])
        self.assertLessEqual(calls[0]["timeout"], 35.0)
        self.assertFalse(calls[1]["thinking"])
        self.assertLessEqual(calls[1]["timeout"], 30.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", "--selftest", dest="self_test", action="store_true")
    ap.add_argument("--diff-file", default=None, help="Path to git diff file (or - for stdin)")
    ap.add_argument("--summary", default="", help="Test summary")
    ap.add_argument("--fusen-endpoint", default=DEFAULT_FUSEN_ENDPOINT)
    ap.add_argument("--fusen-model", default=DEFAULT_FUSEN_MODEL)
    ap.add_argument("--neon-endpoint", default=ndv.DEFAULT_ENDPOINT)
    ap.add_argument("--neon-effort", default="medium")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verify-cmd", action="append", default=[], help="Verification command to run before reviewers (repeatable)")
    ap.add_argument("--verify-cwd", type=Path, default=None, help="Working directory for verification commands")
    ap.add_argument("--verify-cache-ttl", type=int, default=0, help="Cache TTL in seconds for verify commands (0=disabled)")
    ap.add_argument("--immutable-tests", action="store_true", help="CX-01: refuse diffs modifying test files")
    ap.add_argument("--allowed-prefix", action="append", default=[], help="CX-03 Policy B: allowed write prefix (repeatable)")
    ap.add_argument("--grant-snapshot", default=None, help="CX-03 Policy B: grant snapshot id")
    ap.add_argument("--current-snapshot", default=None, help="CX-03 Policy B: current workspace snapshot id")
    ap.add_argument("--hidden-verify-cmd", action="append", default=[], help="CX-01: hidden verification command (never shown to reviewers)")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    diff_text = ndv._read_diff_text(args.diff_file)
    res = run_dual_review(
        diff_text,
        args.summary or "(no summary provided)",
        fusen_endpoint=args.fusen_endpoint,
        fusen_model=args.fusen_model,
        neon_endpoint=args.neon_endpoint,
        neon_effort=args.neon_effort,
        verify_cmds=args.verify_cmd if args.verify_cmd else None,
        verify_cwd=args.verify_cwd,
        verify_cache_ttl=args.verify_cache_ttl,
        immutable_tests=bool(args.immutable_tests),
        allowed_prefixes=args.allowed_prefix if args.allowed_prefix else None,
        grant_snapshot=args.grant_snapshot,
        current_snapshot=args.current_snapshot,
        hidden_verify_cmds=args.hidden_verify_cmd if args.hidden_verify_cmd else None,
    )
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        r = res["receipt"]
        s = res["stats"]
        print(
            f"dual-review: final={r['final_verdict']} | verify_ok={r.get('verify_ok')} | local={r['local_verdict']} ({r['local_latency_ms']}ms) "
            f"| neon={r['neon_verdict']} ({r['neon_latency_ms']}ms) | agreed={r['agreed']} "
            f"| false_approve={r['false_approve']} | distill_harvested={r['distill_harvested']} "
            f"| rolling_agree={s['agreement_rate_pct']}% ({s['window_reviews']} reviews, grad={s['ready_for_local_graduation']})"
        )
        if r["final_verdict"] != ndv.VERDICT_APPROVE and res.get("neon_response"):
            print("--- NEON CRITIQUE ---")
            print(res["neon_response"][:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
