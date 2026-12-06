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
import re
import statistics
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_diff_verifier as ndv  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_FUSEN_ENDPOINT = "http://127.0.0.1:3456/v1/chat/completions"
DEFAULT_FUSEN_MODEL = "claude-fusen-local"
DEFAULT_HISTORY_PATH = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl")
DEFAULT_DISTILL_PATH = Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl")
DEFAULT_SUMMARY_JSON = Path("/var/lib/axon-forge/telemetry/dual_review_summary.json")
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


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _is_contaminated(*texts: str) -> bool:
    joined = " ".join(t.lower() for t in texts if t)
    return any(tok in joined for tok in HOLDOUT_FORBIDDEN)


def run_static_diff_checks(diff_text: str) -> dict[str, Any]:
    """Deterministic <5ms static pre-checks over added (`+`) diff lines."""
    findings: list[dict[str, str]] = []
    in_test_fn = False
    for raw in diff_text.splitlines():
        if raw.startswith("+++") or raw.startswith("---"):
            in_test_fn = False
            if ".micode/" in raw or ".claude/" in raw:
                findings.append({"id": "staged-agent-dir", "severity": "blocking", "detail": raw[:120]})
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
        is_quoted_fixture = stripped.startswith(('"', "'", 'r"', "r'")) or " in low" in stripped or " in added" in stripped
        if not is_quoted_fixture and re.search(r"systemctl\s+(restart|stop|reload|disable)\s+.*cere-t4", low):
            findings.append({"id": "gpu1-service-mutation", "severity": "blocking", "detail": stripped[:120]})
        if not is_quoted_fixture and re.match(r"^#?\s*co-authored-by:", low):
            findings.append({"id": "coauthor-trailer", "severity": "blocking", "detail": stripped[:120]})
        if in_test_fn and not is_quoted_fixture and "/var/lib/axon-forge/" in added and "NONEXISTENT" not in added and "default" not in low:
            findings.append({"id": "non-hermetic-test-path", "severity": "advisory", "detail": stripped[:120]})

    blocking = [f for f in findings if f["severity"] == "blocking"]
    return {
        "ok": len(blocking) == 0,
        "blocking_count": len(blocking),
        "advisory_count": len(findings) - len(blocking),
        "findings": findings[:20],
    }


def _call_local_fusen_reviewer(
    diff_text: str,
    summary: str,
    static_report: dict[str, Any],
    *,
    endpoint: str = DEFAULT_FUSEN_ENDPOINT,
    model: str = DEFAULT_FUSEN_MODEL,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    if "18307" in endpoint or "cere-t4" in endpoint.lower():
        raise ValueError(f"Refusing GPU 1 endpoint for local reviewer: {endpoint}")
    t0 = time.perf_counter()
    # Keep local review prompt safely within 32K Fusen context ceiling
    clipped_diff = diff_text[:28000]
    static_note = json.dumps(static_report.get("findings") or [])[:1200]
    user_content = (
        f"{REVIEW_RUBRIC}\n\n"
        f"static pre-check findings: {static_note}\n"
        f"test summary: {summary}\n\n"
        f"git diff:\n{clipped_diff}"
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": "You are a precise code reviewer. Always end with VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED."},
            {"role": "user", "content": user_content},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json", "Authorization": "Bearer any-key"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((doc.get("choices") or [{}])[0].get("message") or {})
        text = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        verdict = ndv.extract_verdict({"response": text})
        return {
            "ok": True,
            "verdict": verdict,
            "response_text": text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "model": doc.get("model") or model,
        }
    except Exception as exc:
        return {
            "ok": False,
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
    if not neon_txt or not local_txt:
        return False
    if _is_contaminated(diff_text, summary, neon_txt, local_txt):
        return False
    prompt = f"{REVIEW_RUBRIC}\n\ntest summary: {summary}\n\ngit diff:\n{diff_text[:24000]}"
    dedup = hashlib.sha256((prompt[:1000] + "\n" + neon_txt[:400] + "\n" + local_txt[:400]).encode("utf-8")).hexdigest()[:24]
    if dedup in _load_existing_distill_hashes(distill_path):
        return False
    distill_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema": "axon.dual_review.distill_rlvr/1",
        "ts_et": _now_et(),
        "dedup_sha256": dedup,
        "priority": "critical_false_approve" if false_approve else "false_reject",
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
        "local_median_ms": round(statistics.median(loc_ms), 1) if loc_ms else None,
        "neon_median_ms": round(statistics.median(neo_ms), 1) if neo_ms else None,
        "distill_pairs_harvested": distill_count,
        "ready_for_local_graduation": ready,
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
    local_fn: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
    neon_fn: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run static pre-checks + parallel Local Fusen & Neon reviews, log agreement & harvest disagreements."""
    t0 = time.perf_counter()
    static_report = run_static_diff_checks(diff_text)

    def _run_local() -> dict[str, Any]:
        if local_fn is not None:
            return local_fn(diff_text, summary, static_report)
        return _call_local_fusen_reviewer(diff_text, summary, static_report, endpoint=fusen_endpoint, model=fusen_model)

    def _run_neon() -> dict[str, Any]:
        if neon_fn is not None:
            return neon_fn(diff_text, summary)
        return _call_neon_reviewer(diff_text, summary, endpoint=neon_endpoint, effort=neon_effort, timeout_s=neon_timeout_s)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_local = pool.submit(_run_local)
        fut_neon = pool.submit(_run_neon)
        local_res = fut_local.result()
        neon_res = fut_neon.result()

    lv = str(local_res.get("verdict") or ndv.VERDICT_WARN)
    nv = str(neon_res.get("verdict") or ndv.VERDICT_WARN)
    agreed = bool(local_res.get("ok") and neon_res.get("ok") and lv == nv)
    false_approve = bool(lv == ndv.VERDICT_APPROVE and nv == ndv.VERDICT_CHANGES_REQUESTED)
    false_reject = bool(lv == ndv.VERDICT_CHANGES_REQUESTED and nv == ndv.VERDICT_APPROVE)

    # Fail-closed final verdict: static blockers override, otherwise Neon is authoritative until graduation
    if not static_report["ok"]:
        final_verdict = ndv.VERDICT_CHANGES_REQUESTED
    else:
        final_verdict = nv

    harvested = False
    if local_res.get("ok") and neon_res.get("ok") and not agreed:
        harvested = _harvest_disagreement(
            diff_text=diff_text,
            summary=summary,
            local_res=local_res,
            neon_res=neon_res,
            false_approve=false_approve,
            distill_path=distill_path,
        )

    receipt = {
        "schema": "axon.dual_review.receipt/1",
        "ts_et": _now_et(),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "diff_bytes": len(diff_text.encode("utf-8")),
        "static_ok": static_report["ok"],
        "static_findings": static_report["findings"],
        "local_ok": bool(local_res.get("ok")),
        "local_verdict": lv,
        "local_latency_ms": local_res.get("latency_ms"),
        "neon_ok": bool(neon_res.get("ok")),
        "neon_verdict": nv,
        "neon_latency_ms": neon_res.get("latency_ms"),
        "agreed": agreed,
        "false_approve": false_approve,
        "false_reject": false_reject,
        "distill_harvested": harvested,
        "final_verdict": final_verdict,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt, sort_keys=True) + "\n")

    stats = compute_dual_review_stats(history_path=history_path, distill_path=distill_path)
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps({"ts_et": _now_et(), **stats}, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "receipt": receipt,
        "stats": stats,
        "local_response": str(local_res.get("response_text") or "")[:1200],
        "neon_response": str(neon_res.get("response_text") or "")[:1200],
    }


class _SelfTest(unittest.TestCase):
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--diff-file", default=None, help="Path to git diff file (or - for stdin)")
    ap.add_argument("--summary", default="", help="Test summary")
    ap.add_argument("--fusen-endpoint", default=DEFAULT_FUSEN_ENDPOINT)
    ap.add_argument("--fusen-model", default=DEFAULT_FUSEN_MODEL)
    ap.add_argument("--neon-endpoint", default=ndv.DEFAULT_ENDPOINT)
    ap.add_argument("--neon-effort", default="medium")
    ap.add_argument("--json", action="store_true")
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
    )
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        r = res["receipt"]
        s = res["stats"]
        print(
            f"dual-review: final={r['final_verdict']} | local={r['local_verdict']} ({r['local_latency_ms']}ms) "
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
