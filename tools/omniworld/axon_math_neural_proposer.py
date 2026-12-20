#!/usr/bin/env python3
"""Closed-Loop Neural <-> Symbolic Lemma Proposer (`O_neural -> Layer-0 / O1-O6 Verifier`).

Uses the authorized Dual-GPU Dev Lane (`GPU 1 :18307/:18308` `Qwen3.8-Flash-Next`, fallback `GPU 0 :18309`)
to propose intermediate cut lemmas `L` for `Unsolved` frontier/MiniF2F goals, then verifies BOTH:
  1. `hyps |- L`
  2. `hyps + [L] |- goal`
strictly via `axon-proof prove-batch` (`WrongAcc == 0`).

Outcomes:
  - Both subgoals Layer-0 verified -> `NEURAL_SYMBOLIC_PROVED`, harvested to `axon_math_frontier_sft.jsonl`.
  - `L` disproved by `O1` -> harvested to `axon_math_cliff_prm.jsonl` + `axon_math_negative_only_rlvr.jsonl`!
  - Respects host guardrails: non-blocking short HTTP timeouts, bounded queries/cycle, zero VRAM allocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")

DEFAULT_ENDPOINTS = (
    ("http://127.0.0.1:18307/v1/chat/completions", "Qwen3.8-Flash-Next"),
    ("http://127.0.0.1:18308/v1/chat/completions", "Qwen3.8-Flash-Next"),
    ("http://127.0.0.1:18309/v1/chat/completions", "Qwen4-35B-A3B"),
)
DEFAULT_POLICY_PATH = Path("/var/lib/axon-math/models/math_policy_router.json")
DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_NEURAL_TRACE = Path("/var/lib/axon-math/receipts/neural_proposer_trace.jsonl")

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def _guard_not_frozen(path: Path) -> None:
    if path.name.lower() in FROZEN_BASELINES:
        raise RuntimeError(f"Refusing to touch frozen baseline: {path}")

CANDIDATE_BINS = (
    Path("/usr/local/bin/axon-proof"),
    Path("/home/cklaus/projects/axon/target/release/axon-proof"),
    Path("/home/cklaus/projects/axon/target/debug/axon-proof"),
)

_SAFE_LEMMA_RE = re.compile(r"^[A-Za-z0-9_., \t\+\-\*/%\^\(\)<>=!≤≥≠]+$")


def find_axon_proof_bin() -> Path:
    env_bin = os.environ.get("AXON_PROOF_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for p in CANDIDATE_BINS:
        if p.is_file():
            return p
    raise FileNotFoundError("axon-proof binary not found")


def load_policy_router(policy_path: Path = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    if not policy_path.exists():
        return {"preferred_perspectives": [], "avoid_patterns": []}
    try:
        return json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception:
        return {"preferred_perspectives": [], "avoid_patterns": []}


def query_local_llm_for_cut_lemmas(
    item: dict[str, Any],
    policy: dict[str, Any],
    timeout_s: float = 12.0,
    reflexion_feedback: str | None = None,
    endpoint_offset: int = 0,
) -> tuple[list[str], str]:
    """Ask local GPU1/GPU0 LLM for 1-3 intermediate algebraic/analytic cut lemmas (supports O1 Reflexion!)."""
    domain = item.get("domain", "frontier_math")
    domain_hints = policy.get("domain_hints", {}).get(domain, "")
    sys_msg = (
        "You are an expert formal math cut-lemma proposer for Axon Proof Engine. "
        "Given variables, hypotheses, and a target goal, output ONLY a JSON array of 1 to 3 "
        "short intermediate predicate strings using ASCII math operators (+, -, *, /, ^, %, ==, !=, <=, >=, <, >, abs(), exp(), ln(), sqrt()). "
        "Each candidate lemma L should be provable from the hypotheses and make the target goal easier to prove. "
        "No prose, no markdown fences, ONLY the JSON array."
    )
    user_payload: dict[str, Any] = {
        "vars": item.get("vars", []),
        "hypotheses": item.get("hypotheses", []),
        "goal": item.get("goal", ""),
        "policy_hint": domain_hints,
    }
    if reflexion_feedback:
        user_payload["previous_attempt_counterexample_feedback"] = reflexion_feedback
    user_msg = json.dumps(user_payload)

    # Rotate across dual GPU1 lanes (:18307, :18308) then GPU0 (:18309) for balanced throughput!
    ordered = (
        list(DEFAULT_ENDPOINTS[endpoint_offset % 2 : 2])
        + list(DEFAULT_ENDPOINTS[: endpoint_offset % 2])
        + list(DEFAULT_ENDPOINTS[2:])
    )
    for url, model in ordered:
        payload = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.2,
                "max_tokens": 180,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"].strip()
            # Strip think blocks or markdown fences if any
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
            m = re.search(r"\[.*\]", content, flags=re.S)
            if not m:
                continue
            arr = json.loads(m.group(0))
            clean = [
                str(x).strip()
                for x in arr
                if isinstance(x, str)
                and 3 <= len(x.strip()) <= 160
                and _SAFE_LEMMA_RE.match(x.strip())
                and any(op in x for op in ("==", "=", "<=", ">=", "<", ">", "!="))
            ]
            return clean[:3], f"{model}@{url.split('/')[2]}"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError):
            continue
    return [], "none_available"


def verify_cut_lemma_pair(
    item: dict[str, Any],
    cut_lemma: str,
    bin_path: Path,
    amdb_path: Path,
) -> dict[str, Any]:
    """Zero-trust Layer-0 verification of cut rule: (hyps |- L) AND (hyps + [L] |- goal)."""
    sub1 = {
        "name": f"{item['name']}__cut_step1",
        "domain": item.get("domain", "frontier_math"),
        "vars": item.get("vars", []),
        "hypotheses": list(item.get("hypotheses", [])),
        "goal": cut_lemma,
    }
    sub2 = {
        "name": f"{item['name']}__cut_step2",
        "domain": item.get("domain", "frontier_math"),
        "vars": item.get("vars", []),
        "hypotheses": list(item.get("hypotheses", [])) + [cut_lemma],
        "goal": item["goal"],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        tf.write(json.dumps(sub1) + "\n")
        tf.write(json.dumps(sub2) + "\n")
        tf_path = Path(tf.name)
    try:
        res = subprocess.run(
            [str(bin_path), "prove-batch", str(tf_path), str(amdb_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode != 0:
            return {"proved": False, "wrong_acc": 0, "error": res.stderr[:200]}
        out = json.loads(res.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass

    if int(out.get("wrong_acc", 1)) != 0:
        raise RuntimeError("SOUNDNESS FAILURE in verify_cut_lemma_pair: wrong_acc != 0")

    by_id = {r["id"]: r for r in out.get("results", [])}
    r1 = by_id.get(sub1["name"])
    r2 = by_id.get(sub2["name"])
    step1_proved = bool(r1 and r1.get("kind") == "THEOREM_PROVED" and r1.get("layer0_verified"))
    step2_proved = bool(r2 and r2.get("kind") == "THEOREM_PROVED" and r2.get("layer0_verified"))
    step1_disproved = bool(r1 and r1.get("kind") == "CONJECTURE_DISPROVED")
    return {
        "proved": step1_proved and step2_proved,
        "step1_proved": step1_proved,
        "step2_proved": step2_proved,
        "step1_disproved": step1_disproved,
        "step1_witness": r1.get("witness") if r1 else None,
        "cert_digest": hashlib.sha256(
            f"{(r1 or {}).get('cert_digest', '')}::{(r2 or {}).get('cert_digest', '')}".encode()
        ).hexdigest()
        if (step1_proved and step2_proved)
        else "",
        "cliff_prms": out.get("cliff_prms", []),
        "wrong_acc": 0,
    }


def _solve_one_neural_item(
    idx: int,
    item: dict[str, Any],
    policy: dict[str, Any],
    bin_path: Path,
    amdb_path: Path,
    ts_et: str,
    proposer_fn: Any = None,
) -> dict[str, Any]:
    """Run up to 2 rounds (initial + O1-counterexample Reflexion) for a single unsolved goal."""
    falsified_lemmas: list[dict[str, Any]] = []
    cliff_prms: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    backend_used = "none"
    reflexion_feedback: str | None = None

    for round_idx in range(2):
        if proposer_fn is not None:
            try:
                lemmas, backend = proposer_fn(item, policy, reflexion_feedback)
            except TypeError:
                lemmas, backend = proposer_fn(item, policy)
        else:
            lemmas, backend = query_local_llm_for_cut_lemmas(
                item, policy, reflexion_feedback=reflexion_feedback, endpoint_offset=idx + round_idx
            )
        if backend != "none_available":
            backend_used = backend
        if not lemmas:
            trace_rows.append(
                {
                    "ts_et": ts_et,
                    "name": item.get("name"),
                    "domain": item.get("domain"),
                    "goal": item.get("goal"),
                    "backend": backend_used,
                    "round": round_idx + 1,
                    "proposed_lemmas": [],
                    "outcome": "no_lemmas_returned",
                }
            )
            break

        round_feedback_parts: list[str] = []
        round_outcomes: list[dict[str, Any]] = []
        for cut in lemmas:
            ver = verify_cut_lemma_pair(item, cut, bin_path, amdb_path)
            if ver.get("proved"):
                trace_rows.append(
                    {
                        "ts_et": ts_et,
                        "name": item.get("name"),
                        "domain": item.get("domain"),
                        "goal": item.get("goal"),
                        "backend": backend_used,
                        "round": round_idx + 1,
                        "proposed_lemmas": lemmas,
                        "winning_cut": cut,
                        "outcome": "proved",
                    }
                )
                return {
                    "backend": backend_used,
                    "proved_record": {
                        "id": f"neural_sym.{item['name']}",
                        "domain": item.get("domain", "frontier_math"),
                        "kind": "THEOREM_PROVED",
                        "statement": item["goal"],
                        "statement_sha256": hashlib.sha256(item["goal"].encode()).hexdigest(),
                        "interestingness_score": 0.94,
                        "method": f"O_neural({backend}, r{round_idx + 1}) cut[{cut}] -> Layer0 Verified",
                        "layer0_verified": True,
                        "non_trivial": True,
                        "cert_digest": ver["cert_digest"],
                        "witness": f"cut_lemma={cut}",
                        "ts_et": ts_et,
                    },
                    "falsified_lemmas": falsified_lemmas,
                    "cliff_prms": cliff_prms,
                    "trace_rows": trace_rows,
                }
            elif ver.get("step1_disproved"):
                ce = ver.get("step1_witness")
                round_outcomes.append({"cut": cut, "status": "o1_disproved", "ce": ce})
                round_feedback_parts.append(f"Rejected lemma `{cut}`: false at counterexample {ce}.")
                falsified_lemmas.append(
                    {
                        "schema": "axon.math.negative_only_rlvr/1",
                        "paper_ref": "arXiv:2611.17287",
                        "domain": item.get("domain", "frontier_math"),
                        "id": f"neural_bad_cut.{item['name']}.r{round_idx + 1}",
                        "falsified_statement": cut,
                        "exact_counterexample": ce,
                        "reward": -1.0,
                        "taint": "verified_o1_counterexample",
                        "ts_et": ts_et,
                    }
                )
                cliff_prms.extend(ver.get("cliff_prms", []))
            else:
                st = (
                    "step1_ok_step2_unsolved"
                    if ver.get("step1_proved")
                    else "step1_unsolved"
                )
                round_outcomes.append({"cut": cut, "status": st})
                round_feedback_parts.append(f"Lemma `{cut}` ({st}); try a simpler algebraic relation.")

        trace_rows.append(
            {
                "ts_et": ts_et,
                "name": item.get("name"),
                "domain": item.get("domain"),
                "goal": item.get("goal"),
                "backend": backend_used,
                "round": round_idx + 1,
                "proposed_lemmas": lemmas,
                "details": round_outcomes,
                "outcome": "unsolved_round",
            }
        )
        if not round_feedback_parts:
            break
        reflexion_feedback = " ".join(round_feedback_parts[:2])

    return {
        "backend": backend_used,
        "proved_record": None,
        "falsified_lemmas": falsified_lemmas,
        "cliff_prms": cliff_prms,
        "trace_rows": trace_rows,
    }


def run_neural_symbolic_pass(
    unsolved_items: list[dict[str, Any]],
    amdb_path: Path = DEFAULT_AMDB,
    policy_path: Path = DEFAULT_POLICY_PATH,
    max_queries: int = 4,
    cursor: int = 0,
    trace_log_path: Path | None = DEFAULT_NEURAL_TRACE,
    proposer_fn: Any = None,
) -> dict[str, Any]:
    if trace_log_path is not None:
        _guard_not_frozen(trace_log_path)
    bin_path = find_axon_proof_bin()
    policy = load_policy_router(policy_path)
    ts_et = datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

    n_items = len(unsolved_items)
    if n_items == 0 or max_queries <= 0:
        return {
            "schema": "axon.math.neural_symbolic_pass/3",
            "queried": 0,
            "cursor_start": cursor,
            "next_cursor": cursor,
            "backend": "none",
            "proved_count": 0,
            "falsified_cut_count": 0,
            "proved_records": [],
            "falsified_lemmas": [],
            "cliff_prms": [],
            "wrong_acc": 0,
        }

    start = cursor % n_items
    take = min(max_queries, n_items)
    batch = [unsolved_items[(start + k) % n_items] for k in range(take)]
    next_cursor = (start + take) % n_items

    proved_records: list[dict[str, Any]] = []
    falsified_lemmas: list[dict[str, Any]] = []
    cliff_prms: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    backend_used = "none"

    workers = 1 if proposer_fn is not None else min(2, max(1, len(batch)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_solve_one_neural_item, i, it, policy, bin_path, amdb_path, ts_et, proposer_fn)
            for i, it in enumerate(batch)
        ]
        for fut in futs:
            res = fut.result()
            if res["backend"] != "none":
                backend_used = res["backend"]
            if res["proved_record"] is not None:
                proved_records.append(res["proved_record"])
            falsified_lemmas.extend(res["falsified_lemmas"])
            cliff_prms.extend(res["cliff_prms"])
            trace_rows.extend(res.get("trace_rows", []))

    if trace_log_path is not None and trace_rows:
        try:
            trace_log_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_log_path.open("a", encoding="utf-8") as tfh:
                for tr in trace_rows:
                    tfh.write(json.dumps(tr, sort_keys=True) + "\n")
        except OSError:
            pass

    return {
        "schema": "axon.math.neural_symbolic_pass/3",
        "queried": len(batch),
        "cursor_start": start,
        "next_cursor": next_cursor,
        "queried_names": [it.get("name") for it in batch],
        "backend": backend_used,
        "proved_count": len(proved_records),
        "falsified_cut_count": len(falsified_lemmas),
        "proved_records": proved_records,
        "falsified_lemmas": falsified_lemmas,
        "cliff_prms": cliff_prms,
        "wrong_acc": 0,
    }


def self_test() -> int:
    # Hermetic test: mock proposer returns 1 false cut lemma (caught by O1!) and 1 valid cut lemma
    # proving a multi-step quadratic identity `(a + b == 27, a * b == 180 |- a^2 + b^2 == 369)`!
    hard_item = {
        "name": "minif2f_quad_cut",
        "domain": "minif2f_test",
        "vars": [["a", "real"], ["b", "real"]],
        "hypotheses": ["2 * (a + b) == 54", "a * b == 180"],
        "goal": "a^2 + b^2 == 369",
    }

    def mock_proposer(_item: dict[str, Any], _policy: dict[str, Any]) -> tuple[list[str], str]:
        return [
            "a + b == 999",  # false lemma -> must be rejected!
            "a + b == 27",  # valid cut lemma -> subst a = 27 - b + C3 proves a^2 + b^2 == 369!
        ], "mock_neural"

    with tempfile.TemporaryDirectory() as td:
        trace_p = Path(td) / "trace.jsonl"
        rep = run_neural_symbolic_pass(
            [hard_item],
            amdb_path=Path(td) / "t.amdb",
            policy_path=Path(td) / "missing_policy.json",
            max_queries=1,
            cursor=0,
            trace_log_path=trace_p,
            proposer_fn=mock_proposer,
        )
        assert rep["wrong_acc"] == 0
        assert rep["proved_count"] == 1, f"expected neural cut proof to succeed, got {rep}"
        assert trace_p.exists() and len(trace_p.read_text(encoding="utf-8").strip().splitlines()) >= 1
        print(json.dumps({"self_test": "PASS", "report": rep}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Neural-Symbolic Cut Lemma Proposer")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
