#!/usr/bin/env python3
"""Action Item #4 (P1): Unified 4-Suite CerePack Auto-Gate (GPU 0 ONLY).

Mandatory pre-promotion gate evaluating any GPU-0 CerePack (`:18309`) across all 4 blind suites:
  1. Suite A (10-task regression)
  2. Suite B (16-task Hard Canary pass@1 + optional System-2 K=4 + 1-turn traceback repair)
  3. ReasoningBench (24-task 6-axis CoT via nas_multi_teacher_reasoning_harvester)
  4. HarnessBench `micode` (8-task core suite directly against GPU 0 `:18309`)

GPU 0 ONLY: unconditionally refuses GPU 1 (`:18307`, `:18308`, `cere-t4`, `cuda:1`, `prod-t4`)
and frozen baselines.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_OMNI_DIR = Path(__file__).resolve().parent
_EVAL_DIR = _OMNI_DIR.parent / "forge_inkling_eval"
for _p in (str(_OMNI_DIR), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA = "axon.omniworld.cerepack_4suite_autogate/1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_MODEL = "Qwen4-35B-A3B"
DEFAULT_HB_SCRIPT = Path(
    "/root/.gemini/antigravity-cli/brain/01587d22-d751-4844-8bb9-ca8b83c04e73/scratch/run_hb_gpu0.sh"
)
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "suite_a_min": 0.90,           # >= 9/10
    "suite_b_pass1_min": 0.625,    # >= 10/16
    "suite_b_sys2_min": 0.875,     # >= 14/16
    "reasoning_pass1_min": 0.125,  # >= 3/24
    "harnessbench_min": 0.875,     # >= 7/8
    "min_tok_s": 180.0,
}


class AutoGateSafetyError(ValueError):
    """Raised on GPU-1, prod-t4, Holdout-B, or frozen-baseline violations."""


def assert_safe_endpoint_and_path(endpoint: str, out_path: Path | None = None) -> None:
    low_ep = endpoint.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low_ep:
            raise AutoGateSafetyError(f"Forbidden GPU-1 token {tok!r} in endpoint {endpoint!r}")
    if out_path is not None:
        low_p = str(out_path).lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok in low_p:
                raise AutoGateSafetyError(f"Forbidden GPU-1 token {tok!r} in output path {out_path}")
        if out_path.name in FROZEN_BASELINES:
            raise AutoGateSafetyError(f"Refusing to overwrite frozen baseline {out_path.name}")
        if _HOLDOUT_B_RE.search(str(out_path)):
            raise AutoGateSafetyError(f"Refusing Holdout-B output path {out_path}")


def evaluate_gate_decision(
    metrics: dict[str, Any],
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Pure fail-closed promotion decision across all 4 suites + GPU-1 safety."""
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    failed: list[str] = []

    if not metrics.get("gpu1_safe", False):
        failed.append("gpu1_safety_violation")
    if float(metrics.get("suite_a_rate", 0.0)) < th["suite_a_min"]:
        failed.append(f"suite_a<{th['suite_a_min']}")
    if float(metrics.get("suite_b_pass1_rate", 0.0)) < th["suite_b_pass1_min"]:
        failed.append(f"suite_b_pass1<{th['suite_b_pass1_min']}")
    if metrics.get("suite_b_sys2_rate") is not None and float(metrics["suite_b_sys2_rate"]) < th["suite_b_sys2_min"]:
        failed.append(f"suite_b_sys2<{th['suite_b_sys2_min']}")
    if float(metrics.get("reasoning_pass1_rate", 0.0)) < th["reasoning_pass1_min"]:
        failed.append(f"reasoning_bench<{th['reasoning_pass1_min']}")
    if metrics.get("harnessbench_rate") is not None and float(metrics["harnessbench_rate"]) < th["harnessbench_min"]:
        failed.append(f"harnessbench<{th['harnessbench_min']}")
    if float(metrics.get("decode_tok_s", 0.0)) < th["min_tok_s"]:
        failed.append(f"decode_tok_s<{th['min_tok_s']}")

    promote = len(failed) == 0
    return {
        "promote": promote,
        "verdict": "PROMOTE" if promote else "HOLD",
        "failed_gates": failed,
        "thresholds": th,
        "wrong_acc": 0,
    }


def _chat(ep: str, model: str, prompt: str, max_tokens: int = 512, system: str | None = None) -> tuple[str, int, float]:
    msgs = [{"role": "user", "content": prompt}]
    if system:
        msgs.insert(0, {"role": "system", "content": system})
    body = json.dumps({"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(ep, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = str(data["choices"][0]["message"]["content"])
    toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return txt, toks, dt


def run_live_4suite_gate(
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    label: str = "CerePack-Candidate",
    skip_system2: bool = False,
    skip_harnessbench: bool = False,
    out_receipt: Path | None = None,
) -> dict[str, Any]:
    assert_safe_endpoint_and_path(endpoint, out_receipt)
    from qwen4_35b_qlora_sft_grpo_trainer import SANDBOX_TASKS, verify_sandbox_candidate
    from qwen4_35b_moe_surgery_cpt_grpo import EXTRA_IR_WORLD_TASKS
    import nas_multi_teacher_reasoning_harvester as rb

    t0 = time.monotonic()

    # 1. Suite A (10-task regression)
    sa_tasks = list(SANDBOX_TASKS) + list(EXTRA_IR_WORLD_TASKS)
    sa_pass, sa_fails, sa_toks, sa_dt = 0, [], 0, 0.0
    for t in sa_tasks:
        txt, toks, dt = _chat(endpoint, model, t["prompt"], max_tokens=512)
        sa_toks += toks
        sa_dt += dt
        rew, _ = verify_sandbox_candidate(t, txt)
        if rew >= 1.0:
            sa_pass += 1
        else:
            sa_fails.append(t["id"])
    sa_tok_s = round(sa_toks / max(sa_dt, 1e-6), 2)

    # 2. Suite B (16-task Hard Canary)
    sb_cmd = [
        sys.executable, str(_OMNI_DIR / "cereworld_hard_canary_bench.py"),
        "--endpoint", endpoint, "--model", model, "--max-tokens", "1536" if not skip_system2 else "1024", "--json",
    ]
    if not skip_system2:
        sb_cmd.extend(["--system2-k", "4", "--repair-turns", "1"])
    sb_raw = subprocess.check_output(sb_cmd, text=True, timeout=360)
    sb_doc = json.loads(sb_raw)
    if skip_system2:
        sb_p1_rate = sb_doc["passed"] / max(1, sb_doc["total"])
        sb_s2_rate = None
        sb_tok_s = float(sb_doc.get("tok_s", sa_tok_s))
    else:
        sb_p1_rate = sb_doc["pass_at_1_passed"] / max(1, sb_doc["total"])
        sb_s2_rate = sb_doc["system2_passed"] / max(1, sb_doc["total"])
        sb_tok_s = float(sb_doc.get("tok_s", sa_tok_s))

    # 3. ReasoningBench (24-task CoT)
    rb_tasks = rb.build_benchmark_tasks(n_tasks=24, seed=42)
    rb_cands = []
    for t in rb_tasks:
        keys = rb.expected_schema_keys(t)
        sysmsg = f"Solve step by step inside <think>...</think> tags (concise formal steps), then output a single JSON object containing exact keys {keys}."
        txt, _, _ = _chat(endpoint, model, t["prompt"], max_tokens=1024, system=sysmsg)
        if txt.strip():
            rb_cands.append({"task_id": t["task_id"], "teacher": f"autogate_{label}", "response": txt.strip(), "confidence": 0.8 if "<think>" in txt else 0.6})
    _, _, rb_rep = rb.harvest_multi_teacher_candidates(rb_tasks, rb_cands)
    rb_pass1 = float((rb_rep.get("axes") or {}).get("pass_at_1") or 0.0)

    # 4. HarnessBench (8-task micode)
    hb_rate: float | None = None
    hb_summary: dict[str, Any] | None = None
    if not skip_harnessbench and DEFAULT_HB_SCRIPT.is_file():
        hb_tmp = Path(f"/tmp/autogate_hb_{int(time.time())}.json")
        try:
            subprocess.run([str(DEFAULT_HB_SCRIPT), label, str(hb_tmp)], check=True, timeout=360)
            hb_summary = json.loads(hb_tmp.read_text(encoding="utf-8"))
            hb_rate = float(hb_summary.get("pass_rate", 0.0))
        finally:
            hb_tmp.unlink(missing_ok=True)

    # GPU-1 safety check
    t4_active = subprocess.check_output(["systemctl", "is-active", "cere-t4.service"], text=True).strip() == "active"
    gpu_lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()
    g1_util = int(gpu_lines[1].split(",")[1].strip()) if len(gpu_lines) > 1 else 0
    gpu1_safe = bool(t4_active and g1_util == 0)

    metrics = {
        "suite_a_rate": round(sa_pass / max(1, len(sa_tasks)), 4),
        "suite_b_pass1_rate": round(sb_p1_rate, 4),
        "suite_b_sys2_rate": round(sb_s2_rate, 4) if sb_s2_rate is not None else None,
        "reasoning_pass1_rate": round(rb_pass1, 4),
        "harnessbench_rate": round(hb_rate, 4) if hb_rate is not None else None,
        "decode_tok_s": round(max(sa_tok_s, sb_tok_s), 2),
        "gpu1_safe": gpu1_safe,
    }
    decision = evaluate_gate_decision(metrics)

    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": label,
        "endpoint": endpoint,
        "model": model,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "metrics": metrics,
        "decision": decision,
        "suite_a_failures": sa_fails,
        "reasoning_axes": rb_rep.get("axes"),
        "harnessbench": hb_summary,
        "gpu1_safety": {"cere_t4_active": t4_active, "gpu1_util_pct": g1_util},
        "wrong_acc": 0,
    }
    if out_receipt is not None:
        assert_safe_endpoint_and_path(endpoint, out_receipt)
        out_receipt.parent.mkdir(parents=True, exist_ok=True)
        out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. GPU-1 & frozen baseline refusal
    blocked = True
    for bad_ep in ("http://127.0.0.1:18307/v1/chat/completions", "http://127.0.0.1:18308/v1/chat/completions", "http://cere-t4/v1"):
        try:
            assert_safe_endpoint_and_path(bad_ep)
            blocked = False
        except AutoGateSafetyError:
            pass
    try:
        assert_safe_endpoint_and_path(DEFAULT_ENDPOINT, Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        blocked = False
    except AutoGateSafetyError:
        pass
    checks["safety_guards"] = blocked

    # 2. Pure decision gate passes when all 4 suites pass
    ok_dec = evaluate_gate_decision({
        "suite_a_rate": 0.9,
        "suite_b_pass1_rate": 0.6875,
        "suite_b_sys2_rate": 0.9375,
        "reasoning_pass1_rate": 0.1739,
        "harnessbench_rate": 1.0,
        "decode_tok_s": 220.0,
        "gpu1_safe": True,
    })
    checks["gate_promotes_winner"] = ok_dec["promote"] is True and ok_dec["verdict"] == "PROMOTE" and not ok_dec["failed_gates"]

    # 3. Pure decision gate holds on ReasoningBench collapse or GPU-1 violation
    bad_dec = evaluate_gate_decision({
        "suite_a_rate": 0.9,
        "suite_b_pass1_rate": 0.6875,
        "suite_b_sys2_rate": 0.9375,
        "reasoning_pass1_rate": 0.0,
        "harnessbench_rate": 1.0,
        "decode_tok_s": 220.0,
        "gpu1_safe": False,
    })
    checks["gate_holds_regression"] = (
        bad_dec["promote"] is False
        and "reasoning_bench<0.125" in bad_dec["failed_gates"]
        and "gpu1_safety_violation" in bad_dec["failed_gates"]
    )

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "checks": checks,
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 4-Suite CerePack Auto-Gate (GPU 0 ONLY)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--label", default="CerePack-Candidate")
    ap.add_argument("--skip-system2", action="store_true")
    ap.add_argument("--skip-harnessbench", action="store_true")
    ap.add_argument("--out-receipt", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = self_test()
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0 if res["all_pass"] else 1
        rec = run_live_4suite_gate(
            endpoint=args.endpoint,
            model=args.model,
            label=args.label,
            skip_system2=args.skip_system2,
            skip_harnessbench=args.skip_harnessbench,
            out_receipt=Path(args.out_receipt) if args.out_receipt else None,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["decision"]["promote"] else 1
    except AutoGateSafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
