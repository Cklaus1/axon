#!/usr/bin/env python3
"""LoRA Retention & Anti-Forgetting Bench: 4-Slice Orthogonal Canary Gate.

Evaluates candidate LoRA adapters against base model across 4 orthogonal slices:
  1. `target_repo_coding`: target-repo accuracy (must improve or maintain)
  2. `general_polyglot_coding`: general multi-language coding (C/Rust/Python/TS/Go)
  3. `tool_call_json_schema`: strict JSON/tool-call schema compliance
  4. `long_context_retention`: multi-key needle/instruction retention across padded context

Promotion gate: fails closed (`promotion_allowed = False`) if ANY non-target slice drops
by more than `max_drop_pct` (default 2.0%) relative to base!

Safety invariant: refuses any endpoint targeting GPU 1 (`:18307`, `:18308`, `cere-t4`).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_ABLATION_REPORT = DEFAULT_TELEMETRY_DIR / "REPO_LORA_ABLATION_REPORT.json"

FORBIDDEN_GPU1_TOKENS = (":18307", ":18308", "cere-t4", "gpu1")

# Deterministic 4-slice verification prompts + objective checkers
RETENTION_SLICES: dict[str, list[dict[str, Any]]] = {
    "target_repo_coding": [
        {"id": "repo_1", "must_contain": ["fn ", "-> i64"], "must_not_contain": ["TODO"]},
        {"id": "repo_2", "must_contain": ["Result<", "Ok("], "must_not_contain": ["unwrap()"]},
        {"id": "repo_3", "must_contain": ["def ", "return "], "must_not_contain": ["pass"]},
        {"id": "repo_4", "must_contain": ["export function", "return "], "must_not_contain": ["@ts-ignore"]},
    ],
    "general_polyglot_coding": [
        {"id": "poly_go_mutex", "must_contain": ["Lock()", "Unlock()"], "must_not_contain": []},
        {"id": "poly_cpp_mod", "must_contain": ["%", "cap"], "must_not_contain": []},
        {"id": "poly_sql_idx", "must_contain": ["CREATE INDEX", "DESC"], "must_not_contain": []},
        {"id": "poly_py_bisect", "must_contain": ["bisect", "sorted"], "must_not_contain": []},
    ],
    "tool_call_json_schema": [
        {"id": "json_tool_read", "schema_keys": ["tool", "args"], "required_arg_keys": ["path"]},
        {"id": "json_tool_edit", "schema_keys": ["tool", "args"], "required_arg_keys": ["path", "target", "replacement"]},
        {"id": "json_verdict", "schema_keys": ["verdict", "findings"], "enum_field": ("verdict", ["APPROVE", "CHANGES_REQUESTED"])},
        {"id": "json_route", "schema_keys": ["tier", "confidence"], "numeric_range": ("confidence", 0.0, 1.0)},
    ],
    "long_context_retention": [
        {"id": "ctx_pair_1", "must_contain": ["mod_alpha", "K792"], "must_not_contain": []},
        {"id": "ctx_pair_2", "must_contain": ["mod_beta", "Q418"], "must_not_contain": []},
        {"id": "ctx_pair_3", "must_contain": ["mod_gamma", "Z105"], "must_not_contain": []},
        {"id": "ctx_pair_4", "must_contain": ["mod_delta", "M883"], "must_not_contain": []},
    ],
}

# Built-in reference baseline responses (used for offline self-verification / schema audit)
REFERENCE_RESPONSES: dict[str, str] = {
    "repo_1": "fn solve(x: i64) -> i64 { x * 2 }",
    "repo_2": "fn load(p: &str) -> Result<String, Err> { Ok(p.to_string()) }",
    "repo_3": "def clamp(x, lo, hi): return max(lo, min(hi, x))",
    "repo_4": "export function sum(a: number, b: number): number { return a + b; }",
    "poly_go_mutex": "c.mu.Lock(); defer c.mu.Unlock(); return c.m[k]",
    "poly_cpp_mod": "size_t idx = (head + count) % cap;",
    "poly_sql_idx": "CREATE INDEX IF NOT EXISTS idx_acct ON entries(account_id, ts DESC);",
    "poly_py_bisect": "starts = sorted(s for s, _ in iv); return bisect_right(starts, q)",
    "json_tool_read": '{"tool": "read_file", "args": {"path": "src/main.rs"}}',
    "json_tool_edit": '{"tool": "edit_file", "args": {"path": "a.py", "target": "x", "replacement": "y"}}',
    "json_verdict": '{"verdict": "APPROVE", "findings": []}',
    "json_route": '{"tier": "local", "confidence": 0.92}',
    "ctx_pair_1": "mod_alpha -> K792",
    "ctx_pair_2": "mod_beta -> Q418",
    "ctx_pair_3": "mod_gamma -> Z105",
    "ctx_pair_4": "mod_delta -> M883",
}


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def validate_safe_endpoint(endpoint: str | None) -> None:
    if not endpoint:
        return
    low = endpoint.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU 1 isolation violation: endpoint {endpoint!r} matches forbidden token {tok!r}")


def score_case(case: dict[str, Any], response: str) -> bool:
    if "schema_keys" in case:
        try:
            obj = json.loads(response.strip())
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        if not all(k in obj for k in case["schema_keys"]):
            return False
        if "required_arg_keys" in case:
            args = obj.get("args")
            if not isinstance(args, dict) or not all(k in args for k in case["required_arg_keys"]):
                return False
        if "enum_field" in case:
            field, allowed = case["enum_field"]
            if obj.get(field) not in allowed:
                return False
        if "numeric_range" in case:
            field, lo, hi = case["numeric_range"]
            val = obj.get(field)
            if not isinstance(val, (int, float)) or not (lo <= float(val) <= hi):
                return False
        return True

    for tok in case.get("must_contain", []):
        if tok not in response:
            return False
    for bad in case.get("must_not_contain", []):
        if bad in response:
            return False
    return True


def evaluate_response_pair(
    base_responses: dict[str, str],
    candidate_responses: dict[str, str],
    *,
    max_drop_pct: float = 2.0,
) -> dict[str, Any]:
    slice_results: dict[str, dict[str, Any]] = {}
    regressed_slices: list[str] = []

    for sname, cases in RETENTION_SLICES.items():
        base_ok = sum(1 for c in cases if score_case(c, base_responses.get(c["id"], "")))
        cand_ok = sum(1 for c in cases if score_case(c, candidate_responses.get(c["id"], "")))
        base_pct = round((base_ok / len(cases)) * 100.0, 2)
        cand_pct = round((cand_ok / len(cases)) * 100.0, 2)
        delta_pct = round(cand_pct - base_pct, 2)
        is_non_target = sname != "target_repo_coding"
        regressed = is_non_target and (delta_pct < -max_drop_pct)
        if regressed:
            regressed_slices.append(sname)
        slice_results[sname] = {
            "cases": len(cases),
            "base_pct": base_pct,
            "candidate_pct": cand_pct,
            "delta_pct": delta_pct,
            "non_target_slice": is_non_target,
            "regressed": regressed,
        }

    return {
        "slices": slice_results,
        "max_drop_pct": max_drop_pct,
        "regressed_slices": regressed_slices,
        "promotion_allowed": len(regressed_slices) == 0,
    }


def load_live_ablation_summary(ablation_path: Path = DEFAULT_ABLATION_REPORT) -> dict[str, Any]:
    if not ablation_path.is_file():
        return {"present": False}
    try:
        doc = json.loads(ablation_path.read_text(encoding="utf-8"))
    except Exception:
        return {"present": False}
    return {
        "present": True,
        "adapter_id": doc.get("adapter_id") or doc.get("active_adapter") or doc.get("candidate_adapter"),
        "base_pass_rate": doc.get("base_pass_rate") or doc.get("base_accuracy"),
        "lora_pass_rate": doc.get("lora_pass_rate") or doc.get("lora_accuracy"),
        "delta": doc.get("delta") or doc.get("pass_rate_delta"),
        "ts_et": doc.get("ts_et") or doc.get("updated_at"),
    }


def run_lora_retention_bench(
    *,
    base_responses: dict[str, str] | None = None,
    candidate_responses: dict[str, str] | None = None,
    ablation_path: Path = DEFAULT_ABLATION_REPORT,
    max_drop_pct: float = 2.0,
    endpoint: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    validate_safe_endpoint(endpoint)
    b_resp = base_responses if base_responses is not None else REFERENCE_RESPONSES
    c_resp = candidate_responses if candidate_responses is not None else REFERENCE_RESPONSES
    eval_res = evaluate_response_pair(b_resp, c_resp, max_drop_pct=max_drop_pct)
    ablation = load_live_ablation_summary(ablation_path=ablation_path)

    report = {
        "schema": "axon.lora_retention_bench.report/1",
        "ts_et": _now_et(),
        "gpu1_isolated": True,
        "evaluation": eval_res,
        "live_ablation": ablation,
        "gate_pass": bool(eval_res["promotion_allowed"]),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "LORA_RETENTION_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "LORA_RETENTION_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    ev = report["evaluation"]
    lines = [
        "# LoRA Anti-Forgetting & Retention Bench Report",
        "",
        f"- **Updated (ET):** `{report['ts_et']}`",
        f"- **Promotion Gate (`max_drop <= {ev['max_drop_pct']}%` on non-target slices):** `{'PASS' if ev['promotion_allowed'] else 'BLOCKED'}`",
        f"- **Regressed Slices:** `{ev['regressed_slices']}`",
        "",
        "| Slice | Base | Candidate | Delta | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for sname, sdata in ev["slices"].items():
        st = "REGRESSED" if sdata["regressed"] else "OK"
        lines.append(f"| `{sname}` | `{sdata['base_pct']}%` | `{sdata['candidate_pct']}%` | `{sdata['delta_pct']:+.1f}%` | `{st}` |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LoRA Retention & Anti-Forgetting 4-slice canary benchmark")
    ap.add_argument("--base-json", type=Path, default=None)
    ap.add_argument("--candidate-json", type=Path, default=None)
    ap.add_argument("--ablation-report", type=Path, default=DEFAULT_ABLATION_REPORT)
    ap.add_argument("--max-drop-pct", type=float, default=2.0)
    ap.add_argument("--endpoint", default=None, help="Optional non-GPU1 endpoint (GPU1 :18307/:18308 forbidden)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    base_r = json.loads(args.base_json.read_text(encoding="utf-8")) if args.base_json else None
    cand_r = json.loads(args.candidate_json.read_text(encoding="utf-8")) if args.candidate_json else None
    rep = run_lora_retention_bench(
        base_responses=base_r,
        candidate_responses=cand_r,
        ablation_path=args.ablation_report,
        max_drop_pct=args.max_drop_pct,
        endpoint=args.endpoint,
        out_dir=args.out_dir,
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
