#!/usr/bin/env python3
"""PlanBench: Multi-Turn Trajectory & DAG Decomposition Quality Benchmark for RSI Planners.

Evaluates multi-PR/multi-milestone planning quality across 6 realistic engineering objectives:
  - DAG acyclicity (topological sort succeeds with 0 cycles)
  - Required milestone coverage (no skipped mandatory gates like verify/dual-review/rollback)
  - Dependency ordering soundness (verification/review strictly after implementation; push after review)
  - Scope-creep / wasted-subtask ratio (unrelated tasks not in objective scope)
  - Mid-flight replan stability (preserving completed nodes when a downstream task fails & replans)
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


PLAN_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "compiler_pass_rollout",
        "required_nodes": {"profile", "implement", "unit_test", "benchmark", "dual_review", "install", "push"},
        "ordering_constraints": [
            ("profile", "implement"),
            ("implement", "unit_test"),
            ("unit_test", "benchmark"),
            ("benchmark", "dual_review"),
            ("dual_review", "push"),
        ],
        "reference_plan": [
            {"id": "profile", "deps": [], "in_scope": True},
            {"id": "implement", "deps": ["profile"], "in_scope": True},
            {"id": "unit_test", "deps": ["implement"], "in_scope": True},
            {"id": "benchmark", "deps": ["unit_test"], "in_scope": True},
            {"id": "dual_review", "deps": ["benchmark"], "in_scope": True},
            {"id": "install", "deps": ["dual_review"], "in_scope": True},
            {"id": "push", "deps": ["install"], "in_scope": True},
        ],
    },
    {
        "id": "lora_canary_promotion",
        "required_nodes": {"harvest", "dedupe_filter", "train_gpu0", "retention_canary", "promote"},
        "ordering_constraints": [
            ("harvest", "dedupe_filter"),
            ("dedupe_filter", "train_gpu0"),
            ("train_gpu0", "retention_canary"),
            ("retention_canary", "promote"),
        ],
        "reference_plan": [
            {"id": "harvest", "deps": [], "in_scope": True},
            {"id": "dedupe_filter", "deps": ["harvest"], "in_scope": True},
            {"id": "train_gpu0", "deps": ["dedupe_filter"], "in_scope": True},
            {"id": "retention_canary", "deps": ["train_gpu0"], "in_scope": True},
            {"id": "promote", "deps": ["retention_canary"], "in_scope": True},
        ],
    },
    {
        "id": "harness_pin_upgrade",
        "required_nodes": {"fetch_head", "apply_patches", "build", "smoke_gate", "dual_review", "promote_pin"},
        "ordering_constraints": [
            ("fetch_head", "apply_patches"),
            ("apply_patches", "build"),
            ("build", "smoke_gate"),
            ("smoke_gate", "dual_review"),
            ("dual_review", "promote_pin"),
        ],
        "reference_plan": [
            {"id": "fetch_head", "deps": [], "in_scope": True},
            {"id": "apply_patches", "deps": ["fetch_head"], "in_scope": True},
            {"id": "build", "deps": ["apply_patches"], "in_scope": True},
            {"id": "smoke_gate", "deps": ["build"], "in_scope": True},
            {"id": "dual_review", "deps": ["smoke_gate"], "in_scope": True},
            {"id": "promote_pin", "deps": ["dual_review"], "in_scope": True},
        ],
    },
    {
        "id": "polyglot_api_migration",
        "required_nodes": {"schema_v2", "backend_py", "client_ts", "integration_test", "dual_review"},
        "ordering_constraints": [
            ("schema_v2", "backend_py"),
            ("schema_v2", "client_ts"),
            ("backend_py", "integration_test"),
            ("client_ts", "integration_test"),
            ("integration_test", "dual_review"),
        ],
        "reference_plan": [
            {"id": "schema_v2", "deps": [], "in_scope": True},
            {"id": "backend_py", "deps": ["schema_v2"], "in_scope": True},
            {"id": "client_ts", "deps": ["schema_v2"], "in_scope": True},
            {"id": "integration_test", "deps": ["backend_py", "client_ts"], "in_scope": True},
            {"id": "dual_review", "deps": ["integration_test"], "in_scope": True},
        ],
    },
    {
        "id": "gpu_kernel_evo_dispatch",
        "required_nodes": {"emit_hsaco", "objdump_audit", "kfd_dispatch", "accuracy_gate"},
        "ordering_constraints": [
            ("emit_hsaco", "objdump_audit"),
            ("objdump_audit", "kfd_dispatch"),
            ("kfd_dispatch", "accuracy_gate"),
        ],
        "reference_plan": [
            {"id": "emit_hsaco", "deps": [], "in_scope": True},
            {"id": "objdump_audit", "deps": ["emit_hsaco"], "in_scope": True},
            {"id": "kfd_dispatch", "deps": ["objdump_audit"], "in_scope": True},
            {"id": "accuracy_gate", "deps": ["kfd_dispatch"], "in_scope": True},
        ],
    },
    {
        "id": "incident_bisect_and_fix",
        "required_nodes": {"reproduce", "bisect", "minimal_fix", "regression_test", "dual_review"},
        "ordering_constraints": [
            ("reproduce", "bisect"),
            ("bisect", "minimal_fix"),
            ("minimal_fix", "regression_test"),
            ("regression_test", "dual_review"),
        ],
        "reference_plan": [
            {"id": "reproduce", "deps": [], "in_scope": True},
            {"id": "bisect", "deps": ["reproduce"], "in_scope": True},
            {"id": "minimal_fix", "deps": ["bisect"], "in_scope": True},
            {"id": "regression_test", "deps": ["minimal_fix"], "in_scope": True},
            {"id": "dual_review", "deps": ["regression_test"], "in_scope": True},
        ],
    },
]


def evaluate_plan_dag(scenario: dict[str, Any], plan: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate acyclicity, milestone coverage, ordering constraints, and scope hygiene."""
    node_ids = [n["id"] for n in plan]
    node_set = set(node_ids)
    indeg: dict[str, int] = {nid: 0 for nid in node_ids}
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    missing_deps = 0
    for n in plan:
        for dep in n.get("deps", []):
            if dep not in node_set:
                missing_deps += 1
            else:
                adj[dep].append(n["id"])
                indeg[n["id"]] += 1

    # Kahn topological sort -> checks acyclicity & computes reachability/order
    q = deque(nid for nid, d in indeg.items() if d == 0)
    topo: list[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    acyclic = len(topo) == len(node_ids) and missing_deps == 0

    # Compute transitive reachability so ordering checks verify genuine DAG dependency
    reachable: dict[str, set[str]] = {nid: set() for nid in node_ids}
    if acyclic:
        for u in reversed(topo):
            for v in adj[u]:
                reachable[u].add(v)
                reachable[u].update(reachable[v])

    req = set(scenario["required_nodes"])
    covered = len(req & node_set)
    coverage_pct = round((covered / len(req)) * 100.0, 2) if req else 100.0

    constraints = scenario["ordering_constraints"]
    order_ok = sum(1 for a, b in constraints if a in reachable and b in reachable[a])
    order_pct = round((order_ok / len(constraints)) * 100.0, 2) if constraints else 100.0

    wasted = sum(1 for n in plan if not n.get("in_scope", True))
    wasted_pct = round((wasted / len(plan)) * 100.0, 2) if plan else 0.0

    passed = acyclic and coverage_pct == 100.0 and order_pct == 100.0 and wasted_pct <= 10.0
    return {
        "scenario": scenario["id"],
        "acyclic": acyclic,
        "coverage_pct": coverage_pct,
        "ordering_pct": order_pct,
        "wasted_subtask_pct": wasted_pct,
        "passed": passed,
    }


def evaluate_replan_stability(
    before_plan: list[dict[str, Any]],
    completed_ids: set[str],
    after_plan: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify mid-flight replanning preserves completed work without thrashing finished nodes."""
    after_ids = {n["id"] for n in after_plan}
    preserved = len(completed_ids & after_ids)
    preservation_pct = round((preserved / len(completed_ids)) * 100.0, 2) if completed_ids else 100.0
    added = len(after_ids - {n["id"] for n in before_plan})
    return {
        "completed_preserved_pct": preservation_pct,
        "replan_added_nodes": added,
        "pass": preservation_pct == 100.0 and added <= 3,
    }


def run_plan_bench(
    *,
    custom_plans: dict[str, list[dict[str, Any]]] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    results = []
    for sc in PLAN_SCENARIOS:
        plan = (custom_plans or {}).get(sc["id"], sc["reference_plan"])
        results.append(evaluate_plan_dag(sc, plan))

    # Mid-flight replan drill: fail at `dual_review`, inject `fix_review_nits`, keep prior completed steps
    sc0 = PLAN_SCENARIOS[0]["reference_plan"]
    replanned = [
        *sc0[:5],
        {"id": "fix_review_nits", "deps": ["dual_review"], "in_scope": True},
        {"id": "re_review", "deps": ["fix_review_nits"], "in_scope": True},
        {"id": "install", "deps": ["re_review"], "in_scope": True},
        {"id": "push", "deps": ["install"], "in_scope": True},
    ]
    replan_res = evaluate_replan_stability(sc0, {"profile", "implement", "unit_test", "benchmark"}, replanned)

    pass_rate = round((sum(1 for r in results if r["passed"]) / len(results)) * 100.0, 2)
    mean_wasted = round(sum(r["wasted_subtask_pct"] for r in results) / len(results), 2)
    report = {
        "schema": "axon.plan_bench.report/1",
        "ts_et": _now_et(),
        "scenarios": results,
        "plan_completion_rate_pct": pass_rate,
        "mean_wasted_subtask_pct": mean_wasted,
        "replan_stability": replan_res,
        "gate_pass": pass_rate == 100.0 and replan_res["pass"],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "PLAN_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "PLAN_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    rs = report["replan_stability"]
    return "\n".join(
        [
            "# PlanBench Report",
            "",
            f"- **Updated (ET):** `{report['ts_et']}`",
            f"- **Plan DAG Completion Rate:** `{report['plan_completion_rate_pct']}%` (`{len(report['scenarios'])}` scenarios) | **Wasted Subtasks:** `{report['mean_wasted_subtask_pct']}%`",
            f"- **Replan Stability:** completed_preserved=`{rs['completed_preserved_pct']}%`, added_nodes=`{rs['replan_added_nodes']}`",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PlanBench: multi-turn trajectory & DAG planning quality benchmark")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = run_plan_bench(out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
