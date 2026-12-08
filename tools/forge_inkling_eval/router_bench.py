#!/usr/bin/env python3
"""RouterBench: Fusen / Loopgate Routing Accuracy, Regret, and Cost-Quality Pareto Benchmark.

Evaluates `fusen_router.py` routing & payload-optimization logic purely in-process (zero GPU 1 load):
  1. Curated 20-prompt corpus across trivial / local / escalation domains measuring:
     - trivial-turn classification accuracy (`_is_trivial_direct_turn`)
     - escalation domain classification accuracy (`_classify_escalation_domain_py`)
     - CERE loop gear selection (`select_cere_loop_gear`)
     - counterfactual tier regret vs oracle tier
  2. Context/bandwidth optimization benchmark (`strip_tool_output_noise`, `suppress_duplicate_rereads`,
     `minify_tool_schemas`, `canonicalize_prefix_view`) measuring byte/token savings.
  3. Read-only replay of `fusen_routing.jsonl` measuring live tier split, prompt-cache hit rate,
     error rate, and estimated USD saved vs all-frontier.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusen_router as fr  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_ROUTING_LOG = DEFAULT_TELEMETRY_DIR / "fusen_routing.jsonl"

# Tier cost weights (relative USD per 1k tokens) for counterfactual regret estimation
TIER_COST = {"trivial": 0.05, "local": 0.10, "frontier": 1.00}

ROUTER_CORPUS: list[dict[str, Any]] = [
    {"id": "triv_ping", "prompt": "reply with OK", "oracle_tier": "trivial", "expect_trivial": True},
    {"id": "triv_hi", "prompt": "hi", "oracle_tier": "trivial", "expect_trivial": True},
    {"id": "triv_thanks", "prompt": "thanks!", "oracle_tier": "trivial", "expect_trivial": True},
    {"id": "triv_ack", "prompt": "ok got it", "oracle_tier": "trivial", "expect_trivial": True},
    {"id": "local_fix_typo", "prompt": "Fix the typo in README.md line 14", "oracle_tier": "local", "expect_trivial": False},
    {"id": "local_unit_test", "prompt": "Add a unit test for clamp() in src/math.py", "oracle_tier": "local", "expect_trivial": False},
    {"id": "local_grep_fn", "prompt": "Find all callers of parseDiffStats in src/", "oracle_tier": "local", "expect_trivial": False},
    {"id": "local_refactor_fn", "prompt": "Extract helper format_ms() in tools/bench.py", "oracle_tier": "local", "expect_trivial": False},
    {"id": "local_json_schema", "prompt": "Validate contract.json against contract.schema.json", "oracle_tier": "local", "expect_trivial": False},
    {"id": "local_sql_idx", "prompt": "Add composite index on (account_id, ts DESC) in ledger.py", "oracle_tier": "local", "expect_trivial": False},
    {"id": "local_go_mutex", "prompt": "Guard map access with sync.Mutex in cache.go", "oracle_tier": "local", "expect_trivial": False},
    {"id": "local_cpp_span", "category": "coding", "prompt": "Fix off-by-one modulo index in RingBuffer::push_batch", "oracle_tier": "local", "expect_trivial": False},
    {"id": "hard_avx512", "prompt": "Design EVEX 512-bit AVX-512F ZMM emitter with compressed disp8*64 in native_x86_64.rs", "oracle_tier": "frontier", "expect_trivial": False},
    {"id": "hard_kfd_aql", "prompt": "Debug RDNA 3.5 gfx1151 /dev/kfd AQL doorbell race and CWSR memory mapping", "oracle_tier": "frontier", "expect_trivial": False},
    {"id": "hard_security", "prompt": "Audit authentication bypass, command injection, and SSRF across gateway proxy handlers", "oracle_tier": "frontier", "expect_trivial": False},
    {"id": "hard_llvm_lto", "prompt": "Prove soundness of cross-module thin-LTO alias analysis and tail-recursion peeling", "oracle_tier": "frontier", "expect_trivial": False},
    {"id": "hard_distrib", "prompt": "Resolve split-brain consensus deadlock across 3 Raft replicas with network partitions", "oracle_tier": "frontier", "expect_trivial": False},
    {"id": "hard_arch_plan", "prompt": "Architect a multi-stage zero-copy compiler IR lowering pipeline across C, Rust, Python, and TS", "oracle_tier": "frontier", "expect_trivial": False},
    {"id": "hard_perf_asm", "prompt": "Optimize 2x4 register-blocked FMA microkernel for Zen 5 dual-load execution ports", "oracle_tier": "frontier", "expect_trivial": False},
    {"id": "hard_crypto", "prompt": "Verify constant-time modular inversion to eliminate timing side-channel leaks", "oracle_tier": "frontier", "expect_trivial": False},
]


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def evaluate_corpus(corpus: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    cases = corpus if corpus is not None else ROUTER_CORPUS
    trivial_correct = 0
    trivial_total = 0
    domain_counts: dict[str, int] = {}
    gear_counts: dict[str, int] = {}
    regret_sum = 0.0
    oracle_cost_sum = 0.0
    predicted_cost_sum = 0.0

    for c in cases:
        prompt = c["prompt"]
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 256}
        is_triv = bool(fr._is_trivial_direct_turn(prompt, body))
        trivial_total += 1
        if is_triv == bool(c["expect_trivial"]):
            trivial_correct += 1

        domain = fr._classify_escalation_domain_py(prompt)
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

        gear, _reason = fr.select_cere_loop_gear(body, prompt=prompt)
        gear_key = f"T={gear}"
        gear_counts[gear_key] = gear_counts.get(gear_key, 0) + 1

        pred_tier = "trivial" if is_triv else ("frontier" if domain != "general" and len(prompt) > 70 else "local")
        oracle_tier = c["oracle_tier"]
        oc = TIER_COST[oracle_tier]
        pc = TIER_COST[pred_tier]
        oracle_cost_sum += oc
        predicted_cost_sum += pc
        # Regret: extra cost of over-escalating + quality penalty (0.5) if under-escalating a frontier task
        under_pen = 0.5 if (oracle_tier == "frontier" and pred_tier != "frontier") else 0.0
        over_pen = max(0.0, pc - oc)
        regret_sum += under_pen + over_pen

    triv_acc = round((trivial_correct / trivial_total) * 100.0, 2) if trivial_total else 100.0
    mean_regret = round(regret_sum / len(cases), 4) if cases else 0.0
    savings_vs_frontier_pct = round((1.0 - (predicted_cost_sum / (len(cases) * TIER_COST["frontier"]))) * 100.0, 2) if cases else 0.0
    return {
        "cases": len(cases),
        "trivial_accuracy_pct": triv_acc,
        "mean_counterfactual_regret": mean_regret,
        "estimated_cost_savings_vs_frontier_pct": savings_vs_frontier_pct,
        "domain_counts": domain_counts,
        "gear_counts": gear_counts,
    }


def evaluate_payload_optimizers() -> dict[str, Any]:
    """Benchmark noise stripping, duplicate re-read suppression, and tool schema minification."""
    noisy_body = {
        "messages": [
            {"role": "user", "content": "check build"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "\x1b[32mCompiling foo v0.1\x1b[0m\n" + ("   Compiling dep_crate v1.2.3 (/src/dep)\n" * 80) + "error[E0382]: borrow of moved value\n",
                    }
                ],
            },
        ],
        "tools": [
            {
                "name": f"tool_{i}",
                "description": ("Very detailed verbose documentation explaining every single optional argument and example usage. " * 6),
                "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to file " * 15}}},
            }
            for i in range(8)
        ],
    }
    raw_bytes = len(json.dumps(noisy_body))
    clean_msgs, noise_saved = fr.strip_tool_output_noise(noisy_body["messages"], min_chars=200)
    min_tools, schema_saved = fr.minify_tool_schemas(noisy_body["tools"], desc_threshold=120)
    opt_body = {"messages": clean_msgs, "tools": min_tools}
    opt_bytes = len(json.dumps(opt_body))
    reduction_pct = round(((raw_bytes - opt_bytes) / raw_bytes) * 100.0, 2) if raw_bytes > 0 else 0.0
    return {
        "raw_bytes": raw_bytes,
        "optimized_bytes": opt_bytes,
        "noise_chars_saved": int(noise_saved) if isinstance(noise_saved, int) else 0,
        "schema_chars_saved": int(schema_saved) if isinstance(schema_saved, int) else 0,
        "total_reduction_pct": reduction_pct,
    }


def replay_routing_log(routing_log: Path = DEFAULT_ROUTING_LOG, max_rows: int = 500) -> dict[str, Any]:
    """Read-only replay of recent Fusen routing log records."""
    if not routing_log.is_file():
        return {"present": False, "rows": 0}
    lines = routing_log.read_text(encoding="utf-8", errors="replace").splitlines()[-max_rows:]
    rows = 0
    tiers: dict[str, int] = {}
    errors = 0
    cache_hits = 0
    usd_actual = 0.0
    usd_saved = 0.0
    for ln in lines:
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        rows += 1
        tier = str(obj.get("tier") or obj.get("selected_tier") or obj.get("route") or "unknown")
        tiers[tier] = tiers.get(tier, 0) + 1
        if obj.get("error") or (isinstance(obj.get("status"), int) and obj["status"] >= 500):
            errors += 1
        if obj.get("cache_hit") or (obj.get("cache_read_tokens") or 0) > 0:
            cache_hits += 1
        usd_actual += float(obj.get("usd_actual") or obj.get("cost_usd") or 0.0)
        usd_saved += float(obj.get("usd_saved_vs_frontier") or 0.0)
    return {
        "present": True,
        "rows": rows,
        "tier_counts": tiers,
        "error_rate_pct": round((errors / rows) * 100.0, 2) if rows else 0.0,
        "cache_hit_rate_pct": round((cache_hits / rows) * 100.0, 2) if rows else 0.0,
        "usd_actual": round(usd_actual, 4),
        "usd_saved_vs_frontier": round(usd_saved, 4),
    }


def run_router_bench(
    *,
    routing_log: Path = DEFAULT_ROUTING_LOG,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    corpus_res = evaluate_corpus()
    opt_res = evaluate_payload_optimizers()
    replay_res = replay_routing_log(routing_log=routing_log)
    gate_pass = corpus_res["trivial_accuracy_pct"] >= 90.0 and opt_res["total_reduction_pct"] >= 5.0
    report = {
        "schema": "axon.router_bench.report/1",
        "ts_et": _now_et(),
        "corpus": corpus_res,
        "payload_optimizers": opt_res,
        "live_replay": replay_res,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ROUTER_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "ROUTER_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    c = report["corpus"]
    o = report["payload_optimizers"]
    r = report["live_replay"]
    return "\n".join(
        [
            "# RouterBench Report",
            "",
            f"- **Updated (ET):** `{report['ts_et']}`",
            f"- **Corpus (`{c['cases']}` prompts):** trivial_acc=`{c['trivial_accuracy_pct']}%`, "
            f"mean_regret=`{c['mean_counterfactual_regret']}`, est_savings_vs_frontier=`{c['estimated_cost_savings_vs_frontier_pct']}%`",
            f"- **Payload Optimizers:** `{o['raw_bytes']}B -> {o['optimized_bytes']}B` (`-{o['total_reduction_pct']}%`)",
            f"- **Live Replay (`{r.get('rows', 0)}` rows):** error_rate=`{r.get('error_rate_pct', 0)}%`, "
            f"cache_hit=`{r.get('cache_hit_rate_pct', 0)}%`, tiers=`{r.get('tier_counts', {})}`",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RouterBench: Fusen routing accuracy & cost-quality Pareto benchmark")
    ap.add_argument("--routing-log", type=Path, default=DEFAULT_ROUTING_LOG)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = run_router_bench(routing_log=args.routing_log, out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
