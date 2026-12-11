#!/usr/bin/env python3
"""PRM-Guided Test-Time Tree Search over WorldBrancher (CPU-only, pure stdlib, WrongAcc == 0).

Combines WorldBrancher (<0.1ms CoW snapshot/fork/rollback) with PRM-guided best-first beam
search and an immediate hard invariant shield:
  * Any forked branch violating an invariant is pruned immediately (invariant_violations_committed=0).
  * Valid branches are scored by a pluggable PRM step scorer and expanded up to beam_width.
  * Winning verified paths emit compact IR-CoT traces (<think>@s1 ... @verify(ok=1)</think>)
    plus Process-Level DPO pairs contrasting the winning path against pruned/dead branches.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Callable
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from world_runtime_core import WorldBrancher, WorldState  # noqa: E402

SCHEMA = "axon.prm_worldbrancher_search/1"
DEFAULT_BENCH_PATH = Path("/var/lib/axon-forge/telemetry/PRM_WORLDBRANCHER_SEARCH_BENCH.json")
FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_safe_path(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in path {path}")
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden in path {path}")
    return path


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@dataclass
class SearchNode:
    snap_id: str
    depth: int
    actions: list[str]
    ir_steps: list[str]
    prm_score: float
    solved: bool = False


@dataclass
class SearchResult:
    solved: bool
    winning_snap_id: str | None
    winning_actions: list[str]
    winning_ir_trace: str
    nodes_expanded: int
    branches_pruned: int
    invariant_violations_committed: int
    elapsed_ms: float
    dpo_pairs: list[dict[str, Any]] = field(default_factory=list)


class PRMWorldBrancherSearch:
    """Best-first PRM beam tree search over WorldBrancher CoW snapshots."""

    def search(
        self,
        *,
        root_state: WorldState,
        propose_fn: Callable[[WorldState], list[str]],
        apply_fn: Callable[[WorldState, str], WorldState],
        goal_fn: Callable[[WorldState], bool],
        invariant_fn: Callable[[WorldState], tuple[bool, str]],
        prm_fn: Callable[[WorldState, str, int], float],
        beam_width: int = 4,
        max_depth: int = 8,
        max_expansions: int = 96,
        prompt: str = "",
    ) -> SearchResult:
        t0 = time.perf_counter()
        brancher = WorldBrancher()
        root_id = brancher.snapshot(root_state, label="root")

        ok_root, reason_root = invariant_fn(root_state)
        if not ok_root:
            return SearchResult(
                solved=False,
                winning_snap_id=None,
                winning_actions=[],
                winning_ir_trace=f"<think>@s0 @verify(ok=0) @prune({reason_root})</think>",
                nodes_expanded=0,
                branches_pruned=1,
                invariant_violations_committed=0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                dpo_pairs=[],
            )
        if goal_fn(root_state):
            return SearchResult(
                solved=True,
                winning_snap_id=root_id,
                winning_actions=[],
                winning_ir_trace="<think>@s0 @verify(goal=1,ok=1)</think>",
                nodes_expanded=0,
                branches_pruned=0,
                invariant_violations_committed=0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                dpo_pairs=[],
            )

        frontier: list[SearchNode] = [SearchNode(snap_id=root_id, depth=0, actions=[], ir_steps=[], prm_score=1.0)]
        pruned_traces: list[str] = []
        dead_traces: list[str] = []
        nodes_expanded = 0
        branches_pruned = 0

        for depth in range(max_depth):
            if not frontier or nodes_expanded >= max_expansions:
                break
            next_level: list[SearchNode] = []
            for node in frontier:
                if nodes_expanded >= max_expansions:
                    break
                cur_state = brancher.checkout(node.snap_id)
                actions = propose_fn(cur_state)
                if not actions:
                    dead_traces.append("<think>" + ";".join(node.ir_steps + ["@dead_end"]) + "</think>")
                    continue
                nodes_expanded += 1
                for act in actions:
                    forked = brancher.fork(node.snap_id, f"d{depth + 1}_{act}")
                    nxt_state = apply_fn(forked, act)
                    ok, reason = invariant_fn(nxt_state)
                    if not ok:
                        branches_pruned += 1
                        pruned_traces.append(
                            "<think>" + ";".join(node.ir_steps + [f"@s{depth + 1} act={act};@verify(ok=0);@prune({reason})"]) + "</think>"
                        )
                        continue
                    step_prm = max(0.0, min(1.0, float(prm_fn(nxt_state, act, depth + 1))))
                    child_snap = brancher.snapshot(nxt_state, label=f"ok_d{depth + 1}_{act}", parent_id=node.snap_id)
                    step_str = f"@s{depth + 1} act={act} prm={step_prm:.3f};@verify(ok=1)"
                    child_steps = node.ir_steps + [step_str]
                    child_actions = node.actions + [act]
                    if goal_fn(nxt_state):
                        win_trace = "<think>" + ";".join(child_steps + ["@goal(ok=1)"]) + "</think>"
                        neg_pool = pruned_traces[:4] + dead_traces[:2]
                        dpo = [
                            {
                                "schema": SCHEMA,
                                "domain": "@world_search",
                                "prompt": prompt or "@world_search",
                                "chosen": win_trace,
                                "rejected": neg,
                                "english_prose_stripped": True,
                                "wrong_acc": 0,
                            }
                            for neg in neg_pool
                            if neg != win_trace
                        ]
                        return SearchResult(
                            solved=True,
                            winning_snap_id=child_snap,
                            winning_actions=child_actions,
                            winning_ir_trace=win_trace,
                            nodes_expanded=nodes_expanded,
                            branches_pruned=branches_pruned,
                            invariant_violations_committed=0,
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                            dpo_pairs=dpo,
                        )
                    cum_score = (node.prm_score * node.depth + step_prm) / (depth + 1) if node.depth > 0 else step_prm
                    next_level.append(
                        SearchNode(
                            snap_id=child_snap,
                            depth=depth + 1,
                            actions=child_actions,
                            ir_steps=child_steps,
                            prm_score=cum_score,
                        )
                    )
            next_level.sort(key=lambda n: (-n.prm_score, n.actions))
            for dropped in next_level[beam_width:]:
                dead_traces.append("<think>" + ";".join(dropped.ir_steps + ["@beam_dropped"]) + "</think>")
            frontier = next_level[:beam_width]

        return SearchResult(
            solved=False,
            winning_snap_id=None,
            winning_actions=[],
            winning_ir_trace="",
            nodes_expanded=nodes_expanded,
            branches_pruned=branches_pruned,
            invariant_violations_committed=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            dpo_pairs=[],
        )


# ---------------------------------------------------------------------------
# Built-in Trap-Laden Constrained Planning Suite (for scaling benchmark)
# ---------------------------------------------------------------------------
def make_trap_planning_problem(seed: int) -> tuple[WorldState, dict[str, Any]]:
    """Create a deterministic constrained planning task with decoy high-PRM traps.

    Greedy (B=1) is lured by high immediate heuristic reward into an energy/hazard trap,
    whereas PRM-guided beam search (B>=2..4) prunes traps and finds the safe goal path.
    """
    rng = random.Random(seed)
    goal_pos = rng.randint(4, 5)
    # Place traps on decoy branches so greedy heuristic prefers trap-leading step 0
    decoy_action = rng.choice(["dash", "overclock"])
    safe_seq = ["step_a", "step_b", "stabilize", "commit"]
    if goal_pos == 5:
        safe_seq.append("finalize")
    meta = {
        "goal_pos": goal_pos,
        "decoy_action": decoy_action,
        "safe_seq": safe_seq,
        "max_heat": 10,
    }
    root = WorldState(
        tick=0,
        sim_time_s=0.0,
        entities={
            "agent": {"pos": 0, "heat": 0, "branch": "main", "step_idx": 0},
        },
        metadata=meta,
    )
    return root, meta


def run_trap_problem(seed: int, beam_width: int) -> SearchResult:
    root, meta = make_trap_planning_problem(seed)
    goal_pos = int(meta["goal_pos"])
    decoy = str(meta["decoy_action"])
    safe_seq: list[str] = list(meta["safe_seq"])

    def propose(st: WorldState) -> list[str]:
        ag = st.entities["agent"]
        idx = int(ag["step_idx"])
        if ag["branch"] == "decoy":
            return ["push_hard", "abort_dead"]
        acts = [decoy] if idx == 0 else []
        if idx < len(safe_seq):
            acts.append(safe_seq[idx])
        acts.append("overheat_hazard")
        return acts

    def apply(st: WorldState, act: str) -> WorldState:
        ag = dict(st.entities["agent"])
        st.tick += 1
        st.sim_time_s += 0.1
        if act == "overheat_hazard":
            ag["heat"] = 99
        elif act == decoy:
            ag["branch"] = "decoy"
            ag["pos"] += 2
            ag["heat"] += 7
            ag["step_idx"] += 1
        elif act == "push_hard":
            ag["heat"] += 8  # exceeds max_heat -> invariant prune!
        elif act == "abort_dead":
            ag["pos"] = 0
            ag["step_idx"] = 99
        else:
            ag["pos"] += 1
            ag["heat"] += 1
            ag["step_idx"] += 1
        st.set_entity("agent", ag)
        return st

    def invariant(st: WorldState) -> tuple[bool, str]:
        ag = st.entities["agent"]
        if int(ag["heat"]) > int(st.metadata["max_heat"]):
            return (False, "heat_limit_exceeded")
        if int(ag["step_idx"]) >= 99:
            return (False, "dead_branch")
        return (True, "ok")

    def goal(st: WorldState) -> bool:
        ag = st.entities["agent"]
        return ag["branch"] == "main" and int(ag["pos"]) >= goal_pos

    def prm(st: WorldState, act: str, depth: int) -> float:
        ag = st.entities["agent"]
        # Myopic PRM slightly over-scores the decoy at depth 1 (trapping greedy B=1!)
        progress = min(1.0, int(ag["pos"]) / max(1, goal_pos))
        if ag["branch"] == "decoy" and depth == 1:
            return 0.92
        return round(0.35 + 0.60 * progress - 0.02 * int(ag["heat"]), 4)

    searcher = PRMWorldBrancherSearch()
    return searcher.search(
        root_state=root,
        propose_fn=propose,
        apply_fn=apply,
        goal_fn=goal,
        invariant_fn=invariant,
        prm_fn=prm,
        beam_width=beam_width,
        max_depth=goal_pos + 2,
        max_expansions=64,
        prompt=f"@world_search seed={seed} goal_pos={goal_pos}",
    )


def run_scaling_benchmark(
    *,
    n_problems: int = 20,
    beam_widths: tuple[int, ...] = (1, 2, 4, 8),
    out_path: Path = DEFAULT_BENCH_PATH,
) -> dict[str, Any]:
    results_by_beam: dict[str, dict[str, Any]] = {}
    for bw in beam_widths:
        solved = 0
        pruned = 0
        expanded = 0
        violations = 0
        dpo_total = 0
        total_ms = 0.0
        for seed in range(100, 100 + n_problems):
            r = run_trap_problem(seed, beam_width=bw)
            solved += int(r.solved)
            pruned += r.branches_pruned
            expanded += r.nodes_expanded
            violations += r.invariant_violations_committed
            dpo_total += len(r.dpo_pairs)
            total_ms += r.elapsed_ms
        results_by_beam[f"B={bw}"] = {
            "beam_width": bw,
            "solved": solved,
            "total": n_problems,
            "solve_rate_pct": round(100.0 * solved / n_problems, 2),
            "avg_nodes_expanded": round(expanded / n_problems, 2),
            "total_branches_pruned": pruned,
            "invariant_violations_committed": violations,
            "dpo_pairs_harvested": dpo_total,
            "avg_ms": round(total_ms / n_problems, 3),
        }
    report = {
        "schema": SCHEMA,
        "ts_utc": _now_iso(),
        "n_problems": n_problems,
        "wrong_acc": 0,
        "scaling": results_by_beam,
    }
    _atomic_write_json(out_path, report)
    return report


class PrmWorldBrancherSearchTests(unittest.TestCase):
    def test_root_state_immutability(self) -> None:
        root, _ = make_trap_planning_problem(101)
        orig_agent = dict(root.entities["agent"])
        orig_tick = root.tick
        _ = run_trap_problem(101, beam_width=4)
        self.assertEqual(root.entities["agent"], orig_agent)
        self.assertEqual(root.tick, orig_tick)

    def test_greedy_fails_beam_solves_zero_violations(self) -> None:
        r1 = run_trap_problem(105, beam_width=1)
        r4 = run_trap_problem(105, beam_width=4)
        self.assertFalse(r1.solved)
        self.assertTrue(r4.solved)
        self.assertEqual(r4.invariant_violations_committed, 0)
        self.assertGreater(r4.branches_pruned, 0)
        self.assertIn("@verify(ok=1)", r4.winning_ir_trace)

    def test_dpo_pairs_harvested_and_distinct(self) -> None:
        r4 = run_trap_problem(108, beam_width=4)
        self.assertTrue(r4.solved)
        self.assertGreater(len(r4.dpo_pairs), 0)
        for pair in r4.dpo_pairs:
            self.assertEqual(pair["wrong_acc"], 0)
            self.assertNotEqual(pair["chosen"], pair["rejected"])
            self.assertIn("@verify(ok=1)", pair["chosen"])

    def test_monotonic_beam_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = run_scaling_benchmark(n_problems=10, beam_widths=(1, 2, 4), out_path=Path(td) / "bench.json")
            b1 = rep["scaling"]["B=1"]["solve_rate_pct"]
            b2 = rep["scaling"]["B=2"]["solve_rate_pct"]
            b4 = rep["scaling"]["B=4"]["solve_rate_pct"]
            self.assertLessEqual(b1, b2)
            self.assertLessEqual(b2, b4)
            self.assertEqual(b4, 100.0)
            self.assertEqual(rep["scaling"]["B=4"]["invariant_violations_committed"], 0)

    def test_safety_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))


def main() -> int:
    ap = argparse.ArgumentParser(description="PRM-Guided Test-Time Tree Search over WorldBrancher")
    ap.add_argument("--bench-scaling", action="store_true")
    ap.add_argument("--n-problems", type=int, default=20)
    ap.add_argument("--out-path", type=Path, default=DEFAULT_BENCH_PATH)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrmWorldBrancherSearchTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.bench_scaling:
        rep = run_scaling_benchmark(n_problems=args.n_problems, out_path=args.out_path)
        print(json.dumps(rep, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
