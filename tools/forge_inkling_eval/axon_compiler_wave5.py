#!/usr/bin/env python3
"""Wave 5 Pillar F — Axon compiler tooling (#483, #484, #485, #487, #488, #490).

Components (all pure / injectable so they are testable without a toolchain):

- #483 ``ModuleSummaryCache``  — content-addressed ``.axm`` module summary cache.
- #484 ``TargetMachineReuseProfiler`` — how many LLVM ``TargetMachine``s a build
  creates and what reusing one would save (from ``--time-passes`` output).
- #485 ``check_bounds_hoist``  — SCEV bounds-hoist checker over LLVM IR text:
  are ``__axon_bounds_panic`` guards still inside loop bodies?
- #487 ``PgoOrchestrator``     — ``AXON_PGO_GEN`` -> run -> ``llvm-profdata`` ->
  ``AXON_PGO_USE`` compilebench plan with measured speedup.
- #488 ``bench_arena_ast``     — flat arena AST vs per-node objects benchmark.
- #490 ``compilebench_gate``   — per-PR compilebench regression gate.

CLI: ``python3 axon_compiler_wave5.py {gate,hoist,arena} ...``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ── #483 .axm module summary cache ────────────────────────────────────────────

_FN_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_TYPE_RE = re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_IMPORT_RE = re.compile(r"^\s*(?:use|import)\s+([A-Za-z_][A-Za-z0-9_:./]*)", re.M)


def content_key(source: str, compiler_version: str) -> str:
    """Cache key: SHA-256 over compiler version + source (any edit or compiler
    upgrade is a miss; identical text anywhere is a hit)."""
    h = hashlib.sha256()
    h.update(compiler_version.encode("utf-8"))
    h.update(b"\0")
    h.update(source.encode("utf-8"))
    return h.hexdigest()


def summarize_module(source: str) -> Dict[str, object]:
    """The interface a dependent module needs: exported names, no bodies."""
    return {
        "fns": sorted(set(_FN_RE.findall(source))),
        "types": sorted(set(_TYPE_RE.findall(source))),
        "imports": sorted(set(_IMPORT_RE.findall(source))),
        "bytes": len(source.encode("utf-8")),
    }


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    stores: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class ModuleSummaryCache:
    """On-disk ``<root>/<key[:2]>/<key>.json`` summary cache (#483).

    A corrupt entry is treated as a miss and rewritten, never an error."""

    def __init__(self, root: Path, compiler_version: str = "dev") -> None:
        self.root = Path(root)
        self.compiler_version = compiler_version
        self.stats = CacheStats()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, source: str) -> Optional[Dict[str, object]]:
        path = self._path(content_key(source, self.compiler_version))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.stats.misses += 1
            return None
        if not isinstance(data, dict) or "fns" not in data:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        return data

    def put(self, source: str, summary: Dict[str, object]) -> Path:
        path = self._path(content_key(source, self.compiler_version))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)  # atomic: concurrent builds never see a torn file
        self.stats.stores += 1
        return path

    def get_or_compute(self, source: str) -> Tuple[Dict[str, object], bool]:
        """``(summary, was_cache_hit)``."""
        cached = self.get(source)
        if cached is not None:
            return cached, True
        summary = summarize_module(source)
        self.put(source, summary)
        return summary, False


# ── #484 TargetMachine reuse profiler ─────────────────────────────────────────

_TIME_RE = re.compile(r"^time:\s+(\S+)\s+([0-9]+(?:\.[0-9]+)?)\s*$", re.M)


def parse_time_passes(text: str) -> Dict[str, float]:
    """Parse ``time: <phase> <ms>`` lines (``axon build --time-passes``);
    a phase repeated across lines is summed."""
    out: Dict[str, float] = {}
    for phase, ms in _TIME_RE.findall(text):
        out[phase] = out.get(phase, 0.0) + float(ms)
    return out


def count_target_machine_sites(src_root: Path) -> Dict[str, int]:
    """``create_target_machine(`` call sites per file under ``src_root`` — each
    is a place a build may construct a fresh ``TargetMachine``."""
    sites: Dict[str, int] = {}
    for path in sorted(Path(src_root).rglob("*.rs")):
        try:
            n = path.read_text(encoding="utf-8").count("create_target_machine(")
        except OSError:
            continue
        if n:
            sites[str(path)] = n
    return sites


@dataclass
class ReuseEstimate:
    machines_created: int
    mean_create_ms: float
    reusable: int
    saved_ms: float
    saved_pct_of_build: float


class TargetMachineReuseProfiler:
    """Records one ``TargetMachine`` construction cost per codegen unit and
    estimates what building it once per process would save (#484)."""

    def __init__(self) -> None:
        self.create_ms: List[float] = []

    def record(self, ms: float) -> None:
        if ms < 0:
            raise ValueError("negative duration")
        self.create_ms.append(ms)

    def estimate(self, total_build_ms: float) -> ReuseEstimate:
        n = len(self.create_ms)
        if n == 0:
            return ReuseEstimate(0, 0.0, 0, 0.0, 0.0)
        # Reuse keeps the first (cold) construction; the rest become free.
        saved = sum(self.create_ms[1:])
        pct = (saved / total_build_ms * 100.0) if total_build_ms > 0 else 0.0
        return ReuseEstimate(
            machines_created=n,
            mean_create_ms=statistics.fmean(self.create_ms),
            reusable=n - 1,
            saved_ms=saved,
            saved_pct_of_build=pct,
        )


# ── #485 SCEV bounds-hoist IR checker ─────────────────────────────────────────

_LABEL_RE = re.compile(r"^([A-Za-z0-9_.$-]+):")
_DEFINE_RE = re.compile(r"^define\b.*@([A-Za-z0-9_.$\"-]+)\(")
_BR_TARGETS_RE = re.compile(r"label\s+%([A-Za-z0-9_.$-]+)")
_BOUNDS_CALL = "@__axon_bounds_panic"


@dataclass
class FunctionHoistReport:
    name: str
    loops: int
    bounds_guards_total: int
    bounds_guards_in_loops: int

    @property
    def hoisted(self) -> bool:
        return self.bounds_guards_in_loops == 0


def _split_functions(ir: str) -> List[Tuple[str, List[str]]]:
    funcs: List[Tuple[str, List[str]]] = []
    cur: Optional[Tuple[str, List[str]]] = None
    for line in ir.splitlines():
        m = _DEFINE_RE.match(line)
        if m:
            cur = (m.group(1).strip('"'), [])
            continue
        if cur is not None:
            if line.startswith("}"):
                funcs.append(cur)
                cur = None
            else:
                cur[1].append(line)
    return funcs


def analyze_function(name: str, lines: Sequence[str]) -> FunctionHoistReport:
    """Blocks in layout order; a branch to an earlier-or-same block is a back
    edge, and the blocks from its target through the branching block form the
    loop body. A guard is a branch site targeting a block that calls
    ``__axon_bounds_panic``; it is in a loop when its block is in a loop body."""
    blocks: List[Tuple[str, List[str]]] = [("entry", [])]
    for line in lines:
        m = _LABEL_RE.match(line)
        if m:
            blocks.append((m.group(1), []))
        else:
            blocks[-1][1].append(line)
    index = {label: i for i, (label, _) in enumerate(blocks)}

    loop_blocks: set = set()
    loops = 0
    for i, (_, body) in enumerate(blocks):
        for line in body:
            stripped = line.strip()
            if not stripped.startswith("br "):
                continue
            for tgt in _BR_TARGETS_RE.findall(stripped):
                j = index.get(tgt)
                if j is not None and j <= i:
                    loops += 1
                    loop_blocks.update(range(j, i + 1))

    panic_blocks = {
        i for i, (_, body) in enumerate(blocks) if any(_BOUNDS_CALL in ln for ln in body)
    }
    # A guard is a branch SITE whose target is a panic block; it is "in a loop"
    # when the branching block is part of a loop body (the check re-runs every
    # iteration instead of once in the preheader).
    guards = 0
    in_loop = 0
    for i, (_, body) in enumerate(blocks):
        for line in body:
            if not line.strip().startswith("br "):
                continue
            sites = sum(1 for t in _BR_TARGETS_RE.findall(line) if index.get(t) in panic_blocks)
            guards += sites
            if i in loop_blocks:
                in_loop += sites
    return FunctionHoistReport(name, loops, guards, in_loop)


def check_bounds_hoist(ir: str, max_in_loop: int = 0) -> Dict[str, object]:
    """Report per-function guard placement; ``ok`` iff the total number of
    bounds guards still inside loop bodies is ``<= max_in_loop``."""
    reports = [analyze_function(n, ls) for n, ls in _split_functions(ir)]
    in_loops = sum(r.bounds_guards_in_loops for r in reports)
    return {
        "ok": in_loops <= max_in_loop,
        "guards_in_loops": in_loops,
        "guards_total": sum(r.bounds_guards_total for r in reports),
        "functions": [asdict(r) | {"hoisted": r.hoisted} for r in reports],
    }


# ── #487 PGO compilebench orchestrator ────────────────────────────────────────

Runner = Callable[[Sequence[str], Dict[str, str]], Tuple[int, str]]


def default_runner(argv: Sequence[str], env: Dict[str, str]) -> Tuple[int, str]:
    p = subprocess.run(
        list(argv), env={**os.environ, **env}, capture_output=True, text=True, check=False
    )
    return p.returncode, (p.stdout or "") + (p.stderr or "")


@dataclass
class PgoResult:
    ok: bool
    stage: str
    baseline_ms: float = 0.0
    pgo_ms: float = 0.0
    speedup: float = 0.0
    commands: List[List[str]] = field(default_factory=list)


class PgoOrchestrator:
    """Plan and run ``--pgo-gen`` / ``--pgo-use`` (env ``AXON_PGO_GEN`` /
    ``AXON_PGO_USE``, see ``codegen::link::BuildTuning``) for one program."""

    def __init__(
        self,
        axon: str,
        source: str,
        workdir: Path,
        runner: Runner = default_runner,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.axon, self.source = axon, source
        self.workdir = Path(workdir)
        self.runner, self.timer = runner, timer

    def plan(self) -> List[Tuple[str, List[str], Dict[str, str]]]:
        w = self.workdir
        raw, prof = w / "prof", w / "merged.profdata"
        return [
            ("build-baseline", [self.axon, "build", self.source, "-o", str(w / "base")], {}),
            ("build-gen", [self.axon, "build", self.source, "-o", str(w / "gen")],
             {"AXON_PGO_GEN": str(raw)}),
            ("train", [str(w / "gen")], {"LLVM_PROFILE_FILE": str(raw / "p-%p.profraw")}),
            ("merge", ["llvm-profdata", "merge", "-o", str(prof), str(raw)], {}),
            ("build-use", [self.axon, "build", self.source, "-o", str(w / "pgo")],
             {"AXON_PGO_USE": str(prof)}),
        ]

    def _time_run(self, binary: Path, repeats: int) -> float:
        best = float("inf")
        for _ in range(repeats):
            t0 = self.timer()
            self.runner([str(binary)], {})
            best = min(best, (self.timer() - t0) * 1000.0)
        return best

    def run(self, repeats: int = 3) -> PgoResult:
        (self.workdir / "prof").mkdir(parents=True, exist_ok=True)
        res = PgoResult(ok=False, stage="init")
        for stage, argv, env in self.plan():
            res.stage = stage
            res.commands.append(list(argv))
            rc, _ = self.runner(argv, env)
            if rc != 0:
                return res
        res.baseline_ms = self._time_run(self.workdir / "base", repeats)
        res.pgo_ms = self._time_run(self.workdir / "pgo", repeats)
        res.speedup = res.baseline_ms / res.pgo_ms if res.pgo_ms > 0 else 0.0
        res.ok, res.stage = True, "done"
        return res


# ── #488 arena AST benchmark ──────────────────────────────────────────────────


class ArenaAst:
    """Flat struct-of-arrays AST: node ``i`` is ``(kind[i], a[i], b[i])`` where
    children are indices — one contiguous allocation per column instead of one
    object per node."""

    __slots__ = ("kind", "a", "b")

    def __init__(self) -> None:
        self.kind: List[int] = []
        self.a: List[int] = []
        self.b: List[int] = []

    def add(self, kind: int, a: int = -1, b: int = -1) -> int:
        self.kind.append(kind)
        self.a.append(a)
        self.b.append(b)
        return len(self.kind) - 1

    def __len__(self) -> int:
        return len(self.kind)


class ObjNode:
    __slots__ = ("kind", "a", "b")

    def __init__(self, kind: int, a: Optional["ObjNode"] = None, b: Optional["ObjNode"] = None):
        self.kind, self.a, self.b = kind, a, b


LEAF, ADD, MUL = 0, 1, 2


def build_arena(depth: int) -> Tuple[ArenaAst, int]:
    ast = ArenaAst()

    def go(d: int, leaf: int) -> int:
        if d == 0:
            return ast.add(LEAF, leaf)
        return ast.add(ADD if d % 2 else MUL, go(d - 1, leaf), go(d - 1, leaf + 1))

    return ast, go(depth, 1)


def build_objects(depth: int) -> ObjNode:
    def go(d: int, leaf: int) -> ObjNode:
        if d == 0:
            return ObjNode(LEAF, leaf)  # type: ignore[arg-type]
        return ObjNode(ADD if d % 2 else MUL, go(d - 1, leaf), go(d - 1, leaf + 1))

    return go(depth, 1)


def eval_arena(ast: ArenaAst, root: int) -> int:
    # Children are always allocated before their parent, so one forward pass
    # evaluates every node with no recursion.
    val = [0] * len(ast)
    for i in range(len(ast)):
        k = ast.kind[i]
        if k == LEAF:
            val[i] = ast.a[i]
        elif k == ADD:
            val[i] = val[ast.a[i]] + val[ast.b[i]]
        else:
            val[i] = (val[ast.a[i]] * val[ast.b[i]]) % 1_000_003
    return val[root]


def eval_objects(node: ObjNode) -> int:
    if node.kind == LEAF:
        return node.a  # type: ignore[return-value]
    left, right = eval_objects(node.a), eval_objects(node.b)  # type: ignore[arg-type]
    return left + right if node.kind == ADD else (left * right) % 1_000_003


def bench_arena_ast(depth: int = 14, repeats: int = 3) -> Dict[str, object]:
    """Build+evaluate the same full binary tree both ways; the results must
    agree (that is the correctness gate), the timings are the data."""

    def best(fn: Callable[[], int]) -> Tuple[float, int]:
        b, r = float("inf"), 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            r = fn()
            b = min(b, (time.perf_counter() - t0) * 1000.0)
        return b, r

    def arena() -> int:
        ast, root = build_arena(depth)
        return eval_arena(ast, root)

    def objs() -> int:
        return eval_objects(build_objects(depth))

    arena_ms, arena_val = best(arena)
    obj_ms, obj_val = best(objs)
    return {
        "depth": depth,
        "nodes": 2 ** (depth + 1) - 1,
        "agree": arena_val == obj_val,
        "arena_ms": arena_ms,
        "objects_ms": obj_ms,
        "speedup": obj_ms / arena_ms if arena_ms > 0 else 0.0,
    }


# ── #490 per-PR compilebench regression gate ──────────────────────────────────


@dataclass
class GateRow:
    bench: str
    metric: str
    base: float
    cand: float
    delta_pct: float
    regressed: bool


def compilebench_gate(
    baseline: Dict[str, Dict[str, float]],
    candidate: Dict[str, Dict[str, float]],
    max_regress_pct: float = 5.0,
    metrics: Sequence[str] = ("compile_ms", "run_ms"),
    noise_floor_ms: float = 1.0,
) -> Dict[str, object]:
    """Compare ``{bench: {metric: ms}}`` maps. A row regresses when the
    candidate is slower by more than ``max_regress_pct`` *and* by more than the
    ``noise_floor_ms`` absolute (sub-millisecond jitter never fails a PR).
    Benchmarks missing from the candidate fail the gate (a silently dropped
    bench must not read as a pass)."""
    rows: List[GateRow] = []
    missing = sorted(set(baseline) - set(candidate))
    for bench in sorted(set(baseline) & set(candidate)):
        for metric in metrics:
            if metric not in baseline[bench] or metric not in candidate[bench]:
                continue
            b, c = float(baseline[bench][metric]), float(candidate[bench][metric])
            delta = ((c - b) / b * 100.0) if b > 0 else 0.0
            rows.append(
                GateRow(bench, metric, b, c, delta,
                        delta > max_regress_pct and (c - b) > noise_floor_ms)
            )
    regressions = [r for r in rows if r.regressed]
    return {
        "ok": not regressions and not missing,
        "max_regress_pct": max_regress_pct,
        "regressions": [asdict(r) for r in regressions],
        "missing": missing,
        "rows": [asdict(r) for r in rows],
    }


def run_gate_files(base_path: Path, cand_path: Path, max_regress_pct: float = 5.0) -> Dict[str, object]:
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    return compilebench_gate(load(base_path), load(cand_path), max_regress_pct)


# ── CLI ───────────────────────────────────────────────────────────────────────


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="#490 compilebench regression gate")
    g.add_argument("baseline")
    g.add_argument("candidate")
    g.add_argument("--max-regress-pct", type=float, default=5.0)
    h = sub.add_parser("hoist", help="#485 bounds-hoist check of an LLVM .ll file")
    h.add_argument("ll_file")
    h.add_argument("--max-in-loop", type=int, default=0)
    a = sub.add_parser("arena", help="#488 arena AST benchmark")
    a.add_argument("--depth", type=int, default=14)
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        out = run_gate_files(Path(args.baseline), Path(args.candidate), args.max_regress_pct)
    elif args.cmd == "hoist":
        out = check_bounds_hoist(Path(args.ll_file).read_text(encoding="utf-8"), args.max_in_loop)
    else:
        out = bench_arena_ast(args.depth)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok", out.get("agree", True)) else 1


if __name__ == "__main__":
    sys.exit(main())
