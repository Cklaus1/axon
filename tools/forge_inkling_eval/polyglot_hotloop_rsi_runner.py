#!/usr/bin/env python3
"""5-Language Polyglot Hot-Loop Compiler RSI Runner (Python, TypeScript, C++, Rust, C).

Runs strictly on CPU (zero GPU 0 / GPU 1 impact) on a 3-hourly schedule (`axon-polyglot-hotloop-rsi.timer`):
  1. Scans CompileBench `latest-full/records/*.json` across all 5 languages (`python`, `ts`, `cpp`, `rust`, `c`).
  2. Computes per-language geomean speedups vs reference toolchains (`python`, `ts-bun`/`ts-node`,
     `cpp-clang`/`c-clang`, `rust`, `c-clang`), flagging every `< 1.0x` hot-loop gap and every
     `NOT_APPLICABLE` / missing row.
  3. Builds a deterministic priority-ranked optimization queue persisted to:
       - `/var/lib/axon-forge/telemetry/POLYGLOT_HOTLOOP_QUEUE.json`
       - `/var/lib/axon-forge/telemetry/POLYGLOT_HOTLOOP_QUEUE.md`
  4. In `--execute` mode, picks the #1 priority hot-loop target, builds an anchored prompt targeting
     the exact `crates/axon-polyglot/src/frontend_*.rs` + `full_program.rs` / `llvm_emit.rs` files,
     and dispatches `axon_rsi_dispatch.py --best-of-n N` + Parallel Dual Code Review (Fusen + Neon),
     strictly gated on real `cargo test -p axon-polyglot` + `WrongAcc == 0`!

STRICT SAFETY: CPU-only compiler RSI. Never touches GPU 1 (`cere-t4.service` / `:18307`) or frozen baselines.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_COMPILEBENCH_DIR = Path("/home/cklaus/projects/aicoding/compilebench")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/POLYGLOT_HOTLOOP_QUEUE.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/POLYGLOT_HOTLOOP_QUEUE.md")
DEFAULT_COOLDOWN_JSON = Path("/var/lib/axon-forge/telemetry/polyglot_hotloop_cooldown.json")
DEFAULT_MIN_GAP_SPEEDUP = 0.90
DEFAULT_COOLDOWN_HOURS = 24.0

# Language spec: (axon_row_candidates, ref_row_candidates, frontend_files, weight_boost)
LANG_SPECS: dict[str, dict[str, Any]] = {
    "python": {
        "axon_rows": ("axon-polyglot-python",),
        "ref_rows": ("python",),
        "files": (
            "crates/axon-polyglot/src/frontend_python.rs",
            "crates/axon-polyglot/src/tier3a_outline.rs",
            "crates/axon-polyglot/src/full_program.rs",
        ),
        "hint": "Lower numeric/array hot loops natively via Tier-3A LLVM outlining instead of falling back to embedded CPython.",
    },
    "ts": {
        "axon_rows": ("axon-polyglot-ts",),
        "ref_rows": ("ts-bun", "ts-node"),
        "files": (
            "crates/axon-polyglot/src/frontend_ts.rs",
            "crates/axon-polyglot/src/full_program.rs",
            "crates/axon-polyglot/src/llvm_emit.rs",
        ),
        "hint": "Lower typed TypeScript numeric/array loops natively to beat Bun & Node with WrongAcc == 0.",
    },
    "cpp": {
        "axon_rows": ("axon-polyglot-cpp",),
        "ref_rows": ("cpp-clang", "c-clang"),
        "files": (
            "crates/axon-polyglot/src/frontend_c.rs",
            "crates/axon-polyglot/src/full_program.rs",
            "crates/axon-polyglot/src/lto.rs",
        ),
        "hint": "Optimize C++20 lowering, LTO inlining, and superopt replay against clang++ -O3.",
    },
    "rust": {
        "axon_rows": ("axon-polyglot-rust-cargo", "axon-polyglot-rust"),
        "ref_rows": ("rust", "rust-cargo"),
        "files": (
            "crates/axon-polyglot/src/frontend_rust.rs",
            "crates/axon-polyglot/src/crate_superopt.rs",
            "crates/axon-polyglot/src/lto.rs",
        ),
        "hint": "Optimize Rust LTO/SIMD/crate_superopt codegen on <1.0x or flat benchmarks against rustc.",
    },
    "c": {
        "axon_rows": ("axon-polyglot-superopt", "axon-polyglot-c"),
        "ref_rows": ("c-clang", "c-gcc"),
        "files": (
            "crates/axon-polyglot/src/frontend_c.rs",
            "crates/axon-polyglot/src/llvm_emit.rs",
            "crates/axon-polyglot/src/lto.rs",
        ),
        "hint": "Eliminate remaining <1.0x C hot-loop regressions against clang -O3 with WrongAcc == 0.",
    },
}


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def scan_compilebench_hotloops(records_dir: Path) -> dict[str, Any]:
    """Parse CompileBench records across Python, TS, C++, Rust & C and rank worst hot-loop gaps."""
    by_bench: dict[str, dict[str, dict[str, Any]]] = {}
    if records_dir.is_dir():
        for fp in sorted(records_dir.glob("*.json")):
            try:
                rec = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            b = str(rec.get("bench") or "")
            row = str(rec.get("row") or "")
            if not b or not row:
                continue
            wall = ((rec.get("runtime") or {}).get("wall_s") or {}).get("median")
            by_bench.setdefault(b, {})[row] = {
                "lang": rec.get("lang"),
                "status": rec.get("status"),
                "wall_s": float(wall) if isinstance(wall, (int, float)) and wall > 0 else None,
            }

    benches = sorted(by_bench.keys())
    lang_summaries: dict[str, dict[str, Any]] = {}
    queue: list[dict[str, Any]] = []

    for lang, spec in LANG_SPECS.items():
        ratios: list[float] = []
        below_one = 0
        missing = 0
        bench_rows: list[dict[str, Any]] = []

        for b in benches:
            bmap = by_bench[b]
            axon_row = next((r for r in spec["axon_rows"] if r in bmap and bmap[r]["wall_s"] is not None), None)
            ref_row = next((r for r in spec["ref_rows"] if r in bmap and bmap[r]["wall_s"] is not None), None)
            if axon_row and ref_row:
                aw = bmap[axon_row]["wall_s"]
                rw = bmap[ref_row]["wall_s"]
                sp = round(rw / aw, 4)
                ratios.append(sp)
                bench_rows.append({"bench": b, "axon_row": axon_row, "ref_row": ref_row, "speedup": sp, "axon_ms": round(aw * 1000, 2), "ref_ms": round(rw * 1000, 2)})
                if sp < 1.0:
                    below_one += 1
                    # Priority score: lower speedup -> higher priority (gap = 1.0 - speedup)
                    queue.append({
                        "lang": lang,
                        "bench": b,
                        "kind": "slow_hotloop",
                        "axon_row": axon_row,
                        "ref_row": ref_row,
                        "speedup": sp,
                        "axon_ms": round(aw * 1000, 2),
                        "ref_ms": round(rw * 1000, 2),
                        "priority_score": round((1.0 - sp) * 100.0, 2),
                        "target_files": list(spec["files"]),
                        "hint": spec["hint"],
                    })
            else:
                missing += 1
                if ref_row:
                    queue.append({
                        "lang": lang,
                        "bench": b,
                        "kind": "missing_axon_row",
                        "axon_row": spec["axon_rows"][0],
                        "ref_row": ref_row,
                        "speedup": None,
                        "axon_ms": None,
                        "ref_ms": round(bmap[ref_row]["wall_s"] * 1000, 2),
                        "priority_score": 45.0,  # prioritize real measured <0.55x slowdowns first, then enable missing rows
                        "target_files": list(spec["files"]),
                        "hint": spec["hint"],
                    })

        geomean = round(math.exp(sum(math.log(x) for x in ratios) / len(ratios)), 4) if ratios else None
        lang_summaries[lang] = {
            "measured": len(ratios),
            "below_1x": below_one,
            "missing_or_na": missing,
            "geomean_speedup": geomean,
            "benchmarks": bench_rows,
        }

    queue.sort(key=lambda x: (-float(x["priority_score"]), x["lang"], x["bench"]))
    return {
        "schema": "axon.polyglot_hotloop_queue/1",
        "ts_et": _now_et(),
        "records_dir": str(records_dir),
        "benchmarks_scanned": len(benches),
        "by_language": lang_summaries,
        "queue": queue,
    }


BACKOFF_HOURS = (24.0, 72.0, 168.0)


def _backoff_hours(attempts: int) -> float:
    idx = min(max(int(attempts), 1) - 1, len(BACKOFF_HOURS) - 1)
    return BACKOFF_HOURS[idx]


def _load_cooldown(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            out: dict[str, Any] = {}
            for k, v in doc.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    out[str(k)] = float(v)
                elif (
                    isinstance(v, dict)
                    and isinstance(v.get("ts"), (int, float))
                    and not isinstance(v.get("ts"), bool)
                    and math.isfinite(float(v["ts"]))
                ):
                    out[str(k)] = {"ts": float(v["ts"]), "attempts": max(1, int(v.get("attempts") or 1))}
            return out
    except (OSError, ValueError):
        pass
    return {}


def _cooldown_entry(v: Any) -> tuple[float, int]:
    if isinstance(v, dict):
        return float(v.get("ts") or 0.0), max(1, int(v.get("attempts") or 1))
    return float(v), 1


def _save_cooldown(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def select_dispatch_target(
    queue: list[dict[str, Any]],
    *,
    min_gap_speedup: float = DEFAULT_MIN_GAP_SPEEDUP,
    cooldown_path: Path = DEFAULT_COOLDOWN_JSON,
    cooldown_hours: float = DEFAULT_COOLDOWN_HOURS,
    now_ts: float | None = None,
) -> dict[str, Any] | None:
    """Pick highest-priority dispatchable hotloop, skipping noise-floor (>= min_gap_speedup) and cooled-down items."""
    import time

    now = time.time() if now_ts is None else float(now_ts)
    cd = _load_cooldown(cooldown_path)
    cd_s = max(0.0, float(cooldown_hours)) * 3600.0
    gap_cap = float(min_gap_speedup)
    for item in queue:
        sp = item.get("speedup")
        if (
            item.get("kind") == "slow_hotloop"
            and isinstance(sp, (int, float))
            and not isinstance(sp, bool)
            and math.isfinite(float(sp))
            and math.isfinite(gap_cap)
            and float(sp) >= gap_cap
        ):
            continue
        key = f"{item.get('lang')}:{item.get('bench')}"
        if key in cd:
            last_t, att = _cooldown_entry(cd[key])
            if (now - last_t) < (_backoff_hours(att)*3600.0 if att > 1 else cd_s): continue
        return item
    return None


def record_dispatch_attempt(item: dict[str, Any], cooldown_path: Path = DEFAULT_COOLDOWN_JSON, now_ts: float | None = None) -> None:
    import time

    cooldown_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cooldown_path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            cd = _load_cooldown(cooldown_path)
            key = f"{item.get('lang')}:{item.get('bench')}"
            prev_att = _cooldown_entry(cd[key])[1] if key in cd else 0
            cd[key] = {"ts": time.time() if now_ts is None else float(now_ts), "attempts": prev_att + 1}
            _save_cooldown(cooldown_path, cd)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def build_dispatch_task(item: dict[str, Any]) -> str:
    sp = f"{item['speedup']}x" if item.get("speedup") is not None else "MISSING/NOT_APPLICABLE"
    return (
        f"Optimize Axon polyglot {item['lang'].upper()} native hot-loop compilation for CompileBench `{item['bench']}` "
        f"(currently {sp} vs `{item['ref_row']}`). {item['hint']} "
        "Verify with `cargo test -p axon-polyglot` and maintain strict WrongAcc == 0."
    )


def render_markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# Polyglot 5-Language Hot-Loop Compiler RSI Queue",
        "",
        f"- **Timestamp (ET):** `{doc['ts_et']}`",
        f"- **Benchmarks Scanned:** `{doc['benchmarks_scanned']}` (`{doc['records_dir']}`)",
        "",
        "## Per-Language CompileBench Geomean Summary",
        "",
        "| Language | Measured | Below 1.0x | Missing/N/A | Geomean vs Ref |",
        "|---|---:|---:|---:|---:|",
    ]
    for lang in ("python", "ts", "cpp", "rust", "c"):
        s = doc["by_language"].get(lang) or {}
        gm = f"`{s['geomean_speedup']}x`" if s.get("geomean_speedup") is not None else "`N/A`"
        lines.append(f"| `{lang}` | `{s.get('measured', 0)}` | `{s.get('below_1x', 0)}` | `{s.get('missing_or_na', 0)}` | {gm} |")
    lines.extend([
        "",
        "## Top Priority Optimization Queue",
        "",
        "| Rank | Lang | Benchmark | Kind | Current Speedup | Priority | Target Frontend |",
        "|---:|---|---|---|---|---:|---|",
    ])
    for idx, item in enumerate(doc["queue"][:15], start=1):
        sp = f"`{item['speedup']}x`" if item.get("speedup") is not None else "`MISSING`"
        lines.append(
            f"| {idx} | `{item['lang']}` | `{item['bench']}` | `{item['kind']}` | {sp} | `{item['priority_score']}` | `{item['target_files'][0]}` |"
        )
    lines.append("")
    return "\n".join(lines)


class _SelfTest(unittest.TestCase):
    def test_5_language_scan_ranking_and_dispatch_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td)
            def _w(bench: str, row: str, lang: str, wall_s: float) -> None:
                (rec / f"{bench}__{row}.json").write_text(
                    json.dumps({"bench": bench, "row": row, "lang": lang, "status": "OK", "runtime": {"wall_s": {"median": wall_s}}}),
                    encoding="utf-8",
                )
            _w("nbody", "axon-polyglot-python", "python", 0.215)
            _w("nbody", "python", "python", 0.117)
            _w("nbody", "axon-polyglot-rust-cargo", "rust", 0.0026)
            _w("nbody", "rust", "rust", 0.0025)
            _w("nbody", "ts-bun", "ts", 0.088)
            _w("nbody", "axon-polyglot-superopt", "c", 0.0021)
            _w("nbody", "c-clang", "c", 0.0025)

            doc = scan_compilebench_hotloops(rec)
            self.assertEqual(doc["benchmarks_scanned"], 1)
            self.assertLess(doc["by_language"]["python"]["geomean_speedup"], 0.6)
            self.assertGreater(doc["by_language"]["c"]["geomean_speedup"], 1.1)
            # Worst gap (python/nbody 0.544x) ranks #1
            self.assertEqual(doc["queue"][0]["lang"], "python")
            self.assertEqual(doc["queue"][0]["bench"], "nbody")
            # Missing axon-polyglot-ts row is automatically queued!
            self.assertTrue(any(q["lang"] == "ts" and q["kind"] == "missing_axon_row" for q in doc["queue"]))
            task_str = build_dispatch_task(doc["queue"][0])
            self.assertIn("WrongAcc == 0", task_str)
            md = render_markdown(doc)
            self.assertIn("Polyglot 5-Language Hot-Loop Compiler RSI Queue", md)
            # Noise-floor (>=0.90x) and cooled-down items are skipped cleanly
            cd_p = Path(td) / "cd.json"
            noisy_q = [
                {"lang": "c", "bench": "collatz", "kind": "slow_hotloop", "speedup": 0.97, "priority_score": 3.0},
                {"lang": "python", "bench": "nbody", "kind": "slow_hotloop", "speedup": 0.72, "priority_score": 28.0},
            ]
            pick1 = select_dispatch_target(noisy_q, min_gap_speedup=0.90, cooldown_path=cd_p, now_ts=1000.0)
            self.assertIsNotNone(pick1)
            self.assertEqual(pick1["bench"], "nbody")
            record_dispatch_attempt(pick1, cooldown_path=cd_p, now_ts=1000.0)
            pick2 = select_dispatch_target(noisy_q, min_gap_speedup=0.90, cooldown_path=cd_p, now_ts=1100.0)
            self.assertIsNone(pick2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--compilebench-dir", type=Path, default=DEFAULT_COMPILEBENCH_DIR)
    ap.add_argument("--axon-repo", type=Path, default=DEFAULT_AXON_REPO)
    ap.add_argument("--write", action="store_true", help="Write POLYGLOT_HOTLOOP_QUEUE.{json,md}")
    ap.add_argument("--execute", action="store_true", help="Dispatch #1 target via axon_rsi_dispatch.py --best-of-n")
    ap.add_argument("--best-of-n", type=int, default=3)
    ap.add_argument("--min-gap-speedup", type=float, default=DEFAULT_MIN_GAP_SPEEDUP, help="Only dispatch slow_hotloop items strictly below this speedup")
    ap.add_argument("--cooldown-hours", type=float, default=DEFAULT_COOLDOWN_HOURS, help="Per-(lang,bench) dispatch cooldown hours")
    ap.add_argument("--lang", default=None, help="Optional filter to one language (python, ts, cpp, rust, c)")
    ap.add_argument("--replay-superopt-module", type=Path, default=None, help="Optional SemanticModule JSON to replay via axon-meta-exec superopt.lock.json")
    ap.add_argument("--replay-fn", default=None, help="Function name for --replay-superopt-module")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.replay_superopt_module is not None:
        if not args.replay_fn:
            ap.error("--replay-fn is required with --replay-superopt-module")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import axon_meta_contracts as amc  # noqa: E402

        rep = amc.replay_superopt_lockfile(
            workspace=args.replay_superopt_module.parent,
            module_path=args.replay_superopt_module,
            fn_name=args.replay_fn,
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep.get("ok") else 2

    records_dir = args.compilebench_dir / "results" / "latest-full" / "records"
    doc = scan_compilebench_hotloops(records_dir)
    if args.lang:
        doc["queue"] = [q for q in doc["queue"] if q["lang"] == args.lang]

    if args.write:
        DEFAULT_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUT_JSON.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        md = render_markdown(doc)
        DEFAULT_OUT_MD.write_text(md, encoding="utf-8")
        print(md)
    else:
        print(json.dumps(doc, indent=2, sort_keys=True))

    if args.execute and doc["queue"]:
        top = select_dispatch_target(
            doc["queue"],
            min_gap_speedup=args.min_gap_speedup,
            cooldown_hours=args.cooldown_hours,
        )
        if top is None:
            print("[polyglot-hotloop-rsi] no eligible target above gap threshold / outside cooldown; healthy no-op")
            return 0
        record_dispatch_attempt(top)
        # Delegate fail-closed ephemeral git worktree isolation + clean apply-on-approve to axon_rsi_dispatch.py
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "axon_rsi_dispatch.py"),
            "--repo",
            str(args.axon_repo),
            "--worktree",
            "--best-of-n",
            str(args.best_of_n),
            "--test-cmd",
            "env PATH=/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin cargo test -p axon-polyglot --lib",
            "--task",
            build_dispatch_task(top) + " NEVER pass GCC-only flags like -finline-limit or emit -emit-llvm into native .o archive files.",
        ]
        cmd.append("--immutable-tests")
        for tf in top["target_files"]:
            cmd.extend(["--file", tf])
        proc = subprocess.run(cmd, check=False)
        # rc=2 means candidate patch was cleanly rejected by tests/review without modifying repo (healthy no-op)
        return 0 if proc.returncode in (0, 2) else proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
