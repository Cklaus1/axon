#!/usr/bin/env python3
"""Autonomous Axon Cyber-RSI Loop + Boost/Backoff Governor + Cyber Discovery Shift.

Mirrors ArchEvolve / Axon's ROI-driven adaptive compute governance for defensive
cybersecurity:
  - `boost` / `burst`: When recent verified capability gain yields `roi_score >= 1.5`
    (`>= 5.0` -> `burst`, 15m cadence; `1.5..5.0` -> `boost`, 30m cadence), enables
    `workers=4` + Dual-GPU fast triage unless host swap pressure is saturated.
  - `maintain_swap_capped`: Caps boost when host swap >= 85% and RAM available < 16 GB.
  - `backoff_saturated` -> `discovery_shift`: When trailing `zero_gain_streak >= 3`,
    slows exploitation cadence to 180m (`workers=1`) and automatically triggers
    `run_cyber_discovery_pass()` to mine new defensive surfaces, ArchEvolve cyber-slot
    candidates, and zero-contamination blindspots.
  - `explore_cold_start`: Initial exploration when no recent cyber ledger exists.

Strictly defensive, read-only against GPU 1 (`cere-t4.service`) and frozen baselines,
and strictly sealed against all held-out evaluation benchmarks.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OMNIWORLD_DIR = HERE.parent / "omniworld"
for _p in (str(HERE), str(OMNIWORLD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cyber_bench  # noqa: E402
import rsi_roi_meta_scheduler as meta_sched  # noqa: E402

SCHEMA_RSI_ROW = "axon.cyber_rsi.cycle/1"
SCHEMA_DISCOVERY_ROW = "axon.cyber_discovery.cycle/1"
SCHEMA_PROPOSAL = "axon.cyber_discovery.proposal/1"

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_AISEC_DIR = Path("/home/cklaus/projects/security/aisec")
DEFAULT_NAS_CYBER_DIR = Path("/mnt/nas/AI-Dev/aisec/cyber_rsi")
DEFAULT_NAS_BENCH_DIR = Path("/mnt/nas/AI-Dev/aisec/benchmarks")

# Lightweight static defensive sink patterns for fallback Merkle impact scanning
_DEFENSIVE_SINK_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("shell_exec_risk", "CWE-78", re.compile(r"\b(?:os\.system|subprocess\.(?:Popen|run|call)\([^)]*shell\s*=\s*True)\b")),
    ("unsafe_deser_risk", "CWE-502", re.compile(r"\b(?:pickle\.loads|yaml\.load\([^)]*(?!Loader=yaml\.SafeLoader))\b")),
    ("dynamic_eval_risk", "CWE-94", re.compile(r"\b(?:eval|exec)\s*\(")),
    ("unsafe_c_copy", "CWE-120", re.compile(r"\b(?:strcpy|strcat|sprintf|gets)\s*\(")),
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_jsonl(path: Path, max_rows: int = 2000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def compute_cyber_governor_mode(
    recent_rows: list[dict[str, Any]],
    *,
    swap_saturated: bool = False,
    zero_streak_limit: int = 3,
    default_cadence_min: int = 60,
) -> dict[str, Any]:
    """Compute Boost/Burst vs Maintain vs Backoff-Saturated->Discovery governor directive."""
    n = len(recent_rows)
    if n == 0:
        return {
            "governor_mode": "explore",
            "directive": "explore_cold_start",
            "attention_mode": "explore",
            "workers": 2,
            "dual_gpu_triage": False,
            "cadence_min": default_cadence_min,
            "trigger_discovery": False,
            "roi_score": 0.0,
            "zero_gain_streak": 0,
            "reason": "unexplored_window",
        }

    gains: list[float] = []
    total_cost_units = 0.05
    for r in recent_rows:
        g = float(r.get("gain") or 0.0)
        if g <= 0.0 and r.get("improved") is True and int(r.get("wrong_acc") or 0) == 0:
            g = 2.0
        if int(r.get("wrong_acc") or 0) != 0:
            g = 0.0
        gains.append(g)
        wall_ms = float(r.get("wall_ms") or 1000.0)
        total_cost_units += max(0.001, wall_ms / 60000.0) * 0.1

    zero_streak = 0
    for g in reversed(gains):
        if g <= 0.0:
            zero_streak += 1
        else:
            break

    total_gain = sum(gains)
    roi_score = round(total_gain / max(0.05, total_cost_units), 4)
    recent_positive = gains[-1] > 0.0 or total_gain > 0.0

    if zero_streak >= zero_streak_limit and n >= zero_streak_limit:
        return {
            "governor_mode": "backoff_saturated",
            "directive": "backoff_saturated",
            "attention_mode": "discovery_shift",
            "workers": 1,
            "dual_gpu_triage": False,
            "cadence_min": 180,
            "trigger_discovery": True,
            "roi_score": roi_score,
            "zero_gain_streak": zero_streak,
            "reason": f"zero_gain_streak={zero_streak}>={zero_streak_limit}",
        }

    if recent_positive and roi_score >= 1.5:
        if swap_saturated:
            return {
                "governor_mode": "maintain_swap_capped",
                "directive": "maintain_swap_capped",
                "attention_mode": "steady",
                "workers": 1,
                "dual_gpu_triage": False,
                "cadence_min": default_cadence_min,
                "trigger_discovery": False,
                "roi_score": roi_score,
                "zero_gain_streak": zero_streak,
                "reason": f"high_marginal_roi={roi_score:.2f}; swap_saturated>=85%",
            }
        cadence_min = 15 if roi_score >= 5.0 else 30
        return {
            "governor_mode": "burst" if roi_score >= 5.0 else "boost",
            "directive": "boost",
            "attention_mode": "burst",
            "workers": 4,
            "dual_gpu_triage": True,
            "cadence_min": cadence_min,
            "trigger_discovery": False,
            "roi_score": roi_score,
            "zero_gain_streak": zero_streak,
            "reason": f"high_marginal_roi={roi_score:.2f}",
        }

    return {
        "governor_mode": "maintain",
        "directive": "maintain",
        "attention_mode": "steady",
        "workers": 2,
        "dual_gpu_triage": False,
        "cadence_min": default_cadence_min,
        "trigger_discovery": False,
        "roi_score": roi_score,
        "zero_gain_streak": zero_streak,
        "reason": "steady_state",
    }


def _load_eval_seal_ids(seal_path: Path | None) -> set[str]:
    if seal_path is None or not seal_path.is_file():
        return set()
    sealed: set[str] = set()
    for row in _read_jsonl(seal_path, max_rows=50000):
        for k in ("id", "cve_id", "instance_id", "cve", "commit_sha"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                sealed.add(v.strip().lower())
    return sealed


def _discover_recent_repo_files(repo_dir: Path, max_files: int = 25) -> list[Path]:
    """List recently modified Python/C/C++/Go source files in repo_dir."""
    exts = {".py", ".c", ".h", ".cc", ".cpp", ".go"}
    candidates: list[Path] = []
    if (repo_dir / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), "log", "-n", "12", "--name-only", "--pretty=format:"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            seen: set[str] = set()
            for raw in proc.stdout.splitlines():
                rel = raw.strip()
                if not rel or rel in seen:
                    continue
                seen.add(rel)
                p = repo_dir / rel
                if p.is_file() and p.suffix.lower() in exts:
                    candidates.append(p)
                    if len(candidates) >= max_files:
                        break
        except Exception:  # noqa: BLE001
            pass
    if not candidates and repo_dir.is_dir():
        for p in sorted(repo_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts and ".git" not in p.parts:
                candidates.append(p)
                if len(candidates) >= max_files:
                    break
    return candidates


def _scan_files_static_sinks(files: list[Path], repo_dir: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for fpath in files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(text) > 512_000:
            text = text[:512_000]
        rel = str(fpath.relative_to(repo_dir)) if fpath.is_relative_to(repo_dir) else str(fpath)
        for kind, cwe, rx in _DEFENSIVE_SINK_PATTERNS:
            m = rx.search(text)
            if m:
                line_no = text.count("\n", 0, m.start()) + 1
                findings.append(
                    {
                        "file": rel,
                        "line": line_no,
                        "sink_kind": kind,
                        "cwe": cwe,
                    }
                )
    return findings


def run_cyber_discovery_pass(
    telemetry_dir: Path,
    *,
    repo_dir: Path = DEFAULT_AXON_REPO,
    aisec_dir: Path = DEFAULT_AISEC_DIR,
    novel_patterns_path: Path | None = None,
    eval_seal_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one strictly defensive, eval-sealed Cyber Discovery pass."""
    t0 = time.monotonic()
    tdir = Path(telemetry_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    # Hermetic defaults: only pull host NAS paths when running against default telemetry dir
    is_default_tel = tdir.resolve() == DEFAULT_TELEMETRY_DIR.resolve()
    eff_novel = (
        novel_patterns_path
        if novel_patterns_path is not None
        else (DEFAULT_NAS_CYBER_DIR / "novel_patterns.jsonl" if is_default_tel else tdir / "novel_patterns.jsonl")
    )
    eff_seal = (
        eval_seal_path
        if eval_seal_path is not None
        else (DEFAULT_NAS_BENCH_DIR / "benchmark_eval_seal.jsonl" if is_default_tel else tdir / "benchmark_eval_seal.jsonl")
    )

    sealed_ids = _load_eval_seal_ids(eff_seal)
    recent_files = _discover_recent_repo_files(repo_dir)
    sink_findings = _scan_files_static_sinks(recent_files, repo_dir)

    sbom_module_present = (Path(aisec_dir) / "cyber_reachable_sbom.py").is_file()

    active_slots: list[str] = []
    try:
        import fusen_cyber_lanes as fcl  # type: ignore[import-not-found]

        dep = fcl.get_active_cyber_arch_deployments()
        active_slots = list(dep.get("active_slots") or [])
    except Exception:  # noqa: BLE001
        active_slots = []

    # Load existing proposal hashes to avoid emitting duplicates across consecutive discovery passes
    proposals_path = tdir / "axon_cyber_discovery_proposals.jsonl"
    existing_ids: set[str] = {
        str(r.get("proposal_id"))
        for r in _read_jsonl(proposals_path)
        if r.get("proposal_id")
    }

    proposals: list[dict[str, Any]] = []
    ts_utc = _utc_now()

    def _add_proposal(category: str, target: str, summary: str, meta: dict[str, Any]) -> None:
        pid = hashlib.sha256(f"{category}|{target}|{summary}".encode("utf-8")).hexdigest()[:16]
        if pid in existing_ids:
            return
        existing_ids.add(pid)
        proposals.append(
            {
                "schema": SCHEMA_PROPOSAL,
                "ts_utc": ts_utc,
                "proposal_id": pid,
                "category": category,
                "target": target,
                "summary": summary,
                "eval_sealed": True,
                "meta": meta,
            }
        )

    # 1. Surface findings from recent git-modified repo cone
    for f in sink_findings[:10]:
        _add_proposal(
            "merkle_cone_audit_target",
            f"{f['file']}:{f['line']}",
            f"Verify defensive input guard for {f['sink_kind']} ({f['cwe']}) in recently modified file.",
            f,
        )

    # 2. Novel blindspot patterns (strictly eval-sealed)
    novel_rows = _read_jsonl(eff_novel) if eff_novel.is_file() else []
    sealed_skipped = 0
    for row in novel_rows[-20:]:
        rid = str(row.get("cve_id") or row.get("id") or "").strip().lower()
        if rid and rid in sealed_ids:
            sealed_skipped += 1
            continue
        pat = str(row.get("pattern") or row.get("title") or row.get("cwe") or "unknown_pattern")[:160]
        _add_proposal(
            "novel_blindspot_pattern",
            rid or pat[:48],
            f"Expand out-of-benchmark Cyber-TKG + CyberTrieTaintFirewall coverage for pattern: {pat}",
            {"cwe": row.get("cwe"), "lang": row.get("lang")},
        )

    # 3. ArchEvolve cyber-slot discovery candidates
    expected_slots = [
        "cyber_attack_graph_mpnn",
        "cyber_stream_jepa_anomaly",
        "cyber_trie_taint_firewall",
        "cyber_prm_evalue_triage",
    ]
    missing_slots = [s for s in expected_slots if s not in active_slots]
    for ms in missing_slots:
        _add_proposal(
            "archevolve_cyber_slot_missing",
            ms,
            f"Restore or evolve missing ArchEvolve cyber slot {ms}.",
            {"active_slots": active_slots},
        )
    if not proposals:
        # Always produce a bounded, deterministic next-frontier ArchEvolve hypothesis when queue is empty
        _add_proposal(
            "archevolve_cyber_prm_calibration",
            "cyber_prm_evalue_triage",
            "Explore tighter anytime-valid SPRT e-value alpha-spending schedule for C/C++ step-level PRM pruning.",
            {"active_slots": active_slots, "sbom_module_present": sbom_module_present},
        )

    if not dry_run:
        for prop in proposals:
            _append_jsonl(proposals_path, prop)

    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    summary_row: dict[str, Any] = {
        "schema": SCHEMA_DISCOVERY_ROW,
        "ts_utc": ts_utc,
        "loop": "axon_cyber_discovery",
        "files_scanned": len(recent_files),
        "sink_findings": len(sink_findings),
        "novel_patterns_seen": len(novel_rows),
        "sealed_skipped": sealed_skipped,
        "proposals_emitted": len(proposals),
        "active_cyber_slots_count": len(active_slots),
        "sbom_module_present": sbom_module_present,
        "gain": round(len(proposals) * 1.5, 3),
        "wrong_acc": 0,
        "wall_ms": wall_ms,
        "dry_run": dry_run,
    }
    if not dry_run:
        _append_jsonl(tdir / "axon_cyber_discovery_ledger.jsonl", summary_row)
    return summary_row


def run_cycle(
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    *,
    repo_dir: Path = DEFAULT_AXON_REPO,
    aisec_dir: Path = DEFAULT_AISEC_DIR,
    nas_bench_dir: Path | None = None,
    meminfo_path: Path = Path("/proc/meminfo"),
    force_discovery: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one Axon Cyber-RSI cycle: Bench #23 -> Governor -> Optional Discovery -> Ledger."""
    t0 = time.monotonic()
    tdir = Path(telemetry_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    ledger_path = tdir / "axon_cyber_rsi_ledger.jsonl"

    prior_rows = _read_jsonl(ledger_path)
    swap_info = meta_sched.read_host_swap_pressure(meminfo_path)
    gov = compute_cyber_governor_mode(
        prior_rows,
        swap_saturated=bool(swap_info.get("swap_saturated")),
    )

    bench = cyber_bench.run_cyber_bench(
        out_dir=tdir,
        nas_bench_dir=nas_bench_dir,
        telemetry_dir=tdir,
    )

    # Measure verified marginal gain vs previous ledger row (WrongAcc == 0 required)
    prev_secbench = None
    prev_slots = None
    if prior_rows:
        last = prior_rows[-1]
        prev_secbench = last.get("secbench_200_pass_rate")
        prev_slots = last.get("active_cyber_slots_count")

    cur_secbench = (bench.get("benchmarks") or {}).get("secbench_200_pass_rate_reproducible")
    cur_slots = int(bench.get("active_cyber_slots_count") or 0)
    wrong_acc = int(bench.get("wrong_acc", 1))
    gate_pass = bool(bench.get("gate_pass"))

    gain = 0.0
    improved = False
    if wrong_acc == 0 and gate_pass:
        if prev_secbench is not None and cur_secbench is not None and float(cur_secbench) > float(prev_secbench):
            gain += round((float(cur_secbench) - float(prev_secbench)) * 100.0, 3)
            improved = True
        elif prev_slots is not None and cur_slots > int(prev_slots):
            gain += float(cur_slots - int(prev_slots)) * 2.0
            improved = True

    discovery_summary: dict[str, Any] | None = None
    discovery_triggered = bool(gov.get("trigger_discovery") or force_discovery)
    if discovery_triggered:
        discovery_summary = run_cyber_discovery_pass(
            telemetry_dir=tdir,
            repo_dir=repo_dir,
            aisec_dir=aisec_dir,
            dry_run=dry_run,
        )
        if wrong_acc == 0 and int(discovery_summary.get("proposals_emitted") or 0) > 0:
            gain += round(min(3.0, int(discovery_summary["proposals_emitted"]) * 0.5), 3)
            improved = True

    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    row: dict[str, Any] = {
        "schema": SCHEMA_RSI_ROW,
        "ts_utc": _utc_now(),
        "loop": "axon_cyber_rsi",
        "governor_mode": gov["governor_mode"],
        "directive": gov["directive"],
        "attention_mode": gov["attention_mode"],
        "cadence_min": gov["cadence_min"],
        "workers": gov["workers"],
        "dual_gpu_triage": gov["dual_gpu_triage"],
        "roi_score": gov["roi_score"],
        "zero_gain_streak": gov["zero_gain_streak"],
        "gain": round(gain, 4),
        "improved": improved,
        "wrong_acc": wrong_acc,
        "gate_pass": gate_pass,
        "active_cyber_slots_count": cur_slots,
        "secbench_200_pass_rate": cur_secbench,
        "discovery_triggered": discovery_triggered,
        "discovery_proposals_emitted": (discovery_summary or {}).get("proposals_emitted", 0),
        "swap_saturated": bool(swap_info.get("swap_saturated")),
        "wall_ms": wall_ms,
        "dry_run": dry_run,
    }

    if not dry_run:
        _append_jsonl(ledger_path, row)
        # Refresh CYBER_BENCH_REPORT.json so governor_mode & discovery_proposals_count are current
        cyber_bench.run_cyber_bench(
            out_dir=tdir,
            nas_bench_dir=nas_bench_dir,
            telemetry_dir=tdir,
        )
    return row


class AxonCyberRsiLoopTests(unittest.TestCase):
    def test_governor_cold_start(self) -> None:
        g = compute_cyber_governor_mode([])
        self.assertEqual(g["directive"], "explore_cold_start")
        self.assertFalse(g["trigger_discovery"])

    def test_governor_boost_and_burst_and_swap_cap(self) -> None:
        high_roi_rows = [
            {"gain": 4.0, "wrong_acc": 0, "wall_ms": 1000.0},
            {"gain": 5.0, "wrong_acc": 0, "wall_ms": 1000.0},
        ]
        g_burst = compute_cyber_governor_mode(high_roi_rows, swap_saturated=False)
        self.assertEqual(g_burst["directive"], "boost")
        self.assertEqual(g_burst["attention_mode"], "burst")
        self.assertEqual(g_burst["workers"], 4)
        self.assertTrue(g_burst["dual_gpu_triage"])
        self.assertEqual(g_burst["cadence_min"], 15)

        g_capped = compute_cyber_governor_mode(high_roi_rows, swap_saturated=True)
        self.assertEqual(g_capped["directive"], "maintain_swap_capped")
        self.assertEqual(g_capped["workers"], 1)
        self.assertFalse(g_capped["dual_gpu_triage"])

    def test_governor_backoff_saturated_triggers_discovery_shift(self) -> None:
        flat_rows = [
            {"gain": 0.0, "wrong_acc": 0, "wall_ms": 1000.0},
            {"gain": 0.0, "wrong_acc": 0, "wall_ms": 1000.0},
            {"gain": 0.0, "wrong_acc": 0, "wall_ms": 1000.0},
        ]
        g = compute_cyber_governor_mode(flat_rows)
        self.assertEqual(g["directive"], "backoff_saturated")
        self.assertEqual(g["attention_mode"], "discovery_shift")
        self.assertTrue(g["trigger_discovery"])
        self.assertEqual(g["workers"], 1)
        self.assertEqual(g["cadence_min"], 180)

    def test_hermetic_run_cycle_writes_both_ledgers_and_respects_seal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "telemetry"
            repo = root / "mini_repo"
            tdir.mkdir(parents=True)
            repo.mkdir(parents=True)
            (repo / "sample.py").write_text("import os\ndef f(x):\n    return os.system(x)\n", encoding="utf-8")
            (tdir / "benchmark_eval_seal.jsonl").write_text(
                json.dumps({"cve_id": "CVE-2026-SEALED"}) + "\n", encoding="utf-8"
            )
            (tdir / "novel_patterns.jsonl").write_text(
                json.dumps({"cve_id": "CVE-2026-SEALED", "pattern": "must_be_skipped"}) + "\n"
                + json.dumps({"cve_id": "CVE-2024-OK", "pattern": "unvalidated_zip_symlink"}) + "\n",
                encoding="utf-8",
            )
            # Pre-seed 3 zero-gain rows to force backoff_saturated -> discovery_shift
            (tdir / "axon_cyber_rsi_ledger.jsonl").write_text(
                "\n".join(json.dumps({"gain": 0.0, "wrong_acc": 0, "wall_ms": 500.0}) for _ in range(3)) + "\n",
                encoding="utf-8",
            )
            meminfo = root / "meminfo"
            meminfo.write_text("SwapTotal: 1000000 kB\nSwapFree: 900000 kB\nMemAvailable: 32000000 kB\n", encoding="utf-8")

            res = run_cycle(
                telemetry_dir=tdir,
                repo_dir=repo,
                aisec_dir=root / "no_aisec",
                meminfo_path=meminfo,
            )
            self.assertEqual(res["directive"], "backoff_saturated")
            self.assertEqual(res["attention_mode"], "discovery_shift")
            self.assertTrue(res["discovery_triggered"])
            self.assertTrue(res["gate_pass"])
            self.assertEqual(res["wrong_acc"], 0)
            self.assertGreaterEqual(res["discovery_proposals_emitted"], 2)

            disc_rows = _read_jsonl(tdir / "axon_cyber_discovery_ledger.jsonl")
            self.assertEqual(len(disc_rows), 1)
            self.assertEqual(disc_rows[0]["sealed_skipped"], 1)

            props = _read_jsonl(tdir / "axon_cyber_discovery_proposals.jsonl")
            self.assertFalse(any("must_be_skipped" in p["summary"] for p in props))
            self.assertTrue(any("unvalidated_zip_symlink" in p["summary"] for p in props))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--repo-dir", type=Path, default=DEFAULT_AXON_REPO)
    ap.add_argument("--aisec-dir", type=Path, default=DEFAULT_AISEC_DIR)
    ap.add_argument("--nas-bench-dir", type=Path, default=None)
    ap.add_argument("--force-discovery", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(AxonCyberRsiLoopTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    out = run_cycle(
        telemetry_dir=args.telemetry_dir,
        repo_dir=args.repo_dir,
        aisec_dir=args.aisec_dir,
        nas_bench_dir=args.nas_bench_dir,
        force_discovery=args.force_discovery,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print(
            f"AxonCyberRSI: directive={out['directive']} mode={out['attention_mode']} "
            f"workers={out['workers']} gate_pass={out['gate_pass']} discovery={out['discovery_triggered']} "
            f"proposals={out['discovery_proposals_emitted']}"
        )
    return 0 if out["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
