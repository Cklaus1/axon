#!/usr/bin/env python3
"""Axon Frontier Math Adaptive Continuous RSI Discovery Engine (AXON-PROOF-AI-0.2).

Upgrades incorporated directly from NAS arXiv papers & system audit:
  1. Adaptive Yield-Gated Scheduler (`BOOST` / `CRUISE` / `COOLDOWN`):
     - BOOST: chains up to `max_burst` back-to-back micro-cycles (scaling external batch size)
       whenever verified discoveries or negative-only RLVR signals are actively flowing.
     - CRUISE: standard cadence + novelty injection across Lean-Workbook (38k), theorem_tkg,
       and NAS DeepMind Formal Conjectures / IMO / Putnam / MiniF2F.
     - COOLDOWN: exponential backoff (30m -> 2h -> 6h) with <5 ms no-op exit when exhausted.
  2. Negative-Only Policy Optimization RLVR harvest (`arXiv 2611.17287`):
     - Records exact `O1` counterexample falsifications to `axon_math_negative_only_rlvr.jsonl`.
  3. Interestingness Critic (`arXiv 2609.28603`) + QED_LEAF `statement_sha256` (`arXiv 2612.17783`).
  4. VPU Autoformalization Faithfulness Gate (`arXiv 2609.11085`) for external statement feeds.
  5. NIST Ascon 5-bit S-box LRAT (`2612.22173` / `2612.29063`), Kyber/NTT `F_q` (`2612.22348`),
     and degree-6 ternary convex sextic SOS (`2612.18636`).

Safety invariants:
  - 100% CPU-only; never touches GPU 1 (`cere-t4.service`) or frozen baselines.
  - Persistent storage strictly under `/var/lib/axon-math/` (never `/tmp` tmpfs; P-I7).
  - Taint-free SFT harvest (`OS-I9`): only `layer0_verified && non_trivial && wrong_acc == 0`.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.frontier_rsi_daemon/3"

DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_DISCOVERIES = Path("/var/lib/axon-math/discoveries/frontier_theorems.jsonl")
DEFAULT_EXPORTS_DIR = Path("/var/lib/axon-math/exports")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_FRONTIER_RSI_RECEIPT.json")
DEFAULT_LOCAL_RECEIPT = Path("/var/lib/axon-math/receipts/LATEST_FRONTIER_RSI_RECEIPT.json")
DEFAULT_SCHED_STATE = Path("/var/lib/axon-math/receipts/adaptive_scheduler_state.json")
DEFAULT_SFT_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl")
DEFAULT_NEG_RLVR_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl")
DEFAULT_CLIFF_PRM_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_cliff_prm.jsonl")
DEFAULT_CROSS_DOMAIN_SFT_OUT = Path(
    "/var/lib/axon-forge/trainloop-intake/axon_cross_domain_math_metal_sft.jsonl"
)
DEFAULT_HISTORY_LEDGER = Path("/var/lib/axon-math/receipts/frontier_rsi_history.jsonl")
DEFAULT_FORGE_HISTORY_LEDGER = Path("/var/lib/axon-forge/telemetry/axon_math_frontier_history.jsonl")
DEFAULT_SNAPSHOTS_DIR = Path("/var/lib/axon-math/snapshots")
DEFAULT_TREND_MD = Path("/var/lib/axon-forge/telemetry/AXON_MATH_FRONTIER_TREND_REPORT.md")
DEFAULT_TREND_HTML = Path("/var/lib/axon-math/snapshots/trend_dashboard.html")

# Live external conjecture / theorem feeds (all read-only, fail-open!)
LEAN_WORKBOOK_SFT = Path("/var/lib/axon-forge/trainloop-intake/lean4_zero_english_tactics_sft.jsonl")
THEOREM_TKG_SQLITE = Path("/var/lib/axon-forge/kg/theorem_tkg.sqlite")
NAS_FORMAL_DIRS = (
    Path("/mnt/nas/Models/hf-datasets/MoteMath--lean-builds-google-deepmind-formal-conjectures"),
    Path("/mnt/nas/Models/hf-datasets/MoteMath--lean-builds-google-deepmind-formal-imo"),
    Path("/mnt/nas/Models/hf-datasets/MoteMath--lean-builds-google-deepmind-formal-putnam-like"),
    Path("/mnt/nas/Models/hf-datasets/MoteMath--lean-builds-google-deepmind-miniF2F"),
)

CANDIDATE_BINS = (
    Path("/usr/local/bin/axon-proof"),
    Path("/home/cklaus/projects/axon/target/release/axon-proof"),
    Path("/home/cklaus/projects/axon/target/debug/axon-proof"),
)

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

COOLDOWN_SCHEDULE_S = (1800, 7200, 21600)  # 30m -> 2h -> 6h backoff on exhaustion

_SIMPLE_LEAN_THEOREM_RE = re.compile(
    r"theorem\s+([A-Za-z0-9_'.]+)\s*(.*?)\s*:\s*(.+)$", re.S
)
_BINDER_RE = re.compile(r"\(([^():]+):\s*([^()]+)\)")
_ALLOWED_GOAL_RE = re.compile(r"^[A-Za-z0-9_ \t\+\-\*/%\^\(\)<>=!≤≥≠&|→]+$")


def _guard_not_frozen(path: Path) -> None:
    if path.name.lower() in FROZEN_BASELINES:
        raise RuntimeError(f"Refusing to touch frozen baseline: {path}")


def find_axon_proof_bin() -> Path:
    env_bin = os.environ.get("AXON_PROOF_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for p in CANDIDATE_BINS:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "axon-proof binary not found; build with `cargo build --release -p axon-proof-engine`"
    )


def _run_json(cmd: list[str], timeout_s: float = 120.0) -> dict[str, Any]:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"cmd failed rc={res.returncode}: {cmd}\nstderr={res.stderr[:500]}")
    return json.loads(res.stdout)


def _load_seen_keys(jsonl_path: Path) -> set[str]:
    seen: set[str] = set()
    if not jsonl_path.exists():
        return seen
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = f"{rec.get('id', '')}::{rec.get('cert_digest', '')}"
                seen.add(key)
            except json.JSONDecodeError:
                continue
    return seen


def _load_seen_prm_keys(jsonl_path: Path) -> set[str]:
    seen: set[str] = set()
    if not jsonl_path.exists():
        return seen
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (
                    f"{rec.get('conjecture_name', '')}::"
                    f"{rec.get('statement_sha256', '')}::"
                    f"{rec.get('first_mistake_perspective', '')}"
                )
                seen.add(key)
            except json.JSONDecodeError:
                continue
    return seen


def _load_sched_state(path: Path) -> dict[str, Any]:
    default = {
        "mode": "CRUISE",
        "consecutive_zero_yield": 0,
        "cooldown_until_epoch": 0.0,
        "workbook_cursor": 0,
        "arxiv_tkg_cursor": 0,
        "synth_difficulty": 2,
        "total_runs": 0,
        "total_burst_microcycles": 0,
        "total_cooldown_skips": 0,
        "total_neg_only_rlvr": 0,
        "total_cliff_prms": 0,
        "total_cross_domain_sft": 0,
        "total_horizon_novel": 0,
        "total_vpu_rejected": 0,
        "last_yield": 0,
    }
    if not path.exists():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {**default, **data}
    except Exception:
        return default


def _save_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def vpu_faithfulness_check(raw_statement: str, parsed_goal: str) -> tuple[bool, float]:
    """VPU Autoformalization Faithfulness Gate (arXiv 2609.11085).

    Ensures the lowered predicate preserves mathematical operators & identifiers
    from the original source statement rather than collapsing to a trivial formula.
    """
    ops = ("+", "-", "*", "/", "^", "<=", ">=", "=", "<", ">", "≤", "≥")
    norm_raw = raw_statement.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    norm_goal = parsed_goal.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    raw_ops = {op for op in ops if op in norm_raw}
    goal_ops = {op for op in ops if op in norm_goal}
    if not goal_ops:
        return False, 0.0
    if not raw_ops:
        return True, 1.0
    overlap = len(raw_ops & goal_ops) / max(1, len(raw_ops | goal_ops))
    return overlap >= 0.5, round(overlap, 3)


def _lean_goal_to_batch_item(formal_goal: str, fallback_name: str, domain: str) -> dict[str, Any] | None:
    """Extract polynomial/arithmetic/inequality goals from Lean 4 theorem headers."""
    flat = " ".join(formal_goal.splitlines()).strip()
    m = _SIMPLE_LEAN_THEOREM_RE.match(flat)
    if not m:
        return None
    name, binders_str, goal_str = m.group(1), m.group(2), m.group(3).strip()
    goal_str = re.sub(r":=\s*by\b.*$", "", goal_str).strip()
    # Skip symbolic/transcendental constructs outside algebraic parser
    if any(tok in goal_str for tok in ("Real.", "Finset", "∑", "∏", "∀", "∃", "Set", "Complex", "Matrix", "∫", "log", "sin", "cos", "exp", "sqrt")):
        return None
    if not _ALLOWED_GOAL_RE.match(goal_str):
        return None

    vars_out: list[list[str]] = []
    hyps_out: list[str] = []
    for bm in _BINDER_RE.finditer(binders_str):
        lhs = bm.group(1).strip()
        rhs = bm.group(2).strip()
        # Type binder vs hypothesis binder
        if any(op in rhs for op in ("<", ">", "=", "≤", "≥")):
            if _ALLOWED_GOAL_RE.match(rhs) and not any(tok in rhs for tok in ("Real.", "Finset", "∀", "∃")):
                hyps_out.append(rhs)
        else:
            dom = "real"
            if rhs in ("ℕ", "Nat"):
                dom = "nat"
            elif rhs in ("ℤ", "Int"):
                dom = "int"
            elif rhs in ("NNReal", "ℝ≥0"):
                dom = "nonneg"
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, dom])

    faithful, _ = vpu_faithfulness_check(formal_goal, goal_str)
    if not faithful:
        return None

    return {
        "name": name or fallback_name,
        "domain": domain,
        "vars": vars_out,
        "hypotheses": hyps_out,
        "goal": goal_str,
        "_raw_source": formal_goal[:300],
    }


def harvest_external_batch(
    workbook_path: Path,
    workbook_cursor: int,
    max_items: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Read a rolling slice of Lean-Workbook goals (38k local NVMe corpus) for `prove-batch`."""
    items: list[dict[str, Any]] = []
    scanned = 0
    if not workbook_path.exists():
        return items, workbook_cursor, 0

    with workbook_path.open("r", encoding="utf-8", errors="ignore") as fh:
        # Advance to cursor cleanly
        for _ in range(workbook_cursor):
            if not fh.readline():
                workbook_cursor = 0
                fh.seek(0)
                break
        line_cursor = workbook_cursor
        while len(items) < max_items and scanned < max_items * 8:
            line = fh.readline()
            if not line:
                line_cursor = 0
                break
            line_cursor += 1
            scanned += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fg = rec.get("formal_goal", "")
            item = _lean_goal_to_batch_item(
                fg,
                rec.get("record_id", f"wb_{line_cursor}"),
                "lean_workbook",
            )
            if item is not None:
                items.append(item)
    return items, line_cursor, scanned


def inspect_nas_and_tkg_feeds(tkg_path: Path, tkg_cursor: int) -> dict[str, Any]:
    """Non-blocking inventory of `theorem_tkg.sqlite` & NAS DeepMind formal math benchmarks."""
    tkg_total = 0
    tkg_sample: list[str] = []
    next_cursor = tkg_cursor
    if tkg_path.exists():
        try:
            con = sqlite3.connect(f"file:{tkg_path}?mode=ro", uri=True)
            cur = con.cursor()
            tkg_total = int(cur.execute("SELECT COUNT(*) FROM theorems").fetchone()[0])
            if tkg_total > 0:
                offset = tkg_cursor % tkg_total
                rows = cur.execute(
                    "SELECT theorem_id, paper_id, kind FROM theorems LIMIT 5 OFFSET ?", (offset,)
                ).fetchall()
                tkg_sample = [f"{r[1]}:{r[2]}:{r[0]}" for r in rows]
                next_cursor = (offset + len(rows)) % tkg_total
            con.close()
        except Exception:
            pass

    nas_available = [d.name for d in NAS_FORMAL_DIRS if d.exists()]
    return {
        "theorem_tkg_total": tkg_total,
        "theorem_tkg_next_cursor": next_cursor,
        "theorem_tkg_window": tkg_sample,
        "nas_formal_datasets_available": nas_available,
    }


def _execute_single_microcycle(
    bin_path: Path,
    amdb_path: Path,
    discoveries_path: Path,
    exports_dir: Path,
    sft_out_path: Path,
    neg_rlvr_out_path: Path,
    cliff_prm_out_path: Path,
    cross_domain_sft_out_path: Path,
    seen: set[str],
    seen_prms: set[str],
    seed: int,
    synth_difficulty: int,
    workbook_path: Path,
    workbook_cursor: int,
    ext_batch_size: int,
    ts_et: str,
) -> dict[str, Any]:
    cycle = _run_json([str(bin_path), "rsi-cycle", str(amdb_path), str(seed), str(synth_difficulty)])
    if int(cycle.get("wrong_acc", 1)) != 0:
        raise RuntimeError(f"SOUNDNESS GATE FAILURE: wrong_acc={cycle.get('wrong_acc')}")

    all_records = list(cycle.get("discoveries", []))
    all_cliff_prms = list(cycle.get("cliff_prms", []))
    ext_items, next_wb_cursor, wb_scanned = harvest_external_batch(
        workbook_path, workbook_cursor, ext_batch_size
    )
    ext_batch_summary: dict[str, Any] = {
        "submitted": len(ext_items),
        "scanned": wb_scanned,
        "proved": 0,
        "disproved": 0,
    }

    if ext_items:
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            for it in ext_items:
                clean = {k: v for k, v in it.items() if not k.startswith("_")}
                tf.write(json.dumps(clean) + "\n")
            tf_path = Path(tf.name)
        try:
            b_res = _run_json([str(bin_path), "prove-batch", str(tf_path), str(amdb_path)])
            if int(b_res.get("wrong_acc", 1)) != 0:
                raise RuntimeError("PROVE-BATCH SOUNDNESS GATE FAILURE: wrong_acc != 0")
            ext_batch_summary["proved"] = int(b_res.get("proved", 0))
            ext_batch_summary["disproved"] = int(b_res.get("disproved", 0))
            ext_batch_summary["wall_ms"] = b_res.get("wall_ms", 0.0)
            all_records.extend(b_res.get("results", []))
            all_cliff_prms.extend(b_res.get("cliff_prms", []))
        finally:
            try:
                tf_path.unlink()
            except OSError:
                pass

    new_discoveries = 0
    new_sft = 0
    new_neg_rlvr = 0
    new_cliff_prms = 0
    new_cross_domain_sft = 0

    with (
        discoveries_path.open("a", encoding="utf-8") as disc_fh,
        sft_out_path.open("a", encoding="utf-8") as sft_fh,
        neg_rlvr_out_path.open("a", encoding="utf-8") as neg_fh,
        cliff_prm_out_path.open("a", encoding="utf-8") as prm_fh,
        cross_domain_sft_out_path.open("a", encoding="utf-8") as xdom_fh,
    ):
        for d in all_records:
            key = f"{d.get('id', '')}::{d.get('cert_digest', '')}"
            if key in seen:
                continue
            seen.add(key)
            rec = {**d, "ts_et": ts_et, "cycle_seed": seed}
            disc_fh.write(json.dumps(rec, sort_keys=True) + "\n")
            new_discoveries += 1

            lean_src = d.get("lean4_export")
            if lean_src:
                safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in d.get("id", "thm"))
                (exports_dir / f"{safe}.lean").write_text(lean_src, encoding="utf-8")

            # OS-I9 taint-gated positive SFT harvest (filtered by arXiv 2609.28603 interestingness > 0)
            if (
                d.get("layer0_verified")
                and d.get("non_trivial")
                and float(d.get("interestingness_score", 0.5)) >= 0.35
                and d.get("kind") in ("THEOREM_PROVED", "CRYPTO_HOLE_FOUND", "METAL_CERTIFIED")
            ):
                sft_rec = {
                    "schema": "axon.math.frontier_sft/2",
                    "domain": d.get("domain"),
                    "kind": d.get("kind"),
                    "id": d.get("id"),
                    "goal_statement": d.get("statement"),
                    "statement_sha256": d.get("statement_sha256"),
                    "interestingness_score": d.get("interestingness_score"),
                    "verified_method": d.get("method"),
                    "cert_digest": d.get("cert_digest"),
                    "witness": d.get("witness"),
                    "lean4_export": lean_src,
                    "taint": "verified_clean_layer0",
                    "sha256": hashlib.sha256(key.encode()).hexdigest(),
                    "ts_et": ts_et,
                }
                sft_fh.write(json.dumps(sft_rec, sort_keys=True) + "\n")
                new_sft += 1

                # U4 Cross-Domain Transfer SFT (Evolution Fine-Tuning arXiv:2606.29082):
                # Math <-> @metal / Crypto / AI Arch verified theorem+kernel transfer pairs!
                if d.get("domain") in ("axon_metal", "cyber_crypto", "frontier_math", "ai_arch"):
                    xdom_rec = {
                        "schema": "axon.math.cross_domain_sft/1",
                        "paper_ref": "arXiv:2606.29082",
                        "source_domain": d.get("domain"),
                        "transfer_targets": ["axon_compiler", "axon_metal", "cyber_crypto", "ai_arch"],
                        "kind": d.get("kind"),
                        "id": d.get("id"),
                        "goal_statement": d.get("statement"),
                        "statement_sha256": d.get("statement_sha256"),
                        "verified_method": d.get("method"),
                        "cert_digest": d.get("cert_digest"),
                        "witness": d.get("witness"),
                        "taint": "verified_clean_layer0_cross_domain",
                        "ts_et": ts_et,
                    }
                    xdom_fh.write(json.dumps(xdom_rec, sort_keys=True) + "\n")
                    new_cross_domain_sft += 1

            # Negative-Only One-Sided Verifiable Rewards (arXiv 2611.17287) from O1 exact counterexamples!
            if d.get("kind") in ("CONJECTURE_DISPROVED", "CRYPTO_HOLE_FOUND") and d.get("witness"):
                neg_rec = {
                    "schema": "axon.math.negative_only_rlvr/1",
                    "paper_ref": "arXiv:2611.17287",
                    "domain": d.get("domain"),
                    "id": d.get("id"),
                    "falsified_statement": d.get("statement"),
                    "statement_sha256": d.get("statement_sha256"),
                    "exact_counterexample": d.get("witness"),
                    "reward": -1.0,
                    "taint": "verified_o1_counterexample",
                    "ts_et": ts_et,
                }
                neg_fh.write(json.dumps(neg_rec, sort_keys=True) + "\n")
                new_neg_rlvr += 1

        # U1 First-Mistake Step-Level Process Reward Model harvest (Cliff arXiv:2609.02817 / FAPO 2510.22543)
        for prm in all_cliff_prms:
            pkey = (
                f"{prm.get('conjecture_name', '')}::"
                f"{prm.get('statement_sha256', '')}::"
                f"{prm.get('first_mistake_perspective', '')}"
            )
            if pkey in seen_prms:
                continue
            seen_prms.add(pkey)
            prm_rec = {
                "schema": "axon.math.cliff_prm/1",
                "paper_ref": "arXiv:2609.02817",
                **prm,
                "cycle_seed": seed,
                "ts_et": ts_et,
            }
            prm_fh.write(json.dumps(prm_rec, sort_keys=True) + "\n")
            new_cliff_prms += 1

    synth_metrics = cycle.get("synth_metrics", {})
    next_difficulty = int(synth_metrics.get("next_difficulty_level", synth_difficulty))
    horizon_novel = int(cycle.get("horizon_novel_discoveries", 0))

    return {
        "cycle": cycle,
        "ext_batch": ext_batch_summary,
        "next_wb_cursor": next_wb_cursor,
        "next_difficulty": next_difficulty,
        "horizon_novel": horizon_novel,
        "new_discoveries": new_discoveries,
        "new_sft": new_sft,
        "new_neg_rlvr": new_neg_rlvr,
        "new_cliff_prms": new_cliff_prms,
        "new_cross_domain_sft": new_cross_domain_sft,
    }


def update_daily_snapshot(snapshots_dir: Path, entry: dict[str, Any], is_cooldown_skip: bool = False) -> None:
    if not snapshots_dir.exists():
        snapshots_dir.mkdir(parents=True, exist_ok=True)

    date_et = str(entry.get("date_et", datetime.now(ET_TZ).strftime("%Y-%m-%d")))
    ts_et = str(entry.get("ts_et", datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")))
    snap_path = snapshots_dir / f"{date_et}.json"
    if snap_path.exists():
        try:
            current = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            current = {}
    else:
        current = {
            "runs_today": 0, "boost_runs": 0, "cruise_runs": 0, "cooldown_skips": 0,
            "first_ts_et": ts_et, "last_ts_et": ts_et, "max_total_unique_discoveries": 0,
            "discoveries_added_today": 0, "sft_added_today": 0, "neg_rlvr_added_today": 0,
            "cliff_prm_added_today": 0, "cross_domain_sft_added_today": 0, "horizon_novel_today": 0,
            "max_synth_difficulty": 0, "avg_checks_per_sec": 0.0, "best_checks_per_sec": 0.0,
            "min_o1_falsify_avg_ms": 10000.0, "avg_cold_amdb_load_ms": 0.0, "total_wrong_acc": 0,
            "domain_counts_latest": {}, "perspective_wins_latest": {}
        }

    current["runs_today"] = int(current.get("runs_today", 0)) + 1
    current["last_ts_et"] = ts_et

    if is_cooldown_skip:
        current["cooldown_skips"] = int(current.get("cooldown_skips", 0)) + 1
    else:
        mode = str(entry.get("scheduler_mode", "CRUISE"))
        if mode == "BOOST":
            current["boost_runs"] = int(current.get("boost_runs", 0)) + 1
        else:
            current["cruise_runs"] = int(current.get("cruise_runs", 0)) + 1

        current["max_total_unique_discoveries"] = max(
            int(current.get("max_total_unique_discoveries", 0)), int(entry.get("total_unique_discoveries", 0))
        )
        current["discoveries_added_today"] += int(entry.get("new_discoveries_logged", 0))
        current["sft_added_today"] += int(entry.get("new_sft_harvested", 0))
        current["neg_rlvr_added_today"] += int(entry.get("new_neg_only_rlvr_harvested", 0))
        current["cliff_prm_added_today"] += int(entry.get("cliff_prm_harvested", 0))
        current["cross_domain_sft_added_today"] += int(entry.get("cross_domain_sft_harvested", 0))
        current["horizon_novel_today"] += int(entry.get("horizon_novel_discoveries", 0))
        current["max_synth_difficulty"] = max(int(current.get("max_synth_difficulty", 0)), int(entry.get("synth_difficulty", 0)))
        current["total_wrong_acc"] += int(entry.get("wrong_acc", 0))

        if entry.get("domain_counts_last_cycle"):
            current["domain_counts_latest"] = entry["domain_counts_last_cycle"]
        if entry.get("perspective_wins_last_cycle"):
            current["perspective_wins_latest"] = entry["perspective_wins_last_cycle"]

        bench = entry.get("bench") or {}
        if isinstance(bench, dict):
            cps = float(bench.get("checks_per_sec", 0.0))
            current["avg_checks_per_sec"] = round((current["avg_checks_per_sec"] * (current["runs_today"] - 1) + cps) / current["runs_today"], 2)
            current["best_checks_per_sec"] = max(float(current.get("best_checks_per_sec", 0.0)), cps)
            o1_ms = float(bench.get("o1_falsify_avg_ms", 10000.0))
            current["min_o1_falsify_avg_ms"] = min(float(current.get("min_o1_falsify_avg_ms", 10000.0)), o1_ms)
            current["avg_cold_amdb_load_ms"] = float(bench.get("cold_amdb_load_ms", 0.0))

    _save_json_atomic(snap_path, current)

    # Rebuild daily_snapshots.jsonl and daily_snapshots.csv
    snaps = []
    date_glob = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].json"
    for f in sorted(snapshots_dir.glob(date_glob)):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
            s["date_et"] = f.stem
            snaps.append(s)
        except Exception:
            pass
    snaps.sort(key=lambda x: str(x.get("date_et", "")))

    jsonl_path = snapshots_dir / "daily_snapshots.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for s in snaps:
            fh.write(json.dumps(s, sort_keys=True) + "\n")

    csv_path = snapshots_dir / "daily_snapshots.csv"
    if snaps:
        fields = sorted(set().union(*[d.keys() for d in snaps]))
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for s in snaps:
                writer.writerow(s)


def generate_trend_report(snapshots_dir: Path, history_path: Path, md_out: Path, html_out: Path) -> dict[str, Any]:
    snaps = []
    if snapshots_dir.exists():
        date_glob = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].json"
        for f in sorted(snapshots_dir.glob(date_glob)):
            try:
                s = json.loads(f.read_text(encoding="utf-8"))
                s["date_et"] = f.stem
                snaps.append(s)
            except Exception:
                pass
    snaps.sort(key=lambda x: str(x.get("date_et", "")))

    patterns = {"active_compounding": 0, "discovery_plateau": 0, "throughput_regression": 0, "soundness_ok": 1}
    if len(snaps) >= 3:
        disc = [s.get("discoveries_added_today", 0) for s in snaps]
        cps = [s.get("best_checks_per_sec", 0.0) for s in snaps]
        if disc[-1] > 0 or disc[-2] > 0:
            patterns["active_compounding"] = 1
        if disc[-1] == 0 and disc[-2] == 0 and disc[-3] == 0:
            patterns["discovery_plateau"] = 1
        if cps[-1] < cps[-2] * 0.85:
            patterns["throughput_regression"] = 1

    # ASCII Sparkline helper
    def sparkline(vals: list[float]) -> str:
        chars = " ▁▂▃▄▅▆▇█"
        if not vals or max(vals) == min(vals):
            return "_" * len(vals) if vals else ""
        return "".join(chars[int((v - min(vals)) / (max(vals) - min(vals)) * 8)] for v in vals)

    md_lines = ["# Axon Math Frontier RSI Trend Report", ""]
    md_lines.append(f"| Date | Mode | New Discoveries | SFT Harvested | Diagnostics |")
    md_lines.append(f"|---|---|---|---|---|")
    for s in snaps:
        md_lines.append(f"| {s['date_et']} | {s.get('scheduler_mode', 'N/A')} | {s.get('discoveries_added_today', 0)} | {s.get('sft_added_today', 0)} | Wrong Acc: {s.get('total_wrong_acc', 0)} |")

    cum_disc = 0
    disc_sparks = []
    for s in snaps:
        cum_disc += s.get("discoveries_added_today", 0)
        disc_sparks.append(float(cum_disc))

    throughput = [float(s.get("best_checks_per_sec", 0.0)) for s in snaps]
    md_lines.append(f"\n**Cumulative Discoveries:** `{sparkline(disc_sparks)}`")
    md_lines.append(f"**Checks/sec Throughput:** `{sparkline(throughput)}`")

    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Zero-dependency inline SVG HTML Dashboard
    html = ["<!DOCTYPE html><html><head><title>Axon Math RSI Trends</title>",
            "<style>body{font-family:sans-serif;padding:20px;background:#f4f4f9;} svg{background:#fff;border:1px solid #ccc;margin:10px;}</style></head><body>",
            "<h1>Axon Math Frontier RSI Trends</h1>", "<svg width='600' height='200'>"]
    if len(disc_sparks) >= 2:
        x_step = 580 / max(1, len(disc_sparks) - 1)
        max_d = max(disc_sparks) or 1
        pts = " ".join(f"{10 + i * x_step:.1f},{190 - (d / max_d) * 180:.1f}" for i, d in enumerate(disc_sparks))
        html.append(f"<text x='10' y='20' font-size='14'>Cumulative Discoveries</text><polyline points='{pts}' fill='none' stroke='blue' stroke-width='2' /></svg>")
    html.append("</body></html>")
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text("\n".join(html), encoding="utf-8")

    return {"patterns": patterns, "snapshots_count": len(snaps)}


def run_adaptive_daemon(
    amdb_path: Path,
    discoveries_path: Path,
    exports_dir: Path,
    receipt_path: Path,
    local_receipt_path: Path,
    sched_state_path: Path,
    sft_out_path: Path,
    neg_rlvr_out_path: Path,
    cliff_prm_out_path: Path = DEFAULT_CLIFF_PRM_OUT,
    cross_domain_sft_out_path: Path = DEFAULT_CROSS_DOMAIN_SFT_OUT,
    workbook_path: Path = LEAN_WORKBOOK_SFT,
    tkg_path: Path = THEOREM_TKG_SQLITE,
    seed: int | None = None,
    max_burst: int = 5,
    run_bench: bool = True,
    force: bool = False,
    history_ledger_path: Path = DEFAULT_HISTORY_LEDGER,
    forge_history_ledger_path: Path = DEFAULT_FORGE_HISTORY_LEDGER,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    trend_md_out: Path = DEFAULT_TREND_MD,
    trend_html_out: Path = DEFAULT_TREND_HTML,
    generate_report: bool = False,
) -> dict[str, Any]:
    for p in (
        amdb_path,
        discoveries_path,
        receipt_path,
        local_receipt_path,
        sched_state_path,
        sft_out_path,
        neg_rlvr_out_path,
        cliff_prm_out_path,
        cross_domain_sft_out_path,
        history_ledger_path,
        forge_history_ledger_path,
        trend_md_out,
        trend_html_out,
    ):
        _guard_not_frozen(p)

    t0 = time.perf_counter()
    now_epoch = time.time()
    ts_et = datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    sched = _load_sched_state(sched_state_path)

    # COOLDOWN fast-exit (< 5 ms, zero wasted CPU when exhausted!)
    if not force and sched["mode"] == "COOLDOWN" and now_epoch < float(sched["cooldown_until_epoch"]):
        sched["total_cooldown_skips"] = int(sched["total_cooldown_skips"]) + 1
        _save_json_atomic(sched_state_path, sched)
        remaining_s = round(float(sched["cooldown_until_epoch"]) - now_epoch, 1)
        skip_rec = {
            "schema": SCHEMA,
            "ts_et": ts_et,
            "date_et": datetime.now(ET_TZ).strftime("%Y-%m-%d"),
            "scheduler_mode": "COOLDOWN_SKIP",
            "cooldown_remaining_s": remaining_s,
            "consecutive_zero_yield": sched["consecutive_zero_yield"],
            "wrong_acc": 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        for led in (history_ledger_path, forge_history_ledger_path):
            try:
                led.parent.mkdir(parents=True, exist_ok=True)
                with led.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(skip_rec) + "\n")
            except OSError:
                pass
        update_daily_snapshot(snapshots_dir, skip_rec, is_cooldown_skip=True)
        return skip_rec

    bin_path = find_axon_proof_bin()
    for d in (
        amdb_path.parent,
        discoveries_path.parent,
        exports_dir,
        receipt_path.parent,
        local_receipt_path.parent,
        sft_out_path.parent,
        neg_rlvr_out_path.parent,
        cliff_prm_out_path.parent,
        cross_domain_sft_out_path.parent,
    ):
        d.mkdir(parents=True, exist_ok=True)

    if not amdb_path.exists():
        _run_json([str(bin_path), "init-db", str(amdb_path)])

    seen = _load_seen_keys(discoveries_path)
    seen_prms = _load_seen_prm_keys(cliff_prm_out_path)
    base_seed = seed if seed is not None else int(now_epoch)
    wb_cursor = int(sched.get("workbook_cursor", 0))
    synth_difficulty = int(sched.get("synth_difficulty", 2))

    # Adaptive burst loop: keep bursting while new verified discoveries or neg-only RLVR arrive!
    microcycles_run = 0
    total_new_disc = 0
    total_new_sft = 0
    total_new_neg = 0
    total_new_cliff_prm = 0
    total_new_cross_sft = 0
    total_horizon_novel = 0
    last_cycle: dict[str, Any] = {}
    last_ext: dict[str, Any] = {}

    for step_idx in range(max(1, max_burst)):
        # Scale external batch size up during BOOST bursts (64 -> 128 -> 192)
        batch_sz = 64 if step_idx == 0 else min(192, 64 * (step_idx + 1))
        mc = _execute_single_microcycle(
            bin_path=bin_path,
            amdb_path=amdb_path,
            discoveries_path=discoveries_path,
            exports_dir=exports_dir,
            sft_out_path=sft_out_path,
            neg_rlvr_out_path=neg_rlvr_out_path,
            cliff_prm_out_path=cliff_prm_out_path,
            cross_domain_sft_out_path=cross_domain_sft_out_path,
            seen=seen,
            seen_prms=seen_prms,
            seed=base_seed + step_idx,
            synth_difficulty=synth_difficulty,
            workbook_path=workbook_path,
            workbook_cursor=wb_cursor,
            ext_batch_size=batch_sz,
            ts_et=ts_et,
        )
        microcycles_run += 1
        wb_cursor = mc["next_wb_cursor"]
        synth_difficulty = mc["next_difficulty"]
        last_cycle = mc["cycle"]
        last_ext = mc["ext_batch"]
        step_yield = mc["new_discoveries"] + mc["new_neg_rlvr"] + mc["new_cliff_prms"]
        total_new_disc += mc["new_discoveries"]
        total_new_sft += mc["new_sft"]
        total_new_neg += mc["new_neg_rlvr"]
        total_new_cliff_prm += mc["new_cliff_prms"]
        total_new_cross_sft += mc["new_cross_domain_sft"]
        total_horizon_novel += mc["horizon_novel"]

        # Stop bursting immediately once yield hits 0!
        if step_yield == 0:
            break

    # Update Adaptive Scheduler state (BOOST / CRUISE / COOLDOWN)
    total_yield = total_new_disc + total_new_neg + total_new_cliff_prm
    sched["total_runs"] = int(sched["total_runs"]) + 1
    sched["workbook_cursor"] = wb_cursor
    sched["synth_difficulty"] = synth_difficulty
    sched["last_yield"] = total_yield
    sched["total_neg_only_rlvr"] = int(sched["total_neg_only_rlvr"]) + total_new_neg
    sched["total_cliff_prms"] = int(sched["total_cliff_prms"]) + total_new_cliff_prm
    sched["total_cross_domain_sft"] = int(sched["total_cross_domain_sft"]) + total_new_cross_sft
    sched["total_horizon_novel"] = int(sched["total_horizon_novel"]) + total_horizon_novel

    if total_yield > 0:
        sched["mode"] = "BOOST"
        sched["consecutive_zero_yield"] = 0
        sched["cooldown_until_epoch"] = 0.0
        sched["total_burst_microcycles"] = int(sched["total_burst_microcycles"]) + microcycles_run
    else:
        cz = int(sched["consecutive_zero_yield"]) + 1
        sched["consecutive_zero_yield"] = cz
        if cz >= 3:
            sched["mode"] = "COOLDOWN"
            idx = min(cz - 3, len(COOLDOWN_SCHEDULE_S) - 1)
            sched["cooldown_until_epoch"] = now_epoch + COOLDOWN_SCHEDULE_S[idx]
            # Novelty injection: jump workbook cursor forward to escape local dry patches
            sched["workbook_cursor"] = (wb_cursor + 250) % 38037
        else:
            sched["mode"] = "CRUISE"
            sched["cooldown_until_epoch"] = 0.0

    feeds = inspect_nas_and_tkg_feeds(tkg_path, int(sched.get("arxiv_tkg_cursor", 0)))
    sched["arxiv_tkg_cursor"] = feeds["theorem_tkg_next_cursor"]
    _save_json_atomic(sched_state_path, sched)

    bench_report = _run_json([str(bin_path), "bench", str(amdb_path)]) if run_bench else None
    if bench_report and int(bench_report.get("wrong_acc", 1)) != 0:
        raise RuntimeError(f"BENCH SOUNDNESS GATE FAILURE: wrong_acc={bench_report.get('wrong_acc')}")

    summary = {
        "schema": SCHEMA,
        "ts_et": ts_et,
        "date_et": datetime.now(ET_TZ).strftime("%Y-%m-%d"),
        "axon_proof_bin": str(bin_path),
        "scheduler_mode": sched["mode"],
        "synth_difficulty": synth_difficulty,
        "microcycles_executed": microcycles_run,
        "consecutive_zero_yield": sched["consecutive_zero_yield"],
        "cooldown_until_epoch": sched["cooldown_until_epoch"],
        "amdb_path": str(amdb_path),
        "amdb_decls": last_cycle.get("amdb_decls"),
        "amdb_merkle_root": last_cycle.get("amdb_merkle_root"),
        "coherence_ok": last_cycle.get("coherence_ok"),
        "theorems_proved_last_cycle": last_cycle.get("theorems_proved"),
        "conjectures_disproved_last_cycle": last_cycle.get("conjectures_disproved"),
        "crypto_holes_found_last_cycle": last_cycle.get("crypto_holes_found"),
        "metal_bundles_certified_last_cycle": last_cycle.get("metal_bundles_certified"),
        "vacuous_rejected_last_cycle": last_cycle.get("vacuous_rejected"),
        "synth_metrics_last_cycle": last_cycle.get("synth_metrics"),
        "perspective_wins_last_cycle": last_cycle.get("perspective_wins"),
        "domain_counts_last_cycle": last_cycle.get("domain_counts"),
        "external_batch_last": last_ext,
        "feeds": feeds,
        "horizon_novel_discoveries": total_horizon_novel,
        "new_discoveries_logged": total_new_disc,
        "total_unique_discoveries": len(seen),
        "new_sft_harvested": total_new_sft,
        "new_neg_only_rlvr_harvested": total_new_neg,
        "cliff_prm_harvested": total_new_cliff_prm,
        "cross_domain_sft_harvested": total_new_cross_sft,
        "wrong_acc": 0,
        "bench": bench_report,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if bench_report:
        summary["checks_per_sec"] = float(bench_report.get("checks_per_sec", 0.0))
        summary["o1_falsify_avg_ms"] = float(bench_report.get("o1_falsify_avg_ms", 0.0))
        summary["o1_falsify_recall_pct"] = float(bench_report.get("o1_falsify_recall_pct", 0.0))
        summary["cold_amdb_load_ms"] = float(bench_report.get("cold_amdb_load_ms", 0.0))

    _save_json_atomic(receipt_path, summary)
    _save_json_atomic(local_receipt_path, summary)

    # Append compact telemetry to history ledgers
    for led in (history_ledger_path, forge_history_ledger_path):
        try:
            led.parent.mkdir(parents=True, exist_ok=True)
            with led.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(summary, sort_keys=True) + "\n")
        except OSError:
            pass

    # Update daily snapshot file & rebuild indexes
    update_daily_snapshot(snapshots_dir, summary)

    if generate_report:
        generate_trend_report(snapshots_dir, history_ledger_path, trend_md_out, trend_html_out)

    return summary


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Create a small synthetic workbook feed (both true and false goals!)
        wb = root / "wb.jsonl"
        wb.write_text(
            "\n".join(
                [
                    json.dumps({"record_id": "t1", "formal_goal": "theorem wb_amgm (a b : Real) : (a + b) ^ 2 >= 4 * a * b"}),
                    json.dumps({"record_id": "t2", "formal_goal": "theorem wb_false (a b : Real) : a ^ 2 + b ^ 2 >= 3 * a * b"}),
                    json.dumps({"record_id": "t3", "formal_goal": "theorem wb_ring (x y : Int) : (x + y) ^ 2 = x ^ 2 + 2 * x * y + y ^ 2"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        h_led = root / "hist.jsonl"
        f_led = root / "forge_hist.jsonl"
        s_dir = root / "snaps"
        m_out = root / "trend.md"
        html_out = root / "trend.html"

        # Run 1: must enter BOOST and burst >1 microcycle!
        rep1 = run_adaptive_daemon(
            amdb_path=root / "test.amdb",
            discoveries_path=root / "discoveries.jsonl",
            exports_dir=root / "exports",
            receipt_path=root / "receipt.json",
            local_receipt_path=root / "local_receipt.json",
            sched_state_path=root / "sched.json",
            sft_out_path=root / "sft.jsonl",
            neg_rlvr_out_path=root / "neg_rlvr.jsonl",
            cliff_prm_out_path=root / "cliff_prm.jsonl",
            cross_domain_sft_out_path=root / "cross_sft.jsonl",
            workbook_path=wb,
            tkg_path=root / "nonexistent.sqlite",
            seed=1,
            max_burst=3,
            run_bench=True,
            history_ledger_path=h_led,
            forge_history_ledger_path=f_led,
            snapshots_dir=s_dir,
            trend_md_out=m_out,
            trend_html_out=html_out,
            generate_report=True,
        )
        assert rep1["wrong_acc"] == 0
        assert rep1["scheduler_mode"] == "BOOST"
        assert rep1["microcycles_executed"] >= 2
        assert rep1["new_neg_only_rlvr_harvested"] >= 2
        assert rep1["cliff_prm_harvested"] >= 1
        assert rep1["cross_domain_sft_harvested"] >= 1
        assert rep1["horizon_novel_discoveries"] >= 5
        assert rep1["bench"]["o1_falsify_recall_pct"] == 100.0
        assert h_led.exists()
        assert f_led.exists()

        # Force exhaustion simulation (3 zero-yield runs -> COOLDOWN -> COOLDOWN_SKIP)
        st = _load_sched_state(root / "sched.json")
        st["mode"] = "COOLDOWN"
        st["consecutive_zero_yield"] = 3
        st["cooldown_until_epoch"] = time.time() + 1800
        _save_json_atomic(root / "sched.json", st)
        rep_skip = run_adaptive_daemon(
            amdb_path=root / "test.amdb",
            discoveries_path=root / "discoveries.jsonl",
            exports_dir=root / "exports",
            receipt_path=root / "receipt.json",
            local_receipt_path=root / "local_receipt.json",
            sched_state_path=root / "sched.json",
            sft_out_path=root / "sft.jsonl",
            neg_rlvr_out_path=root / "neg_rlvr.jsonl",
            cliff_prm_out_path=root / "cliff_prm.jsonl",
            cross_domain_sft_out_path=root / "cross_sft.jsonl",
            workbook_path=wb,
            tkg_path=root / "nonexistent.sqlite",
            seed=1,
            max_burst=2,
            run_bench=False,
            history_ledger_path=h_led,
            forge_history_ledger_path=f_led,
            snapshots_dir=s_dir,
        )
        assert rep_skip["scheduler_mode"] == "COOLDOWN_SKIP"
        assert rep_skip["wall_ms"] < 100.0

        # Verify trends & snapshots outputs
        assert (s_dir / "daily_snapshots.jsonl").exists()
        assert (s_dir / "daily_snapshots.csv").exists()
        assert m_out.exists() and len(m_out.read_text(encoding="utf-8")) > 0
        assert html_out.exists() and "<svg" in html_out.read_text(encoding="utf-8")

        print(json.dumps({"self_test": "PASS", "boost_run": rep1, "cooldown_skip": rep_skip}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Frontier Math Adaptive Continuous RSI Engine")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test (BOOST + COOLDOWN_SKIP)")
    ap.add_argument("--seed", type=int, default=None, help="Deterministic base cycle seed")
    ap.add_argument("--max-burst", type=int, default=5, help="Max consecutive burst micro-cycles when learning is high")
    ap.add_argument("--no-bench", action="store_true", help="Skip FrontierMathBench")
    ap.add_argument("--force", action="store_true", help="Bypass COOLDOWN window for manual run")
    ap.add_argument("--report", action="store_true", help="Generate Markdown + SVG trend dashboard report at run completion")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    rep = run_adaptive_daemon(
        amdb_path=DEFAULT_AMDB,
        discoveries_path=DEFAULT_DISCOVERIES,
        exports_dir=DEFAULT_EXPORTS_DIR,
        receipt_path=DEFAULT_RECEIPT,
        local_receipt_path=DEFAULT_LOCAL_RECEIPT,
        sched_state_path=DEFAULT_SCHED_STATE,
        sft_out_path=DEFAULT_SFT_OUT,
        neg_rlvr_out_path=DEFAULT_NEG_RLVR_OUT,
        cliff_prm_out_path=DEFAULT_CLIFF_PRM_OUT,
        cross_domain_sft_out_path=DEFAULT_CROSS_DOMAIN_SFT_OUT,
        seed=args.seed,
        max_burst=args.max_burst,
        run_bench=not args.no_bench,
        force=args.force,
        history_ledger_path=DEFAULT_HISTORY_LEDGER,
        forge_history_ledger_path=DEFAULT_FORGE_HISTORY_LEDGER,
        snapshots_dir=DEFAULT_SNAPSHOTS_DIR,
        trend_md_out=DEFAULT_TREND_MD,
        trend_html_out=DEFAULT_TREND_HTML,
        generate_report=args.report,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
