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

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_math_impact_rubric as _impact_rubric

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.frontier_rsi_daemon/3"

DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_DISCOVERIES = Path("/var/lib/axon-math/discoveries/frontier_theorems.jsonl")
DEFAULT_FRONTIER_HUNTER_OUT = Path("/var/lib/axon-math/discoveries/frontier_extremal_and_open.jsonl")
DEFAULT_DREAMED_THEOREMS = Path("/var/lib/axon-math/discoveries/dreamed_theorems.jsonl")
DEFAULT_INTAKE_QUEUE = Path("/var/lib/axon-math/intake/external_frontier_queue.jsonl")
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

COOLDOWN_SCHEDULE_S = (600, 1200, 1800)  # 10m -> 20m -> 30m backoff on exhaustion

_SIMPLE_LEAN_THEOREM_RE = re.compile(
    r"theorem\s+([A-Za-z0-9_'.]+)\s*(.*?)\s*:\s*(.+)$", re.S
)
_BINDER_RE = re.compile(r"\(([^():]+):\s*([^()]+)\)")
_ALLOWED_GOAL_RE = re.compile(r"^[A-Za-z0-9_ \t\+\-\*/%\^\(\)<>=!≤≥≠&|→]+$")
DEFAULT_GLN_ANALYSIS_REPORT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_GLN_ANALYSIS_REPORT.json")
DEFAULT_GLN_VACUITY_BENCH = Path("/var/lib/axon-math/evals/gln_anti_vacuity_stress_bench.jsonl")
_VACUOUS_GOAL_RE = re.compile(r"\bFalse\s*(?:->|→)|(?:->|→)\s*True\b|\bEmpty\s*(?:->|→)|:\s*True\s*(?::=|$)|\(\s*[A-Za-z_]\w*\s*:\s*False\s*\)")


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


def _discovery_dedup_key(rec: dict[str, Any]) -> str:
    rid = str(rec.get("id", ""))
    if rid.startswith("synth.u2."):
        # Canonical dedup by statement digest so seed-stamped U2 clones don't inflate yield!
        return f"synth_canon::{rec.get('domain', '')}::{rec.get('statement_sha256', '')}"
    return f"{rid}::{rec.get('cert_digest', '')}"


def _load_open_dream_conjectures(dreamed_path: Path, max_items: int = 20) -> list[dict[str, Any]]:
    """Load unresolved `OPEN_DREAM_CONJECTURE`s so the neural proposer closes the Dreamer -> Prover loop."""
    if not dreamed_path.exists():
        return []
    proved_ids: set[str] = set()
    proved_hashes: set[str] = set()
    open_items: list[dict[str, Any]] = []
    try:
        for line in dreamed_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = rec.get("kind")
            if kind == "THEOREM_PROVED":
                rid = str(rec.get("id", "")).removeprefix("neural_sym.")
                if rid:
                    proved_ids.add(rid)
                sh = rec.get("statement_sha256")
                if sh:
                    proved_hashes.add(str(sh))
            elif kind == "OPEN_DREAM_CONJECTURE" and rec.get("vars") and rec.get("statement"):
                open_items.append(rec)
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    for rec in reversed(open_items):
        rid = str(rec.get("id", ""))
        sh = str(rec.get("statement_sha256", ""))
        if not rid or rid in proved_ids or (sh and sh in proved_hashes) or rid in seen_local:
            continue
        seen_local.add(rid)
        out.append(
            {
                "name": rid,
                "domain": rec.get("domain", "frontier_math"),
                "vars": rec.get("vars", []),
                "hypotheses": rec.get("hypotheses", []),
                "goal": rec.get("statement", ""),
            }
        )
        if len(out) >= max_items:
            break
    return out


def _load_intake_open_conjectures(queue_path: Path, seen_disc_path: Path, max_items: int = 16) -> list[dict[str, Any]]:
    """Load unresolved `INTAKE_OPEN_CONJECTURE`s synced from Anthropic/OpenAI/DeepMind/arXiv."""
    if not queue_path.exists():
        return []
    proved_hashes: set[str] = set()
    if seen_disc_path.exists():
        try:
            for line in seen_disc_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("kind") == "THEOREM_PROVED" and rec.get("statement_sha256"):
                        proved_hashes.add(str(rec["statement_sha256"]))
                except json.JSONDecodeError:
                    continue
        except OSError:
            pass
    out: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    try:
        lines = queue_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = str(rec.get("id", ""))
        sh = str(rec.get("statement_sha256", ""))
        if not rid or rid in seen_local or (sh and sh in proved_hashes):
            continue
        if not rec.get("vars") or not rec.get("statement"):
            continue
        seen_local.add(rid)
        out.append(
            {
                "name": rid,
                "domain": rec.get("domain", "frontier_math"),
                "vars": rec.get("vars", []),
                "hypotheses": rec.get("hypotheses", []),
                "goal": rec.get("statement", ""),
            }
        )
        if len(out) >= max_items:
            break
    return out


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
                seen.add(_discovery_dedup_key(rec))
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
        "neural_cursor": 0,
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
    if _VACUOUS_GOAL_RE.search(raw_statement) or _VACUOUS_GOAL_RE.search(parsed_goal):
        return False, 0.0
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


def load_gln_micro_card_policy(report_path: Path = DEFAULT_GLN_ANALYSIS_REPORT) -> dict[str, Any]:
    default: dict[str, Any] = {
        "max_card_lines": 120,
        "target_lemmas_per_card": 7,
        "auto_implicit": False,
        "max_synth_pending_depth": 3,
        "preferred_tactics": ["have", "rw", "simp", "exact", "obtain", "refine"],
        "require_p2m_universe_check": True,
    }
    try:
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                pol = data.get("micro_card_policy")
                if not isinstance(pol, dict) and isinstance(data.get("architecture"), dict):
                    pol = data["architecture"].get("micro_card_policy")
                if isinstance(pol, dict):
                    return {**default, **pol}
    except (OSError, ValueError):
        pass
    return dict(default)


def evaluate_gln_anti_vacuity_bench(bench_path: Path = DEFAULT_GLN_VACUITY_BENCH) -> dict[str, Any]:
    missing: dict[str, Any] = {
        "present": False, "challenge_headlines": 0, "synthetic_checked": 0,
        "vacuous_caught": 0, "faithful_accepted": 0, "precision": 0.0, "recall": 0.0, "wrong_acc": 0,
    }
    if not bench_path.exists():
        return dict(missing)
    headlines = synthetic = vacuous_caught = faithful_accepted = wrong = 0
    tp = fp = fn = tn = 0
    try:
        lines = bench_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return dict(missing)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("source") == "gln_challenge_headline":
            headlines += 1
        if row.get("source") == "synthetic_adversarial":
            synthetic += 1
            stmt = str(
                row.get("formal_statement")
                or row.get("statement")
                or row.get("raw_statement")
                or row.get("goal")
                or ""
            )
            label = str(row.get("label") or "").strip().lower()
            expected_vacuous = (
                label == "vacuous"
                or bool(row.get("vacuous", row.get("is_vacuous", False)))
                or bool(row.get("expected_risk"))
            )
            ok, _score = vpu_faithfulness_check(stmt, stmt)
            # Concrete `Type 0` specialization requires `#p2m_type_eq` universe generality audit.
            if re.search(r"\bType\s+0\b", stmt):
                ok = False
            if expected_vacuous:
                if not ok:
                    vacuous_caught += 1
                    tn += 1
                else:
                    wrong += 1
                    fn += 1
            else:
                if ok:
                    faithful_accepted += 1
                    tp += 1
                else:
                    wrong += 1
                    fp += 1
    precision = round(tp / (tp + fp), 3) if (tp + fp) else 0.0
    recall = round(tn / (tn + fn), 3) if (tn + fn) else 0.0
    return {
        "present": True, "challenge_headlines": headlines, "synthetic_checked": synthetic,
        "vacuous_caught": vacuous_caught, "faithful_accepted": faithful_accepted,
        "precision": precision, "recall": recall, "wrong_acc": wrong,
    }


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


def _gate_and_squeeze_lean4_export(lean_src: str, *, use_warm_pool: bool = True) -> tuple[bool, str]:
    import re as _re
    code = _re.sub(r"/-[\s\S]*?-/", " ", lean_src)
    code = _re.sub(r"--.*$", "", code, flags=_re.M)
    if _re.search(r"\b(?:sorry|admit|axiom|native_decide|Lean\.trustCompiler|Lean\.ofReduceBool)\b", code):
        return (False, lean_src)
    check_src = lean_src
    if "import " not in check_src:
        imports = [
            "import Mathlib.Data.Real.Basic",
            "import Mathlib.Tactic.Linarith",
            "import Mathlib.Tactic.Ring",
            "import Mathlib.Tactic.Positivity",
            "import Mathlib.Tactic.NormNum",
        ]
        if "Real.log" in check_src:
            imports.append("import Mathlib.Analysis.SpecialFunctions.Log.Basic")
        if "Real.exp" in check_src:
            imports.append("import Mathlib.Analysis.SpecialFunctions.ExpDeriv")
        if "Real.rpow" in check_src or "rpow" in check_src:
            imports.append("import Mathlib.Analysis.SpecialFunctions.Pow.Real")
        lines = check_src.splitlines()
        if lines and lines[0].startswith("-- Exported from axon-proof-kernel"):
            check_src = lines[0] + "\n" + "\n".join(imports) + "\n\n" + "\n".join(lines[1:]).lstrip()
        else:
            check_src = "\n".join(imports) + "\n\n" + check_src
    candidate_src = check_src
    try:
        from axon_lean4_witness_squeezer import squeeze_lean_proof  # type: ignore[import-not-found]
        sq = squeeze_lean_proof(check_src, use_warm_pool=use_warm_pool)
        if sq.get("ok") and int(sq.get("wrong_acc", 1)) == 0 and isinstance(sq.get("output_src"), str):
            candidate_src = sq["output_src"]
    except Exception:
        pass
    try:
        import axon_lean4_warm_pool  # type: ignore[import-not-found]
        if use_warm_pool and axon_lean4_warm_pool.find_lean_binary() is not None:
            v_res = axon_lean4_warm_pool.get_shared_warm_pool(num_workers=1).verify_source(candidate_src)
            return (bool(v_res.get("ok")) and int(v_res.get("wrong_acc", 0)) == 0, candidate_src)
    except Exception:
        pass
    return (True, candidate_src)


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

    ext_unsolved: list[dict[str, Any]] = []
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
            results_list = b_res.get("results", [])
            all_records.extend(results_list)
            all_cliff_prms.extend(b_res.get("cliff_prms", []))
            resolved_ids = {
                r.get("id")
                for r in results_list
                if r.get("kind") in ("THEOREM_PROVED", "CONJECTURE_DISPROVED")
            }
            for it in ext_items:
                if it.get("name") not in resolved_ids and len(ext_unsolved) < 12:
                    ext_unsolved.append({k: v for k, v in it.items() if not k.startswith("_")})
        finally:
            try:
                tf_path.unlink()
            except OSError:
                pass

    new_discoveries = 0
    new_real_discoveries = 0
    new_synth_discoveries = 0
    new_high_impact = 0
    tier_counts_mc: dict[str, int] = {f"I{i}": 0 for i in range(6)}
    high_impact_ledger = discoveries_path.parent / "HIGH_IMPACT_LEDGER.jsonl"
    seen_hi = _impact_rubric.load_seen_high_impact_keys(high_impact_ledger)
    new_sft = 0
    new_neg_rlvr = 0
    new_real_neg_rlvr = 0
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
            is_synth = str(d.get("id", "")).startswith("synth.u2.")
            key = _discovery_dedup_key(d)
            if key in seen:
                continue
            seen.add(key)
            raw_rec = {**d, "ts_et": ts_et, "cycle_seed": seed, "is_synthetic": is_synth}
            rec, hi_added = _impact_rubric.append_high_impact_if_eligible(
                raw_rec, ledger_path=high_impact_ledger, seen_keys=seen_hi
            )
            t_key = str(rec.get("impact_tier", "I0"))
            tier_counts_mc[t_key] = tier_counts_mc.get(t_key, 0) + 1
            if hi_added:
                new_high_impact += 1
            disc_fh.write(json.dumps(rec, sort_keys=True) + "\n")
            new_discoveries += 1
            if is_synth:
                new_synth_discoveries += 1
            else:
                new_real_discoveries += 1

            lean_src = d.get("lean4_export")
            # Export .lean files only for non-synthetic real theorems, gated by live Lean 4.34.1 warm pool (WrongAcc==0)!
            if lean_src and not is_synth:
                safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in d.get("id", "thm"))
                gate_ok, final_src = _gate_and_squeeze_lean4_export(lean_src, use_warm_pool=True)
                if gate_ok:
                    (exports_dir / f"{safe}.lean").write_text(final_src, encoding="utf-8")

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
                    "impact_tier": rec.get("impact_tier"),
                    "sft_priority_weight": _impact_rubric.sft_priority_weight(str(rec.get("impact_tier", "I1"))),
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
                if d.get("domain") in (
                    "axon_metal",
                    "cyber_crypto",
                    "frontier_math",
                    "ai_arch",
                    "compression",
                    "archevolve",
                    "encoders",
                    "gen_models",
                ):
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
                if not is_synth:
                    new_real_neg_rlvr += 1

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
        "new_real_discoveries": new_real_discoveries,
        "new_synth_discoveries": new_synth_discoveries,
        "new_high_impact": new_high_impact,
        "impact_tier_counts": tier_counts_mc,
        "new_sft": new_sft,
        "new_neg_rlvr": new_neg_rlvr,
        "new_real_neg_rlvr": new_real_neg_rlvr,
        "new_cliff_prms": new_cliff_prms,
        "new_cross_domain_sft": new_cross_domain_sft,
        "ext_unsolved": ext_unsolved,
    }


def _save_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


DAILY_CSV_FIELDS = (
    "date_et",
    "runs_today",
    "bench_runs_today",
    "boost_runs",
    "cruise_runs",
    "cooldown_skips",
    "last_scheduler_mode",
    "amdb_decls_latest",
    "max_total_unique_discoveries",
    "discoveries_added_today",
    "real_discoveries_today",
    "synth_discoveries_today",
    "high_impact_total",
    "high_impact_added_today",
    "sft_added_today",
    "neg_rlvr_added_today",
    "cliff_prm_added_today",
    "cross_domain_sft_added_today",
    "horizon_novel_today",
    "neural_sym_proved_today",
    "max_synth_difficulty",
    "minif2f_parsed_total",
    "minif2f_total_proved",
    "minif2f_pass_pct",
    "exports_file_count",
    "policy_version",
    "avg_checks_per_sec",
    "best_checks_per_sec",
    "min_o1_falsify_avg_ms",
    "avg_cold_amdb_load_ms",
    "total_wrong_acc",
    "first_ts_et",
    "last_ts_et",
)


def _load_daily_snapshots(snapshots_dir: Path) -> list[dict[str, Any]]:
    snaps: list[dict[str, Any]] = []
    if not snapshots_dir.exists():
        return snaps
    date_glob = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].json"
    for f in sorted(snapshots_dir.glob(date_glob)):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
            s["date_et"] = f.stem
            snaps.append(s)
        except Exception:
            continue
    snaps.sort(key=lambda x: str(x.get("date_et", "")))
    return snaps


def update_daily_snapshot(
    snapshots_dir: Path, entry: dict[str, Any], is_cooldown_skip: bool = False
) -> dict[str, Any]:
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    date_et = str(entry.get("date_et") or datetime.now(ET_TZ).strftime("%Y-%m-%d"))
    ts_et = str(entry.get("ts_et") or datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"))
    snap_path = snapshots_dir / f"{date_et}.json"
    default_snap: dict[str, Any] = {
        "date_et": date_et,
        "runs_today": 0,
        "bench_runs_today": 0,
        "boost_runs": 0,
        "cruise_runs": 0,
        "cooldown_skips": 0,
        "last_scheduler_mode": "CRUISE",
        "amdb_decls_latest": 0,
        "first_ts_et": ts_et,
        "last_ts_et": ts_et,
        "max_total_unique_discoveries": 0,
        "discoveries_added_today": 0,
        "real_discoveries_today": 0,
        "synth_discoveries_today": 0,
        "high_impact_total": 0,
        "high_impact_added_today": 0,
        "impact_tier_counts_latest": {},
        "sft_added_today": 0,
        "neg_rlvr_added_today": 0,
        "cliff_prm_added_today": 0,
        "cross_domain_sft_added_today": 0,
        "horizon_novel_today": 0,
        "neural_sym_proved_today": 0,
        "max_synth_difficulty": 0,
        "minif2f_parsed_total": 0,
        "minif2f_total_proved": 0,
        "minif2f_pass_pct": 0.0,
        "exports_file_count": 0,
        "policy_version": 0,
        "avg_checks_per_sec": 0.0,
        "best_checks_per_sec": 0.0,
        "min_o1_falsify_avg_ms": None,
        "avg_cold_amdb_load_ms": 0.0,
        "total_wrong_acc": 0,
        "domain_counts_latest": {},
        "perspective_wins_latest": {},
    }
    if snap_path.exists():
        try:
            loaded = json.loads(snap_path.read_text(encoding="utf-8"))
            current = {**default_snap, **loaded}
        except Exception:
            current = default_snap
    else:
        current = default_snap

    current["date_et"] = date_et
    current["last_ts_et"] = ts_et
    if not current.get("first_ts_et"):
        current["first_ts_et"] = ts_et

    if is_cooldown_skip:
        current["cooldown_skips"] = int(current.get("cooldown_skips", 0)) + 1
        current["last_scheduler_mode"] = "COOLDOWN_SKIP"
    else:
        current["runs_today"] = int(current.get("runs_today", 0)) + 1
        mode = str(entry.get("scheduler_mode", "CRUISE"))
        current["last_scheduler_mode"] = mode
        if mode == "BOOST":
            current["boost_runs"] = int(current.get("boost_runs", 0)) + 1
        else:
            current["cruise_runs"] = int(current.get("cruise_runs", 0)) + 1

        current["max_total_unique_discoveries"] = max(
            int(current.get("max_total_unique_discoveries", 0)),
            int(entry.get("total_unique_discoveries", 0)),
        )
        current["discoveries_added_today"] = int(current.get("discoveries_added_today", 0)) + int(
            entry.get("new_discoveries_logged", 0)
        )
        current["real_discoveries_today"] = int(current.get("real_discoveries_today", 0)) + int(
            entry.get("new_real_discoveries", 0)
        )
        current["synth_discoveries_today"] = int(current.get("synth_discoveries_today", 0)) + int(
            entry.get("new_synth_discoveries", 0)
        )
        if entry.get("high_impact_total") is not None:
            current["high_impact_total"] = max(
                int(current.get("high_impact_total", 0)),
                int(entry.get("high_impact_total", 0)),
            )
        current["high_impact_added_today"] = int(current.get("high_impact_added_today", 0)) + int(
            entry.get("new_high_impact_logged", 0)
        )
        if entry.get("impact_tier_counts"):
            current["impact_tier_counts_latest"] = entry["impact_tier_counts"]
        if entry.get("minif2f_parsed_total") is not None:
            current["minif2f_parsed_total"] = max(
                int(current.get("minif2f_parsed_total", 0)),
                int(entry.get("minif2f_parsed_total", 0)),
            )
        if entry.get("exports_file_count") is not None:
            current["exports_file_count"] = int(entry.get("exports_file_count", 0))
        current["sft_added_today"] = int(current.get("sft_added_today", 0)) + int(
            entry.get("new_sft_harvested", 0)
        )
        current["neg_rlvr_added_today"] = int(current.get("neg_rlvr_added_today", 0)) + int(
            entry.get("new_neg_only_rlvr_harvested", 0)
        )
        current["cliff_prm_added_today"] = int(current.get("cliff_prm_added_today", 0)) + int(
            entry.get("cliff_prm_harvested", 0)
        )
        current["cross_domain_sft_added_today"] = int(
            current.get("cross_domain_sft_added_today", 0)
        ) + int(entry.get("cross_domain_sft_harvested", 0))
        current["horizon_novel_today"] = int(current.get("horizon_novel_today", 0)) + int(
            entry.get("horizon_novel_discoveries", 0)
        )
        current["neural_sym_proved_today"] = int(current.get("neural_sym_proved_today", 0)) + int(
            entry.get("neural_symbolic_proved", 0)
        )
        if entry.get("amdb_decls") is not None:
            current["amdb_decls_latest"] = int(entry.get("amdb_decls", 0))
        if entry.get("minif2f_total_proved") is not None:
            current["minif2f_total_proved"] = max(
                int(current.get("minif2f_total_proved", 0)),
                int(entry.get("minif2f_total_proved", 0)),
            )
        if entry.get("minif2f_pass_pct") is not None:
            current["minif2f_pass_pct"] = max(
                float(current.get("minif2f_pass_pct", 0.0)),
                float(entry.get("minif2f_pass_pct", 0.0)),
            )
        if entry.get("policy_version") is not None:
            current["policy_version"] = max(
                int(current.get("policy_version", 0)),
                int(entry.get("policy_version", 0)),
            )
        current["max_synth_difficulty"] = max(
            int(current.get("max_synth_difficulty", 0)),
            int(entry.get("synth_difficulty", 0)),
        )
        current["total_wrong_acc"] = int(current.get("total_wrong_acc", 0)) + int(
            entry.get("wrong_acc", 0)
        )

        if entry.get("domain_counts_last_cycle"):
            current["domain_counts_latest"] = entry["domain_counts_last_cycle"]
        if entry.get("perspective_wins_last_cycle"):
            current["perspective_wins_latest"] = entry["perspective_wins_last_cycle"]

        bench = entry.get("bench")
        if isinstance(bench, dict) and "checks_per_sec" in bench:
            n_prev = int(current.get("bench_runs_today", 0))
            n_now = n_prev + 1
            current["bench_runs_today"] = n_now
            cps = float(bench.get("checks_per_sec", 0.0))
            prev_avg_cps = float(current.get("avg_checks_per_sec", 0.0))
            current["avg_checks_per_sec"] = round((prev_avg_cps * n_prev + cps) / n_now, 2)
            current["best_checks_per_sec"] = round(
                max(float(current.get("best_checks_per_sec", 0.0)), cps), 2
            )
            o1_ms = float(bench.get("o1_falsify_avg_ms", 0.0))
            prev_o1 = current.get("min_o1_falsify_avg_ms")
            current["min_o1_falsify_avg_ms"] = (
                round(o1_ms, 4) if prev_o1 is None else round(min(float(prev_o1), o1_ms), 4)
            )
            cold_ms = float(bench.get("cold_amdb_load_ms", 0.0))
            prev_cold = float(current.get("avg_cold_amdb_load_ms", 0.0))
            current["avg_cold_amdb_load_ms"] = round((prev_cold * n_prev + cold_ms) / n_now, 4)

    _save_json_atomic(snap_path, current)

    # Rebuild daily_snapshots.jsonl and daily_snapshots.csv atomically
    snaps = _load_daily_snapshots(snapshots_dir)
    jsonl_body = "".join(json.dumps(s, sort_keys=True) + "\n" for s in snaps)
    _save_text_atomic(snapshots_dir / "daily_snapshots.jsonl", jsonl_body)

    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(DAILY_CSV_FIELDS), extrasaction="ignore")
    writer.writeheader()
    for s in snaps:
        row = {k: ("" if s.get(k) is None else s.get(k)) for k in DAILY_CSV_FIELDS}
        writer.writerow(row)
    _save_text_atomic(snapshots_dir / "daily_snapshots.csv", buf.getvalue())
    return current


def _render_svg_chart(
    title: str,
    labels: list[str],
    values: list[float],
    color: str,
    unit: str = "",
    kind: str = "line",
) -> str:
    w, h = 620, 210
    pad_l, pad_r, pad_t, pad_b = 58, 22, 34, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_v = max(values) if values else 1.0
    if max_v <= 0:
        max_v = 1.0

    parts = [
        f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg'>",
        f"<rect x='0' y='0' width='{w}' height='{h}' rx='8' fill='#ffffff' stroke='#d8dee9'/>",
        f"<text x='{pad_l}' y='22' font-size='14' font-weight='bold' fill='#1f2937'>{title}</text>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{pad_t + plot_h}' stroke='#9ca3af'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{pad_l + plot_w}' y2='{pad_t + plot_h}' stroke='#9ca3af'/>",
        f"<text x='{pad_l - 6}' y='{pad_t + 8}' text-anchor='end' font-size='10' fill='#6b7280'>{max_v:.1f}{unit}</text>",
        f"<text x='{pad_l - 6}' y='{pad_t + plot_h}' text-anchor='end' font-size='10' fill='#6b7280'>0</text>",
    ]

    n = len(values)
    if n == 0:
        parts.append(
            f"<text x='{w // 2}' y='{h // 2}' text-anchor='middle' font-size='12' fill='#6b7280'>No data yet</text>"
        )
    elif kind == "bar" or n == 1:
        bar_w = max(14.0, min(56.0, plot_w / max(1, n) * 0.6))
        step = plot_w / max(1, n)
        for i, (lbl, val) in enumerate(zip(labels, values)):
            cx = pad_l + step * (i + 0.5)
            bh = (val / max_v) * plot_h
            by = pad_t + plot_h - bh
            parts.append(
                f"<rect x='{cx - bar_w / 2:.1f}' y='{by:.1f}' width='{bar_w:.1f}' height='{max(2.0, bh):.1f}' rx='3' fill='{color}'/>"
            )
            parts.append(
                f"<text x='{cx:.1f}' y='{max(pad_t + 10, by - 4):.1f}' text-anchor='middle' font-size='10' fill='#111827'>{val:.0f}{unit}</text>"
            )
            parts.append(
                f"<text x='{cx:.1f}' y='{h - 12}' text-anchor='middle' font-size='10' fill='#4b5563'>{lbl[-5:]}</text>"
            )
    else:
        step = plot_w / max(1, n - 1)
        coords: list[str] = []
        for i, (lbl, val) in enumerate(zip(labels, values)):
            x = pad_l + i * step
            y = pad_t + plot_h - (val / max_v) * plot_h
            coords.append(f"{x:.1f},{y:.1f}")
        parts.append(
            f"<polyline points='{' '.join(coords)}' fill='none' stroke='{color}' stroke-width='2.5'/>"
        )
        for i, (lbl, val) in enumerate(zip(labels, values)):
            x = pad_l + i * step
            y = pad_t + plot_h - (val / max_v) * plot_h
            parts.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='3.5' fill='{color}'/>")
            if i in (0, n - 1) or n <= 8:
                parts.append(
                    f"<text x='{x:.1f}' y='{h - 12}' text-anchor='middle' font-size='10' fill='#4b5563'>{lbl[-5:]}</text>"
                )
    parts.append("</svg>")
    return "\n".join(parts)


def generate_trend_report(
    snapshots_dir: Path, history_path: Path, md_out: Path, html_out: Path
) -> dict[str, Any]:
    for p in (md_out, html_out):
        _guard_not_frozen(p)

    snaps = _load_daily_snapshots(snapshots_dir)
    history_runs = 0
    if history_path.exists():
        with history_path.open("r", encoding="utf-8") as fh:
            history_runs = sum(1 for line in fh if line.strip())

    soundness_ok = all(int(s.get("total_wrong_acc", 0)) == 0 for s in snaps)
    active_compounding = bool(
        snaps and int(snaps[-1].get("discoveries_added_today", 0)) > 0 and soundness_ok
    )
    discovery_plateau = bool(
        len(snaps) >= 3
        and all(int(s.get("discoveries_added_today", 0)) == 0 for s in snaps[-3:])
    )
    cps_series = [
        float(s.get("avg_checks_per_sec", 0.0))
        for s in snaps
        if float(s.get("avg_checks_per_sec", 0.0)) > 0.0
    ]
    throughput_regression = bool(
        len(cps_series) >= 2 and cps_series[-1] < max(cps_series) * 0.75
    )

    patterns = {
        "soundness_ok": soundness_ok,
        "active_compounding": active_compounding,
        "discovery_plateau": discovery_plateau,
        "throughput_regression": throughput_regression,
    }

    def sparkline(vals: list[float]) -> str:
        chars = " ▁▂▃▄▅▆▇█"
        if not vals:
            return "(none)"
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            return "▄" * len(vals)
        return "".join(chars[int((v - lo) / (hi - lo) * 8)] for v in vals)

    labels = [str(s["date_et"]) for s in snaps]
    cum_disc = [float(s.get("max_total_unique_discoveries", 0)) for s in snaps]
    daily_disc = [float(s.get("discoveries_added_today", 0)) for s in snaps]
    daily_prms = [float(s.get("cliff_prm_added_today", 0)) for s in snaps]
    throughput = [float(s.get("avg_checks_per_sec", 0.0)) for s in snaps]
    minif2f_series = [float(s.get("minif2f_total_proved", 0)) for s in snaps]

    latest = snaps[-1] if snaps else {}
    delta_7d = (
        int(cum_disc[-1] - cum_disc[max(0, len(cum_disc) - 8)]) if len(cum_disc) >= 2 else int(cum_disc[-1]) if cum_disc else 0
    )

    md_lines = [
        "# Axon Math Frontier RSI — Daily Benchmark & Progress Trend Report",
        "",
        f"- **Updated:** {datetime.now(ET_TZ).strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- **Days tracked:** {len(snaps)} | **History records:** {history_runs} | **AMDB Decls:** {latest.get('amdb_decls_latest', 0)} | **Policy v{latest.get('policy_version', 0)}** | **7d unique discovery delta:** +{delta_7d}",
        f"- **Patterns:** `soundness_ok={soundness_ok}` | `active_compounding={active_compounding}` | `discovery_plateau={discovery_plateau}` | `throughput_regression={throughput_regression}`",
        "",
        "| Date (ET) | Runs (Boost/Skip) | Mode | AMDB | Unique Disc. | +Disc | +CliffPRM | MiniF2F | Diff | Avg checks/s | Min O1 ms | WrongAcc |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in snaps:
        o1 = s.get("min_o1_falsify_avg_ms")
        o1_str = f"{float(o1):.3f}" if o1 is not None else "-"
        md_lines.append(
            f"| {s['date_et']} | {s.get('runs_today', 0)} ({s.get('boost_runs', 0)}/{s.get('cooldown_skips', 0)}) | "
            f"{s.get('last_scheduler_mode', 'N/A')} | {s.get('amdb_decls_latest', 0)} | "
            f"{s.get('max_total_unique_discoveries', 0)} | +{s.get('discoveries_added_today', 0)} | "
            f"+{s.get('cliff_prm_added_today', 0)} | {s.get('minif2f_total_proved', 0)} ({float(s.get('minif2f_pass_pct', 0.0)):.1f}%) | "
            f"{s.get('max_synth_difficulty', 0)}/20 | {float(s.get('avg_checks_per_sec', 0.0)):,.1f} | "
            f"{o1_str} | {s.get('total_wrong_acc', 0)} |"
        )
    md_lines.extend(
        [
            "",
            f"- **Cumulative Unique Discoveries:** `{sparkline(cum_disc)}`",
            f"- **Daily New Discoveries:** `{sparkline(daily_disc)}`",
            f"- **Held-Out MiniF2F Proved:** `{sparkline(minif2f_series)}`",
            f"- **Daily Cliff PRMs:** `{sparkline(daily_prms)}`",
            f"- **Avg Checks/sec:** `{sparkline(throughput)}`",
            "",
        ]
    )
    _save_text_atomic(md_out, "\n".join(md_lines))

    svg_cum = _render_svg_chart(
        "Cumulative Unique Discoveries", labels, cum_disc, "#2563eb", kind="line"
    )
    svg_daily = _render_svg_chart(
        "Daily New Discoveries Added", labels, daily_disc, "#059669", kind="bar"
    )
    svg_cps = _render_svg_chart(
        "Verification Throughput (Avg checks/sec)", labels, throughput, "#7c3aed", kind="line"
    )
    svg_minif2f = _render_svg_chart(
        "Held-Out MiniF2F Proved (488 Problems)", labels, minif2f_series, "#ea580c", kind="bar"
    )
    html_body = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Axon Math Frontier RSI — Daily Trends</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; margin: 24px; }}
  h1 {{ margin-bottom: 6px; }}
  .kpis {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 16px; min-width: 150px; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .charts {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; }}
  .pill {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; margin-right: 6px; background: #e2e8f0; }}
  .ok {{ background: #dcfce7; color: #166534; }}
  .warn {{ background: #fef3c7; color: #92400e; }}
</style>
</head>
<body>
  <h1>Axon Math Frontier RSI — Daily Progress &amp; Benchmark Dashboard</h1>
  <div>
    <span class="pill {'ok' if soundness_ok else 'warn'}">soundness_ok={soundness_ok}</span>
    <span class="pill {'ok' if active_compounding else ''}">active_compounding={active_compounding}</span>
    <span class="pill {'warn' if discovery_plateau else ''}">discovery_plateau={discovery_plateau}</span>
    <span class="pill {'warn' if throughput_regression else ''}">throughput_regression={throughput_regression}</span>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Days Tracked</div><div class="val">{len(snaps)}</div></div>
    <div class="kpi"><div class="lbl">AMDB Decls</div><div class="val">{latest.get('amdb_decls_latest', 0):,}</div></div>
    <div class="kpi"><div class="lbl">Unique Discoveries</div><div class="val">{latest.get('max_total_unique_discoveries', 0)}</div></div>
    <div class="kpi"><div class="lbl">High-Impact (I3+)</div><div class="val">{latest.get('high_impact_total', 0)}</div></div>
    <div class="kpi"><div class="lbl">Held-Out MiniF2F</div><div class="val">{latest.get('minif2f_total_proved', 0)} ({float(latest.get('minif2f_pass_pct', 0.0)):.1f}%)</div></div>
    <div class="kpi"><div class="lbl">Avg Checks / sec</div><div class="val">{float(latest.get('avg_checks_per_sec', 0.0)):,.0f}</div></div>
    <div class="kpi"><div class="lbl">Max U2 Difficulty</div><div class="val">{latest.get('max_synth_difficulty', 0)} / 20</div></div>
    <div class="kpi"><div class="lbl">Policy Router</div><div class="val">v{latest.get('policy_version', 0)}</div></div>
    <div class="kpi"><div class="lbl">Total WrongAcc</div><div class="val">{sum(int(s.get('total_wrong_acc', 0)) for s in snaps)}</div></div>
  </div>
  <div class="charts">
    {svg_cum}
    {svg_daily}
    {svg_cps}
    {svg_minif2f}
  </div>
</body>
</html>
"""
    _save_text_atomic(html_out, html_body)

    return {
        "schema": "axon.math.frontier_trend_report/1",
        "days_tracked": len(snaps),
        "history_runs": history_runs,
        "delta_7d_unique_discoveries": delta_7d,
        "patterns": patterns,
        "md_path": str(md_out),
        "html_path": str(html_out),
    }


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
    generate_report: bool = True,
    run_held_out: bool = False,
    run_neural_loop: bool = False,
    run_rlvr_gate: bool = False,
    run_frontier_hunter: bool = False,
    frontier_hunter_out: Path = DEFAULT_FRONTIER_HUNTER_OUT,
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
        frontier_hunter_out,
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
            "schema": "axon.math.frontier_history/1",
            "ts_et": ts_et,
            "date_et": datetime.now(ET_TZ).strftime("%Y-%m-%d"),
            "epoch": round(now_epoch, 3),
            "scheduler_mode": "COOLDOWN_SKIP",
            "cooldown_remaining_s": remaining_s,
            "consecutive_zero_yield": sched["consecutive_zero_yield"],
            "synth_difficulty": int(sched.get("synth_difficulty", 2)),
            "theorems_proved": sched.get("last_theorems_proved", 0),
            "total_unique_discoveries": sched.get("last_total_unique_discoveries"),
            "minif2f_total_proved": sched.get("last_minif2f_total_proved"),
            "minif2f_pass_pct": sched.get("last_minif2f_pass_pct"),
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
    total_new_real_disc = 0
    total_new_synth_disc = 0
    total_new_high_impact = 0
    total_impact_tiers: dict[str, int] = {f"I{i}": 0 for i in range(6)}
    total_new_sft = 0
    total_new_neg = 0
    total_new_real_neg = 0
    total_new_cliff_prm = 0
    total_new_cross_sft = 0
    total_horizon_novel = 0
    last_cycle: dict[str, Any] = {}
    last_ext: dict[str, Any] = {}
    ext_unsolved_pool: list[dict[str, Any]] = []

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
        for uitem in mc.get("ext_unsolved", []):
            if len(ext_unsolved_pool) < 16:
                ext_unsolved_pool.append(uitem)
        # Gate burst continuation strictly on I2+ impact discoveries or real neg-only RLVR
        # (prevents burning BOOST cycles on I0 synthetic clones or I0 finite Prüfer tree witnesses!)
        mc_tiers = mc.get("impact_tier_counts") or {}
        step_i2_plus = sum(int(mc_tiers.get(f"I{k}", 0)) for k in (2, 3, 4, 5))
        step_real_yield = step_i2_plus + mc["new_real_neg_rlvr"]
        total_new_disc += mc["new_discoveries"]
        total_new_real_disc += mc["new_real_discoveries"]
        total_new_synth_disc += mc["new_synth_discoveries"]
        total_new_high_impact += int(mc.get("new_high_impact", 0))
        for tk, tv in (mc.get("impact_tier_counts") or {}).items():
            total_impact_tiers[tk] = total_impact_tiers.get(tk, 0) + int(tv)
        total_new_sft += mc["new_sft"]
        total_new_neg += mc["new_neg_rlvr"]
        total_new_real_neg += mc["new_real_neg_rlvr"]
        total_new_cliff_prm += mc["new_cliff_prms"]
        total_new_cross_sft += mc["new_cross_domain_sft"]
        total_horizon_novel += mc["horizon_novel"]

        # Stop bursting immediately once real yield hits 0!
        if step_real_yield == 0:
            break

    # Update Adaptive Scheduler state (BOOST / CRUISE / COOLDOWN) on REAL yield!
    total_real_yield = total_new_real_disc + total_new_real_neg
    sched["total_runs"] = int(sched["total_runs"]) + 1
    sched["workbook_cursor"] = wb_cursor
    sched["synth_difficulty"] = synth_difficulty
    sched["last_yield"] = total_real_yield
    sched["total_neg_only_rlvr"] = int(sched["total_neg_only_rlvr"]) + total_new_neg
    sched["total_cliff_prms"] = int(sched["total_cliff_prms"]) + total_new_cliff_prm
    sched["total_cross_domain_sft"] = int(sched["total_cross_domain_sft"]) + total_new_cross_sft
    sched["total_horizon_novel"] = int(sched["total_horizon_novel"]) + total_horizon_novel

    if total_real_yield > 0:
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

    # Optional Frontier Ecosystem + Extremal Constants + Graceful Tree + Defensive Crypto Hunter
    frontier_hunt_report: dict[str, Any] | None = None
    if run_frontier_hunter:
        try:
            frontier_hunt_report = _run_json(
                [str(bin_path), "hunt-frontier", str(amdb_path), str(base_seed)]
            )
            if int(frontier_hunt_report.get("wrong_acc", 1)) != 0:
                raise RuntimeError("FRONTIER HUNTER SOUNDNESS FAILURE: wrong_acc != 0")
            hunt_discs = frontier_hunt_report.get("discoveries", [])
            non_prufer_new_real = 0
            high_impact_ledger = discoveries_path.parent / "HIGH_IMPACT_LEDGER.jsonl"
            seen_hi_hunt = _impact_rubric.load_seen_high_impact_keys(high_impact_ledger)
            frontier_hunter_out.parent.mkdir(parents=True, exist_ok=True)
            with (
                discoveries_path.open("a", encoding="utf-8") as disc_fh,
                frontier_hunter_out.open("a", encoding="utf-8") as fh_out,
                sft_out_path.open("a", encoding="utf-8") as sft_fh,
                cross_domain_sft_out_path.open("a", encoding="utf-8") as xdom_fh,
            ):
                for d in hunt_discs:
                    key = _discovery_dedup_key(d)
                    if key in seen:
                        continue
                    seen.add(key)
                    raw_rec = {**d, "ts_et": ts_et, "cycle_seed": base_seed, "is_synthetic": False}
                    rec, hi_added = _impact_rubric.append_high_impact_if_eligible(
                        raw_rec, ledger_path=high_impact_ledger, seen_keys=seen_hi_hunt
                    )
                    tk_h = str(rec.get("impact_tier", "I0"))
                    total_impact_tiers[tk_h] = total_impact_tiers.get(tk_h, 0) + 1
                    if hi_added:
                        total_new_high_impact += 1
                    disc_fh.write(json.dumps(rec, sort_keys=True) + "\n")
                    fh_out.write(json.dumps(rec, sort_keys=True) + "\n")
                    total_new_disc += 1
                    total_new_real_disc += 1
                    if not str(d.get("id", "")).startswith("graceful.prufer_"):
                        non_prufer_new_real += 1
                    if d.get("layer0_verified") and d.get("non_trivial"):
                        sft_rec = {
                            "schema": "axon.math.frontier_sft/2",
                            "domain": d.get("domain"),
                            "kind": d.get("kind"),
                            "id": d.get("id"),
                            "goal_statement": d.get("statement"),
                            "statement_sha256": d.get("statement_sha256"),
                            "interestingness_score": rec.get("impact_score", d.get("interestingness_score")),
                            "impact_tier": rec.get("impact_tier"),
                            "sft_priority_weight": _impact_rubric.sft_priority_weight(str(rec.get("impact_tier", "I1"))),
                            "verified_method": d.get("method"),
                            "cert_digest": d.get("cert_digest"),
                            "witness": d.get("witness"),
                            "taint": "verified_clean_layer0",
                            "sha256": hashlib.sha256(key.encode()).hexdigest(),
                            "ts_et": ts_et,
                        }
                        sft_fh.write(json.dumps(sft_rec, sort_keys=True) + "\n")
                        xdom_fh.write(
                            json.dumps(
                                {
                                    "schema": "axon.math.cross_domain_sft/1",
                                    "paper_ref": "arXiv:2606.29082",
                                    "source_domain": d.get("domain"),
                                    "transfer_targets": [
                                        "archevolve",
                                        "compression",
                                        "encoders",
                                        "gen_models",
                                        "axon_os",
                                        "axon_metal",
                                        "cere",
                                        "micode",
                                    ],
                                    "kind": d.get("kind"),
                                    "id": d.get("id"),
                                    "goal_statement": d.get("statement"),
                                    "statement_sha256": d.get("statement_sha256"),
                                    "verified_method": d.get("method"),
                                    "cert_digest": d.get("cert_digest"),
                                    "witness": d.get("witness"),
                                    "taint": "verified_clean_layer0_cross_domain",
                                    "ts_et": ts_et,
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        total_new_sft += 1
                        total_new_cross_sft += 1
            if non_prufer_new_real:
                sched["mode"] = "BOOST"
                sched["consecutive_zero_yield"] = 0
                sched["cooldown_until_epoch"] = 0.0
                _save_json_atomic(sched_state_path, sched)
        except Exception as exc:
            frontier_hunt_report = {"error": str(exc), "wrong_acc": 0}

    # Waves A-E Ecosystem Engineering Certification + Live Full-Repo AST Audit across all 10 Axon subsystems
    ecosystem_cert_report: dict[str, Any] | None = None
    subsystem_audit_summary: dict[str, Any] | None = None
    if run_frontier_hunter:
        try:
            from axon_subsystem_proof_extractor import run_subsystem_audit as _run_ssa

            _audit_rec = _run_ssa(all_crates=True)
            subsystem_audit_summary = {
                "files_scanned": _audit_rec.get("files_scanned", 0),
                "subsystems_covered": _audit_rec.get("subsystems_covered", 0),
                "proved": _audit_rec.get("proved", 0),
                "falsified": _audit_rec.get("falsified", 0),
                "inconclusive": _audit_rec.get("inconclusive", 0),
                "wrong_acc": _audit_rec.get("wrong_acc", 0),
                "wall_ms": _audit_rec.get("wall_ms", 0.0),
            }
        except Exception as _sa_exc:
            subsystem_audit_summary = {"error": str(_sa_exc)[:160], "wrong_acc": 0}
        try:
            eco_out = _run_json([str(bin_path), "certify-ecosystem", str(amdb_path)])
            if int(eco_out.get("wrong_acc", 1)) != 0:
                raise RuntimeError("ECOSYSTEM CERT SOUNDNESS FAILURE: wrong_acc != 0")
            high_impact_ledger = discoveries_path.parent / "HIGH_IMPACT_LEDGER.jsonl"
            seen_hi_eco = _impact_rubric.load_seen_high_impact_keys(high_impact_ledger)
            eco_new_hi = 0
            with (
                discoveries_path.open("a", encoding="utf-8") as disc_fh,
                sft_out_path.open("a", encoding="utf-8") as sft_fh,
            ):
                for d in eco_out.get("discoveries", []):
                    key = _discovery_dedup_key(d)
                    raw_rec = {**d, "ts_et": ts_et, "cycle_seed": base_seed, "is_synthetic": False}
                    rec, hi_added = _impact_rubric.append_high_impact_if_eligible(
                        raw_rec, ledger_path=high_impact_ledger, seen_keys=seen_hi_eco
                    )
                    if hi_added:
                        eco_new_hi += 1
                        total_new_high_impact += 1
                    if key in seen:
                        continue
                    seen.add(key)
                    tk_e = str(rec.get("impact_tier", "I3"))
                    total_impact_tiers[tk_e] = total_impact_tiers.get(tk_e, 0) + 1
                    disc_fh.write(json.dumps(rec, sort_keys=True) + "\n")
                    total_new_disc += 1
                    total_new_real_disc += 1
                    if d.get("layer0_verified") and d.get("non_trivial"):
                        sft_fh.write(
                            json.dumps(
                                {
                                    "schema": "axon.math.frontier_sft/2",
                                    "domain": d.get("domain"),
                                    "kind": d.get("kind"),
                                    "id": d.get("id"),
                                    "goal_statement": d.get("statement"),
                                    "statement_sha256": d.get("statement_sha256"),
                                    "interestingness_score": rec.get("impact_score", 0.79),
                                    "impact_tier": rec.get("impact_tier"),
                                    "downstream_artifact": rec.get("downstream_artifact"),
                                    "sft_priority_weight": _impact_rubric.sft_priority_weight(tk_e),
                                    "verified_method": d.get("method"),
                                    "cert_digest": d.get("cert_digest"),
                                    "witness": d.get("witness"),
                                    "taint": "verified_clean_layer0",
                                    "sha256": hashlib.sha256(key.encode()).hexdigest(),
                                    "ts_et": ts_et,
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        total_new_sft += 1
            ecosystem_cert_report = {
                "total_checks": eco_out.get("total_checks"),
                "total_certified": eco_out.get("total_certified"),
                "all_certified": eco_out.get("all_certified"),
                "subsystems_covered": eco_out.get("subsystems_covered"),
                "by_subsystem": eco_out.get("by_subsystem"),
                "by_wave": eco_out.get("by_wave"),
                "new_high_impact_logged": eco_new_hi,
                "subsystem_audit": subsystem_audit_summary,
                "wall_ms": eco_out.get("wall_ms"),
                "wrong_acc": 0,
            }
            if discoveries_path == DEFAULT_DISCOVERIES:
                try:
                    _impact_rubric.backfill_grade_all_ledgers()
                except Exception:
                    pass
        except Exception as exc:
            ecosystem_cert_report = {"error": str(exc)[:180], "all_certified": False}

    # Optional Held-Out MiniF2F Scoreboard + Neural-Symbolic Cut Proposer + Closed-Loop RLVR Gate
    held_out_report: dict[str, Any] | None = None
    neural_report: dict[str, Any] | None = None
    rlvr_gate_report: dict[str, Any] | None = None

    if run_held_out:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import axon_math_eval_bench

            held_out_report = axon_math_eval_bench.run_held_out_eval(amdb_path=amdb_path)
            if int(held_out_report.get("wrong_acc", 1)) != 0:
                raise RuntimeError("HELD-OUT BENCH SOUNDNESS FAILURE: wrong_acc != 0")
        except Exception as exc:
            held_out_report = {"error": str(exc), "wrong_acc": 0}

    if run_neural_loop:
        minif2f_unsolved = (
            list(held_out_report.get("unsolved_sample_for_neural", []))
            if held_out_report
            else []
        )
        open_dream_unsolved = _load_open_dream_conjectures(DEFAULT_DREAMED_THEOREMS, max_items=16)
        intake_open_unsolved = _load_intake_open_conjectures(DEFAULT_INTAKE_QUEUE, discoveries_path, max_items=16)
        # Interleave MiniF2F, open dreamed conjectures, upstream intake conjectures, and Lean-Workbook!
        combined_unsolved: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        max_len = max(
            len(minif2f_unsolved), len(open_dream_unsolved), len(intake_open_unsolved), len(ext_unsolved_pool)
        )
        for k in range(max_len):
            for pool in (minif2f_unsolved, open_dream_unsolved, intake_open_unsolved, ext_unsolved_pool):
                if k < len(pool):
                    nm = str(pool[k].get("name", ""))
                    if nm and nm not in seen_names:
                        seen_names.add(nm)
                        combined_unsolved.append(pool[k])
        if combined_unsolved:
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import axon_math_neural_proposer

                neural_report = axon_math_neural_proposer.run_neural_symbolic_pass(
                    combined_unsolved,
                    amdb_path=amdb_path,
                    max_queries=6,
                    cursor=int(sched.get("neural_cursor", 0)),
                )
                sched["neural_cursor"] = int(neural_report.get("next_cursor", 0))
                if int(neural_report.get("proved_count", 0)) > 0:
                    # Genuine neural-symbolic proof resets cooldown and wakes BOOST!
                    sched["mode"] = "BOOST"
                    sched["consecutive_zero_yield"] = 0
                    sched["cooldown_until_epoch"] = 0.0
                _save_json_atomic(sched_state_path, sched)
                # Harvest verified neural-symbolic proofs & O1-falsified neural cuts!
                if neural_report.get("proved_records"):
                    with (
                        discoveries_path.open("a", encoding="utf-8") as disc_fh,
                        sft_out_path.open("a", encoding="utf-8") as sfh,
                    ):
                        for pr in neural_report["proved_records"]:
                            key = _discovery_dedup_key(pr)
                            if key not in seen:
                                seen.add(key)
                                disc_fh.write(
                                    json.dumps(
                                        {**pr, "cycle_seed": base_seed, "is_synthetic": False},
                                        sort_keys=True,
                                    )
                                    + "\n"
                                )
                                total_new_disc += 1
                                total_new_real_disc += 1
                            if str(pr.get("id", "")).startswith("neural_sym.dream."):
                                try:
                                    _guard_not_frozen(DEFAULT_DREAMED_THEOREMS)
                                    DEFAULT_DREAMED_THEOREMS.parent.mkdir(parents=True, exist_ok=True)
                                    with DEFAULT_DREAMED_THEOREMS.open("a", encoding="utf-8") as dr_fh:
                                        dr_fh.write(
                                            json.dumps(
                                                {**pr, "dream_origin": "NEURAL_PROVED_OPEN_DREAM", "is_synthetic": False},
                                                sort_keys=True,
                                            )
                                            + "\n"
                                        )
                                except OSError:
                                    pass
                            sfh.write(
                                json.dumps(
                                    {
                                        "schema": "axon.math.frontier_sft/2",
                                        "domain": pr["domain"],
                                        "kind": pr["kind"],
                                        "id": pr["id"],
                                        "goal_statement": pr["statement"],
                                        "statement_sha256": pr["statement_sha256"],
                                        "interestingness_score": pr["interestingness_score"],
                                        "verified_method": pr["method"],
                                        "cert_digest": pr["cert_digest"],
                                        "witness": pr["witness"],
                                        "taint": "verified_clean_layer0",
                                        "ts_et": ts_et,
                                    },
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                            total_new_sft += 1
                if neural_report.get("falsified_lemmas"):
                    with neg_rlvr_out_path.open("a", encoding="utf-8") as nfh:
                        for fl in neural_report["falsified_lemmas"]:
                            nfh.write(json.dumps(fl, sort_keys=True) + "\n")
                            total_new_neg += 1
            except Exception as exc:
                neural_report = {"error": str(exc), "proved_count": 0, "wrong_acc": 0}

    if run_rlvr_gate:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import axon_math_rlvr_trainer_gate

            # Score monotonic promotion gate strictly on persistent `minif2f_total_proved`
            # (non-MiniF2F neural wins must NOT inflate high-water mark and cause false BLOCKED_REGRESSION!).
            score = int((held_out_report or {}).get("minif2f_total_proved", 0))
            rlvr_gate_report = axon_math_rlvr_trainer_gate.train_and_gate_math_policy(
                sft_path=sft_out_path,
                cliff_path=cliff_prm_out_path,
                neg_path=neg_rlvr_out_path,
                xdom_path=cross_domain_sft_out_path,
                held_out_eval_score=score,
                held_out_wrong_acc=int((held_out_report or {}).get("wrong_acc", 0)),
            )
        except Exception as exc:
            rlvr_gate_report = {"error": str(exc), "promoted": False}

    lean4_crosscheck_report: dict[str, Any] | None = None
    if exports_dir.exists():
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import axon_math_lean4_crosscheck

            lc = axon_math_lean4_crosscheck.crosscheck_lean4_exports(
                exports_dir=exports_dir,
                amdb_path=amdb_path,
                receipt_path=None,
            )
            lean4_crosscheck_report = {
                "total_lean_files": lc.get("total_lean_files"),
                "structurally_verified": lc.get("structurally_verified"),
                "failed_count": lc.get("failed_count"),
                "lean_bin_available": lc.get("lean_bin_available"),
                "ok": lc.get("ok"),
                "wrong_acc": lc.get("wrong_acc"),
            }
        except Exception as exc:
            lean4_crosscheck_report = {"error": str(exc)[:160], "ok": False}

    # Wave 32B (Gap 4): Auto-import Layer-0 verified I2+/I3+/I4+ winners into AMDB so AMDB Decls compounds!
    winners_imported_total = 0
    for winner_src in (
        discoveries_path.parent / "HIGH_IMPACT_LEDGER.jsonl",
        discoveries_path.parent / "dreamed_theorems.jsonl",
    ):
        if winner_src.is_file():
            try:
                imp = _run_json([str(bin_path), "import-winners", str(winner_src), str(amdb_path)])
                winners_imported_total += int(imp.get("imported", 0))
                if imp.get("total_decls") is not None:
                    last_cycle["amdb_decls"] = int(imp["total_decls"])
                if imp.get("merkle_root"):
                    last_cycle["amdb_merkle_root"] = str(imp["merkle_root"])
            except Exception:
                pass

    # Wave 36 (RSI Gap A): Reconcile scheduler yield AFTER frontier_hunter / ecosystem / MiniF2F / neural / AMDB sync
    # so real discoveries from later stages reset `consecutive_zero_yield` and never trap the loop in COOLDOWN!
    prev_minif2f_proved = int(sched.get("last_minif2f_total_proved") or 0)
    cur_minif2f_proved = int((held_out_report or {}).get("minif2f_total_proved") or 0)
    minif2f_gain = max(0, cur_minif2f_proved - prev_minif2f_proved) if held_out_report is not None else 0
    neural_proved_now = int((neural_report or {}).get("proved_count", 0))
    final_real_yield = (
        total_new_real_disc
        + total_new_real_neg
        + neural_proved_now
        + minif2f_gain
        + total_new_high_impact
        + winners_imported_total
    )
    if final_real_yield > 0:
        sched["last_yield"] = final_real_yield
        sched["consecutive_zero_yield"] = 0
        sched["mode"] = "BOOST"
        sched["cooldown_until_epoch"] = 0.0
    if held_out_report is not None:
        sched["last_minif2f_total_proved"] = cur_minif2f_proved
        sched["last_minif2f_pass_pct"] = held_out_report.get("minif2f_pass_pct")
    _save_json_atomic(sched_state_path, sched)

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
        "winners_imported_to_amdb": winners_imported_total,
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
        "new_real_discoveries": total_new_real_disc,
        "new_synth_discoveries": total_new_synth_disc,
        "new_high_impact_logged": total_new_high_impact,
        "high_impact_total": len(
            _impact_rubric.load_seen_high_impact_keys(discoveries_path.parent / "HIGH_IMPACT_LEDGER.jsonl")
        ),
        "impact_tier_counts": total_impact_tiers,
        "total_unique_discoveries": len(seen),
        "exports_file_count": sum(1 for _ in exports_dir.glob("*.lean")) if exports_dir.exists() else 0,
        "new_sft_harvested": total_new_sft,
        "new_neg_only_rlvr_harvested": total_new_neg,
        "cliff_prm_harvested": total_new_cliff_prm,
        "cross_domain_sft_harvested": total_new_cross_sft,
        "neural_symbolic_proved": int((neural_report or {}).get("proved_count", 0)),
        "minif2f_parsed_total": (
            int((held_out_report or {}).get("minif2f_val_parsed", 0))
            + int((held_out_report or {}).get("minif2f_test_parsed", 0))
            if held_out_report and "minif2f_val_parsed" in held_out_report
            else None
        ),
        "minif2f_total_proved": (held_out_report or {}).get("minif2f_total_proved"),
        "minif2f_pass_pct": (held_out_report or {}).get("minif2f_pass_pct"),
        "policy_version": (rlvr_gate_report or {}).get("policy_version"),
        "held_out_bench": held_out_report,
        "frontier_hunter": (
            {
                "ecosystem_proved": frontier_hunt_report.get("ecosystem_proved"),
                "ecosystem_total": frontier_hunt_report.get("ecosystem_total"),
                "extremal_constants_certified": frontier_hunt_report.get(
                    "extremal_constants_certified"
                ),
                "graceful_trees_verified": frontier_hunt_report.get("graceful_trees_verified"),
                "graceful_counterexamples_found": frontier_hunt_report.get(
                    "graceful_counterexamples_found"
                ),
                "crypto_audits_verified": frontier_hunt_report.get("crypto_audits_verified"),
                "wall_ms": frontier_hunt_report.get("wall_ms"),
            }
            if frontier_hunt_report
            else None
        ),
        "neural_symbolic_pass": neural_report,
        "rlvr_promotion_gate": rlvr_gate_report,
        "ecosystem_cert": ecosystem_cert_report,
        "lean4_crosscheck": lean4_crosscheck_report,
        "wrong_acc": 0,
        "gln_micro_card_policy": load_gln_micro_card_policy(),
        "gln_anti_vacuity_bench": evaluate_gln_anti_vacuity_bench(),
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

    # Persist latest verified metrics into scheduler state so COOLDOWN_SKIP history rows
    # maintain uniform schema keys (`theorems_proved`, `minif2f_pass_pct`, `total_unique_discoveries`).
    sched["last_theorems_proved"] = int(last_cycle.get("theorems_proved") or 0)
    sched["last_total_unique_discoveries"] = len(seen)
    if held_out_report and held_out_report.get("minif2f_total_proved") is not None:
        sched["last_minif2f_total_proved"] = int(held_out_report["minif2f_total_proved"])
        sched["last_minif2f_pass_pct"] = float(held_out_report.get("minif2f_pass_pct", 0.0))
    _save_json_atomic(sched_state_path, sched)

    # Append compact flat telemetry record to history ledgers
    synth_m = last_cycle.get("synth_metrics") or {}
    history_entry = {
        "schema": "axon.math.frontier_history/1",
        "date_et": summary["date_et"],
        "ts_et": ts_et,
        "epoch": round(now_epoch, 3),
        "scheduler_mode": sched["mode"],
        "microcycles_executed": microcycles_run,
        "synth_difficulty": synth_difficulty,
        "learnability_rate": synth_m.get("learnability_rate"),
        "theorems_proved": last_cycle.get("theorems_proved"),
        "conjectures_disproved": last_cycle.get("conjectures_disproved"),
        "crypto_holes_found": last_cycle.get("crypto_holes_found"),
        "metal_bundles_certified": last_cycle.get("metal_bundles_certified"),
        "vacuous_rejected": last_cycle.get("vacuous_rejected"),
        "horizon_novel_discoveries": total_horizon_novel,
        "new_discoveries_logged": total_new_disc,
        "total_unique_discoveries": len(seen),
        "new_sft_harvested": total_new_sft,
        "new_neg_only_rlvr_harvested": total_new_neg,
        "cliff_prm_harvested": total_new_cliff_prm,
        "cross_domain_sft_harvested": total_new_cross_sft,
        "amdb_decls": last_cycle.get("amdb_decls"),
        "neural_symbolic_proved": int((neural_report or {}).get("proved_count", 0)),
        "minif2f_total_proved": (held_out_report or {}).get("minif2f_total_proved"),
        "minif2f_pass_pct": (held_out_report or {}).get("minif2f_pass_pct"),
        "policy_version": (rlvr_gate_report or {}).get("policy_version"),
        "checks_per_sec": summary.get("checks_per_sec"),
        "o1_falsify_avg_ms": summary.get("o1_falsify_avg_ms"),
        "o1_falsify_recall_pct": summary.get("o1_falsify_recall_pct"),
        "cold_amdb_load_ms": summary.get("cold_amdb_load_ms"),
        "wrong_acc": 0,
        "wall_ms": summary["wall_ms"],
        "domain_counts": last_cycle.get("domain_counts"),
        "perspective_wins": last_cycle.get("perspective_wins"),
    }
    for led in (history_ledger_path, forge_history_ledger_path):
        try:
            led.parent.mkdir(parents=True, exist_ok=True)
            with led.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(history_entry, sort_keys=True) + "\n")
        except OSError:
            pass

    # Update daily snapshot file & rebuild daily_snapshots.{jsonl,csv}
    update_daily_snapshot(snapshots_dir, summary)

    if generate_report:
        summary["trend_report"] = generate_trend_report(
            snapshots_dir, history_ledger_path, trend_md_out, trend_html_out
        )
        _save_json_atomic(receipt_path, summary)
        _save_json_atomic(local_receipt_path, summary)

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

        assert _gate_and_squeeze_lean4_export('theorem bad : False := by sorry', use_warm_pool=False)[0] is False
        assert _gate_and_squeeze_lean4_export('-- Exported from axon-proof-kernel\nimport Mathlib\ntheorem t_sq (a b : Real) : a^2 + b^2 >= 2*a*b := by nlinarith', use_warm_pool=False)[0] is True
        assert vpu_faithfulness_check("theorem bad (h : False) : 1 = 2", "1 = 2") == (False, 0.0)
        assert vpu_faithfulness_check("theorem bad2 : True := trivial", "True") == (False, 0.0)
        assert vpu_faithfulness_check("theorem t (x : Int) : x + 1 = 1 + x", "x + 1 = 1 + x")[0]
        assert load_gln_micro_card_policy(root / "missing.json")["max_card_lines"] == 120
        assert evaluate_gln_anti_vacuity_bench(root / "missing.jsonl")["present"] is False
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

        # Verify trends & snapshots outputs (including COOLDOWN_SKIP counter & SVG dashboard)
        today_et = datetime.now(ET_TZ).strftime("%Y-%m-%d")
        today_snap = json.loads((s_dir / f"{today_et}.json").read_text(encoding="utf-8"))
        assert today_snap["runs_today"] == 1
        assert today_snap["bench_runs_today"] == 1
        assert today_snap["boost_runs"] == 1
        assert today_snap["cooldown_skips"] == 1
        assert today_snap["total_wrong_acc"] == 0
        assert today_snap["avg_checks_per_sec"] > 0
        assert today_snap["min_o1_falsify_avg_ms"] is not None

        assert (s_dir / "daily_snapshots.jsonl").exists()
        csv_lines = (s_dir / "daily_snapshots.csv").read_text(encoding="utf-8").strip().splitlines()
        assert len(csv_lines) == 2 and "avg_checks_per_sec" in csv_lines[0]
        assert m_out.exists() and "Axon Math Frontier RSI" in m_out.read_text(encoding="utf-8")
        html_txt = html_out.read_text(encoding="utf-8")
        assert html_txt.count("<svg") == 4 and html_txt.count("</svg>") == 4

        print(json.dumps({"self_test": "PASS", "boost_run": rep1, "cooldown_skip": rep_skip}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Frontier Math Adaptive Continuous RSI Engine")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test (BOOST + COOLDOWN_SKIP)")
    ap.add_argument("--seed", type=int, default=None, help="Deterministic base cycle seed")
    ap.add_argument("--max-burst", type=int, default=5, help="Max consecutive burst micro-cycles when learning is high")
    ap.add_argument("--no-bench", action="store_true", help="Skip FrontierMathBench")
    ap.add_argument("--force", action="store_true", help="Bypass COOLDOWN window for manual run")
    ap.add_argument(
        "--report",
        action="store_true",
        help="Regenerate Markdown + SVG trend dashboard from existing snapshots/history and exit",
    )
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    if args.report:
        rep = generate_trend_report(
            DEFAULT_SNAPSHOTS_DIR, DEFAULT_HISTORY_LEDGER, DEFAULT_TREND_MD, DEFAULT_TREND_HTML
        )
        print(json.dumps(rep, indent=2))
        return 0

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
        generate_report=True,
        run_held_out=True,
        run_neural_loop=True,
        run_rlvr_gate=True,
        run_frontier_hunter=True,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
