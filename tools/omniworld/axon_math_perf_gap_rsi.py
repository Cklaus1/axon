#!/usr/bin/env python3
"""Axon Math 6-Hour Performance, RSI Loop Gap, & Frontier Math Gap Auditor + 2-Tier Auto-Healer.

Runs on a 6-hour systemd cadence (`axon-math-perf-gap-rsi.timer`) to:
  1. Audit Axon Math live performance, RSI loop health, AND Frontier Math gaps
     (MiniF2F unparsed/unsolved cluster mining, `step1_unsolved` oracle-gap mining,
     and native Mathlib Theories 1–5 + MCTS wire-up coverage), grading every finding
     as `CRITICAL`, `HIGH`, `MEDIUM`, or `REPORT_ONLY`.
  2. Tier 1 — Instant Deterministic Auto-Heals (zero code risk):
     - Re-hotload `qwen4-35b-axon-math-lora-v1` onto GPU 0 `:18309` if unloaded (zero `cered` restart).
     - Auto-sync verified winners into `axon-math.amdb` via `axon-proof import-winners`.
     - Run `axon_math_stage4_promoter.py --promote --audit` when Stage-4 coverage < 100% or drifted.
     - Unstick `adaptive_scheduler_state.json` if `COOLDOWN` conflicts with positive real yield.
  3. Tier 2 — Strictly Gated Self-Patching (`--auto-fix`, max 1–2 bounded fixes per 6h cycle):
     - Hard-refuses frozen baselines, `Cargo.lock`, and already-dirty target files.
     - Routes through real `tools/forge_inkling_eval/micode_first_runner.py`.
     - Requires non-empty `git diff`, passing `verify_cmd`, `WrongAcc == 0`, optional strict
       MiniF2F gain check, and `dual_code_reviewer.py` `final_verdict == APPROVE` (`static_ok` & `verify_ok`)
       before `git commit --only`. Reverts cleanly (`git checkout -- <files>`) on any failure!

Writes atomic `/var/lib/axon-forge/telemetry/AXON_MATH_PERF_GAP_AUDIT.{json,md}` and appends
`/var/lib/axon-math/receipts/perf_gap_audit_history.jsonl`.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.perf_gap_rsi/1"

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_HELD_OUT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_HELD_OUT_BENCH.json")
DEFAULT_RSI_RECEIPT = Path("/var/lib/axon-math/receipts/LATEST_FRONTIER_RSI_RECEIPT.json")
DEFAULT_RUST_REPLAY_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_10MOD_SHARED_DAG_RECEIPT.json")
DEFAULT_RSI_HISTORY = Path("/var/lib/axon-math/receipts/frontier_rsi_history.jsonl")
DEFAULT_SCHED_STATE = Path("/var/lib/axon-math/receipts/adaptive_scheduler_state.json")
DEFAULT_DREAMER_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_DREAMER_RECEIPT.json")
DEFAULT_STAGE4_AUDIT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_STAGE4_AUDIT.json")
DEFAULT_LORA_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_LORA_TRAINER_RECEIPT.json")
DEFAULT_EXTENDED_EVALS = Path("/var/lib/axon-forge/telemetry/AXON_MATH_EXTENDED_EVALS.json")
DEFAULT_NEURAL_TRACE = Path("/var/lib/axon-math/receipts/neural_proposer_trace.jsonl")
DEFAULT_HIGH_IMPACT = Path("/var/lib/axon-math/discoveries/HIGH_IMPACT_LEDGER.jsonl")
DEFAULT_DREAMED = Path("/var/lib/axon-math/discoveries/dreamed_theorems.jsonl")
DEFAULT_FORMATHLIB_DAG_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_FULL_767_FORMATHLIB_DAG_RECEIPT.json")
DEFAULT_MINIF2F_DIR = Path("/mnt/nas/Models/hf-datasets/ChristianZ97--minif2f-satp-alphaproof/data")
DEFAULT_MATH_LORA_DIR = Path("/var/lib/axon-forge/adapters/qwen4-35b-axon-math-lora-v1")
DEFAULT_MATH_LORA_MIRROR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-axon-math-lora-v1")

DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/AXON_MATH_PERF_GAP_AUDIT.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/AXON_MATH_PERF_GAP_AUDIT.md")
DEFAULT_HISTORY_OUT = Path("/var/lib/axon-math/receipts/perf_gap_audit_history.jsonl")
DEFAULT_MULTI_EVAL = Path("/var/lib/axon-forge/telemetry/AXON_MATH_MULTI_EVAL_RSI.json")
DEFAULT_MULTI_EVAL_HISTORY = Path("/var/lib/axon-math/receipts/multi_eval_rsi_history.jsonl")

MICODE_RUNNER = REPO_ROOT / "tools" / "forge_inkling_eval" / "micode_first_runner.py"
DUAL_REVIEWER = REPO_ROOT / "tools" / "forge_inkling_eval" / "dual_code_reviewer.py"
STAGE4_PROMOTER = SCRIPT_DIR / "axon_math_stage4_promoter.py"
EVAL_BENCH = SCRIPT_DIR / "axon_math_eval_bench.py"

CORE_MATH_TIMERS = (
    "axon-math-frontier-rsi.timer",
    "axon-math-dreamer.timer",
    "axon-math-lora-trainer.timer",
    "axon-math-stage4-audit.timer",
    "axon-math-intake-sync.timer",
    "axon-math-extended-evals.timer",
    "axon-math-multi-eval-rsi.timer",
)

NATIVE_THEORY_MODULES = (
    "theory_sets",
    "theory_poly",
    "theory_calculus",
    "theory_linalg",
    "theory_func_ind",
    "mcts_search",
)

SEVERITY_RANK = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "REPORT_ONLY": 3}

MINIF2F_CLUSTER_PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("real_rpow_fractional_exp", r"\^\s*\([^)]*/|\bReal\.rpow\b|\(\d+\s*/\s*\d+\)\s*\^", "Fractional real powers `Real.rpow` / rational exponents"),
    ("finset_prod_symbolic", r"∏\s+[A-Za-z_]\w*\s*∈\s*Finset\.", "Finite/symbolic `Finset` products (`∏`)"),
    ("nat_prime_predicates", r"\bNat\.Prime\b|\bNat\.primeFactors\b", "Primality predicates `Nat.Prime` (lowerable to Layer-0 `is_prime`)"),
    ("complex_algebra", r"\bComplex\b|Complex\.I|Complex\.abs|Complex\.re|Complex\.im", "Complex number identities & norms (`Complex.*`)"),
    ("trig_sin_cos_tan", r"\bReal\.(?:sin|cos|tan|arcsin|arccos|arctan|pi)\b", "Trigonometric identities (`Real.sin/cos/tan/pi`)"),
    ("polynomial_api", r"\bPolynomial\b|\.eval\b|\.roots\b|\.natDegree\b", "Lean `Polynomial` API (wire to native `theory_poly.rs`)"),
    ("sets_extremum_intervals", r"\bIsLeast\b|\bIsGreatest\b|\bSet\.Icc\b|\bSet\.Ioo\b|\bSet\.Ico\b", "Set/interval & extremum goals (wire to native `theory_sets.rs`)"),
    ("log_exp_transcendental", r"\bReal\.(?:log|logb|exp)\b", "Logarithm / exponential inequalities & equations"),
    ("floor_ceil_rounding", r"⌊|⌋|⌈|⌉|\bInt\.floor\b|\bInt\.ceil\b|\bNat\.floor\b", "Floor / ceiling rounding inequalities"),
    ("factorial_choose_comb", r"!|\bNat\.choose\b|\bNat\.factorial\b", "Factorial / binomial combinatorics"),
    ("quantifier_exists_forall", r"∃|∀", "Nested quantifiers (`∀`/`∃`) requiring multi-step skolemization/MCTS"),
)


def _guard_not_frozen(path: Path) -> None:
    if path.name in FROZEN_BASELINES or path.name == "Cargo.lock":
        raise PermissionError(f"Refusing to modify protected/frozen file: {path}")


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _save_text_atomic(path: Path, text: str) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        return obj if isinstance(obj, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _load_jsonl_tail(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for ln in lines[-limit:]:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def _find_axon_proof_bin() -> Path:
    for cand in (
        Path("/usr/local/bin/axon-proof"),
        REPO_ROOT / "target" / "release" / "axon-proof",
        REPO_ROOT / "target" / "debug" / "axon-proof",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("axon-proof binary not found")


def _probe_math_lora_served() -> bool:
    try:
        from axon_math_neural_proposer import is_math_lora_served

        return bool(is_math_lora_served(timeout_s=1.5, force_refresh=True))
    except Exception:
        return False


def _probe_bench(bin_path: Path, amdb_path: Path) -> dict[str, Any] | None:
    if not bin_path.is_file() or not amdb_path.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(bin_path), "bench", str(amdb_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _probe_timers(timers: tuple[str, ...] = CORE_MATH_TIMERS) -> dict[str, str]:
    out: dict[str, str] = {}
    for unit in timers:
        try:
            proc = subprocess.run(
                ["systemctl", "is-active", unit],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            out[unit] = (proc.stdout.strip() or proc.stderr.strip() or "unknown")
        except (OSError, subprocess.SubprocessError):
            out[unit] = "probe_error"
    return out


def _probe_module_coalescer_fast() -> dict[str, Any]:
    """Fast (<5ms) pure-Python regression probe for `axon_lean4_module_coalescer` (`WrongAcc == 0`)."""
    try:
        from axon_lean4_module_coalescer import coalesce_lean_modules  # type: ignore[import-not-found]

        mods = [
            ("ModA", "import Mathlib\ntheorem T1 (x : Real) : x = x := rfl\n"),
            ("ModB", "import Mathlib\ntheorem T2 (y : Real) : y = y := rfl\n"),
        ]
        res = coalesce_lean_modules(mods)
        ok = (
            bool(res.get("ok"))
            and int(res.get("decl_count_after", 0)) == 2
            and int(res.get("decl_loss", 1)) == 0
            and int(res.get("wrong_acc", 1)) == 0
        )
        return {
            "ok": ok,
            "wrong_acc": 0 if ok else 1,
            "decl_count_after": int(res.get("decl_count_after", 0)),
            "decl_loss": int(res.get("decl_loss", 0)),
        }
    except Exception as exc:
        return {"ok": False, "wrong_acc": 1, "error": str(exc)[:200]}

def mine_minif2f_frontier_gaps(
    minif2f_dir: Path = DEFAULT_MINIF2F_DIR,
    held_out_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cluster remaining unsolved MiniF2F problems by missing Lean 4 / native AST construct."""
    proved_ids: set[str] = set()
    if isinstance(held_out_report, dict):
        for k in ("val_proved_ids", "test_proved_ids"):
            for pid in held_out_report.get(k) or []:
                proved_ids.add(str(pid))

    if not minif2f_dir.is_dir():
        return {"available": False, "unsolved_total": 0, "clusters": []}

    parquets = sorted(glob.glob(str(minif2f_dir / "*.parquet")))
    if not parquets:
        return {"available": False, "unsolved_total": 0, "clusters": []}

    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        return {"available": False, "unsolved_total": 0, "clusters": [], "reason": "pyarrow_missing"}

    unsolved_total = 0
    cluster_hits: dict[str, list[str]] = {cid: [] for cid, _, _ in MINIF2F_CLUSTER_PATTERNS}
    cluster_desc = {cid: desc for cid, _, desc in MINIF2F_CLUSTER_PATTERNS}

    for pq_path in parquets:
        split = "test" if "test" in Path(pq_path).name else "validation"
        try:
            rows = pq.read_table(pq_path).to_pylist()
        except Exception:
            continue
        for idx, row in enumerate(rows):
            pid = str(row.get("problem_id") or row.get("name") or f"{split}_{idx}")
            stmt = str(row.get("formal_statement") or "")
            m_thm = re.search(r"\btheorem\s+([A-Za-z0-9_']+)", stmt)
            thm_name = m_thm.group(1) if m_thm else pid
            if pid in proved_ids or thm_name in proved_ids or f"{split}/{pid}" in proved_ids:
                continue
            unsolved_total += 1
            gs = str(row.get("goal_state") or row.get("state") or stmt)
            for cid, pat, _ in MINIF2F_CLUSTER_PATTERNS:
                if re.search(pat, gs):
                    cluster_hits[cid].append(f"{split}/{thm_name}")
                    break

    clusters = [
        {
            "cluster_id": cid,
            "count": len(items),
            "description": cluster_desc[cid],
            "sample_ids": items[:6],
        }
        for cid, items in cluster_hits.items()
        if items
    ]
    clusters.sort(key=lambda c: c["count"], reverse=True)
    return {
        "available": True,
        "unsolved_total": unsolved_total,
        "clusters": clusters,
    }


def mine_neural_trace_oracle_gaps(
    trace_path: Path = DEFAULT_NEURAL_TRACE,
    window: int = 200,
) -> dict[str, Any]:
    """Mine recurring `step1_unsolved` cut-lemma shapes from neural proposer traces."""
    rows = _load_jsonl_tail(trace_path, limit=window)
    shape_counts: collections.Counter[str] = collections.Counter()
    shape_samples: dict[str, list[str]] = collections.defaultdict(list)
    total_unsolved_cuts = 0
    recent_proved = 0

    for row in rows:
        if row.get("outcome") == "proved":
            recent_proved += 1
        for det in row.get("details") or []:
            if not isinstance(det, dict) or det.get("status") != "step1_unsolved":
                continue
            cut = str(det.get("cut") or "").strip()
            if not cut:
                continue
            total_unsolved_cuts += 1
            if re.search(r"\b(?:exp|ln|sin|cos)\s*\(", cut):
                shape = "transcendental_exp_ln_trig"
            elif "sqrt(" in cut:
                shape = "sqrt_radical_ineq"
            elif re.search(r"\b(?:floor|ceil)\s*\(|%", cut):
                shape = "floor_ceil_modular"
            elif re.search(r"\^[3-9]|\*\s*\([^)]+\)\s*\^", cut):
                shape = "high_degree_nonneg_product"
            elif "/" in cut:
                shape = "rational_fraction_ineq"
            else:
                shape = "nonlinear_multivariate_general"
            shape_counts[shape] += 1
            if len(shape_samples[shape]) < 4 and cut not in shape_samples[shape]:
                shape_samples[shape].append(cut[:120])

    top_shapes = [
        {"shape": sh, "count": cnt, "samples": shape_samples[sh]}
        for sh, cnt in shape_counts.most_common(6)
    ]
    return {
        "rows_scanned": len(rows),
        "recent_proved": recent_proved,
        "total_step1_unsolved": total_unsolved_cuts,
        "top_shapes": top_shapes,
    }


def audit_native_theory_wireup(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Audit presence and cross-module wire-up of native Axon Mathlib Theories 1–5 + MCTS."""
    src_dir = repo_root / "crates" / "axon-proof-engine" / "src"
    lib_rs = (src_dir / "lib.rs").read_text(encoding="utf-8", errors="ignore") if (src_dir / "lib.rs").is_file() else ""
    tactics_rs = (src_dir / "tactics.rs").read_text(encoding="utf-8", errors="ignore") if (src_dir / "tactics.rs").is_file() else ""
    mcts_rs = (src_dir / "mcts_search.rs").read_text(encoding="utf-8", errors="ignore") if (src_dir / "mcts_search.rs").is_file() else ""
    main_rs = (src_dir / "main.rs").read_text(encoding="utf-8", errors="ignore") if (src_dir / "main.rs").is_file() else ""
    eco_rs = (src_dir / "ecosystem_verifier.rs").read_text(encoding="utf-8", errors="ignore") if (src_dir / "ecosystem_verifier.rs").is_file() else ""

    status: dict[str, dict[str, bool]] = {}
    unwired: list[str] = []
    missing: list[str] = []
    for mod in NATIVE_THEORY_MODULES:
        present = (src_dir / f"{mod}.rs").is_file()
        exported = f"pub mod {mod};" in lib_rs
        wired = (
            mod in tactics_rs
            or mod in mcts_rs
            or mod in eco_rs
            or (mod == "mcts_search" and "prove-mcts" in main_rs)
            or (mod == "theory_sets" and "FilterProd" in (src_dir / "ast_math.rs").read_text(encoding="utf-8", errors="ignore") if (src_dir / "ast_math.rs").is_file() else False)
        )
        status[mod] = {"present": present, "exported": exported, "wired": wired}
        if not present or not exported:
            missing.append(mod)
        elif not wired:
            unwired.append(mod)
    return {"modules": status, "missing": missing, "unwired": unwired}


def collect_axon_math_audit(
    *,
    amdb_path: Path = DEFAULT_AMDB,
    held_out_path: Path = DEFAULT_HELD_OUT,
    rsi_receipt_path: Path = DEFAULT_RSI_RECEIPT,
    rsi_history_path: Path = DEFAULT_RSI_HISTORY,
    sched_state_path: Path = DEFAULT_SCHED_STATE,
    dreamer_receipt_path: Path = DEFAULT_DREAMER_RECEIPT,
    stage4_audit_path: Path = DEFAULT_STAGE4_AUDIT,
    lora_receipt_path: Path = DEFAULT_LORA_RECEIPT,
    extended_evals_path: Path = DEFAULT_EXTENDED_EVALS,
    neural_trace_path: Path = DEFAULT_NEURAL_TRACE,
    formathlib_dag_receipt: Path = DEFAULT_FORMATHLIB_DAG_RECEIPT,
    high_impact_path: Path = DEFAULT_HIGH_IMPACT,
    multi_eval_path: Path = DEFAULT_MULTI_EVAL,
    multi_eval_history_path: Path = DEFAULT_MULTI_EVAL_HISTORY,
    dreamed_path: Path = DEFAULT_DREAMED,
    minif2f_dir: Path = DEFAULT_MINIF2F_DIR,
    math_lora_dir: Path = DEFAULT_MATH_LORA_DIR,
    math_lora_mirror: Path = DEFAULT_MATH_LORA_MIRROR,
    repo_root: Path = REPO_ROOT,
    lora_served_probe: Any = None,
    bench_probe: Any = None,
    timers_probe: Any = None,
    rust_replay_receipt: Path = DEFAULT_RUST_REPLAY_RECEIPT,
    replay_probe: Any = None,
    coalescer_probe: Any = None,
) -> dict[str, Any]:
    """Run all live Perf, RSI-loop, and Frontier Math gap checks and return structured audit."""
    findings: list[dict[str, Any]] = []

    def add_finding(
        fid: str,
        severity: str,
        category: str,
        summary: str,
        evidence: dict[str, Any],
        *,
        tier1_action: str | None = None,
        fix_spec: dict[str, Any] | None = None,
    ) -> None:
        findings.append(
            {
                "id": fid,
                "severity": severity,
                "category": category,
                "summary": summary,
                "evidence": evidence,
                "tier1_action": tier1_action,
                "fix_spec": fix_spec,
            }
        )

    held = _load_json_safe(held_out_path) or {}
    rsi = _load_json_safe(rsi_receipt_path) or {}
    sched = _load_json_safe(sched_state_path) or {}
    dreamer = _load_json_safe(dreamer_receipt_path) or {}
    stage4 = _load_json_safe(stage4_audit_path) or {}
    lora_rec = _load_json_safe(lora_receipt_path) or {}
    ext_evals = _load_json_safe(extended_evals_path) or {}
    multi_eval = _load_json_safe(multi_eval_path) or {}
    multi_hist = _load_jsonl_tail(multi_eval_history_path, limit=40)
    history = _load_jsonl_tail(rsi_history_path, limit=40)
    rust_replay = (replay_probe() if replay_probe is not None else (_load_json_safe(rust_replay_receipt) or {})) or {}
    coal = coalescer_probe() if coalescer_probe is not None else _probe_module_coalescer_fast()
    if rust_replay and (
        not bool(rust_replay.get("ok", True))
        or int(rust_replay.get("failed_decls", 0) or 0) > 0
        or int(rust_replay.get("wrong_acc", 0) or 0) != 0
    ):
        add_finding(
            "rust_dual_kernel_replay_regression",
            "HIGH",
            "soundness",
            "Rust dual-kernel shared-DAG replay regression detected (WrongAcc / failed_decls != 0).",
            {
                "ok": bool(rust_replay.get("ok", False)),
                "wrong_acc": int(rust_replay.get("wrong_acc", 0) or 0),
                "failed_decls": int(rust_replay.get("failed_decls", 0) or 0),
            },
        )
    if coal and (not bool(coal.get("ok", True)) or int(coal.get("wrong_acc", 0) or 0) != 0):
        add_finding(
            "lean4_module_coalescer_regression",
            "HIGH",
            "soundness",
            "Lean 4 module coalescer regression detected (WrongAcc / ok != True).",
            {"ok": bool(coal.get("ok", False)), "wrong_acc": int(coal.get("wrong_acc", 0) or 0)},
        )

    # 1. CRITICAL: WrongAcc soundness invariant across all receipts
    wrong_accs = {
        "held_out": int(held.get("wrong_acc", 0) or 0),
        "rsi_receipt": int(rsi.get("wrong_acc", 0) or 0),
        "dreamer": int(dreamer.get("wrong_acc", 0) or 0),
        "stage4": int(stage4.get("wrong_acc", 0) or 0),
        "lora_trainer": int(lora_rec.get("wrong_acc", 0) or 0),
        "extended_evals": int(ext_evals.get("wrong_acc", 0) or 0),
        "multi_eval": int(multi_eval.get("wrong_acc", 0) or 0),
    }
    if any(v != 0 for v in wrong_accs.values()):
        add_finding(
            "wrong_acc_nonzero",
            "CRITICAL",
            "soundness",
            f"SOUNDNESS VIOLATION: non-zero wrong_acc detected: {wrong_accs}",
            wrong_accs,
        )

    # 1b. HIGH: Lean 4.34.1 formalization export parity ratchet
    lc = rsi.get("lean4_crosscheck") if isinstance(rsi.get("lean4_crosscheck"), dict) else {}
    if lc and (int(lc.get("failed_count", 0) or 0) > 0 or int(lc.get("wrong_acc", 0) or 0) != 0):
        add_finding(
            "lean4_export_parity_regression",
            "HIGH",
            "soundness",
            f"Lean 4.34.1 formalization export parity regression: failed={lc.get('failed_count', 0)}, wrong_acc={lc.get('wrong_acc', 0)}",
            {"failed_count": int(lc.get("failed_count", 0) or 0), "wrong_acc": int(lc.get("wrong_acc", 0) or 0)},
        )

    # 1c. HIGH: ForMathlib /dev/shm DAG parity ratchet
    dag = _load_json_safe(formathlib_dag_receipt) or {}
    if dag and (not bool(dag.get("ok", True)) or int(dag.get("failed", 0) or 0) > 0 or int(dag.get("wrong_acc", 0) or 0) != 0):
        add_finding(
            "formathlib_dag_parity_regression",
            "HIGH",
            "soundness",
            f"ForMathlib /dev/shm DAG parity regression: ok={dag.get('ok', True)}, failed={dag.get('failed', 0)}, wrong_acc={dag.get('wrong_acc', 0)}",
            {"ok": bool(dag.get("ok", True)), "failed": int(dag.get("failed", 0) or 0), "wrong_acc": int(dag.get("wrong_acc", 0) or 0)},
        )

    # 2. CRITICAL: neural_symbolic_pass runtime exception
    nsp = rsi.get("neural_symbolic_pass") if isinstance(rsi.get("neural_symbolic_pass"), dict) else {}
    if nsp.get("error"):
        add_finding(
            "neural_proposer_runtime_error",
            "CRITICAL",
            "rsi_loop_gap",
            f"neural_symbolic_pass raised runtime error: {nsp.get('error')}",
            {"error": nsp.get("error"), "ts_et": rsi.get("ts_et")},
            fix_spec={
                "target_files": ["tools/omniworld/axon_math_neural_proposer.py"],
                "domain": "python_math_tools",
                "verify_cmd": f"python3 {repo_root}/tools/omniworld/axon_math_neural_proposer.py --self-test",
                "prompt": (
                    f"Fix the runtime error in tools/omniworld/axon_math_neural_proposer.py reported by live "
                    f"LATEST_FRONTIER_RSI_RECEIPT.json: {nsp.get('error')}. Add a regression assertion in self_test()."
                ),
            },
        )

    # 3. CRITICAL: MiniF2F regression below historical peak
    cur_minif2f = int(held.get("minif2f_total_proved", 0) or 0)
    peak_hist_minif2f = max(
        [int(r.get("minif2f_total_proved") or 0) for r in history]
        + [int(sched.get("last_minif2f_total_proved") or 0), cur_minif2f]
    )
    if cur_minif2f > 0 and cur_minif2f < peak_hist_minif2f:
        add_finding(
            "minif2f_regression",
            "CRITICAL",
            "frontier_math_gap",
            f"Held-out MiniF2F regressed from peak {peak_hist_minif2f} to {cur_minif2f} / 488",
            {"current": cur_minif2f, "peak": peak_hist_minif2f},
        )

    # 4. CRITICAL / HIGH: Stage-4 drift or unwired backlog
    s4_states = stage4.get("by_state") if isinstance(stage4.get("by_state"), dict) else {}
    drifted = int(s4_states.get("DRIFT_DETECTED", 0) or 0)
    unwired_s4 = int(s4_states.get("UNWIRED_BACKLOG", 0) or 0)
    s4_cov = float(stage4.get("coverage_pct", 100.0) or 100.0)
    if drifted > 0:
        add_finding(
            "stage4_drift_detected",
            "CRITICAL",
            "rsi_loop_gap",
            f"Stage-4 promoted invariants have {drifted} drifted anchors",
            {"drifted": drifted, "coverage_pct": s4_cov},
            tier1_action="run_stage4_promote",
        )
    elif unwired_s4 > 0 or (stage4 and s4_cov < 100.0):
        add_finding(
            "stage4_unwired_backlog",
            "HIGH",
            "rsi_loop_gap",
            f"Stage-4 has {unwired_s4} unwired I3+ theorems (coverage {s4_cov:.2f}%)",
            {"unwired": unwired_s4, "coverage_pct": s4_cov},
            tier1_action="run_stage4_promote",
        )

    # 5. HIGH: Math LoRA trained on disk but unloaded from live serving
    lora_on_disk = (math_lora_mirror / "adapter_model.safetensors").is_file() or (
        math_lora_dir / "adapter_model.safetensors"
    ).is_file()
    lora_served = bool(lora_served_probe()) if lora_served_probe is not None else _probe_math_lora_served()
    if lora_on_disk and not lora_served:
        add_finding(
            "math_lora_unloaded",
            "HIGH",
            "rsi_loop_gap",
            "Trained Math LoRA weights exist on disk but are not served on GPU 0",
            {"lora_on_disk": True, "lora_served": False},
            tier1_action="hotload_math_lora",
        )

    # 6. HIGH: Scheduler stuck in COOLDOWN despite real discoveries
    last10 = history[-10:]
    skip_cnt = sum(1 for r in last10 if r.get("scheduler_mode") == "COOLDOWN_SKIP")
    recent_real = int(rsi.get("new_real_discoveries", 0) or 0)
    cz = int(sched.get("consecutive_zero_yield", 0) or 0)
    if (len(last10) >= 6 and skip_cnt > len(last10) // 2 and recent_real > 0) or (
        sched.get("mode") == "COOLDOWN" and cz >= 3 and recent_real > 0
    ):
        add_finding(
            "scheduler_cooldown_trap",
            "HIGH",
            "rsi_loop_gap",
            f"Scheduler trapped in COOLDOWN (skips={skip_cnt}/{len(last10)}, cz={cz}) despite recent_real_disc={recent_real}",
            {"skips_last10": skip_cnt, "consecutive_zero_yield": cz, "recent_real_discoveries": recent_real},
            tier1_action="reset_stuck_cooldown",
        )

    # 7. HIGH: AMDB winners lagging behind HIGH_IMPACT_LEDGER or dreamed_theorems
    if amdb_path.is_file():
        amdb_mtime = amdb_path.stat().st_mtime
        lagging_srcs = [
            str(p)
            for p in (high_impact_path, dreamed_path)
            if p.is_file() and p.stat().st_mtime > amdb_mtime + 120.0
        ]
        if lagging_srcs:
            add_finding(
                "amdb_winners_lagging",
                "HIGH",
                "rsi_loop_gap",
                f"AMDB is older than {len(lagging_srcs)} verified winner ledger(s); auto-sync needed",
                {"amdb_path": str(amdb_path), "newer_ledgers": lagging_srcs},
                tier1_action="import_winners_amdb",
            )

    # 8. Perf checks (live bench + held-out + RSI cycle latency)
    bench = bench_probe() if bench_probe is not None else (
        _probe_bench(_find_axon_proof_bin(), amdb_path) if amdb_path.is_file() else None
    )
    if isinstance(bench, dict):
        if int(bench.get("wrong_acc", 0) or 0) != 0:
            add_finding(
                "bench_wrong_acc_nonzero",
                "CRITICAL",
                "soundness",
                f"Live axon-proof bench returned wrong_acc={bench.get('wrong_acc')}",
                bench,
            )
        cps = float(bench.get("checks_per_sec", 0.0) or 0.0)
        if 0.0 < cps < 100000.0:
            add_finding(
                "perf_checks_per_sec_regression",
                "MEDIUM",
                "performance",
                f"Prover throughput dropped to {cps:.0f} checks/s (< 100,000 target)",
                {"checks_per_sec": cps, "batch_1000_wall_ms": bench.get("batch_1000_wall_ms")},
            )
        if "parallel_checks_per_sec" in bench:
            par_cps = float(bench.get("parallel_checks_per_sec", 0.0) or 0.0)
            if 0.0 < par_cps < 500000.0:
                add_finding(
                    "perf_parallel_checks_per_sec_regression",
                    "MEDIUM",
                    "performance",
                    f"Parallel prover throughput dropped to {par_cps:.0f} checks/s (< 500,000 target)",
                    {"parallel_checks_per_sec": par_cps},
                )
        cold_ms = float(bench.get("cold_amdb_load_ms", 0.0) or 0.0)
        if cold_ms > 40.0:
            add_finding(
                "perf_cold_amdb_load_creep",
                "MEDIUM",
                "performance",
                f"Cold AMDB load reached {cold_ms:.2f} ms (> 40 ms threshold)",
                {"cold_amdb_load_ms": cold_ms, "amdb_decls": rsi.get("amdb_decls")},
            )

    minif2f_wall = float(held.get("wall_ms", 0.0) or 0.0)
    if minif2f_wall > 2000.0:
        add_finding(
            "perf_minif2f_wall_ms_creep",
            "MEDIUM",
            "performance",
            f"MiniF2F 488-problem eval wall time reached {minif2f_wall:.1f} ms (> 2000 ms)",
            {"wall_ms": minif2f_wall, "minif2f_total_proved": cur_minif2f},
        )

    rsi_wall = float(rsi.get("wall_ms", 0.0) or 0.0)
    if rsi_wall > 45000.0:
        add_finding(
            "perf_rsi_cycle_wall_ms_creep",
            "MEDIUM",
            "performance",
            f"Frontier RSI cycle wall time reached {rsi_wall:.1f} ms (> 45,000 ms)",
            {"wall_ms": rsi_wall},
        )

    # 9. Systemd core timer health
    timer_states = timers_probe() if timers_probe is not None else _probe_timers()
    inactive_timers = [u for u, st in timer_states.items() if st != "active"]
    if inactive_timers:
        add_finding(
            "systemd_timer_inactive",
            "MEDIUM",
            "rsi_loop_gap",
            f"Inactive Axon Math systemd timers: {', '.join(inactive_timers)}",
            {"timer_states": timer_states},
        )

    # 10. Frontier Math Gap Mining (MiniF2F cluster + neural trace step1_unsolved + Theory 1-5 wire-up)
    minif2f_gaps = mine_minif2f_frontier_gaps(minif2f_dir=minif2f_dir, held_out_report=held)
    if minif2f_gaps.get("available") and minif2f_gaps.get("clusters"):
        top_c = minif2f_gaps["clusters"][0]
        if int(top_c["count"]) >= 3:
            add_finding(
                f"frontier_minif2f_cluster_{top_c['cluster_id']}",
                "HIGH",
                "frontier_math_gap",
                f"Top unsolved MiniF2F cluster `{top_c['cluster_id']}` blocks {top_c['count']} problems ({top_c['description']})",
                top_c,
                fix_spec={
                    "target_files": ["tools/omniworld/axon_math_eval_bench.py"],
                    "domain": "python_math_tools",
                    "verify_cmd": f"python3 {repo_root}/tools/omniworld/axon_math_eval_bench.py --self-test",
                    "require_minif2f_gain": True,
                    "prompt": (
                        f"Add a sound, exact Layer-0 lowering rule in tools/omniworld/axon_math_eval_bench.py "
                        f"for the top unsolved MiniF2F cluster `{top_c['cluster_id']}` ({top_c['description']}), "
                        f"targeting concrete samples {top_c['sample_ids'][:4]}. Preserve WrongAcc==0 and add self-test cases."
                    ),
                },
            )

    trace_gaps = mine_neural_trace_oracle_gaps(trace_path=neural_trace_path, window=200)
    if trace_gaps["rows_scanned"] >= 40 and trace_gaps["recent_proved"] == 0:
        top_shape = trace_gaps["top_shapes"][0] if trace_gaps["top_shapes"] else None
        add_finding(
            "neural_proposer_yield_drought",
            "HIGH",
            "frontier_math_gap",
            f"Neural proposer proved 0 / {trace_gaps['rows_scanned']} recent rounds (top stall: {top_shape['shape'] if top_shape else 'none'})",
            trace_gaps,
        )

    if dreamer and int(dreamer.get("high_impact_added", 0) or 0) == 0 and int(dreamer.get("sharpened_after_o1", 0) or 0) == 0:
        add_finding(
            "dreamer_i3_drought",
            "MEDIUM",
            "rsi_loop_gap",
            "Latest Dreamer cycle produced 0 I3+ promotions and 0 O1-sharpened repairs",
            {
                "verified_novel": dreamer.get("verified_novel"),
                "falsified_by_o1": dreamer.get("falsified_by_o1"),
                "high_impact_added": dreamer.get("high_impact_added"),
                "sharpened_after_o1": dreamer.get("sharpened_after_o1"),
            },
        )

    wireup = audit_native_theory_wireup(repo_root=repo_root)
    if wireup["missing"]:
        add_finding(
            "native_theory_missing",
            "HIGH",
            "frontier_math_gap",
            f"Missing native Mathlib modules: {', '.join(wireup['missing'])}",
            wireup,
        )
    elif wireup["unwired"]:
        add_finding(
            "native_theory_unwired",
            "MEDIUM",
            "frontier_math_gap",
            f"Native Mathlib modules not yet wired into tactics/MCTS: {', '.join(wireup['unwired'])}",
            wireup,
        )

    # 11. Extended 6-Benchmark RSI Evaluations (Red-Team Soundness, Native Theories/MCTS, BV/Alive2, Subsystem, Clean LoRA A/B)
    if ext_evals:
        rt = ext_evals.get("adversarial_redteam") or {}
        if int(rt.get("false_proved", 0) or 0) > 0:
            add_finding(
                "extended_redteam_soundness_breach",
                "CRITICAL",
                "soundness",
                f"Adversarial red-team proved {rt.get('false_proved')} false traps: {rt.get('false_proved_ids')}",
                rt,
            )
        bv = ext_evals.get("bv_fp_alive2") or {}
        if bv and not bv.get("ok"):
            add_finding(
                "extended_bv_alive2_regression",
                "CRITICAL",
                "soundness",
                "Compiler/SIMD BV-SAT + Alive2 translation-validation regression detected",
                bv,
            )
        nt = ext_evals.get("native_theories_mcts") or {}
        if nt and int(nt.get("proved", 0)) < int(nt.get("total", 0)):
            add_finding(
                "extended_native_theories_regression",
                "HIGH",
                "frontier_math_gap",
                f"Native Theories 1-5 + MCTS suite dropped to {nt.get('proved')}/{nt.get('total')}",
                nt,
            )
        ab_cl = (ext_evals.get("math_lora_ab_clean") or {}).get("neural_proposer") or {}
        rl = ab_cl.get("real_math_lora") or {}
        if int(rl.get("total", 0)) >= 20 and ab_cl.get("clean_lift_delta") is not None and float(ab_cl["clean_lift_delta"]) < -0.02:
            add_finding(
                "extended_math_lora_negative_clean_lift",
                "HIGH",
                "rsi_loop_gap",
                f"Clean Math LoRA A/B lift is negative ({ab_cl['clean_lift_delta']}) over {rl.get('total')} real LoRA queries",
                ab_cl,
            )

    # 12. Multi-Axis RSI Evaluation Suite (5 suites)
    multi_eval_ood_proved = None
    multi_eval_o1_recall_pct = None
    multi_eval_applied_proved = None
    multi_eval_olympiad_proved = None
    if multi_eval:
        if int(multi_eval.get("false_proved_total", 0) or 0) > 0:
            add_finding(
                "multi_eval_false_proved",
                "CRITICAL",
                "soundness",
                f"Multi-Axis RSI Evaluation Suite proved {multi_eval.get('false_proved_total')} false statements",
                {"false_proved_total": multi_eval.get("false_proved_total")},
            )
        suites = multi_eval.get("suites") or {}
        if not isinstance(suites, dict):
            suites = {}

        def _suite_proved(suite_key: str, *field_names: str) -> int | None:
            suite = suites.get(suite_key) or {}
            if isinstance(suite, dict):
                for fn in field_names:
                    if suite.get(fn) is not None:
                        try:
                            return int(suite.get(fn) or 0)
                        except (TypeError, ValueError):
                            pass
            for fn in field_names:
                if multi_eval.get(fn) is not None:
                    try:
                        return int(multi_eval.get(fn) or 0)
                    except (TypeError, ValueError):
                        pass
            return None

        def _hist_proved(record: dict[str, Any], suite_key: str, *field_names: str) -> int | None:
            if not isinstance(record, dict):
                return None
            rec_suites = record.get("suites") or {}
            if isinstance(rec_suites, dict):
                suite = rec_suites.get(suite_key) or {}
                if isinstance(suite, dict):
                    for fn in field_names:
                        if suite.get(fn) is not None:
                            try:
                                return int(suite.get(fn) or 0)
                            except (TypeError, ValueError):
                                pass
            for fn in field_names:
                if record.get(fn) is not None:
                    try:
                        return int(record.get(fn) or 0)
                    except (TypeError, ValueError):
                        pass
            return None

        mut = suites.get("mutation_falsify") or {}
        if isinstance(mut, dict):
            multi_eval_o1_recall_pct = mut.get("o1_falsify_recall_pct")
            if int(mut.get("total", 0) or 0) > 0 and float(mut.get("o1_falsify_recall_pct", 100.0) or 0.0) < 85.0:
                add_finding(
                    "multi_eval_o1_falsify_recall_low",
                    "HIGH",
                    "frontier_math_gap",
                    f"Multi-eval O1 falsify recall dropped to {mut.get('o1_falsify_recall_pct')}% (< 85%)",
                    mut,
                )
        multi_eval_applied_proved = _suite_proved("applied_pillars", "applied_pillars_proved", "proved")
        multi_eval_olympiad_proved = _suite_proved("olympiad_putnam", "olympiad_putnam_proved", "proved")
        multi_eval_ood_proved = _suite_proved("lean_workbook_ood", "lean_workbook_ood_proved", "ood_proved", "proved")
        for suite_key, field_names, label in (
            ("applied_pillars", ("applied_pillars_proved", "proved"), "applied_pillars_proved"),
            ("olympiad_putnam", ("olympiad_putnam_proved", "proved"), "olympiad_putnam_proved"),
            ("lean_workbook_ood", ("lean_workbook_ood_proved", "ood_proved", "proved"), "lean_workbook_ood_proved"),
        ):
            current = _suite_proved(suite_key, *field_names)
            if current is None:
                continue
            peaks = [_hist_proved(r, suite_key, *field_names) for r in multi_hist]
            peaks = [p for p in peaks if p is not None]
            if peaks and current < max(peaks):
                add_finding(
                    "multi_eval_suite_regression",
                    "HIGH",
                    "frontier_math_gap",
                    f"Multi-eval {label} regressed from peak {max(peaks)} to {current}",
                    {"suite": suite_key, "field": label, "current": current, "peak": max(peaks)},
                )
        applied = suites.get("applied_pillars") or {}
        if isinstance(applied, dict):
            breakdown = applied.get("pillar_breakdown") or {}
            if isinstance(breakdown, dict):
                for pillar, vals in breakdown.items():
                    if isinstance(vals, dict) and float(vals.get("pass_pct", 100.0) or 0.0) < 80.0:
                        add_finding(
                            "multi_eval_applied_pillar_gap",
                            "MEDIUM",
                            "frontier_math_gap",
                            f"Multi-eval applied pillar '{pillar}' pass rate {vals.get('pass_pct')}% (< 80%)",
                            {"pillar": pillar, **vals},
                        )
                        break

    findings.sort(key=lambda f: (SEVERITY_RANK.get(f["severity"], 9), f["id"]))
    counts = dict(collections.Counter(f["severity"] for f in findings))
    return {
        "schema": SCHEMA,
        "ts_et": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wrong_acc": 0 if not any(v != 0 for v in wrong_accs.values()) else 1,
        "severity_counts": {s: counts.get(s, 0) for s in ("CRITICAL", "HIGH", "MEDIUM", "REPORT_ONLY")},
        "metrics": {
            "minif2f_total_proved": cur_minif2f,
            "minif2f_pass_pct": held.get("minif2f_pass_pct"),
            "minif2f_wall_ms": minif2f_wall,
            "amdb_decls": rsi.get("amdb_decls"),
            "scheduler_mode": sched.get("mode"),
            "consecutive_zero_yield": cz,
            "lora_served": lora_served,
            "stage4_coverage_pct": s4_cov,
            "checks_per_sec": (bench or {}).get("checks_per_sec"),
            "cold_amdb_load_ms": (bench or {}).get("cold_amdb_load_ms"),
            "rsi_wall_ms": rsi_wall,
            "multi_eval_ood_proved": multi_eval_ood_proved,
            "multi_eval_o1_recall_pct": multi_eval_o1_recall_pct,
            "multi_eval_applied_proved": multi_eval_applied_proved,
            "multi_eval_olympiad_proved": multi_eval_olympiad_proved,
        },
        "frontier_gaps": {
            "minif2f_clusters": minif2f_gaps,
            "neural_trace_oracle_gaps": trace_gaps,
            "native_theory_wireup": wireup,
        },
        "speedup_parity_ratchets": {
            "checks_per_sec": float(bench.get("checks_per_sec", 0.0) or 0.0) if isinstance(bench, dict) else None,
            "parallel_checks_per_sec": float(bench.get("parallel_checks_per_sec", 0.0) or 0.0) if isinstance(bench, dict) else None,
            "lean4_exports_failed": int(lc.get("failed_count", 0) or 0) if lc else None,
            "formathlib_dag_verified": int(dag.get("verified", 0) or 0) if dag else None,
            "formathlib_dag_failed": int(dag.get("failed", 0) or 0) if dag else None,
            "rust_dual_kernel_replay_proved": int(
                rust_replay.get("proved_decls", rust_replay.get("proved", 0)) or 0
            ) if rust_replay else None,
            "rust_dual_kernel_replay_failed": int(rust_replay.get("failed_decls", 0) or 0) if rust_replay else None,
            "rust_dual_kernel_dedup_x": float(
                rust_replay.get("dedup_decl_ratio_x", rust_replay.get("dedup_x", 0.0)) or 0.0
            ) if rust_replay else None,
            "module_coalescer_ok": bool(coal.get("ok", True)) if coal else None,
        },
        "findings": findings,
    }


def apply_tier1_auto_heals(
    audit: dict[str, Any],
    *,
    amdb_path: Path = DEFAULT_AMDB,
    sched_state_path: Path = DEFAULT_SCHED_STATE,
    high_impact_path: Path = DEFAULT_HIGH_IMPACT,
    dreamed_path: Path = DEFAULT_DREAMED,
    math_lora_dir: Path = DEFAULT_MATH_LORA_DIR,
    math_lora_mirror: Path = DEFAULT_MATH_LORA_MIRROR,
    action_handlers: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Execute Tier 1 deterministic, zero-code-risk auto-heals for eligible findings."""
    heals: list[dict[str, Any]] = []
    handlers = action_handlers or {}

    for f in audit.get("findings", []):
        act = f.get("tier1_action")
        if not act:
            continue
        if act in handlers:
            res = handlers[act](f)
            heals.append({"finding_id": f["id"], "action": act, "ok": bool(res.get("ok")), "detail": res})
            continue

        if act == "hotload_math_lora":
            try:
                from axon_math_lora_trainer import GPU0_CERED_PORT, MATH_LORA_NAME, hotload_math_lora_on_gpu0

                lora_path = math_lora_mirror if (math_lora_mirror / "adapter_model.safetensors").is_file() else math_lora_dir
                res = hotload_math_lora_on_gpu0(port=GPU0_CERED_PORT, lora_name=MATH_LORA_NAME, lora_path=lora_path)
                heals.append({"finding_id": f["id"], "action": act, "ok": bool(res.get("ok")), "detail": res})
            except Exception as exc:
                heals.append({"finding_id": f["id"], "action": act, "ok": False, "detail": {"error": str(exc)[:200]}})

        elif act == "import_winners_amdb":
            try:
                bin_path = _find_axon_proof_bin()
                imported_total = 0
                latest_decls = None
                for src in (high_impact_path, dreamed_path):
                    if src.is_file():
                        proc = subprocess.run(
                            [str(bin_path), "import-winners", str(src), str(amdb_path)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                        if proc.returncode == 0:
                            out = json.loads(proc.stdout)
                            imported_total += int(out.get("imported", 0))
                            latest_decls = out.get("total_decls")
                heals.append(
                    {
                        "finding_id": f["id"],
                        "action": act,
                        "ok": True,
                        "detail": {"imported": imported_total, "total_decls": latest_decls},
                    }
                )
            except Exception as exc:
                heals.append({"finding_id": f["id"], "action": act, "ok": False, "detail": {"error": str(exc)[:200]}})

        elif act == "run_stage4_promote":
            try:
                proc = subprocess.run(
                    [sys.executable, str(STAGE4_PROMOTER), "--promote", "--audit"],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                heals.append(
                    {
                        "finding_id": f["id"],
                        "action": act,
                        "ok": proc.returncode == 0,
                        "detail": {"rc": proc.returncode, "tail": proc.stdout[-240:]},
                    }
                )
            except Exception as exc:
                heals.append({"finding_id": f["id"], "action": act, "ok": False, "detail": {"error": str(exc)[:200]}})

        elif act == "reset_stuck_cooldown":
            try:
                sched = _load_json_safe(sched_state_path) or {}
                sched["consecutive_zero_yield"] = 0
                sched["mode"] = "CRUISE"
                sched["cooldown_until_epoch"] = 0.0
                _save_json_atomic(sched_state_path, sched)
                heals.append({"finding_id": f["id"], "action": act, "ok": True, "detail": {"mode": "CRUISE"}})
            except Exception as exc:
                heals.append({"finding_id": f["id"], "action": act, "ok": False, "detail": {"error": str(exc)[:200]}})

    return heals


def _git_files_dirty(repo_root: Path, rel_paths: list[str]) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--", *rel_paths],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return bool(proc.stdout.strip())


def _git_diff_text(repo_root: Path, rel_paths: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--", *rel_paths],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return proc.stdout


def _git_revert_files(repo_root: Path, rel_paths: list[str]) -> None:
    subprocess.run(
        ["git", "-C", str(repo_root), "checkout", "--", *rel_paths],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def apply_tier2_code_fixes(
    audit: dict[str, Any],
    *,
    max_fixes: int = 2,
    repo_root: Path = REPO_ROOT,
    micode_runner_fn: Any = None,
    dual_reviewer_fn: Any = None,
    minif2f_eval_fn: Any = None,
    commit_changes: bool = True,
) -> list[dict[str, Any]]:
    """Tier 2 guarded self-patching for unresolved CRITICAL/HIGH/MEDIUM findings with safe `fix_spec`."""
    results: list[dict[str, Any]] = []
    if max_fixes <= 0:
        return results

    candidates = [
        f
        for f in audit.get("findings", [])
        if f.get("severity") in ("CRITICAL", "HIGH", "MEDIUM")
        and isinstance(f.get("fix_spec"), dict)
        and not f.get("tier1_action")
    ][:max_fixes]

    for f in candidates:
        spec = f["fix_spec"]
        targets = [str(t) for t in spec.get("target_files") or [] if str(t).strip()]
        if not targets:
            continue
        # Hard guard: never touch frozen baselines or Cargo.lock
        if any(Path(t).name in FROZEN_BASELINES or Path(t).name == "Cargo.lock" for t in targets):
            results.append({"finding_id": f["id"], "status": "blocked_protected_file", "targets": targets})
            continue
        # Hard guard: never auto-patch files with uncommitted manual edits!
        if micode_runner_fn is None and _git_files_dirty(repo_root, targets):
            results.append({"finding_id": f["id"], "status": "skipped_dirty_target", "targets": targets})
            continue

        before_minif2f = int((audit.get("metrics") or {}).get("minif2f_total_proved") or 0)
        verify_cmd = str(spec["verify_cmd"])
        prompt = str(spec["prompt"])
        domain = str(spec.get("domain", "python_math_tools"))

        # Step 1: Run micode_first_runner.py (2 attempts / 300s cap)
        if micode_runner_fn is not None:
            m_res = micode_runner_fn(prompt=prompt, targets=targets, verify_cmd=verify_cmd, domain=domain)
        else:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(MICODE_RUNNER),
                    "run",
                    "--prompt",
                    prompt,
                    "--repo",
                    str(repo_root),
                    "--verify-cmd",
                    verify_cmd,
                    "--domain",
                    domain,
                    "--max-attempts",
                    "2",
                    "--timeout-s",
                    "300",
                    "--dual-review",
                ],
                capture_output=True,
                text=True,
                timeout=360,
                check=False,
            )
            try:
                m_res = json.loads(proc.stdout)
            except ValueError:
                m_res = {"ok": False, "local_resolved": False, "error": proc.stderr[-240:]}

        if not m_res.get("local_resolved"):
            if micode_runner_fn is None:
                _git_revert_files(repo_root, targets)
            results.append(
                {
                    "finding_id": f["id"],
                    "status": "reverted_micode_unresolved",
                    "escalation_id": m_res.get("escalation_id"),
                    "error": str(m_res.get("error", ""))[:200],
                }
            )
            continue

        # Step 2: Mandatory non-empty diff gate (catches empty-diff false positives!)
        diff_text = str(m_res.get("_mock_diff")) if micode_runner_fn is not None and "_mock_diff" in m_res else _git_diff_text(repo_root, targets)
        if not diff_text.strip():
            if micode_runner_fn is None:
                _git_revert_files(repo_root, targets)
            results.append({"finding_id": f["id"], "status": "reverted_empty_diff"})
            continue

        # Step 3: Optional strict MiniF2F held-out improvement gate (`WrongAcc == 0`)
        if spec.get("require_minif2f_gain"):
            if minif2f_eval_fn is not None:
                eval_out = minif2f_eval_fn()
            else:
                ev = subprocess.run([sys.executable, str(EVAL_BENCH)], capture_output=True, text=True, timeout=120, check=False)
                eval_out = json.loads(ev.stdout) if ev.returncode == 0 else {"wrong_acc": 1, "minif2f_total_proved": 0}
            if int(eval_out.get("wrong_acc", 1)) != 0 or int(eval_out.get("minif2f_total_proved", 0)) <= before_minif2f:
                if micode_runner_fn is None:
                    _git_revert_files(repo_root, targets)
                results.append(
                    {
                        "finding_id": f["id"],
                        "status": "reverted_no_minif2f_gain",
                        "before": before_minif2f,
                        "after": eval_out.get("minif2f_total_proved"),
                        "wrong_acc": eval_out.get("wrong_acc"),
                    }
                )
                continue

        # Step 4: Mandatory Dual Code Review gate (`final_verdict == APPROVE`, `static_ok`, `verify_ok`)
        with tempfile.NamedTemporaryFile("w", suffix=".diff", delete=False, encoding="utf-8") as df:
            df.write(diff_text)
            diff_path = Path(df.name)
        try:
            if dual_reviewer_fn is not None:
                rev = dual_reviewer_fn(diff_path=diff_path, verify_cmd=verify_cmd)
            else:
                rproc = subprocess.run(
                    [
                        sys.executable,
                        str(DUAL_REVIEWER),
                        "--diff-file",
                        str(diff_path),
                        "--verify-cmd",
                        verify_cmd,
                        "--neon-effort",
                        "low",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=150,
                    check=False,
                )
                rev = json.loads(rproc.stdout) if rproc.returncode == 0 else {}
        finally:
            try:
                diff_path.unlink()
            except OSError:
                pass

        rcpt = rev.get("receipt") if isinstance(rev.get("receipt"), dict) else rev
        approved = (
            rcpt.get("final_verdict") == "APPROVE"
            and bool(rcpt.get("static_ok"))
            and bool(rcpt.get("verify_ok"))
        )
        if not approved:
            if micode_runner_fn is None:
                _git_revert_files(repo_root, targets)
            results.append(
                {
                    "finding_id": f["id"],
                    "status": "reverted_dual_review_rejected",
                    "final_verdict": rcpt.get("final_verdict"),
                }
            )
            continue

        # Step 5: Clean targeted commit (never co-author trailers, never unrelated files)
        commit_sha = None
        if commit_changes and micode_runner_fn is None:
            cproc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_root),
                    "commit",
                    "--only",
                    *targets,
                    "-m",
                    f"axon-math(rsi-6h): auto-fix {f['id']}",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if cproc.returncode == 0:
                hproc = subprocess.run(
                    ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                commit_sha = hproc.stdout.strip()
        results.append(
            {
                "finding_id": f["id"],
                "status": "applied_and_approved",
                "targets": targets,
                "commit_sha": commit_sha,
            }
        )

    return results


def render_audit_markdown(report: dict[str, Any]) -> str:
    m = report.get("metrics") or {}
    sc = report.get("severity_counts") or {}
    lines = [
        f"# Axon Math 6-Hour Perf, RSI Loop & Frontier Gap Audit ({report.get('ts_et')})",
        "",
        f"- **WrongAcc:** `{report.get('wrong_acc', 0)}` | **Findings:** `CRITICAL={sc.get('CRITICAL', 0)}`, `HIGH={sc.get('HIGH', 0)}`, `MEDIUM={sc.get('MEDIUM', 0)}`",
        f"- **MiniF2F:** `{m.get('minif2f_total_proved')}/488` (`{m.get('minif2f_pass_pct')}%`, `{m.get('minif2f_wall_ms')} ms`) | **AMDB Decls:** `{m.get('amdb_decls')}`",
        f"- **Scheduler:** `{m.get('scheduler_mode')}` (`cz={m.get('consecutive_zero_yield')}`) | **Math LoRA Live:** `{m.get('lora_served')}` | **Stage-4:** `{m.get('stage4_coverage_pct')}%`",
        f"- **Prover Bench:** `{m.get('checks_per_sec')} checks/s`, cold AMDB `{m.get('cold_amdb_load_ms')} ms` | **RSI Cycle:** `{m.get('rsi_wall_ms')} ms`",
        "",
        "## Prioritized Findings",
    ]
    findings = report.get("findings") or []
    if not findings:
        lines.append("- None — all performance, RSI loop, and frontier math checks are green.")
    else:
        for f in findings:
            lines.append(f"- **[{f['severity']}]** `{f['id']}` ({f['category']}): {f['summary']}")

    fg = (report.get("frontier_gaps") or {}).get("minif2f_clusters") or {}
    if fg.get("clusters"):
        lines.extend(["", "## Top Unsolved MiniF2F Frontier Clusters"])
        for c in fg["clusters"][:6]:
            lines.append(f"- `{c['cluster_id']}`: **{c['count']}** problems — {c['description']} (e.g. {', '.join(c['sample_ids'][:3])})")

    t1 = report.get("tier1_heals") or []
    t2 = report.get("tier2_fixes") or []
    lines.extend(["", "## Actions Taken"])
    if not t1 and not t2:
        lines.append("- No auto-heals or code patches triggered.")
    for h in t1:
        lines.append(f"- **Tier 1 (`{h['action']}`):** `{h['finding_id']}` -> `ok={h['ok']}`")
    for x in t2:
        lines.append(f"- **Tier 2:** `{x['finding_id']}` -> `{x['status']}` (commit={x.get('commit_sha')})")
    lines.append("")
    return "\n".join(lines)


def run_perf_gap_rsi_cycle(
    *,
    mode: str = "auto-fix",
    max_fixes: int = 2,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    history_out: Path = DEFAULT_HISTORY_OUT,
    audit_kwargs: dict[str, Any] | None = None,
    tier1_kwargs: dict[str, Any] | None = None,
    tier2_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    report = collect_axon_math_audit(**(audit_kwargs or {}))
    tier1_heals: list[dict[str, Any]] = []
    tier2_fixes: list[dict[str, Any]] = []

    if mode in ("tier1-only", "auto-fix"):
        tier1_heals = apply_tier1_auto_heals(report, **(tier1_kwargs or {}))
    if mode == "auto-fix" and int(report.get("wrong_acc", 1)) == 0:
        tier2_fixes = apply_tier2_code_fixes(report, max_fixes=max_fixes, **(tier2_kwargs or {}))

    report["mode"] = mode
    report["tier1_heals"] = tier1_heals
    report["tier2_fixes"] = tier2_fixes
    report["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    _save_json_atomic(out_json, report)
    _save_text_atomic(out_md, render_audit_markdown(report))

    _guard_not_frozen(history_out)
    history_out.parent.mkdir(parents=True, exist_ok=True)
    hist_row = {
        "schema": f"{SCHEMA}.history",
        "ts_et": report["ts_et"],
        "mode": mode,
        "wrong_acc": report["wrong_acc"],
        "severity_counts": report["severity_counts"],
        "tier1_heals_ok": sum(1 for h in tier1_heals if h.get("ok")),
        "tier2_applied": sum(1 for x in tier2_fixes if x.get("status") == "applied_and_approved"),
        "wall_ms": report["wall_ms"],
    }
    with history_out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(hist_row, sort_keys=True) + "\n")
    return report


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        held = root / "held.json"
        rsi = root / "rsi.json"
        hist = root / "hist.jsonl"
        sched = root / "sched.json"
        dream = root / "dream.json"
        s4 = root / "stage4.json"
        lora_r = root / "lora.json"
        trace = root / "trace.jsonl"
        amdb = root / "amdb.amdb"
        hi = root / "hi.jsonl"
        dr = root / "dr.jsonl"
        lora_dir = root / "lora_ad"
        lora_dir.mkdir()
        (lora_dir / "adapter_model.safetensors").write_bytes(b"mock")
        amdb.write_bytes(b"old")
        os.utime(amdb, (time.time() - 600, time.time() - 600))
        hi.write_text('{"id":"t1"}\n', encoding="utf-8")

        held.write_text(json.dumps({"minif2f_total_proved": 252, "minif2f_pass_pct": 51.64, "wall_ms": 800.0, "wrong_acc": 0}), encoding="utf-8")
        rsi.write_text(
            json.dumps(
                {
                    "ts_et": "2026-12-25 23:00:00 EST",
                    "wrong_acc": 0,
                    "wall_ms": 12000.0,
                    "amdb_decls": 3314,
                    "new_real_discoveries": 5,
                    "neural_symbolic_pass": {"error": "name 'time' is not defined", "proved_count": 0},
                }
            ),
            encoding="utf-8",
        )
        hist.write_text(
            "\n".join(json.dumps({"scheduler_mode": "COOLDOWN_SKIP", "minif2f_total_proved": 252}) for _ in range(8)) + "\n",
            encoding="utf-8",
        )
        sched.write_text(json.dumps({"mode": "COOLDOWN", "consecutive_zero_yield": 6, "last_minif2f_total_proved": 252}), encoding="utf-8")
        dream.write_text(json.dumps({"wrong_acc": 0, "high_impact_added": 0, "sharpened_after_o1": 0}), encoding="utf-8")
        s4.write_text(json.dumps({"wrong_acc": 0, "coverage_pct": 99.0, "by_state": {"DRIFT_DETECTED": 0, "UNWIRED_BACKLOG": 1}}), encoding="utf-8")
        lora_r.write_text(json.dumps({"wrong_acc": 0}), encoding="utf-8")
        trace.write_text(
            "\n".join(
                json.dumps({"outcome": "unsolved_round", "details": [{"status": "step1_unsolved", "cut": "exp(x) >= x + 1"}]})
                for _ in range(45)
            )
            + "\n",
            encoding="utf-8",
        )

        # Hermetic regression + healthy checks for Rust dual-kernel replay & Lean4 coalescer ratchets
        coal_live = _probe_module_coalescer_fast()
        assert coal_live["ok"] is True and coal_live["wrong_acc"] == 0, coal_live
        _bad_gln_fids = {f["id"] for f in collect_axon_math_audit(
            held_out_path=held, rsi_receipt_path=rsi, rsi_history_path=hist,
            sched_state_path=sched, dreamer_receipt_path=dream, stage4_audit_path=s4,
            lora_receipt_path=lora_r, neural_trace_path=trace, high_impact_path=hi, dreamed_path=dr,
            minif2f_dir=root / "no_minif2f", math_lora_dir=lora_dir, math_lora_mirror=root / "no_mirror",
            lora_served_probe=lambda: True, bench_probe=lambda: {"wrong_acc": 0, "checks_per_sec": 1000000.0, "cold_amdb_load_ms": 10.0},
            timers_probe=lambda: {t: "active" for t in CORE_MATH_TIMERS},
            replay_probe=lambda: {"ok": False, "failed_decls": 1, "wrong_acc": 1},
            coalescer_probe=lambda: {"ok": False, "wrong_acc": 1},
        )["findings"]}
        assert "rust_dual_kernel_replay_regression" in _bad_gln_fids, _bad_gln_fids
        assert "lean4_module_coalescer_regression" in _bad_gln_fids, _bad_gln_fids
        _ok_gln_fids = {f["id"] for f in collect_axon_math_audit(
            held_out_path=held, rsi_receipt_path=rsi, rsi_history_path=hist,
            sched_state_path=sched, dreamer_receipt_path=dream, stage4_audit_path=s4,
            lora_receipt_path=lora_r, neural_trace_path=trace, high_impact_path=hi, dreamed_path=dr,
            minif2f_dir=root / "no_minif2f", math_lora_dir=lora_dir, math_lora_mirror=root / "no_mirror",
            lora_served_probe=lambda: True, bench_probe=lambda: {"wrong_acc": 0, "checks_per_sec": 1000000.0, "cold_amdb_load_ms": 10.0},
            timers_probe=lambda: {t: "active" for t in CORE_MATH_TIMERS},
            replay_probe=lambda: {"ok": True, "proved_decls": 10132, "failed_decls": 0, "dedup_decl_ratio_x": 2.46, "wrong_acc": 0},
            coalescer_probe=lambda: {"ok": True, "wrong_acc": 0},
        )["findings"]}
        assert "rust_dual_kernel_replay_regression" not in _ok_gln_fids, _ok_gln_fids
        assert "lean4_module_coalescer_regression" not in _ok_gln_fids, _ok_gln_fids

        healed_actions: list[str] = []
        mock_handlers = {
            "hotload_math_lora": lambda f: (healed_actions.append("hotload"), {"ok": True})[1],
            "import_winners_amdb": lambda f: (healed_actions.append("import"), {"ok": True})[1],
            "run_stage4_promote": lambda f: (healed_actions.append("stage4"), {"ok": True})[1],
        }

        # Verify Tier 2 empty-diff hard rejection + valid diff approval!
        rep = run_perf_gap_rsi_cycle(
            mode="auto-fix",
            max_fixes=2,
            out_json=root / "out.json",
            out_md=root / "out.md",
            history_out=root / "out_hist.jsonl",
            audit_kwargs={
                "amdb_path": amdb,
                "held_out_path": held,
                "rsi_receipt_path": rsi,
                "rsi_history_path": hist,
                "sched_state_path": sched,
                "dreamer_receipt_path": dream,
                "stage4_audit_path": s4,
                "lora_receipt_path": lora_r,
                "neural_trace_path": trace,
                "high_impact_path": hi,
                "dreamed_path": dr,
                "minif2f_dir": root / "no_minif2f",
                "math_lora_dir": lora_dir,
                "math_lora_mirror": root / "no_mirror",
                "lora_served_probe": lambda: False,
                "bench_probe": lambda: {"wrong_acc": 0, "checks_per_sec": 120000.0, "cold_amdb_load_ms": 9.0},
                "timers_probe": lambda: {t: "active" for t in CORE_MATH_TIMERS},
            },
            tier1_kwargs={
                "amdb_path": amdb,
                "sched_state_path": sched,
                "action_handlers": mock_handlers,
            },
            tier2_kwargs={
                "micode_runner_fn": lambda **kw: {"local_resolved": True, "_mock_diff": ""},
                "dual_reviewer_fn": lambda **kw: {"final_verdict": "APPROVE", "static_ok": True, "verify_ok": True},
                "commit_changes": False,
            },
        )
        assert rep["wrong_acc"] == 0
        fids = {f["id"] for f in rep["findings"]}
        assert "neural_proposer_runtime_error" in fids
        assert "math_lora_unloaded" in fids
        assert "scheduler_cooldown_trap" in fids
        assert "amdb_winners_lagging" in fids
        assert "stage4_unwired_backlog" in fids
        assert "neural_proposer_yield_drought" in fids
        assert set(healed_actions) == {"hotload", "import", "stage4"}
        sched_after = json.loads(sched.read_text(encoding="utf-8"))
        assert sched_after["mode"] == "CRUISE" and sched_after["consecutive_zero_yield"] == 0
        # Empty diff MUST be rejected by Tier 2 gate!
        assert any(x["status"] == "reverted_empty_diff" for x in rep["tier2_fixes"]), rep["tier2_fixes"]
        assert (root / "out.json").is_file() and (root / "out.md").is_file() and (root / "out_hist.jsonl").is_file()

        fids = {f["id"] for f in rep["findings"]}
        assert "perf_checks_per_sec_regression" not in fids
        assert "perf_parallel_checks_per_sec_regression" not in fids
        assert "lean4_export_parity_regression" not in fids
        assert "formathlib_dag_parity_regression" not in fids

        # Hermetic synthetic regression assertions for new speedup/parity ratchets
        # perf_parallel_checks_per_sec_regression
        bad_bench = {"wrong_acc": 0, "checks_per_sec": 1000000.0, "parallel_checks_per_sec": 400000.0, "cold_amdb_load_ms": 10.0}
        _bad_fids = {f["id"] for f in collect_axon_math_audit(
            held_out_path=held, rsi_receipt_path=rsi, rsi_history_path=hist,
            sched_state_path=sched, dreamer_receipt_path=dream, stage4_audit_path=s4,
            lora_receipt_path=lora_r, neural_trace_path=trace, high_impact_path=hi, dreamed_path=dr,
            minif2f_dir=root / "no_minif2f", math_lora_dir=lora_dir, math_lora_mirror=root / "no_mirror",
            lora_served_probe=lambda: True, bench_probe=lambda: bad_bench,
            timers_probe=lambda: {t: "active" for t in CORE_MATH_TIMERS},
        )["findings"]}
        assert "perf_parallel_checks_per_sec_regression" in _bad_fids

        # lean4_export_parity_regression
        rsi_bad = root / "rsi_bad.json"
        rsi_bad.write_text(json.dumps({"ts_et": "2026-12-25 23:00:00 EST", "wrong_acc": 0, "wall_ms": 1000.0,
                                        "new_real_discoveries": 0, "lean4_crosscheck": {"failed_count": 1, "wrong_acc": 0}}), encoding="utf-8")
        _bad2_fids = {f["id"] for f in collect_axon_math_audit(
            held_out_path=held, rsi_receipt_path=rsi_bad, rsi_history_path=hist,
            sched_state_path=sched, dreamer_receipt_path=dream, stage4_audit_path=s4,
            lora_receipt_path=lora_r, neural_trace_path=trace, high_impact_path=hi, dreamed_path=dr,
            minif2f_dir=root / "no_minif2f", math_lora_dir=lora_dir, math_lora_mirror=root / "no_mirror",
            lora_served_probe=lambda: True, bench_probe=lambda: {"wrong_acc": 0, "checks_per_sec": 1000000.0, "cold_amdb_load_ms": 10.0},
            timers_probe=lambda: {t: "active" for t in CORE_MATH_TIMERS},
        )["findings"]}
        assert "lean4_export_parity_regression" in _bad2_fids

        # formathlib_dag_parity_regression
        dag_bad = root / "dag_bad.json"
        dag_bad.write_text(json.dumps({"ok": True, "verified": 10, "failed": 1, "wrong_acc": 0}), encoding="utf-8")
        _bad3_fids = {f["id"] for f in collect_axon_math_audit(
            held_out_path=held, rsi_receipt_path=rsi, rsi_history_path=hist,
            sched_state_path=sched, dreamer_receipt_path=dream, stage4_audit_path=s4,
            lora_receipt_path=lora_r, neural_trace_path=trace, high_impact_path=hi, dreamed_path=dr,
            minif2f_dir=root / "no_minif2f", math_lora_dir=lora_dir, math_lora_mirror=root / "no_mirror",
            formathlib_dag_receipt=dag_bad,
            lora_served_probe=lambda: True, bench_probe=lambda: {"wrong_acc": 0, "checks_per_sec": 1000000.0, "cold_amdb_load_ms": 10.0},
            timers_probe=lambda: {t: "active" for t in CORE_MATH_TIMERS},
        )["findings"]}
        assert "formathlib_dag_parity_regression" in _bad3_fids

        # Healthy DAG receipt: should NOT trigger
        dag_ok = root / "dag_ok.json"
        dag_ok.write_text(json.dumps({"ok": True, "verified": 10, "failed": 0, "wrong_acc": 0}), encoding="utf-8")
        _ok_fids = {f["id"] for f in collect_axon_math_audit(
            held_out_path=held, rsi_receipt_path=rsi, rsi_history_path=hist,
            sched_state_path=sched, dreamer_receipt_path=dream, stage4_audit_path=s4,
            lora_receipt_path=lora_r, neural_trace_path=trace, high_impact_path=hi, dreamed_path=dr,
            minif2f_dir=root / "no_minif2f", math_lora_dir=lora_dir, math_lora_mirror=root / "no_mirror",
            formathlib_dag_receipt=dag_ok,
            lora_served_probe=lambda: True, bench_probe=lambda: {"wrong_acc": 0, "checks_per_sec": 1000000.0, "parallel_checks_per_sec": 600000.0, "cold_amdb_load_ms": 10.0},
            timers_probe=lambda: {t: "active" for t in CORE_MATH_TIMERS},
        )["findings"]}
        assert "formathlib_dag_parity_regression" not in _ok_fids
        assert "perf_parallel_checks_per_sec_regression" not in _ok_fids

        # Verify frozen baseline protection raises PermissionError
        try:
            _guard_not_frozen(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
            raise AssertionError("frozen baseline guard failed")
        except PermissionError:
            pass

        print(json.dumps({"self_test": "PASS", "findings": len(fids), "tier1_heals": len(rep["tier1_heals"]), "wrong_acc": 0}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math 6-Hour Perf, RSI Loop & Frontier Gap Auditor + 2-Tier Auto-Healer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--tier1-only", action="store_true")
    ap.add_argument("--auto-fix", action="store_true", help="Enable Tier 1 auto-heals + Tier 2 gated self-patching")
    ap.add_argument("--max-fixes", type=int, default=2)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    mode = "audit-only" if args.audit_only else ("tier1-only" if args.tier1_only else "auto-fix")
    rep = run_perf_gap_rsi_cycle(mode=mode, max_fixes=max(0, min(args.max_fixes, 2)))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
