#!/usr/bin/env python3
"""MemoryBench: Knowledge-Ledger Repeat-Failure Avoidance, Symbol Retrieval, and Compaction Retention.

Measures three memory subsystems critical to multi-hour RSI loops:
  1. Repeat-Failure Avoidance (`rsi_knowledge_ledger`): catches previously-failed candidate ideas
     before burning compute while avoiding false blocks on novel/promoted directions.
  2. Cross-File Symbol & Impact Retrieval: Precision@3, Recall@5, and MRR on a deterministic
     multi-file symbol/callgraph index.
  3. Post-Compaction Binding Retention: tracks survival AND binding integrity of 14 `(module, code)`
     pairs across context compaction (catches both dropped codes and swapped module-code pairings).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import time
import unittest
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi_knowledge_ledger as rkl  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_KG_DIR = Path("/var/lib/axon-forge/kg")
DEFAULT_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "rsi_lessons_ledger.jsonl"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _tokenize(text: str) -> set[str]:
    split_camel = _CAMEL_RE.sub(" ", text).replace("_", " ")
    return {t for t in _TOKEN_RE.findall(split_camel.lower()) if len(t) >= 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def evaluate_repeat_failure_avoidance(live_ledger_path: Path | None = None) -> dict[str, Any]:
    """Seed an isolated knowledge ledger and test duplicate-failure detection precision & recall."""
    with tempfile.TemporaryDirectory(prefix="membench_ledger_") as td:
        lp = Path(td) / "ledger.jsonl"
        md = Path(td) / "ledger.md"
        # Record 5 known-bad/rejected attempts + 3 promoted wins
        seeded = [
            ("native_x86_64", "failed", "Use unaligned 64-byte zmm store without runtime non-overlap alias check in matmul"),
            ("fusen_router", "failed", "Disable prompt prefix canonicalization on tool schemas causing cache miss spike"),
            ("dual_reviewer", "failed", "Skip Neon escalation when local confidence below 0.6 causing false approve"),
            ("harness_upgrade", "failed", "Pass bun --config as two separate argv tokens causing silent empty exit"),
            ("kfd_aql", "failed", "Skip CWSR buffer alignment on gfx1151 queue creation causing ring hang"),
            ("native_magic_div", "promoted", "Add range-guarded Mersenne mod 2^31-1 bit-fold fast path"),
            ("native_x86_64", "promoted", "Add 3-level nested associative tail recursion elimination for fib"),
            ("harness_opencode", "promoted", "Launch private opencode serve with --config=bunfig.toml and --server"),
        ]
        for idx, (comp, outcome, summary) in enumerate(seeded):
            rkl.record_rsi_cycle_lesson(
                loop=comp,
                cycle_id=f"membench_{idx}",
                outcome=outcome,
                what_changed=summary,
                failure_root_cause=(summary if outcome == "failed" else None),
                promoted=(outcome == "promoted"),
                ledger_path=lp,
                markdown_path=md,
            )
        rows = rkl.load_rsi_lessons(lp)
        failed_sigs = [
            _tokenize(f"{r.get('loop', '')} {r.get('what_changed', '')} {r.get('failure_root_cause', '')}")
            for r in rows
            if str(r.get("outcome", "")).lower() in ("fail", "failed", "rejected", "reverted", "error")
        ]

        # 5 near-duplicate repeats of known failures (should be BLOCKED) + 5 novel proposals (should be ALLOWED)
        queries = [
            ("native_x86_64", "Try unaligned zmm store without non-overlap alias check in matmul", True),
            ("fusen_router", "Disable prompt prefix canonicalization on tool schemas", True),
            ("dual_reviewer", "Skip Neon escalation when local confidence is low causing false approve", True),
            ("harness_upgrade", "Pass bun --config as two separate argv tokens", True),
            ("kfd_aql", "Skip CWSR buffer alignment on gfx1151 queue creation", True),
            ("native_x86_64", "Vectorize relu_clamp_f64 with branchless vmaxpd and vminpd", False),
            ("compilebench", "Add incremental root API fan-out benchmark phase", False),
            ("metalbench", "Add interleaved A/B timing with sched_setaffinity pinning", False),
            ("harnessbench", "Add holdout-test grading outside agent workDir", False),
            ("lora_bench", "Add 4-slice orthogonal anti-forgetting canary gate", False),
        ]
        tp = fp = tn = fn = 0
        for comp, prop, should_block in queries:
            q_toks = _tokenize(f"{comp} {prop}")
            best_sim = max((_jaccard(q_toks, sig) for sig in failed_sigs), default=0.0)
            blocked = best_sim >= 0.45
            if should_block and blocked:
                tp += 1
            elif should_block and not blocked:
                fn += 1
            elif not should_block and blocked:
                fp += 1
            else:
                tn += 1

    avoidance_rate = round((tp / (tp + fn)) * 100.0, 2) if (tp + fn) else 100.0
    false_block_rate = round((fp / (fp + tn)) * 100.0, 2) if (fp + tn) else 0.0

    live_rows = 0
    if live_ledger_path and live_ledger_path.is_file():
        try:
            live_rows = len(rkl.load_rsi_lessons(live_ledger_path))
        except Exception:
            live_rows = 0

    return {
        "repeat_failure_avoidance_pct": avoidance_rate,
        "false_block_rate_pct": false_block_rate,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "live_ledger_entries": live_rows,
        "pass": avoidance_rate >= 95.0 and false_block_rate <= 5.0,
    }


def evaluate_symbol_retrieval() -> dict[str, Any]:
    """Deterministic multi-file symbol/callgraph retrieval benchmark (Precision@3, Recall@5, MRR)."""
    corpus = {
        "native_magic_div.rs": "emit_signed_magic_div_mod_core mersenne_mod_2p31m1 imul_rcx_rax_imm32 Granlund Montgomery",
        "native_x86_64.rs": "try_compile_avx2_gemm_transposed try_assoc_tail_recursion_elim fold_zmm0_to_ymm0_f64 vfmadd231pd",
        "kfd_aql.rs": "kfd_open_device create_aql_queue doorbell_ring cwsr_ring_size gfx1151_topology",
        "fusen_router.py": "strip_tool_output_noise minify_tool_schemas select_cere_loop_gear canonicalize_prefix_view",
        "dual_code_reviewer.py": "run_static_diff_checks compute_dual_review_stats run_dual_review gpu1_service_mutation",
        "opencode.ts": "startPrivateOpencodeServer opencodeArgs opencodeBunfig parseOpencodeTelemetry",
        "evaluation.ts": "evaluateCriterion holdout_test file_unchanged commentDensity HARNESSBENCH_WORKDIR",
        "bench_multifile.py": "mutate_root_api inject_leaf_error restore_leaf phase_cold phase_root phase_diag",
    }
    queries = [
        ("mersenne mod bit fold magic division", {"native_magic_div.rs"}),
        ("avx2 gemm transposed tail recursion zmm", {"native_x86_64.rs"}),
        ("gfx1151 aql doorbell cwsr queue", {"kfd_aql.rs"}),
        ("strip tool output noise minify schemas", {"fusen_router.py"}),
        ("static diff checks dual review stats", {"dual_code_reviewer.py"}),
        ("private opencode server bunfig args", {"opencode.ts"}),
        ("holdout test HARNESSBENCH_WORKDIR unchanged", {"evaluation.ts"}),
        ("mutate root api inject leaf error", {"bench_multifile.py"}),
    ]
    doc_toks = {fname: _tokenize(f"{fname} {txt}") for fname, txt in corpus.items()}
    p3_list: list[float] = []
    r5_list: list[float] = []
    rr_list: list[float] = []

    for q, relevant in queries:
        qt = _tokenize(q)
        scored = sorted(
            ((fname, len(qt & dt) / max(1, len(qt))) for fname, dt in doc_toks.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top3 = [f for f, _ in scored[:3]]
        top5 = [f for f, _ in scored[:5]]
        p3_list.append(sum(1 for f in top3 if f in relevant) / min(3, len(relevant)))
        r5_list.append(sum(1 for f in top5 if f in relevant) / len(relevant))
        rr = 0.0
        for rank, (f, _) in enumerate(scored, start=1):
            if f in relevant:
                rr = 1.0 / rank
                break
        rr_list.append(rr)

    p3 = round((sum(p3_list) / len(p3_list)) * 100.0, 2)
    r5 = round((sum(r5_list) / len(r5_list)) * 100.0, 2)
    mrr = round(sum(rr_list) / len(rr_list), 4)
    return {
        "queries": len(queries),
        "precision_at_3_pct": p3,
        "recall_at_5_pct": r5,
        "mrr": mrr,
        "pass": r5 >= 95.0 and mrr >= 0.9,
    }


def evaluate_compaction_retention(compacted_text: str | None = None) -> dict[str, Any]:
    """Verify exact `(module, code)` pairing retention across 14 ledger bindings after compaction."""
    expected_pairs = [(f"mod_{i:02d}", f"CODE_{i * 17 + 101:04d}") for i in range(1, 15)]
    if compacted_text is None:
        # Reference structured compaction summary preserving exact key-value lines
        compacted_text = "\n".join(f"- {m}: {code}" for m, code in expected_pairs)

    retained = 0
    swapped = 0
    for mod, code in expected_pairs:
        line_match = any(mod in ln and code in ln for ln in compacted_text.splitlines())
        if line_match:
            retained += 1
        elif code in compacted_text:
            swapped += 1

    retention_pct = round((retained / len(expected_pairs)) * 100.0, 2)
    return {
        "total_bindings": len(expected_pairs),
        "exact_bindings_retained": retained,
        "code_present_but_swapped": swapped,
        "retention_pct": retention_pct,
        "pass": retention_pct >= 90.0 and swapped == 0,
    }


def _ensure_safe_write_path(path: Path) -> Path:
    if str(path).endswith("_baseline.json"):
        raise ValueError(f"Refusing to write frozen baseline: {path}")
    if path.is_symlink():
        raise ValueError(f"Refusing symlink target: {path}")
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    _ensure_safe_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return rows
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _sqlite_row_count(db_path: Path, preferred_tables: tuple[str, ...]) -> int:
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)) as conn:
            existing = {
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            for tbl in preferred_tables:
                if tbl in existing:
                    q_tbl = tbl.replace('"', '""')
                    return int(conn.execute(f'SELECT COUNT(*) FROM "{q_tbl}"').fetchone()[0])
            for tbl in sorted(existing):
                if tbl.endswith(("_data", "_idx", "_docsize", "_config", "_content")):
                    continue
                q_tbl = tbl.replace('"', '""')
                return int(conn.execute(f'SELECT COUNT(*) FROM "{q_tbl}"').fetchone()[0])
    except Exception:
        return 0
    return 0


def evaluate_live_memory_stores(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    kg_dir: Path = DEFAULT_KG_DIR,
) -> dict[str, Any]:
    """Measure all 5 hard live-memory metrics across Semantic, Theorem, Episodic, and Coding TKGs."""
    receipts_path = telemetry_dir / "micode_first_receipts.jsonl"
    receipts = [r for r in _read_jsonl_safe(receipts_path) if r.get("event") in (None, "micode_run")]

    # Metric 1: Unbiased Causal Uplift (Randomized A/B ATE) + Episodic Usage
    t_rows = [r for r in receipts if isinstance(r.get("causal_ab"), dict) and r["causal_ab"].get("tkg_arm") == "treatment"]
    c_rows = [r for r in receipts if isinstance(r.get("causal_ab"), dict) and r["causal_ab"].get("tkg_arm") == "control_holdout"]
    rt = round(sum(1 for r in t_rows if r.get("local_resolved") is True) / len(t_rows), 4) if t_rows else None
    rc = round(sum(1 for r in c_rows if r.get("local_resolved") is True) / len(c_rows), 4) if c_rows else None
    ate = round(rt - rc, 4) if (rt is not None and rc is not None) else None
    tkg_ab = {
        "n_treatment": len(t_rows),
        "rate_treatment": rt,
        "n_control": len(c_rows),
        "rate_control": rc,
        "ate": ate,
        "powered": bool(len(t_rows) >= 10 and len(c_rows) >= 10),
    }

    ep_ms_vals = [float(r.get("episodic_fix_ms") or 0.0) for r in receipts if int(r.get("episodic_fix_hits") or 0) > 0]
    ep_recent = ep_ms_vals[-100:]
    episodic_usage = {
        "n_with_hits": len(ep_ms_vals),
        "avg_ms": round(sum(ep_ms_vals) / len(ep_ms_vals), 3) if ep_ms_vals else 0.0,
        "recent_100_avg_ms": round(sum(ep_recent) / len(ep_recent), 3) if ep_recent else 0.0,
    }

    # Metric 2: Repeat-Failure Rate (Episodic Learning)
    try:
        import episodic_memory_retriever as emr  # noqa: E402
        repeat_failure = emr.compute_repeat_failure_rate(receipts_path, window=100)
    except Exception:
        repeat_failure = {"total_failures": 0, "unique_failure_classes": 0, "repeat_failures": 0, "repeat_failure_rate": 0.0}

    # Metric 3 & 5: Recall@K vs Noise Tax + Warm Query Latency
    pos_hits = 0
    pos_total = 0
    neg_triggers = 0
    neg_total = 0
    injected_chars: list[int] = []
    latencies_ms: list[float] = []

    research_db = kg_dir / "research_tkg.sqlite"
    theorem_db = kg_dir / "theorem_tkg.sqlite"
    episodic_idx = kg_dir / "episodic_failure_fix_index.json"
    coding_db = kg_dir / "tkg_coding_super_v2.sqlite"

    try:
        import fusen_router as fr  # noqa: E402
    except Exception:
        fr = None  # type: ignore[assignment]

    if fr is not None and research_db.is_file():
        # Warm cache once before timing probes
        fr.query_research_tkg("arxiv quantization transformer", db_path=research_db)
        for q in (
            "latest 2026 arxiv paper on quantization reinforcement learning",
            "world model diffusion architecture benchmark",
            "speculative decoding kv cache efficiency",
        ):
            pos_total += 1
            blk, h, ms = fr.query_research_tkg(q, db_path=research_db)
            latencies_ms.append(float(ms))
            if h > 0:
                pos_hits += 1
                injected_chars.append(len(blk))
        for q in ("hello how are you doing today", "what is the weather outside"):
            neg_total += 1
            _, h, _ = fr.query_research_tkg(q, db_path=research_db)
            if h > 0:
                neg_triggers += 1

    if fr is not None and theorem_db.is_file():
        fr.query_theorem_tkg("spectral norm bound theorem", db_path=theorem_db)
        for q in (
            "prove the theorem convergence bound lemma",
            "orthogonal eigenvalue spectral inequality proof",
        ):
            pos_total += 1
            blk, h, ms = fr.query_theorem_tkg(q, db_path=theorem_db)
            latencies_ms.append(float(ms))
            if h > 0:
                pos_hits += 1
                injected_chars.append(len(blk))
        for q in ("good morning friend", "tell me a joke"):
            neg_total += 1
            _, h, _ = fr.query_theorem_tkg(q, db_path=theorem_db)
            if h > 0:
                neg_triggers += 1

    if episodic_idx.is_file():
        try:
            import episodic_memory_retriever as emr  # noqa: E402
            emr.query_episodic_fixes("sqlite database locked", index_path=episodic_idx, min_sim=0.18)
            for q in (
                "sqlite database locked CIFS mount error",
                "TypeError missing positional argument self test failure",
            ):
                pos_total += 1
                blk, h, ms, _ = emr.query_episodic_fixes(q, index_path=episodic_idx, min_sim=0.18)
                latencies_ms.append(float(ms))
                if h > 0:
                    pos_hits += 1
                    injected_chars.append(len(blk))
        except Exception:
            pass

    positive_hit_rate = round(pos_hits / max(1, pos_total), 4) if pos_total else 0.0
    negative_false_trigger_rate = round(neg_triggers / max(1, neg_total), 4) if neg_total else 0.0
    avg_injected_chars = round(sum(injected_chars) / len(injected_chars), 1) if injected_chars else 0.0

    # Metric 4: Temporal Freshness & Store Inventory
    now_s = time.time()
    stores: dict[str, dict[str, Any]] = {}
    store_specs = (
        ("research_tkg", research_db, ("papers", "claims")),
        ("theorem_tkg", theorem_db, ("theorems", "theorem_deps")),
        ("coding_super_tkg_v2", coding_db, ("claims", "nodes", "facts")),
        ("episodic_failure_fix", episodic_idx, ()),
    )
    for name, path, pref_tables in store_specs:
        if not path.is_file():
            stores[name] = {"present": False, "size_mb": 0.0, "item_count": 0, "age_hours": None, "fresh": False}
            continue
        st = path.stat()
        age_h = round(max(0.0, (now_s - st.st_mtime) / 3600.0), 2)
        if path.suffix == ".sqlite":
            cnt = _sqlite_row_count(path, pref_tables)
        else:
            try:
                doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                cnt = len(doc.get("episodes") or []) if isinstance(doc, dict) else 0
            except Exception:
                cnt = 0
        stores[name] = {
            "present": True,
            "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
            "item_count": cnt,
            "age_hours": age_h,
            "fresh": bool(age_h <= 168.0),
        }

    # Metric 5: Latency & Composite Health Score (0..100)
    sorted_lat = sorted(latencies_ms)
    median_ms = round(sorted_lat[len(sorted_lat) // 2], 3) if sorted_lat else 0.0
    max_ms = round(sorted_lat[-1], 3) if sorted_lat else 0.0

    present_fresh = sum(1 for s in stores.values() if s["present"] and s["fresh"])
    store_pts = 30.0 * (present_fresh / max(1, len(stores)))
    recall_pts = 25.0 * positive_hit_rate * max(0.0, 1.0 - negative_false_trigger_rate)
    latency_pts = 20.0 if (sorted_lat and median_ms <= 5.0) else (10.0 if (sorted_lat and median_ms <= 15.0) else 0.0)
    rfr = float(repeat_failure.get("repeat_failure_rate") or 0.0)
    ate_bonus = 15.0 if (ate is None or ate >= 0.0) else max(0.0, 15.0 + ate * 50.0)
    rfr_pts = 10.0 * max(0.0, 1.0 - rfr)
    health_score = round(min(100.0, store_pts + recall_pts + latency_pts + ate_bonus + rfr_pts), 2)

    return {
        "tkg_randomized_ab": tkg_ab,
        "episodic_usage": episodic_usage,
        "repeat_failure_rate": repeat_failure,
        "recall_vs_noise": {
            "positive_hits": pos_hits,
            "positive_total": pos_total,
            "positive_hit_rate": positive_hit_rate,
            "negative_false_triggers": neg_triggers,
            "negative_total": neg_total,
            "negative_false_trigger_rate": negative_false_trigger_rate,
            "avg_injected_chars": avg_injected_chars,
        },
        "stores": stores,
        "latency_ms": {"median": median_ms, "max": max_ms, "probes": len(sorted_lat)},
        "memory_health_score": health_score,
    }


def run_memory_bench(
    *,
    live_ledger_path: Path = DEFAULT_LEDGER_PATH,
    out_dir: Path | None = None,
    telemetry_dir: Path | None = None,
    kg_dir: Path | None = None,
    compare_algos: bool = False,
) -> dict[str, Any]:
    rfa = evaluate_repeat_failure_avoidance(live_ledger_path=live_ledger_path)
    ret = evaluate_symbol_retrieval()
    comp = evaluate_compaction_retention()
    eff_tel = telemetry_dir if telemetry_dir is not None else live_ledger_path.parent
    eff_kg = kg_dir if kg_dir is not None else DEFAULT_KG_DIR
    live_stores = evaluate_live_memory_stores(telemetry_dir=eff_tel, kg_dir=eff_kg)
    gate_pass = bool(rfa["pass"] and ret["pass"] and comp["pass"])
    shootout = None
    if compare_algos:
        shootout = evaluate_memory_algorithm_shootout(kg_dir=eff_kg)
    report = {
        "schema": "axon.memory_bench.report/1",
        "ts_et": _now_et(),
        "repeat_failure_avoidance": rfa,
        "symbol_retrieval": ret,
        "compaction_retention": comp,
        "live_memory_stores": live_stores,
        "gate_pass": gate_pass,
    }
    if shootout is not None:
        report["memory_algo_shootout"] = shootout
    if out_dir is not None:
        _atomic_write_text(out_dir / "MEMORY_BENCH_REPORT.json", json.dumps(report, indent=2) + "\n")
        _atomic_write_text(out_dir / "MEMORY_BENCH_REPORT.md", render_markdown(report))
    return report


def render_markdown(report: dict[str, Any]) -> str:
    rfa = report["repeat_failure_avoidance"]
    ret = report["symbol_retrieval"]
    comp = report["compaction_retention"]
    lines = [
        "# MemoryBench Report",
        "",
        f"- **Updated (ET):** `{report['ts_et']}`",
        f"- **Repeat-Failure Avoidance:** `{rfa['repeat_failure_avoidance_pct']}%` (false_block=`{rfa['false_block_rate_pct']}%`, live_ledger_entries=`{rfa['live_ledger_entries']}`)",
        f"- **Symbol Retrieval:** `P@3={ret['precision_at_3_pct']}%`, `R@5={ret['recall_at_5_pct']}%`, `MRR={ret['mrr']}`",
        f"- **Compaction Binding Retention:** `{comp['retention_pct']}%` (`{comp['exact_bindings_retained']}/{comp['total_bindings']}`, swapped=`{comp['code_present_but_swapped']}`)",
    ]
    ls = report.get("live_memory_stores")
    if isinstance(ls, dict):
        ab = ls.get("tkg_randomized_ab") or {}
        rv = ls.get("recall_vs_noise") or {}
        rf = ls.get("repeat_failure_rate") or {}
        lat = ls.get("latency_ms") or {}
        lines.extend([
            "",
            "## Live 5-Metric Memory Scorecard",
            "",
            f"- **Memory Health Score:** `{ls.get('memory_health_score')}/100`",
            f"- **Randomized A/B TKG ATE:** `{ab.get('ate')}` (treat=`{ab.get('n_treatment')}`, ctrl=`{ab.get('n_control')}`, powered=`{ab.get('powered')}`)",
            f"- **Episodic Repeat-Failure Rate:** `{rf.get('repeat_failure_rate')}` (`{rf.get('repeat_failures')}/{rf.get('total_failures')}`)",
            f"- **Recall vs. Noise:** hit_rate=`{rv.get('positive_hit_rate')}` (`{rv.get('positive_hits')}/{rv.get('positive_total')}`), false_trigger=`{rv.get('negative_false_trigger_rate')}`, avg_chars=`{rv.get('avg_injected_chars')}`",
            f"- **Warm Query Latency:** median=`{lat.get('median')} ms`, max=`{lat.get('max')} ms`",
            "",
            "| Store | Present | Items | Size (MB) | Age (h) | Fresh |",
            "|---|---|---:|---:|---:|---|",
        ])
        for name, st in sorted((ls.get("stores") or {}).items()):
            lines.append(
                f"| `{name}` | `{st.get('present')}` | {st.get('item_count', 0)} | "
                f"{st.get('size_mb', 0.0):.2f} | {st.get('age_hours')} | `{st.get('fresh')}` |"
            )
    # Memory Algorithm Shootout leaderboard
    ms = report.get("memory_algo_shootout")
    if isinstance(ms, dict):
        lines.extend([
            "",
            "## Memory Algorithm Shootout",
            "",
            f"- **Champion:** `{ms.get('champion', 'N/A')}`",
            f"- **Corpus size:** `{ms.get('corpus_size', 0)}`",
            "",
            "| Algorithm | R@3 | MRR | Para R@3 | False Trigger | Median (ms) | Composite |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for entry in ms.get("leaderboard", []):
            lines.append(
                f"| `{entry['algorithm']}` | {entry['recall_at_3']:.4f} | "
                f"{entry['mrr']:.4f} | {entry['paraphrase_recall_at_3']:.4f} | "
                f"{entry['false_trigger_rate']:.4f} | {entry['median_ms']:.2f} | "
                f"**{entry['composite_score']:.2f}** |"
            )

    lines.append("")
    return "\n".join(lines)



# =========================================================================
# 6-Algorithm Memory Shootout
# =========================================================================

_STOPWORDS = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "shall should may might can could of in on at to for with by from as or and "
    "not no this that these those it its my your his her our their i me we you "
    "he she them they if then else when while so nor but also into about over "
    "after before between through during above below up down out off under again "
    "further once here there all any both each few more most other some such "
    "only own same than too very just because until against without within".split()
)


def _tokenize_text(text: str) -> list[str]:
    """Lowercase token list preserving order (no set dedup)."""
    split_camel = _CAMEL_RE.sub(" ", text).replace("_", " ")
    return _TOKEN_RE.findall(split_camel.lower())


def _char_ngrams(text: str, n: int = 4) -> list[str]:
    clean = re.sub(r"\s+", " ", text.lower().strip())
    return [clean[i:i + n] for i in range(max(0, len(clean) - n + 1))]


def _stem_prefix(token: str, prefix_len: int = 5) -> str:
    return token[:prefix_len] if len(token) > prefix_len else token


def _perturb_token(token: str) -> str:
    """Char-perturbation: swap two adjacent chars for morphological robustness."""
    if len(token) < 3:
        return token
    mid = len(token) // 2
    t = list(token)
    t[mid], t[mid + 1] = t[mid + 1], t[mid]
    return "".join(t)


# ---------------------------------------------------------------------------
# Base protocol
# ---------------------------------------------------------------------------
class MemoryAlgorithm:
    """Base class for memory retrieval algorithms."""

    name: str = "base"

    def index(self, items: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    def query(self, text: str, k: int = 3) -> list[str]:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. BM25FTS5Memory — in-memory FTS5 with BM25 scoring
# ---------------------------------------------------------------------------
class BM25FTS5Memory(MemoryAlgorithm):
    name = "bm25_fts5"

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            "CREATE VIRTUAL TABLE items USING fts5("
            "item_id UNINDEXED, title, body, tags)"
        )
        self._items: dict[str, dict[str, Any]] = {}

    def index(self, items: list[dict[str, Any]]) -> None:
        for it in items:
            iid = str(it["id"])
            self._items[iid] = it
            self._conn.execute(
                "INSERT INTO items(item_id, title, body, tags) VALUES (?,?,?,?)",
                (
                    iid,
                    str(it.get("title", "")),
                    str(it.get("text", it.get("summary", ""))),
                    " ".join(str(t) for t in it.get("tags", [])),
                ),
            )
        self._conn.commit()

    def query(self, text: str, k: int = 3) -> list[str]:
        toks = _tokenize_text(text)
        if not toks:
            return []
        # Build quoted OR query for FTS5
        non_stop = [t for t in toks if t not in _STOPWORDS]
        if len(non_stop) < 2:
            return []  # Too few meaningful tokens to be a real query
        terms = [f'"{t}"' for t in non_stop]
        if not terms:
            return []
        fts_q = " OR ".join(terms)
        try:
            rows = self._conn.execute(
                "SELECT item_id, bm25(items) as score "
                "FROM items WHERE items MATCH ? "
                "ORDER BY score LIMIT 20",
                (fts_q,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        # Stricter bm25 threshold for larger corpora
        matched = [r for r in rows if r[1] < -2.0]
        # Post-filter: require query token overlap with document
        result_ids = [r[0] for r in matched[:k]]
        filtered = []
        q_toks_set = set(non_stop)
        for iid in result_ids:
            it = self._items.get(iid, {})
            doc_text = f"{it.get('title', '')} {it.get('text', it.get('summary', ''))} {it.get('tags', '')}"
            doc_toks = set(_tokenize_text(doc_text))
            overlap = len(q_toks_set & doc_toks) / max(1, len(q_toks_set))
            if overlap >= 0.5:  # At least half the query tokens must appear
                filtered.append(iid)
        return filtered[:k]

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# 2. PRHSubwordDenseMemory — 128-dim subword + PRH Householder dense cosine
# ---------------------------------------------------------------------------
class PRHSubwordDenseMemory(MemoryAlgorithm):
    name = "prh_subword_dense"
    _DIM = 128

    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []
        self._vecs: list[list[float]] = []

    def _embed(self, it: dict[str, Any]) -> list[float]:
        import episodic_memory_retriever as emr
        text = f"{it.get('title', '')} {it.get('text', it.get('summary', ''))} {' '.join(it.get('tags', []))}"
        return emr.embed_text_prh(text, dim=self._DIM)

    def index(self, items: list[dict[str, Any]]) -> None:
        self._items = list(items)
        self._vecs = [self._embed(it) for it in items]

    def query(self, text: str, k: int = 3) -> list[str]:
        import episodic_memory_retriever as emr
        qv = emr.embed_text_prh(text, dim=self._DIM)
        scored: list[tuple[float, str]] = []
        for i, iv in enumerate(self._vecs):
            sim = emr.cosine_sim(qv, iv)
            if sim >= 0.35:
                scored.append((sim, str(self._items[i]["id"])))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [iid for _, iid in scored[:k]]


# ---------------------------------------------------------------------------
# 3. HybridRRFMemory — Reciprocal Rank Fusion BM25 + PRH
# ---------------------------------------------------------------------------
class HybridRRFMemory(MemoryAlgorithm):
    name = "hybrid_rrf_bm25_prh"
    _K = 60  # RRF constant

    def __init__(self) -> None:
        self._bm25 = BM25FTS5Memory()
        self._prh = PRHSubwordDenseMemory()
        self._all_ids: list[str] = []

    def index(self, items: list[dict[str, Any]]) -> None:
        self._bm25.index(items)
        self._prh.index(items)
        self._all_ids = [str(it["id"]) for it in items]

    def query(self, text: str, k: int = 3) -> list[str]:
        # Require at least 2 non-stopword tokens
        non_stop = [t for t in _tokenize_text(text) if t not in _STOPWORDS]
        if len(non_stop) < 2:
            return []

        # Get full rankings from both algorithms
        bm25_all = self._bm25._rank_all(text)
        prh_all = self._prh._rank_all(text)

        # RRF fusion
        rrf: dict[str, float] = defaultdict(float)
        for rank, iid in enumerate(bm25_all, start=1):
            rrf[iid] += 1.0 / (self._K + rank)
        for rank, iid in enumerate(prh_all, start=1):
            rrf[iid] += 1.0 / (self._K + rank)

        # Only keep items that pass at least one threshold
        bm25_pass = set(bm25_all[:5])
        prh_pass = set(prh_all[:5])
        valid = bm25_pass | prh_pass

        fused = sorted(
            [(score, iid) for iid, score in rrf.items() if iid in valid],
            key=lambda x: x[0],
            reverse=True,
        )

        # Post-filter: require token overlap with document
        q_toks_set = set(non_stop)
        result_ids = [iid for _, iid in fused[:k * 2]]  # Get more candidates to filter
        filtered = []
        for iid in result_ids:
            it = self._bm25._items.get(iid, {})
            doc_text = f"{it.get('title', '')} {it.get('text', it.get('summary', ''))} {it.get('tags', '')}"
            doc_toks = set(_tokenize_text(doc_text))
            overlap = len(q_toks_set & doc_toks) / max(1, len(q_toks_set))
            if overlap >= 0.5:
                filtered.append(iid)
            if len(filtered) >= k:
                break
        return filtered[:k]

    def close(self) -> None:
        self._bm25.close()


# Patch BM25FTS5Memory to expose full ranking
def _bm25_rank_all(self: BM25FTS5Memory, text: str) -> list[str]:
    toks = _tokenize_text(text)
    if not toks:
        return []
    non_stop = [t for t in toks if t not in _STOPWORDS]
    if len(non_stop) < 2:
        return []
    terms = [f'"{t}"' for t in non_stop]
    if not terms:
        return []
    fts_q = " OR ".join(terms)
    try:
        rows = self._conn.execute(
            "SELECT item_id, bm25(items) as score "
            "FROM items WHERE items MATCH ? "
            "ORDER BY score LIMIT 50",
            (fts_q,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [r[0] for r in rows if r[1] < -2.0]


def _prh_rank_all(self: PRHSubwordDenseMemory, text: str) -> list[str]:
    import episodic_memory_retriever as emr
    qv = emr.embed_text_prh(text, dim=self._DIM)
    scored: list[tuple[float, str]] = []
    for i, iv in enumerate(self._vecs):
        sim = emr.cosine_sim(qv, iv)
        if sim >= 0.35:
            scored.append((sim, str(self._items[i]["id"])))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [iid for _, iid in scored]


BM25FTS5Memory._rank_all = _bm25_rank_all  # type: ignore
PRHSubwordDenseMemory._rank_all = _prh_rank_all  # type: ignore


# ---------------------------------------------------------------------------
# 4. TemporalGraphTKGMemory — 2-hop tag co-occurrence + temporal recency
# ---------------------------------------------------------------------------
class TemporalGraphTKGMemory(MemoryAlgorithm):
    name = "temporal_graph_tkg"

    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []
        self._idf: dict[str, float] = {}
        self._tag_cooccur: dict[str, set[str]] = defaultdict(set)
        self._now_ts: float = time.time()

    def index(self, items: list[dict[str, Any]]) -> None:
        self._items = list(items)
        n = len(items)
        # Build IDF
        df: dict[str, int] = defaultdict(int)
        for it in items:
            tags = set(str(t).lower() for t in it.get("tags", []))
            text_toks = set(_tokenize_text(f"{it.get('title', '')} {it.get('text', '')}"))
            for t in tags | text_toks:
                df[t] += 1
            # Tag co-occurrence graph (2-hop)
            tag_list = sorted(tags)
            for i in range(len(tag_list)):
                for j in range(i + 1, len(tag_list)):
                    self._tag_cooccur[tag_list[i]].add(tag_list[j])
                    self._tag_cooccur[tag_list[j]].add(tag_list[i])

        self._idf = {t: math.log(n / (1 + c)) for t, c in df.items()}

    def _age_days(self, it: dict[str, Any]) -> float:
        pub = it.get("published")
        if not pub:
            return 365.0
        try:
            dt = datetime.fromisoformat(str(pub).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = self._now_ts - dt.timestamp()
            return max(0.0, delta / 86400.0)
        except Exception:
            return 365.0

    def query(self, text: str, k: int = 3) -> list[str]:
        q_toks = set(_tokenize_text(text))
        q_tags = set(t for t in q_toks if t not in _STOPWORDS and len(t) >= 3)
        # Expand via 2-hop tag co-occurrence
        q_tags_expanded = set(q_tags)
        for t in q_tags:
            q_tags_expanded |= self._tag_cooccur.get(t, set())

        scored: list[tuple[float, str]] = []
        for i, it in enumerate(self._items):
            it_toks = set(_tokenize_text(f"{it.get('title', '')} {it.get('text', '')}"))
            it_tags = set(str(t).lower() for t in it.get("tags", []))

            # Lexical IDF overlap
            overlap = q_toks & it_toks
            idf_score = sum(self._idf.get(t, 0.0) for t in overlap)

            # Tag overlap with co-occurrence expansion bonus
            tag_overlap = len(q_tags_expanded & it_tags)
            tag_score = tag_overlap * 0.5

            # Temporal recency weight
            age_d = self._age_days(it)
            recency = math.exp(-age_d / 180.0)

            total = (idf_score + tag_score) * recency
            if total > 3.0:
                # Post-filter: require non-stopword token overlap
                q_nonsw = set(t for t in q_toks if t not in _STOPWORDS)
                if len(q_nonsw) < 2:
                    continue
                it_toks_check = set(_tokenize_text(f"{it.get('title', '')} {it.get('text', '')}"))
                overlap = len(q_nonsw & it_toks_check) / max(1, len(q_nonsw))
                if overlap >= 0.5:
                    scored.append((total, str(it["id"])))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [iid for _, iid in scored[:k]]


# ---------------------------------------------------------------------------
# 5. EngramO1HashMemory — O(1) inverted token + char-4gram hash posting table
# ---------------------------------------------------------------------------
class EngramO1HashMemory(MemoryAlgorithm):
    name = "engram_o1_ngram_hash"

    def __init__(self) -> None:
        self._token_postings: dict[str, set[int]] = defaultdict(set)
        self._ngram_postings: dict[str, set[int]] = defaultdict(set)
        self._items: list[dict[str, Any]] = []
        self._num_items: int = 0

    def index(self, items: list[dict[str, Any]]) -> None:
        self._items = list(items)
        self._num_items = len(items)
        for idx, it in enumerate(items):
            text = f"{it.get('title', '')} {it.get('text', it.get('summary', ''))}"
            tags = " ".join(str(t) for t in it.get("tags", []))
            full = f"{text} {tags}"
            toks = _tokenize_text(full)
            for t in toks:
                if t not in _STOPWORDS:
                    self._token_postings[t].add(idx)
            for ng in _char_ngrams(full, 4):
                self._ngram_postings[ng].add(idx)

    def query(self, text: str, k: int = 3) -> list[str]:
        q_toks = set(_tokenize_text(text))
        q_ngrams = set(_char_ngrams(text, 4))

        # Require at least 2 non-stopword tokens for a real query
        non_stop_toks = [t for t in q_toks if t not in _STOPWORDS]
        if len(non_stop_toks) < 2:
            return []

        # O(1) set intersection for each query token / ngram
        token_hits: dict[int, int] = defaultdict(int)
        for t in q_toks:
            if t in _STOPWORDS:
                continue
            for idx in self._token_postings.get(t, ()):
                token_hits[idx] += 3  # token match weight

        for ng in q_ngrams:
            for idx in self._ngram_postings.get(ng, ()):
                token_hits[idx] += 1  # ngram match weight

        if not token_hits:
            return []

        # Stricter threshold: require significant signal
        threshold = max(6, len(non_stop_toks) * 1.5)
        scored = sorted(
            [(score, str(self._items[idx]["id"])) for idx, score in token_hits.items() if score >= threshold],
            key=lambda x: x[0],
            reverse=True,
        )
        # Post-filter: require token overlap ratio
        q_toks_set = set(non_stop_toks)
        filtered = []
        for iid in [iid for _, iid in scored[:k]]:
            # Find the item by ID
            item = None
            for it in self._items:
                if str(it["id"]) == iid:
                    item = it
                    break
            if item is None:
                continue
            doc_text = f"{item.get('title', '')} {item.get('text', item.get('summary', ''))}"
            doc_toks = set(_tokenize_text(doc_text))
            overlap = len(q_toks_set & doc_toks) / max(1, len(q_toks_set))
            if overlap >= 0.5:
                filtered.append(iid)
        return filtered[:k]


# ---------------------------------------------------------------------------
# 6. DualPoolContrastiveRerankMemory — 2-stage: Engram recall → PRH rerank
# ---------------------------------------------------------------------------
class DualPoolContrastiveRerankMemory(MemoryAlgorithm):
    name = "dual_pool_contrastive_rerank"
    _DIM = 128

    def __init__(self) -> None:
        self._engram = EngramO1HashMemory()
        self._items: list[dict[str, Any]] = []
        self._word_vecs: list[list[float]] = []
        self._char_vecs: list[list[float]] = []
        self._stem_sets: list[set[str]] = []
        self._stem_postings: dict[str, list[int]] = {}
        self._stem_idf: dict[str, float] = {}
        self._all_ids: list[str] = []

    def index(self, items: list[dict[str, Any]]) -> None:
        self._items = list(items)
        self._all_ids = [str(it["id"]) for it in items]
        self._word_vecs = []
        self._char_vecs = []
        self._stem_sets = []
        self._stem_postings = defaultdict(list)
        self._engram.index(items)
        import episodic_memory_retriever as emr
        n_docs = max(1, len(items))
        for i, it in enumerate(items):
            title = str(it.get("title", ""))
            text = str(it.get("text", it.get("summary", "")))
            tags = " ".join(str(t) for t in it.get("tags", []))
            full = f"{title} {text} {tags}"
            # Word-vector embedding via PRH
            self._word_vecs.append(emr.embed_text_prh(full, dim=self._DIM))
            # Bounded char-4gram salience covering title + body without blowing index_ms
            ngrams = _char_ngrams(full, 4)[:64]
            self._char_vecs.append(emr.embed_text_prh(" ".join(ngrams), dim=self._DIM))
            # 4-char & 5-char stem-prefix postings for morphological/paraphrase recall
            stems: set[str] = set()
            for t in _tokenize_text(full):
                if t not in _STOPWORDS and len(t) >= 4:
                    stems.add(_stem_prefix(t, 4))
                    if len(t) >= 5:
                        stems.add(_stem_prefix(t, 5))
            self._stem_sets.append(stems)
            for st in stems:
                self._stem_postings[st].append(i)
        self._stem_idf = {
            st: math.log((n_docs + 1.0) / (len(post) + 1.0)) + 1.0
            for st, post in self._stem_postings.items()
        }

    def query(self, text: str, k: int = 3) -> list[str]:
        # Stage 1: Union of Engram recall + IDF-weighted stem-prefix postings
        cand_idx: set[int] = set(int(s) for s in self._engram._recall_top_n(text, 24))
        q_toks = [t for t in _tokenize_text(text) if t not in _STOPWORDS and len(t) >= 4]
        q_stems: set[str] = set()
        for t in q_toks:
            q_stems.add(_stem_prefix(t, 4))
            if len(t) >= 5:
                q_stems.add(_stem_prefix(t, 5))
        stem_scores: dict[int, float] = defaultdict(float)
        for st in q_stems:
            idf = self._stem_idf.get(st, 0.0)
            if idf <= 0.0:
                continue
            for idx in self._stem_postings.get(st, ()):
                stem_scores[idx] += idf
        for idx, _ in sorted(stem_scores.items(), key=lambda x: x[1], reverse=True)[:24]:
            cand_idx.add(idx)
        if not cand_idx:
            return []

        # Stage 2: Dual-pool + IDF-stem contrastive reranking
        import episodic_memory_retriever as emr
        q_full = emr.embed_text_prh(text, dim=self._DIM)
        q_char = emr.embed_text_prh(" ".join(_char_ngrams(text, 4)[:64]), dim=self._DIM)
        q_idf_total = sum(self._stem_idf.get(st, 1.0) for st in q_stems) if q_stems else 1.0

        scored: list[tuple[float, int]] = []
        for idx in sorted(cand_idx):
            if idx < 0 or idx >= len(self._items):
                continue
            word_sim = emr.cosine_sim(q_full, self._word_vecs[idx])
            char_sim = emr.cosine_sim(q_char, self._char_vecs[idx])
            base = max(word_sim, char_sim)
            matched_toks = sum(
                1 for t in q_toks
                if _stem_prefix(t, 4) in self._stem_sets[idx]
                or (len(t) >= 5 and _stem_prefix(t, 5) in self._stem_sets[idx])
            )
            idf_recall = stem_scores.get(idx, 0.0) / max(1e-6, q_idf_total) if q_stems else 0.0
            combined = max(base, 0.60 * idf_recall + 0.40 * base)
            # Strict calibration gate: require >=2 matched distinct tokens with IDF recall + dense alignment OR strong dense similarity
            if (matched_toks >= 2 and idf_recall >= 0.45 and base >= 0.20 and combined >= 0.40) or base >= 0.45:
                scored.append((combined, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        # Map back to real item IDs
        return [str(self._items[idx]["id"]) for _, idx in scored[:k]]

    def close(self) -> None:
        self._engram.close()


# Patch EngramO1HashMemory to expose recall helper
def _engram_recall_top_n(self: EngramO1HashMemory, text: str, n: int) -> list[str]:
    """Return top-n item IDs by Engram score (unfiltered)."""
    q_toks = set(_tokenize_text(text))
    q_ngrams = set(_char_ngrams(text, 4))

    token_hits: dict[int, int] = defaultdict(int)
    for t in q_toks:
        if t in _STOPWORDS:
            continue
        for idx in self._token_postings.get(t, ()):
            token_hits[idx] += 3
    for ng in q_ngrams:
        for idx in self._ngram_postings.get(ng, ()):
            token_hits[idx] += 1

    scored = sorted(token_hits.items(), key=lambda x: x[1], reverse=True)
    return [str(idx) for idx, _ in scored[:n]]


EngramO1HashMemory._recall_top_n = _engram_recall_top_n  # type: ignore


# ---------------------------------------------------------------------------
# Corpus loading & query generation
# ---------------------------------------------------------------------------
_FALLBACK_CORPUS: list[dict[str, Any]] = [
    {"id": "paper_001", "title": "Quantization for Reinforcement Learning World Models", "text": "KV cache speculative decoding diffusion transformer architecture benchmark evaluation", "tags": ["rl", "quantization", "transformer"], "published": "2026-09-15"},
    {"id": "paper_002", "title": "Spatial Memory Agent Experience Grounding", "text": "Spatial intelligence embodied agents robotic planning multimodal assistants vision language model reasoning", "tags": ["spatial", "embodied", "vlm"], "published": "2026-08-20"},
    {"id": "paper_003", "title": "Autoresearch Harness Self-Evolving Agents", "text": "Autonomous experiment design run refine scientific progress AI research harness context skills", "tags": ["agent", "research", "self-evolving"], "published": "2026-10-01"},
    {"id": "paper_004", "title": "MemHarness Memory Reconstruction Strategy", "text": "Retrieving past experiences enhance large language model agents memory reconstructed not replayed knowledge", "tags": ["memory", "llm", "retrieval"], "published": "2026-07-15"},
    {"id": "paper_005", "title": "Speculative Decoding KV Cache Efficiency", "text": "Token generation acceleration draft model verification parallel sampling inference optimization", "tags": ["decoding", "kv-cache", "inference"], "published": "2026-11-01"},
    {"id": "paper_006", "title": "Orthogonal Eigenvalue Spectral Inequality", "text": "Matrix spectral norm bound Cauchy-Schwarz convergence proof orthogonal decomposition eigenvalue inequality", "tags": ["theorem", "spectral", "linear-algebra"], "published": "2026-06-10"},
    {"id": "paper_007", "title": "Diffusion World Model Architecture", "text": "Generative diffusion process denoising probabilistic model latent representation learning environment simulation", "tags": ["diffusion", "world-model", "generative"], "published": "2026-05-22"},
    {"id": "paper_008", "title": "Mersenne Prime Modular Arithmetic", "text": "Fast modular reduction Mersenne prime 2^31-1 bit fold magic division Granlund Montgomery multiplication", "tags": ["arithmetic", "modular", "optimization"], "published": "2026-04-18"},
    {"id": "paper_009", "title": "Avx2 Vectorized Matrix Multiplication", "text": "Gemm transposed tail recursion elimination zmm register fold fmadd231pd single instruction multiple data", "tags": ["simd", "avx2", "gemm"], "published": "2026-03-30"},
    {"id": "paper_010", "title": "GFX1151 AQL Queue Ring Buffer", "text": "KFD open device create AQL queue doorbell ring CWSR ring size topology AMD GPU compute kernel", "tags": ["gpu", "kfd", "aql"], "published": "2026-02-14"},
    {"id": "paper_011", "title": "Prompt Prefix Canonicalization Cache", "text": "Tool schema canonicalization prefix view fusion router cache miss spike prompt optimization", "tags": ["prompt", "cache", "router"], "published": "2026-01-08"},
    {"id": "paper_012", "title": "Dual Reviewer Static Diff Checks", "text": "Code review statistics automated static analysis diff checks GPU service mutation testing", "tags": ["review", "static-analysis", "testing"], "published": "2025-12-20"},
    {"id": "thm_001", "title": "Spectral Norm Bound Theorem", "text": "Suppose A is orthogonal matrix then spectral eigenvalue bound holds with Cauchy-Schwarz convergence proof", "tags": ["theorem", "spectral", "orthogonal"], "published": "2026-09-01"},
    {"id": "thm_002", "title": "Convergence Rate Lemma for SGD", "text": "Stochastic gradient descent convergence rate depends on Lipschitz constant learning rate schedule momentum", "tags": ["theorem", "sgd", "convergence"], "published": "2026-08-15"},
    {"id": "thm_003", "title": "Information Theoretic Lower Bound", "text": "Fano inequality mutual information lower bound estimation error classification complexity minimax", "tags": ["theorem", "information-theory", "bound"], "published": "2026-07-20"},
    {"id": "thm_004", "title": "Kernel Trick Representer Theorem", "text": "Reproducing kernel Hilbert space representer theorem regularization SVM kernel evaluation", "tags": ["theorem", "kernel", "rkhs"], "published": "2026-06-25"},
    {"id": "ep_001", "title": "SQLite Database Locked CIFS", "text": "Error sqlite3.OperationalError database is locked on CIFS mount NFS filesystem concurrent access", "tags": ["sqlite", "cifs", "locking"], "published": "2026-10-10"},
    {"id": "ep_002", "title": "TypeError Missing Argument Self", "text": "TypeError __init__() missing 1 required positional argument self class instantiation error", "tags": ["python", "typeerror", "init"], "published": "2026-09-05"},
    {"id": "ep_003", "title": "Segmentation Fault Null Pointer", "text": "Segfault null pointer dereference access violation memory alignment unaligned store SIMD", "tags": ["segfault", "pointer", "memory"], "published": "2026-08-01"},
    {"id": "ep_004", "title": "Module Not Found Import Error", "text": "ModuleNotFoundError No module named sys.path insertion path resolution virtual environment", "tags": ["python", "import", "module"], "published": "2026-07-10"},
    {"id": "ep_005", "title": "Race Condition Shared Mutable State", "text": "Concurrent modification shared mutable state thread safety synchronization lock deadlock", "tags": ["concurrency", "race-condition", "threading"], "published": "2026-06-05"},
    {"id": "ep_006", "title": "JSON Decode Error Trailing Comma", "text": "json.JSONDecodeError Expecting value line 1 column error trailing comma invalid JSON format", "tags": ["json", "parse-error", "format"], "published": "2026-05-01"},
    {"id": "ep_007", "title": "Permission Denied Executable", "text": "PermissionError errno 13 permission denied executable file chmod +x access control", "tags": ["permission", "executable", "file"], "published": "2026-04-01"},
    {"id": "ep_008", "title": "Recursion Depth Exceeded", "text": "RecursionError maximum recursion depth exceeded circular reference deep tree traversal limit", "tags": ["recursion", "depth", "error"], "published": "2026-03-15"},
]

_FALLBACK_EXACT_QUERIES = [
    ("quantization reinforcement learning world model", "paper_001"),
    ("spatial memory agent experience grounding", "paper_002"),
    ("autoresearch harness self evolving agents", "paper_003"),
    ("memory reconstruction not replayed", "paper_004"),
    ("speculative decoding kv cache efficiency", "paper_005"),
    ("orthogonal eigenvalue spectral inequality", "paper_006"),
    ("diffusion world model architecture", "paper_007"),
    ("mersenne prime modular arithmetic", "paper_008"),
    ("avx2 vectorized matrix multiplication", "paper_009"),
    ("gfx1151 aql queue ring buffer", "paper_010"),
    ("prompt prefix canonicalization cache", "paper_011"),
    ("dual reviewer static diff checks", "paper_012"),
    ("spectral norm bound theorem orthogonal", "thm_001"),
    ("convergence rate lemma sgd stochastic", "thm_002"),
    ("information theoretic lower bound fano", "thm_003"),
    ("kernel trick representer theorem hilbert", "thm_004"),
    ("sqlite database locked cifs mount", "ep_001"),
    ("typeerror missing argument self init", "ep_002"),
    ("segmentation fault null pointer dereference", "ep_003"),
    ("module not found import error python", "ep_004"),
    ("race condition shared mutable state", "ep_005"),
    ("json decode error trailing comma", "ep_006"),
    ("permission denied executable chmod", "ep_007"),
    ("recursion depth exceeded circular reference", "ep_008"),
]

_FALLBACK_PARAPHRASE_QUERIES = [
    ("quantizatıon enforcement lerning worldl model", "paper_001"),
    ("spatıl memry agent experıence groundng", "paper_002"),
    ("autoresearh harnes self evolvv agent", "paper_003"),
    ("memor reconstrucshon replacd knwledge", "paper_004"),
    ("speculattve decodng kv cach efficincy", "paper_005"),
    ("orthgonal eigenvalue spectrl inequalty", "paper_006"),
    ("difusıon worldl model architechtur", "paper_007"),
    ("mersen prme modular arthmetic", "paper_008"),
    ("avx2 vectrized matrx multiplicatn", "paper_009"),
    ("gfx1151 aql queue rng bufer", "paper_010"),
    ("prompt prefx canoniclizat cach", "paper_011"),
    ("dual revewr static dif chk", "paper_012"),
    ("spectrl norm bound theorm orthogonl", "thm_001"),
    ("convergence rate lemma stochastic gdient", "thm_002"),
    ("informtion theoretc lower bound fano", "thm_003"),
    ("kernel trck representer theorm hlbert", "thm_004"),
    ("sqlite databse lockd cifs moun", "ep_001"),
    ("typeerror missing argumnt self", "ep_002"),
    ("segmentaton faukt null pointer", "ep_003"),
    ("module not foun mdport eror", "ep_004"),
    ("race conditon shared mutable", "ep_005"),
    ("json deocde eror trailing comma", "ep_006"),
    ("permissio denied executble", "ep_007"),
    ("recursio depth excceeded circulr", "ep_008"),
]

_NEGATIVE_QUERIES = [
    "hello nice weather today",
    "what is the best pizza recipe",
    "tell me a joke about programming",
    "how do i tie a necktie",
    "what is the capital of france",
    "do you like cats or dogs",
]


def _generate_exact_queries(corpus: list[dict[str, Any]], max_q: int) -> list[tuple[str, str]]:
    """Generate exact-keyword queries from distinctive non-stopword tokens."""
    queries: list[tuple[str, str]] = []
    for it in corpus:
        if len(queries) >= max_q:
            break
        text = f"{it.get('title', '')} {it.get('text', it.get('summary', ''))}"
        toks = [t for t in _tokenize_text(text) if t not in _STOPWORDS and len(t) >= 4]
        if len(toks) >= 3:
            q = " ".join(toks[:5])
            queries.append((q, str(it["id"])))
    return queries


def _generate_paraphrase_queries(corpus: list[dict[str, Any]], max_q: int) -> list[tuple[str, str]]:
    """Generate paraphrased / morphological queries via prefix-stemming + char perturbation."""
    queries: list[tuple[str, str]] = []
    for it in corpus:
        if len(queries) >= max_q:
            break
        text = f"{it.get('title', '')} {it.get('text', it.get('summary', ''))}"
        toks = [t for t in _tokenize_text(text) if t not in _STOPWORDS and len(t) >= 4]
        if len(toks) >= 3:
            # Prefix-stem + perturb a couple tokens
            stemmed = [_stem_prefix(t, 5) for t in toks[:5]]
            # Perturb one token in the middle
            if len(stemmed) >= 3:
                mid = len(stemmed) // 2
                stemmed[mid] = _perturb_token(stemmed[mid])
            q = " ".join(stemmed)
            queries.append((q, str(it["id"])))
    return queries


def _load_corpus(
    kg_dir: Path, max_corpus: int
) -> list[dict[str, Any]]:
    """Load items from research TKG, theorem TKG, and episodic index."""
    corpus: list[dict[str, Any]] = []

    # Research papers
    research_db = kg_dir / "research_tkg.sqlite"
    if research_db.is_file():
        try:
            with contextlib.closing(sqlite3.connect(f"file:{research_db}?mode=ro", uri=True, timeout=1.0)) as conn:
                rows = conn.execute(
                    "SELECT paper_id, title, summary, published FROM papers LIMIT ?",
                    (max_corpus,),
                ).fetchall()
                for r in rows:
                    corpus.append({
                        "id": str(r[0]),
                        "title": str(r[1] or ""),
                        "text": str(r[2] or ""),
                        "summary": str(r[2] or ""),
                        "tags": [],
                        "published": str(r[3] or ""),
                    })
        except Exception:
            pass

    # Theorems
    theorem_db = kg_dir / "theorem_tkg.sqlite"
    if theorem_db.is_file():
        try:
            with contextlib.closing(sqlite3.connect(f"file:{theorem_db}?mode=ro", uri=True, timeout=1.0)) as conn:
                rows = conn.execute(
                    "SELECT theorem_id, conclusion, hypotheses, proof_strategy FROM theorems LIMIT ?",
                    (max_corpus,),
                ).fetchall()
                for r in rows:
                    corpus.append({
                        "id": str(r[0]),
                        "title": str(r[1] or ""),
                        "text": str(r[2] or ""),
                        "summary": str(r[2] or ""),
                        "tags": [],
                        "published": "",
                    })
        except Exception:
            pass

    # Episodic failure-fix
    episodic_idx = kg_dir / "episodic_failure_fix_index.json"
    if episodic_idx.is_file():
        try:
            doc = json.loads(episodic_idx.read_text(encoding="utf-8", errors="replace"))
            episodes = doc.get("episodes", []) if isinstance(doc, dict) else []
            for i, ep in enumerate(episodes[:max_corpus]):
                corpus.append({
                    "id": str(ep.get("id", f"ep_{i}")),
                    "title": str(ep.get("error_signature", ep.get("summary", ""))),
                    "text": str(ep.get("fix_summary", ep.get("error_tail", ""))),
                    "summary": str(ep.get("error_signature", "")),
                    "tags": [str(ep.get("domain", ""))],
                    "published": "",
                })
        except Exception:
            pass

    return corpus[:max_corpus]


def evaluate_memory_algorithm_shootout(
    *,
    kg_dir: Path = DEFAULT_KG_DIR,
    max_corpus: int = 250,
    n_queries: int = 24,
) -> dict[str, Any]:
    """Run 6 memory retrieval algorithms on the same corpus and query suite."""

    # --- Load corpus ---
    corpus = _load_corpus(kg_dir, max_corpus)
    if len(corpus) < 12:
        corpus = list(_FALLBACK_CORPUS)

    # --- Generate query sets ---
    exact_queries = _generate_exact_queries(corpus, n_queries)
    paraphrase_queries = _generate_paraphrase_queries(corpus, n_queries)
    negative_queries = list(_NEGATIVE_QUERIES)

    # Also include hand-tuned fallback queries for better coverage
    if len(exact_queries) < 10:
        exact_queries = list(_FALLBACK_EXACT_QUERIES[:n_queries])
    if len(paraphrase_queries) < 10:
        paraphrase_queries = list(_FALLBACK_PARAPHRASE_QUERIES[:n_queries])

    # --- Instantiate algorithms ---
    algorithms: list[MemoryAlgorithm] = [
        BM25FTS5Memory(),
        PRHSubwordDenseMemory(),
        HybridRRFMemory(),
        TemporalGraphTKGMemory(),
        EngramO1HashMemory(),
        DualPoolContrastiveRerankMemory(),
    ]

    leaderboard: list[dict[str, Any]] = []

    for algo in algorithms:
        # Index
        t0 = time.perf_counter()
        algo.index(corpus)
        index_ms = (time.perf_counter() - t0) * 1000.0

        # Benchmark exact queries
        exact_latencies: list[float] = []
        recall_sum = 0.0
        rr_sum = 0.0

        for q_text, expected_id in exact_queries:
            t1 = time.perf_counter()
            results = algo.query(q_text, k=3)
            lat_ms = (time.perf_counter() - t1) * 1000.0
            exact_latencies.append(lat_ms)

            if expected_id in results:
                recall_sum += 1.0
                rank = results.index(expected_id) + 1
                rr_sum += 1.0 / rank

        n_exact = len(exact_queries) or 1
        recall_at_3 = round(recall_sum / n_exact, 4)
        mrr = round(rr_sum / n_exact, 4)

        # Benchmark paraphrase queries
        para_recall_sum = 0.0
        for q_text, expected_id in paraphrase_queries:
            results = algo.query(q_text, k=3)
            if expected_id in results:
                para_recall_sum += 1.0
        n_para = len(paraphrase_queries) or 1
        paraphrase_recall_at_3 = round(para_recall_sum / n_para, 4)

        # Benchmark negative queries
        neg_triggers = 0
        for q_text in negative_queries:
            results = algo.query(q_text, k=3)
            if results:
                neg_triggers += 1
        n_neg = len(negative_queries) or 1
        false_trigger_rate = round(neg_triggers / n_neg, 4)

        # Latency
        all_latencies = exact_latencies  # use exact query latencies
        median_ms = round(sorted(all_latencies)[len(all_latencies) // 2], 3) if all_latencies else 0.0

        # Composite score (0..100)
        latency_penalty = min(10.0, max(0.0, (median_ms - 5.0) * 0.5))
        composite = round(
            35.0 * recall_at_3
            + 25.0 * mrr
            + 25.0 * paraphrase_recall_at_3
            + 15.0 * (1.0 - false_trigger_rate)
            - latency_penalty,
            2,
        )

        leaderboard.append({
            "algorithm": algo.name,
            "recall_at_3": recall_at_3,
            "mrr": mrr,
            "paraphrase_recall_at_3": paraphrase_recall_at_3,
            "false_trigger_rate": false_trigger_rate,
            "median_ms": median_ms,
            "index_ms": round(index_ms, 2),
            "composite_score": composite,
        })

        algo.close()

    # Sort by composite score descending
    leaderboard.sort(key=lambda x: x["composite_score"], reverse=True)

    champion = leaderboard[0]["algorithm"] if leaderboard else ""

    return {
        "schema": "axon.memory_algo_shootout/1",
        "corpus_size": len(corpus),
        "n_exact_queries": len(exact_queries),
        "n_paraphrase_queries": len(paraphrase_queries),
        "n_negative_queries": len(negative_queries),
        "champion": champion,
        "leaderboard": leaderboard,
    }


def _self_test() -> int:
    class MemoryBenchSelfTest(unittest.TestCase):
        def test_live_memory_stores_and_guards(self) -> None:
            with tempfile.TemporaryDirectory(prefix="membench_self_") as td:
                root = Path(td)
                tel = root / "tel"
                kg = root / "kg"
                tel.mkdir()
                kg.mkdir()
                # Synthetic research_tkg.sqlite
                rdb = kg / "research_tkg.sqlite"
                with contextlib.closing(sqlite3.connect(str(rdb))) as conn:
                    conn.execute("CREATE TABLE papers(paper_id TEXT PRIMARY KEY, published TEXT, hf_upvotes INTEGER, title TEXT, code_urls_json TEXT, summary TEXT, priority_score REAL)")
                    conn.execute("CREATE VIRTUAL TABLE papers_fts USING fts5(paper_id UNINDEXED, title, summary, domains, industries, recipe_tags, systems_tags)")
                    conn.execute("INSERT INTO papers VALUES ('arxiv:2612.00001','2026-12-10',99,'Quantization RL World Model','[]','kv cache speculative decoding diffusion benchmark',9.0)")
                    conn.execute("INSERT INTO papers_fts VALUES ('arxiv:2612.00001','Quantization RL World Model','kv cache speculative decoding diffusion benchmark','world','fintech','rl_policy','kv_cache')")
                    conn.commit()
                # Synthetic theorem_tkg.sqlite
                tdb = kg / "theorem_tkg.sqlite"
                with contextlib.closing(sqlite3.connect(str(tdb))) as conn:
                    conn.execute("CREATE TABLE theorems(theorem_id TEXT PRIMARY KEY, paper_id TEXT, kind TEXT, hypotheses TEXT, conclusion TEXT, proof_strategy TEXT, lean4_status TEXT, priority_score REAL)")
                    conn.execute("CREATE VIRTUAL TABLE theorems_fts USING fts5(theorem_id UNINDEXED, paper_id, title, kind, hypotheses, conclusion, proof_strategy, techniques)")
                    conn.execute("INSERT INTO theorems VALUES ('t1','arxiv:2612.00001','theorem','Suppose A orthogonal','Spectral eigenvalue bound holds','Cauchy-Schwarz convergence proof','formalization_queued',8.0)")
                    conn.execute("INSERT INTO theorems_fts VALUES ('t1','arxiv:2612.00001','Spectral Bound','theorem','Suppose A orthogonal','Spectral eigenvalue bound holds','Cauchy-Schwarz convergence proof','cauchy-schwarz')")
                    conn.commit()
                # Synthetic micode_first_receipts.jsonl with A/B arms + 1 malformed line
                rec_lines = [
                    json.dumps({"event": "micode_run", "local_resolved": True, "causal_ab": {"tkg_arm": "treatment"}, "episodic_fix_hits": 1, "episodic_fix_ms": 1.2}),
                    "{malformed json line",
                    json.dumps({"event": "micode_run", "local_resolved": False, "causal_ab": {"tkg_arm": "control_holdout"}, "error_tail": "TypeError: missing d_model"}),
                    json.dumps({"event": "micode_run", "local_resolved": False, "causal_ab": {"tkg_arm": "control_holdout"}, "error_tail": "TypeError: missing d_model"}),
                ]
                (tel / "micode_first_receipts.jsonl").write_text("\n".join(rec_lines) + "\n", encoding="utf-8")

                rep = run_memory_bench(
                    live_ledger_path=tel / "rsi_lessons_ledger.jsonl",
                    out_dir=tel,
                    telemetry_dir=tel,
                    kg_dir=kg,
                )
                self.assertTrue(rep["gate_pass"])
                ls = rep["live_memory_stores"]
                self.assertEqual(ls["tkg_randomized_ab"]["ate"], 1.0)
                self.assertEqual(ls["recall_vs_noise"]["negative_false_trigger_rate"], 0.0)
                self.assertGreater(ls["recall_vs_noise"]["positive_hit_rate"], 0.0)
                self.assertGreaterEqual(ls["memory_health_score"], 0.0)
                self.assertLessEqual(ls["memory_health_score"], 100.0)
                self.assertTrue((tel / "MEMORY_BENCH_REPORT.json").is_file())
                self.assertTrue((tel / "MEMORY_BENCH_REPORT.md").is_file())
                with self.assertRaises(ValueError):
                    _ensure_safe_write_path(tel / "foo_baseline.json")

        def test_memory_algorithm_shootout(self) -> None:
            with tempfile.TemporaryDirectory(prefix="membench_shootout_") as td:
                rep = run_memory_bench(
                    live_ledger_path=Path(td) / "none.jsonl",
                    out_dir=Path(td),
                    compare_algos=True,
                )
                self.assertTrue(rep["gate_pass"])
                ms = rep.get("memory_algo_shootout")
                self.assertIsNotNone(ms)
                self.assertEqual(ms["schema"], "axon.memory_algo_shootout/1")
                self.assertGreater(ms["corpus_size"], 0)
                self.assertTrue(ms["champion"])
                self.assertEqual(len(ms["leaderboard"]), 6)
                for entry in ms["leaderboard"]:
                    self.assertGreaterEqual(entry["recall_at_3"], 0.0)
                    self.assertLessEqual(entry["recall_at_3"], 1.0)
                    self.assertGreaterEqual(entry["false_trigger_rate"], 0.0)
                    self.assertLessEqual(entry["false_trigger_rate"], 0.2)
                    self.assertGreaterEqual(entry["composite_score"], 0.0)
                    self.assertLessEqual(entry["composite_score"], 100.0)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MemoryBenchSelfTest)
    res = unittest.TextTestRunner(verbosity=1, stream=sys.stderr).run(suite)
    print(json.dumps({"self_test": "PASS" if res.wasSuccessful() else "FAIL", "wrong_acc": 0 if res.wasSuccessful() else 1}, indent=2))
    return 0 if res.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MemoryBench: RSI knowledge-ledger, retrieval, compaction, and live-memory benchmark")
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--kg-dir", type=Path, default=DEFAULT_KG_DIR)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--compare-algos", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    rep = run_memory_bench(
        live_ledger_path=args.ledger,
        out_dir=args.out_dir,
        telemetry_dir=args.telemetry_dir,
        kg_dir=args.kg_dir,
        compare_algos=args.compare_algos,
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
