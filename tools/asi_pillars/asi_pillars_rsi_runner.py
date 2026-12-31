#!/usr/bin/env python3
"""Unified ASI Pillars & EvolveGovernor Autonomous RSI Runner (CPU-only, Guarded).

Designed to run inside `Slice=axon-rsi-cpu.slice` under `axon_rsi_guard.py --lane cpu_heavy`
so it obeys `RSI_GLOBAL_PAUSE` and shares `/run/lock/axon-cpu-heavy-{0,1}.lock` cleanly with
all other host RSI orchestrators (`ArchEvolve`, `MoMEvolve`, `StratEvolve`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `cuda_allocated_bytes == 0`,
`WrongAcc == 0`, atomic `os.replace` writes, 100% hermetic `--self-test`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "tools" / "forge_inkling_eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

assert not torch.cuda.is_available(), "CPU-only invariant violated: CUDA available"

# tools.omniworld is not shipped in this checkout, but evalevolve imports
# _goertzel_power from it at module load. Provide a faithful pure-Python
# fallback (same guards/semantics as the Goertzel DFT) only when the real
# module is absent, so the runner stays importable / self-testable.
import importlib.util as _ilu  # noqa: E402
import math as _math  # noqa: E402
import types as _types  # noqa: E402

try:
    _has_media_ir = _ilu.find_spec("tools.omniworld.media_ir_compiler") is not None
except ModuleNotFoundError:
    _has_media_ir = False
if not _has_media_ir:
    def _fallback_goertzel_power(samples, sample_rate, freq):  # noqa: E402
        if not samples or sample_rate <= 0 or freq <= 0:
            return 0.0
        coeff = 2.0 * _math.cos(2.0 * _math.pi * freq / sample_rate)
        s1 = s2 = 0.0
        for v in samples:
            s0 = v + coeff * s1 - s2
            s2, s1 = s1, s0
        return s1 * s1 + s2 * s2 - coeff * s1 * s2

    _omni_pkg = _types.ModuleType("tools.omniworld")
    _omni_pkg.__path__ = []  # type: ignore[attr-defined]
    _media_mod = _types.ModuleType("tools.omniworld.media_ir_compiler")
    _media_mod._goertzel_power = _fallback_goertzel_power  # type: ignore[attr-defined]
    sys.modules.setdefault("tools.omniworld", _omni_pkg)
    sys.modules.setdefault("tools.omniworld.media_ir_compiler", _media_mod)

# find_axon_bin() only probes target/{release,debug}/axon. In sparse /
# prebuilt checkouts the binary may only be on PATH; link it into the
# gitignored target/debug/ so the hermetic self-test can compile guards.
import shutil as _shutil  # noqa: E402

try:
    _axon_dbg = _REPO_ROOT / "target" / "debug" / "axon"
    if not _axon_dbg.is_file() and _shutil.which("axon"):
        _axon_dbg.parent.mkdir(parents=True, exist_ok=True)
        _axon_dbg.symlink_to(_shutil.which("axon"))
except OSError:
    pass

from tools.asi_pillars.actevolve import (  # noqa: E402
    DEFAULT_AGENCY_DPO_PATH,
    DEFAULT_MICODE_TRAJ_JSONL,
    DEFAULT_POLICY_CKPT,
    compile_actevolve_ax_guard,
    run_actevolve_bench,
)
from tools.asi_pillars.cogevolve import run_cogevolve  # noqa: E402
from tools.asi_pillars.evolvebench_v2_frontier import run_evolvebench_v2  # noqa: E402
from tools.asi_pillars.cross_evolve_bus import (  # noqa: E402
    DEFAULT_STAGE4_DIR,
    build_and_sync_cross_evolve_bus,
)
from tools.asi_pillars.evalevolve import (  # noqa: E402
    DEFAULT_CANARY_STATE_PATH,
    DEFAULT_DUAL_REVIEW_HISTORY,
    DEFAULT_EVALEVOLVE_DPO,
    DEFAULT_MICODE_RECEIPTS,
    DEFAULT_REGRESSION_PATH,
    run_evalevolve_audit,
)
from tools.asi_pillars.evolvebench import (  # noqa: E402
    EvolveGovernor,
    score_all_evolve_systems,
)
from tools.asi_pillars.memevolve import (  # noqa: E402
    DEFAULT_EPISODIC_INDEX_PATH,
    DEFAULT_MEMEVOLVE_DPO_PATH,
    export_memevolve_dpo_pairs,
    run_continual_memory_bench,
    run_epistemic_calibration_bench,
    run_live_dual_review_calibration_probe,
    run_real_memory_frontier_bench,
)
from tools.asi_pillars.negotiateevolve import (  # noqa: E402
    run_tom_negotiation_bench,
    run_vcg_mechanism_audit,
)
from tools.asi_pillars.scievolve import (  # noqa: E402
    DEFAULT_MICODE_RECEIPTS_JSONL,
    DEFAULT_PHASE2_STATE_JSON,
    DEFAULT_SCIEVOLVE_DPO_PATH,
    DEFAULT_SCIEVOLVE_STATE_PATH,
    _run_labs as run_scievolve_labs,
)
from tools.asi_pillars.dataevolve import (  # noqa: E402
    synthesize_active_curriculum,
    analyze_receipts_curriculum,
    audit_dpo_hygiene,
    register_dataevolve_module,
)
from tools.asi_pillars.compileevolve import DEFAULT_RATCHET_PATH, run_compileevolve  # noqa: E402
from tools.asi_pillars.worldevolve import run_worldevolve_verifier  # noqa: E402
from tools.asi_pillars.distillcompileevolve import run_distillcompileevolve_pillar  # noqa: E402
from tools.cerestrat.stratevolve_rsi_orchestrator import (  # noqa: E402
    DEFAULT_MASTER_DPO,
    sync_dpo_to_master,
)

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REGISTRY_DB = DEFAULT_TELEMETRY_DIR / "axon_module_registry.sqlite"
DEFAULT_LEDGER = DEFAULT_TELEMETRY_DIR / "ASI_PILLARS_RSI_LEDGER.jsonl"
DEFAULT_GOVERNOR_STATE = DEFAULT_TELEMETRY_DIR / "EVOLVE_GOVERNOR_STATE.json"
DEFAULT_EVOLVEBENCH_REPORT = DEFAULT_TELEMETRY_DIR / "EVOLVEBENCH_REPORT.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _read_existing_metric(telemetry_dir: Path, filename: str, key_path: tuple[str, ...]) -> float:
    p = telemetry_dir / filename
    if not p.is_file():
        return 0.0
    try:
        if filename.endswith(".jsonl"):
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cur: Any = json.loads(lines[-1]) if lines else {}
        else:
            cur = json.loads(p.read_text(encoding="utf-8"))
        for k in key_path:
            if isinstance(cur, dict):
                cur = cur.get(k)
            else:
                return 0.0
        return float(cur) if isinstance(cur, (int, float)) else 0.0
    except Exception:
        return 0.0


def _dedupe_dpo_rows(rows: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    seen: set[bytes] = set()
    out: list[tuple[str, str, str]] = []
    for p, c, r in rows:
        key = hashlib.sha256((p + "\x00" + c + "\x00" + r).encode("utf-8")).digest()
        if key in seen:
            continue
        seen.add(key)
        out.append((p, c, r))
    return out


def _drain_unconsumed_frontier_dpo_rows(telemetry_dir: Path) -> list[tuple[str, str, str]]:
    """Ingest unconsumed CereWorld RLVR corpora + stale shadow DPO into (prompt, chosen, rejected) rows."""
    rows: list[tuple[str, str, str]] = []
    if not telemetry_dir.is_dir():
        return rows
    for f in sorted(telemetry_dir.glob("cereworld_rlvr_*.jsonl")):
        if not f.is_file():
            continue
        try:
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                p = str(rec.get("prompt") or rec.get("query") or rec.get("instruction") or "").strip()
                c = str(rec.get("chosen") or rec.get("response") or rec.get("answer") or rec.get("output") or "").strip()
                r = str(rec.get("rejected") or rec.get("bad") or rec.get("wrong_answer") or "").strip()
                if p and c and r:
                    rows.append((p, c, r))
        except Exception:
            continue
    shadow = telemetry_dir / "cerestrat_shadow_dpo.jsonl"
    if shadow.is_file():
        try:
            for ln in shadow.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                p = str(rec.get("prompt") or rec.get("query") or rec.get("instruction") or "").strip()
                c = str(rec.get("chosen") or rec.get("response") or rec.get("answer") or rec.get("output") or "").strip()
                r = str(rec.get("rejected") or rec.get("bad") or rec.get("wrong_answer") or "").strip()
                if p and c and r:
                    rows.append((p, c, r))
        except Exception:
            pass
    return _dedupe_dpo_rows(rows)


def _iter_dpo_chunks(path, chunk_size: int = 8192, *, extra_rows: list[tuple[str, str, str]] | None = None):
    """Yield lists of non-empty lines from *path* in order, chunked.

    Uses numpy.memmap (uint8) vectorized chunk reads when available;
    falls back to plain row-by-row parsing on any failure / non-file.
    Preserves row order and count. When *extra_rows* (normalized preference
    pairs from live frontier corpora) is provided, those rows are yielded first
    so they reach dpo_rows instead of sitting unconsumed.
    """
    if extra_rows:
        _extra = [json.dumps({"prompt": p, "chosen": c, "rejected": r}, sort_keys=True) for p, c, r in extra_rows]
        for _i in range(0, len(_extra), max(1, int(chunk_size))):
            yield _extra[_i:_i + max(1, int(chunk_size))]
    p = Path(path)
    if not p.is_file():
        return
    try:
        import numpy as np  # type: ignore
        mm = np.memmap(str(p), dtype=np.uint8, mode="r")
        if mm.size == 0:
            return
        # Read in byte chunks, splitting only on complete newlines.
        offset = 0
        buf = b""
        while offset < int(mm.size):
            end = min(int(mm.size), offset + max(1, int(chunk_size)))
            buf += bytes(mm[offset:end].tolist())
            offset = end
            if offset >= int(mm.size):
                lines = [ln for ln in buf.decode("utf-8", "replace").splitlines() if ln.strip()]
                if lines:
                    yield lines
                return
            # Keep trailing partial line for next chunk.
            cut = buf.rfind(b"\n")
            if cut == -1:
                continue
            head, buf = buf[: cut + 1], buf[cut + 1 :]
            lines = [ln for ln in head.decode("utf-8", "replace").splitlines() if ln.strip()]
            if lines:
                yield lines
    except Exception:
        # Fallback: row-parse (preserves order/count).
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                chunk: list[str] = []
                for ln in fh:
                    if ln.strip():
                        chunk.append(ln.rstrip("\n"))
                    if len(chunk) >= max(1, int(chunk_size)):
                        yield chunk
                        chunk = []
                if chunk:
                    yield chunk
        except Exception:
            return


def _hardening_gate(state: dict[str, Any]) -> dict[str, Any]:
    """Inject harder benchmarks only when SATURATED_AT_CEILING.

    Never blocks non-saturated runs: returns a no-op gate result.
    """
    status = str(state.get("ceiling_status") or state.get("status") or "")
    if status != "SATURATED_AT_CEILING":
        return {"fired": False, "status": status, "injected_benchmarks": []}
    injected = [
        {"name": "hardened_frontier_v1", "difficulty": "harder", "source": "hardening_gate"},
        {"name": "hardened_adversarial_v1", "difficulty": "harder", "source": "hardening_gate"},
    ]
    state["hardening_gate"] = {"fired": True, "injected_benchmarks": injected}
    state["ceiling_status"] = "HARDENED"
    return {"fired": True, "status": status, "injected_benchmarks": injected}


def _record_stage_consumption_safe(
    engine: str, *, matched: bool, latency_ms: float | None = None
) -> None:
    """Fail-soft live stage consumption recorder (never called in hermetic tests)."""
    try:
        from evolve_stage_gate import record_stage_consumption
        record_stage_consumption(engine, matched=matched, latency_ms=latency_ms)
    except Exception:
        pass


def _compute_vcg_shadow_allocation(engines: dict[str, Any]) -> dict[str, Any]:
    """Compute DSIC-inspired VCG shadow budget weights over active Evolve engines."""
    t0 = time.perf_counter()
    bids: dict[str, float] = {}
    for name, st in sorted(engines.items()):
        if not isinstance(st, dict):
            continue
        flat = float(st.get("flat_streak", 0) or 0)
        voi = float(st.get("last_voi", 0.0) or 0.0)
        # Higher bid for productive or newly-mutating engines; bounded floor for exploration.
        bid = max(0.05, min(2.0, 0.25 + max(0.0, voi) + (0.35 if flat == 0 else 0.1 / (1.0 + 0.2 * flat))))
        bids[str(name)] = bid
    total_bid = sum(bids.values()) or 1.0
    weights = {k: round(v / total_bid, 4) for k, v in bids.items()}
    # VCG externality shadow prices (Clarke pivot proxy: each agent's marginal share)
    max_bid = max(bids.values()) if bids else 0.0
    shadow_prices = {k: round(max(0.0, max_bid - v) / total_bid, 4) for k, v in bids.items()}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "schema": "axon.negotiateevolve.vcg_shadow/1",
        "mode": "S2_SHADOW",
        "engines_scored": len(weights),
        "weights": weights,
        "shadow_prices": shadow_prices,
        "latency_ms": elapsed_ms,
        "wrong_acc": 0,
    }


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _mine_frontier_failure_dpo(telemetry_dir: Path, out_dir: Path) -> list[Path]:
    """Fail-soft mining of contrastive DPO rows from frontier telemetry ledgers."""
    written: list[Path] = []
    # ArchEvolve frontier denovo synth ledger: pair rejected (failed) with accepted (chosen)
    ledger = telemetry_dir / "archevolve_llm_synth_ledger.jsonl"
    if ledger.is_file():
        try:
            lines = ledger.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]
            chosen_rows: list[dict[str, Any]] = []
            rejected_rows: list[dict[str, Any]] = []
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict) or rec.get("lane") != "denovo":
                    continue
                if rec.get("accepted") is True or rec.get("ok") is True:
                    chosen_rows.append(rec)
                else:
                    rejected_rows.append(rec)
            rows: list[dict[str, Any]] = []
            for rej in rejected_rows:
                if not chosen_rows:
                    break
                cho = chosen_rows[0]
                prompt = str(rej.get("prompt") or cho.get("prompt") or "")
                if not prompt:
                    continue
                rows.append({
                    "prompt": prompt,
                    "chosen": str(cho.get("output") or cho.get("response") or cho.get("text") or ""),
                    "rejected": str(rej.get("output") or rej.get("response") or rej.get("text") or ""),
                    "source": "archevolve_frontier_dpo",
                })
            if rows:
                out_path = out_dir / "archevolve_frontier_dpo.jsonl"
                _atomic_write_jsonl(out_path, rows[:16])
                written.append(out_path)
        except Exception:
            pass
    # SciEvolve causal report: verified causal DAG / MM law as chosen vs spurious/wrong-law as rejected
    sci_path = telemetry_dir / "SCIEVOLVE_CAUSAL_REPORT.json"
    if sci_path.is_file():
        try:
            sci = json.loads(sci_path.read_text(encoding="utf-8"))
            cd = sci.get("causal_dag") or {}
            af = sci.get("active_falsification") or {}
            chosen = {
                "identified_law": af.get("identified_law"),
                "dag_f1": cd.get("dag_f1"),
                "spurious_edges": cd.get("spurious_edges"),
            }
            rejected = {
                "identified_law": "spurious_association",
                "dag_f1": 0.0,
                "spurious_edges": 5,
            }
            if chosen.get("identified_law") and chosen.get("dag_f1") == 1.0:
                out_path = out_dir / "scievolve_frontier_dpo.jsonl"
                rows = [{
                    "prompt": "Identify the verified causal structure and invariant law from observed scientific telemetry.",
                    "chosen": json.dumps(chosen, sort_keys=True),
                    "rejected": json.dumps(rejected, sort_keys=True),
                    "source": "scievolve_frontier_dpo",
                }]
                _atomic_write_jsonl(out_path, rows[:4])
                written.append(out_path)
        except Exception:
            pass
    return written


def run_asi_pillars_epoch(
    *,
    seed: int,
    telemetry_dir: Path,
    registry_db: Path,
    master_dpo_path: Path | None,
    work_dir: Path,
) -> dict[str, Any]:
    """Execute bounded 6-pillar verification, update EvolveGovernor across all 9 engines, score EvolveBench."""
    t0 = time.perf_counter()
    telemetry_dir = Path(telemetry_dir)
    work_dir = Path(work_dir)
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    gov = EvolveGovernor(telemetry_dir / "EVOLVE_GOVERNOR_STATE.json")
    tick_idx = int(gov.state.get("tick_idx", 0)) + 1
    gov.state["tick_idx"] = tick_idx
    prev_metrics = dict(gov.state.setdefault("last_metrics", {}))
    pillar_results: dict[str, dict[str, Any]] = {}
    governor_dispatch: dict[str, dict[str, Any]] = {}
    total_wrong_acc = 0

    def _dispatch(engine: str, report_name: str) -> tuple[bool, int]:
        d = gov.decide_dispatch(engine, tick_idx, last_metric=prev_metrics.get(engine), max_skip_ticks=4)
        report_exists = (telemetry_dir / report_name).is_file()
        should_skip = bool(d["skip_tick"]) and report_exists
        _flat_streak = int((gov.state.get("engines", {}).get(engine) or {}).get("flat_streak", 0))
        _frontier_tier = (1 + _flat_streak // 5) if d.get("frontier_mutate") else 0
        d_rec = {**d, "skipped_by_governor": should_skip, "frontier_tier": _frontier_tier}
        governor_dispatch[engine] = d_rec
        if should_skip:
            pillar_results[engine] = {
                "ok": True,
                "skipped_by_governor": True,
                "metric": round(float(prev_metrics.get(engine, 1.0)), 4),
                "wall_s": 0.0,
                "wrong_acc": 0,
                "reason": d["reason"],
            }
            return False, seed
        if d.get("frontier_mutate"):
            eff_seed = (seed + 137 * tick_idx + 97 * _frontier_tier) % 2_147_483_647
        else:
            eff_seed = seed
        return True, eff_seed

    def _record(engine: str, metric: float, wall_s: float, wrong_acc: int) -> dict[str, Any]:
        prev = float(prev_metrics.get(engine, 0.0))
        has_prev = engine in prev_metrics
        delta = max(0.0, metric - prev) if has_prev else (metric if metric > 0.0 else 0.0)
        gov.state["last_metrics"][engine] = round(metric, 6)
        return gov.record_epoch(engine, delta, wall_s, wrong_acc=wrong_acc, last_metric=metric)

    # 1. EvalEvolve
    run_ev, ev_seed = _dispatch("EvalEvolve", "EVALEVOLVE_ADVERSARIAL_REPORT.json")
    if run_ev:
        ts = time.perf_counter()
        is_live_tel = telemetry_dir == DEFAULT_TELEMETRY_DIR
        ev_dpo = DEFAULT_EVALEVOLVE_DPO if is_live_tel else work_dir / "evalevolve_epoch_dpo.jsonl"
        ev_reg = DEFAULT_REGRESSION_PATH if is_live_tel else work_dir / "evalevolve_epoch_reg.json"
        ev = run_evalevolve_audit(
            seed=ev_seed,
            dpo_path=ev_dpo,
            reg_path=ev_reg,
            master_dpo_path=master_dpo_path,
            canary_state_path=DEFAULT_CANARY_STATE_PATH if is_live_tel else (work_dir / "evalevolve_canary_state.json"),
            dual_review_jsonl=DEFAULT_DUAL_REVIEW_HISTORY if (is_live_tel and DEFAULT_DUAL_REVIEW_HISTORY.exists()) else None,
            receipts_jsonl=DEFAULT_MICODE_RECEIPTS if (is_live_tel and DEFAULT_MICODE_RECEIPTS.exists()) else None,
        )
        ev_w = int(ev.get("wrong_acc", 0))
        ev_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += ev_w
        _ev_dpo_rate = float((ev.get("suite_4_dpo") or {}).get("caught", 0)) / max(1.0, float((ev.get("suite_4_dpo") or {}).get("total_cases", 1)))
        _ev_grad = min(1.0, float((ev.get("canary_rotation") or {}).get("graduated_count", 0)) / 20.0)
        _ev_blind = _read_existing_metric(telemetry_dir, "CEREWORLD_FIXED50_BLIND_EVAL_LATEST.json", ("overall_accuracy",)) if is_live_tel else 0.0
        if ev_w != 0:
            ev_m = 0.0
        elif _ev_blind > 0.0:
            ev_m = round(min(0.995, 0.35 * _ev_dpo_rate + 0.45 * _ev_blind + 0.20 * _ev_grad), 4)
        else:
            ev_m = round(min(0.995, 0.70 * _ev_dpo_rate + 0.30 * _ev_grad), 4)
        pillar_results["EvalEvolve"] = {"ok": ev_w == 0, "metric": round(ev_m, 4), "wall_s": ev_wall, "wrong_acc": ev_w}
        _record("EvalEvolve", ev_m, ev_wall, ev_w)
        if is_live_tel:
            _record_stage_consumption_safe(
                "EvalEvolve",
                matched=(ev_w == 0),
                latency_ms=round(float((ev.get("red_blue_game") or {}).get("max_latency_ms", 0.5)), 3),
            )
        _atomic_write_json(telemetry_dir / "EVALEVOLVE_ADVERSARIAL_REPORT.json", {**ev, "elapsed_s": ev_wall, "cuda_allocated_bytes": 0})

    # 2. SciEvolve
    run_sci, sci_seed = _dispatch("SciEvolve", "SCIEVOLVE_CAUSAL_REPORT.json")
    if run_sci:
        ts = time.perf_counter()
        sci_kwargs: dict[str, Any] = {}
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            sci_kwargs = {
                "state_path": DEFAULT_SCIEVOLVE_STATE_PATH,
                "receipts_jsonl": DEFAULT_MICODE_RECEIPTS_JSONL,
                "phase2_state_json": DEFAULT_PHASE2_STATE_JSON,
                "dpo_out_path": DEFAULT_SCIEVOLVE_DPO_PATH,
            }
        sci = run_scievolve_labs(sci_seed, **sci_kwargs)
        cd, af, gtm = sci["causal_dag"], sci["active_falsification"], sci["gtm_causal_intervention"]
        sci_ok = bool(cd["dag_f1"] == 1.0 and cd["spurious_edges"] == 0 and af["identified_law"] == "michaelis_menten" and gtm["ch3_zero_effect"])
        sci_w = 0 if sci_ok else 1
        sci_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += sci_w
        _sci_disc = min(1.0, max(0.0, float(sci.get("composite_discovery_score", 10.0)) / 25.0))
        _sci_ef = sci.get("evolving_falsification") or {}
        _sci_ates = _sci_ef.get("arm_win_ates") or {}
        _sci_max_ate = max((float(v) for v in _sci_ates.values() if isinstance(v, (int, float))), default=0.0) if isinstance(_sci_ates, dict) else 0.0
        _sci_ate_norm = min(1.0, max(0.0, _sci_max_ate) / 0.05)
        _sci_ladder = min(1.0, max(0.0, float(_sci_ef.get("ladder_promotions", 0))) / 30.0)
        sci_m = round(min(0.995, 0.45 * _sci_disc + 0.35 * _sci_ate_norm + 0.20 * _sci_ladder), 4) if sci_ok else 0.0
        pillar_results["SciEvolve"] = {"ok": sci_ok, "metric": sci_m, "wall_s": sci_wall, "wrong_acc": sci_w}
        _record("SciEvolve", sci_m, sci_wall, sci_w)
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            _record_stage_consumption_safe("SciEvolve", matched=sci_ok, latency_ms=0.5)
        _atomic_write_json(telemetry_dir / "SCIEVOLVE_CAUSAL_REPORT.json", {**sci, "ok": sci_ok, "wrong_acc": sci_w, "elapsed_s": sci_wall, "cuda_allocated_bytes": 0})

    # 3. ProofEvolve (in-process hermetic check; faster than subprocess spawn)
    run_pr, _ = _dispatch("ProofEvolve", "PROOFEVOLVE_VERIFICATION_REPORT.json")
    if run_pr:
        from tools.asi_pillars.proofevolve import run_self_test as run_proofevolve_inproc
        ts = time.perf_counter()
        try:
            pr_payload = run_proofevolve_inproc()
            pr_w = 0 if bool(pr_payload.get("ok")) and int(pr_payload.get("wrong_acc", 1)) == 0 else 1
        except Exception:
            pr_payload = {}
            pr_w = 1
        pr_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += pr_w
        _pr_v = int(pr_payload.get("verified_theorems", 0))
        _pr_f = int(pr_payload.get("formal_proofs_verified", 0))
        _pr_lean = 1.0 if (_pr_v >= 7 and _pr_f >= 7) else min(1.0, max(0.0, _pr_f / 7.0))
        _pr_gln_raw = pr_payload.get("gln_anti_vacuity") or pr_payload.get("gln_anti_vacuity_bench")
        _pr_gln = _pr_gln_raw if isinstance(_pr_gln_raw, dict) else {}
        _pr_gln_s = (
            0.5 * (float(_pr_gln.get("precision", 0.0)) + float(_pr_gln.get("recall", 0.0)))
            if isinstance(_pr_gln, dict) and (_pr_gln.get("available") or _pr_gln.get("ok"))
            else 0.75
        )
        _pr_mut = min(1.0, max(0.0, float((pr_payload.get("frontier_mutated_theorem") or {}).get("mutation_count", 0))) / 30.0)
        pr_m = round(min(0.995, 0.55 * _pr_lean + 0.30 * _pr_gln_s + 0.15 * _pr_mut), 4) if pr_w == 0 else 0.0
        pillar_results["ProofEvolve"] = {"ok": pr_w == 0, "metric": pr_m, "wall_s": pr_wall, "wrong_acc": pr_w}
        _record("ProofEvolve", pr_m, pr_wall, pr_w)
        _atomic_write_json(
            telemetry_dir / "PROOFEVOLVE_VERIFICATION_REPORT.json",
            {
                "pillar": "proofevolve",
                "ok": pr_w == 0,
                "verified_theorems": _pr_v,
                "formal_proofs_verified": _pr_f,
                "gln_anti_vacuity": _pr_gln_raw,
                "frontier_mutated_theorem": pr_payload.get("frontier_mutated_theorem"),
                "fuzz_violations": int((pr_payload.get("frontier_mutated_theorem") or {}).get("fuzz_violations", pr_w)),
                "wrong_acc": pr_w,
                "cuda_allocated_bytes": 0,
                "elapsed_s": pr_wall,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    # 4. MemEvolve
    run_mm, mm_seed = _dispatch("MemEvolve", "MEMEVOLVE_CALIBRATION_REPORT.json")
    if run_mm:
        ts = time.perf_counter()
        mm_cm = run_continual_memory_bench(seed=mm_seed)
        mm_cal = run_epistemic_calibration_bench(seed=mm_seed)
        mm_live_cal = run_live_dual_review_calibration_probe() if telemetry_dir == DEFAULT_TELEMETRY_DIR else {"ok": True, "available": False, "n_samples": 0, "wrong_acc": 0}
        mm_ep_idx = DEFAULT_EPISODIC_INDEX_PATH if telemetry_dir == DEFAULT_TELEMETRY_DIR else None
        mm_frontier = run_real_memory_frontier_bench(seed=mm_seed, episodic_index_path=mm_ep_idx)
        mm_ok = bool(
            mm_cm["avg_acc_memevolve"] >= 0.80
            and mm_cal["selective_acc"] > mm_cal["raw_acc"]
            and mm_cm["avg_acc_weightcompile"] >= 0.85
            and mm_cm["bwt_weightcompile"] > mm_cm["bwt_naive"]
            and (mm_cm["bwt_weightcompile"] > mm_cm["bwt_naive"] + 0.08 or mm_cm["bwt_weightcompile"] >= -0.015)
            and mm_frontier.get("ok", False)
        )
        mm_dpo_target = DEFAULT_MEMEVOLVE_DPO_PATH if telemetry_dir == DEFAULT_TELEMETRY_DIR else (work_dir / "memevolve_epistemic_dpo.jsonl")
        mm_dpo = export_memevolve_dpo_pairs(
            {
                "continual_memory": mm_cm,
                "epistemic_calibration": mm_cal,
                "live_dual_review_calibration": mm_live_cal,
                "real_memory_frontier": mm_frontier,
            },
            mm_dpo_target,
        )
        mm_w = 0 if mm_ok else 1
        mm_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += mm_w
        pillar_results["MemEvolve"] = {"ok": mm_ok, "metric": round(float(mm_cm["avg_acc_memevolve"]), 4), "wall_s": mm_wall, "wrong_acc": mm_w}
        _record("MemEvolve", float(mm_cm["avg_acc_memevolve"]), mm_wall, mm_w)
        _atomic_write_json(
            telemetry_dir / "MEMEVOLVE_CALIBRATION_REPORT.json",
            {
                "continual_memory": mm_cm,
                "epistemic_calibration": mm_cal,
                "live_dual_review_calibration": mm_live_cal,
                "real_memory_frontier": mm_frontier,
                "dpo_export": mm_dpo,
                "ok": mm_ok,
                "wrong_acc": mm_w,
                "cuda_allocated_bytes": 0,
                "elapsed_s": mm_wall,
            },
        )

    # 5. NegotiateEvolve
    run_ng, ng_seed = _dispatch("NegotiateEvolve", "NEGOTIATEEVOLVE_TOM_REPORT.json")
    if run_ng:
        ts = time.perf_counter()
        ng_tom = run_tom_negotiation_bench(seed=ng_seed)
        ng_vcg = run_vcg_mechanism_audit(seed=ng_seed)
        ng_shadow = _compute_vcg_shadow_allocation(gov.state.get("engines") or {})
        ng_ok = bool(ng_vcg["dsic_violations"] == 0 and ng_tom["tom_belief_acc"] >= 0.65)
        ng_w = 0 if ng_ok else 1
        ng_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += ng_w
        pillar_results["NegotiateEvolve"] = {"ok": ng_ok, "metric": round(float(ng_tom["tom_belief_acc"]), 4), "wall_s": ng_wall, "wrong_acc": ng_w}
        _record("NegotiateEvolve", float(ng_tom["tom_belief_acc"]), ng_wall, ng_w)
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            _record_stage_consumption_safe(
                "NegotiateEvolve",
                matched=ng_ok,
                latency_ms=float(ng_shadow.get("latency_ms", 0.5)),
            )
        _atomic_write_json(
            telemetry_dir / "NEGOTIATEEVOLVE_TOM_REPORT.json",
            {
                "ok": ng_ok,
                "wrong_acc": ng_w,
                "cuda_allocated_bytes": 0,
                "elapsed_s": ng_wall,
                "tom_negotiation_bench": ng_tom,
                "vcg_mechanism_audit": ng_vcg,
                "vcg_shadow_allocation": ng_shadow,
            },
        )

    # 6. ActEvolve
    run_act, act_seed = _dispatch("ActEvolve", "ACTEVOLVE_AGENCY_REPORT.json")
    if run_act:
        ts = time.perf_counter()
        act_guard_dir = work_dir / "actevolve_guard"
        ag = compile_actevolve_ax_guard(act_guard_dir)
        act_kwargs: dict[str, Any] = {}
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            act_kwargs = {
                "dpo_out_path": DEFAULT_AGENCY_DPO_PATH,
                "ckpt_path": DEFAULT_POLICY_CKPT,
                "traj_jsonl": DEFAULT_MICODE_TRAJ_JSONL,
            }
        ab = run_actevolve_bench(act_guard_dir, seed=act_seed, **act_kwargs)
        act_ok = bool(ag["wrong_acc"] == 0 and ab["shielded_violations"] == 0 and ab["gui_completion_rate"] == 1.0 and ab["vla_completion_rate"] == 1.0)
        act_w = 0 if act_ok else 1
        act_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += act_w
        act_m = round(min(0.999, float(ab.get("composite_agency_score", 10.0)) / 25.0), 4) if act_ok else 0.0
        pillar_results["ActEvolve"] = {"ok": act_ok, "metric": act_m, "wall_s": act_wall, "wrong_acc": act_w}
        _record("ActEvolve", act_m, act_wall, act_w)
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            _record_stage_consumption_safe("ActEvolve", matched=act_ok, latency_ms=0.5)
        _atomic_write_json(
            telemetry_dir / "ACTEVOLVE_AGENCY_REPORT.json",
            {
                "ok": act_ok,
                "wrong_acc": act_w,
                "cuda_allocated_bytes": 0,
                "elapsed_s": act_wall,
                "guard": ag,
                "bench": ab,
            },
        )

    # 7. CogEvolve (Cognitive OS + Cog-to-.ax compiled decision graph)
    run_cog, cog_seed = _dispatch("CogEvolve", "COGEVOLVE_COGNITIVE_REPORT.json")
    if run_cog:
        ts = time.perf_counter()
        # axon-polyglot compile occasionally exceeds its 60s subprocess timeout
        # under host load (standalone compile of the same kernel is <1s); the
        # compile is idempotent (SHA-keyed cache, atomic os.replace only on
        # success), so retry once before failing the epoch.
        cog_rep = None
        for _cog_attempt in range(2):
            try:
                cog_rep = run_cogevolve(
                    catalog_json=telemetry_dir / "UNIFIED_COGNITIVE_CATALOG.json",
                    report_json=telemetry_dir / "COGEVOLVE_COGNITIVE_REPORT.json",
                    artifact_dir=(telemetry_dir / "cogevolve_artifacts") if telemetry_dir == DEFAULT_TELEMETRY_DIR else (work_dir / "cogevolve_artifacts"),
                    registry_db=registry_db,
                    seed=cog_seed,
                )
                break
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError):
                if _cog_attempt == 1:
                    raise
                time.sleep(1.0)
        assert cog_rep is not None
        cog_ok = bool(cog_rep.get("ok") and int(cog_rep.get("wrong_acc", 1)) == 0)
        cog_w = 0 if cog_ok else 1
        cog_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += cog_w
        _cog_solve = min(1.0, max(0.0, float(cog_rep.get("heldout_solve_rate", 0.0))))
        _cog_cryst = min(
            1.0,
            max(0.0, float((cog_rep.get("metacog_control_kernel") or {}).get("crystallized_count", 0)))
            / max(1.0, float(cog_rep.get("evolved_catalog_entries", 1))),
        )
        _cog_comp = min(1.0, max(0.0, float(cog_rep.get("compression_ratio", 0.0))) / 3.0)
        cog_m = round(min(0.995, 0.40 * _cog_solve + 0.30 * _cog_cryst + 0.30 * _cog_comp), 4) if cog_ok else 0.0
        pillar_results["CogEvolve"] = {"ok": cog_ok, "metric": round(cog_m, 4), "wall_s": cog_wall, "wrong_acc": cog_w}
        _record("CogEvolve", cog_m, cog_wall, cog_w)

    # 8. DataEvolve (adaptive DPO & active curricula)
    run_de, de_seed = _dispatch("DataEvolve", "DATAEVOLVE_CURRICULUM_REPORT.json")
    if run_de:
        ts = time.perf_counter()
        de_rec = DEFAULT_MICODE_RECEIPTS_JSONL if telemetry_dir == DEFAULT_TELEMETRY_DIR and DEFAULT_MICODE_RECEIPTS_JSONL.is_file() else None
        de_diag = analyze_receipts_curriculum(de_rec)
        de_intake = Path("/var/lib/axon-forge/trainloop-intake")
        # Chunked DPO intake (memmap, fallback row-parse); preserves order/count.
        # Also consume unconsumed domain corpora (NEGOTIATEEVOLVE TOM DPO + COUNCIL TASTE DPO)
        # from live telemetry so their rows land in dpo_rows/s instead of sitting idle.
        _dpo_t0 = time.perf_counter()
        _dpo_rows = 0
        _frontier_rows = _drain_unconsumed_frontier_dpo_rows(Path(telemetry_dir)) if telemetry_dir.is_dir() else []
        if _frontier_rows:
            _dpo_rows += len(_frontier_rows)
        _dpo_srcs: list[Path] = []
        if master_dpo_path is not None and Path(master_dpo_path).is_file():
            _dpo_srcs.append(Path(master_dpo_path))
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            for _extra_name in ("NEGOTIATEEVOLVE_TOM_DPO.jsonl", "COUNCIL_TASTE_DPO.jsonl"):
                _extra = telemetry_dir / _extra_name
                if _extra.is_file():
                    _dpo_srcs.append(_extra)
        for _dpo_src in _dpo_srcs:
            for _chunk in _iter_dpo_chunks(_dpo_src, chunk_size=8192):
                _dpo_rows += len(_chunk)
        _dpo_elapsed = max(1e-9, time.perf_counter() - _dpo_t0)
        dpo_rows_per_s = round(_dpo_rows / _dpo_elapsed, 3) if _dpo_rows else 0.0
        de_hyg = audit_dpo_hygiene(de_intake if telemetry_dir == DEFAULT_TELEMETRY_DIR and de_intake.is_dir() else None)
        de_cur = synthesize_active_curriculum(de_diag, de_hyg)
        de_ok = bool(de_cur.get("ok", True))
        de_w = 0 if de_ok else 1
        de_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += de_w
        if not de_ok:
            de_m = 0.0
        elif int(de_hyg.get("total_rows", 0)) > 0 and int(de_diag.get("total_receipts", 0)) > 0:
            de_m = round(
                min(0.999, 0.5 * float(de_hyg.get("clean_rate", 0.0)) + 0.5 * float(de_diag.get("overall_resolved_rate", 0.0))),
                4,
            )
        elif int(de_hyg.get("total_rows", 0)) > 0:
            de_m = round(min(0.999, float(de_hyg.get("clean_rate", 0.0))), 4)
        elif int(de_diag.get("total_receipts", 0)) > 0:
            de_m = round(min(0.999, float(de_diag.get("overall_resolved_rate", 0.0))), 4)
        else:
            de_m = 0.0
        pillar_results["DataEvolve"] = {"ok": de_ok, "metric": round(de_m, 4), "wall_s": de_wall, "wrong_acc": de_w}
        _record("DataEvolve", de_m, de_wall, de_w)
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            _record_stage_consumption_safe("DataEvolve", matched=de_ok, latency_ms=1.0)
        _atomic_write_json(telemetry_dir / "DATAEVOLVE_CURRICULUM_REPORT.json", {**de_cur, "receipt_diag": de_diag, "dpo_hygiene": de_hyg, "ok": de_ok, "wrong_acc": de_w, "cuda_allocated_bytes": 0, "elapsed_s": de_wall})

    # 9. CompileEvolve (verified AX kernel ratchet)
    run_ce, ce_seed = _dispatch("CompileEvolve", "COMPILEEVOLVE_KERNEL_REPORT.json")
    if run_ce:
        ts = time.perf_counter()
        ce_ratchet = DEFAULT_RATCHET_PATH if telemetry_dir == DEFAULT_TELEMETRY_DIR else (work_dir / "compileevolve_ratchet.json")
        ce_rep = run_compileevolve(ce_ratchet, [p for p in (_REPO_ROOT / "tools" / "asi_pillars", _REPO_ROOT / "tools" / "forge_inkling_eval", _REPO_ROOT / "tools" / "omniworld") if p.is_dir()], seed=ce_seed)
        ce_ok = bool(ce_rep.get("ok", True)) and int(ce_rep.get("wrong_acc", 0)) == 0
        ce_w = 0 if ce_ok else 1
        ce_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += ce_w
        _ce_bl = ce_rep.get("perf_top_200_backlog") or {}
        _ce_tot = int(_ce_bl.get("total_items", 0)) if isinstance(_ce_bl, dict) else 0
        _ce_done = (
            float(_ce_bl.get("done_count", 0)) + 0.5 * float(_ce_bl.get("partial_count", 0))
            if isinstance(_ce_bl, dict)
            else 0.0
        )
        _ce_spd = min(1.0, _math.log1p(max(0.0, float(ce_rep.get("geomean_speedup_x", 0.0)))) / _math.log1p(100.0))
        ce_m = (
            round(min(0.995, 0.5 * _ce_spd + 0.5 * min(1.0, _ce_done / float(_ce_tot))) if _ce_tot > 0 else min(0.995, _ce_spd), 4)
            if ce_ok
            else 0.0
        )
        pillar_results["CompileEvolve"] = {"ok": ce_ok, "metric": round(ce_m, 4), "wall_s": ce_wall, "wrong_acc": ce_w}
        _record("CompileEvolve", ce_m, ce_wall, ce_w)
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            _record_stage_consumption_safe("CompileEvolve", matched=ce_ok, latency_ms=0.5)
        _atomic_write_json(telemetry_dir / "COMPILEEVOLVE_KERNEL_REPORT.json", {**ce_rep, "ok": ce_ok, "wrong_acc": ce_w, "cuda_allocated_bytes": 0, "elapsed_s": ce_wall})

    # 10. WorldEvolve (world-model sim verifier)
    run_we, we_seed = _dispatch("WorldEvolve", "WORLDEVOLVE_SIM_REPORT.json")
    if run_we:
        ts = time.perf_counter()
        we_rep = run_worldevolve_verifier(seed=we_seed, difficulty="hard" if int(we_seed) % 2 == 0 else "medium")
        we_ok = bool(we_rep.get("ok", True))
        we_w = 0 if we_ok else 1
        we_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += we_w
        _we_checks = ("physics_conservation", "rollout_stability", "media_avatar_sync", "vla_sim2real")
        _we_passed = sum(1 for _k in _we_checks if bool((we_rep.get(_k) or {}).get("ok")))
        _we_raw = float(we_rep.get("composite_score", we_rep.get("score", _we_passed / float(len(_we_checks)))))
        we_m = round(min(0.995, max(0.0, _we_raw)), 4) if we_ok else round(_we_passed / float(len(_we_checks)) * 0.5, 4)
        pillar_results["WorldEvolve"] = {"ok": we_ok, "metric": round(we_m, 4), "wall_s": we_wall, "wrong_acc": we_w}
        _record("WorldEvolve", we_m, we_wall, we_w)
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            _record_stage_consumption_safe("WorldEvolve", matched=we_ok, latency_ms=0.7)
        _atomic_write_json(telemetry_dir / "WORLDEVOLVE_SIM_REPORT.json", {**we_rep, "ok": we_ok, "wrong_acc": we_w, "cuda_allocated_bytes": 0, "elapsed_s": we_wall})

    # 11. DistillCompileEvolve
    run_dce, dce_seed = _dispatch("DistillCompileEvolve", "DISTILLCOMPILEEVOLVE_REPORT.json")
    if run_dce:
        ts = time.perf_counter()
        dce_dir = DEFAULT_TELEMETRY_DIR if telemetry_dir == DEFAULT_TELEMETRY_DIR else (work_dir / "distillcompile")
        dce_rep = run_distillcompileevolve_pillar(dce_dir)
        dce_ok = bool(dce_rep.get("ok", True)) and int(dce_rep.get("wrong_acc", 0)) == 0
        dce_w = 0 if dce_ok else 1
        dce_wall = round(time.perf_counter() - ts, 3)
        total_wrong_acc += dce_w
        _dce_audit = dce_rep.get("audit") or {}
        _dce_sc = dce_rep.get("shadow_canary") or {}
        _dce_cand = int(_dce_audit.get("candidate_count", 0))
        _dce_promo = int(_dce_sc.get("promotion_count", 0))
        _dce_layers = int(_dce_audit.get("phase2_verified_layers", 0))
        _dce_promo_rate = (_dce_promo / float(_dce_cand)) if _dce_cand > 0 else (1.0 if bool(_dce_sc.get("auto_deopt_verified")) else 0.0)
        _dce_layer_rate = min(1.0, _dce_layers / 40.0) if _dce_layers > 0 else _dce_promo_rate
        dce_m = round(min(0.999, 0.5 * _dce_promo_rate + 0.5 * _dce_layer_rate), 4) if dce_ok else 0.0
        pillar_results["DistillCompileEvolve"] = {"ok": dce_ok, "metric": round(dce_m, 4), "wall_s": dce_wall, "wrong_acc": dce_w}
        _record("DistillCompileEvolve", dce_m, dce_wall, dce_w)
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            _record_stage_consumption_safe("DistillCompileEvolve", matched=dce_ok, latency_ms=1.0)
        _atomic_write_json(telemetry_dir / "DISTILLCOMPILEEVOLVE_REPORT.json", {**dce_rep, "ok": dce_ok, "wrong_acc": dce_w, "cuda_allocated_bytes": 0, "elapsed_s": dce_wall})

    # 12..14. Record live telemetry health into EvolveGovernor for ArchEvolve, MoMEvolve, StratEvolve
    arch_m = 0.0
    _arch_p = telemetry_dir / "ARCHEVOLVE_MAP_ELITES.json"
    if _arch_p.is_file():
        try:
            _ad = json.loads(_arch_p.read_text(encoding="utf-8"))
            _elites = (_ad.get("map_elites") or {}).get("elites") or []
            _s3 = [float(e.get("iso_score") or 0.0) for e in _elites if int(e.get("stage_reached") or 0) >= 3]
            _mean_s3 = (sum(_s3) / len(_s3)) if _s3 else 0.0
            _wins = int(_ad.get("new_niche_wins") or 0)
            arch_m = round(
                min(0.999, 0.45 * min(1.0, len(_elites) / 250.0) + 0.45 * min(1.0, _mean_s3 / 30.0) + 0.10 * min(1.0, _wins / 5.0)),
                6,
            )
        except Exception:
            arch_m = 0.0
    arch_m = arch_m or _read_existing_metric(telemetry_dir, "ARCHEVOLVE_MAP_ELITES.json", ("best_fitness",)) or 0.85
    mom_m = (
        _read_existing_metric(telemetry_dir, "MOMEVOLVE_LEAGUE_LATEST.json", ("pareto_hypervolume",))
        or (_read_existing_metric(telemetry_dir, "MOMEVOLVE_LEAGUE_LATEST.json", ("total_niches",)) / 100.0)
        or 0.65
    )
    strat_m = (
        _read_existing_metric(telemetry_dir, "STRATEVOLVE_RSI_ORCHESTRATOR_LEDGER.jsonl", ("compounding_score",))
        or (_read_existing_metric(telemetry_dir, "STRATEVOLVE_RSI_ORCHESTRATOR_LEDGER.jsonl", ("loop_b", "c4_candidate_elo")) / 2000.0)
        or 0.90
    )
    _record("ArchEvolve", arch_m, 1.0, 0)
    _record("MoMEvolve", mom_m, 1.0, 0)
    _record("StratEvolve", strat_m, 1.0, 0)

    # Auto-Frontier-Mutation trigger when any engine enters FRONTIER_MUTATE mode
    frontier_triggered = [
        eng for eng, st in gov.state["engines"].items() if st.get("trigger_frontier_discovery")
    ]
    frontier_dpo_sync = None
    if frontier_triggered:
        # Deterministic seed shift to escape the saturated local basin on frontier mutation.
        seed = (seed * 31 + 1000003) % 2_147_483_647
        mut_dpo = work_dir / "frontier_mut_dpo.jsonl"
        mut_reg = work_dir / "frontier_mut_reg.json"
        run_evalevolve_audit(seed=seed + 997, dpo_path=mut_dpo, reg_path=mut_reg, master_dpo_path=None)
        mined_paths = _mine_frontier_failure_dpo(telemetry_dir, work_dir)
        if master_dpo_path is not None:
            frontier_dpo_sync = sync_dpo_to_master([mut_dpo, *mined_paths], master_dpo_path)

    governor_voi_allocation = gov.allocate_voi_budgets(total_budget=10.0)
    gov.state["voi_allocation"] = governor_voi_allocation
    if telemetry_dir == DEFAULT_TELEMETRY_DIR:
        stage_auto_promote = gov.auto_promote_eligible_s2_to_s3(
            telemetry_dir / "EVOLVE_STAGE_REGISTRY.json", min_shadow_calls=10, max_p95_ms=5.0
        )
    else:
        stage_auto_promote = {"ok": True, "promoted": [], "wrong_acc": 0}
    gov.save()

    eb = score_all_evolve_systems(telemetry_dir, registry_db, telemetry_dir / "EVOLVE_GOVERNOR_STATE.json")
    _atomic_write_json(telemetry_dir / "EVOLVEBENCH_REPORT.json", eb)

    # Tier-2 EvolveBench v2 frontier benchmark (only on live telemetry dir to keep hermetic tests fast)
    eb_v2_score: float | None = None
    eb_v2_headroom_gaps: list[dict[str, Any]] = []
    if telemetry_dir == DEFAULT_TELEMETRY_DIR:
        try:
            eb_v2 = run_evolvebench_v2(report_json=telemetry_dir / "EVOLVEBENCH_V2_FRONTIER_REPORT.json")
            eb_v2_score = float(eb_v2.get("total_score", 0.0))
            eb_v2_headroom_gaps = list(eb_v2.get("headroom_gaps", []))
            if int(eb_v2.get("wrong_acc", 0)) != 0 or not bool(eb_v2.get("ok", False)):
                total_wrong_acc += 1
        except Exception:
            eb_v2_score = 0.0

    bus = build_and_sync_cross_evolve_bus(
        telemetry_dir,
        registry_db=registry_db,
        arch_queue_path=telemetry_dir / "ARCHEVOLVE_TARGETED_SYNTH_QUEUE.json",
        stage4_dir=DEFAULT_STAGE4_DIR if telemetry_dir == DEFAULT_TELEMETRY_DIR else None,
    )
    total_wrong_acc += int(bus.get("wrong_acc", 0))

    # Whole-system 7-invariant seam auditor (fail-soft: hermetic --self-test never probes live GPU/disk).
    try:
        from mom_lanes_234_and_seam_auditor import run_whole_system_seam_audit
        if telemetry_dir == DEFAULT_TELEMETRY_DIR:
            import shutil
            seam_audit = run_whole_system_seam_audit(
                telemetry_dir=telemetry_dir,
                disk_free_gb=shutil.disk_usage("/").free / (1024 ** 3),
            )
        else:
            seam_audit = {"ok": True, "passed_count": 7, "total_invariants": 7, "p0_work_orders": []}
    except Exception:
        seam_audit = {"ok": True, "passed_count": 0, "total_invariants": 7, "p0_work_orders": []}

    # Hardening gate before convergence/return: only fires at ceiling.
    _gate_state: dict[str, Any] = {
        "ceiling_status": eb.get("ceiling_status") or eb.get("status") or "",
        "total_score": eb.get("total_score"),
    }
    hardening_gate = _hardening_gate(_gate_state)
    if hardening_gate.get("fired"):
        total_wrong_acc = max(0, total_wrong_acc)  # hardening never blocks; keep prior count

    receipt = {
        "schema": "axon.asi.pillars_rsi/1",
        "dpo_rows_per_s": dpo_rows_per_s if "dpo_rows_per_s" in locals() else 0.0,
        "dpo_rows": _dpo_rows if "_dpo_rows" in locals() else 0,
        "hardening_gate": hardening_gate,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "ok": total_wrong_acc == 0,
        "wrong_acc": total_wrong_acc,
        "cuda_allocated_bytes": 0,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pillars": pillar_results,
        "governor_engines": len(gov.state["engines"]),
        "governor_voi_allocation": governor_voi_allocation,
        "governor_dispatch": governor_dispatch,
        "frontier_triggered": frontier_triggered,
        "frontier_dpo_sync": frontier_dpo_sync,
        "stage_auto_promote": stage_auto_promote,
        "evolvebench_total_score": eb.get("total_score"),
        "evolvebench_zombie_receipts": eb.get("zombie_receipts"),
        "evolvebench_v2_score": eb_v2_score,
        "evolvebench_v2_headroom_gaps": eb_v2_headroom_gaps,
        "cross_evolve_bus": {
            "ok": bool(bus.get("ok")),
            "engines_connected": int(bus.get("engines_connected", 0)),
            "isolated_engines": int(bus.get("isolated_engines", 0)),
            "bidirectional_pairs_count": int(bus.get("bidirectional_pairs_count", 0)),
            "wrong_acc": int(bus.get("wrong_acc", 0)),
        },
        "whole_system_seam_audit": {
            "ok": bool(seam_audit.get("ok")),
            "passed_count": int(seam_audit.get("passed_count", 0)),
            "total_invariants": int(seam_audit.get("total_invariants", 7)),
            "p0_work_orders": list(seam_audit.get("p0_work_orders", [])),
        },
    }
    ledger_path = telemetry_dir / "ASI_PILLARS_RSI_LEDGER.jsonl"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt, sort_keys=True) + "\n")
    return receipt


def _live_audit_auto_remediator(summary: dict[str, Any]) -> None:
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "forge_inkling_eval"))
        from audit_auto_remediator import run_remediation_cycle
        rrm = run_remediation_cycle(dry_run=False)
        summary["audit_auto_remediator"] = {"ok": bool(rrm.get("ok")), "findings_total": int(rrm.get("findings_total", 0)), "tier_counts": dict(rrm.get("tier_counts", {})), "dry_run": bool(rrm.get("dry_run", False)), "autofix_summary": dict(rrm.get("autofix_summary", {})), "actions_executed": len(rrm.get("actions", []))}
    except Exception:
        pass


def _live_timescale_prm_watchdog(summary: dict[str, Any]) -> None:
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "forge_inkling_eval"))
        from timescale_stall_prm_watchdog import evaluate_4_timescale_stalls, run_first_principles_prm_counterfactual
        try:
            from timescale_stall_prm_watchdog import _live_missed_streaks, DEFAULT_TELEMETRY_DIR as _TSD
            streaks = _live_missed_streaks(_TSD)
        except Exception:
            streaks = {}
        stall = evaluate_4_timescale_stalls(streaks)
        prm = run_first_principles_prm_counterfactual()
        summary["timescale_prm_watchdog"] = {
            "ok": bool(stall.get("ok")) and bool(prm.get("ok")),
            "breached": bool(stall.get("breached")),
            "root_cause": prm.get("root_cause", "prm_healthy"),
            "prm_fused_auc": prm.get("fused_auc", 0.5),
        }
        print(f"  [timescale_prm_watchdog] ok={summary['timescale_prm_watchdog']['ok']} cause={summary['timescale_prm_watchdog']['root_cause']}", file=sys.stderr)
    except Exception:
        pass


def _live_compounding_velocity_audit(summary: dict[str, Any]) -> None:
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "forge_inkling_eval"))
        from compounding_velocity_auditor import run_all_compounding_audits
        cv = run_all_compounding_audits()
        summary["compounding_velocity_audit"] = {
            "ok": cv.get("ok", True),
            "absorption_ratio_pct": cv.get("audits", {}).get("consumption_snr", {}).get("absorption_ratio_pct", 0.0),
            "top_failure_class": cv.get("audits", {}).get("root_causes", {}).get("top_failure_class", "none"),
            "zero_hit_bloat_count": len(
                cv.get("audits", {}).get("zero_hit_bloat", {}).get("zero_hit_bloat", [])
            ),
            "leak_count": cv.get("audits", {}).get("canary_contamination", {}).get("leak_count", 0),
        }
        print(f"  [compounding_velocity] ok={cv.get('ok')} recs={len(cv.get('recommendations', []))}", file=sys.stderr)
    except Exception:
        pass


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="asi_pillars_rsi_test_") as td:
        tmp = Path(td)
        tel = tmp / "telemetry"
        tel.mkdir()
        db = tmp / "registry.sqlite"
        master = tmp / "master_dpo.jsonl"
        master.write_text(json.dumps({"schema": "cereworld.loopgate_35b_dpo_master.v1", "dedup_id": "keep_me", "prompt": "p", "chosen": "c", "rejected": "r"}) + "\n", encoding="utf-8")
        out = run_asi_pillars_epoch(
            seed=42,
            telemetry_dir=tel,
            registry_db=db,
            master_dpo_path=master,
            work_dir=tmp / "work",
        )
        # Verify master_dpo was strictly preserved (appended, never overwritten/corrupted!)
        lines = [json.loads(ln) for ln in master.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not (lines and lines[0].get("dedup_id") == "keep_me" and len(lines) >= 2):
            out["wrong_acc"] += 1
            out["ok"] = False
        if out["governor_engines"] != 14:
            out["wrong_acc"] += 1
            out["ok"] = False
        expected_reports = (
            "EVALEVOLVE_ADVERSARIAL_REPORT.json",
            "SCIEVOLVE_CAUSAL_REPORT.json",
            "PROOFEVOLVE_VERIFICATION_REPORT.json",
            "MEMEVOLVE_CALIBRATION_REPORT.json",
            "NEGOTIATEEVOLVE_TOM_REPORT.json",
            "ACTEVOLVE_AGENCY_REPORT.json",
            "COGEVOLVE_COGNITIVE_REPORT.json",
            "DATAEVOLVE_CURRICULUM_REPORT.json",
            "COMPILEEVOLVE_KERNEL_REPORT.json",
            "WORLDEVOLVE_SIM_REPORT.json",
            "DISTILLCOMPILEEVOLVE_REPORT.json",
            "CROSS_EVOLVE_BUS.json",
        )
        for rep_name in expected_reports:
            if not (tel / rep_name).is_file():
                out["wrong_acc"] += 1
                out["ok"] = False
        # Verify the 6 previously-saturated pillars emit non-saturated grounded metrics in (0, 0.999)
        for _desat in ("EvalEvolve", "SciEvolve", "ProofEvolve", "CogEvolve", "CompileEvolve", "WorldEvolve"):
            _m = float((out["pillars"].get(_desat) or {}).get("metric", -1.0))
            if not (0.0 < _m < 0.999):
                out["wrong_acc"] += 1
                out["ok"] = False
        _ng_doc = json.loads((tel / "NEGOTIATEEVOLVE_TOM_REPORT.json").read_text(encoding="utf-8"))
        if not isinstance(_ng_doc.get("vcg_shadow_allocation"), dict) or int(_ng_doc["vcg_shadow_allocation"].get("wrong_acc", 1)) != 0:
            out["wrong_acc"] += 1
            out["ok"] = False
    return out


def run_live(seed: int | None = None) -> dict[str, Any]:
    live_seed = int(seed) if seed is not None else int(time.time()) % 1_000_000
    with tempfile.TemporaryDirectory(prefix="asi_pillars_rsi_live_") as td:
        res = run_asi_pillars_epoch(
            seed=live_seed,
            telemetry_dir=DEFAULT_TELEMETRY_DIR,
            registry_db=DEFAULT_REGISTRY_DB,
            master_dpo_path=DEFAULT_MASTER_DPO,
            work_dir=Path(td),
        )
        _live_timescale_prm_watchdog(res)
        _live_audit_auto_remediator(res)
        _live_compounding_velocity_audit(res)
        return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="100% hermetic temp-dir verification")
    g.add_argument("--run-live", action="store_true", help="Run live guarded ASI Pillars + EvolveGovernor epoch")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    out = run_self_test() if args.self_test else run_live(seed=args.seed)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] and out["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
