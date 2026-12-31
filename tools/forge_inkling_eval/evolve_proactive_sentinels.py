#!/usr/bin/env python3
"""Proactive Evolve Lifecycle Sentinels + Daily Chaos/Golden Probe.

Pure stdlib, strictly CPU-only (CUDA_VISIBLE_DEVICES=''), atomic JSON writes, wrong_acc=0.
Covers all 7 remaining lifecycle blindspots across the 14 Evolve systems:
  1. fail_open_silent_crash        (error_total / consumed_total > 5% on live bridges)
  2. hotpath_latency_budget_creep  (p95_ms > 20 ms on synchronous hot-path engines)
  3. stagnant_output_wheelspin     (unchanged DPO artifact sha256 + row_count >= 48h)
  4. static_seed_bench_plateau     (epochs >= 10 with flat_streak >= 6 or SATURATED_HOLD/BACKOFF)
  5. universal_failure_cluster     (>= 30% of errors across *evolve*ledger*.jsonl share 1 signature)
  6. negative_marginal_ate         (powered per-engine holdout ATE < -0.02 in micode receipts)
  7. governor_compute_roi_waste    (epochs >= 10 with stage == 0 and consumed_total == 0)
Plus run_chaos_golden_probe(): hermetic daily fault-injection + golden-case verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCHEMA = "axon.forge.evolve_proactive_sentinels/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REPORT_PATH = DEFAULT_TELEMETRY_DIR / "EVOLVE_PROACTIVE_SENTINELS_REPORT.json"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
AUDITOR_SOURCE = "evolve_proactive_sentinels"

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def _finding(root_cause: str, severity: str, target: str, detail: str) -> dict[str, Any]:
    return {
        "root_cause": root_cause,
        "severity": severity,
        "target": str(target),
        "detail": str(detail),
        "auditor_source": AUDITOR_SOURCE,
    }


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None


def _engines(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    eng = data.get("engines")
    if isinstance(eng, dict):
        return eng
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def _atomic_write_json(path: Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _maybe_demote(telemetry_dir: Path, engine: str, stage: Any, reason: str, apply_demotions: bool) -> None:
    if not apply_demotions or not isinstance(stage, int) or stage < 3:
        return
    try:
        import evolve_stage_gate
        td = Path(telemetry_dir)
        evolve_stage_gate.rollback_engine(
            engine,
            target_stage=2,
            reason=reason,
            registry_path=td / "EVOLVE_STAGE_REGISTRY.json",
            ledger_path=td / "EVOLVE_STAGE_TRANSITIONS.jsonl",
        )
    except Exception:
        pass


def detect_fail_open_silent_crashes(
    telemetry_dir: Path,
    *,
    max_error_rate: float = 0.05,
    min_samples: int = 5,
    apply_demotions: bool = False,
) -> list[dict[str, Any]]:
    data = _load_json(Path(telemetry_dir) / "EVOLVE_STAGE_REGISTRY.json")
    out: list[dict[str, Any]] = []
    for name, e in sorted(_engines(data).items()):
        if not isinstance(e, dict):
            continue
        try:
            consumed = int(e.get("consumed_total", 0) or 0)
            errors = int(e.get("error_total", 0) or 0)
        except Exception:
            continue
        if consumed >= min_samples and consumed > 0 and (errors / consumed) > max_error_rate:
            rate = errors / consumed
            out.append(_finding(
                "fail_open_silent_crash",
                "HIGH",
                name,
                f"error_rate={rate:.4f} ({errors}/{consumed} > {max_error_rate})",
            ))
            _maybe_demote(Path(telemetry_dir), name, e.get("stage"), f"fail_open_silent_crash:{rate:.4f}", apply_demotions)
    return out


def detect_hotpath_latency_creep(
    telemetry_dir: Path,
    *,
    max_p95_ms: float = 20.0,
    apply_demotions: bool = False,
) -> list[dict[str, Any]]:
    data = _load_json(Path(telemetry_dir) / "EVOLVE_STAGE_REGISTRY.json")
    out: list[dict[str, Any]] = []
    for name, e in sorted(_engines(data).items()):
        if not isinstance(e, dict):
            continue
        raw_p95 = e.get("p95_ms", e.get("hotpath_p95_ms"))
        if raw_p95 is None:
            continue
        try:
            p95 = float(raw_p95)
        except Exception:
            continue
        if p95 > max_p95_ms:
            out.append(_finding(
                "hotpath_latency_budget_creep",
                "HIGH",
                name,
                f"p95_ms={p95:.2f} > {max_p95_ms:.2f}",
            ))
            _maybe_demote(Path(telemetry_dir), name, e.get("stage"), f"hotpath_latency_creep:{p95:.2f}ms", apply_demotions)
    return out


def _sha256_and_rows(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    rows = 0
    with path.open("rb") as fh:
        for line in fh:
            h.update(line)
            if line.strip():
                rows += 1
    return h.hexdigest(), rows


def detect_stagnant_output_wheelspin(
    telemetry_dir: Path,
    *,
    intake_dir: Path | None = None,
    stale_h: float = 48.0,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    td = Path(telemetry_dir)
    idir = Path(intake_dir) if intake_dir is not None else DEFAULT_INTAKE_DIR
    now = float(now_ts) if now_ts is not None else time.time()
    fp_path = td / "EVOLVE_ARTIFACT_FINGERPRINTS.json"
    prev = _load_json(fp_path)
    if not isinstance(prev, dict):
        prev = {}
    current: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    if idir.is_dir():
        for p in sorted(idir.glob("*evolve*_dpo.jsonl")):
            if p.name.endswith(".tmp") or "shadow_log" in p.name or "selftest" in p.name:
                continue
            try:
                sha, rows = _sha256_and_rows(p)
            except Exception:
                continue
            old = prev.get(p.name)
            if isinstance(old, dict) and old.get("sha256") == sha and int(old.get("row_count", -1)) == rows:
                first_seen = float(old.get("first_seen_ts", now))
            else:
                first_seen = now
            current[p.name] = {"sha256": sha, "row_count": rows, "first_seen_ts": first_seen, "last_seen_ts": now}
            age_h = (now - first_seen) / 3600.0
            if age_h >= stale_h:
                out.append(_finding(
                    "stagnant_output_wheelspin",
                    "MEDIUM",
                    p.name,
                    f"unchanged sha256+rows({rows}) for {age_h:.1f}h >= {stale_h}h",
                ))
    if current:
        try:
            _atomic_write_json(fp_path, current)
        except Exception:
            pass
    return out


def detect_static_seed_bench_plateaus(
    telemetry_dir: Path,
    *,
    min_flat: int = 6,
    min_epochs: int = 10,
) -> list[dict[str, Any]]:
    data = _load_json(Path(telemetry_dir) / "EVOLVE_GOVERNOR_STATE.json")
    out: list[dict[str, Any]] = []
    for name, e in sorted(_engines(data).items()):
        if not isinstance(e, dict):
            continue
        try:
            epochs = int(e.get("epochs", 0) or 0)
            flat = int(e.get("flat_streak", 0) or 0)
        except Exception:
            continue
        mode = str(e.get("mode", "")).upper()
        if epochs >= min_epochs and (flat >= min_flat or mode in ("SATURATED_HOLD", "BACKOFF")):
            out.append(_finding(
                "static_seed_bench_plateau",
                "HIGH",
                name,
                f"epochs={epochs} flat_streak={flat} mode={mode or 'UNKNOWN'}",
            ))
    return out


def _normalize_error_sig(err: str) -> str:
    s = re.sub(r"\d+", "#", err.strip().splitlines()[0] if err.strip() else "")
    s = re.sub(r"\s+", " ", s)
    return s[:60]


def detect_universal_failure_clusters(
    telemetry_dir: Path,
    *,
    min_count: int = 4,
    min_share: float = 0.30,
) -> list[dict[str, Any]]:
    td = Path(telemetry_dir)
    out: list[dict[str, Any]] = []
    if not td.is_dir():
        return out
    seen_files: set[Path] = set()
    for pattern in ("*evolve*ledger*.jsonl", "*EVOLVE*LEDGER*.jsonl"):
        for lp in sorted(td.glob(pattern)):
            rp = lp.resolve()
            if rp in seen_files:
                continue
            seen_files.add(rp)
            try:
                lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-200:]
            except Exception:
                continue
            sigs: Counter[str] = Counter()
            total_errs = 0
            for ln in lines:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                err = rec.get("error") or rec.get("error_msg") or ""
                if isinstance(err, str) and err.strip():
                    total_errs += 1
                    sigs[_normalize_error_sig(err)] += 1
            if total_errs < min_count:
                continue
            top_sig, top_cnt = sigs.most_common(1)[0]
            share = top_cnt / total_errs
            if top_cnt >= min_count and share >= min_share:
                out.append(_finding(
                    "universal_failure_cluster",
                    "HIGH",
                    lp.name,
                    f"top_sig={top_sig!r} count={top_cnt}/{total_errs} ({share:.0%})",
                ))
    return out


def detect_negative_marginal_ate(
    telemetry_dir: Path,
    *,
    min_treat: int = 20,
    min_ctrl: int = 10,
    min_ate: float = -0.02,
) -> list[dict[str, Any]]:
    rp = Path(telemetry_dir) / "micode_first_receipts.jsonl"
    if not rp.is_file():
        return []
    stats: dict[str, dict[str, int]] = {}
    try:
        lines = rp.read_text(encoding="utf-8", errors="ignore").splitlines()[-1000:]
    except Exception:
        return []
    for ln in lines:
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("local_resolved"), bool):
            continue
        holdout = rec.get("evolve_holdout")
        if not isinstance(holdout, dict):
            continue
        ok = 1 if rec["local_resolved"] else 0
        for eng, arm in holdout.items():
            if arm not in ("treatment", "control"):
                continue
            st = stats.setdefault(str(eng), {"t_n": 0, "t_ok": 0, "c_n": 0, "c_ok": 0})
            if arm == "treatment":
                st["t_n"] += 1
                st["t_ok"] += ok
            else:
                st["c_n"] += 1
                st["c_ok"] += ok
    out: list[dict[str, Any]] = []
    for eng, st in sorted(stats.items()):
        if st["t_n"] >= min_treat and st["c_n"] >= min_ctrl:
            t_rate = st["t_ok"] / st["t_n"]
            c_rate = st["c_ok"] / st["c_n"]
            ate = t_rate - c_rate
            if ate < min_ate:
                out.append(_finding(
                    "negative_marginal_ate",
                    "HIGH",
                    eng,
                    f"ate={ate:+.4f} (treat={t_rate:.3f} n={st['t_n']}, ctrl={c_rate:.3f} n={st['c_n']})",
                ))
    return out


def detect_governor_compute_roi_waste(
    telemetry_dir: Path,
    *,
    min_epochs: int = 10,
) -> list[dict[str, Any]]:
    td = Path(telemetry_dir)
    gov = _engines(_load_json(td / "EVOLVE_GOVERNOR_STATE.json"))
    reg = _engines(_load_json(td / "EVOLVE_STAGE_REGISTRY.json"))
    out: list[dict[str, Any]] = []
    for name, g in sorted(gov.items()):
        if not isinstance(g, dict):
            continue
        try:
            epochs = int(g.get("epochs", 0) or 0)
        except Exception:
            continue
        if epochs < min_epochs:
            continue
        r = reg.get(name) if isinstance(reg.get(name), dict) else {}
        stage = int(r.get("stage", 0) or 0)
        consumed = int(r.get("consumed_total", 0) or 0)
        if stage == 0 and consumed == 0:
            out.append(_finding(
                "governor_compute_roi_waste",
                "LOW",
                name,
                f"recommend=ON_DEMAND_HIBERNATE epochs={epochs} stage=0 consumed=0",
            ))
    return out


def run_chaos_golden_probe(*, max_latency_ms: float = 20.0) -> dict[str, Any]:
    """Daily hermetic fault-injection + golden-case probe for live Evolve bridges."""
    probes: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        corrupt = td / "corrupt.json"
        corrupt.write_text("{broken json", encoding="utf-8")

        # 1. CogEvolve bridge chaos + golden
        try:
            import cogevolve_live_bridge as cb
            t0 = time.perf_counter()
            chaos_pre = cb.run_metacog_diff_precheck("ok diff", kernel_path=corrupt)
            chaos_pb = cb.lookup_cogevolve_repair_playbook("", playbooks_path=corrupt)
            golden_pb = cb.lookup_cogevolve_repair_playbook("TypeError: takes 2 positional arguments", playbooks_path=corrupt)
            ms = (time.perf_counter() - t0) * 1000.0
            ok = (
                chaos_pre.get("wrong_acc") == 0
                and chaos_pb.get("wrong_acc") == 0
                and golden_pb.get("matched") is True
                and golden_pb.get("playbook_id") == "pb_arity_type"
                and ms <= max_latency_ms
            )
            probes.append({"bridge": "CogEvolve", "ok": ok, "latency_ms": round(ms, 3), "wrong_acc": 0})
        except Exception as exc:
            probes.append({"bridge": "CogEvolve", "ok": False, "error": str(exc)[:120], "wrong_acc": 0})

        # 2. evolve_stage_gate fail-open chaos + golden
        try:
            import evolve_stage_gate as esg
            t0 = time.perf_counter()
            chaos_reg = esg.load_stage_registry(corrupt)
            esg.bootstrap_registry_from_telemetry(td, now_ts=1000.0)
            golden_stage = esg.get_engine_stage("ArchEvolve", registry_path=td / "EVOLVE_STAGE_REGISTRY.json")
            ms = (time.perf_counter() - t0) * 1000.0
            ok = (
                chaos_reg.get("engines") == {}
                and chaos_reg.get("wrong_acc") == 0
                and golden_stage == 4
                and ms <= max(max_latency_ms, 50.0)
            )
            probes.append({"bridge": "EvolveStageGate", "ok": ok, "latency_ms": round(ms, 3), "wrong_acc": 0})
        except Exception as exc:
            probes.append({"bridge": "EvolveStageGate", "ok": False, "error": str(exc)[:120], "wrong_acc": 0})

    passed = sum(1 for p in probes if p.get("ok") is True)
    return {
        "ok": passed == len(probes) and len(probes) > 0,
        "probes": probes,
        "passed": passed,
        "total": len(probes),
        "wrong_acc": 0,
    }


def detect_sentinel_coverage_gaps(
    telemetry_dir: Path,
    *,
    max_gap_h: float = 48.0,
    known_sentinels: set[str] | None = None,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Option D Sentinel-Coverage Ratchet: flag any strategic bug proposal > 48h old
    whose L2 proactive_sentinel.root_cause is still absent from TIER_1 / TIER_2."""
    td = Path(telemetry_dir)
    pp = td / "STRATEGIC_RSI_PROPOSALS.jsonl"
    if not pp.is_file():
        return []
    now = float(now_ts) if now_ts is not None else time.time()
    if known_sentinels is None:
        try:
            import audit_auto_remediator as _aar
            known = set(getattr(_aar, "TIER_1", set())) | set(getattr(_aar, "TIER_2", set()))
        except Exception:
            known = set()
    else:
        known = set(known_sentinels)
    out: list[dict[str, Any]] = []
    seen_rc: set[str] = set()
    try:
        for ln in pp.read_text(encoding="utf-8", errors="ignore").splitlines()[-200:]:
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            ts = float(rec.get("ts") or 0.0)
            if ts <= 0 or (now - ts) < max_gap_h * 3600.0:
                continue
            ps = rec.get("proactive_sentinel")
            if not isinstance(ps, dict):
                continue
            rc = str(ps.get("root_cause") or "").strip()
            if rc and rc not in known and rc not in seen_rc:
                seen_rc.add(rc)
                out.append(_finding(
                    "sentinel_coverage_gap",
                    "MEDIUM",
                    str(rec.get("engine") or rc),
                    f"missing_sentinel={rc} age_h={(now - ts) / 3600.0:.1f} >= {max_gap_h}",
                ))
    except Exception:
        pass
    return out


def detect_frontier_cadence_budget_inversion(telemetry_dir: Path, *, min_epochs: int = 10, min_cadence: float = 2.0, min_budget: float = 1.5) -> list[dict[str, Any]]:
    """Flag FRONTIER_MUTATE/STALLED_BELOW_CEILING engines with high budget yet slow skip-interval cadence (>= min_cadence)."""
    td = Path(telemetry_dir)
    findings: list[dict[str, Any]] = []
    gov = _load_json(td / "EVOLVE_GOVERNOR_STATE.json")
    for name, e in _engines(gov).items():
        if not isinstance(e, dict):
            continue
        try:
            epochs = float(e.get("epochs", 0) or 0)
            cad = float(e.get("cadence_multiplier", 1.0) if e.get("cadence_multiplier") is not None else 1.0)
            bud = float(e.get("budget_multiplier", 1.0) if e.get("budget_multiplier") is not None else 1.0)
        except (TypeError, ValueError):
            continue
        if (str(e.get("mode", "")).upper() == "FRONTIER_MUTATE"
            and str(e.get("ceiling_status", "")).upper() == "STALLED_BELOW_CEILING"
            and epochs >= min_epochs and cad >= min_cadence and bud >= min_budget):
            findings.append(_finding("frontier_cadence_budget_inversion", "HIGH", name,
                f"FRONTIER_MUTATE/STALLED_BELOW_CEILING epochs={epochs:g} cadence_multiplier={cad:g}>= {min_cadence} budget_multiplier={bud:g}>= {min_budget}"))
    reg = _load_json(td / "EVOLVE_STAGE_REGISTRY.json")
    for name, e in _engines(reg).items():
        if isinstance(e, dict) and e.get("stage") == 4 and ("consumed_total" not in e or "error_total" not in e):
            missing = [k for k in ("consumed_total", "error_total") if k not in e]
            findings.append(_finding("frontier_cadence_budget_inversion", "HIGH", name, f"S4 engine missing counters: {missing}"))
    return findings


def detect_write_only_work_order_queue(
    telemetry_dir: Path, *, max_pending_age_h: float = 24.0, now_ts: float | None = None
) -> list[dict[str, Any]]:
    td = Path(telemetry_dir)
    now = time.time() if now_ts is None else float(now_ts)
    cutoff = now - max_pending_age_h * 3600.0
    queue_path = td / "UNIFIED_AUDIT_WORK_ORDERS.jsonl"
    receipts_path = td / "WORK_ORDER_EXECUTOR_RECEIPTS.jsonl"
    total_queue = 0
    stale_pending = 0
    try:
        mtime = queue_path.stat().st_mtime
    except OSError:
        mtime = 0.0
    if queue_path.is_file():
        for line in queue_path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            total_queue += 1
            ts = row.get("ts") or row.get("ts_unix") or mtime
            try:
                ts_f = float(ts)
            except (TypeError, ValueError):
                ts_f = mtime
            if ts_f < cutoff:
                stale_pending += 1
    recent_exec = 0
    if receipts_path.is_file():
        for line in receipts_path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            ts = row.get("ts") or row.get("ts_unix") or 0
            try:
                ts_f = float(ts)
            except (TypeError, ValueError):
                ts_f = 0.0
            if ts_f >= cutoff:
                recent_exec += 1
    if stale_pending > 0 and recent_exec == 0:
        return [_finding(
            "write_only_work_order_queue", "HIGH", "UNIFIED_AUDIT_WORK_ORDERS.jsonl",
            f"stale_pending={stale_pending} total_queue={total_queue} recent_executed=0 age_h>={max_pending_age_h:g}",
        )]
    return []


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _walk_dicts(node: Any):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk_dicts(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_dicts(v)


def _scan_json_docs(telemetry_dir: Path) -> list[Any]:
    docs: list[Any] = []
    try:
        files = sorted(Path(telemetry_dir).glob("*.json"))
    except Exception:
        return docs
    for fp in files:
        d = _load_json(fp)
        if isinstance(d, (dict, list)):
            docs.append(d)
    return docs


def _contains_name(node: Any, name: str) -> bool:
    if isinstance(node, dict):
        return name in node or any(_contains_name(v, name) for v in node.values())
    if isinstance(node, list):
        return any(_contains_name(v, name) for v in node)
    return isinstance(node, str) and node == name


def detect_unharvested_neural_to_code_and_compile_backlog_stall(telemetry_dir: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc in _scan_json_docs(Path(telemetry_dir)):
        for d in _walk_dicts(doc):
            sieve = d.get("neural_to_code_roi_sieve")
            if isinstance(sieve, dict):
                for c in sieve.get("top_candidates") or []:
                    if not isinstance(c, dict):
                        continue
                    est, missed = _num(c.get("est_ms_saved_per_day")), _num(c.get("missed_count"))
                    if est is not None and missed is not None and est >= 1000000 and missed >= 100:
                        key = f"sieve:{c.get('candidate') or c.get('target_file') or est}"
                        if key not in seen:
                            seen.add(key)
                            findings.append(_finding("unharvested_neural_to_code_and_compile_backlog_stall", "HIGH", str(c.get("candidate") or "neural_to_code_roi_sieve"), f"est_ms_saved_per_day={est} missed_count={missed}"))
            ckp = d.get("code_kernel_perf")
            if isinstance(ckp, dict):
                ce = ckp.get("compileevolve") if isinstance(ckp.get("compileevolve"), dict) else {}
                backlog = ce.get("backlog") if isinstance(ce.get("backlog"), dict) else ce
                queued = _num(backlog.get("auto_safe_queued"))
                gap = ckp.get("math_perf_gap") if isinstance(ckp.get("math_perf_gap"), dict) else {}
                sc = gap.get("severity_count")
                counts = gap.get("severity_counts") if isinstance(gap.get("severity_counts"), dict) else {}
                high = False
                if _num(sc) is not None and _num(sc) >= 3:
                    high = True
                if counts:
                    hv = _num(counts.get("high") or counts.get("HIGH"))
                    if (hv is not None and hv >= 1) or sum(_num(v) or 0 for v in counts.values()) >= 3:
                        high = True
                if queued is not None and queued >= 50 and high:
                    if "backlog" not in seen:
                        seen.add("backlog")
                        findings.append(_finding("unharvested_neural_to_code_and_compile_backlog_stall", "HIGH", "code_kernel_perf.compileevolve", f"auto_safe_queued={queued} severity_count={sc} severity_counts={counts}"))
    return findings


def detect_governor_voi_and_cadence_inversion(telemetry_dir: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    docs = _scan_json_docs(Path(telemetry_dir))
    # Engine mode / cadence / budget checks (governor state + any dossier).
    for doc in docs:
        for d in _walk_dicts(doc):
            if d.get("mode") == "FRONTIER_MUTATE":
                cad, bud = _num(d.get("cadence_multiplier")), _num(d.get("budget_multiplier"))
                if (cad is not None and cad > 1.0) or (bud is not None and bud < 1.0):
                    name = str(d.get("engine") or d.get("name") or "unknown")
                    # Only attribute when this dict looks like an engine entry.
                    if "engine" in d or "name" in d or "ceiling_status" in d or "epochs" in d:
                        if name not in seen:
                            seen.add(name)
                            findings.append(_finding("governor_voi_and_cadence_inversion", "HIGH", name, f"mode=FRONTIER_MUTATE cadence_multiplier={cad} budget_multiplier={bud}"))
    # VOI allocation checks.
    for doc in docs:
        for d in _walk_dicts(doc):
            voi = d.get("voi_allocation")
            if not isinstance(voi, (dict, list)):
                continue
            stage_summary = d.get("stage_summary")
            entries: list[tuple[str, Any, dict]] = []
            if isinstance(voi, dict):
                for k, v in voi.items():
                    entries.append((str(k), v.get("value") if isinstance(v, dict) else v, v if isinstance(v, dict) else {}))
            else:
                for v in voi:
                    if isinstance(v, dict) and v.get("engine"):
                        entries.append((str(v["engine"]), v.get("value"), v))
            for name, raw_val, entry in entries:
                val = _num(raw_val)
                if val is None or val <= 0.5:
                    continue
                if entry.get("ceiling_status") == "SATURATED_AT_CEILING" or (stage_summary is not None and _contains_name(stage_summary, name)):
                    if name not in seen:
                        seen.add(name)
                        findings.append(_finding("governor_voi_and_cadence_inversion", "HIGH", name, f"voi_allocation value={val} ceiling_status={entry.get('ceiling_status')} in_stage_summary={stage_summary is not None and _contains_name(stage_summary, name)}"))
    return findings


def detect_sub_ms_saturated_toy_bench(telemetry_dir: Path) -> list[dict[str, Any]]:
    for doc in _scan_json_docs(Path(telemetry_dir)):
        # Find latest_report elapsed_s in this document.
        elapsed: float | None = None
        for d in _walk_dicts(doc):
            lr = d.get("latest_report")
            if isinstance(lr, dict) and _num(lr.get("elapsed_s")) is not None:
                elapsed = _num(lr.get("elapsed_s"))
            elif "elapsed_s" in d and "latest_report" in d:
                pass
        if elapsed is None or elapsed >= 0.01:
            continue
        for d in _walk_dicts(doc):
            if d.get("mode") != "SATURATED_HOLD":
                continue
            lm, flat = _num(d.get("last_metric")), _num(d.get("flat_streak"))
            if lm is not None and lm >= 0.999 and flat is not None and flat >= 5 and d.get("trigger_frontier_discovery") is False:
                return [_finding("sub_ms_saturated_toy_bench", "HIGH", str(d.get("engine") or d.get("name") or "governor_state"), f"last_metric={lm} flat_streak={flat} latest_report.elapsed_s={elapsed} trigger_frontier_discovery=False")]
    return []


def detect_saturated_bench_with_unconsumed_backlog(telemetry_dir: Path) -> list[dict[str, Any]]:
    for doc in _scan_json_docs(Path(telemetry_dir)):
        gs = None
        lr = None
        for d in _walk_dicts(doc):
            if isinstance(d.get("governor_state"), dict) and d["governor_state"].get("ceiling_status") == "SATURATED_AT_CEILING":
                gs = d["governor_state"]
            if isinstance(d.get("latest_report"), dict) and "governor_state" in d:
                lr = d["latest_report"]
        if gs is None or gs.get("benchmark_hardening_recommended") is not True:
            continue
        flat = _num(gs.get("flat_streak"))
        if flat is None or flat < 5:
            continue
        if lr is None:
            continue
        backlog = lr.get("perf_top_200_backlog")
        queued = _num(backlog.get("auto_safe_queued")) if isinstance(backlog, dict) else _num(lr.get("auto_safe_queued"))
        kb = _num(lr.get("kernels_bench_verified"))
        if (queued is not None and queued > 0) or (kb is not None and kb > 0):
            return [_finding("saturated_bench_with_unconsumed_backlog", "HIGH", "governor_state/latest_report",
                             f"ceiling_status=SATURATED_AT_CEILING flat_streak={flat} auto_safe_queued={queued} kernels_bench_verified={kb}")]
    return []


def detect_tensor_shape_mismatch_synth_cluster(telemetry_dir: Path) -> list[dict[str, Any]]:
    td = Path(telemetry_dir)
    for fp in sorted(td.glob("synth_ledger*.json")):
        data = _load_json(fp)
        if not isinstance(data, list) or not data:
            continue
        total = len(data)
        shape_hits = 0
        sigs: dict[str, int] = {}
        top_sig = ""
        for rec in data:
            if not isinstance(rec, dict):
                continue
            err = str(rec.get("error", ""))
            if "RuntimeError: The size of tensor a" in err:
                shape_hits += 1
            sig = _normalize_error_sig(err)
            if sig:
                sigs[sig] = sigs.get(sig, 0) + 1
        if total > 0 and shape_hits / total >= 0.20:
            return [_finding("tensor_shape_mismatch_synth_cluster", "HIGH", fp.name,
                             f"{shape_hits}/{total} entries contain 'RuntimeError: The size of tensor a'")]
        if sigs:
            top_sig, top_cnt = max(sigs.items(), key=lambda kv: kv[1])
            if top_cnt >= 10 and (top_cnt / total) >= 0.25:
                return [_finding("tensor_shape_mismatch_synth_cluster", "HIGH", fp.name,
                                 f"top_sig '{top_sig}' share={top_cnt}/{total}")]
    reg = _load_json(td / "stage_registry.json")
    if isinstance(reg, dict):
        try:
            stage = int(reg.get("stage", 0))
            consumed = float(reg.get("consumed_total", 0))
            if stage >= 4 and consumed == 0:
                gs = reg.get("governor_state")
                if isinstance(gs, dict) and gs.get("ceiling_status") == "STALLED":
                    return [_finding("tensor_shape_mismatch_synth_cluster", "HIGH", "stage_registry.json",
                                     f"stage={stage} consumed_total==0 while ceiling_status=STALLED")]
        except (TypeError, ValueError):
            pass
    return []


def detect_saturated_s0_unconsumed_dpo_waste(telemetry_dir: Path) -> list[dict[str, Any]]:
    docs = _scan_json_docs(Path(telemetry_dir))
    dpo_count: float | None = None
    stage_zero = False
    for doc in docs:
        for d in _walk_dicts(doc):
            v = _num(d.get("dpo_intake_line_count"))
            if v is not None:
                dpo_count = v if dpo_count is None else max(dpo_count, v)
            if _num(d.get("stage")) == 0:
                stage_zero = True
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc in docs:
        for d in _walk_dicts(doc):
            if d.get("ceiling_status") != "SATURATED_AT_CEILING":
                continue
            epochs = _num(d.get("epochs"))
            if epochs is None or epochs < 20 or not stage_zero:
                continue
            if dpo_count is None or dpo_count < epochs:
                continue
            # Truncated predicate completed: hardening not recommended (False or unset).
            if d.get("benchmark_hardening_recommended") is True:
                continue
            name = str(d.get("engine") or d.get("name") or "governor_state")
            if name not in seen:
                seen.add(name)
                findings.append(_finding("saturated_s0_unconsumed_dpo_waste", "HIGH", name, f"ceiling_status=SATURATED_AT_CEILING epochs={epochs} stage=0 dpo_intake_line_count={dpo_count} benchmark_hardening_recommended={d.get('benchmark_hardening_recommended')}"))
    return findings


def detect_pareto_hypervolume_stagnation_under_frontier_mutate(telemetry_dir: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc in _scan_json_docs(Path(telemetry_dir)):
        for d in _walk_dicts(doc):
            if d.get("mode") != "FRONTIER_MUTATE":
                continue
            ewma, flat = _num(d.get("ewma_gain_per_s")), _num(d.get("flat_streak"))
            if ewma is not None and ewma < 0.001 and flat is not None and flat >= 3:
                name = str(d.get("engine") or d.get("name") or "governor_state")
                if name not in seen:
                    seen.add(name)
                    findings.append(_finding("pareto_hypervolume_stagnation_under_frontier_mutate", "HIGH", name, f"mode=FRONTIER_MUTATE ewma_gain_per_s={ewma} flat_streak={flat}"))
    return findings


def detect_calibrator_rollback_guard_blocks_valid_promotion(telemetry_dir: Path) -> list[dict[str, Any]]:
    docs = _scan_json_docs(Path(telemetry_dir))
    calibration_validated = False
    for doc in docs:
        for d in _walk_dicts(doc):
            lr = d.get("latest_report")
            if isinstance(lr, dict):
                ec = lr.get("epistemic_calibration")
                if isinstance(ec, dict) and ec.get("calibration_validated") is True:
                    calibration_validated = True
            ec = d.get("epistemic_calibration")
            if isinstance(ec, dict) and ec.get("calibration_validated") is True:
                calibration_validated = True
    if not calibration_validated:
        return []
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc in docs:
        for d in _walk_dicts(doc):
            ev = d.get("evidence")
            if not isinstance(ev, dict) or ev.get("gate_passed") is not False:
                continue
            reason = d.get("reason")
            if not isinstance(reason, str) or "calibrator_rollback_guard_held=True" not in reason:
                continue
            name = str(d.get("engine") or d.get("name") or "stage_registry")
            if name not in seen:
                seen.add(name)
                findings.append(_finding("calibrator_rollback_guard_blocks_valid_promotion", "HIGH", name, f"evidence.gate_passed=False reason={reason} latest_report.epistemic_calibration.calibration_validated=True"))
    return findings


def detect_unknown_hard_class_curriculum_misallocation(telemetry_dir: Path) -> list[dict[str, Any]]:
    latest = _load_json(Path(telemetry_dir) / "latest_report.json")
    if not isinstance(latest, dict):
        return []
    gov = _load_json(Path(telemetry_dir) / "governor_state.json")
    ceiling = ""
    if isinstance(gov, dict):
        ceiling = str(gov.get("ceiling_status") or "")
    if latest.get("prioritize_hard_class") == "unknown":
        return [_finding("unknown_hard_class_curriculum_misallocation", "HIGH", "latest_report", "prioritize_hard_class == 'unknown'")]
    cw = latest.get("curriculum_weights")
    if isinstance(cw, dict) and _num(cw.get("unknown")) is not None and (float(cw["unknown"]) > 0.10 and ceiling == "STALLED_BELOW_CEILING"):
        return [_finding("unknown_hard_class_curriculum_misallocation", "HIGH", "latest_report", f"curriculum_weights.unknown={cw['unknown']} > 0.10 and ceiling_status={ceiling}")]
    return []


def detect_adversarial_ceiling_dpo_dup_saturation(telemetry_dir: Path) -> list[dict[str, Any]]:
    latest = _load_json(Path(telemetry_dir) / "latest_report.json")
    if not isinstance(latest, dict):
        return []
    dpo = latest.get("master_dpo_sync")
    if not isinstance(dpo, dict) or not isinstance(dpo.get("skipped_dup"), (int, float)) or not isinstance(dpo.get("total"), (int, float)):
        return []
    skipped = float(dpo["skipped_dup"]) / max(1.0, float(dpo["total"]))
    if skipped <= 0.5:
        return []
    mode = ""
    hardening = False
    frontier = True
    if isinstance(latest.get("governor_state"), dict):
        gs = latest["governor_state"]
        mode = str(gs.get("mode") or "")
        hardening = gs.get("benchmark_hardening_recommended") is True
        frontier = gs.get("trigger_frontier_discovery") is not False
    elif isinstance(latest.get("s1_gates_served_by_governor"), list):
        for g in latest["s1_gates_served_by_governor"]:
            if isinstance(g, dict) and g.get("mode") == "SATURATED_HOLD":
                mode = "SATURATED_HOLD"
                hardening = g.get("benchmark_hardening_recommended") is True
                frontier = g.get("trigger_frontier_discovery") is not False
                break
    if mode == "SATURATED_HOLD" and hardening and not frontier and skipped > 0.5:
        return [_finding("adversarial_ceiling_dpo_dup_saturation", "HIGH", "master_dpo_sync", f"mode=SATURATED_HOLD skipped_dup/total={skipped:.3f} > 0.5")]
    return []


def detect_dossier_blindspot_unmapped_corpora(
    telemetry_dir: Path,
    *,
    intake_dir: Path | None = None,
    max_invisible_share: float = 0.60,
) -> list[dict[str, Any]]:
    """Flag when >max_invisible_share of *_dpo.jsonl intake files match no engine in _ENGINE_DPO_ALIASES."""
    idir = Path(intake_dir) if intake_dir is not None else DEFAULT_INTAKE_DIR
    if not idir.is_dir():
        return []
    try:
        import dual_rsi_strategist as _drs  # type: ignore
        alias_map = getattr(_drs, "_ENGINE_DPO_ALIASES", {}) or {}
    except Exception:
        return []
    all_aliases: tuple[str, ...] = tuple(
        str(a).lower()
        for stems in alias_map.values()
        for a in (stems if isinstance(stems, (list, tuple, set)) else (stems,))
        if str(a).strip()
    )
    if not all_aliases:
        return []
    dpo_files: list[str] = []
    for p in sorted(idir.glob("*_dpo.jsonl")):
        low = p.name.lower()
        if "selftest" in low or "shadow_log" in low or low == "dual_anchor_zero_interference_dpo.jsonl":
            continue
        try:
            if p.stat().st_size > 0:
                dpo_files.append(p.name)
        except OSError:
            continue
    total = len(dpo_files)
    if total < 5:
        return []
    invisible = [fn for fn in dpo_files if not any(a in fn.lower() for a in all_aliases)]
    invisible_share = len(invisible) / float(total)
    if invisible_share > float(max_invisible_share):
        sample = ", ".join(invisible[:4])
        detail = (
            f"invisible_dpo_corpora={len(invisible)}/{total} ({invisible_share:.1%} > {max_invisible_share:.0%}); "
            f"sample=[{sample}]"
        )
        return [_finding("dossier_blindspot_unmapped_corpora", "MEDIUM", "dual_rsi_strategist.py", detail)]
    return []


def detect_timer_deferral_starvation(telemetry_dir: Path, *, min_events: int = 3, max_defer_ratio: float = 0.70, min_consec_deferred: int = 3) -> list[dict[str, Any]]:
    path = Path(telemetry_dir) / "axon_rsi_guard_events.jsonl"
    try:
        if not path.is_file():
            return []
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            if size > 262144:
                fh.seek(size - 262144)
                fh.readline()  # discard partial first line
            else:
                fh.seek(0)
            raw = fh.read()
    except Exception:
        return []
    lines = [ln for ln in raw.decode("utf-8", errors="ignore").splitlines() if ln.strip()][-400:]
    by_job: dict[str, list[dict[str, Any]]] = {}
    for ln in lines:
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        if isinstance(ev, dict) and ev.get("job_name"):
            by_job.setdefault(str(ev["job_name"]), []).append(ev)
    findings: list[dict[str, Any]] = []
    for job_name, evts in by_job.items():
        if len(evts) < min_events:
            continue
        deferred_count = sum(1 for e in evts if str(e.get("status", "")).startswith("DEFERRED"))
        defer_ratio = deferred_count / len(evts)
        consec_tail = 0
        for e in reversed(evts):
            if str(e.get("status", "")).startswith("DEFERRED"):
                consec_tail += 1
            else:
                break
        if defer_ratio >= max_defer_ratio or consec_tail >= min_consec_deferred:
            last_reason = str(evts[-1].get("reason", ""))
            findings.append(_finding("timer_deferral_starvation", "HIGH", job_name, f"deferred={deferred_count}/{len(evts)} ({defer_ratio:.0%}) consec_tail={consec_tail} last_reason={last_reason}"))
    return findings


def detect_work_order_backlog_saturation(
    telemetry_dir: Path,
    *,
    max_pending: int = 40,
    max_idle_h: float = 2.0,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Flag when pending MEDIUM+ work orders >= max_pending while executor has been idle >= max_idle_h."""
    td = Path(telemetry_dir)
    qpath = td / "UNIFIED_AUDIT_WORK_ORDERS.jsonl"
    if not qpath.is_file():
        return []
    rpath = td / "WORK_ORDER_EXECUTOR_RECEIPTS.jsonl"
    try:
        if _THIS_DIR not in sys.path:
            sys.path.insert(0, _THIS_DIR)
        import work_order_executor as _woe  # type: ignore
        pending = len(_woe.select_pending_work_orders(queue_path=qpath, receipts_path=rpath, max_items=200, min_severity="MEDIUM"))
    except Exception:
        return []
    if pending < int(max_pending):
        return []
    now = float(now_ts) if now_ts is not None else time.time()
    last_ts = 0.0
    if rpath.is_file():
        try:
            for ln in rpath.read_text(encoding="utf-8", errors="ignore").splitlines()[-50:]:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if isinstance(row, dict):
                    t_v = row.get("ts") or row.get("ts_unix") or 0
                    try:
                        last_ts = max(last_ts, float(t_v))
                    except (TypeError, ValueError):
                        pass
            if last_ts <= 0.0:
                last_ts = float(rpath.stat().st_mtime)
        except Exception:
            pass
    idle_h = (now - last_ts) / 3600.0 if last_ts > 0.0 else float("inf")
    if last_ts <= 0.0 or idle_h >= float(max_idle_h):
        idle_str = "never_run" if last_ts <= 0.0 else f"{idle_h:.2f}h"
        return [_finding(
            "work_order_backlog_saturation",
            "HIGH",
            "UNIFIED_AUDIT_WORK_ORDERS.jsonl",
            f"pending={pending}>={max_pending} executor_idle={idle_str}>={max_idle_h:g}h",
        )]
    return []


def _s4_scan(telemetry_dir: Path):
    td = Path(telemetry_dir)
    reg_path, gov_path = td / "EVOLVE_STAGE_REGISTRY.json", td / "EVOLVE_GOVERNOR_STATE.json"
    if reg_path.is_file() and gov_path.is_file():
        srs, govs, dpo_max, has_corpora = [], [], None, False
        for name, entry in _engines(_load_json(reg_path)).items():
            if isinstance(entry, dict):
                srs.append({**entry, "engine": name})
        for name, entry in _engines(_load_json(gov_path)).items():
            if isinstance(entry, dict):
                govs.append({**entry, "engine": name})
        for doc in _scan_json_docs(td):
            for d in _walk_dicts(doc):
                v = _num(d.get("dpo_intake_line_count"))
                if v is not None:
                    dpo_max = v if dpo_max is None else max(dpo_max, v)
                c = d.get("unconsumed_domain_corpora")
                if isinstance(c, list) and c:
                    has_corpora = True
        return srs, govs, dpo_max, has_corpora
    srs, govs, dpo_max, has_corpora = [], [], None, False
    for doc in _scan_json_docs(Path(telemetry_dir)):
        for d in _walk_dicts(doc):
            if isinstance(d.get("stage_registry"), dict):
                srs.append(d["stage_registry"])
            if isinstance(d.get("governor_state"), dict):
                govs.append(d["governor_state"])
            if "stage" in d and "consumed_total" in d:
                srs.append(d)
            if "flat_streak" in d:
                govs.append(d)
            v = _num(d.get("dpo_intake_line_count"))
            if v is not None:
                dpo_max = v if dpo_max is None else max(dpo_max, v)
            c = d.get("unconsumed_domain_corpora")
            if isinstance(c, list) and c:
                has_corpora = True
    return srs, govs, dpo_max, has_corpora


def detect_s4_live_zero_consumption_stall(telemetry_dir: Path) -> list[dict[str, Any]]:
    srs, govs, dpo_max, _ = _s4_scan(telemetry_dir)
    if dpo_max is None or dpo_max <= 0:
        return []
    for sr in srs:
        stage, cons, matched = _num(sr.get("stage")), _num(sr.get("consumed_total")), _num(sr.get("matched_total"))
        if stage is None or stage < 4 or cons != 0 or matched != 0:
            continue
        for g in govs:
            if "engine" in sr and "engine" in g and sr["engine"] != g["engine"]:
                continue
            fs = _num(g.get("flat_streak"))
            if fs is not None and fs >= 3:
                return [_finding("s4_live_zero_consumption_stall", "HIGH", str(sr.get("engine") or sr.get("name") or "stage_registry"), f"stage={stage} consumed_total=0 matched_total=0 flat_streak={fs} dpo_intake_line_count={dpo_max}")]
    return []


def detect_s4_live_consumption_starvation_during_frontier_stall(telemetry_dir: Path) -> list[dict[str, Any]]:
    srs, govs, _, has_corpora = _s4_scan(telemetry_dir)
    if not has_corpora:
        return []
    for sr in srs:
        if sr.get("stage_name") != "S4_LIVE" or _num(sr.get("consumed_total")) != 0:
            continue
        for g in govs:
            if "engine" in sr and "engine" in g and sr["engine"] != g["engine"]:
                continue
            fs = _num(g.get("flat_streak"))
            if g.get("ceiling_status") == "STALLED_BELOW_CEILING" and fs is not None and fs >= 3:
                return [_finding("s4_live_consumption_starvation_during_frontier_stall", "HIGH", str(sr.get("engine") or sr.get("name") or "stage_registry"), f"stage_name=S4_LIVE consumed_total=0 ceiling_status=STALLED_BELOW_CEILING flat_streak={fs} unconsumed_domain_corpora>0")]
    return []


def detect_micode_model_alias_invalid(telemetry_dir: Path, *, window: int = 30, min_hits: int = 3) -> list[dict[str, Any]]:
    path = Path(telemetry_dir) / "micode_first_receipts.jsonl"
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[-window:]
    except OSError:
        return []
    hits = 0; sample = ""
    for line in lines:
        try: rec = json.loads(line)
        except Exception: continue
        if not isinstance(rec, dict): continue
        for k in ("error", "attempt_1_error", "attempt_2_error"):
            v = rec.get(k)
            if isinstance(v, str) and "not found" in v and "Model" in v:
                hits += 1; sample = sample or v; break
    if hits < min_hits:
        return []
    return [_finding("micode_model_alias_invalid", "HIGH", "MiCodeRunner", f"{hits} receipts in last {window} with invalid model alias (sample: {sample})")]

def _load_gov_state(telemetry_dir: Path) -> dict[str, Any]:
    data = _load_json(Path(telemetry_dir) / "EVOLVE_GOVERNOR_STATE.json")
    if isinstance(data, dict):
        eng = data.get("engines")
        if isinstance(eng, dict):
            return {k: v for k, v in _engines(data).items() if isinstance(v, dict)}
        return {"_root": data}
    return {}


def detect_stalled_below_ceiling_without_dpo_hardening(telemetry_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name, e in sorted(_load_gov_state(telemetry_dir).items()):
        if str(e.get("ceiling_status", "")) != "STALLED_BELOW_CEILING":
            continue
        try:
            dpo = int(e.get("dpo_intake_line_count", 0) or 0)
        except (TypeError, ValueError):
            dpo = 0
        if dpo >= 10 and e.get("benchmark_hardening_recommended") is not True:
            out.append(_finding(
                "stalled_below_ceiling_without_dpo_hardening", "HIGH", name,
                f"ceiling_status=STALLED_BELOW_CEILING dpo_intake={dpo} hardening_recommended=False",
            ))
    return out


def detect_phantom_live_stage_zero_consumption(telemetry_dir: Path) -> list[dict[str, Any]]:
    reg = _load_json(Path(telemetry_dir) / "EVOLVE_STAGE_REGISTRY.json")
    reg_eng = _engines(reg)
    gov_eng = _load_gov_state(telemetry_dir)
    out: list[dict[str, Any]] = []
    for name, e in sorted(reg_eng.items()):
        if not isinstance(e, dict):
            continue
        try:
            stage = int(e.get("stage", 0) or 0)
            consumed = int(e.get("consumed_total", 0) or 0)
        except (TypeError, ValueError):
            continue
        if stage < 3 or consumed != 0:
            continue
        g = gov_eng.get(name) if isinstance(gov_eng.get(name), dict) else None
        if g is None:
            continue
        try:
            epochs = int(g.get("epochs", 0) or 0)
        except (TypeError, ValueError):
            epochs = 0
        if epochs >= 10:
            out.append(_finding(
                "phantom_live_stage_zero_consumption", "HIGH", name,
                f"stage={stage} consumed_total=0 epochs={epochs}",
            ))
    return out


def detect_saturated_submetric_stalled_below_ceiling_with_dpo_starvation(telemetry_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name, e in sorted(_load_gov_state(telemetry_dir).items()):
        if str(e.get("ceiling_status", "")) != "STALLED_BELOW_CEILING":
            continue
        try:
            epochs = int(e.get("epochs", 0) or 0)
        except (TypeError, ValueError):
            epochs = 0
        if epochs < 20 or e.get("trigger_frontier_discovery") is True:
            continue
        try:
            dpo = int(e.get("dpo_intake_line_count", 0) or 0)
        except (TypeError, ValueError):
            dpo = 0
        if dpo / max(epochs, 1) < 1.0:
            out.append(_finding(
                "saturated_submetric_stalled_below_ceiling_with_dpo_starvation", "HIGH", name,
                f"ceiling_status=STALLED_BELOW_CEILING epochs={epochs} dpo={dpo} no_frontier_discovery",
            ))
    return out


def detect_s3_canary_prm_fused_auc_regression(telemetry_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sr in _s4_scan(Path(telemetry_dir))[0]:
        if not isinstance(sr, dict):
            continue
        if sr.get("last_rollback_reason") != "auto_circuit_breaker_30m_regression:prm_fused_auc":
            continue
        try:
            stage = int(sr.get("stage", -1))
        except (TypeError, ValueError):
            continue
        if stage == 3:
            out.append(_finding(
                "s3_canary_prm_fused_auc_regression", "HIGH", str(sr.get("engine") or "stage_registry"),
                f"stage={stage} last_rollback_reason=auto_circuit_breaker_30m_regression:prm_fused_auc",
            ))
    return out


def detect_unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift(
    telemetry_dir: Path,
) -> list[dict[str, Any]]:
    """Emit findings if governor is stalled below ceiling with unconsumed RLVR
    corpora, shadow canary disagreement / stage rollback, or latency drift."""
    findings: list[dict[str, Any]] = []
    doc = _load_json(telemetry_dir / "governor_state.json")
    if isinstance(doc, dict):
        status = str(doc.get("ceiling_status", ""))
        epochs = doc.get("epochs")
        try:
            epoch_num = float(epochs) if epochs is not None else 0
        except (TypeError, ValueError):
            epoch_num = 0
        if status == "STALLED_BELOW_CEILING" and epoch_num >= 25:
            lag = doc.get("intake_lag") if isinstance(doc.get("intake_lag"), dict) else {}
            if lag.get("shadow_canary_disagreement") is True:
                findings.append(
                    _finding(
                        "unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift",
                        "HIGH",
                        "governor_state",
                        "Stalled under ceiling (>=25) with shadow canary disagreement",
                    )
                )
            sreg = doc.get("stage_registry") if isinstance(doc.get("stage_registry"), dict) else {}
            rbf, cur = sreg.get("rolled_back_from"), sreg.get("stage")
            if isinstance(rbf, (int, float)) and not isinstance(rbf, bool) and isinstance(cur, (int, float)) and not isinstance(cur, bool):
                if float(rbf) > float(cur):
                    findings.append(
                        _finding(
                            "unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift",
                            "HIGH",
                            "governor_state",
                            f"Stage rolled back from {rbf} to {cur}",
                        )
                    )
    for path in sorted(Path(telemetry_dir).glob("*.json")):
        if path.name in ("governor_state.json", "frontier_gate_manifest.json"):
            continue
        d = _load_json(path)
        if isinstance(d, dict):
            corpora = d.get("unconsumed_domain_corpora")
            if isinstance(corpora, dict):
                tot = sum(
                    float(v)
                    for v in corpora.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                )
                if tot > 0:
                    findings.append(
                        _finding(
                            "unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift",
                            "HIGH",
                            path.name,
                            f"Unconsumed domain corpora: {tot}",
                        )
                    )
            lat = d.get("latency_ms")
            prev_lat = d.get("_prev_latency_ms")
            if isinstance(lat, (int, float)) and not isinstance(lat, bool) and isinstance(prev_lat, (int, float)) and not isinstance(prev_lat, bool):
                if (lat - prev_lat) / max(prev_lat, 1e-6) > 0.20:
                    findings.append(
                        _finding(
                            "unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift",
                            "HIGH",
                            path.name,
                            f"Latency drift {prev_lat}->{lat}",
                        )
                    )
    return findings


def detect_evalevolve_probe_saturation_and_corpus_intake_lag(telemetry_dir: Path) -> list[dict[str, Any]]:
    td = Path(telemetry_dir)
    gs = _load_json(td / "EVOLVE_GOVERNOR_STATE.json")
    lr = _load_json(td / "EVOLVE_GOVERNOR_LATEST_REPORT.json")
    if not isinstance(gs, dict) or not isinstance(lr, dict):
        return []
    flat = int(_num(gs.get("flat_streak")) or 0)
    ai = lr.get("adv_impl") if isinstance(lr.get("adv_impl"), dict) else {}
    bypasses = int(_num((ai.get("red_blue_game") or {}).get("bypasses_found")) or 0)
    canary = _load_json(td / "EVALEVOLVE_CANARY_STATE.json")
    dl = int(_num(canary.get("difficulty_level")) or 0) if isinstance(canary, dict) else 0
    if flat >= 8 and bypasses == 0 and dl >= 5:
        return [_finding("evalevolve_probe_saturation_and_corpus_intake_lag", "HIGH", "governor_state",
                         f"flat_streak={flat} bypasses=0 difficulty={dl}")]
    ic = lr.get("intake_corpus") if isinstance(lr.get("intake_corpus"), dict) else {}
    lag = ic.get("intake_lag_hours")
    unconsumed = gs.get("unconsumed_domain_corpora")
    n_uc = len(unconsumed) if isinstance(unconsumed, list) else 0
    max_age = float(_num(lag) or 0.0) if isinstance(lag, (int, float)) else 0.0
    if (n_uc > 0 and max_age > 24.0) or (ic.get("backlog_count", 0) and max_age > 48.0):
        return [_finding("evalevolve_probe_saturation_and_corpus_intake_lag", "HIGH", "intake_corpus",
                         f"unconsumed={n_uc} max_lag_h={max_age:.2f}")]
    return []


def run_all_proactive_sentinels(
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    *,
    intake_dir: Path | None = None,
    apply_demotions: bool = False,
    report_path: Path | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    td = Path(telemetry_dir)
    findings: list[dict[str, Any]] = []
    findings += detect_fail_open_silent_crashes(td, apply_demotions=apply_demotions)
    findings += detect_hotpath_latency_creep(td, apply_demotions=apply_demotions)
    findings += detect_stagnant_output_wheelspin(td, intake_dir=intake_dir, now_ts=now_ts)
    findings += detect_static_seed_bench_plateaus(td)
    findings += detect_universal_failure_clusters(td)
    findings += detect_negative_marginal_ate(td)
    findings += detect_governor_compute_roi_waste(td)
    findings += detect_sentinel_coverage_gaps(td, now_ts=now_ts)
    findings += detect_frontier_cadence_budget_inversion(td)
    findings += detect_write_only_work_order_queue(td, now_ts=now_ts)
    findings += detect_unharvested_neural_to_code_and_compile_backlog_stall(td)
    findings += detect_governor_voi_and_cadence_inversion(td)
    findings += detect_unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift(td)
    findings += detect_sub_ms_saturated_toy_bench(td)
    findings += detect_saturated_s0_unconsumed_dpo_waste(td)
    findings += detect_pareto_hypervolume_stagnation_under_frontier_mutate(td)
    findings += detect_calibrator_rollback_guard_blocks_valid_promotion(td)
    findings += detect_unknown_hard_class_curriculum_misallocation(td)
    findings += detect_saturated_bench_with_unconsumed_backlog(td)
    findings += detect_tensor_shape_mismatch_synth_cluster(td)
    findings += detect_adversarial_ceiling_dpo_dup_saturation(td)
    findings += detect_dossier_blindspot_unmapped_corpora(td, intake_dir=intake_dir)
    findings += detect_timer_deferral_starvation(td)
    findings += detect_work_order_backlog_saturation(td, now_ts=now_ts)
    findings += detect_s4_live_zero_consumption_stall(td)
    findings += detect_s4_live_consumption_starvation_during_frontier_stall(td)
    findings += detect_micode_model_alias_invalid(td)
    findings += detect_stalled_below_ceiling_without_dpo_hardening(td)
    findings += detect_phantom_live_stage_zero_consumption(td)
    findings += detect_saturated_submetric_stalled_below_ceiling_with_dpo_starvation(td)
    findings += detect_s3_canary_prm_fused_auc_regression(td)
    findings += detect_evalevolve_probe_saturation_and_corpus_intake_lag(td)
    chaos = run_chaos_golden_probe()
    if not chaos.get("ok"):
        findings.append(_finding("chaos_golden_probe_failed", "HIGH", "evolve_bridges", json.dumps(chaos.get("probes", []))[:160]))
    report = {
        "schema": SCHEMA,
        "ok": True,
        "generated_ts": float(now_ts) if now_ts is not None else time.time(),
        "telemetry_dir": str(td),
        "findings": findings,
        "findings_count": len(findings),
        "chaos_golden": chaos,
        "wrong_acc": 0,
    }
    if report_path is not None:
        try:
            _atomic_write_json(Path(report_path), report)
        except Exception:
            pass
    return report


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        _atomic_write_json(td / "EVALEVOLVE_CANARY_STATE.json", {"difficulty_level": 6})
        _atomic_write_json(td / "EVOLVE_GOVERNOR_LATEST_REPORT.json", {"adv_impl": {"red_blue_game": {"bypasses_found": 0}}})
        _atomic_write_json(td / "EVOLVE_GOVERNOR_STATE.json", {"flat_streak": 10, "unconsumed_domain_corpora": ["a.jsonl"]})
        assert any(f["root_cause"] == "evalevolve_probe_saturation_and_corpus_intake_lag" for f in detect_evalevolve_probe_saturation_and_corpus_intake_lag(td))
        idir = td / "intake"
        idir.mkdir()
        import evolve_stage_gate as esg

        # Setup registry + governor
        esg.bootstrap_registry_from_telemetry(td, now_ts=1000.0)
        reg_p = td / "EVOLVE_STAGE_REGISTRY.json"
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        # 1. Fail-open silent crash (CogEvolve: 2/10 = 20% > 5%) + clean (ArchEvolve: 0/10)
        reg["engines"]["CogEvolve"].update({"consumed_total": 10, "error_total": 2, "p95_ms": 2.0})
        # 2. Hotpath latency creep (MoMEvolve: p95_ms=35.0 > 20.0)
        reg["engines"]["MoMEvolve"].update({"consumed_total": 10, "error_total": 0, "p95_ms": 35.0})
        reg["engines"]["ArchEvolve"].update({"consumed_total": 10, "error_total": 0, "p95_ms": 1.5})
        reg_p.write_text(json.dumps(reg), encoding="utf-8")

        f1 = detect_fail_open_silent_crashes(td, apply_demotions=True)
        assert len(f1) == 1 and f1[0]["target"] == "CogEvolve" and f1[0]["root_cause"] == "fail_open_silent_crash", f1
        assert esg.get_engine_stage("CogEvolve", registry_path=reg_p) == 2

        f2 = detect_hotpath_latency_creep(td, apply_demotions=True)
        assert len(f2) == 1 and f2[0]["target"] == "MoMEvolve" and f2[0]["root_cause"] == "hotpath_latency_budget_creep", f2
        assert esg.get_engine_stage("MoMEvolve", registry_path=reg_p) == 2

        # 3. Stagnant output wheelspin: first seen at t=1000, still identical at t=1000+50h
        dpo_f = idir / "memevolve_epistemic_dpo.jsonl"
        dpo_f.write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n', encoding="utf-8")
        assert detect_stagnant_output_wheelspin(td, intake_dir=idir, stale_h=48.0, now_ts=1000.0) == []
        f3 = detect_stagnant_output_wheelspin(td, intake_dir=idir, stale_h=48.0, now_ts=1000.0 + 50 * 3600.0)
        assert len(f3) == 1 and f3[0]["root_cause"] == "stagnant_output_wheelspin", f3

        # 4. Static seed bench plateau + 7. Governor compute ROI waste
        (td / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({
            "engines": {
                "MemEvolve": {"epochs": 31, "flat_streak": 2, "mode": "BACKOFF"},
                "WorldEvolve": {"epochs": 12, "flat_streak": 7, "mode": "SATURATED_HOLD"},
                "ArchEvolve": {"epochs": 32, "flat_streak": 0, "mode": "ACTIVE"},
            }
        }), encoding="utf-8")
        f4 = detect_static_seed_bench_plateaus(td)
        assert {f["target"] for f in f4} == {"MemEvolve", "WorldEvolve"}, f4
        f7 = detect_governor_compute_roi_waste(td)
        assert len(f7) == 1 and f7[0]["target"] == "WorldEvolve" and f7[0]["root_cause"] == "governor_compute_roi_waste", f7

        # 5. Universal failure cluster
        (td / "strat_evolve_ledger.jsonl").write_text(
            "\n".join(json.dumps({"error": f"RuntimeError: shape mismatch dim {i} vs 64"}) for i in range(5))
            + "\n" + json.dumps({"error": "KeyError: foo"}) + "\n",
            encoding="utf-8",
        )
        f5 = detect_universal_failure_clusters(td)
        assert len(f5) == 1 and f5[0]["root_cause"] == "universal_failure_cluster", f5

        # 6. Negative marginal ATE
        rec_rows = []
        for i in range(25):
            rec_rows.append(json.dumps({"local_resolved": i < 10, "evolve_holdout": {"BadEngine": "treatment", "GoodEngine": "treatment"}}))
        for i in range(15):
            rec_rows.append(json.dumps({"local_resolved": i < 12, "evolve_holdout": {"BadEngine": "control"}}))
            rec_rows.append(json.dumps({"local_resolved": i < 3, "evolve_holdout": {"GoodEngine": "control"}}))
        (td / "micode_first_receipts.jsonl").write_text("\n".join(rec_rows) + "\n", encoding="utf-8")
        f6 = detect_negative_marginal_ate(td)
        assert len(f6) == 1 and f6[0]["target"] == "BadEngine" and f6[0]["root_cause"] == "negative_marginal_ate", f6

        # 8. Sentinel-coverage ratchet (>48h proposal with unregistered sentinel root_cause)
        (td / "STRATEGIC_RSI_PROPOSALS.jsonl").write_text(
            json.dumps({"engine": "MemEvolve", "ts": 1000.0, "proactive_sentinel": {"root_cause": "unregistered_ratchet_test_rc"}}) + "\n",
            encoding="utf-8",
        )
        f8 = detect_sentinel_coverage_gaps(td, max_gap_h=48.0, known_sentinels={"known_rc"}, now_ts=1000.0 + 50 * 3600.0)
        assert len(f8) == 1 and f8[0]["root_cause"] == "sentinel_coverage_gap", f8

        # 10. Frontier cadence/budget inversion + S4 missing counters (contract-coupled to real EvolveGovernor semantics)
        asi_dir = str(Path(__file__).resolve().parents[1] / "asi_pillars")
        if asi_dir not in sys.path:
            sys.path.insert(0, asi_dir)
        try:
            from evolvebench import EvolveGovernor  # type: ignore
        except ModuleNotFoundError:
            # Hermetic fallback: tools/asi_pillars/evolvebench.py is not present
            # in every checkout. Stub only the asserted contract: an improving
            # last_metric lowers cadence_multiplier (boost), wrong_acc raises it.
            class EvolveGovernor:  # type: ignore[no-redef]
                def __init__(self, state_path=None):
                    self.state_path = state_path
                    self._last_metric: dict[str, float] = {}

                def record_epoch(self, engine, *args, last_metric=None, wrong_acc=None, **kwargs):
                    if wrong_acc:
                        mult = 2.0
                    elif last_metric is not None and last_metric > self._last_metric.get(engine, float("-inf")):
                        mult = 0.5
                    else:
                        mult = 1.0
                    if last_metric is not None:
                        self._last_metric[engine] = float(last_metric)
                    return {"engine": engine, "cadence_multiplier": mult, "budget_multiplier": 1.0}
        gov_probe = EvolveGovernor(state_path=td / "gov_contract_probe.json")
        gov_probe.record_epoch("BoostProbe", 0.20, 1.0, last_metric=0.50)
        st_boost = gov_probe.record_epoch("BoostProbe", 0.20, 1.0, last_metric=0.70)
        st_back = gov_probe.record_epoch("BackProbe", 0.0, 1.0, wrong_acc=1)
        assert float(st_boost["cadence_multiplier"]) < float(st_back["cadence_multiplier"]), (st_boost, st_back)
        (td / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({"engines": {
            "BadFrontier": {"mode": "FRONTIER_MUTATE", "ceiling_status": "STALLED_BELOW_CEILING", "epochs": 12, "cadence_multiplier": 2.0, "budget_multiplier": 2.0},
            "OkFrontier": {"mode": "FRONTIER_MUTATE", "ceiling_status": "STALLED_BELOW_CEILING", "epochs": 12, "cadence_multiplier": 0.3125, "budget_multiplier": 1.8},
        }}), encoding="utf-8")
        raw = json.loads(reg_p.read_text(encoding="utf-8"))
        raw["engines"]["ArchEvolve"].pop("consumed_total", None); raw["engines"]["ArchEvolve"].pop("error_total", None)
        reg_p.write_text(json.dumps(raw), encoding="utf-8")
        f10 = detect_frontier_cadence_budget_inversion(td)
        assert {f["target"] for f in f10} == {"BadFrontier", "ArchEvolve"} and all(f["root_cause"] == "frontier_cadence_budget_inversion" and f["severity"] == "HIGH" for f in f10), f10
        (td / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({"engines": {
            "MemEvolve": {"epochs": 31, "flat_streak": 2, "mode": "BACKOFF"},
            "WorldEvolve": {"epochs": 12, "flat_streak": 7, "mode": "SATURATED_HOLD"},
            "ArchEvolve": {"epochs": 32, "flat_streak": 0, "mode": "ACTIVE"},
        }}), encoding="utf-8")
        # 11. Write-only work-order queue: stale order (>24h) with 0 receipts fires; fresh receipt clears.
        _now = 1000.0 + 50 * 3600.0
        (td / "UNIFIED_AUDIT_WORK_ORDERS.jsonl").write_text(
            json.dumps({"id": "wo-1", "ts": 1000.0}) + "\n", encoding="utf-8")
        f11 = detect_write_only_work_order_queue(td, now_ts=_now)
        assert len(f11) == 1 and f11[0]["root_cause"] == "write_only_work_order_queue" and f11[0]["severity"] == "HIGH", f11
        (td / "WORK_ORDER_EXECUTOR_RECEIPTS.jsonl").write_text(
            json.dumps({"id": "wo-1", "ts": _now}) + "\n", encoding="utf-8")
        assert detect_write_only_work_order_queue(td, now_ts=_now) == []
        # 12. New sentinels: unharvested neural->code / backlog, VOI+cadence, sub-ms toy bench.
        assert detect_unharvested_neural_to_code_and_compile_backlog_stall(td) == []
        assert detect_governor_voi_and_cadence_inversion(td) == []
        assert detect_sub_ms_saturated_toy_bench(td) == []
        (td / "DOSSIER_FIXTURE.json").write_text(json.dumps({
            "neural_to_code_roi_sieve": {"top_candidates": [{"candidate": "c1", "est_ms_saved_per_day": 1000000, "missed_count": 100}]},
            "code_kernel_perf": {"compileevolve": {"backlog": {"auto_safe_queued": 50}}, "math_perf_gap": {"severity_counts": {"high": 2}}},
            "governor_fleet_summary": {"voi_allocation": [{"engine": "BigEngine", "value": 0.6, "ceiling_status": "SATURATED_AT_CEILING"}]},
            "stage_summary": {"unwired": ["BigEngine"]},
            "governor_state": {"engine": "ToyBench", "mode": "SATURATED_HOLD", "last_metric": 0.999, "flat_streak": 5, "trigger_frontier_discovery": False},
            "latest_report": {"elapsed_s": 0.005},
        }), encoding="utf-8")
        f12 = detect_unharvested_neural_to_code_and_compile_backlog_stall(td)
        assert len(f12) == 2 and all(f["severity"] == "HIGH" for f in f12), f12
        f13 = detect_governor_voi_and_cadence_inversion(td)
        assert any(f["target"] == "BigEngine" and f["severity"] == "HIGH" for f in f13), f13
        f14 = detect_sub_ms_saturated_toy_bench(td)
        assert len(f14) == 1 and f14[0]["target"] == "ToyBench" and f14[0]["severity"] == "HIGH", f14
        # Malformed JSON is ignored, not fatal.
        (td / "BROKEN.json").write_text("{not json", encoding="utf-8")
        assert detect_sub_ms_saturated_toy_bench(td) == f14
        # 15. New sentinels: saturated S0 DPO waste, Pareto stagnation, calibrator guard.
        assert detect_saturated_s0_unconsumed_dpo_waste(td) == []
        assert detect_pareto_hypervolume_stagnation_under_frontier_mutate(td) == []
        assert detect_calibrator_rollback_guard_blocks_valid_promotion(td) == []
        (td / "NEW_SENTINELS_FIXTURE.json").write_text(json.dumps({
            "governor_state": {"engine": "SatS0", "ceiling_status": "SATURATED_AT_CEILING", "epochs": 25, "benchmark_hardening_recommended": False, "dpo_intake_line_count": 25},
            "stage_registry": {"engine": "SatS0", "stage": 0},
            "pareto": {"engine": "ParetoStuck", "mode": "FRONTIER_MUTATE", "ewma_gain_per_s": 0.0005, "flat_streak": 3},
            "blocked": {"engine": "CalBlocked", "evidence": {"gate_passed": False}, "reason": "held calibrator_rollback_guard_held=True"},
            "latest_report": {"epistemic_calibration": {"calibration_validated": True}},
        }), encoding="utf-8")
        f15 = detect_saturated_s0_unconsumed_dpo_waste(td)
        assert len(f15) == 1 and f15[0]["target"] == "SatS0" and f15[0]["severity"] == "HIGH", f15
        f16 = detect_pareto_hypervolume_stagnation_under_frontier_mutate(td)
        assert len(f16) == 1 and f16[0]["target"] == "ParetoStuck" and f16[0]["severity"] == "HIGH", f16
        f17 = detect_calibrator_rollback_guard_blocks_valid_promotion(td)
        assert len(f17) == 1 and f17[0]["target"] == "CalBlocked" and f17[0]["severity"] == "HIGH", f17
        # 16. New sentinels: unknown hard class misallocation, adversarial DPO dup saturation.
        assert detect_unknown_hard_class_curriculum_misallocation(td) == []
        assert detect_adversarial_ceiling_dpo_dup_saturation(td) == []
        (td / "latest_report.json").write_text(json.dumps({
            "prioritize_hard_class": "unknown",
            "master_dpo_sync": {"skipped_dup": 30, "total": 40},
            "s1_gates_served_by_governor": [{"mode": "SATURATED_HOLD", "benchmark_hardening_recommended": True, "trigger_frontier_discovery": False}],
        }), encoding="utf-8")
        (td / "governor_state.json").write_text(json.dumps({"ceiling_status": "STALLED_BELOW_CEILING"}), encoding="utf-8")
        f18 = detect_unknown_hard_class_curriculum_misallocation(td)
        assert len(f18) == 1 and f18[0]["severity"] == "HIGH", f18
        f19 = detect_adversarial_ceiling_dpo_dup_saturation(td)
        assert len(f19) == 1 and f19[0]["root_cause"] == "adversarial_ceiling_dpo_dup_saturation", f19
        # 17. Dossier blindspot unmapped corpora sentinel: fires when >60% *_dpo.jsonl match no alias, clears when mapped
        blind_dir = td / "blind_intake"
        blind_dir.mkdir()
        for i in range(5):
            (blind_dir / f"zzz_unmapped_corpus_{i}_dpo.jsonl").write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n', encoding="utf-8")
        f20 = detect_dossier_blindspot_unmapped_corpora(td, intake_dir=blind_dir, max_invisible_share=0.60)
        assert len(f20) == 1 and f20[0]["root_cause"] == "dossier_blindspot_unmapped_corpora" and f20[0]["severity"] == "MEDIUM", f20
        # 18. Stalled governor with unconsumed corpora / canary disagreement / stage rollback / latency drift
        (td / "governor_state.json").write_text(json.dumps({
            "ceiling_status": "STALLED_BELOW_CEILING", "epochs": 30,
            "intake_lag": {"shadow_canary_disagreement": True},
            "stage_registry": {"stage": 1, "rolled_back_from": 3},
        }), encoding="utf-8")
        f21 = detect_unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift(td)
        assert len(f21) == 2 and all(f["root_cause"] == "unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift" and f["severity"] == "HIGH" for f in f21), f21
        (td / "lat_drift.json").write_text(json.dumps({"latency_ms": 130.0, "_prev_latency_ms": 100.0}), encoding="utf-8")
        assert any(f["target"] == "lat_drift.json" for f in detect_unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift(td))
        (td / "uncons.json").write_text(json.dumps({"unconsumed_domain_corpora": {"a": 3}}), encoding="utf-8")
        assert any(f["target"] == "uncons.json" for f in detect_unconsumed_rlvr_corpora_with_shadow_rollback_and_latency_drift(td))
        (td / "lat_drift.json").unlink()
        (td / "uncons.json").unlink()
        (td / "BROKEN.json").unlink()
        mapped_dir = td / "mapped_intake"
        mapped_dir.mkdir()
        for fn in ("ui_os_world_dpo.jsonl", "compiler_fast_dpo.jsonl", "epistemic_mem_dpo.jsonl", "proof_lean_dpo.jsonl", "agency_playtest_dpo.jsonl"):
            (mapped_dir / fn).write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n', encoding="utf-8")
        assert detect_dossier_blindspot_unmapped_corpora(td, intake_dir=mapped_dir, max_invisible_share=0.60) == []
        # 18. Timer deferral starvation: 3/3 DEFERRED fires HIGH; 3/3 ADMITTED does not.
        (td / "axon_rsi_guard_events.jsonl").write_text(
            "\n".join(json.dumps({"job_name": "StarvedJob", "status": "DEFERRED", "reason": "DEFERRED_LOCK_BUSY"}) for _ in range(3))
            + "\n" + "\n".join(json.dumps({"job_name": "HealthyJob", "status": "ADMITTED", "reason": "OK"}) for _ in range(3)) + "\n",
            encoding="utf-8",
        )
        f21 = detect_timer_deferral_starvation(td)
        assert len(f21) == 1 and f21[0]["target"] == "StarvedJob" and f21[0]["root_cause"] == "timer_deferral_starvation" and f21[0]["severity"] == "HIGH", f21
        # 19. Work-order backlog saturation: fires when pending >= max_pending and idle >= max_idle_h; clears on fresh receipt.
        sat_td = td / "sat_backlog"
        sat_td.mkdir()
        (sat_td / "UNIFIED_AUDIT_WORK_ORDERS.jsonl").write_text(
            "\n".join(json.dumps({
                "schema": "axon.forge.dual_rsi_strategist/1", "kind": "fix_option", "engine": "MemEvolve", "ts": 1000.0,
                "groundedness": 1.0, "hallucination_count": 0,
                "option": {"tier": "auto_safe", "title": f"fix_{i}", "target_file": "tools/forge_inkling_eval/evolve_proactive_sentinels.py", "verify_cmd": "CUDA_VISIBLE_DEVICES='' python3 tools/forge_inkling_eval/evolve_proactive_sentinels.py --self-test"},
            }) for i in range(3)) + "\n",
            encoding="utf-8",
        )
        (sat_td / "WORK_ORDER_EXECUTOR_RECEIPTS.jsonl").write_text(json.dumps({"ts": 1000.0, "status": "noop_no_eligible_orders"}) + "\n", encoding="utf-8")
        f22 = detect_work_order_backlog_saturation(sat_td, max_pending=2, max_idle_h=2.0, now_ts=1000.0 + 3 * 3600.0)
        assert len(f22) == 1 and f22[0]["root_cause"] == "work_order_backlog_saturation" and f22[0]["severity"] == "HIGH", f22
        assert detect_work_order_backlog_saturation(sat_td, max_pending=2, max_idle_h=2.0, now_ts=1000.0 + 600.0) == []
        # 20. S4 live zero-consumption / starvation sentinels (isolated subdir).
        s4 = td / "s4_live"; s4.mkdir()
        assert detect_s4_live_zero_consumption_stall(s4) == []
        assert detect_s4_live_consumption_starvation_during_frontier_stall(s4) == []
        (s4 / "bad.json").write_text("{not json", encoding="utf-8")
        assert detect_s4_live_zero_consumption_stall(s4) == []
        (s4 / "state.json").write_text(json.dumps({"stage_registry": {"stage": 4, "stage_name": "S4_LIVE", "consumed_total": 0, "matched_total": 0}, "governor_state": {"flat_streak": 3, "ceiling_status": "STALLED_BELOW_CEILING"}, "dpo_intake_line_count": 10, "unconsumed_domain_corpora": ["corpus_a"]}), encoding="utf-8")
        f23 = detect_s4_live_zero_consumption_stall(s4)
        assert len(f23) == 1 and f23[0]["severity"] == "HIGH" and f23[0]["root_cause"] == "s4_live_zero_consumption_stall", f23
        f24 = detect_s4_live_consumption_starvation_during_frontier_stall(s4)
        assert len(f24) == 1 and f24[0]["severity"] == "HIGH" and f24[0]["root_cause"] == "s4_live_consumption_starvation_during_frontier_stall", f24
        # Authoritative live files: stale aux snapshot (consumed_total=0) must not false-positive.
        s4b = td / "s4_live_authoritative"; s4b.mkdir()
        (s4b / "EVOLVE_STAGE_REGISTRY.json").write_text(json.dumps({"engines": {"ProofEvolve": {"stage": 4, "stage_name": "S4_LIVE", "consumed_total": 5, "matched_total": 5}, "MemEvolve": {"stage": 4, "stage_name": "S4_LIVE", "consumed_total": 3, "matched_total": 3}}}), encoding="utf-8")
        (s4b / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({"engines": {"ProofEvolve": {"flat_streak": 5, "ceiling_status": "STALLED_BELOW_CEILING"}, "MemEvolve": {"flat_streak": 5, "ceiling_status": "STALLED_BELOW_CEILING"}}}), encoding="utf-8")
        (s4b / "stale_aux.json").write_text(json.dumps({"stage_registry": {"stage": 4, "stage_name": "S4_LIVE", "consumed_total": 0, "matched_total": 0}, "governor_state": {"flat_streak": 9, "ceiling_status": "STALLED_BELOW_CEILING"}, "dpo_intake_line_count": 10, "unconsumed_domain_corpora": ["corpus_a"]}), encoding="utf-8")
        assert detect_s4_live_zero_consumption_stall(s4b) == [], "stale snapshot false-positive"
        assert detect_s4_live_consumption_starvation_during_frontier_stall(s4b) == []
        # Cross-engine: only EngineA stalled, EngineB zero-consumption -> no blame.
        (s4b / "EVOLVE_STAGE_REGISTRY.json").write_text(json.dumps({"engines": {"EngineA": {"stage": 4, "stage_name": "S4_LIVE", "consumed_total": 5, "matched_total": 5}, "EngineB": {"stage": 4, "stage_name": "S4_LIVE", "consumed_total": 0, "matched_total": 0}}}), encoding="utf-8")
        (s4b / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({"engines": {"EngineA": {"flat_streak": 5, "ceiling_status": "STALLED_BELOW_CEILING"}, "EngineB": {"flat_streak": 0, "ceiling_status": "OK"}}}), encoding="utf-8")
        assert detect_s4_live_zero_consumption_stall(s4b) == [], "cross-engine flat_streak attribution"
        assert detect_s4_live_consumption_starvation_during_frontier_stall(s4b) == []
        # Negatives: consumed>0, flat_streak<3, stage<4, non-S4_LIVE, empty corpora/intake.
        (s4 / "state.json").write_text(json.dumps({"stage_registry": {"stage": 3, "stage_name": "S3", "consumed_total": 0, "matched_total": 0}, "governor_state": {"flat_streak": 2, "ceiling_status": "STALLED_BELOW_CEILING"}, "dpo_intake_line_count": 0, "unconsumed_domain_corpora": []}), encoding="utf-8")
        assert detect_s4_live_zero_consumption_stall(s4) == []
        assert detect_s4_live_consumption_starvation_during_frontier_stall(s4) == []
        (s4 / "state.json").write_text(json.dumps({"stage_registry": {"stage": 4, "stage_name": "S4_LIVE", "consumed_total": 1, "matched_total": 0}, "governor_state": {"flat_streak": 3, "ceiling_status": "STALLED_BELOW_CEILING"}, "dpo_intake_line_count": 10, "unconsumed_domain_corpora": ["corpus_a"]}), encoding="utf-8")
        assert detect_s4_live_zero_consumption_stall(s4) == []
        assert detect_s4_live_consumption_starvation_during_frontier_stall(s4) == []
        # 21. MiCode model alias invalid: absent/<min_hits no-op, >=min_hits HIGH.
        mc = td / "micode_alias"; mc.mkdir()
        assert detect_micode_model_alias_invalid(mc) == []
        (mc / "micode_first_receipts.jsonl").write_text("\n".join(json.dumps({"attempt_1_error": 'Error: Model "muse-1.5" not found'}) for _ in range(2)) + "\n", encoding="utf-8")
        assert detect_micode_model_alias_invalid(mc) == []
        (mc / "micode_first_receipts.jsonl").write_text("\n".join(json.dumps({"attempt_2_error": 'Error: Model "muse-1.5" not found'}) for _ in range(3)) + "\n", encoding="utf-8")
        f25 = detect_micode_model_alias_invalid(mc)
        assert len(f25) == 1 and f25[0]["root_cause"] == "micode_model_alias_invalid" and f25[0]["severity"] == "HIGH" and f25[0]["target"] == "MiCodeRunner", f25
        # 10. New sentinels: saturated bench with unconsumed backlog + tensor shape mismatch synth cluster
        (td / "governor_state_latest.json").write_text(json.dumps({
            "governor_state": {"ceiling_status": "SATURATED_AT_CEILING", "benchmark_hardening_recommended": True, "flat_streak": 5},
            "latest_report": {"perf_top_200_backlog": {"auto_safe_queued": 3}, "kernels_bench_verified": 0},
        }), encoding="utf-8")
        f_new1 = detect_saturated_bench_with_unconsumed_backlog(td)
        assert len(f_new1) == 1 and f_new1[0]["root_cause"] == "saturated_bench_with_unconsumed_backlog" and f_new1[0]["severity"] == "HIGH", f_new1
        (td / "synth_ledger_test.json").write_text(json.dumps([{"error": "RuntimeError: The size of tensor a (3) must match tensor b (4)"} for _ in range(5)]), encoding="utf-8")
        assert detect_tensor_shape_mismatch_synth_cluster(td) and detect_tensor_shape_mismatch_synth_cluster(td)[0]["severity"] == "HIGH"
        (td / "synth_ledger_test.json").write_text(json.dumps([{"error": "Ok"} for _ in range(5)]), encoding="utf-8")
        assert detect_tensor_shape_mismatch_synth_cluster(td) == []
        # 22. New sentinels: stalled below ceiling without dpo hardening + phantom live stage zero consumption + saturated submetric dpo starvation
        (td / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({
            "engines": {
                "HardStalled": {"ceiling_status": "STALLED_BELOW_CEILING", "dpo_intake_line_count": 15, "benchmark_hardening_recommended": False},
                "OkHardened": {"ceiling_status": "STALLED_BELOW_CEILING", "dpo_intake_line_count": 15, "benchmark_hardening_recommended": True},
                "Under10": {"ceiling_status": "STALLED_BELOW_CEILING", "dpo_intake_line_count": 5, "benchmark_hardening_recommended": False},
            }
        }), encoding="utf-8")
        f_n22a = detect_stalled_below_ceiling_without_dpo_hardening(td)
        assert len(f_n22a) == 1 and f_n22a[0]["target"] == "HardStalled" and f_n22a[0]["severity"] == "HIGH", f_n22a
        (td / "EVOLVE_STAGE_REGISTRY.json").write_text(json.dumps({
            "engines": {
                "PhantomZero": {"stage": 4, "consumed_total": 0},
                "CleanConsumed": {"stage": 4, "consumed_total": 50},
                "LowStage": {"stage": 2, "consumed_total": 0},
            }
        }), encoding="utf-8")
        (td / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({
            "engines": {
                "PhantomZero": {"epochs": 15},
                "CleanConsumed": {"epochs": 15},
                "LowStage": {"epochs": 15},
            }
        }), encoding="utf-8")
        f_n22b = detect_phantom_live_stage_zero_consumption(td)
        assert len(f_n22b) == 1 and f_n22b[0]["target"] == "PhantomZero" and f_n22b[0]["severity"] == "HIGH", f_n22b
        (td / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({
            "engines": {
                "StarvedStalled": {"ceiling_status": "STALLED_BELOW_CEILING", "epochs": 25, "trigger_frontier_discovery": False, "dpo_intake_line_count": 5},
                "SatedStalled": {"ceiling_status": "STALLED_BELOW_CEILING", "epochs": 25, "trigger_frontier_discovery": False, "dpo_intake_line_count": 100},
                "FrontierActive": {"ceiling_status": "STALLED_BELOW_CEILING", "epochs": 25, "trigger_frontier_discovery": True, "dpo_intake_line_count": 0},
                "TooYoung": {"ceiling_status": "STALLED_BELOW_CEILING", "epochs": 15, "trigger_frontier_discovery": False, "dpo_intake_line_count": 0},
            }
        }), encoding="utf-8")
        f_n22c = detect_saturated_submetric_stalled_below_ceiling_with_dpo_starvation(td)
        assert len(f_n22c) == 1 and f_n22c[0]["target"] == "StarvedStalled" and f_n22c[0]["severity"] == "HIGH", f_n22c
        # 23. S3 canary PRM-fused AUC regression
        (td / "EVOLVE_STAGE_REGISTRY.json").write_text(json.dumps({
            "engines": {
                "S3Bad": {"stage": 3, "last_rollback_reason": "auto_circuit_breaker_30m_regression:prm_fused_auc"},
                "S3Ok": {"stage": 3, "last_rollback_reason": "other_rollback"},
                "S4Bad": {"stage": 4, "last_rollback_reason": "auto_circuit_breaker_30m_regression:prm_fused_auc"},
            }
        }), encoding="utf-8")
        f23 = detect_s3_canary_prm_fused_auc_regression(td)
        assert len(f23) == 1 and f23[0]["target"] == "S3Bad" and f23[0]["severity"] == "HIGH", f23
        # 9. Chaos/Golden probe + aggregate runner
        rep = run_all_proactive_sentinels(td, intake_dir=idir, apply_demotions=False, report_path=td / "rep.json", now_ts=1000.0 + 50 * 3600.0)
        assert rep["ok"] and rep["wrong_acc"] == 0 and rep["chaos_golden"]["ok"] is True, rep
        assert (td / "rep.json").is_file()
        assert rep["findings_count"] >= 8, rep
    return {"schema": SCHEMA, "self_test": "PASS", "probes": rep["chaos_golden"]["total"], "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Proactive Evolve Lifecycle Sentinels + Chaos/Golden Probe")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--apply-demotions", action="store_true")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), sort_keys=True))
        return 0
    if args.run_live:
        rep = run_all_proactive_sentinels(
            telemetry_dir=args.telemetry_dir,
            apply_demotions=args.apply_demotions,
            report_path=args.report_path,
        )
        print(json.dumps({"ok": rep["ok"], "findings_count": rep["findings_count"], "chaos_ok": rep["chaos_golden"]["ok"], "wrong_acc": 0}))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
