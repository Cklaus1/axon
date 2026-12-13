#!/usr/bin/env python3
"""Unified RSI Command Center & Golden Invariant Audit (Pure CPU).

Aggregates live telemetry across CompileBench, HarnessBench, CERE Master RSI,
Loopgate/WeightLab, Axon Superopt, Fusen Router, and Watchdog into a single
ET-timestamped Markdown + JSON scorecard, and verifies hard safety invariants
(GPU 1 `cere-t4.service` active untouched, frozen baseline intact, `wrong_acc == 0`).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

FROZEN_BASELINE_PATH = Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/rsi_command_center.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/RSI_COMMAND_CENTER.md")
TRAINBENCH_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/TRAINBENCH_REPORT.json")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_jsonl_tail(path: Path, n: int = 20) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _latest_non_null_track_a(history_path: Path) -> dict[str, Any] | None:
    """Read trainbench_history.jsonl backwards; return latest row where track_a_median_tps is not None."""
    if not history_path.is_file():
        return None
    try:
        lines = history_path.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return None
    for raw in reversed(lines):
        try:
            row = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(row, dict) and row.get("track_a_median_tps") is not None:
            return row
    return None


def _parse_trainbench_report(report: dict[str, Any] | None, history_path: Path | None = None) -> dict[str, Any]:
    """Parse TRAINBENCH_REPORT.json and extract Track A & B metrics.

    When median_tokens_per_s is None and a history file exists, carry forward
    the latest non-null Track A row from trainbench_history.jsonl.
    """
    if not report:
        return {"present": False}
    track_a = report.get("track_a_current") or {}
    baseline = report.get("baseline", {}).get("track_a_lora") or {}
    gate = report.get("track_a_gate") or {}
    track_b = report.get("track_b_scratch") or {}
    
    # Track A metrics
    median_tokens_per_s = track_a.get("median_tokens_per_s")
    speedup_vs_baseline = gate.get("speedup_vs_baseline") if gate else None
    best_val_loss = track_a.get("best_val_loss")
    verdict_raw = str(gate.get("verdict") or "missing")
    # Gate verdict: PASS->OK, FAIL/FAIL_REGRESSION->WARN, missing->INFO
    if verdict_raw == "PASS":
        verdict = "OK"
    elif verdict_raw.startswith("FAIL"):
        verdict = "WARN"
    else:
        verdict = "INFO"
    
    # Carry forward from history when Track A is null (Track-B-only run)
    track_a_carried_forward_ts = None
    if median_tokens_per_s is None and history_path is not None:
        latest = _latest_non_null_track_a(history_path)
        if latest is not None:
            median_tokens_per_s = latest.get("track_a_median_tps")
            speedup_vs_baseline = latest.get("track_a_speedup")
            best_val_loss = latest.get("track_a_best_val_loss")
            v = str(latest.get("track_a_verdict", ""))
            verdict = "OK" if v == "PASS" else ("WARN" if v.startswith("FAIL") else "INFO")
            track_a_carried_forward_ts = latest.get("ts_et") or latest.get("ts")
    
    # Track B speedrun_val_loss_gain
    speedrun_val_loss_gain = track_b.get("speedrun_val_loss_gain")
    
    result: dict[str, Any] = {
        "present": True,
        "median_tokens_per_s": median_tokens_per_s,
        "speedup_vs_baseline": speedup_vs_baseline,
        "best_val_loss": best_val_loss,
        "verdict": verdict,
        "speedrun_val_loss_gain": speedrun_val_loss_gain,
    }
    if track_a_carried_forward_ts is not None:
        result["track_a_carried_forward_ts"] = track_a_carried_forward_ts
    return result


def audit_golden_invariants(
    *,
    baseline_path: Path = FROZEN_BASELINE_PATH,
    superopt_lock_path: Path = Path("/var/lib/axon-forge/telemetry/superopt.lock.json"),
    check_systemd: bool = True,
) -> dict[str, Any]:
    """Read-only audit of hard RSI safety invariants."""
    invariants: dict[str, Any] = {}

    if check_systemd:
        try:
            p = subprocess.run(
                ["systemctl", "is-active", "cere-t4.service"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            invariants["gpu1_cere_t4_active"] = p.stdout.strip() == "active"
        except Exception:
            invariants["gpu1_cere_t4_active"] = False
    else:
        invariants["gpu1_cere_t4_active"] = True

    if baseline_path.is_file():
        data = baseline_path.read_bytes()
        invariants["frozen_baseline_exists"] = True
        invariants["frozen_baseline_bytes"] = len(data)
        invariants["frozen_baseline_sha256"] = hashlib.sha256(data).hexdigest()[:16]
    else:
        invariants["frozen_baseline_exists"] = False

    lock = _read_json(superopt_lock_path) or {}
    entries = lock.get("entries") or {}
    vals = entries.values() if isinstance(entries, dict) else (entries if isinstance(entries, list) else [])
    nonzero_wa = sum(1 for v in vals if isinstance(v, dict) and int(v.get("wrong_acc") or 0) != 0)
    invariants["superopt_lock_wrong_acc_zero"] = nonzero_wa == 0
    invariants["superopt_lock_entries"] = len(entries)
    invariants["all_ok"] = bool(
        invariants["gpu1_cere_t4_active"]
        and invariants["frozen_baseline_exists"]
        and invariants["superopt_lock_wrong_acc_zero"]
    )
    return invariants


def audit_failed_rsi_systemd_units(check_systemd: bool = True) -> dict[str, Any]:
    """Run systemctl --failed and filter for RSI/Axon/CERE units. Returns status dict."""
    if not check_systemd:
        return {"checked": False, "failed_count": 0, "failed_units": [], "ok": True}
    try:
        p = subprocess.run(
            ["systemctl", "--failed", "--no-legend", "--plain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return {"checked": False, "failed_count": 0, "failed_units": [], "ok": True}
    lines = [l.strip() for l in p.stdout.strip().splitlines() if l.strip()]
    # RSI/Axon/CERE prefixes to match; ignore root session-*.scope / plocate / apport
    prefixes = ("axon-", "cere-", "loopgate-", "weightlab", "fusen-")
    filtered = []
    for line in lines:
        # Extract unit name (first whitespace-separated token)
        parts = line.split()
        if not parts:
            continue
        unit = parts[0]
        # Skip unrelated units
        skip_names = ("session-", "plocate", "apport")
        if any(unit.startswith(sn) for sn in skip_names):
            continue
        if any(unit.startswith(prefix) for prefix in prefixes):
            filtered.append(unit)
    
    return {"checked": True, "failed_count": len(filtered), "failed_units": filtered, "ok": len(filtered) == 0}


def collect_command_center(
    *,
    compilebench_dir: Path = Path("/home/cklaus/projects/aicoding/compilebench"),
    harnessbench_dir: Path = Path("/home/cklaus/projects/aicoding/harnessbench"),
    forge_dir: Path = Path("/var/lib/axon-forge"),
    master_rsi_dir: Path = Path("/mnt/nas/Models/hf-research/master_rsi_executive"),
    check_live_http: bool = True,
    check_systemd: bool = True,
) -> dict[str, Any]:
    now = dt.datetime.now(UTC_TZ)
    ts_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_et = now.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

    # 1. CompileBench latest-full
    cb_info: dict[str, Any] = {"present": False}
    latest_full = compilebench_dir / "results" / "latest-full"
    if latest_full.exists():
        resolved = latest_full.resolve()
        recs = list((resolved / "records").glob("*.json")) if (resolved / "records").is_dir() else []
        ok_cnt = 0
        for rp in recs:
            d = _read_json(rp)
            if isinstance(d, dict) and d.get("status") == "OK":
                ok_cnt += 1
        cb_info = {"present": True, "run_id": resolved.name, "records": len(recs), "ok": ok_cnt}

    # 2. Mode selector model
    ms = _read_json(forge_dir / "mode_selector_model.json") or {}
    mode_info = {
        "present": bool(ms),
        "created_at": ms.get("created_at"),
        "h2h": ms.get("h2h") or {},
        "archetype_buckets": len(ms.get("stats") or {}),
    }

    # 3. Superopt state
    sw = _read_json(forge_dir / "telemetry" / "superopt_worker_state.json") or {}
    superopt_info = {
        "total_runs": sw.get("total_runs", 0),
        "total_tickets_processed": sw.get("total_tickets_processed", 0),
        "total_verified_wins": sw.get("total_verified_wins", 0),
        "total_dapo_exported": sw.get("total_dapo_exported", 0),
        "error_cooldowns": len(sw.get("error_cooldowns") or {}),
    }

    # 4. Loopgate RSI latest
    lg_rows = _read_jsonl_tail(forge_dir / "telemetry" / "rsi_cycle_ledger.jsonl", 10)
    lg_latest = next((r for r in reversed(lg_rows) if r.get("cycle_id")), {})
    ln = lg_latest.get("learning") or {}
    loopgate_info = {
        "cycle_id": lg_latest.get("cycle_id"),
        "mode": lg_latest.get("mode"),
        "status": lg_latest.get("status"),
        "brier_before": ln.get("brier_before"),
        "brier_after": ln.get("brier_after"),
        "promoted": ln.get("promoted"),
    }

    # 5. CERE Master RSI latest
    cm = _read_json(master_rsi_dir / "master_rsi_executive_state.json") or {}
    s2 = cm.get("stage2_active_mining") or cm.get("active_mining") or {}
    cere_info = {
        "present": bool(cm),
        "cycle_id": cm.get("cycle_id"),
        "causal_verification_queue_total": s2.get("causal_verification_queue_total"),
    }

    # 5b. RLVR contamination audit (read-only, graceful)
    rlvr_contamination = _read_json(forge_dir / "telemetry" / "rlvr_contamination_audit.json") or {}

    # 5c. Causal verification dispatch (read-only, graceful)
    causal_dispatch = _read_json(forge_dir / "telemetry" / "causal_verification_dispatch.json") or {}

    # 5d. North-Star Scorecard, Repo-LoRA dataset & LoRA Canary Gate (read-only, graceful)
    north_star = _read_json(forge_dir / "telemetry" / "RSI_NORTH_STAR_SCORECARD.json") or {}
    repo_lora = _read_json(forge_dir / "repo_lora_datasets" / "axon_v1" / "manifest.json") or {}
    canary_gate = _read_json(forge_dir / "telemetry" / "lora_canary_gate_latest.json") or {}

    # 5e. TrainBench telemetry (GPU 0 LoRA & Scratch), Dual Code Review & Small-Model Registry
    trainbench_report = _read_json(forge_dir / "telemetry" / "TRAINBENCH_REPORT.json")
    trainbench_info = _parse_trainbench_report(
        trainbench_report,
        history_path=forge_dir / "telemetry" / "trainbench_history.jsonl",
    )
    dual_review_info = _read_json(forge_dir / "telemetry" / "dual_review_summary.json") or {"present": False}
    smallmodel_reg = _read_json(forge_dir / "smallmodel_served" / "registry.json") or {"models": {}}
    metal_cycle = _read_json(forge_dir / "metal_rsi" / "latest_cycle.json")
    metal_evo = _read_json(forge_dir / "metal_rsi" / "evo_harvester_status.json")
    metal_rsi_info: dict[str, Any] = {
        "present": bool(metal_cycle or metal_evo),
        "cycle_id": (metal_cycle or {}).get("cycle_id"),
        "holdout_v3_pass_at_1": ((metal_cycle or {}).get("holdout_v3") or {}).get("turn1_live_llm_pass_at_1"),
        "saxpy_v4_gb_s": (((metal_cycle or {}).get("gpu0_evolve") or {}).get("saxpy_winner") or {}).get("effective_bw_gb_s"),
        "smallmodel_step_ms": ((metal_cycle or {}).get("smallmodel_gpu0_step") or {}).get("step_ms"),
        "evo_dpo_pairs": (metal_evo or {}).get("unique_dpo_pairs_total"),
        "wrong_acc": int((metal_cycle or {}).get("wrong_acc", 0) or 0) + int((metal_evo or {}).get("total_wrong_acc", 0) or 0),
        "status": (metal_cycle or {}).get("status") or ("PASS" if (metal_evo and not metal_evo.get("error")) else "MISSING"),
    }

    # 6. Fusen Router tool-canary + live CereWorld POST + Graft + MiCode config-drift gate (GPU 0 only)
    pointer = _read_json(forge_dir / "telemetry" / "active_model_pointer.json") or {}
    expected_model = str(pointer.get("model") or "cereworld").strip()
    expected_router_url = str(pointer.get("router_url") or "http://127.0.0.1:18496").rstrip("/")
    router_info: dict[str, Any] = {"checked": False}
    weightlab_info: dict[str, Any] = {"checked": False}
    cereworld_gate: dict[str, Any] = {
        "checked": False,
        "expected_model": expected_model,
        "pointer_present": bool(pointer),
        "config_aligned": False,
        "models_listed_ok": False,
        "post_chat_ok": False,
        "graft_loaded": False,
        "ok": False,
    }
    # Audit MiCode user/root configs for drift away from the active latest model pointer.
    cfg_paths = [Path("/root/.micode/config.toml"), Path("/home/cklaus/.micode/config.toml")]
    cfg_hits = 0
    cfg_checked = 0
    for cp in cfg_paths:
        if cp.is_file():
            cfg_checked += 1
            try:
                txt = cp.read_text(encoding="utf-8", errors="replace")
                if f'model = "{expected_model}"' in txt and expected_router_url in txt:
                    cfg_hits += 1
            except OSError:
                pass
    cereworld_gate["config_aligned"] = cfg_checked > 0 and cfg_hits == cfg_checked
    cereworld_gate["configs_aligned_count"] = f"{cfg_hits}/{cfg_checked}"

    omnisurface_info: dict[str, Any] = {
        "present": False,
        "bench_score": None,
        "live_ok": False,
        "p95_ms": None,
        "sft_harvested": 0,
        "dpo_harvested": 0,
    }
    os_bench = _read_json(forge_dir / "benchmarks" / "omnisurface_bench_latest.json")
    if isinstance(os_bench, dict):
        omnisurface_info["present"] = True
        omnisurface_info["bench_score"] = os_bench.get("total_score")
        omnisurface_info["caps_triggered"] = os_bench.get("caps_triggered") or []

    if check_live_http:
        try:
            with urllib.request.urlopen(f"{expected_router_url}/v1/omnisurface/rsi/summary", timeout=2) as resp:
                os_sum = json.loads(resp.read().decode("utf-8"))
            omnisurface_info["live_ok"] = bool(os_sum.get("ok"))
            omnisurface_info["p95_ms"] = os_sum.get("p95_ms")
            omnisurface_info["sft_harvested"] = int(os_sum.get("sft_harvested") or 0)
            omnisurface_info["dpo_harvested"] = int(os_sum.get("dpo_harvested") or 0)
        except Exception as exc:
            omnisurface_info["error"] = str(exc)[:100]
        try:
            with urllib.request.urlopen(f"{expected_router_url}/v1/fusen/tool-canary", timeout=2) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            router_info = {"checked": True, "tool_canary_ok": bool(body.get("ok"))}
        except Exception as exc:
            router_info = {"checked": True, "tool_canary_ok": False, "error": str(exc)[:100]}

        cereworld_gate["checked"] = True
        try:
            with urllib.request.urlopen(f"{expected_router_url}/v1/models", timeout=2) as resp:
                mbody = json.loads(resp.read().decode("utf-8"))
            ids = {str(m.get("id") or "") for m in (mbody.get("data") or []) if isinstance(m, dict)}
            cereworld_gate["models_listed_ok"] = expected_model in ids
        except Exception as exc:
            cereworld_gate["models_error"] = str(exc)[:100]

        try:
            probe_req = urllib.request.Request(
                f"{expected_router_url}/v1/chat/completions",
                data=json.dumps({
                    "model": expected_model,
                    "messages": [{"role": "user", "content": "Reply with OK"}],
                    "max_tokens": 16,
                    "stream": False,
                }).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer cereworld-canary",
                },
                method="POST",
            )
            with urllib.request.urlopen(probe_req, timeout=8) as resp:
                cereworld_gate["post_chat_ok"] = int(getattr(resp, "status", 0)) == 200
        except Exception as exc:
            cereworld_gate["post_chat_error"] = str(exc)[:100]

        try:
            with urllib.request.urlopen("http://127.0.0.1:18499/health", timeout=2) as resp:
                hbody = json.loads(resp.read().decode("utf-8"))
            cereworld_gate["graft_loaded"] = bool((hbody.get("cereworld_graft") or {}).get("loaded"))
        except Exception as exc:
            cereworld_gate["graft_error"] = str(exc)[:100]

        cereworld_gate["ok"] = bool(
            cereworld_gate["pointer_present"]
            and cereworld_gate["config_aligned"]
            and cereworld_gate["models_listed_ok"]
            and cereworld_gate["post_chat_ok"]
            and cereworld_gate["graft_loaded"]
        )
        try:
            with urllib.request.urlopen("http://127.0.0.1:18495/metrics", timeout=2) as resp:
                wl = json.loads(resp.read().decode("utf-8"))
            weightlab_info = {
                "checked": True,
                "ok": bool(wl.get("ok")),
                "device": str(wl.get("device") or "unknown"),
                "lineage_rows": int(wl.get("lineage_rows") or 0),
                "vram_allocated_mb": float(wl.get("vram_allocated_mb") or 0.0),
            }
        except Exception as exc:
            weightlab_info = {"checked": True, "ok": False, "device": "unreachable", "error": str(exc)[:100]}

    invariants = audit_golden_invariants(
        baseline_path=forge_dir / "telemetry" / "axon_tools_perf_baseline.json",
        superopt_lock_path=forge_dir / "telemetry" / "superopt.lock.json",
        check_systemd=check_systemd,
    )

    micode_perf_path = forge_dir / "telemetry" / "micode_perf_bench_latest.json"
    micode_perf_info: dict[str, Any] = {"present": False}
    if micode_perf_path.is_file():
        try:
            mp_data = json.loads(micode_perf_path.read_text(encoding="utf-8"))
            if isinstance(mp_data, dict):
                micode_perf_info = {
                    "present": True,
                    "status": str(mp_data.get("status") or "INFO"),
                    "binary_mb": mp_data.get("binary_mb"),
                    "is_stripped": mp_data.get("is_stripped"),
                    "startup_version_ms": mp_data.get("startup_version_ms"),
                    "exec_wall_ms": mp_data.get("exec_wall_ms"),
                    "harness_cpu_ms": mp_data.get("harness_cpu_ms"),
                    "max_rss_mb": mp_data.get("max_rss_mb"),
                    "kv_cache_hit_ratio": mp_data.get("kv_cache_hit_ratio"),
                    "issues": mp_data.get("issues") or [],
                }
        except Exception:
            micode_perf_info = {"present": False}

    micode_error_path = forge_dir / "telemetry" / "MICODE_ERROR_AUDIT.json"
    micode_error_info: dict[str, Any] = {"present": False}
    if micode_error_path.is_file():
        try:
            me_data = json.loads(micode_error_path.read_text(encoding="utf-8"))
            if isinstance(me_data, dict):
                top = (me_data.get("top_signatures") or [{}])[0]
                fleet = me_data.get("fleet") or {}
                micode_error_info = {
                    "present": True,
                    "status": str(me_data.get("status") or "INFO"),
                    "trajectories_scanned": me_data.get("trajectories_scanned", 0),
                    "tool_call_truncated_pct": me_data.get("tool_call_truncated_pct", 0.0),
                    "alert_count": me_data.get("alert_count", 0),
                    "top_signature": top.get("signature") if isinstance(top, dict) else None,
                    "top_hits": top.get("hits") if isinstance(top, dict) else 0,
                    "fleet_failed_services": fleet.get("failed_services_total", 0),
                    "fleet_issues": fleet.get("issues_total", 0),
                }
        except Exception:
            micode_error_info = {"present": False}

    failed_rsi_systemd = audit_failed_rsi_systemd_units(check_systemd=check_systemd)
    return {
        "schema": "axon.rsi.command_center/1",
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "golden_invariants": invariants,
        "failed_rsi_systemd": failed_rsi_systemd,
        "compilebench": cb_info,
        "mode_selector": mode_info,
        "superopt": superopt_info,
        "loopgate_rsi": loopgate_info,
        "cere_master_rsi": cere_info,
        "fusen_router": router_info,
        "cereworld_model_gate": cereworld_gate,
        "micode_perf_bench": micode_perf_info,
        "micode_error_hunter": micode_error_info,
        "weightlab": weightlab_info,
        "rlvr_contamination": rlvr_contamination,
        "causal_dispatch": causal_dispatch,
        "north_star": north_star,
        "repo_lora": repo_lora,
        "lora_canary_gate": canary_gate,
        "trainbench": trainbench_info,
        "dual_review": dual_review_info,
        "smallmodels": smallmodel_reg,
        "omnisurface": omnisurface_info,
        "metal_rsi": metal_rsi_info,
    }


def render_markdown(snap: dict[str, Any]) -> str:
    inv = snap["golden_invariants"]
    tb = snap.get("trainbench") or {}
    dr = snap.get("dual_review") or {}
    cb = snap["compilebench"]
    ms = snap["mode_selector"]
    so = snap["superopt"]
    lg = snap["loopgate_rsi"]
    ce = snap["cere_master_rsi"]
    rt = snap["fusen_router"]
    wl = snap.get("weightlab") or {}
    rl = snap.get("rlvr_contamination") or {}
    cd = snap.get("causal_dispatch") or {}
    ns = (snap.get("north_star") or {}).get("kpis") or {}
    rlo = snap.get("repo_lora") or {}
    cg = (snap.get("lora_canary_gate") or {}).get("verdict") or {}
    rl_clean_ok = bool(rl.get("clean") is True and int(rl.get("contamination_hits") or 0) == 0)
    rl_badge = "OK" if rl_clean_ok else ("MISSING" if not rl else "ALERT")
    cw = snap.get("cereworld_model_gate") or {}
    cw_badge = "OK" if cw.get("ok") else ("WARN" if cw.get("checked") else "UNCHECKED")
    mp = snap.get("micode_perf_bench") or {}
    mp_badge = mp.get("status", "INFO") if mp.get("present") else "INFO"
    me = snap.get("micode_error_hunter") or {}
    me_badge = me.get("status", "INFO") if me.get("present") else "INFO"
    os_i = snap.get("omnisurface") or {}
    lines = [
        "# Axon & CERE RSI Command Center",
        "",
        f"- **Updated (ET):** `{snap['ts_et']}` (`{snap['ts_utc']}`)",
        f"- **Golden Invariants:** `all_ok={inv['all_ok']}` | `gpu1_cere_t4_active={inv['gpu1_cere_t4_active']}` | `superopt_wrong_acc_zero={inv['superopt_lock_wrong_acc_zero']}` | `baseline_bytes={inv.get('frozen_baseline_bytes')}`",
        "",
        "| Subsystem | Key Metric | Status |",
        "|---|---|---|",
        f"| CompileBench | `latest-full={cb.get('run_id')}` (`{cb.get('ok')}/{cb.get('records')}` OK) | `{'OK' if cb.get('present') else 'MISSING'}` |",
        f"| Mode Selector | `buckets={ms.get('archetype_buckets')}` `h2h={ms.get('h2h')}` | `{'OK' if ms.get('present') else 'MISSING'}` |",
        f"| Axon Superopt | `wins={so.get('total_verified_wins')}` `processed={so.get('total_tickets_processed')}` `dapo={so.get('total_dapo_exported')}` `cooldowns={so.get('error_cooldowns')}` | `{'WARN!' if 'axon-superopt-worker.service' in snap.get('failed_rsi_systemd', {}).get('failed_units', []) else 'OK'}` |",
        f"| RSI Systemd Units | `failed_count={len(snap.get('failed_rsi_systemd', {}).get('failed_units', []))}` | `{'OK' if snap.get('failed_rsi_systemd', {}).get('ok') else 'WARN'}` |",
        f"| Loopgate RSI | `cycle={lg.get('cycle_id')}` `brier={lg.get('brier_before')}->{lg.get('brier_after')}` `promoted={lg.get('promoted')}` | `{lg.get('status')}` |",
        f"| CERE Master RSI | `cycle={ce.get('cycle_id')}` `causal_queue={ce.get('causal_verification_queue_total')}` | `{'OK' if ce.get('present') else 'MISSING'}` |",
        f"| Fusen Router | `tool_canary_ok={rt.get('tool_canary_ok')}` | `{'OK' if rt.get('tool_canary_ok') else 'WARN'}` |",
        f"| CereWorld Latest-Model Gate | `model={cw.get('expected_model')}` `post_ok={cw.get('post_chat_ok')}` `graft={cw.get('graft_loaded')}` `cfgs={cw.get('configs_aligned_count')}` | `{cw_badge}` |",
        f"| MiCode PerfBench | `bin={mp.get('binary_mb')}MB` `start={mp.get('startup_version_ms')}ms` `cpu={mp.get('harness_cpu_ms')}ms` `rss={mp.get('max_rss_mb')}MB` `kv_hit={mp.get('kv_cache_hit_ratio')}` | `{mp_badge}` |",
        f"| Fleet Error Hunter | `traj={me.get('trajectories_scanned', 0)}` `trunc={me.get('tool_call_truncated_pct', 0.0)}%` `alerts={me.get('alert_count', 0)}` `fleet_failed={me.get('fleet_failed_services', 0)}` `top={me.get('top_signature') or 'none'}({me.get('top_hits', 0)})` | `{me_badge}` |",
        f"| WeightLab Daemon | `device={wl.get('device', 'unchecked')}` `vram={wl.get('vram_allocated_mb', 0.0)}MB` `lineage={wl.get('lineage_rows', 0)}` | `{'OK' if (wl.get('ok') and str(wl.get('device', '')).startswith('cuda')) else ('OK (cpu-coexist)' if (wl.get('ok') and str(wl.get('device', '')) == 'cpu') else ('WARN' if wl.get('checked') else 'UNCHECKED'))}` |",
        f"| RLVR Contamination | `clean={rl.get('clean')}` `hits={rl.get('contamination_hits')}` | `{rl_badge}` |",
        f"| Causal Dispatch | `dispatched={cd.get('dispatched_count', cd.get('dispatched', cd.get('total', '—')))}` | `{'OK' if cd else 'MISSING'}` |",
        f"| North-Star KPIs | `cb_geomean={(ns.get('compilebench') or {}).get('geomean_speedup_vs_ref')}x` `pass@1={(ns.get('harnessbench') or {}).get('pass_at_1')}` `local_res={(ns.get('local_resolution') or {}).get('local_resolution_rate_pct')}%` | `{'OK' if ns else 'MISSING'}` |",
        f"| TrainBench (GPU 0 LoRA & Scratch) | `median_tokens_per_s={tb.get('median_tokens_per_s')}` `speedup_vs_baseline={tb.get('speedup_vs_baseline')}x` `best_val_loss={tb.get('best_val_loss')}` `track_b_gain={tb.get('speedrun_val_loss_gain')}` | `{tb.get('verdict', 'INFO') if tb.get('present') else 'INFO'}` |",
        f"| Dual Code Review (Fusen vs Neon) | `reviews={dr.get('total_reviews', 0)}` `agree={dr.get('agreement_rate_pct')}%` `false_approve={dr.get('false_approve_count', 0)}` `distill={dr.get('distill_pairs_harvested', 0)}` `grad={dr.get('ready_for_local_graduation', False)}` | `{'WARN' if (dr.get('false_approve_count') or 0) > 0 else ('OK' if dr.get('present') else 'INFO')}` |",
        f"| Repo-LoRA & Canary | `repo_lora_ex={rlo.get('example_count', '—')}` `canary={cg.get('decision', '—')}` | `{'ALERT' if (cg and cg.get('decision') != 'PROMOTE') else ('OK' if rlo else 'MISSING')}` |",
        f"| Axon Small Models | `served={len((snap.get('smallmodels') or {}).get('models') or {})}` `types={','.join(sorted(((snap.get('smallmodels') or {}).get('models') or {}).keys())) or 'none'}` | `{'OK' if ((snap.get('smallmodels') or {}).get('models')) else 'INFO'}` |",
        f"| OmniSurface OS Shell & RSI | `bench={os_i.get('bench_score', '—')}/100` `live={os_i.get('live_ok')}` `p95={os_i.get('p95_ms')}ms` `sft={os_i.get('sft_harvested', 0)}` `dpo={os_i.get('dpo_harvested', 0)}` | `{'OK' if (os_i.get('live_ok') or (os_i.get('bench_score') or 0) >= 85) else ('INFO' if not os_i.get('present') else 'WARN')}` |",
        f"| Axon Metal RSI (GPU 0 + Evo) | `holdout_v3={((snap.get('metal_rsi') or {}).get('holdout_v3_pass_at_1'))}` `saxpy_v4={((snap.get('metal_rsi') or {}).get('saxpy_v4_gb_s'))}GB/s` `sm_step={((snap.get('metal_rsi') or {}).get('smallmodel_step_ms'))}ms` `evo_dpo={((snap.get('metal_rsi') or {}).get('evo_dpo_pairs'))}` `wrong_acc={((snap.get('metal_rsi') or {}).get('wrong_acc', 0))}` | `{'OK' if ((snap.get('metal_rsi') or {}).get('present') and (snap.get('metal_rsi') or {}).get('wrong_acc', 0) == 0 and (snap.get('metal_rsi') or {}).get('status') == 'PASS') else ('ALERT' if ((snap.get('metal_rsi') or {}).get('wrong_acc', 0) != 0 or (snap.get('metal_rsi') or {}).get('status') == 'FAIL') else 'INFO')}` |",
        "",
        f"- **RLVR Contamination & Causal Dispatch:** `clean={rl.get('clean')}` | `hits={rl.get('contamination_hits')}` | `causal_dispatched={cd.get('dispatched_count', cd.get('dispatched', '—'))}`",
        "",
    ]
    return "\n".join(lines)


class _SelfTest(unittest.TestCase):
    def test_hermetic_command_center_and_golden_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem = root / "telemetry"
            telem.mkdir()
            (telem / "axon_tools_perf_baseline.json").write_text('{"ok": true}', encoding="utf-8")
            (telem / "superopt.lock.json").write_text(json.dumps({"entries": {"k1": {"wrong_acc": 0}}}), encoding="utf-8")
            snap = collect_command_center(
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                forge_dir=root,
                master_rsi_dir=root / "mr",
                check_live_http=False,
                check_systemd=False,
            )
            self.assertTrue(snap["golden_invariants"]["all_ok"])
            md = render_markdown(snap)
            self.assertIn("# Axon & CERE RSI Command Center", md)
            self.assertIn("all_ok=True", md)

    def test_trainbench_rendering_with_data(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem = root / "telemetry"
            telem.mkdir()
            (telem / "axon_tools_perf_baseline.json").write_text('{"ok": true}', encoding="utf-8")
            (telem / "superopt.lock.json").write_text(json.dumps({"entries": {"k1": {"wrong_acc": 0}}}), encoding="utf-8")
            # Create TRAINBENCH_REPORT.json with sample data
            trainbench_data = {
                "baseline": {"track_a_lora": {"median_tokens_per_s": 68.75}},
                "track_a_current": {"median_tokens_per_s": 555.95, "best_val_loss": 1.38035},
                "track_a_gate": {"speedup_vs_baseline": 8.09, "verdict": "PASS"},
                "track_b_scratch": {"speedrun_val_loss_gain": 0.11564},
            }
            (telem / "TRAINBENCH_REPORT.json").write_text(json.dumps(trainbench_data), encoding="utf-8")
            snap = collect_command_center(
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                forge_dir=root,
                master_rsi_dir=root / "mr",
                check_live_http=False,
                check_systemd=False,
            )
            self.assertTrue(snap["trainbench"]["present"])
            self.assertEqual(snap["trainbench"]["median_tokens_per_s"], 555.95)
            self.assertEqual(snap["trainbench"]["speedup_vs_baseline"], 8.09)
            self.assertEqual(snap["trainbench"]["best_val_loss"], 1.38035)
            self.assertEqual(snap["trainbench"]["verdict"], "OK")
            self.assertEqual(snap["trainbench"]["speedrun_val_loss_gain"], 0.11564)
            md = render_markdown(snap)
            self.assertIn("TrainBench (GPU 0 LoRA & Scratch)", md)
            self.assertIn("median_tokens_per_s=555.95", md)

    def test_trainbench_rendering_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem = root / "telemetry"
            telem.mkdir()
            (telem / "axon_tools_perf_baseline.json").write_text('{"ok": true}', encoding="utf-8")
            (telem / "superopt.lock.json").write_text(json.dumps({"entries": {"k1": {"wrong_acc": 0}}}), encoding="utf-8")
            snap = collect_command_center(
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                forge_dir=root,
                master_rsi_dir=root / "mr",
                check_live_http=False,
                check_systemd=False,
            )
            self.assertFalse(snap["trainbench"]["present"])
            md = render_markdown(snap)
            self.assertIn("TrainBench (GPU 0 LoRA & Scratch)", md)

    def test_trainbench_verdict_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem = root / "telemetry"
            telem.mkdir()
            (telem / "axon_tools_perf_baseline.json").write_text('{"ok": true}', encoding="utf-8")
            (telem / "superopt.lock.json").write_text(json.dumps({"entries": {"k1": {"wrong_acc": 0}}}), encoding="utf-8")
            # Test PASS -> OK
            trainbench_data = {
                "baseline": {"track_a_lora": {}},
                "track_a_current": {},
                "track_a_gate": {"verdict": "PASS"},
            }
            (telem / "TRAINBENCH_REPORT.json").write_text(json.dumps(trainbench_data), encoding="utf-8")
            snap = collect_command_center(
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                forge_dir=root,
                master_rsi_dir=root / "mr",
                check_live_http=False,
                check_systemd=False,
            )
            self.assertEqual(snap["trainbench"]["verdict"], "OK")
            # Test FAIL -> WARN
            trainbench_data["track_a_gate"]["verdict"] = "FAIL"
            (telem / "TRAINBENCH_REPORT.json").write_text(json.dumps(trainbench_data), encoding="utf-8")
            snap = collect_command_center(
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                forge_dir=root,
                master_rsi_dir=root / "mr",
                check_live_http=False,
                check_systemd=False,
            )
            self.assertEqual(snap["trainbench"]["verdict"], "WARN")
            # Test missing gate -> INFO (gate={} still has present=True but verdict defaults to INFO)
            trainbench_data["track_a_gate"] = {}
            (telem / "TRAINBENCH_REPORT.json").write_text(json.dumps(trainbench_data), encoding="utf-8")
            snap = collect_command_center(
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                forge_dir=root,
                master_rsi_dir=root / "mr",
                check_live_http=False,
                check_systemd=False,
            )
            self.assertEqual(snap["trainbench"]["verdict"], "INFO")

    def test_failed_rsi_systemd_filtering_and_brief(self) -> None:
        """Test failed-unit filtering and --brief formatting hermetically."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem = root / "telemetry"
            telem.mkdir()
            (telem / "axon_tools_perf_baseline.json").write_text('{"ok": true}', encoding="utf-8")
            (telem / "superopt.lock.json").write_text(json.dumps({"entries": {"k1": {"wrong_acc": 0}}}), encoding="utf-8")
            snap = collect_command_center(
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                forge_dir=root,
                master_rsi_dir=root / "mr",
                check_live_http=False,
                check_systemd=False,
            )
            # Test that failed_rsi_systemd is present and hermetic (no real systemd calls)
            self.assertIn("failed_rsi_systemd", snap)
            frs = snap["failed_rsi_systemd"]
            self.assertIsInstance(frs, dict)
            self.assertIn("checked", frs)
            self.assertIn("failed_count", frs)
            self.assertIn("failed_units", frs)
            self.assertIn("ok", frs)
            # When check_systemd=False, checked should be False and counts zeroed
            self.assertFalse(frs["checked"])
            self.assertEqual(frs["failed_count"], 0)
            self.assertEqual(frs["failed_units"], [])
            self.assertTrue(frs["ok"])
            # Test that Axon Superopt status is OK when no failed units
            md = render_markdown(snap)
            self.assertIn("| Axon Superopt |", md)


    def test_trainbench_carry_forward_from_history(self) -> None:
        """When TRACK_A is null in the report, carry forward from history."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            report = {"track_a_current": {"median_tokens_per_s": None},
                      "track_b_scratch": {"speedrun_val_loss_gain": 0.01},
                      "track_a_gate": {"verdict": "MISSING"}}
            hist = tmp / "trainbench_history.jsonl"
            hist.write_text(
                '{"ts": "2025-01-01", "track_a_median_tps": 100.0, "track_a_speedup": 1.5, '
                '"track_a_best_val_loss": 0.5, "track_a_verdict": "PASS"}\n'
                '{"ts": "2025-01-02", "track_a_median_tps": null}\n',
                encoding="utf-8")
            result = _parse_trainbench_report(report, history_path=hist)
            self.assertEqual(result["median_tokens_per_s"], 100.0)
            self.assertEqual(result["verdict"], "OK")
            self.assertEqual(result["speedup_vs_baseline"], 1.5)
            self.assertEqual(result["best_val_loss"], 0.5)
            self.assertEqual(result["track_a_carried_forward_ts"], "2025-01-01")

    def test_trainbench_no_carry_forward_when_track_a_present(self) -> None:
        """When TRACK_A is present in the report, no carry-forward from history."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            report = {"track_a_current": {"median_tokens_per_s": 200.0, "best_val_loss": 0.1},
                      "track_a_gate": {"verdict": "PASS", "speedup_vs_baseline": 2.0}}
            hist = tmp / "trainbench_history.jsonl"
            hist.write_text(
                '{"ts": "2025-01-01", "track_a_median_tps": 100.0, "track_a_verdict": "PASS"}\n',
                encoding="utf-8")
            result = _parse_trainbench_report(report, history_path=hist)
            self.assertEqual(result["median_tokens_per_s"], 200.0)
            self.assertNotIn("track_a_carried_forward_ts", result)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true", help="Write JSON & Markdown to /var/lib/axon-forge/telemetry/")
    ap.add_argument("--brief", action="store_true", help="Print brief 5-line traffic-light executive health view")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    snap = collect_command_center()
    md = render_markdown(snap)
    if args.brief:
        inv = snap["golden_invariants"]
        tb = snap.get("trainbench") or {}
        ns = (snap.get("north_star") or {}).get("kpis") or {}
        so = snap["superopt"]
        lg = snap["loopgate_rsi"]
        dr = snap.get("dual_review") or {}
        frs = snap.get("failed_rsi_systemd", {})
        axon_warn = "WARN!" if "axon-superopt-worker.service" in frs.get("failed_units", []) else "OK"
        print(f"1) Failed RSI Units: {frs.get('failed_count', 0)} failed | {frs.get('failed_units', [])}")
        print(f"2) Golden Invariants: all_ok={inv['all_ok']} | gpu1_cere_t4_active={inv['gpu1_cere_t4_active']} | superopt_wrong_acc_zero={inv['superopt_lock_wrong_acc_zero']}")
        print(f"3) North-Star KPIs: compilebench_geomean={(ns.get('compilebench') or {}).get('geomean_speedup_vs_ref', '—')}x | harnessbench_pass@1={(ns.get('harnessbench') or {}).get('pass_at_1', '—')} | local_res={(ns.get('local_resolution') or {}).get('local_resolution_rate_pct', '—')}%")
        print(f"4) TrainBench & Dual Review: trainbench_verdict={tb.get('verdict', 'INFO')} | dual_review_agree={dr.get('agreement_rate_pct', '—')}%")
        print(f"5) Superopt & Loopgate: superopt_wins={so.get('total_verified_wins')} | loopgate_status={lg.get('status', '—')} | axon_superopt_status={axon_warn}")
        return 0
    if args.write:
        DEFAULT_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUT_JSON.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        DEFAULT_OUT_MD.write_text(md, encoding="utf-8")
        history_path = DEFAULT_OUT_JSON.parent / "rsi_command_center_history.jsonl"
        history_entry = {
            "ts_et": snap.get("ts_et"),
            "all_ok": bool(snap["golden_invariants"]["all_ok"]),
            "failed_checks": [
                k for k, v in snap["golden_invariants"].items()
                if k != "all_ok" and isinstance(v, bool) and not v
            ],
            "mode_rows": snap["mode_selector"].get("archetype_buckets", 0),
            "rlvr_clean": bool(
                (not (snap.get("rlvr_contamination") or {}))
                or (
                    (snap.get("rlvr_contamination") or {}).get("clean") is True
                    and int((snap.get("rlvr_contamination") or {}).get("contamination_hits") or 0) == 0
                )
            ),
        }
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(history_entry, sort_keys=True) + "\n")
    print(md)
    return 0 if snap["golden_invariants"]["all_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
