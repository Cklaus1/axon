#!/usr/bin/env python3
"""ROI-ordered queue-based RSI Scheduler (Option D, stdlib only).

Enforces strict concurrency across lanes:
  - 1 exclusive GPU-0 training slot (`/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock`)
  - 2 heavy CPU slots (`/run/lock/axon-cpu-heavy-{0,1}.lock`)
  - Instant global pause/resume (`/var/lib/axon-forge/telemetry/RSI_GLOBAL_PAUSE`)
  - Native systemd-slice dispatch via `axon_rsi_guard.py` + `systemctl start --no-block`
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import gzip
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_ROI = "/var/lib/axon-forge/telemetry/rsi_roi_schedule.json"
DEFAULT_MANIFEST = "/var/lib/axon-forge/telemetry/AXON_RSI_ISOLATION_MANIFEST.json"
DEFAULT_MATH_AUDIT = "/var/lib/axon-forge/telemetry/AXON_MATH_PERF_GAP_AUDIT.json"
DEFAULT_MULTI_EVAL = "/var/lib/axon-forge/telemetry/AXON_MATH_MULTI_EVAL_RSI.json"
DEFAULT_STATE = "/var/lib/axon-forge/telemetry/axon_rsi_scheduler_state.json"
DEFAULT_PAUSE = "/var/lib/axon-forge/telemetry/RSI_GLOBAL_PAUSE"
DEFAULT_GPU0_LOCK = "/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock"
DEFAULT_LOCK_DIR = "/run/lock"
DEFAULT_TELEMETRY_DIR = '/var/lib/axon-forge/telemetry'
DEFAULT_TRIAGE_ALERTS = '/var/lib/axon-forge/telemetry/axon_rsi_triage_alerts.jsonl'
ROTATABLE_TELEMETRY_FILES = ('loopgate_tee_trajectories.jsonl', 'request_outcome_links.jsonl', 'fusen_routing.jsonl', 'pipeline_spans.jsonl')
GUARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "axon_rsi_guard.py")
LANES = ("gpu0_train", "cpu_heavy")
CAPACITY = {"gpu0_train": 1, "cpu_heavy": 2}
FROZEN_BASELINES = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "Cargo.lock",
})


def _guard_not_frozen(path: str) -> None:
    if os.path.basename(path) in FROZEN_BASELINES:
        raise PermissionError(f"Refusing to modify protected file: {path}")


def _load_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def _free_ram_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def _gpu0_free_vram_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode != 0:
            return None
        for line in out.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2 and parts[0] == "0":
                return int(float(parts[1]))
    except Exception:
        pass
    return None


def _probe_free(path: str) -> bool:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    except Exception:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _slot_paths(args: argparse.Namespace) -> dict[str, list[str]]:
    return {
        "gpu0_train": [args.gpu0_lock],
        "cpu_heavy": [os.path.join(args.lock_dir, f"axon-cpu-heavy-{i}.lock") for i in range(2)],
    }


def _probe_slots(args: argparse.Namespace) -> tuple[bool, int]:
    paths = _slot_paths(args)
    gpu_free = _probe_free(paths["gpu0_train"][0])
    cpu_free = sum(1 for p in paths["cpu_heavy"] if _probe_free(p))
    return gpu_free, cpu_free


def _norm_key(s: str) -> str:
    return s.lower().removesuffix(".service").replace("-", "_")


def _num(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _parse_ts(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except Exception:
            return None
    return None


def _job_lane(raw_lane: Any) -> str:
    lane = str(raw_lane or "cpu_heavy").strip().lower()
    if lane in ("gpu0", "gpu0_train", "gpu"):
        return "gpu0_train"
    return "cpu_heavy"


def _collect_candidates(
    roi_data: Any,
    manifest_data: Any,
    state_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Merge explicit ROI jobs with live isolated `gpu0_train`/`cpu_heavy` units from manifest."""
    by_norm: dict[str, dict[str, Any]] = {}
    last_disp_map = state_data.get("last_dispatched_ts") if isinstance(state_data.get("last_dispatched_ts"), dict) else {}

    # 1. Explicit job list in roi_schedule (e.g. unit tests or custom schedule)
    if isinstance(roi_data, dict) and isinstance(roi_data.get("jobs"), list):
        for j in roi_data["jobs"]:
            if not isinstance(j, dict):
                continue
            if j.get("enabled") is False or j.get("due") is False:
                continue
            name = str(j.get("name") or j.get("job_name") or j.get("id") or "unknown")
            k = _norm_key(name)
            entry = dict(j)
            entry["name"] = name
            entry["lane"] = _job_lane(j.get("lane") or j.get("resource_lane"))
            if "last_dispatched_ts" not in entry and name in last_disp_map:
                entry["last_dispatched_ts"] = last_disp_map[name]
            by_norm[k] = entry

    # 2. Live host units from AXON_RSI_ISOLATION_MANIFEST.json (gpu0_train + cpu_heavy lanes)
    if isinstance(manifest_data, dict) and isinstance(manifest_data.get("units"), list):
        for u in manifest_data["units"]:
            if not isinstance(u, dict):
                continue
            lane = str(u.get("lane") or "")
            if lane not in LANES:
                continue
            unit_name = str(u.get("unit") or "")
            if not unit_name:
                continue
            stem = unit_name.removesuffix(".service")
            k = _norm_key(stem)
            if k not in by_norm:
                by_norm[k] = {
                    "name": stem,
                    "unit": unit_name,
                    "lane": lane,
                    "slice": u.get("slice"),
                    "burst_loops": 0,
                    "outer_loop_triggers": 0,
                    "last_dispatched_ts": last_disp_map.get(stem),
                }
            else:
                by_norm[k].setdefault("unit", unit_name)

    # 3. Enrich burst_loops & outer_loop_triggers from live attention_schema in rsi_roi_schedule.json
    attn = roi_data.get("attention_schema") if isinstance(roi_data, dict) else None
    if isinstance(attn, dict):
        for bl in attn.get("burst_loops") or []:
            bk = _norm_key(str(bl))
            for k, entry in by_norm.items():
                if bk and (bk in k or k in bk):
                    entry["burst_loops"] = _num(entry.get("burst_loops", 0)) + 5.0
        for trig in attn.get("outer_loop_triggers") or []:
            if not isinstance(trig, dict):
                continue
            tk = _norm_key(str(trig.get("loop") or ""))
            for k, entry in by_norm.items():
                if tk and (tk in k or k in tk):
                    entry["outer_loop_triggers"] = _num(entry.get("outer_loop_triggers", 0)) + 2.0

    return list(by_norm.values())


def score_job(
    job: dict[str, Any],
    audit: Any,
    multi: Any,
    now: float | None = None,
) -> float:
    now = now if now is not None else time.time()
    burst = _num(job.get("burst_loops", job.get("burst", 0)))
    triggers = _num(job.get("outer_loop_triggers", job.get("triggers", 0)))
    base = min(40.0, burst * 2.0 + triggers * 4.0 + _num(job.get("priority", 0)) * 0.5)

    boost = 0.0
    name = _norm_key(str(job.get("name") or ""))

    # Boost from CRITICAL/HIGH findings in AXON_MATH_PERF_GAP_AUDIT.json
    findings = audit.get("findings", []) if isinstance(audit, dict) else []
    if isinstance(findings, list):
        for f in findings:
            if not isinstance(f, dict):
                continue
            sev = str(f.get("severity") or "").upper()
            if sev not in ("CRITICAL", "HIGH"):
                continue
            hay = _norm_key(" ".join(str(f.get(k, "")) for k in ("id", "name", "category", "summary", "target")))
            is_math_job = "math" in name
            matched = (name and name in hay) or (is_math_job and ("frontier" in hay or "math" in hay or "o1" in hay))
            if matched:
                boost += 15.0 if sev == "CRITICAL" else 10.0

    # Boost from AXON_MATH_MULTI_EVAL_RSI.json (low O1 recall or OOD headroom)
    if isinstance(multi, dict):
        suites = multi.get("suites")
        suite_list: list[dict[str, Any]] = []
        if isinstance(suites, dict):
            suite_list = [v for v in suites.values() if isinstance(v, dict)]
        elif isinstance(suites, list):
            suite_list = [v for v in suites if isinstance(v, dict)]
        for s in suite_list:
            sname = _norm_key(str(s.get("suite") or s.get("name") or ""))
            if "o1_falsify_recall_pct" in s:
                sc = _num(s.get("o1_falsify_recall_pct"), 100.0) / 100.0
            elif "pass_pct" in s:
                sc = _num(s.get("pass_pct"), 100.0) / 100.0
            else:
                sc = _num(s.get("score", 1.0), 1.0)
            if sc < 0.85 and (
                (name and (name in sname or sname in name))
                or ("math" in name and ("ood" in sname or "mutation" in sname or "olympiad" in sname))
            ):
                boost += 10.0 * (0.85 - sc) / 0.85

    ts = _parse_ts(job.get("last_dispatched_ts", job.get("last_dispatched", job.get("last_run_ts"))))
    age_hr = max(0.0, now - ts) / 3600.0 if ts is not None else 12.0
    starve = min(30.0, age_hr * 1.25)
    return round(max(0.0, min(100.0, base + min(30.0, boost) + starve)), 3)


def ranked_jobs(args: argparse.Namespace, now: float | None = None) -> list[dict[str, Any]]:
    roi_data = _load_json(args.roi_schedule, {})
    manifest_data = _load_json(args.manifest, {})
    audit = _load_json(args.math_audit, {})
    multi = _load_json(args.multi_eval, {})
    state = load_state(args)
    candidates = _collect_candidates(roi_data, manifest_data, state)
    hibernated_until: dict[str, float] = (
        {str(k): _num(v) for k, v in (state.get("hibernated_until_ts") or {}).items()}
        if isinstance(state.get("hibernated_until_ts"), dict)
        else {}
    )
    candidates = [
        j
        for j in candidates
        if hibernated_until.get(str(j.get("name") or j.get("job_name") or j.get("id") or "unknown"), 0.0) <= (now if now is not None else time.time())
    ]
    out = [
        {
            "name": str(j["name"]),
            "unit": str(j.get("unit") or f"{j['name']}.service"),
            "lane": _job_lane(j.get("lane")),
            "score": score_job(j, audit, multi, now),
            "job": j,
        }
        for j in candidates
    ]
    out.sort(key=lambda r: (-r["score"], r["name"]))
    return out


def load_state(args: argparse.Namespace) -> dict[str, Any]:
    s = _load_json(args.state_path, {})
    return s if isinstance(s, dict) else {}


def save_state(args: argparse.Namespace, state: dict[str, Any]) -> None:
    _guard_not_frozen(args.state_path)
    d = os.path.dirname(args.state_path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = f"{args.state_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, args.state_path)


def _status(args: argparse.Namespace) -> dict[str, Any]:
    gpu_free, cpu_free = _probe_slots(args)
    now_t = time.time()
    st = load_state(args)
    hibernated_until: dict[str, float] = (
        {str(k): _num(v) for k, v in (st.get("hibernated_until_ts") or {}).items()}
        if isinstance(st.get("hibernated_until_ts"), dict)
        else {}
    )
    hibernated_reasons: dict[str, str] = (
        {str(k): str(v) for k, v in (st.get("hibernated_reasons") or {}).items()}
        if isinstance(st.get("hibernated_reasons"), dict)
        else {}
    )
    jobs = ranked_jobs(args, now_t)
    hibernated = [
        {
            "name": n,
            "until_ts": u,
            "remaining_hours": round(max(0.0, u - now_t) / 3600.0, 3),
            "reason": hibernated_reasons.get(n, "zero_yield"),
            "consecutive_zero_yield": int((st.get("consecutive_zero_yield") or {}).get(n, 0)) if isinstance(st.get("consecutive_zero_yield"), dict) else 0,
        }
        for n, u in hibernated_until.items()
        if u > now_t
    ]
    return {
        "schema": "axon.rsi.scheduler_status/1",
        "paused": os.path.exists(args.pause_file),
        "free_ram_gb": round(_free_ram_gb(), 2),
        "load1": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0.0,
        "gpu0_free_vram_mb": _gpu0_free_vram_mb(),
        "gpu0_slot_free": gpu_free,
        "cpu_heavy_free_slots": cpu_free,
        "total_queued_jobs": len(jobs),
        "hibernated_jobs": hibernated,
        "top_jobs": [
            {"name": j["name"], "unit": j["unit"], "lane": j["lane"], "score": j["score"]}
            for j in jobs[:10]
        ],
    }


def _dispatch(args: argparse.Namespace, job: dict[str, Any]) -> dict[str, Any]:
    unit = job["unit"]
    lane = "gpu0" if job["lane"] == "gpu0_train" else "cpu_heavy"
    if args.dispatch_cmd:
        cmd = shlex.split(args.dispatch_cmd.format(unit=unit, job=job["name"], lane=lane))
    else:
        cmd = [
            sys.executable,
            GUARD,
            "--lane",
            lane,
            "--job-name",
            job["name"],
            "--pause-file",
            args.pause_file,
            "--lock-file",
            args.gpu0_lock,
            "--lock-dir",
            args.lock_dir,
            "--",
            "systemctl",
            "start",
            "--no-block",
            unit,
        ]
    try:
        rc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False).returncode
    except Exception:
        rc = -1
    return {"name": job["name"], "unit": unit, "lane": job["lane"], "score": job["score"], "rc": rc}


def do_tick(args: argparse.Namespace) -> dict[str, Any]:
    hygiene: dict[str, Any] | None = None
    if getattr(args, "with_hygiene", False):
        hygiene = do_hygiene(args)

    state = load_state(args)
    ts_utc = datetime.now(timezone.utc).isoformat()
    if os.path.exists(args.pause_file):
        state.update({"paused": True, "last_tick": ts_utc, "status": "PAUSED", "planned": [], "dispatched": []})
        if hygiene is not None:
            state["last_hygiene"] = hygiene
        save_state(args, state)
        out_paused: dict[str, Any] = {"status": "PAUSED", "paused": True, "dispatched": [], "planned": []}
        if hygiene is not None:
            out_paused["hygiene"] = hygiene
        return out_paused

    gpu_free, cpu_free = _probe_slots(args)
    now_t = time.time()
    remaining = {"gpu0_train": 1 if gpu_free else 0, "cpu_heavy": cpu_free}
    dispatched: list[dict[str, Any]] = []
    planned: list[dict[str, Any]] = []
    max_disp = args.max_dispatch if args.max_dispatch is not None else 3
    active_lanes = {x.strip() for x in str(getattr(args, "active_lanes", "") or "").split(",") if x.strip()}
    raw_max_active = getattr(args, "max_active_dispatch", 1)
    max_active_dispatch = max(0, int(raw_max_active)) if raw_max_active is not None else 1

    for job in ranked_jobs(args, now_t):
        if len(dispatched) + len(planned) >= max_disp:
            break
        if remaining.get(job["lane"], 0) <= 0:
            continue
        remaining[job["lane"]] -= 1
        if args.dry_run:
            planned.append({"name": job["name"], "unit": job["unit"], "lane": job["lane"], "score": job["score"]})
        elif active_lanes:
            if job["lane"] in active_lanes and len(dispatched) < max_active_dispatch:
                rec = _dispatch(args, job)
                dispatched.append(rec)
                state.setdefault("last_dispatched_ts", {})[job["name"]] = ts_utc
            else:
                planned.append({"name": job["name"], "unit": job["unit"], "lane": job["lane"], "score": job["score"]})
        else:
            rec = _dispatch(args, job)
            dispatched.append(rec)
            state.setdefault("last_dispatched_ts", {})[job["name"]] = ts_utc

    state.update({
        "schema": "axon.rsi.scheduler_state/1",
        "paused": False,
        "last_tick": ts_utc,
        "status": "OK",
        "gpu0_slot_free": gpu_free,
        "cpu_heavy_free_slots": cpu_free,
        "planned": planned,
        "dispatched": dispatched,
        "active_lanes": sorted(active_lanes),
    })
    if hygiene is not None:
        state["last_hygiene"] = hygiene
    save_state(args, state)
    out: dict[str, Any] = {
        "status": "OK",
        "paused": False,
        "gpu0_slot_free": gpu_free,
        "cpu_heavy_free_slots": cpu_free,
        "dispatched": dispatched,
        "planned": planned,
        "active_lanes": sorted(active_lanes),
    }
    if hygiene is not None:
        out["hygiene"] = hygiene
    return out


def _run_cli(*a: str) -> dict[str, Any]:
    out = subprocess.run([sys.executable, os.path.abspath(__file__), *a], capture_output=True, text=True, check=False)
    assert out.returncode == 0, f"cli failed rc={out.returncode}: {out.stderr}"
    return json.loads(out.stdout.strip())


def _self_test() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        roi = os.path.join(td, "roi.json")
        manifest = os.path.join(td, "manifest.json")
        audit = os.path.join(td, "audit.json")
        multi = os.path.join(td, "multi.json")
        state = os.path.join(td, "state.json")
        pause = os.path.join(td, "pause")
        lockdir = os.path.join(td, "locks")
        gpu_lock = os.path.join(td, "gpu0.lock")
        os.makedirs(lockdir, exist_ok=True)

        now = time.time()
        jobs = [
            {
                "name": "hot-gpu",
                "lane": "gpu0_train",
                "burst_loops": 10,
                "outer_loop_triggers": 5,
                "last_dispatched_ts": now - 3600,
            },
            {
                "name": "cold-cpu",
                "lane": "cpu_heavy",
                "burst_loops": 0,
                "outer_loop_triggers": 0,
                "last_dispatched_ts": now,
            },
        ]
        Path(roi).write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        Path(manifest).write_text(json.dumps({"units": []}), encoding="utf-8")
        Path(audit).write_text(json.dumps({"findings": [{"severity": "CRITICAL", "target": "hot-gpu"}]}), encoding="utf-8")
        Path(multi).write_text(json.dumps({"suites": [{"name": "hot-gpu O1", "score": 0.2}]}), encoding="utf-8")

        base = [
            "--roi-schedule", roi,
            "--manifest", manifest,
            "--math-audit", audit,
            "--multi-eval", multi,
            "--state-path", state,
            "--pause-file", pause,
            "--gpu0-lock", gpu_lock,
            "--lock-dir", lockdir,
        ]

        # 1. ROI ordering
        st = _run_cli(*base, "--status")
        assert st["top_jobs"][0]["name"] == "hot-gpu", f"expected hot-gpu first: {st}"

        # 2. Pause blocks tick, resume restores
        assert _run_cli(*base, "--pause") == {"paused": True}
        assert _run_cli(*base, "--tick", "--dry-run")["status"] == "PAUSED"
        assert _run_cli(*base, "--resume") == {"paused": False}
        assert _run_cli(*base, "--tick", "--dry-run")["status"] == "OK"

        # 3. GPU-0 1-slot exclusivity: hold gpu0 lock -> no gpu0_train, 2 cpu_heavy allowed
        Path(roi).write_text(
            json.dumps({
                "jobs": jobs + [
                    {"name": "cpu2", "lane": "cpu_heavy", "burst_loops": 2},
                    {"name": "cpu3", "lane": "cpu_heavy", "burst_loops": 1},
                ]
            }),
            encoding="utf-8",
        )
        fd = os.open(gpu_lock, os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            r = _run_cli(*base, "--tick", "--dry-run")
            assert all(j["lane"] != "gpu0_train" for j in r["planned"]), r
            assert len(r["planned"]) == 2, r
        finally:
            os.close(fd)

        # 4. cpu_heavy 2-slot cap: hold both cpu locks -> no cpu_heavy dispatched
        fds = []
        for i in range(2):
            f = os.open(os.path.join(lockdir, f"axon-cpu-heavy-{i}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(f, fcntl.LOCK_EX)
            fds.append(f)
        try:
            r = _run_cli(*base, "--tick", "--dry-run")
            assert all(j["lane"] != "cpu_heavy" for j in r["planned"]), r
            assert len(r["planned"]) == 1 and r["planned"][0]["lane"] == "gpu0_train", r
        finally:
            for f in fds:
                os.close(f)

        # 5. Atomic state persistence
        assert os.path.exists(state) and json.loads(Path(state).read_text())["paused"] is False
        assert not any(n.startswith("state.json.tmp") for n in os.listdir(td))

        # 6. Auto-hibernation: 5 consecutive zero-yield cycles excludes from --tick --dry-run
        for i in range(5):
            r = _run_cli(*base, "--record-yield", f"cold-cpu:0", "--hibernate-threshold", "5")
            assert r["ok"] is True, r
        assert any(h["name"] == "cold-cpu" for h in _run_cli(*base, "--status")["hibernated_jobs"]), "expected cold-cpu hibernated"
        plan = _run_cli(*base, "--tick", "--dry-run", "--max-dispatch", "10")
        assert all(j["name"] != "cold-cpu" for j in plan["planned"]), f"cold-cpu must be skipped while hibernated: {plan}"

        # 7. Positive yield or explicit --wake clears hibernation and restores eligibility immediately
        _run_cli(*base, "--wake", "cold-cpu")
        st_wake = _run_cli(*base, "--status")
        assert all(h["name"] != "cold-cpu" for h in st_wake["hibernated_jobs"]), "--wake must clear hibernation"
        _run_cli(*base, "--record-yield", "cold-cpu:1", "--hibernate-threshold", "5")
        st_pos = _run_cli(*base, "--status")
        assert "cold-cpu" not in [h["name"] for h in st_pos["hibernated_jobs"]], "positive yield must reset hibernation"
        assert any(t["name"] == "cold-cpu" for t in st_pos["top_jobs"]), "positive yield must restore eligibility in top_jobs"

        # 8. Telemetry JSONL copytruncate+gzip rotation & frozen baseline protection
        tdir = os.path.join(td, "telemetry")
        alerts_log = os.path.join(td, "triage_alerts.jsonl")
        os.makedirs(tdir, exist_ok=True)
        payload = ('{"event":"loopgate_tee","pad":"' + "x" * 1024 + '"}\n') * 70
        tee_path = os.path.join(tdir, "loopgate_tee_trajectories.jsonl")
        Path(tee_path).write_text(payload, encoding="utf-8")
        frozen_name = sorted(FROZEN_BASELINES)[0]
        frozen_path = os.path.join(tdir, frozen_name)
        frozen_body = '{"frozen": true, "pad": "' + "z" * 80000 + '"}\n'
        Path(frozen_path).write_text(frozen_body, encoding="utf-8")

        hyg_args = argparse.Namespace(
            roi_schedule=roi,
            manifest=manifest,
            math_audit=audit,
            multi_eval=multi,
            state_path=state,
            pause_file=pause,
            gpu0_lock=gpu_lock,
            lock_dir=lockdir,
            dispatch_cmd=None,
            telemetry_dir=tdir,
            max_jsonl_mb=0.05,
            keep_archives=2,
            triage_alerts=alerts_log,
            hibernate_hours=24.0,
        )
        h1 = do_hygiene(hyg_args, failed_units=[])
        assert h1["status"] == "OK" and len(h1["rotated_files"]) == 1, h1
        assert os.path.getsize(tee_path) == 0, "active jsonl must be truncated to 0 bytes"
        gz_files = sorted(glob.glob(os.path.join(tdir, "loopgate_tee_trajectories.jsonl.*.gz")))
        assert len(gz_files) == 1, gz_files
        assert (os.stat(gz_files[0]).st_mode & 0o777) == 0o644, oct(os.stat(gz_files[0]).st_mode)
        with gzip.open(gz_files[0], "rt", encoding="utf-8") as gz_fh:
            assert gz_fh.read() == payload, "gunzipped archive must match original content"
        assert Path(frozen_path).read_text(encoding="utf-8") == frozen_body, "frozen baseline must remain untouched"

        # Second pass on 0-byte file must not create another archive
        h2 = do_hygiene(hyg_args, failed_units=[])
        assert h2["rotated_files"] == [], h2
        assert len(glob.glob(os.path.join(tdir, "loopgate_tee_trajectories.jsonl.*.gz"))) == 1

        # 9. CLI-drift (rc=2) auto-hibernation + deduplicated alert emission
        injected_failed = [
            {"unit": "axon-broken-cli.service", "exit_status": 2, "result": "exit-code"},
            {"unit": "axon-transient-fail.service", "exit_status": 1, "result": "exit-code"},
        ]
        h3 = do_hygiene(hyg_args, failed_units=injected_failed, now=now)
        assert len(h3["triaged_cli_drift"]) == 1 and h3["triaged_cli_drift"][0]["job"] == "axon-broken-cli", h3
        st_triaged = _run_cli(*base, "--status")
        hib_map = {h["name"]: h for h in st_triaged["hibernated_jobs"]}
        assert "axon-broken-cli" in hib_map and hib_map["axon-broken-cli"]["reason"] == "cli_drift_rc2", st_triaged
        assert "axon-transient-fail" not in hib_map, st_triaged
        assert (os.stat(alerts_log).st_mode & 0o777) == 0o644
        alert_lines = [json.loads(ln) for ln in Path(alerts_log).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(alert_lines) == 1 and alert_lines[0]["unit"] == "axon-broken-cli.service", alert_lines

        # Re-running triage while already hibernated must not duplicate the alert
        h4 = do_hygiene(hyg_args, failed_units=injected_failed, now=now + 60.0)
        assert h4["triaged_cli_drift"] == [], h4
        alert_lines_2 = [ln for ln in Path(alerts_log).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(alert_lines_2) == 1, alert_lines_2

        # Frozen baseline guard on rotate_bloated_telemetry
        raised = False
        try:
            rotate_bloated_telemetry(tdir, max_mb=0.01, filenames=(frozen_name,))
        except PermissionError:
            raised = True
        assert raised, "rotate_bloated_telemetry must reject frozen baselines"

        # 10. Guarded active cpu_heavy dispatch: respects slot capacity, dispatches <=1 cpu_heavy, shadow-plans gpu0_train
        Path(roi).write_text(json.dumps({"jobs": [
            {"name": "gpu-job", "lane": "gpu0_train", "burst_loops": 10, "outer_loop_triggers": 5, "last_dispatched_ts": now - 3600},
            {"name": "cpu-a", "lane": "cpu_heavy", "burst_loops": 9, "outer_loop_triggers": 4, "last_dispatched_ts": now - 3600},
            {"name": "cpu-b", "lane": "cpu_heavy", "burst_loops": 8, "outer_loop_triggers": 3, "last_dispatched_ts": now - 3600},
        ]}), encoding="utf-8")
        r10 = _run_cli(*base, "--tick", "--active-lanes", "cpu_heavy", "--max-active-dispatch", "1", "--dispatch-cmd", "true {unit}")
        assert len(r10["dispatched"]) == 1 and r10["dispatched"][0]["lane"] == "cpu_heavy" and r10["dispatched"][0]["rc"] == 0, r10
        assert any(j["name"] == "gpu-job" and j["lane"] == "gpu0_train" for j in r10["planned"]), r10
        assert len(r10["planned"]) == 2, r10
        assert r10.get("active_lanes") == ["cpu_heavy"], r10
        assert json.loads(Path(state).read_text()).get("active_lanes") == ["cpu_heavy"]

        # Holding both cpu_heavy slots must block active cpu_heavy dispatch (capacity strictly respected)
        fds2 = []
        for i in range(2):
            f = os.open(os.path.join(lockdir, f"axon-cpu-heavy-{i}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(f, fcntl.LOCK_EX)
            fds2.append(f)
        try:
            r10_full = _run_cli(*base, "--tick", "--active-lanes", "cpu_heavy", "--max-active-dispatch", "1", "--dispatch-cmd", "true {unit}")
            assert r10_full["dispatched"] == [], f"must not dispatch when cpu_heavy slots full: {r10_full}"
            assert len(r10_full["planned"]) == 1 and r10_full["planned"][0]["lane"] == "gpu0_train", r10_full
        finally:
            for f in fds2:
                os.close(f)

    print(json.dumps({"self_test": "ok"}))
    return 0


def rotate_bloated_telemetry(
    telemetry_dir: str,
    max_mb: float = 40.0,
    keep_archives: int = 3,
    filenames: tuple[str, ...] = ROTATABLE_TELEMETRY_FILES,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    threshold = int(max_mb * 1024 * 1024)
    for filename in filenames:
        _guard_not_frozen(filename)
        path = os.path.join(telemetry_dir, filename)
        try:
            if not os.path.isfile(path):
                continue
            size = os.path.getsize(path)
        except OSError:
            continue
        if size <= threshold:
            continue
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archive_path = f"{path}.{ts}.gz"
        tmp = f"{archive_path}.tmp.{os.getpid()}"
        try:
            with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=1) as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            os.chmod(tmp, 0o644)
            os.replace(tmp, archive_path)
            with open(path, "r+b") as fh:
                fh.truncate(0)
        except OSError:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass
            continue
        pruned = 0
        try:
            archives = sorted(glob.glob(os.path.join(telemetry_dir, f"{filename}.*.gz")), key=os.path.getmtime)
            excess = archives[:-keep_archives] if keep_archives > 0 else archives
            for old in excess:
                try:
                    os.unlink(old)
                    pruned += 1
                except OSError:
                    pass
        except OSError:
            pass
        results.append({
            "file": filename,
            "size_mb": round(size / (1024 * 1024), 3),
            "archive": os.path.basename(archive_path),
            "pruned": pruned,
        })
    return results


_RSI_UNIT_PREFIXES = ("axon-", "cere-", "loopgate-", "evo-", "human-os-", "trainloop-")


def _probe_failed_rsi_units() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            ["systemctl", "list-units", "--type=service", "--state=failed", "--no-legend", "--no-pager", "--plain"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode != 0:
            return []
    except Exception:
        return []
    units: list[str] = []
    for line in out.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        unit = parts[0]
        if unit.startswith(_RSI_UNIT_PREFIXES) and unit.endswith(".service"):
            units.append(unit)
    results: list[dict[str, Any]] = []
    for unit in units:
        try:
            show = subprocess.run(
                ["systemctl", "show", unit, "-p", "ExecMainStatus", "-p", "Result", "--value"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if show.returncode != 0:
                continue
            vals = show.stdout.strip().splitlines()
            status_raw = vals[0].strip() if len(vals) > 0 else "0"
            result_raw = vals[1].strip() if len(vals) > 1 else ""
            try:
                exit_status = int(status_raw)
            except ValueError:
                exit_status = 0
            results.append({"unit": unit, "exit_status": exit_status, "result": result_raw})
        except Exception:
            continue
    return results


def triage_failed_units(
    args: argparse.Namespace,
    state: dict[str, Any],
    *,
    failed_units: list[dict[str, Any]] | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    units = failed_units if failed_units is not None else _probe_failed_rsi_units()
    now_t = now if now is not None else time.time()
    ts_utc = datetime.fromtimestamp(now_t, tz=timezone.utc).isoformat()
    hib = state.setdefault("hibernated_until_ts", {})
    reasons = state.setdefault("hibernated_reasons", {})
    hib_hours = float(getattr(args, "hibernate_hours", 24.0))
    alerts: list[dict[str, Any]] = []

    for entry in units:
        try:
            if int(entry.get("exit_status", 0)) != 2:
                continue
        except (TypeError, ValueError):
            continue
        unit = str(entry.get("unit") or "").strip()
        if not unit:
            continue
        job = unit.removesuffix(".service")
        if _num(hib.get(job, 0.0)) > now_t and reasons.get(job) == "cli_drift_rc2":
            continue
        hib[job] = now_t + hib_hours * 3600.0
        reasons[job] = "cli_drift_rc2"
        alerts.append({
            "ts_utc": ts_utc,
            "unit": unit,
            "job": job,
            "exit_status": 2,
            "result": str(entry.get("result") or ""),
            "reason": "cli_drift_rc2",
            "hibernated_hours": hib_hours,
        })

    if alerts:
        alerts_path = getattr(args, "triage_alerts", None) or DEFAULT_TRIAGE_ALERTS
        _guard_not_frozen(alerts_path)
        try:
            os.makedirs(os.path.dirname(alerts_path) or ".", exist_ok=True)
            with open(alerts_path, "a", encoding="utf-8") as fh:
                for alert in alerts:
                    fh.write(json.dumps(alert) + "\n")
            os.chmod(alerts_path, 0o644)
        except OSError:
            pass
    return alerts


def do_hygiene(
    args: argparse.Namespace,
    *,
    failed_units: list[dict[str, Any]] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    state = load_state(args)
    rotated = rotate_bloated_telemetry(
        getattr(args, "telemetry_dir", DEFAULT_TELEMETRY_DIR),
        max_mb=float(getattr(args, "max_jsonl_mb", 40.0)),
        keep_archives=int(getattr(args, "keep_archives", 3)),
    )
    triaged = triage_failed_units(args, state, failed_units=failed_units, now=now)
    ts_utc = datetime.fromtimestamp(now if now is not None else time.time(), tz=timezone.utc).isoformat()
    result = {
        "status": "OK",
        "ts_utc": ts_utc,
        "rotated_files": rotated,
        "triaged_cli_drift": triaged,
    }
    state["last_hygiene"] = result
    save_state(args, state)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ROI-ordered RSI Scheduler (Option D)")
    p.add_argument("--roi-schedule", default=DEFAULT_ROI)
    p.add_argument("--manifest", default=DEFAULT_MANIFEST)
    p.add_argument("--math-audit", default=DEFAULT_MATH_AUDIT)
    p.add_argument("--multi-eval", default=DEFAULT_MULTI_EVAL)
    p.add_argument("--state-path", default=DEFAULT_STATE)
    p.add_argument("--pause-file", default=DEFAULT_PAUSE)
    p.add_argument("--gpu0-lock", default=DEFAULT_GPU0_LOCK)
    p.add_argument("--lock-dir", default=DEFAULT_LOCK_DIR)
    p.add_argument("--dispatch-cmd", default=None)
    p.add_argument("--pause", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--tick", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-dispatch", type=int, default=None)
    p.add_argument("--active-lanes", default="")
    p.add_argument("--max-active-dispatch", type=int, default=1)
    p.add_argument("--hibernate-threshold", type=int, default=5)
    p.add_argument("--hibernate-hours", type=float, default=24.0)
    p.add_argument("--record-yield", default=None)
    p.add_argument("--wake", default=None)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--telemetry-dir", default=DEFAULT_TELEMETRY_DIR)
    p.add_argument("--triage-alerts", default=DEFAULT_TRIAGE_ALERTS)
    p.add_argument("--max-jsonl-mb", "--max-telemetry-mb", dest="max_jsonl_mb", type=float, default=40.0)
    p.add_argument("--keep-archives", type=int, default=3)
    p.add_argument("--hygiene", action="store_true")
    p.add_argument("--with-hygiene", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.record_yield:
        job, _, yield_str = args.record_yield.partition(":")
        yield_int = int(float(yield_str)) if yield_str else 0
        s = load_state(args)
        cnt = s.setdefault("consecutive_zero_yield", {})
        hib = s.setdefault("hibernated_until_ts", {})
        reasons = s.setdefault("hibernated_reasons", {})
        if yield_int <= 0:
            cnt[job] = int(cnt.get(job, 0)) + 1
            if int(cnt[job]) >= max(1, args.hibernate_threshold):
                hib[job] = time.time() + args.hibernate_hours * 3600.0
                reasons[job] = "zero_yield"
        else:
            cnt[job] = 0
            hib.pop(job, None)
            reasons.pop(job, None)
        s["last_yield_record"] = datetime.now(timezone.utc).isoformat()
        save_state(args, s)
        print(json.dumps({"ok": True, "job": job, "yield": yield_int, "zero_yield_streak": cnt[job]}))
        return 0
    if args.wake:
        s = load_state(args)
        if isinstance(s.get("hibernated_until_ts"), dict):
            s["hibernated_until_ts"].pop(args.wake, None)
        if isinstance(s.get("hibernated_reasons"), dict):
            s["hibernated_reasons"].pop(args.wake, None)
        if isinstance(s.get("consecutive_zero_yield"), dict):
            s["consecutive_zero_yield"][args.wake] = 0
        s["last_wake"] = datetime.now(timezone.utc).isoformat()
        save_state(args, s)
        print(json.dumps({"woken": args.wake}))
        return 0
    if args.pause:
        os.makedirs(os.path.dirname(args.pause_file) or ".", exist_ok=True)
        Path(args.pause_file).write_text("paused\n", encoding="utf-8")
        s = load_state(args)
        s["paused"] = True
        save_state(args, s)
        print(json.dumps({"paused": True}))
        return 0
    if args.resume:
        try:
            os.remove(args.pause_file)
        except FileNotFoundError:
            pass
        s = load_state(args)
        s["paused"] = False
        save_state(args, s)
        print(json.dumps({"paused": False}))
        return 0
    if args.status:
        print(json.dumps(_status(args), indent=2))
        return 0
    if args.hygiene:
        print(json.dumps(do_hygiene(args), indent=2))
        return 0
    if args.tick:
        print(json.dumps(do_tick(args), indent=2))
        return 0
    p.error("one of --pause/--resume/--status/--hygiene/--tick/--self-test required")
    return 2


if __name__ == "__main__":
    sys.exit(main())
