#!/usr/bin/env python3
"""RSI admission control / resource-lane flock wrapper (stdlib only).

Lanes: gpu0 (exclusive flock, GPU-0 VRAM check, CUDA_VISIBLE_DEVICES=0),
cpu_heavy (1 of N slot flocks), cpu_light (preflight only).
Deferrals exit 0 with a compact JSON receipt; admitted children run
while holding the flock and their rc is returned.
"""
import argparse, fcntl, json, os, subprocess, sys, time
from datetime import datetime, timezone

DEFAULT_PAUSE = "/var/lib/axon-forge/telemetry/RSI_GLOBAL_PAUSE"
DEFAULT_EVENTS = "/var/lib/axon-forge/telemetry/axon_rsi_guard_events.jsonl"
DEFAULT_GPU0_LOCK = "/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock"
DEFAULT_LOCK_DIR = "/run/lock"

def _now_et():
    # America/New_York via zoneinfo if available, else UTC
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()

def _free_ram_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0

def _gpu0_free_vram_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == "0":
                return int(float(parts[1]))
    except Exception:
        pass
    return None

def _in_blackout():
    h = datetime.now(timezone.utc).hour
    return 7 <= h < 10

def _receipt(args, status, reason, rc, wall_ms, ram, load1, vram):
    r = {"ts_et": _now_et(), "job_name": args.job_name, "lane": args.lane,
         "status": status, "reason": reason, "free_ram_gb": round(ram, 3) if ram is not None else None,
         "load1": round(load1, 3) if load1 is not None else None,
         "gpu0_free_vram_mb": vram, "rc": rc, "wall_ms": int(wall_ms)}
    try:
        d = os.path.dirname(args.events_log)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.events_log, "a") as f:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    except Exception:
        pass
    print(json.dumps(r, separators=(",", ":")), flush=True)
    return r

def _try_flock(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False

def _acquire(args):
    """Return (held_fds, error_reason_or_None). Holds flock(s) until caller closes."""
    if args.lane == "cpu_light":
        return [], None
    if args.lane == "gpu0":
        paths = [args.lock_file or DEFAULT_GPU0_LOCK]
    else:  # cpu_heavy
        paths = [os.path.join(args.lock_dir, f"axon-cpu-heavy-{i}.lock")
                 for i in range(max(1, args.cpu_slots))]
    deadline = time.monotonic() + max(0.0, args.wait_s)
    while True:
        for p in paths:
            try:
                os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
                fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o644)
            except Exception:
                continue
            if _try_flock(fd):
                return [fd], None
            os.close(fd)
        if time.monotonic() >= deadline:
            return [], "DEFERRED_LOCK_BUSY"
        time.sleep(0.5)

def main(argv=None):
    p = argparse.ArgumentParser(description="RSI admission control wrapper")
    p.add_argument("--lane", choices=["gpu0", "cpu_heavy", "cpu_light"])
    p.add_argument("--job-name", default="unknown")
    p.add_argument("--wait-s", type=float, default=0.0)
    p.add_argument("--min-ram-gb", type=float, default=16.0)
    p.add_argument("--max-load", type=float, default=None)
    p.add_argument("--min-vram-mb", type=int, default=4096)
    p.add_argument("--cpu-slots", type=int, default=2)
    p.add_argument("--lock-dir", default=DEFAULT_LOCK_DIR)
    p.add_argument("--lock-file", default=None)
    p.add_argument("--pause-file", default=DEFAULT_PAUSE)
    p.add_argument("--events-log", default=DEFAULT_EVENTS)
    p.add_argument("--respect-blackout", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args, rest = p.parse_known_args(argv)
    if args.self_test:
        return _self_test()
    if not args.lane:
        p.error("--lane is required")
    if args.max_load is None:
        args.max_load = (os.cpu_count() or 1) * 0.85
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        p.error("child command required after --")
    t0 = time.monotonic()
    ram, load1, vram = _free_ram_gb(), (os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0), None
    def defer(reason):
        _receipt(args, "DEFERRED", reason, 0, (time.monotonic() - t0) * 1000, ram, load1, vram)
        return 0
    if os.path.exists(args.pause_file):
        return defer("DEFERRED_GLOBAL_PAUSE")
    if args.respect_blackout and _in_blackout():
        return defer("DEFERRED_BLACKOUT")
    if ram < args.min_ram_gb:
        return defer("DEFERRED_RAM_LOW")
    if load1 > args.max_load:
        return defer("DEFERRED_LOAD_HIGH")
    if args.lane == "gpu0":
        vram = _gpu0_free_vram_mb()
        if vram is None or vram < args.min_vram_mb:
            return defer("DEFERRED_VRAM_LOW")
    fds, err = _acquire(args)
    if err:
        return defer(err)
    env = dict(os.environ)
    if args.lane == "gpu0":
        env["CUDA_VISIBLE_DEVICES"] = "0"
    try:
        rc = subprocess.run(rest, env=env).returncode
    finally:
        for fd in fds:
            try: os.close(fd)
            except OSError: pass
    _receipt(args, "ADMITTED", "OK", rc, (time.monotonic() - t0) * 1000, ram, load1, vram)
    return rc

def _self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pause = os.path.join(td, "pause"); open(pause, "w").close()
        ev = os.path.join(td, "events.jsonl")
        base = ["--lane", "cpu_light", "--job-name", "selftest", "--pause-file", pause,
                "--events-log", ev, "--min-ram-gb", "0", "--max-load", "9999"]
        rc = main(base + ["--", sys.executable, "-c", "pass"])
        assert rc == 0, rc
        assert "DEFERRED_GLOBAL_PAUSE" in open(ev).read()
        # gpu0 lock contention: hold flock, expect DEFERRED_LOCK_BUSY
        lock = os.path.join(td, "gpu0.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644); fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            rc = main(["--lane", "gpu0", "--job-name", "selftest", "--lock-file", lock,
                       "--events-log", ev, "--min-ram-gb", "0", "--max-load", "9999",
                       "--min-vram-mb", "0", "--wait-s", "0", "--", sys.executable, "-c", "pass"])
            assert rc == 0
            assert "DEFERRED_LOCK_BUSY" in open(ev).read()
        finally:
            os.close(fd)
        # cpu_light admitted (no flock)
        rc = main(["--lane", "cpu_light", "--job-name", "selftest", "--events-log", ev,
                   "--min-ram-gb", "0", "--max-load", "9999", "--", sys.executable, "-c", "import sys; sys.exit(3)"])
        assert rc == 3, rc
    print(json.dumps({"self_test": "ok"}, separators=(",", ":")))
    return 0

if __name__ == "__main__":
    sys.exit(main())
