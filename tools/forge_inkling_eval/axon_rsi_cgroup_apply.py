#!/usr/bin/env python3
"""Apply reversible systemd drop-in resource isolation for RSI oneshot services.

Stdlib only. Scans a systemd directory for *.service files with known RSI
prefixes, strictly only Type=oneshot, skipping EXCLUDED_UNITS. Classifies
into gpu0_train / cpu_heavy / cpu_light lanes and writes idempotent,
atomic drop-ins <unit>.d/90-axon-rsi-limits.conf plus timer jitter
drop-ins for companion .timer units. Never edits ExecStart/Type, never
touches non-oneshot or excluded units. Defaults only: MemoryHigh/MemoryMax
are written only if the base unit does not already specify MemoryMax=.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_MANIFEST = Path("/var/lib/axon-forge/telemetry/AXON_RSI_ISOLATION_MANIFEST.json")
FROZEN_BASELINES = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

PREFIXES = ("axon-", "cere-", "loopgate-", "evo-", "human-os-", "trainloop-")

EXCLUDED_UNITS = frozenset({
    "axon-evo-offpeak-stop.service",
    "loopgate.service",
    "trainloop.service",
    "trainloop-sync-omp-oauth.service",
    "axon-stage-dsv41-engram.service",
    "axon-compress-dsv41-engram.service",
    "axon-rsi-scheduler.service",
    "cere-gpu1-dev-enter.service",
    "cere-gpu1-dev-leave.service",
})

GPU0_TRAIN_KEYWORDS = (
    "lora", "dpo", "rlvr", "train", "cuda", "distill", "gpu-superopt",
    "archevolve", "nightly-gpu", "smallmodel-rsi", "brain-sleep",
    "cereworld-35b", "sensory-v5",
)
CPU_HEAVY_KEYWORDS = (
    "compile", "bench", "superopt", "frontier", "dreamer", "selfplay",
    "autoresearch", "metal-rsi", "metal-harvester", "cyber-rsi",
    "theorem", "math-rsi", "loopgate-rsi",
)

# lane -> (slice, MemoryHigh, MemoryMax, Nice)
LANES = {
    "gpu0_train": ("axon-rsi-gpu.slice", "12G", "16G", "15"),
    "cpu_heavy": ("axon-rsi-cpu.slice", "6G", "8G", "15"),
    "cpu_light": ("axon-rsi-cpu.slice", "1536M", "2G", "15"),
}

DROPIN_NAME = "90-axon-rsi-limits.conf"
TIMER_DROPIN_NAME = "90-axon-rsi-jitter.conf"


def _read_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _has_type_oneshot(text):
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Type="):
            return s.split("=", 1)[1].strip() == "oneshot"
    return False


def _has_memory_max(text):
    return any(line.strip().startswith("MemoryMax=") for line in text.splitlines())


def _execstart_values(text):
    vals = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("ExecStart="):
            vals.append(s.split("=", 1)[1])
    return vals


def classify_lane(name, execstarts):
    """Classify by name + ExecStart keywords; gpu0_train wins over cpu_heavy."""
    haystack = " ".join([name] + list(execstarts)).lower()
    if any(k in haystack for k in GPU0_TRAIN_KEYWORDS):
        return "gpu0_train"
    if any(k in haystack for k in CPU_HEAVY_KEYWORDS):
        return "cpu_heavy"
    return "cpu_light"


def build_dropin(lane, has_memory_max):
    slice_, mem_high, mem_max, nice = LANES[lane]
    lines = ["[Service]", f"Slice={slice_}", f"Nice={nice}",
             "IOSchedulingClass=best-effort", "IOSchedulingPriority=7",
             "OOMScoreAdjust=300"]
    if not has_memory_max:
        lines.append(f"MemoryHigh={mem_high}")
        lines.append(f"MemoryMax={mem_max}")
    if lane == "gpu0_train":
        lines.append("Environment=CUDA_VISIBLE_DEVICES=0")
    return "\n".join(lines) + "\n"


def build_timer_dropin():
    # Spread timer firings by up to 45s to break exact-minute thundering-herd collisions.
    return "[Timer]\nRandomizedDelaySec=45s\n"


def _has_randomized_delay(text):
    return any(line.strip().startswith("RandomizedDelaySec=") for line in text.splitlines())


def _atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".conf")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_dropin(systemd_dir, unit_name, content, dry_run, actions):
    target = Path(systemd_dir) / f"{unit_name}.d" / DROPIN_NAME
    if dry_run:
        actions.append(f"DRY-RUN would write {target}")
        return
    if target.exists() and target.read_text(encoding="utf-8", errors="replace") == content:
        actions.append(f"unchanged {target}")
        return
    _atomic_write(target, content)
    actions.append(f"wrote {target}")


def apply(systemd_dir, dry_run=False, manifest_out=None):
    """Return (actions, skipped, manifest) tuple. Pure scan + (unless dry-run) writes."""
    systemd_dir = Path(systemd_dir)
    actions, skipped = [], []
    units_manifest = []
    lane_counts = {"gpu0_train": 0, "cpu_heavy": 0, "cpu_light": 0}
    timers_jittered = 0
    if not systemd_dir.is_dir():
        return actions, [f"systemd dir not found: {systemd_dir}"], {}
    for svc in sorted(systemd_dir.glob("*.service")):
        name = svc.name
        if name in EXCLUDED_UNITS:
            skipped.append(f"excluded {name}")
            continue
        if not name.startswith(PREFIXES):
            skipped.append(f"prefix {name}")
            continue
        text = _read_text(svc)
        if not _has_type_oneshot(text):
            skipped.append(f"non-oneshot {name}")
            continue
        execstarts = _execstart_values(text)
        lane = classify_lane(name, execstarts)
        has_mem = _has_memory_max(text)
        _write_dropin(systemd_dir, name, build_dropin(lane, has_mem), dry_run, actions)
        lane_counts[lane] += 1
        # Companion timer jitter drop-in, only if timer exists and lacks RandomizedDelaySec=.
        timer = systemd_dir / (name.removesuffix(".service") + ".timer")
        jittered = False
        if timer.is_file() and not _has_randomized_delay(_read_text(timer)):
            _write_timer_dropin(systemd_dir, name, dry_run, actions)
            jittered = True
            timers_jittered += 1
        units_manifest.append({
            "unit": name,
            "lane": lane,
            "slice": LANES[lane][0],
            "preserved_base_memory_max": has_mem,
            "timer_jittered": jittered,
        })
    manifest = {
        "schema": "axon.rsi.isolation_manifest/1",
        "ts_et": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "systemd_dir": str(systemd_dir),
        "dry_run": bool(dry_run),
        "total_isolated": len(units_manifest),
        "timers_jittered": timers_jittered,
        "lane_counts": lane_counts,
        "skipped_count": len(skipped),
        "units": units_manifest,
    }
    if manifest_out is not None and not dry_run:
        mp = Path(manifest_out)
        if mp.name in FROZEN_BASELINES or mp.name == "Cargo.lock":
            raise PermissionError(f"Refusing to modify protected file: {mp}")
        _atomic_write(mp, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return actions, skipped, manifest


def rollback(systemd_dir, dry_run=False):
    """Remove all 90-axon-rsi-limits.conf and 90-axon-rsi-jitter.conf drop-ins."""
    systemd_dir = Path(systemd_dir)
    removed = []
    for d in sorted(systemd_dir.glob("*.d")):
        if not d.is_dir():
            continue
        for fname in (DROPIN_NAME, TIMER_DROPIN_NAME):
            f = d / fname
            if f.is_file():
                if dry_run:
                    removed.append(f"DRY-RUN would remove {f}")
                else:
                    f.unlink()
                    removed.append(f"removed {f}")
        if not dry_run:
            try:
                if not any(d.iterdir()):
                    d.rmdir()
            except OSError:
                pass
    return removed


def _write_timer_dropin(systemd_dir, service_name, dry_run, actions):
    timer_name = service_name.removesuffix(".service") + ".timer"
    target = Path(systemd_dir) / f"{timer_name}.d" / TIMER_DROPIN_NAME
    if dry_run:
        actions.append(f"DRY-RUN would write {target}")
        return
    content = build_timer_dropin()
    if target.exists() and target.read_text(encoding="utf-8", errors="replace") == content:
        actions.append(f"unchanged {target}")
        return
    _atomic_write(target, content)
    actions.append(f"wrote {target}")


def self_test():
    """Build a fixture systemd dir in a tempdir and assert all invariants."""
    import tempfile as _tf

    def check(cond, msg):
        if not cond:
            raise AssertionError(msg)

    with _tf.TemporaryDirectory() as td:
        d = Path(td)
        def w(name, text):
            (d / name).write_text(text)
        w("axon-lora-train.service", "[Service]\nType=oneshot\nExecStart=/usr/bin/python3 train.py\n")
        w("axon-compile-bench.service", "[Service]\nType=oneshot\nExecStart=/bin/bench\n")
        w("axon-nightly-clean.service", "[Service]\nType=oneshot\nExecStart=/bin/true\n")
        w("axon-capped.service", "[Service]\nType=oneshot\nMemoryMax=4G\nExecStart=/bin/true\n")
        w("axon-daemon.service", "[Service]\nType=simple\nExecStart=/bin/true\n")
        w("axon-notify.service", "[Service]\nType=notify\nExecStart=/bin/true\n")
        w("axon-evo-offpeak-stop.service", "[Service]\nType=oneshot\nExecStart=/bin/true\n")
        w("other-train.service", "[Service]\nType=oneshot\nExecStart=/bin/true\n")
        w("axon-lora-train.timer", "[Timer]\nOnCalendar=daily\n")

        # Dry-run: reports eligible only, writes nothing.
        actions, skipped, manifest0 = apply(d, dry_run=True)
        joined = "\n".join(actions)
        for want in ("axon-lora-train.service.d", "axon-compile-bench.service.d",
                     "axon-nightly-clean.service.d", "axon-capped.service.d",
                     "axon-lora-train.timer.d"):
            check(want in joined, f"dry-run missing {want}: {joined}")
        for bad in ("axon-daemon", "axon-notify", "axon-evo-offpeak-stop", "other-train"):
            check(bad not in joined, f"dry-run touched {bad}")
        check(not list(d.glob("*.d")), "dry-run wrote drop-in dirs")
        check(manifest0["total_isolated"] == 4, f"expected 4 isolated, got {manifest0}")

        # Real run + manifest.
        mp = d / "manifest.json"
        apply(d, manifest_out=mp)
        check(mp.is_file(), "manifest not written")
        gpu = (d / "axon-lora-train.service.d" / DROPIN_NAME).read_text()
        check("Slice=axon-rsi-gpu.slice" in gpu and "MemoryHigh=12G" in gpu
              and "MemoryMax=16G" in gpu and "CUDA_VISIBLE_DEVICES=0" in gpu, gpu)
        heavy = (d / "axon-compile-bench.service.d" / DROPIN_NAME).read_text()
        check("Slice=axon-rsi-cpu.slice" in heavy and "MemoryHigh=6G" in heavy
              and "MemoryMax=8G" in heavy, heavy)
        light = (d / "axon-nightly-clean.service.d" / DROPIN_NAME).read_text()
        check("MemoryHigh=1536M" in light and "MemoryMax=2G" in light, light)
        capped = (d / "axon-capped.service.d" / DROPIN_NAME).read_text()
        check("MemoryHigh=" not in capped and "MemoryMax=" not in capped,
              f"existing MemoryMax not respected: {capped}")
        check("Nice=15" in light and "OOMScoreAdjust=300" in light, light)
        for bad in ("axon-daemon.service.d", "axon-notify.service.d",
                    "axon-evo-offpeak-stop.service.d", "other-train.service.d"):
            check(not (d / bad).exists(), f"modified {bad}")
        check((d / "axon-lora-train.timer.d" / TIMER_DROPIN_NAME).exists(), "timer jitter missing")
        # Base units untouched.
        check("Type=oneshot" in (d / "axon-lora-train.service").read_text(), "base unit edited")

        # Idempotent second run.
        actions2, _, _ = apply(d, manifest_out=mp)
        check(all(a.startswith("unchanged") for a in actions2), f"not idempotent: {actions2}")

        # Rollback cleans up all drop-ins cleanly.
        rem = rollback(d)
        check(len(rem) == 5 and not list(d.glob("*.d")), f"rollback incomplete: {rem}")
    print("self-test OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--systemd-dir", default="/etc/systemd/system")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--manifest-out", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--no-reload", action="store_true")
    ap.add_argument("--self-test", action="store_true",
                    help="run built-in fixture assertions and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.apply and args.dry_run:
        ap.error("cannot specify both --apply and --dry-run")
    if args.rollback:
        dry = bool(args.dry_run)
        removed = rollback(args.systemd_dir, dry_run=dry)
        if not dry and not args.no_reload and args.systemd_dir == "/etc/systemd/system":
            res = subprocess.run(["systemctl", "daemon-reload"], capture_output=True, text=True, check=False)
            if res.returncode != 0:
                print(res.stderr, file=sys.stderr)
                return res.returncode
        print(json.dumps({"rollback": True, "dry_run": dry, "removed_count": len(removed)}))
        return 0
    # Safe by default: require explicit --apply to mutate systemd units.
    dry = not bool(args.apply)
    actions, skipped, manifest = apply(
        args.systemd_dir,
        dry_run=dry,
        manifest_out=args.manifest_out,
    )
    if not dry and not args.no_reload and args.systemd_dir == "/etc/systemd/system":
        res = subprocess.run(["systemctl", "daemon-reload"], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            return res.returncode
    print(json.dumps({
        "dry_run": dry,
        "total_isolated": manifest.get("total_isolated", 0),
        "timers_jittered": manifest.get("timers_jittered", 0),
        "lane_counts": manifest.get("lane_counts", {}),
        "skipped_count": manifest.get("skipped_count", 0),
        "manifest_out": args.manifest_out if not dry else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
