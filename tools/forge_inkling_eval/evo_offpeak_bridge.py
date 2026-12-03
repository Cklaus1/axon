#!/usr/bin/env python3
"""
Wave 6 #610 — Off-Peak Evo AMD Strix Halo (121 GiB) Bridge + hard 08:50Z UTC
(3:50 AM ET) auto-stop guard.

Bridges GPU0-offload decisions onto Evo's 121 GiB Strix Halo during the
off-peak window, gated by `EvoOffPeakScheduler` (wave6_fusen_weightlab_ops):
  - HARD blackout [08:50Z, 12:05Z) (3:50 AM - 7:05 AM ET, around the
    4:00-7:00 AM ET judge window): ZERO network probes or requests ever reach
    evo inside the window — the refusal happens before any I/O.
  - At/after 08:50Z (before 12:05Z) `auto_stop_required=True`: the bridge
    writes a clean local offload-disable flag file and, only when
    EVO_ALLOW_REMOTE_STOP=1, issues an ssh stop.
  - Offload is granted only when the scheduler allows it, GPU0 has
    `gpu0_inflight` jobs at/above the threshold, and the evo /health probe
    (1s timeout) answers OK.

`--self-test` is a fast in-process check (<50ms); it NEVER calls
`unittest.discover`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from wave6_fusen_weightlab_ops import EvoOffPeakScheduler  # noqa: E402

DEFAULT_EVO_URL = "http://127.0.0.1:18351"
DEFAULT_GPU0_INFLIGHT_THRESHOLD = 2
DEFAULT_PROBE_TIMEOUT_S = 1.0
PAUSE_FLAG_PATH = Path("/var/lib/axon-forge/evo_offpeak_paused.json")
DEFAULT_EVO_SSH_HOST = "evo"


def _as_utc(value: Optional[datetime]) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def default_health_probe(evo_url: str, timeout_s: float = DEFAULT_PROBE_TIMEOUT_S) -> bool:
    """Return True only on HTTP 200 from <evo_url>/health (1s timeout)."""
    url = evo_url.rstrip("/") + "/health"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "axon-evo-offpeak-bridge/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def default_stop_cmd(pause_path: Path = PAUSE_FLAG_PATH,
                     env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Clean local offload disable: write the pause flag file; ssh stop only
    when EVO_ALLOW_REMOTE_STOP=1."""
    env = dict(os.environ if env is None else env)
    receipt: Dict[str, Any] = {"pause_flag_written": False, "remote_stop": "skipped"}
    payload = {"paused": True, "reason": "evo_offpeak_auto_stop_0650z",
               "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        pause_path.parent.mkdir(parents=True, exist_ok=True)
        pause_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        receipt["pause_flag_written"] = True
        receipt["pause_flag_path"] = str(pause_path)
    except OSError as exc:
        receipt["pause_flag_error"] = str(exc)
    if env.get("EVO_ALLOW_REMOTE_STOP") == "1":
        host = env.get("EVO_SSH_HOST", DEFAULT_EVO_SSH_HOST)
        try:
            proc = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
                 "systemctl stop axon-evo-offpeak-worker"],
                capture_output=True, text=True, timeout=15)
            receipt["remote_stop"] = "ok" if proc.returncode == 0 else "failed"
            receipt["remote_stop_rc"] = proc.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            receipt["remote_stop"] = "failed"
            receipt["remote_stop_error"] = str(exc)
    return receipt


class EvoOffPeakBridge:
    """Offload bridge to Evo's 121 GiB Strix Halo with the hard 08:50Z guard."""

    def __init__(self, evo_url: str = DEFAULT_EVO_URL,
                 gpu0_inflight_threshold: int = DEFAULT_GPU0_INFLIGHT_THRESHOLD,
                 scheduler: Optional[EvoOffPeakScheduler] = None) -> None:
        if gpu0_inflight_threshold < 1:
            raise ValueError("gpu0_inflight_threshold must be >= 1")
        self.evo_url = evo_url.rstrip("/")
        self.gpu0_inflight_threshold = gpu0_inflight_threshold
        self.scheduler = scheduler or EvoOffPeakScheduler()

    def should_offload(self, gpu0_inflight: int,
                       now_utc: Optional[datetime] = None,
                       health_probe_fn: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
        """Offload only when the scheduler allows it AND GPU0 is backed up AND
        evo is healthy. During blackout this returns before any network I/O."""
        dt = _as_utc(now_utc)
        if not isinstance(gpu0_inflight, int) or isinstance(gpu0_inflight, bool):
            raise ValueError("gpu0_inflight must be an int")
        verdict = self.scheduler.check(dt)
        base = {"offload": False, "reason": "", "evo_url": self.evo_url,
                "seconds_until_shutdown": verdict["seconds_until_shutdown"],
                "auto_stop_required": bool(verdict["auto_stop_required"])}
        if not verdict["allowed"]:
            base["reason"] = "blackout_refused_no_probe"  # never probe evo here
            return base
        if gpu0_inflight < self.gpu0_inflight_threshold:
            base["reason"] = "gpu0_inflight_below_threshold"
            return base
        probe = health_probe_fn or default_health_probe
        if not probe(self.evo_url):
            base["reason"] = "evo_unhealthy"
            return base
        base["offload"] = True
        base["reason"] = "off_peak_ok"
        return base

    def enforce_blackout_stop(self, now_utc: Optional[datetime] = None,
                              stop_cmd_fn: Optional[Callable[[], Dict[str, Any]]] = None) -> Dict[str, Any]:
        """At/after 08:50Z (before 12:05Z) run the stop command and return an
        audit receipt; outside the guarded window, no-op."""
        dt = _as_utc(now_utc)
        verdict = self.scheduler.check(dt)
        receipt: Dict[str, Any] = {
            "auto_stop_required": bool(verdict["auto_stop_required"]),
            "utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evo_url": self.evo_url,
            "gpu_gib": verdict["gpu_gib"],
            "action": "noop",
            "stop_receipt": None,
        }
        if not verdict["auto_stop_required"]:
            return receipt
        stop = stop_cmd_fn or default_stop_cmd
        receipt["action"] = "stop_invoked"
        receipt["stop_receipt"] = stop()
        return receipt


def self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    probes = []
    stops = []

    def probe(url: str) -> bool:
        probes.append(url)
        return True

    def stop() -> Dict[str, Any]:
        stops.append(True)
        return {"pause_flag_written": True}

    b = EvoOffPeakBridge()
    day = datetime(2026, 5, 1)
    at = lambda h, m: day.replace(hour=h, minute=m, tzinfo=timezone.utc)  # noqa: E731

    v = b.should_offload(3, now_utc=at(8, 50), health_probe_fn=probe)
    assert not v["offload"] and v["reason"] == "blackout_refused_no_probe"
    assert v["auto_stop_required"] and v["seconds_until_shutdown"] == 0
    v = b.should_offload(3, now_utc=at(9, 0), health_probe_fn=probe)
    assert not v["offload"] and v["reason"] == "blackout_refused_no_probe"
    v = b.should_offload(3, now_utc=at(12, 4), health_probe_fn=probe)
    assert not v["offload"] and v["reason"] == "blackout_refused_no_probe"
    assert probes == []  # ZERO probes inside [08:50Z, 12:05Z)

    v = b.should_offload(3, now_utc=at(12, 5), health_probe_fn=probe)
    assert v["offload"] and v["reason"] == "off_peak_ok" and probes == [b.evo_url]
    v = b.should_offload(3, now_utc=at(8, 49), health_probe_fn=probe)
    assert v["offload"] and v["seconds_until_shutdown"] == 60
    v = b.should_offload(1, now_utc=at(12, 5), health_probe_fn=probe)
    assert not v["offload"] and v["reason"] == "gpu0_inflight_below_threshold"
    v = b.should_offload(3, now_utc=at(12, 5), health_probe_fn=lambda u: False)
    assert not v["offload"] and v["reason"] == "evo_unhealthy"

    r = b.enforce_blackout_stop(now_utc=at(8, 50), stop_cmd_fn=stop)
    assert r["auto_stop_required"] and r["action"] == "stop_invoked" and stops == [True]
    r = b.enforce_blackout_stop(now_utc=at(8, 49), stop_cmd_fn=stop)
    assert not r["auto_stop_required"] and r["action"] == "noop" and len(stops) == 1
    r = b.enforce_blackout_stop(now_utc=at(12, 5), stop_cmd_fn=stop)
    assert not r["auto_stop_required"] and r["action"] == "noop" and len(stops) == 1

    try:
        EvoOffPeakBridge(gpu0_inflight_threshold=0)
        raise AssertionError("threshold validation missing")
    except ValueError:
        pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, "self-test too slow: %.1fms" % elapsed_ms
    return {"self_test": "PASS", "item": "#610", "evo_url": b.evo_url,
            "gpu_gib": b.scheduler.gpu_gib, "probes_during_blackout": 0,
            "elapsed_ms": round(elapsed_ms, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Wave 6 #610 — Evo Strix Halo off-peak bridge + hard 08:50Z (3:50 AM ET) auto-stop guard")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true",
                    help="print the current offload verdict (no GPU0 count => threshold not met)")
    ap.add_argument("--enforce-stop", action="store_true",
                    help="run the 08:50Z (3:50 AM ET) auto-stop (no-op outside the guarded window)")
    ap.add_argument("--gpu0-inflight", type=int, default=0)
    ap.add_argument("--evo-url", default=DEFAULT_EVO_URL)
    ap.add_argument("--threshold", type=int, default=DEFAULT_GPU0_INFLIGHT_THRESHOLD)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    bridge = EvoOffPeakBridge(evo_url=args.evo_url, gpu0_inflight_threshold=args.threshold)
    if args.enforce_stop:
        print(json.dumps(bridge.enforce_blackout_stop(), indent=2))
        return 0
    if args.status:
        print(json.dumps(bridge.should_offload(args.gpu0_inflight), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
