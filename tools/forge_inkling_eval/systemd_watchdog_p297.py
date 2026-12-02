#!/usr/bin/env python3
"""#297 — Self-Healing Systemd Watchdog.

Pure-stdlib systemd integration for long-lived Axon daemons:

  * sd_notify() over $NOTIFY_SOCKET (abstract @.. and filesystem AF_UNIX),
    clean no-op when unset.
  * InFlightTracker — `with tracker.turn(): ...` so a restart is only ever
    triggered between turns (zero dropped requests).
  * SelfHealingWatchdog — samples RSS (/proc/self/status VmRSS) and rolling
    P99 turn latency, emits WATCHDOG=1 heartbeats, and drains-then-exits when
    degraded and in_flight == 0.
  * --check-services CLI: live RSS audit of the Axon service fleet.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import signal
import socket
import sys
import threading
import time

DEFAULTS = {
    "max_rss_mb": 2048.0,
    "max_p99_ms": 5000.0,
    "consecutive_breaches": 3,
    "sample_interval_s": 5.0,
    "watchdog_timeout_s": 30.0,
    "latency_window": 256,
    "drain_timeout_s": 60.0,
    "poll_s": 0.05,
}

SERVICES = (
    "axon-fusen-router",
    "axon-forge-warm-weightlab",
    "axon-agy-neon-bridge",
    "axon-venus-delegate",
)


# --------------------------------------------------------------------------
# sd_notify
# --------------------------------------------------------------------------

def _notify_socket_path():
    return os.environ.get("NOTIFY_SOCKET", "").strip()


def _notify_target(sock_path):
    """Return (address, is_abstract) or None."""
    if not sock_path:
        return None
    if sock_path[0] == "@":
        return ("\x00" + sock_path[1:], True)
    if sock_path.startswith("@/"):
        return ("\x00" + sock_path[2:], True)
    return (sock_path, False)


def sd_notify(state, debug=False):
    """Send a datagram to $NOTIFY_SOCKET. Returns True if it was sent.

    Clean no-op (False, no exception) when NOTIFY_SOCKET is unset/empty.
    """
    target = _notify_target(_notify_socket_path())
    if not target or not state:
        if debug:
            sys.stderr.write("sd_notify: no NOTIFY_SOCKET, dropping %r\n" % state)
        return False
    addr, _abstract = target
    sock = None
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sent = sock.sendto(state.encode("utf-8"), addr) > 0
        if debug and not sent:
            sys.stderr.write("sd_notify: empty send for %r\n" % state)
        return sent
    except OSError as exc:
        if debug:
            sys.stderr.write("sd_notify failed for %r: %s\n" % (state, exc))
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


# --------------------------------------------------------------------------
# RSS / latency measurement
# --------------------------------------------------------------------------

def read_rss_bytes(pid=None):
    """VmRSS in bytes from /proc/<pid>/status; 0.0 when unavailable."""
    pid = os.getpid() if pid is None else pid
    try:
        with open("/proc/%d/status" % pid, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return float(parts[1]) * 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def read_rss_mb(pid=None):
    return read_rss_bytes(pid) / (1024.0 * 1024.0)


def percentile(values, pct):
    """Nearest-rank percentile; 0.0 for an empty sequence."""
    vals = sorted(values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return float(vals[0])
    rank = max(0, min(len(vals) - 1, int(round((pct / 100.0) * (len(vals) - 1)))))
    return float(vals[rank])


class InFlightTracker:
    """Counts active turns; restarts wait for in_flight == 0."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._n = 0

    @property
    def in_flight(self):
        with self._lock:
            return self._n

    class _Turn:
        def __init__(self, tracker):
            self._t = tracker
            self._entered = False

        def __enter__(self):
            self._t._begin()
            self._entered = True
            return self

        def __exit__(self, exc_type, exc, tb):
            if self._entered:
                self._t._end()
                self._entered = False
            return False

    def turn(self):
        return InFlightTracker._Turn(self)

    def _begin(self):
        with self._lock:
            self._n += 1

    def _end(self):
        with self._lock:
            if self._n > 0:
                self._n -= 1
            self._cond.notify_all()

    def wait_idle(self, timeout=None):
        """Block until in_flight == 0. True if idle, False on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._n > 0:
                if deadline is None:
                    self._cond.wait(0.25)
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(min(0.25, remaining))
            return True


class LatencyWindow:
    """Rolling latency window with P99."""

    def __init__(self, maxlen=DEFAULTS["latency_window"]):
        self._samples = collections.deque(maxlen=max(1, int(maxlen)))
        self._lock = threading.Lock()

    def record(self, ms):
        with self._lock:
            self._samples.append(float(ms))

    def p99(self):
        with self._lock:
            return percentile(list(self._samples), 99)

    def __len__(self):
        with self._lock:
            return len(self._samples)


# --------------------------------------------------------------------------
# Watchdog
# --------------------------------------------------------------------------

class SelfHealingWatchdog:
    """Heartbeat + self-healing drain-and-exit watchdog.

    `exit_fn` is called (once) after the process is degraded AND in_flight == 0.
    Default exit_fn sends SIGTERM to self.
    """

    def __init__(self, max_rss_mb=None, max_p99_ms=None, consecutive_breaches=None,
                 sample_interval_s=None, watchdog_timeout_s=None, latency_window=None,
                 drain_timeout_s=None, poll_s=None, tracker=None, exit_fn=None,
                 notify_fn=None, name="axon-watchdog", log_fn=None):
        self.max_rss_mb = DEFAULTS["max_rss_mb"] if max_rss_mb is None else float(max_rss_mb)
        self.max_p99_ms = DEFAULTS["max_p99_ms"] if max_p99_ms is None else float(max_p99_ms)
        self.consecutive_breaches = int(DEFAULTS["consecutive_breaches"]
                                        if consecutive_breaches is None else consecutive_breaches)
        self.sample_interval_s = DEFAULTS["sample_interval_s"] if sample_interval_s is None else float(sample_interval_s)
        self.watchdog_timeout_s = DEFAULTS["watchdog_timeout_s"] if watchdog_timeout_s is None else float(watchdog_timeout_s)
        self.drain_timeout_s = DEFAULTS["drain_timeout_s"] if drain_timeout_s is None else float(drain_timeout_s)
        self.poll_s = DEFAULTS["poll_s"] if poll_s is None else float(poll_s)

        self.tracker = tracker if tracker is not None else InFlightTracker()
        self.latency = LatencyWindow(DEFAULTS["latency_window"] if latency_window is None else latency_window)
        self.exit_fn = exit_fn if exit_fn is not None else self._default_exit
        self.notify_fn = notify_fn if notify_fn is not None else sd_notify
        self.name = name
        self.log_fn = log_fn if log_fn is not None else (lambda msg: None)

        self.rss_samples = []
        self.p99_samples = []
        self.breaches = 0
        self.degraded = False
        self.drained = False
        self.restart_triggered = False
        self.exit_calls = 0
        self.heartbeats = 0
        self._stop = threading.Event()
        self._thread = None
        self._exit_lock = threading.Lock()

    # -- measurement -------------------------------------------------------

    def measure(self):
        """One sample: (rss_mb, p99_ms, breach_reasons)."""
        rss_mb = read_rss_mb()
        p99 = self.latency.p99()
        self.rss_samples.append(rss_mb)
        self.p99_samples.append(p99)
        reasons = []
        if self.max_rss_mb > 0 and rss_mb > self.max_rss_mb:
            reasons.append("rss %.1f MB > %.1f MB" % (rss_mb, self.max_rss_mb))
        if self.max_p99_ms > 0 and p99 > self.max_p99_ms:
            reasons.append("p99 %.1f ms > %.1f ms" % (p99, self.max_p99_ms))
        return rss_mb, p99, reasons

    def heartbeat(self):
        ok = self.notify_fn("WATCHDOG=1")
        self.heartbeats += 1
        return ok

    def ready(self):
        return self.notify_fn("READY=1")

    def status(self, text):
        return self.notify_fn("STATUS=%s" % text)

    # -- breach accounting -------------------------------------------------

    def record_sample(self):
        """Sample once and update breach/degraded state. Returns the sample."""
        rss_mb, p99, reasons = self.measure()
        if reasons:
            self.breaches += 1
            self.log_fn("breach %d/%d: %s" % (self.breaches, self.consecutive_breaches, "; ".join(reasons)))
        else:
            self.breaches = 0
        if self.breaches >= self.consecutive_breaches:
            self.degraded = True
        return rss_mb, p99, reasons

    # -- drain and exit ----------------------------------------------------

    def _default_exit(self):
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except OSError:
            pass

    def trigger_restart(self, drain_timeout=None):
        """Drain between turns, then exit. Returns True if exit_fn ran."""
        with self._exit_lock:
            if self.restart_triggered:
                return False
            timeout = self.drain_timeout_s if drain_timeout is None else drain_timeout
            self.notify_fn("STOPPING=1")
            self.status("draining: %d in flight" % self.tracker.in_flight)
            idle = self.tracker.wait_idle(timeout)
            if not idle:
                self.log_fn("drain timeout with %d in flight — not restarting" % self.tracker.in_flight)
                return False
            self.restart_triggered = True
            self.drained = True
            self.exit_calls += 1
            try:
                self.exit_fn()
            except Exception as exc:  # never let the watchdog crash the host
                self.log_fn("exit_fn raised: %r" % exc)
                return False
            return True

    # -- background loop ---------------------------------------------------

    def start(self):
        self.ready()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval_s * 3))
            self._thread = None

    def _loop(self):
        while not self._stop.wait(self.sample_interval_s):
            try:
                self.heartbeat()
                self.record_sample()
                if self.degraded and self.tracker.in_flight == 0:
                    if self.trigger_restart():
                        return
            except Exception as exc:
                self.log_fn("watchdog loop error: %r" % exc)
                return

    def snapshot(self):
        return {
            "name": self.name,
            "degraded": self.degraded,
            "breaches": self.breaches,
            "in_flight": self.tracker.in_flight,
            "p99_ms": round(self.latency.p99(), 3),
            "rss_mb": round(self.rss_samples[-1], 1) if self.rss_samples else 0.0,
            "heartbeats": self.heartbeats,
            "restart_triggered": self.restart_triggered,
        }

    # -- turn helper -------------------------------------------------------

    def turn(self):
        """`with wd.turn(): ...` — tracks in_flight and records turn latency."""
        return _WatchdogTurn(self)


class _WatchdogTurn:
    def __init__(self, wd):
        self._wd = wd
        self._t0 = 0.0

    def __enter__(self):
        self._wd.tracker._begin()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        ms = (time.perf_counter() - self._t0) * 1000.0
        self._wd.latency.record(ms)
        self._wd.tracker._end()
        return False


# --------------------------------------------------------------------------
# #297 CLI: service health audit
# --------------------------------------------------------------------------

def _systemctl_show(unit, fields):
    import subprocess

    args = ["systemctl", "show", unit, "--no-pager"]
    for f in fields:
        args.append("--property=%s" % f)
    try:
        proc = subprocess.run(args, capture_output=True, timeout=10.0, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"_error": str(exc)}
    props = {}
    for line in (proc.stdout or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    return props


def check_services(services=SERVICES, max_rss_mb=None, as_json=False):
    rows = []
    for unit in services:
        props = _systemctl_show(unit, ("ActiveState", "SubState", "MainPID", "MemoryCurrent"))
        rss_mb = 0.0
        pid = props.get("MainPID", "0")
        if pid and pid != "0":
            try:
                rss_mb = read_rss_mb(int(pid))
            except (ValueError, OSError):
                rss_mb = 0.0
        if not rss_mb:
            cur = props.get("MemoryCurrent", "")
            if cur.isdigit():
                rss_mb = int(cur) / (1024.0 * 1024.0)
        active = props.get("ActiveState", "unknown")
        row = {
            "service": unit,
            "active": active,
            "sub": props.get("SubState", "unknown"),
            "pid": pid,
            "rss_mb": round(rss_mb, 1),
            "ok": active == "active" and (not max_rss_mb or rss_mb <= max_rss_mb),
        }
        if "_error" in props:
            row["error"] = props["_error"]
            row["ok"] = False
        rows.append(row)

    ok = all(r["ok"] for r in rows)
    if as_json:
        sys.stdout.write(json.dumps({"ok": ok, "services": rows}, sort_keys=True) + "\n")
    else:
        sys.stdout.write("%-28s %-9s %-11s %10s %s\n" % ("SERVICE", "ACTIVE", "SUB", "RSS MB", "VERDICT"))
        for r in rows:
            sys.stdout.write("%-28s %-9s %-11s %10.1f %s\n" % (
                r["service"], r["active"], r["sub"], r["rss_mb"],
                "OK" if r["ok"] else "DEGRADED"))
        sys.stdout.write("=> %s\n" % ("all services healthy" if ok else "degradation detected"))
    return rows, ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Axon #297 self-healing systemd watchdog")
    ap.add_argument("--check-services", action="store_true",
                    help="audit live RSS/state of the Axon service fleet and exit")
    ap.add_argument("--services", nargs="*", default=list(SERVICES))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--max-rss-mb", type=float, default=DEFAULTS["max_rss_mb"])
    ap.add_argument("--max-p99-ms", type=float, default=DEFAULTS["max_p99_ms"])
    ap.add_argument("--consecutive-breaches", type=int, default=DEFAULTS["consecutive_breaches"])
    ap.add_argument("--sample-interval", type=float, default=DEFAULTS["sample_interval_s"])
    ap.add_argument("--run", action="store_true",
                    help="run as a supervised daemon (Type=notify) until degraded")
    ap.add_argument("--notify-debug", action="store_true")
    args = ap.parse_args(argv)

    if args.check_services:
        _rows, ok = check_services(tuple(args.services), args.max_rss_mb, args.json)
        return 0 if ok else 1

    if args.run:
        wd = SelfHealingWatchdog(
            max_rss_mb=args.max_rss_mb, max_p99_ms=args.max_p99_ms,
            consecutive_breaches=args.consecutive_breaches,
            sample_interval_s=args.sample_interval,
            notify_fn=(lambda s: sd_notify(s, debug=True)) if args.notify_debug else sd_notify,
            log_fn=lambda m: sys.stderr.write("[watchdog] %s\n" % m),
        )
        wd.start()
        try:
            while not wd.restart_triggered:
                time.sleep(0.2)
        except KeyboardInterrupt:
            wd.stop()
            return 0
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
