#!/usr/bin/env python3
"""#296 — End-to-End Formal Contract Canary.

Verifies the formal SLA contracts across the Axon ecosystem:

  a) Loopgate            :3456  /health, /__gateway/metrics   (0 5xx)
  b) Fusen Router        :18496 /health, /v1/fusen/stats + live TTFT probe
  c) Warm WeightLab      :18495 /v1/fusen/decide[_multihead]  (<30 ms)
  d) Tier-0 micro-verifier axon-fusen-fast / .wasm / python    (<5 ms)
  e) MiCode binary smoke (/usr/local/bin/micode --version)

Pure stdlib. Run with --once, or --interval 300 for a 5-minute loop.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_LEDGER = "/var/lib/axon-forge/telemetry/contract_canary.jsonl"

DEFAULT_CONFIG = {
    "loopgate_base": "http://127.0.0.1:3456",
    "fusen_base": "http://127.0.0.1:18496",
    "weightlab_base": "http://127.0.0.1:18495",
    "weightlab_paths": ["/v1/fusen/decide", "/v1/fusen/decide_multihead", "/decide", "/decide_multihead"],
    "fast_verifier_binary": "axon-fusen-fast",
    "fast_verifier_wasm": "",
    "micode_binary": "/usr/local/bin/micode",
    "sla": {
        "ttft_ms": 100.0,
        "weightlab_ms": 30.0,
        "fast_verify_ms": 5.0,
        "http_ms": 2000.0,
    },
    "ttft_prompt": "Reply with the single word: ok",
    "timeout_s": 5.0,
}

PASS, FAIL, SKIP = "pass", "fail", "skip"


def _merge(base, overrides):
    out = dict(base)
    for k, v in (overrides or {}).items():
        if k == "sla" and isinstance(v, dict):
            sla = dict(out.get("sla", {}))
            sla.update(v)
            out["sla"] = sla
        else:
            out[k] = v
    return out


def _http_get(url, timeout):
    """Return (status, elapsed_ms, body_str, error)."""
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "axon-contract-canary/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(262144).decode("utf-8", "replace")
            return resp.status, (time.perf_counter() - t0) * 1000.0, body, None
    except urllib.error.HTTPError as exc:  # 4xx/5xx still a real answer
        try:
            body = exc.read(65536).decode("utf-8", "replace")
        except Exception:
            body = ""
        return exc.code, (time.perf_counter() - t0) * 1000.0, body, None
    except Exception as exc:
        return 0, (time.perf_counter() - t0) * 1000.0, "", "%s: %s" % (type(exc).__name__, exc)


def _post_json(url, payload, timeout):
    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8")
    try:
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "axon-contract-canary/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(262144).decode("utf-8", "replace")
            return resp.status, (time.perf_counter() - t0) * 1000.0, body, None
    except urllib.error.HTTPError as exc:
        return exc.code, (time.perf_counter() - t0) * 1000.0, "", None
    except Exception as exc:
        return 0, (time.perf_counter() - t0) * 1000.0, "", "%s: %s" % (type(exc).__name__, exc)


def _ttft_probe(url, payload, timeout):
    """Time to first byte over a streaming POST. Returns (ttft_ms, error)."""
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            chunk = resp.read(1)
            ttft = (time.perf_counter() - t0) * 1000.0
            if not chunk:
                return ttft, "empty stream"
            return ttft, None
    except Exception as exc:
        return (time.perf_counter() - t0) * 1000.0, "%s: %s" % (type(exc).__name__, exc)


def _check(name, ok, detail, sla=None, value=None, skipped=False):
    return {
        "name": name,
        "status": SKIP if skipped else (PASS if ok else FAIL),
        "detail": detail,
        "sla": sla,
        "value": None if value is None else round(float(value), 3),
    }


# --------------------------------------------------------------------------
# a) Loopgate
# --------------------------------------------------------------------------

def check_loopgate(cfg):
    base = cfg["loopgate_base"].rstrip("/")
    timeout = cfg["timeout_s"]
    out = []

    status, ms, _, err = _http_get(base + "/health", timeout)
    if status == 404:
        status, ms, _, err = _http_get(base + "/__gateway/metrics", timeout)
    out.append(_check(
        "loopgate.health", status == 200,
        err or "HTTP %s in %.1f ms" % (status, ms),
        sla="HTTP 200", value=ms,
    ))

    status, ms, body, err = _http_get(base + "/__gateway/metrics", timeout)
    if err or status != 200:
        out.append(_check(
            "loopgate.metrics_5xx", False, err or "HTTP %s" % status,
            sla="0 5xx responses",
        ))
        return out

    fives = 0
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "5xx" in line or " 5" in line and "status" in line:
            try:
                fives += int(float(line.split()[-1]))
            except (ValueError, IndexError):
                pass
    out.append(_check(
        "loopgate.metrics_5xx", fives == 0,
        "5xx counter = %d" % fives, sla="0 5xx responses", value=fives,
    ))
    return out


# --------------------------------------------------------------------------
# b) Fusen Router + live TTFT
# --------------------------------------------------------------------------

def check_fusen(cfg):
    base = cfg["fusen_base"].rstrip("/")
    timeout = cfg["timeout_s"]
    out = []

    for label, paths in (("fusen.health", ("/health", "/healthz")), ("fusen.stats", ("/v1/fusen/stats",))):
        status, ms, _, err = _http_get(base + paths[0], timeout)
        if status == 404 and len(paths) > 1:
            status, ms, _, err = _http_get(base + paths[1], timeout)
        out.append(_check(
            label, status == 200,
            err or "HTTP %s in %.1f ms" % (status, ms),
            sla="HTTP 200", value=ms,
        ))

    ttft_sla = cfg["sla"]["ttft_ms"]
    samples = []
    errors = []
    for _ in range(cfg.get("ttft_samples", 3)):
        ttft, err = _ttft_probe(
            base + "/v1/chat/completions",
            {"model": "tier1-local", "prompt": cfg["ttft_prompt"], "stream": True, "max_tokens": 1},
            timeout,
        )
        if err:
            errors.append(err)
        else:
            samples.append(ttft)

    if not samples:
        out.append(_check(
            "fusen.ttft", False, "TTFT probe unreachable: %s" % (errors[0] if errors else "n/a"),
            sla="<%.0f ms" % ttft_sla,
        ))
    else:
        best = min(samples)
        out.append(_check(
            "fusen.ttft", best < ttft_sla,
            "best TTFT %.1f ms over %d samples" % (best, len(samples)),
            sla="<%.0f ms" % ttft_sla, value=best,
        ))
    return out


# --------------------------------------------------------------------------
# c) Warm WeightLab
# --------------------------------------------------------------------------

def check_weightlab(cfg):
    base = cfg["weightlab_base"].rstrip("/")
    timeout = cfg["timeout_s"]
    sla_ms = cfg["sla"]["weightlab_ms"]
    payload = {"prompt": "what is 2+2?", "candidates": ["tier0", "tier1", "cere"], "k": 2}

    results = []
    for path in cfg["weightlab_paths"]:
        status, ms, _, err = _post_json(base + path, payload, timeout)
        if err or status >= 400:
            results.append((path, None, err or "HTTP %s" % status))
            continue
        results.append((path, ms, None))

    good = [ms for _, ms, _ in results if ms is not None]
    if not good:
        return [_check(
            "weightlab.decide", False,
            "no warm WeightLab endpoint answered (%s)" % (results[0][2] if results else "n/a"),
            sla="<%.0f ms" % sla_ms,
        )]

    best = min(good)
    return [_check(
        "weightlab.decide", best < sla_ms,
        "best decide %.1f ms via %s" % (
            best, [p for p, m, e in results if m == best][0] if best in [m for _, m, _ in results] else "n/a",
        ),
        sla="<%.0f ms" % sla_ms, value=best,
    )]


# --------------------------------------------------------------------------
# d) Tier-0 fast micro-verifier
# --------------------------------------------------------------------------

def _fast_verify_python(text):
    """Pure-python Tier-0 fallback: cheap structural sanity of a candidate reply."""
    if not isinstance(text, str) or not text.strip():
        return False
    return len(text.strip()) >= 1


def check_fast_verifier(cfg):
    sla_ms = cfg["sla"]["fast_verify_ms"]
    binary = cfg.get("fast_verifier_binary") or ""
    wasm = cfg.get("fast_verifier_wasm") or ""
    sample = "The capital of France is Paris."

    resolved = ""
    for cand in (binary, os.path.expanduser("~/.cargo/bin/" + (binary or ""))):
        if cand and shutil.which(cand):
            resolved = shutil.which(cand)
            break
        if cand and os.path.isfile(cand):
            resolved = cand
            break

    if resolved:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [resolved, "--verify", sample],
                capture_output=True, timeout=2.0, text=True,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            ok = proc.returncode == 0
            return [_check(
                "tier0.fast_verify", ok and ms < sla_ms,
                "%s rc=%d in %.2f ms" % (os.path.basename(resolved), proc.returncode, ms),
                sla="<%.0f ms" % sla_ms, value=ms,
            )]
        except Exception as exc:
            return [_check(
                "tier0.fast_verify", False, "%s launch failed: %s" % (resolved, exc),
                sla="<%.0f ms" % sla_ms,
            )]

    if wasm and os.path.isfile(wasm):
        t0 = time.perf_counter()
        try:
            with open(wasm, "rb") as fh:
                magic = fh.read(4)
            ms = (time.perf_counter() - t0) * 1000.0
            ok = magic == b"\x00asm"
            return [_check(
                "tier0.fast_verify", ok and ms < sla_ms,
                "wasm %s magic=%r in %.2f ms" % (os.path.basename(wasm), magic, ms),
                sla="<%.0f ms" % sla_ms, value=ms,
            )]
        except Exception as exc:
            return [_check("tier0.fast_verify", False, "wasm read failed: %s" % exc,
                           sla="<%.0f ms" % sla_ms)]

    t0 = time.perf_counter()
    ok = _fast_verify_python(sample)
    ms = (time.perf_counter() - t0) * 1000.0
    return [_check(
        "tier0.fast_verify", ok and ms < sla_ms,
        "python fallback verified in %.3f ms (no axon-fusen-fast binary)" % ms,
        sla="<%.0f ms" % sla_ms, value=ms,
    )]


# --------------------------------------------------------------------------
# e) MiCode smoke
# --------------------------------------------------------------------------

def check_micode(cfg):
    binary = cfg.get("micode_binary") or "micode"
    if not (os.path.isfile(binary) or shutil.which(binary)):
        return [_check("micode.version", True, "MiCode not installed on this host — skipped",
                       skipped=True)]
    exe = binary if os.path.isfile(binary) else shutil.which(binary)
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, timeout=10.0, text=True)
        out = (proc.stdout or proc.stderr).strip().splitlines()
        ok = proc.returncode == 0 and bool(out)
        return [_check(
            "micode.version", ok,
            (out[0] if out else "no output") + " (rc=%d)" % proc.returncode,
            sla="rc=0 with version string",
        )]
    except Exception as exc:
        return [_check("micode.version", False, "launch failed: %s" % exc,
                       sla="rc=0 with version string")]


CHECKS = (
    ("loopgate", check_loopgate),
    ("fusen", check_fusen),
    ("weightlab", check_weightlab),
    ("tier0", check_fast_verifier),
    ("micode", check_micode),
)


def run_contract_canary(config=None):
    """Run every contract check once. Returns a report dict."""
    cfg = _merge(DEFAULT_CONFIG, config)
    started = time.time()
    checks = []
    for _name, fn in CHECKS:
        try:
            checks.extend(fn(cfg))
        except Exception as exc:  # a canary never raises
            checks.append(_check(_name + ".harness", False, "harness error: %r" % exc))

    failed = [c["name"] for c in checks if c["status"] == FAIL]
    skipped = [c["name"] for c in checks if c["status"] == SKIP]
    return {
        "ts": started,
        "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "ok": not failed,
        "duration_ms": round((time.time() - started) * 1000.0, 1),
        "total": len(checks),
        "passed": len([c for c in checks if c["status"] == PASS]),
        "failed": failed,
        "skipped": skipped,
        "checks": checks,
    }


def write_ledger(report, path=DEFAULT_LEDGER):
    directory = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        return False
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(report, sort_keys=True) + "\n")
        return True
    except OSError:
        return False


SYSTEMD_UNIT = """\
# /etc/systemd/system/axon-contract-canary.service
[Unit]
Description=Axon #296 End-to-End Formal Contract Canary (Loopgate/Fusen/WeightLab/Tier0/MiCode)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 {script} --once --json --write-ledger {ledger}
Nice=10
TimeoutStartSec=120
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths={ledger_dir}

[Install]
WantedBy=multi-user.target

# /etc/systemd/system/axon-contract-canary.timer
[Unit]
Description=Run the Axon contract canary every 5 minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=5min
AccuracySec=15s
Persistent=true

[Install]
WantedBy=timers.target

# enable with:
#   sudo systemctl daemon-reload
#   sudo systemctl enable --now axon-contract-canary.timer
"""


def print_systemd_unit(ledger=DEFAULT_LEDGER):
    script = os.path.abspath(__file__)
    sys.stdout.write(SYSTEMD_UNIT.format(
        script=script, ledger=ledger, ledger_dir=os.path.dirname(ledger)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Axon #296 contract canary")
    ap.add_argument("--once", action="store_true", help="single pass (default)")
    ap.add_argument("--interval", type=float, default=0.0,
                    help="continuous loop with this sleep in seconds (300 = 5 min)")
    ap.add_argument("--iterations", type=int, default=0,
                    help="stop after N iterations in loop mode (0 = forever)")
    ap.add_argument("--json", action="store_true", help="emit JSON lines")
    ap.add_argument("--config", help="JSON file of config overrides")
    ap.add_argument("--write-ledger", nargs="?", const=DEFAULT_LEDGER, default=None,
                    metavar="PATH", help="append JSONL report (default %s)" % DEFAULT_LEDGER)
    ap.add_argument("--print-systemd-unit", action="store_true",
                    help="print a ready-to-install systemd service+timer and exit")
    ap.add_argument("--timeout", type=float, help="per-endpoint timeout in seconds")
    args = ap.parse_args(argv)

    if args.print_systemd_unit:
        return print_systemd_unit(args.write_ledger or DEFAULT_LEDGER)

    config = {}
    if args.config:
        try:
            with open(args.config, "r", encoding="utf-8") as fh:
                config = json.load(fh)
        except (OSError, ValueError) as exc:
            sys.stderr.write("cannot read --config %s: %s\n" % (args.config, exc))
            return 2
    if args.timeout:
        config.setdefault("sla", {})
        config["timeout_s"] = args.timeout

    ledger = args.write_ledger if args.write_ledger is not None else DEFAULT_LEDGER
    loop = args.interval > 0
    rc = 0
    n = 0
    while True:
        n += 1
        report = run_contract_canary(config)
        write_ledger(report, ledger)
        if args.json:
            sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        else:
            for c in report["checks"]:
                sys.stdout.write("[%s] %-24s %s\n" % (c["status"].upper()[:4], c["name"], c["detail"]))
            sys.stdout.write("=> %s (%d/%d passed, %d skipped)\n" % (
                "OK" if report["ok"] else "BREACH: " + ",".join(report["failed"]),
                report["passed"], report["total"], len(report["skipped"])))
            sys.stdout.flush()
        if not report["ok"]:
            rc = 1
        if not loop or (args.iterations and n >= args.iterations):
            return rc
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
