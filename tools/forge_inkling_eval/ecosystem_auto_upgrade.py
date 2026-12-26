#!/usr/bin/env python3
"""
Axon Ecosystem Auto-Upgrader - SHA-change-driven, safety-gated deployment of the
moving components of the Axon RSI ecosystem.

Components:
  loopgate            trainloop gateway :3456                (trainloop, branch cere-t4)
  micode              /usr/local/bin/micode                  (micode, main)
  axon_daemons        axon-fusen-router :18496, axon-forge-warm-weightlab :18495,
                      axon-venus-delegate :18497, axon-agy-neon-bridge :18498
  axon_compiler       compilebench axon-target release + toolchains.toml ref
  cere_math           target/release/cere-math               (ai-cere, CPU)
  gpu0_inkling_front  cere-inkling-dev-front :18485          (ai-cere, GPU 0)
  gpu0_inkling_serve  cere-inkling-dev :18309                (ai-cere, GPU 0)
  gpu1_prod_t4        cere-t4 :18307                         (ai-cere, GPU 1 prod)
  evo_serve           evo (ssh) Vulkan serve                 (ai-cere remote)
  editswap_active     /var/lib/axon-forge/editswap/active/eval_manifest.json

Safety rules enforced here:
  1. Hard blackout: GPU 0/1 serving and `evo` are NEVER touched inside
     3:50 AM - 7:05 AM America/New_York (08:50Z-12:05Z in EST, 07:50Z-11:05Z
     in EDT; margin around the 4:00-7:00 AM ET production window). Read-only
     status / dry-run checks are always allowed.
  2. Exclusive flock on /var/lib/axon-forge/telemetry/.auto_upgrade.lock.
  3. In-flight guard: never restart cere-inkling-dev, cere-inkling-dev-front,
     cere-t4 or axon-fusen-router while `micode exec` workers run -> deferred_busy.
  4. Zero-work no-op: per-component watch paths vs `git diff --name-only
     <last_sha>..HEAD`; unchanged -> `up_to_date`, no build, no restart.
  5. Build -> Test -> Atomic swap / sanctioned installer -> Health probe ->
     Auto-rollback.
  6. The first run for a component only records a baseline SHA (never deploys on
     first sight). Repos are never fetched/pulled/mutated by this tool.
  7. The cere installers copy + relink only; this tool does the restart and the
     health probe, and relinks the previous install on failure.

CLI:
  python3 ecosystem_auto_upgrade.py [--apply] [--dry-run] [--component NAME]
                                    [--status] [--self-test]
Default is --dry-run unless --apply is passed explicitly.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import rsi_knowledge_ledger as _rsi_ledger  # type: ignore
except Exception:
    _rsi_ledger = None

try:  # tz database may be absent on slim images; fall back to fixed EST/EDT
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    ET = None

SCHEMA = "axon.auto_upgrade/1"

TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
LOCK_PATH = TELEMETRY_DIR / ".auto_upgrade.lock"
LEDGER_PATH = TELEMETRY_DIR / "auto_upgrade_ledger.jsonl"
STATUS_MD_PATH = TELEMETRY_DIR / "AUTO_UPGRADE_STATUS.md"
LAST_SHAS_PATH = TELEMETRY_DIR / "last_deployed_shas.json"
SUPEROPT_LOCKFILE_PATH = TELEMETRY_DIR / "superopt.lock.json"
SELFBENCH_BASELINE_PATH = TELEMETRY_DIR / "axon_tools_perf_baseline.json"
EDITSWAP_MANIFEST = Path("/var/lib/axon-forge/editswap/active/eval_manifest.json")

# Blackout: 3:50 AM - 7:05 AM America/New_York (guards the 4:00-7:00 AM ET
# production window; 08:50Z..12:04Z in EST, 07:50Z..11:04Z in EDT).
BLACKOUT_START_MIN = 3 * 60 + 50
BLACKOUT_END_MIN = 7 * 60 + 5
BLACKOUT_LABEL = "03:50-07:05 America/New_York (08:50Z-12:05Z EST / 07:50Z-11:05Z EDT)"

CARGO_BIN_DIRS = ("/root/.cargo/bin", "/home/cklaus/.cargo/bin")
CERE_GPU0_STATUS = Path("/run/cere-inkling-dev/status.json")
WARM_WEIGHTLAB_UNIT = "axon-forge-warm-weightlab.service"

AXON_REPO = "/home/cklaus/projects/axon"


def _resolve_axon_branch() -> str:
    return os.environ.get('AXON_AUTO_UPGRADE_AXON_BRANCH', 'main').strip() or 'main'
SELFBENCH_SCRIPT = Path(AXON_REPO) / "tools" / "axon_selfbench" / "axon_selfbench.py"
CERE_REPO = "/home/cklaus/projects/aicoding/cere/ai-cere"
EVO_CERE_REPO = "/home/cklaus/projects/aicoding/ai-cere"
EVO_HOST = "evo"
EVO_INSTALL_JSON = "/opt/cere-evo/serve/INSTALL.json"
EVO_VULKAN_LIB = "/opt/cere-evo/serve/libcere_executor_vulkan.so"
EVO_HEALTH_URL = "http://127.0.0.1:18350/v1/models"
MICODE_BIN = Path("/usr/local/bin/micode")
COMPILEBENCH = Path("/home/cklaus/projects/aicoding/compilebench")
AXON_TARGET_DIR = COMPILEBENCH / ".toolchains" / "axon-target"
TOOLCHAINS_TOML = COMPILEBENCH / "toolchains" / "toolchains.toml"
CERE_OPT = Path("/opt/cere")
PROD_T4_LINK = CERE_OPT / "prod-t4"
FRONT_BIN_DIR = Path("/opt/cere-inkling-dev/front")
FRONT_URL = "http://127.0.0.1:18485/v1/models"
T4_URL = "http://127.0.0.1:18307/v1/models"
GATEWAY_HEALTH_URL = "http://127.0.0.1:3456/__gateway/health"
EDITSWAP_ON_URL = "http://127.0.0.1:18485/v1/cere/edits/forge-rsi-active/on"

# daemon -> (port, source file, unit-test file) under tools/forge_inkling_eval/
DAEMON_DIR = "tools/forge_inkling_eval/"
AXON_DAEMONS: dict[str, tuple[int, str, str | None]] = {
    "axon-fusen-router": (18496, "fusen_router.py", "tests_fusen_router.py"),
    "axon-forge-warm-weightlab": (18495, "warm_weightlab_daemon.py",
                                  "tests_weightlab_v2.py"),
    "axon-venus-delegate": (18497, "venus_delegate_bridge.py",
                            "tests_venus_delegate_bridge.py"),
    "axon-agy-neon-bridge": (18498, "agy_neon_bridge.py",
                             "tests_agy_neon_bridge.py"),
}
# rust daemon crate -> (crate_dir, cargo_pkg, systemd_unit_or_None, health_url_or_None)
RUST_AXON_DAEMONS: dict[str, tuple[str, str, str | None, str | None]] = {
    "axon-loopgate-tee": ("crates/axon-loopgate-tee", "axon-loopgate-tee",
                          "axon-loopgate-tee", "http://127.0.0.1:18308/healthz"),
    "axon-fusen-fast": ("crates/axon-fusen-fast", "axon-fusen-fast", None, None),
    "axon-fusen-router": ("crates/axon-fusen-router", "axon-fusen-router", None, None),
}
BUSY_GATED = frozenset({"cere-inkling-dev", "cere-inkling-dev-front", "cere-t4",
                        "axon-fusen-router", "axon-loopgate-tee"})

Runner = Callable[..., dict[str, Any]]
Clock = Callable[[], datetime]
HttpProbe = Callable[[str], Any]
HttpPost = Callable[[str, bytes, dict[str, str]], Any]
BusyChecker = Callable[[], bool]
SshRunner = Callable[[str, str], dict[str, Any]]


class LockBusy(RuntimeError):
    """Another auto-upgrade run holds the exclusive lock."""


# ---------------------------------------------------------------- primitives

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_runner(argv: list[str], cwd: str | None = None,
                   env: dict[str, str] | None = None,
                   timeout: int = 3600) -> dict[str, Any]:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    # systemd services get a minimal PATH; make sure cargo is never ENOENT.
    path = full_env.get("PATH", "")
    missing = [d for d in CARGO_BIN_DIRS if d not in path.split(os.pathsep)]
    if missing:
        full_env["PATH"] = os.pathsep.join(missing + ([path] if path else []))
    # Inside PrivateTmp=yes systemd units, auto-spawning sccache orphans a daemon whose
    # private /tmp gets unmounted on unit exit, breaking subsequent host cargo builds.
    if full_env.get("INVOCATION_ID") and "RUSTC_WRAPPER" not in full_env:
        full_env["RUSTC_WRAPPER"] = ""
    try:
        p = subprocess.run(argv, cwd=cwd, env=full_env, capture_output=True,
                           text=True, timeout=timeout)
        return {"ok": p.returncode == 0, "rc": p.returncode,
                "stdout": p.stdout[-8000:], "stderr": p.stderr[-4000:]}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "rc": -1, "stdout": "", "stderr": str(exc)}


def default_http_probe(url: str) -> Any:
    """Return (status, body); body is parsed JSON when possible."""
    req = urllib.request.Request(url, headers={"User-Agent": "axon-auto-upgrade/1"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status, raw = resp.status, resp.read(65536).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:  # 401/5xx are answers, not transport errors
        status, raw = exc.code, ""
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def default_http_post(url: str, body: bytes, headers: dict[str, str]) -> Any:
    req = urllib.request.Request(url, data=body, method="POST", headers=dict(headers))
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read(65536).decode("utf-8", "replace")


def default_busy_checker() -> bool:
    """True when active `micode exec` workers are running (in-flight work)."""
    try:
        out = subprocess.run(["pgrep", "-fa", "micode exec"], capture_output=True,
                             text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return True  # fail closed: cannot tell -> treat as busy
    me = str(os.getpid())
    lines = [ln for ln in out.stdout.splitlines()
             if ln.strip() and "pgrep" not in ln and not ln.startswith(me + " ")
             and "ecosystem_auto_upgrade" not in ln]
    return bool(lines)


def default_ssh_runner(host: str, cmd: str) -> dict[str, Any]:
    return default_runner(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                           host, cmd], timeout=900)


def in_blackout(dt: datetime) -> bool:
    """True inside 3:50-7:05 AM America/New_York; accepts UTC (or naive=UTC) datetimes."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if ET is not None:
        local = dt.astimezone(ET)
    else:  # fixed fallback: EST (-5); correct outside US DST only, unavailable otherwise
        local = dt.astimezone(timezone(-5 * 3600))
    minutes = local.hour * 60 + local.minute
    return BLACKOUT_START_MIN <= minutes < BLACKOUT_END_MIN


def check_gpu0_reclaim_starvation(status_path, runner) -> dict:
    """Reclaim GPU 0 for cere-inkling-dev when it is queued due to GPU0 app.

    Reads `/run/cere-inkling-dev/status.json`; if it shows state == 'queued'
    and `GPU0 app` in `why`, briefly stop axon-forge-warm-weightlab.service
    (if active) so cere-inkling-dev can reclaim GPU 0. Best-effort: never
    raises, never touches blackout.
    """
    out: dict = {"ok": True, "checked": False, "reclaimed": False, "why": ""}
    try:
        raw = Path(status_path).read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        out["why"] = f"unreadable status: {exc}"
        return out
    if not isinstance(data, dict):
        out["why"] = "status not a dict"
        return out
    if data.get("state") != "queued":
        out["why"] = f"state={data.get('state')!r} (not queued)"
        return out
    why = str(data.get("why") or "")
    if "GPU0 app" not in why:
        out["why"] = f"why={why!r} (no GPU0 app)"
        return out
    out["checked"] = True
    res = runner(["systemctl", "is-active", "--quiet", WARM_WEIGHTLAB_UNIT], timeout=30)
    if not (res or {}).get("ok"):
        out["why"] = "warm-weightlab inactive; nothing to stop"
        return out
    out["why"] = f"queued for GPU0 app: {why}"
    stop = runner(["systemctl", "stop", WARM_WEIGHTLAB_UNIT], timeout=120)
    out["reclaimed"] = bool((stop or {}).get("ok"))
    if not out["reclaimed"]:
        out["why"] = str((stop or {}).get("stderr") or "stop failed") + " (`nag`: restart after reclaim)"
    return out


def parse_clock(value: str) -> datetime:
    """Parse HH:MM[:SS] (UTC, fixed day) or a full ISO datetime."""
    value = value.strip()
    if "T" in value:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    parts = [int(p) for p in value.split(":")]
    while len(parts) < 3:
        parts.append(0)
    return datetime(2000, 1, 1, parts[0], parts[1], parts[2], tzinfo=timezone.utc)


# ------------------------------------------------------------------- helpers

def watch_hit(files: list[str], watch_paths: list[str]) -> bool:
    for f in files:
        for w in watch_paths:
            if f == w or f.startswith(w.rstrip("/") + "/"):
                return True
    return False


@contextmanager
def exclusive_lock(path: Path = LOCK_PATH) -> Iterator[Any]:
    """Exclusive non-blocking flock; raises LockBusy on contention."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise LockBusy(f"{path} held by another run: {exc}") from exc
    try:
        yield fh
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def append_ledger(record: dict[str, Any], path: Path = LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def read_ledger(path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def load_last_shas(path: Path = LAST_SHAS_PATH) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_last_shas(shas: dict[str, str], path: Path = LAST_SHAS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(shas, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def inspect_superopt_lockfile(
    lockfile_path: Path = SUPEROPT_LOCKFILE_PATH,
) -> dict[str, Any]:
    """Read verified `WrongAcc == 0` entries from `superopt.lock.json` and quarantine poisoned ones.

    Returns a telemetry/status summary exposing:
      - `present`: bool
      - `path`: str
      - `lockfile_sha256`: hex SHA-256 of the lockfile bytes (or None if absent)
      - `schema_version`: int | None
      - `total_entries`: int
      - `verified_wins`: list of verified (`wrong_acc == 0`) entry summaries
      - `verified_wins_count`: int
      - `quarantined_nonzero_wa`: list of poisoned (`wrong_acc != 0` / `wrong_accepted`) entries
      - `quarantined_count`: int
      - `status`: "ok" | "empty" | "absent" | "quarantined_poison" | "invalid_json"
    """
    p = Path(lockfile_path)
    if not p.is_file():
        return {
            "present": False,
            "path": str(p),
            "lockfile_sha256": None,
            "schema_version": None,
            "total_entries": 0,
            "verified_wins": [],
            "verified_wins_count": 0,
            "quarantined_nonzero_wa": [],
            "quarantined_count": 0,
            "status": "absent",
        }
    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        return {
            "present": False,
            "path": str(p),
            "lockfile_sha256": None,
            "schema_version": None,
            "total_entries": 0,
            "verified_wins": [],
            "verified_wins_count": 0,
            "quarantined_nonzero_wa": [],
            "quarantined_count": 0,
            "status": "unreadable",
            "error": str(exc),
        }
    lock_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return {
            "present": True,
            "path": str(p),
            "lockfile_sha256": lock_sha,
            "schema_version": None,
            "total_entries": 0,
            "verified_wins": [],
            "verified_wins_count": 0,
            "quarantined_nonzero_wa": [],
            "quarantined_count": 0,
            "status": "invalid_json",
            "error": str(exc),
        }

    schema_ver = doc.get("schema_version") if isinstance(doc, dict) else None
    raw_entries = doc.get("entries") if isinstance(doc, dict) else None
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_entries, dict):
        for k, v in sorted(raw_entries.items()):
            if isinstance(v, dict):
                items.append((str(k), v))
    elif isinstance(raw_entries, list):
        for idx, v in enumerate(raw_entries):
            if isinstance(v, dict):
                items.append((str(v.get("input_sha256") or v.get("fn_name") or idx), v))

    verified_wins: list[dict[str, Any]] = []
    quarantined_nonzero_wa: list[dict[str, Any]] = []

    for entry_key, entry in items:
        raw_wa = entry.get("wrong_acc")
        if raw_wa is None:
            raw_wa = entry.get("WrongAcc", 0)
        try:
            wa_int = int(raw_wa) if raw_wa is not None else 0
        except (TypeError, ValueError):
            wa_int = 1
        wa_flag = bool(entry.get("wrong_accepted", False))
        fn_name = str(entry.get("fn_name") or entry_key)
        in_sha = str(entry.get("input_sha256") or entry_key)
        if wa_int != 0 or wa_flag:
            quarantined_nonzero_wa.append({
                "key": entry_key,
                "fn_name": fn_name,
                "input_sha256": in_sha,
                "wrong_acc": wa_int if wa_int != 0 else 1,
                "reason": "wrong_acc_nonzero",
            })
        else:
            verified_wins.append({
                "key": entry_key,
                "fn_name": fn_name,
                "input_sha256": in_sha,
                "candidate_sha256": str(entry.get("candidate_sha256") or ""),
                "source_lang": str(entry.get("source_lang") or "c"),
                "speedup_ratio": float(entry.get("speedup_ratio") or 1.0),
                "strategy": str(entry.get("strategy") or ""),
                "wrong_acc": 0,
            })

    if quarantined_nonzero_wa:
        status = "quarantined_poison"
    elif verified_wins:
        status = "ok"
    else:
        status = "empty"

    return {
        "present": True,
        "path": str(p),
        "lockfile_sha256": lock_sha,
        "schema_version": schema_ver,
        "total_entries": len(items),
        "verified_wins": verified_wins,
        "verified_wins_count": len(verified_wins),
        "quarantined_nonzero_wa": quarantined_nonzero_wa,
        "quarantined_count": len(quarantined_nonzero_wa),
        "status": status,
    }


def _parse_selfbench_payload(res: dict[str, Any], out_dir: Path) -> dict[str, Any] | None:
    """Parse JSON output from `axon_selfbench.py --compare --json` or fallback history file."""
    stdout = str(res.get("stdout") or "").strip()
    if stdout:
        try:
            obj = json.loads(stdout)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Handle any leading log lines before the JSON object
            idx = stdout.find("{")
            if idx >= 0:
                try:
                    obj = json.loads(stdout[idx:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
    hist = out_dir / "axon_tools_perf_history.jsonl"
    if hist.is_file():
        lines = [ln.strip() for ln in hist.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        for ln in reversed(lines):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    return {"snapshot": obj, "comparison": obj.get("comparison")}
            except json.JSONDecodeError:
                continue
    return None


def run_axon_selfbench_gate(
    suite: str = "axon-vm",
    trials: int = 3,
    baseline_path: Path = SELFBENCH_BASELINE_PATH,
    *,
    runner: Runner | None = None,
    selfbench_script: Path = SELFBENCH_SCRIPT,
    timeout: int = 600,
    confirm_borderline_retry: bool = True,
    loadavg_fn: Callable[[], tuple[float, float, float]] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run `tools/axon_selfbench/axon_selfbench.py --compare` as a hard deployment gate.

    - Fail-open with `status == "skipped_no_baseline"` when `baseline_path` does not exist.
    - Hard-FAILS (`ok=False`) if ANY benchmark reports `wrong_acc != 0` / `FAILED_CORRECTNESS`
      or verdict `REGRESSED` (`> 5%` slower than baseline).
    """
    baseline = Path(baseline_path)
    if not baseline.is_file():
        return True, {
            "ok": True,
            "status": "skipped_no_baseline",
            "suite": suite,
            "trials": int(trials),
            "baseline_path": str(baseline),
            "overall_verdict": "SKIPPED_NO_BASELINE",
            "wrong_acc_failures": [],
            "regressed": [],
            "counts": {},
        }

    script = Path(selfbench_script)
    if runner is None and not script.is_file():
        return True, {
            "ok": True,
            "status": "skipped_no_script",
            "suite": suite,
            "trials": int(trials),
            "baseline_path": str(baseline),
            "overall_verdict": "SKIPPED_NO_SCRIPT",
            "wrong_acc_failures": [],
            "regressed": [],
            "counts": {},
        }

    run_fn = runner or default_runner
    with tempfile.TemporaryDirectory(prefix="axon_selfbench_gate_") as td:
        out_dir = Path(td)
        argv = [
            sys.executable,
            str(script),
            "--compare",
            "--suite",
            str(suite),
            "--trials",
            str(max(1, int(trials))),
            "--baseline",
            str(baseline),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
        res = run_fn(argv, timeout=timeout)
        payload = _parse_selfbench_payload(res, out_dir)

    if payload is None:
        ok = bool(res.get("ok"))
        return ok, {
            "ok": ok,
            "status": "passed" if ok else "failed_error",
            "suite": suite,
            "trials": int(trials),
            "baseline_path": str(baseline),
            "rc": int(res.get("rc", -1)),
            "overall_verdict": "PASS" if ok else "ERROR",
            "wrong_acc_failures": [],
            "regressed": [],
            "counts": {},
            "stderr": str(res.get("stderr") or "")[-300:],
        }

    comparison = payload.get("comparison") if isinstance(payload.get("comparison"), dict) else None
    if comparison is None and "rows" in payload:
        comparison = payload
    snapshot = payload.get("snapshot") if isinstance(payload.get("snapshot"), dict) else {}

    rows: list[dict[str, Any]] = []
    if isinstance(comparison, dict) and isinstance(comparison.get("rows"), list):
        rows = [r for r in comparison["rows"] if isinstance(r, dict)]
    benchmarks: list[dict[str, Any]] = []
    if isinstance(snapshot.get("benchmarks"), list):
        benchmarks = [b for b in snapshot["benchmarks"] if isinstance(b, dict)]

    wrong_acc_failures: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    seen_wa: set[str] = set()
    seen_reg: set[str] = set()

    for item in rows + benchmarks:
        bid = str(item.get("bench_id") or "unknown")
        raw_wa = item.get("wrong_acc", 0)
        try:
            wa = int(raw_wa) if raw_wa is not None else 0
        except (TypeError, ValueError):
            wa = 1
        verdict = str(item.get("verdict") or "").upper()
        corr_ok = item.get("correctness_ok")
        status_field = str(item.get("status") or "ok").lower()

        if (wa != 0 or verdict == "FAILED_CORRECTNESS" or (status_field == "ok" and corr_ok is False)) and bid not in seen_wa:
            seen_wa.add(bid)
            wrong_acc_failures.append({
                "bench_id": bid,
                "wrong_acc": wa,
                "correctness_ok": corr_ok,
                "verdict": verdict or "FAILED_CORRECTNESS",
            })

        delta_pct = item.get("delta_pct")
        try:
            delta_val = float(delta_pct) if delta_pct is not None else None
        except (TypeError, ValueError):
            delta_val = None
        if (verdict == "REGRESSED" or (delta_val is not None and delta_val > 5.0)) and bid not in seen_reg:
            seen_reg.add(bid)
            regressed.append({
                "bench_id": bid,
                "delta_pct": delta_val,
                "speedup_ratio": item.get("speedup_ratio"),
                "verdict": verdict or "REGRESSED",
            })

    overall = str((comparison or {}).get("overall_verdict") or "").upper()
    counts = dict((comparison or {}).get("counts") or {}) if isinstance(comparison, dict) else {}

    if wrong_acc_failures or overall == "FAILED_CORRECTNESS":
        return False, {
            "ok": False,
            "status": "failed_wrong_acc",
            "suite": suite,
            "trials": int(trials),
            "baseline_path": str(baseline),
            "rc": int(res.get("rc", 1)),
            "overall_verdict": overall or "FAILED_CORRECTNESS",
            "wrong_acc_failures": wrong_acc_failures,
            "regressed": regressed,
            "counts": counts,
        }
    if regressed or overall == "REGRESSED":
        # Borderline (5%..10%) regressions under concurrent host load with WrongAcc == 0
        # get one higher-trial confirmation run (trials=5) before triggering rollback.
        # Real regressions still fail closed; WrongAcc != 0 NEVER retries.
        is_live_runner = runner is None or runner is default_runner
        borderline = (
            confirm_borderline_retry
            and is_live_runner
            and not wrong_acc_failures
            and bool(regressed)
            and all(
                r.get("delta_pct") is not None and float(r["delta_pct"]) <= 10.0
                for r in regressed
            )
        )
        if borderline:
            return run_axon_selfbench_gate(
                suite=suite,
                trials=max(5, int(trials) + 2),
                baseline_path=baseline_path,
                runner=runner,
                selfbench_script=selfbench_script,
                timeout=timeout,
                confirm_borderline_retry=False,
                loadavg_fn=loadavg_fn,
            )
        # Under heavy concurrent host CPU saturation (e.g., cargo builds at Nice=0 starving
        # Nice=15 selfbench), defer safely with rollback rather than false-alarming failed_selfbench.
        # WrongAcc != 0 has already failed closed above and NEVER defers.
        eff_load_fn = loadavg_fn if loadavg_fn is not None else (os.getloadavg if is_live_runner else None)
        if eff_load_fn is not None and not wrong_acc_failures:
            try:
                load1 = float(eff_load_fn()[0])
            except (OSError, IndexError, TypeError, ValueError):
                load1 = 0.0
            load_thresh = max(8.0, float(os.cpu_count() or 8) * 0.25)
            if load1 >= load_thresh:
                return False, {
                    "ok": False,
                    "status": "deferred_host_load",
                    "suite": suite,
                    "trials": int(trials),
                    "baseline_path": str(baseline),
                    "rc": int(res.get("rc", 1)),
                    "overall_verdict": overall or "REGRESSED",
                    "wrong_acc_failures": wrong_acc_failures,
                    "regressed": regressed,
                    "counts": counts,
                    "host_load1": round(load1, 2),
                    "load_threshold": round(load_thresh, 2),
                }
        return False, {
            "ok": False,
            "status": "failed_regression",
            "suite": suite,
            "trials": int(trials),
            "baseline_path": str(baseline),
            "rc": int(res.get("rc", 1)),
            "overall_verdict": overall or "REGRESSED",
            "wrong_acc_failures": wrong_acc_failures,
            "regressed": regressed,
            "counts": counts,
        }
    if not res.get("ok") and overall not in ("PASS", "IMPROVED", "NEW"):
        return False, {
            "ok": False,
            "status": "failed_error",
            "suite": suite,
            "trials": int(trials),
            "baseline_path": str(baseline),
            "rc": int(res.get("rc", 1)),
            "overall_verdict": overall or "ERROR",
            "wrong_acc_failures": wrong_acc_failures,
            "regressed": regressed,
            "counts": counts,
            "stderr": str(res.get("stderr") or "")[-300:],
        }
    return True, {
        "ok": True,
        "status": "passed",
        "suite": suite,
        "trials": int(trials),
        "baseline_path": str(baseline),
        "rc": int(res.get("rc", 0)),
        "overall_verdict": overall or "PASS",
        "wrong_acc_failures": [],
        "regressed": [],
        "counts": counts,
    }


def render_status_md(runs: list[dict[str, Any]]) -> str:
    lines = ["# Axon Ecosystem Auto-Upgrade Status", ""]
    if not runs:
        return "\n".join(lines + ["_no runs recorded_", ""])
    last = runs[-1]
    lines += [f"- last run: {last.get('started_utc', '-')} ({last.get('mode', '-')})",
              f"- blackout active at start: {last.get('blackout_active')}",
              f"- blackout window: {BLACKOUT_LABEL} (GPU0 / GPU1 / evo hard guard)"]
    lock_info = last.get("superopt_lockfile")
    if isinstance(lock_info, dict):
        sha_short = (str(lock_info.get("lockfile_sha256") or "-")[:12])
        lines.append(
            f"- superopt lockfile: status={lock_info.get('status', '-')} "
            f"verified_wins={lock_info.get('verified_wins_count', len(lock_info.get('verified_wins') or []))} "
            f"quarantined_nonzero_wa={lock_info.get('quarantined_count', len(lock_info.get('quarantined_nonzero_wa') or []))} "
            f"sha256={sha_short}"
        )
    lines += ["",
              "| component | status | head | wall_ms | detail |",
              "|---|---|---|---|---|"]
    for c in last.get("components", []):
        detail = str(c.get("detail", "")).replace("|", "/").replace("\n", " ")[:100]
        lines.append(f"| {c.get('component')} | {c.get('status')} | "
                     f"{str(c.get('head') or '-')[:12]} | {c.get('wall_ms', 0)} | {detail} |")
    lines += ["", f"_ledger runs: {len(runs)}_", ""]
    return "\n".join(lines)


def write_status_md(runs: list[dict[str, Any]], path: Path = STATUS_MD_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(render_status_md(runs), encoding="utf-8")
    os.replace(tmp, path)


def status_report(
    path: Path = LEDGER_PATH,
    lockfile_path: Path | None = None,
) -> dict[str, Any]:
    runs = read_ledger(path)
    lf_path = lockfile_path if lockfile_path is not None else (Path(path).parent / SUPEROPT_LOCKFILE_PATH.name)
    lock_summary = inspect_superopt_lockfile(lf_path)
    if not runs:
        return {"schema": SCHEMA, "runs": 0, "components": {}, "superopt_lockfile": lock_summary}
    last = runs[-1]
    comps = {c["component"]: {"status": c["status"], "head": c.get("head", ""),
                              "detail": c.get("detail", "")}
             for c in last.get("components", [])}
    return {"schema": SCHEMA, "runs": len(runs),
            "last_run_utc": last.get("started_utc", ""), "components": comps,
            "superopt_lockfile": lock_summary}


@dataclass
class Component:
    name: str
    repo: str
    branch: str
    watch_paths: list[str]
    gpu_serving: bool = False          # blackout-gated (GPU 0 / GPU 1 / evo)
    services: list[str] = field(default_factory=list)   # restart targets


COMPONENTS: list[Component] = [
    Component("loopgate", "/home/cklaus/projects/trainloop", "cere-t4",
              ["gateway", "lib", "bin"]),
    Component("micode", "/home/cklaus/projects/aicoding/micode", "main", ["crates"]),
    Component("axon_daemons", AXON_REPO, "main",
              ["tools/forge_inkling_eval", "crates/axon-loopgate-tee",
               "crates/axon-fusen-fast", "crates/axon-fusen-router"],
              services=list(AXON_DAEMONS) + ["axon-loopgate-tee"]),
    Component("axon_compiler", AXON_REPO, "main",
              ["crates/axon-core", "crates/axon-polyglot", "crates/axon-codegen",
               "crates/axon-superopt", "crates/axon-vm", "crates/axon-cli",
               "crates/axon-rt", "crates/axon-rt-ai", "crates/axon-canonical",
               "crates/axon-wasm"]),
    Component("cere_math", CERE_REPO, "main",
              ["crates/cere-math", "crates/cere-compiler/src/safetensors.rs",
               "executor/models"]),
    Component("gpu0_inkling_front", CERE_REPO, "main", ["deploy/inkling-dev-front"],
              gpu_serving=True, services=["cere-inkling-dev-front"]),
    Component("gpu0_inkling_serve", CERE_REPO, "main",
              ["configs/runtime/native-g0-inkling-fast.toml", "cered",
               "scripts/live/inkling_dev.py"],
              gpu_serving=True, services=["cere-inkling-dev"]),
    Component("gpu1_prod_t4", CERE_REPO, "main",
              ["configs/runtime/prod-t4.toml", "cered"],
              gpu_serving=True, services=["cere-t4"]),
    Component("evo_serve", EVO_CERE_REPO, "main",
              ["configs/runtime", "cered", "deploy/install-evo-serve.sh"],
              gpu_serving=True),
]
COMPONENT_NAMES = [c.name for c in COMPONENTS] + ["editswap_active"]


@dataclass
class Paths:
    """Every filesystem location the upgrader writes; overridable for tests."""
    state_dir: Path = TELEMETRY_DIR
    micode_bin: Path = MICODE_BIN
    axon_target: Path = AXON_TARGET_DIR
    toolchains_toml: Path = TOOLCHAINS_TOML
    compilebench: Path = COMPILEBENCH
    front_bin: Path = FRONT_BIN_DIR / "inkling-dev-front"
    editswap_manifest: Path = EDITSWAP_MANIFEST
    superopt_lockfile: Path | None = None
    selfbench_baseline: Path | None = None
    selfbench_script: Path = SELFBENCH_SCRIPT

    @property
    def last_shas(self) -> Path:
        return self.state_dir / LAST_SHAS_PATH.name

    @property
    def ledger(self) -> Path:
        return self.state_dir / LEDGER_PATH.name

    @property
    def status_md(self) -> Path:
        return self.state_dir / STATUS_MD_PATH.name

    @property
    def lock(self) -> Path:
        return self.state_dir / LOCK_PATH.name

    @property
    def lockfile(self) -> Path:
        return (self.superopt_lockfile if self.superopt_lockfile is not None
                else self.state_dir / SUPEROPT_LOCKFILE_PATH.name)

    @property
    def baseline(self) -> Path:
        return (self.selfbench_baseline if self.selfbench_baseline is not None
                else self.state_dir / SELFBENCH_BASELINE_PATH.name)


def find_keys(obj: Any, names: set[str]) -> list[Any]:
    """Recursively collect values whose lower-cased key is in `names`."""
    found: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in names:
                found.append(v)
            found.extend(find_keys(v, names))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(find_keys(v, names))
    return found


ORACLE_BAD = r"ORACLE_MISMATCH|RUN_FAILED|BUILD_FAILED|COMPILE_FAILED|INVALID"
WRONG_KEYS = {"wrongacc", "wrong_acc", "wrong_accepted", "heldout_wrong_accepted"}


def pinned_library_sha(config_text: str) -> str | None:
    m = re.search(r'^library_sha256\s*=\s*"([0-9a-f]{64})"\s*$', config_text, re.M)
    return m.group(1) if m else None


class AutoUpgrader:
    def __init__(self, *, apply: bool = False, only: str | None = None,
                 runner: Runner | None = None, clock: Clock | None = None,
                 http_probe: HttpProbe | None = None,
                 http_post: HttpPost | None = None,
                 busy_checker: BusyChecker | None = None,
                 ssh_runner: SshRunner | None = None,
                 sleep: Callable[[float], None] | None = None,
                 paths: Paths | None = None,
                 components: list[Component] | None = None,
                 operator_token: str | None = None,
                 probe_retries: int = 6, probe_delay: float = 5.0,
                 skip_selfbench: bool = False,
                 selfbench_suite: str = "axon-vm",
                 selfbench_trials: int = 2) -> None:
        self.apply = apply
        self.only = only
        self.runner = runner or default_runner
        self.clock = clock or utc_now
        self.http_probe = http_probe or default_http_probe
        self.http_post = http_post or default_http_post
        self.busy_checker = busy_checker or default_busy_checker
        self.ssh = ssh_runner or default_ssh_runner
        self.sleep = sleep or time.sleep
        self.paths = paths or Paths()
        self.components = components if components is not None else COMPONENTS
        self.operator_token = (operator_token if operator_token is not None
                               else os.environ.get("CERE_DEV_FRONT_OPERATOR_TOKEN"))
        self.probe_retries = probe_retries
        self.probe_delay = probe_delay
        self.skip_selfbench = skip_selfbench
        self.selfbench_suite = selfbench_suite
        self.selfbench_trials = selfbench_trials
        self.last_shas = load_last_shas(self.paths.last_shas)
        self.results: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- utils
    def _git(self, repo: str, *args: str) -> dict[str, Any]:
        return self.runner(["git", "-C", repo, *args], timeout=60)

    def _record(self, name: str, status: str, head: str, detail: str,
                t0: float, **extra: Any) -> dict[str, Any]:
        rec = {"component": name, "status": status, "head": head,
               "detail": detail,
               "wall_ms": round((time.monotonic() - t0) * 1000, 2), **extra}
        self.results.append(rec)
        return rec

    def blackout(self) -> bool:
        return in_blackout(self.clock())

    def probe(self, url: str, ok_codes: tuple[int, ...] = (200,),
              expect: Callable[[Any], bool] | None = None) -> tuple[bool, str]:
        why = "no attempt"
        for attempt in range(max(1, self.probe_retries)):
            try:
                res = self.http_probe(url)
                status, body = res if isinstance(res, tuple) else (res, None)
                if status in ok_codes and (expect is None or expect(body)):
                    return True, f"{status}"
                why = f"status {status} body {str(body)[:80]}"
            except Exception as exc:  # noqa: BLE001 - any probe failure retries
                why = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < self.probe_retries:
                self.sleep(self.probe_delay)
        return False, why

    def _repo_state(self, comp: Component) -> tuple[str, str, str]:
        head = self._git(comp.repo, "rev-parse", "HEAD")
        branch = self._git(comp.repo, "rev-parse", "--abbrev-ref", "HEAD")
        if not head["ok"]:
            return "", "", head["stderr"][-120:]
        return head["stdout"].strip(), branch["stdout"].strip(), ""

    def _changed(self, repo: str, last: str, head: str) -> list[str] | None:
        res = self._git(repo, "diff", "--name-only", f"{last}..{head}")
        if not res["ok"]:
            return None
        return [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]

    # ------------------------------------------------------------ the gate
    def evaluate(self, comp: Component,
                 deploy: Callable[[Component, str, list[str], float], None]) -> None:
        """Zero-work gate shared by every git-backed component."""
        t0 = time.monotonic()
        head, branch, err = self._repo_state(comp)
        if not head:
            self._record(comp.name, "error", "", f"git HEAD unavailable: {err}", t0)
            return
        expected_branch = _resolve_axon_branch() if comp.repo == AXON_REPO and comp.branch == 'main' else comp.branch
        if branch != expected_branch:
            self._record(comp.name, "skipped_wrong_branch", head,
                         f"on '{branch}', expected '{expected_branch}'", t0)
            return
        last = self.last_shas.get(comp.name, "")
        if not last:
            if self.apply:
                self.last_shas[comp.name] = head
            self._record(comp.name, "baseline_recorded" if self.apply
                         else "dry_run_baseline", head,
                         "first sight: recording baseline, nothing deployed", t0)
            return
        if last == head:
            self._record(comp.name, "up_to_date", head, "HEAD == last deployed", t0)
            return
        files = self._changed(comp.repo, last, head)
        if files is None:
            self._record(comp.name, "error", head,
                         f"git diff {last[:12]}..{head[:12]} failed", t0)
            return
        if not watch_hit(files, comp.watch_paths):
            if self.apply:
                self.last_shas[comp.name] = head
            self._record(comp.name, "up_to_date", head,
                         f"{len(files)} files changed, none in watch paths", t0)
            return
        if comp.gpu_serving and self.blackout():
            status = "skipped_blackout" if self.apply else "dry_run_blocked_blackout"
            self._record(comp.name, status, head,
                         f"{BLACKOUT_LABEL} hard blackout (GPU/evo untouched)", t0)
            return
        if not self.apply:
            self._record(comp.name, "dry_run_would_upgrade", head,
                         f"{len(files)} changed, watch hit", t0)
            return
        deploy(comp, head, files, t0)

    def _done(self, comp: Component, head: str, detail: str, t0: float) -> None:
        self.last_shas[comp.name] = head
        self._record(comp.name, "deployed", head, detail, t0)

    def _busy(self, comp: Component, head: str, t0: float, why: str) -> bool:
        if self.busy_checker():
            self._record(comp.name, "deferred_busy", head,
                         f"active micode exec workers; {why}", t0)
            return True
        return False

    # ------------------------------------------------------------- loopgate
    def deploy_loopgate(self, comp: Component, head: str, files: list[str],
                        t0: float) -> None:
        smoke = self.runner(["bin/trainloop", "test-libs"], cwd=comp.repo, timeout=900)
        if not smoke["ok"]:
            self._record(comp.name, "failed_test", head,
                         "smoke: " + smoke["stderr"][-160:], t0)
            return
        up = self.runner(["bin/trainloop", "upgrade"], cwd=comp.repo, timeout=1800)
        if not up["ok"]:
            self._record(comp.name, "failed_upgrade", head,
                         "upgrade: " + up["stderr"][-160:], t0)
            return
        ok, why = self.probe(GATEWAY_HEALTH_URL,
                             expect=lambda b: isinstance(b, dict)
                             and b.get("settings_rejections") == 0)
        if not ok:
            self._record(comp.name, "failed_health", head,
                         f"gateway health (settings_rejections==0): {why}", t0)
            return
        self._done(comp, head, "smoke ok, zero-downtime upgrade, health ok", t0)

    # --------------------------------------------------------------- micode
    def deploy_micode(self, comp: Component, head: str, files: list[str],
                      t0: float) -> None:
        if self._busy(comp, head, t0, "micode binary swap deferred"):
            return
        test = self.runner(["cargo", "test", "-p", "micode-core", "--lib"],
                           cwd=comp.repo, timeout=3600)
        if not test["ok"]:
            self._record(comp.name, "failed_test", head, test["stderr"][-160:], t0)
            return
        existing_rf = os.environ.get("RUSTFLAGS", "").strip()
        native_rf = (
            existing_rf
            if "target-cpu=" in existing_rf
            else (f"{existing_rf} -C target-cpu=native".strip() if existing_rf else "-C target-cpu=native")
        )
        new_bin = Path(comp.repo) / "target" / "dist" / "micode"
        axon_cli = Path("/usr/local/bin/axon")
        if (
            self.paths.micode_bin == Path("/usr/local/bin/micode")
            and axon_cli.is_file()
            and Path("/usr/local/bin/axon-polyglot").is_file()
        ):
            build = self.runner(
                [str(axon_cli), "build", str(comp.repo), "-p", "micode", "-o", str(new_bin)],
                cwd=comp.repo,
                env={"RUSTFLAGS": native_rf},
                timeout=3600,
            )
        else:
            build = self.runner(
                ["cargo", "build", "--profile", "dist", "-p", "micode"],
                cwd=comp.repo,
                env={"RUSTFLAGS": native_rf},
                timeout=3600,
            )
        if not new_bin.is_file():
            new_bin = Path(comp.repo) / "target" / "release" / "micode"
        if not build["ok"] or not new_bin.is_file():
            self._record(comp.name, "failed_build", head, build["stderr"][-160:], t0)
            return
        live = self.paths.micode_bin
        prev = live.with_name(live.name + ".prev")
        try:
            if live.is_file():
                shutil.copy2(live, prev)
            staged = live.with_name(live.name + ".new")
            shutil.copy2(new_bin, staged)
            os.chmod(staged, 0o755)
            os.replace(staged, live)           # atomic install
        except OSError as exc:
            self._record(comp.name, "failed_install", head, str(exc), t0)
            return
        ver = self.runner([str(live), "--version"], timeout=60)
        if not ver["ok"]:
            rolled = "no .prev available"
            if prev.is_file():
                try:
                    shutil.copy2(prev, live.with_name(live.name + ".rb"))
                    os.replace(live.with_name(live.name + ".rb"), live)
                    rolled = "rolled back to .prev"
                except OSError as exc:
                    rolled = f"ROLLBACK FAILED: {exc}"
            self._record(comp.name, "failed_health", head,
                         f"--version failed; {rolled}", t0, rolled=rolled)
            return
        # Keep HarnessBench's `micode` pin synced to the newly deployed local HEAD binary
        # so HarnessBench never lags local `main` between daily 03:23 AM cron runs.
        hb_sync_note = ""
        if live == Path("/usr/local/bin/micode"):
            pins_path = Path("/home/cklaus/projects/aicoding/harnessbench/harness-pins.json")
            if pins_path.is_file():
                try:
                    rel_dir = Path("/root/.cache/harnessbench-upgrade/micode/releases") / head
                    rel_bin = rel_dir / "bin" / "micode"
                    rel_bin.parent.mkdir(parents=True, exist_ok=True)
                    staged_hb = rel_bin.with_name("micode.new")
                    shutil.copy2(live, staged_hb)
                    os.chmod(staged_hb, 0o755)
                    os.replace(staged_hb, rel_bin)
                    (rel_dir / ".harness-upgrade-ok").write_text(_iso(self.clock()) + "\n", encoding="utf-8")
                    pins_doc = json.loads(pins_path.read_text(encoding="utf-8"))
                    if isinstance(pins_doc, dict):
                        prev_rel = (pins_doc.get("micode") or {}).get("release")
                        pins_doc["micode"] = {
                            "sha": head,
                            "patches": 0,
                            "entry": str(rel_bin),
                            "release": str(rel_dir),
                            "promotedAt": _iso(self.clock()),
                            **({"previousRelease": prev_rel} if prev_rel and prev_rel != str(rel_dir) else {}),
                        }
                        tmp_pins = pins_path.with_suffix(f".json.tmp.{os.getpid()}")
                        tmp_pins.write_text(json.dumps(pins_doc, indent=2) + "\n", encoding="utf-8")
                        os.replace(tmp_pins, pins_path)
                        hb_sync_note = ", harness-pins synced"
                except (OSError, json.JSONDecodeError):
                    pass
        self._done(comp, head, f"tests ok, atomic install, --version ok{hb_sync_note}", t0)

    # --------------------------------------------------------- axon_daemons
    def deploy_axon_daemons(self, comp: Component, head: str, files: list[str],
                            t0: float) -> None:
        names = {f[len(DAEMON_DIR):] for f in files if f.startswith(DAEMON_DIR)}
        affected = [svc for svc, (_, src, tst) in AXON_DAEMONS.items()
                    if src in names or (tst and tst in names)]
        affected_rust = [
            name for name, (crate_dir, _pkg, _unit, _url) in RUST_AXON_DAEMONS.items()
            if watch_hit(files, [crate_dir])
        ]
        if not affected and not affected_rust:
            self._done(comp, head, "no daemon source changed; nothing restarted", t0)
            return
        busy_targets = list(affected) + [
            RUST_AXON_DAEMONS[n][2] for n in affected_rust if RUST_AXON_DAEMONS[n][2]
        ]
        if any(s in BUSY_GATED for s in busy_targets) and \
                self._busy(comp, head, t0, f"would restart {busy_targets}"):
            return
        for svc in affected:
            tst = AXON_DAEMONS[svc][2]
            if tst:
                res = self.runner([sys.executable, "-m", "unittest",
                                   DAEMON_DIR + tst], cwd=comp.repo, timeout=900)
                if not res["ok"]:
                    self._record(comp.name, "failed_test", head,
                                 f"{tst}: {res['stderr'][-160:]}", t0)
                    return
        for rname in affected_rust:
            crate_dir, pkg, _unit, _url = RUST_AXON_DAEMONS[rname]
            # Support both workspace member crates (`-p <pkg>`) and standalone crates
            # excluded from root `Cargo.toml` (e.g. `crates/axon-fusen-fast`) via `--manifest-path`.
            root_toml = Path(comp.repo) / "Cargo.toml"
            crate_toml = Path(comp.repo) / crate_dir / "Cargo.toml"
            is_standalone = False
            if crate_toml.is_file() and root_toml.is_file():
                try:
                    root_txt = root_toml.read_text(encoding="utf-8", errors="replace")
                    if f'"{crate_dir}"' not in root_txt and f"'{crate_dir}'" not in root_txt:
                        is_standalone = True
                except OSError:
                    is_standalone = False
            if is_standalone:
                test_cmd = ["cargo", "test", "--release", "--manifest-path", str(crate_toml)]
                build_cmd = ["cargo", "build", "--release", "--manifest-path", str(crate_toml)]
            else:
                test_cmd = ["cargo", "test", "--release", "-p", pkg]
                build_cmd = ["cargo", "build", "--release", "-p", pkg]
            rtst = self.runner(test_cmd, cwd=comp.repo, timeout=1800)
            if not rtst["ok"]:
                self._record(comp.name, "failed_test", head,
                             f"{pkg}: {rtst['stderr'][-160:]}", t0)
                return
            rbld = self.runner(build_cmd, cwd=comp.repo, timeout=1800)
            if not rbld["ok"]:
                self._record(comp.name, "failed_build", head,
                             f"{pkg}: {rbld['stderr'][-160:]}", t0)
                return
        restarted: list[str] = []
        built_only: list[str] = []
        for svc in affected:
            rs = self.runner(["systemctl", "restart", svc], timeout=120)
            if not rs["ok"]:
                self._record(comp.name, "failed_restart", head,
                             f"{svc}: {rs['stderr'][-160:]}", t0, restarted=restarted)
                return
            restarted.append(svc)
            ok, why = self.probe(f"http://127.0.0.1:{AXON_DAEMONS[svc][0]}/healthz")
            if not ok:
                self._record(comp.name, "failed_health", head,
                             f"{svc} /healthz: {why}", t0, restarted=restarted)
                return
        # Auto-sync detached cere-math-rsi-runtime worktree whenever tools/cere_intelligence/ changes
        if any(f.startswith("tools/cere_intelligence/") for f in files):
            rt_wt = Path("/var/lib/axon-forge/cere-math-rsi-runtime")
            if (rt_wt / ".git").exists():
                self.runner(["git", "-C", str(rt_wt), "checkout", "--detach", head], timeout=30)
        for rname in affected_rust:
            _crate_dir, pkg, unit, health_url = RUST_AXON_DAEMONS[rname]
            if not unit:
                built_only.append(pkg)
                continue
            rs = self.runner(["systemctl", "restart", unit], timeout=120)
            if not rs["ok"]:
                self._record(comp.name, "failed_restart", head,
                             f"{unit}: {rs['stderr'][-160:]}", t0, restarted=restarted)
                return
            restarted.append(unit)
            if health_url:
                ok, why = self.probe(health_url)
                if not ok:
                    self._record(comp.name, "failed_health", head,
                                 f"{unit} {health_url}: {why}", t0, restarted=restarted)
                    return
        detail_parts = []
        if restarted:
            detail_parts.append(f"restarted {restarted}")
        if built_only:
            detail_parts.append(f"rebuilt {built_only}")
        self._done(comp, head, "; ".join(detail_parts) or "up_to_date", t0)

    # -------------------------------------------------------- axon_compiler
    def deploy_axon_compiler(self, comp: Component, head: str, files: list[str],
                             t0: float) -> None:
        build = self.runner(["cargo", "build", "--release", "-p", "axon-core",
                             "--bin", "axon"], cwd=comp.repo, timeout=3600)
        built = Path(comp.repo) / "target" / "release" / "axon"
        if not build["ok"] or not built.is_file():
            self._record(comp.name, "failed_build", head, build["stderr"][-160:], t0)
            return
        rt_dir = self.paths.compilebench / ".toolchains" / "axon-runtime"
        snap_json = self.paths.compilebench / ".toolchains" / "axon-src" / "SNAPSHOT.json"
        if rt_dir.is_dir():
            for profile, extra in (("release", ["--release"]), ("debug", [])):
                rt_build = self.runner(
                    ["cargo", "build", *extra, "-p", "axon-rt", "-p", "axon-rt-ai"],
                    cwd=comp.repo, timeout=3600)
                if not rt_build["ok"]:
                    self._record(comp.name, "failed_build", head,
                                 f"axon-rt ({profile}): " + rt_build["stderr"][-160:], t0)
                    return
        # Keep `axon-polyglot` release binary synced with `axon-core` for CompileBench polyglot rows.
        poly_bin = Path(comp.repo) / "target" / "release" / "axon-polyglot"
        if watch_hit(files, ["crates/axon-polyglot"]) or not poly_bin.is_file():
            poly_build = self.runner(
                ["cargo", "build", "--release", "-p", "axon-polyglot"],
                cwd=comp.repo, timeout=3600)
            if not poly_build["ok"]:
                self._record(comp.name, "failed_build", head,
                             "axon-polyglot: " + poly_build["stderr"][-160:], t0)
                return
        target = self.paths.axon_target / "release" / "axon"
        toml = self.paths.toolchains_toml
        bak, toml_bak = target.with_name("axon.prev"), toml.with_name(toml.name + ".prev")
        snap_bak = snap_json.with_name("SNAPSHOT.json.prev")
        rt_backups: list[tuple[Path, Path]] = []
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                shutil.copy2(target, bak)
            old_toml = toml.read_text(encoding="utf-8") if toml.is_file() else ""
            toml_bak.write_text(old_toml, encoding="utf-8")
            staged = target.with_name("axon.new")
            shutil.copy2(built, staged)
            os.chmod(staged, 0o755)
            os.replace(staged, target)
            if poly_bin.is_file():
                poly_target = target.with_name("axon-polyglot")
                poly_staged = target.with_name("axon-polyglot.new")
                shutil.copy2(poly_bin, poly_staged)
                os.chmod(poly_staged, 0o755)
                os.replace(poly_staged, poly_target)
            # Also keep system PATH `/usr/local/bin/{axon,axon-polyglot}` synced on live host.
            if target == Path("/home/cklaus/projects/aicoding/compilebench/.toolchains/axon-target/release/axon"):
                for name, src_b in (("axon", built), ("axon-polyglot", poly_bin)):
                    if src_b.is_file():
                        sys_dst = Path("/usr/local/bin") / name
                        sys_staged = sys_dst.with_name(name + ".new")
                        shutil.copy2(src_b, sys_staged)
                        os.chmod(sys_staged, 0o755)
                        os.replace(sys_staged, sys_dst)
            new_toml, n = re.subn(r'^(ref\s*=\s*)"[0-9a-f]{7,40}"',
                                  rf'\g<1>"{head}"', old_toml, count=1, flags=re.M)
            if n:
                toml.write_text(new_toml, encoding="utf-8")
            # Keep compilebench provenance (SNAPSHOT.json + axon-runtime RUNTIME.json)
            # in sync with toolchains.toml so probe.py does not fail with SNAPSHOT_MISMATCH.
            if snap_json.is_file():
                shutil.copy2(snap_json, snap_bak)
                try:
                    snap_doc = json.loads(snap_json.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    snap_doc = {"source": comp.repo}
                subj = self._git(comp.repo, "log", "-1", "--format=%s", head)
                snap_doc.update({
                    "source": comp.repo,
                    "commit": head,
                    "subject": subj["stdout"].strip() if subj["ok"] else snap_doc.get("subject", ""),
                    "dirty": False,
                    "snapshot_utc": _iso(self.clock()),
                })
                snap_json.write_text(json.dumps(snap_doc, indent=2) + "\n", encoding="utf-8")
            if rt_dir.is_dir():
                rustc_res = self.runner(["rustc", "--version"], cwd=comp.repo, timeout=30)
                rustc_ver = rustc_res["stdout"].strip() if rustc_res["ok"] else ""
                for profile in ("release", "debug"):
                    prof_dir = rt_dir / profile
                    prof_dir.mkdir(parents=True, exist_ok=True)
                    libs_meta: dict[str, dict[str, Any]] = {}
                    for lib_name in ("libaxon_rt.a", "libaxon_rt_ai.a"):
                        src_lib = Path(comp.repo) / "target" / profile / lib_name
                        dst_lib = prof_dir / lib_name
                        if src_lib.is_file():
                            if dst_lib.is_file():
                                lib_bak = dst_lib.with_name(lib_name + ".prev")
                                shutil.copy2(dst_lib, lib_bak)
                                rt_backups.append((lib_bak, dst_lib))
                            staged_lib = dst_lib.with_name(lib_name + ".new")
                            shutil.copy2(src_lib, staged_lib)
                            os.replace(staged_lib, dst_lib)
                        if dst_lib.is_file():
                            raw = dst_lib.read_bytes()
                            libs_meta[lib_name] = {
                                "bytes": len(raw),
                                "sha256": hashlib.sha256(raw).hexdigest(),
                            }
                    rt_json = prof_dir / "RUNTIME.json"
                    if rt_json.is_file():
                        rt_json_bak = prof_dir / "RUNTIME.json.prev"
                        shutil.copy2(rt_json, rt_json_bak)
                        rt_backups.append((rt_json_bak, rt_json))
                        try:
                            prev_rt = json.loads(rt_json.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            prev_rt = {}
                    else:
                        prev_rt = {}
                    rt_doc = {
                        "profile": profile,
                        "rustc": rustc_ver or prev_rt.get("rustc", ""),
                        "snapshot_commit": head,
                        "libs": libs_meta,
                    }
                    rt_json.write_text(json.dumps(rt_doc, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            self._record(comp.name, "failed_install", head, str(exc), t0)
            return
        def _rollback_compiler() -> list[str]:
            rolled: list[str] = []
            try:
                if bak.is_file():
                    os.replace(bak, target)
                    rolled.append("axon")
                if toml_bak.is_file():
                    os.replace(toml_bak, toml)
                    rolled.append("toolchains.toml")
                if snap_bak.is_file():
                    os.replace(snap_bak, snap_json)
                    rolled.append("SNAPSHOT.json")
                for bpath, dpath in rt_backups:
                    if bpath.is_file():
                        os.replace(bpath, dpath)
                if rt_backups:
                    rolled.append("axon-runtime")
            except OSError as exc:
                rolled.append(f"ROLLBACK FAILED: {exc}")
            return rolled

        oracle = self.runner(
            [sys.executable, "harness/run.py", "--bench", "hello", "--lang", "axon",
             "--runs", "1", "--compile-runs", "1", "--no-profile", "--no-drop-caches"],
            cwd=str(self.paths.compilebench), timeout=1800)
        if not self.oracle_clean(oracle):
            rolled = _rollback_compiler()
            diag = (oracle.get("stdout") or oracle.get("stderr") or "").strip().splitlines()
            tail = diag[-1][:140] if diag else "no output"
            self._record(comp.name, "failed_oracle", head,
                         f"1-bench oracle failed (WrongAcc must be 0): {tail}; rolled {rolled}",
                         t0, rolled=rolled)
            return

        if not self.skip_selfbench:
            sb_ok, sb_info = run_axon_selfbench_gate(
                suite=self.selfbench_suite,
                trials=self.selfbench_trials,
                baseline_path=self.paths.baseline,
                runner=self.runner,
                selfbench_script=self.paths.selfbench_script,
            )
            if not sb_ok:
                rolled = _rollback_compiler()
                sb_status = str(sb_info.get("status") or "failed_selfbench")
                sb_verdict = str(sb_info.get("overall_verdict") or sb_status)
                if sb_status == "deferred_host_load":
                    self._record(
                        comp.name,
                        "deferred_busy",
                        head,
                        f"axon-selfbench deferred under high host CPU load ({sb_info.get('host_load1')}); rolled {rolled}",
                        t0,
                        rolled=rolled,
                        selfbench=sb_info,
                    )
                    return
                self._record(
                    comp.name,
                    "failed_selfbench",
                    head,
                    f"axon-selfbench gate failed ({sb_status}/{sb_verdict}); rolled {rolled}",
                    t0,
                    rolled=rolled,
                    selfbench=sb_info,
                )
                return
        else:
            sb_info = {
                "ok": True,
                "status": "skipped_by_flag",
                "suite": self.selfbench_suite,
                "trials": self.selfbench_trials,
            }

        self.last_shas[comp.name] = head
        self._record(
            comp.name,
            "deployed",
            head,
            f"rebuilt, ref+provenance updated, 1-bench oracle WrongAcc==0, selfbench={sb_info.get('status')}",
            t0,
            selfbench=sb_info,
        )

    @staticmethod
    def oracle_clean(res: dict[str, Any]) -> bool:
        """WrongAcc == 0: clean exit, >=1 OK cell, no oracle-mismatch/failure status."""
        text = res.get("stdout", "") + "\n" + res.get("stderr", "")
        if not res.get("ok") or re.search(ORACLE_BAD, text):
            return False
        return bool(re.search(r": OK\s*$", text, re.M))

    # ------------------------------------------------------------ cere_math
    def deploy_cere_math(self, comp: Component, head: str, files: list[str],
                         t0: float) -> None:
        test = self.runner(
            ["cargo", "test", "-p", "cere-math", "--release"],
            cwd=comp.repo, timeout=1800,
        )
        if not test["ok"]:
            self._record(comp.name, "failed_test", head,
                         "cargo test -p cere-math --release: " + test["stderr"][-160:], t0)
            return
        build = self.runner(
            ["cargo", "build", "--release", "-p", "cere-math", "--bin", "cere-math"],
            cwd=comp.repo, timeout=1800,
        )
        if not build["ok"]:
            self._record(comp.name, "failed_build", head,
                         "cargo build cere-math: " + build["stderr"][-160:], t0)
            return
        bin_path = Path(comp.repo) / "target" / "release" / "cere-math"
        smoke = self.runner([str(bin_path), "doctor", "--json"], cwd=comp.repo, timeout=60)
        if not smoke["ok"]:
            self._record(comp.name, "failed_health", head,
                         "cere-math doctor --json: " + (smoke["stderr"] or smoke["stdout"])[-160:], t0)
            return
        raw_out = str(smoke.get("stdout") or "").strip()
        if raw_out:
            try:
                doc = json.loads(raw_out)
                if isinstance(doc, dict) and str(doc.get("status", "ok")).lower() != "ok":
                    self._record(comp.name, "failed_health", head,
                                 f"cere-math doctor status={doc.get('status')!r}", t0)
                    return
            except json.JSONDecodeError:
                self._record(comp.name, "failed_health", head,
                             "cere-math doctor --json returned non-JSON output", t0)
                return
        self._done(comp, head, "cargo test --release ok, release binary built, doctor --json ok", t0)

    # ---------------------------------------------------- cere shared helpers
    def _build_cache_libraries(self, comp: Component) -> list[Path]:
        """Return build-cache `libcere_executor.so` paths sorted newest-mtime first."""
        cands: list[Path] = []
        seen: set[Path] = set()
        repo_p = Path(comp.repo)
        for cache_root in (repo_p.parent / "wt" / "build-cache", repo_p / "wt" / "build-cache"):
            if not cache_root.is_dir():
                continue
            for p in cache_root.glob("*/build/libcere_executor.so"):
                if p.is_file() and p not in seen:
                    seen.add(p)
                    cands.append(p)
        cands.sort(key=lambda p: p.stat().st_mtime if p.is_file() else 0.0, reverse=True)
        return cands

    def _resolve_pinned_library(
        self,
        comp: Component,
        config_rel: str,
        primary_lib: Path,
        *,
        search_build_cache: bool = False,
    ) -> tuple[bool, Path | None, str]:
        """Find the library whose sha256 matches `library_sha256` pinned at HEAD.

        Checks `primary_lib` first; when `search_build_cache=True` and `primary_lib` is
        missing or stale, scans `../wt/build-cache/*/build/libcere_executor.so` for an
        exact sha256 match.
        """
        cfg = self._git(comp.repo, "show", f"HEAD:{config_rel}")
        pinned = pinned_library_sha(cfg["stdout"]) if cfg["ok"] else None
        if not pinned:
            return False, None, f"no library_sha256 pinned in {config_rel}"
        primary_exists = primary_lib.is_file() or self.runner(
            ["test", "-f", str(primary_lib)], timeout=10)["ok"]
        actual = ""
        if primary_exists:
            h = self.runner(["sha256sum", str(primary_lib)], timeout=120)
            actual = h["stdout"].split()[0] if h["ok"] and h["stdout"].split() else ""
            if actual == pinned:
                return True, primary_lib, pinned
        scanned = 0
        if search_build_cache:
            for cand in self._build_cache_libraries(comp):
                if cand == primary_lib:
                    continue
                scanned += 1
                hc = self.runner(["sha256sum", str(cand)], timeout=120)
                c_sha = hc["stdout"].split()[0] if hc["ok"] and hc["stdout"].split() else ""
                if c_sha == pinned:
                    return True, cand, pinned
        if not primary_exists and scanned == 0:
            return False, None, f"{primary_lib} not built yet"
        suffix = f" (scanned {scanned} build-cache entries)" if search_build_cache else ""
        return False, None, (f"library_sha256 mismatch: built {actual[:12] or '?'} "
                             f"!= pinned {pinned[:12]}{suffix}")

    def _pinned_vs_built(self, comp: Component, config_rel: str,
                         library: Path) -> tuple[bool, str]:
        """library_sha256 pinned at HEAD must equal the built library's sha256."""
        ok, _resolved, info = self._resolve_pinned_library(
            comp, config_rel, library, search_build_cache=False)
        return ok, info

    def _readlink(self, link: Path) -> str:
        res = self.runner(["readlink", "-f", str(link)], timeout=10)
        return res["stdout"].strip() if res["ok"] else ""

    def _relink(self, link: Path, target: str) -> bool:
        tmp = f"{link}.rollback"
        a = self.runner(["ln", "-sfn", target, tmp], timeout=30)
        b = self.runner(["mv", "-T", tmp, str(link)], timeout=30) if a["ok"] else a
        return bool(b["ok"])

    def _cere_cycle(self, comp: Component, head: str, t0: float, *, install: list[str],
                    link: Path, unit: str, url: str, ok_codes: tuple[int, ...],
                    detail: str) -> None:
        """installer -> restart -> probe; relink previous install on failure."""
        prev = self._readlink(link)
        ins = self.runner(install, cwd=comp.repo, timeout=3600)
        if not ins["ok"]:
            self._record(comp.name, "failed_install", head,
                         "installer: " + ins["stderr"][-160:], t0)
            return
        rs = self.runner(["systemctl", "restart", unit], timeout=180)
        ok, why = (self.probe(url, ok_codes) if rs["ok"]
                   else (False, "restart: " + rs["stderr"][-120:]))
        if ok:
            self._done(comp, head, detail, t0)
            return
        rolled = "no previous install to relink"
        if prev and prev != self._readlink(link):
            good = self._relink(link, prev) and self.runner(
                ["systemctl", "restart", unit], timeout=180)["ok"]
            rolled = (f"relinked previous {Path(prev).name[:12]}" if good
                      else "ROLLBACK FAILED")
        self._record(comp.name, "failed_health", head, f"{unit}: {why}; {rolled}",
                     t0, rolled=rolled)

    # ---------------------------------------------------- gpu0 inkling front
    def deploy_gpu0_front(self, comp: Component, head: str, files: list[str],
                          t0: float) -> None:
        if self._busy(comp, head, t0, "would restart cere-inkling-dev-front"):
            return
        test = self.runner(["go", "test", "./deploy/inkling-dev-front/..."],
                           cwd=comp.repo, env={"GO111MODULE": "off"}, timeout=1200)
        if not test["ok"]:
            self._record(comp.name, "failed_test", head, test["stderr"][-160:], t0)
            return
        live = self.paths.front_bin
        prev = live.with_name(live.name + ".prev")
        try:
            if live.is_file():
                shutil.copy2(live, prev)
        except OSError as exc:
            self._record(comp.name, "failed_install", head, f"backup: {exc}", t0)
            return
        ins = self.runner(["deploy/install-inkling-dev-front.sh"], cwd=comp.repo,
                          timeout=1800)
        rs = self.runner(["systemctl", "restart", "cere-inkling-dev-front"],
                         timeout=180) if ins["ok"] else ins
        ok, why = (self.probe(FRONT_URL, (200, 401)) if rs["ok"]
                   else (False, "install/restart: " + rs["stderr"][-120:]))
        if ok:
            self._done(comp, head, "go test ok, installer ok, :18485 alive", t0)
            return
        rolled = "no .prev to restore"
        if prev.is_file():
            try:
                shutil.copy2(prev, live.with_name(live.name + ".rb"))
                os.replace(live.with_name(live.name + ".rb"), live)
                good = self.runner(["systemctl", "restart", "cere-inkling-dev-front"],
                                   timeout=180)["ok"]
                rolled = "restored .prev" if good else "restored .prev, restart FAILED"
            except OSError as exc:
                rolled = f"ROLLBACK FAILED: {exc}"
        self._record(comp.name, "failed_health", head, f":18485: {why}; {rolled}",
                     t0, rolled=rolled)

    # --------------------------------------------------- gpu0 inkling serve
    def deploy_gpu0_serve(self, comp: Component, head: str, files: list[str],
                          t0: float) -> None:
        # Reconcile against live /opt/cere-inkling-dev/serve symlink in case an
        # out-of-band install-inkling-dev.sh already deployed all watch-path changes.
        live_link = Path("/opt/cere-inkling-dev/serve")
        live_target = self._readlink(live_link)
        live_sha = Path(live_target).name if live_target else ""
        if re.fullmatch(r"[0-9a-f]{40}", live_sha):
            if live_sha == head:
                self.last_shas[comp.name] = head
                self._record(comp.name, "up_to_date", head,
                             f"live symlink {live_sha[:12]} == HEAD", t0)
                return
            live_diff = self._changed(comp.repo, live_sha, head)
            if live_diff is not None and not watch_hit(live_diff, comp.watch_paths):
                self.last_shas[comp.name] = head
                self._record(
                    comp.name,
                    "up_to_date",
                    head,
                    f"live symlink {live_sha[:12]} covers all watch-path changes ({len(live_diff)} non-watched files to HEAD)",
                    t0,
                )
                return
        primary_lib = Path(comp.repo) / "build" / "native" / "libcere_executor.so"
        ok, resolved_lib, info = self._resolve_pinned_library(
            comp, "configs/runtime/native-g0-inkling-fast.toml", primary_lib,
            search_build_cache=True)
        if not ok or resolved_lib is None:
            self._record(comp.name, "skipped_not_built", head, info, t0)
            return
        pack_candidates = [
            Path(comp.repo) / "wt" / "arms" / head,
            Path(comp.repo).parent / "wt" / "arms" / head,
        ]
        pack = next((p for p in pack_candidates if p.is_dir()), pack_candidates[0])
        if not pack.is_dir():
            self._record(comp.name, "skipped_not_built", head,
                         f"arm-pack {pack} not built yet", t0)
            return
        if self._busy(comp, head, t0, "would restart cere-inkling-dev"):
            return
        if self.apply and not self.blackout():
            res = check_gpu0_reclaim_starvation(CERE_GPU0_STATUS, self.runner)
            if res.get("checked"):
                self._record("gpu0_reclaim",
                             "reclaimed" if res.get("reclaimed") else "reclaim_failed",
                             "", res.get("why", ""), t0)
        self._cere_cycle(
            comp, head, t0,
            install=["deploy/install-inkling-dev.sh", "--library", str(resolved_lib),
                     "--arm-pack", str(pack), head],
            link=Path("/opt/cere-inkling-dev/serve"), unit="cere-inkling-dev",
            url=FRONT_URL, ok_codes=(200, 401),
            detail=f"library_sha256 verified ({resolved_lib.parent.parent.name[:12]}), installer ok, cere-inkling-dev healthy")

    # ------------------------------------------------------- gpu1 prod t4
    def deploy_gpu1_prod_t4(self, comp: Component, head: str, files: list[str],
                            t0: float) -> None:
        lib = Path(comp.repo) / "build" / "native" / "libcere_executor.so"
        ok, info = self._pinned_vs_built(comp, "configs/runtime/prod-t4.toml", lib)
        if not ok:
            self._record(comp.name, "skipped_not_built", head, info, t0)
            return
        if self._busy(comp, head, t0, "would restart cere-t4"):
            return
        self._cere_cycle(
            comp, head, t0,
            install=["deploy/install-prod-t4.sh", "--library", str(lib), head],
            link=PROD_T4_LINK, unit="cere-t4", url=T4_URL, ok_codes=(200,),
            detail="library_sha256 verified, installer ok, :18307 /v1/models 200")

    # ------------------------------------------------------------- evo serve
    def evo_run(self, cmd: str) -> dict[str, Any]:
        return self.ssh(EVO_HOST, cmd)

    def run_evo(self, comp: Component) -> None:
        t0 = time.monotonic()
        if self.apply and self.blackout():       # never even open an ssh session
            self._record(comp.name, "skipped_blackout", "",
                         f"{BLACKOUT_LABEL} hard evo blackout", t0)
            return
        h = self.evo_run(f"git -C {comp.repo} rev-parse HEAD")
        if not h["ok"]:
            self._record(comp.name, "error", "", "ssh evo HEAD: " + h["stderr"][-120:], t0)
            return
        head = h["stdout"].strip()
        inst = self.evo_run(f"cat {EVO_INSTALL_JSON}")
        installed = ""
        if inst["ok"]:
            try:
                installed = str(json.loads(inst["stdout"]).get("commit", ""))
            except json.JSONDecodeError:
                installed = ""
        if installed == head:
            self.last_shas[comp.name] = head
            self._record(comp.name, "up_to_date", head, "INSTALL.json commit == HEAD", t0)
            return
        if installed:
            d = self.evo_run(f"git -C {comp.repo} diff --name-only {installed}..{head}")
            if d["ok"] and not watch_hit(d["stdout"].split(), comp.watch_paths):
                self._record(comp.name, "up_to_date", head,
                             "changes outside evo watch paths", t0)
                return
        if not self.apply:
            self._record(comp.name, "dry_run_would_upgrade", head,
                         f"installed {installed[:12] or '-'} != HEAD", t0)
            return
        lib = f"{comp.repo}/build/vulkan/libcere_executor_vulkan.so"
        if not self.evo_run(f"test -f {lib}")["ok"]:
            self._record(comp.name, "skipped_not_built", head,
                         "Vulkan libcere_executor_vulkan.so not built yet", t0)
            return
        prev = self.evo_run("readlink -f /opt/cere-evo/serve")["stdout"].strip()
        ins = self.evo_run(f"cd {comp.repo} && sudo deploy/install-evo-serve.sh "
                           f"--library {lib} {head}")
        if not ins["ok"]:
            self._record(comp.name, "failed_install", head,
                         "install-evo-serve.sh: " + ins["stderr"][-160:], t0)
            return
        self.evo_run("sudo systemctl restart cere-evo")
        ok, why = self._evo_health()
        if ok:
            self._done(comp, head, "installer ok, cere-evo healthy", t0)
            return
        rolled = "no previous install to relink"
        if prev:
            r = self.evo_run(f"sudo ln -sfn {prev} /opt/cere-evo/serve.rb && "
                             f"sudo mv -T /opt/cere-evo/serve.rb /opt/cere-evo/serve && "
                             f"sudo systemctl restart cere-evo")
            rolled = f"relinked {Path(prev).name[:12]}" if r["ok"] else "ROLLBACK FAILED"
        self._record(comp.name, "failed_health", head, f"evo: {why}; {rolled}", t0,
                     rolled=rolled)

    def _evo_health(self) -> tuple[bool, str]:
        why = "no attempt"
        for i in range(max(1, self.probe_retries)):
            r = self.evo_run(f"curl -s -m 5 -o /dev/null -w '%{{http_code}}' "
                             f"{EVO_HEALTH_URL}")
            code = r["stdout"].strip()
            if r["ok"] and code in ("200", "401"):
                return True, code
            why = f"http {code or r['stderr'][-60:]}"
            if i + 1 < self.probe_retries:
                self.sleep(self.probe_delay)
        return False, why

    # -------------------------------------------------------- editswap pin
    def _rsi_wrong_acc(self) -> list[Any]:
        """wrong_acc from rsi_loop_state.json, else the latest ledger cycle."""
        state = self.paths.state_dir / "rsi_loop_state.json"
        try:
            st = json.loads(state.read_text(encoding="utf-8"))
            if isinstance(st, dict):
                vals = find_keys(st, {"wrong_acc"})
                if vals:
                    return vals
        except (OSError, json.JSONDecodeError):
            pass
        ledger = self.paths.state_dir / "rsi_cycle_ledger.jsonl"
        try:
            lines = [ln for ln in ledger.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
            for ln in reversed(lines):
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    vals = find_keys(rec, {"wrong_acc"})
                    if vals:
                        return vals
        except OSError:
            pass
        return []

    def run_editswap(self) -> None:
        t0 = time.monotonic()
        name = "editswap_active"
        try:
            man = json.loads(self.paths.editswap_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._record(name, "up_to_date", "", "no active manifest", t0)
            return
        sha = str(man.get("adapter_weights_sha256", ""))
        compat = (man.get("parse_lora_compat") or {}).get("ok") is True
        wrong = find_keys(man, WRONG_KEYS)
        if not wrong and man.get("kl_anchor_ok") is True and "wrong_acc" not in man:
            # Manifest lacks an inline wrong_acc: fall back to the RSI loop
            # state file / latest ledger cycle before blocking promotion.
            wrong = self._rsi_wrong_acc()
        wrong_ok = bool(wrong) and all(str(w) in ("0", "False") for w in wrong)
        if not (sha and compat and wrong_ok):
            self._record(name, "skipped_not_eligible", sha,
                         f"gate: parse_lora_compat.ok={compat} wrong_acc={wrong or 'absent'}",
                         t0)
            return
        if self.last_shas.get(name) == sha:
            self._record(name, "up_to_date", sha, "adapter sha unchanged", t0)
            return
        if not self.apply:
            self._record(name, "dry_run_would_upgrade", sha, "pin readiness", t0)
            return
        detail = "pin readiness recorded"
        if self.operator_token:
            if self.blackout():
                detail += "; operator POST skipped (blackout)"
            else:
                try:
                    st, _ = self.http_post(
                        f"{EDITSWAP_ON_URL}?expected_sha256={sha}", b"",
                        {"Authorization": f"Bearer {self.operator_token}"})
                    if st != 200:
                        self._record(name, "failed_health", sha,
                                     f"operator on returned {st}", t0)
                        return
                    detail += "; operator on 200"
                except Exception as exc:  # noqa: BLE001
                    self._record(name, "failed_health", sha, f"operator on: {exc}", t0)
                    return
        self.last_shas[name] = sha
        self._record(name, "pin_ready", sha, detail, t0)

    # --------------------------------------------------------------- driver
    def run(self) -> dict[str, Any]:
        started = self.clock()
        t_start = time.monotonic()
        handlers = {
            "loopgate": self.deploy_loopgate, "micode": self.deploy_micode,
            "axon_daemons": self.deploy_axon_daemons,
            "axon_compiler": self.deploy_axon_compiler,
            "cere_math": self.deploy_cere_math,
            "gpu0_inkling_front": self.deploy_gpu0_front,
            "gpu0_inkling_serve": self.deploy_gpu0_serve,
            "gpu1_prod_t4": self.deploy_gpu1_prod_t4,
        }
        for comp in self.components:
            if self.only and self.only != comp.name:
                continue
            t0 = time.monotonic()
            try:
                if comp.name == "evo_serve":
                    self.run_evo(comp)
                else:
                    self.evaluate(comp, handlers[comp.name])
            except Exception as exc:  # noqa: BLE001 - one component never aborts the rest
                self._record(comp.name, "error", "", f"{type(exc).__name__}: {exc}", t0)
        if not self.only or self.only == "editswap_active":
            try:
                self.run_editswap()
            except Exception as exc:  # noqa: BLE001
                self._record("editswap_active", "error", "",
                             f"{type(exc).__name__}: {exc}", time.monotonic())
        if self.apply:
            save_last_shas(self.last_shas, self.paths.last_shas)
        superopt_lockfile = inspect_superopt_lockfile(self.paths.lockfile)
        return {"schema": SCHEMA, "mode": "apply" if self.apply else "dry_run",
                "started_utc": _iso(started), "finished_utc": _iso(self.clock()),
                "wall_ms": round((time.monotonic() - t_start) * 1000, 2),
                "only": self.only, "blackout_active": in_blackout(started),
                "superopt_lockfile": superopt_lockfile,
                "components": self.results}


def record_run(record: dict[str, Any], paths: Paths) -> None:
    append_ledger(record, paths.ledger)
    write_status_md(read_ledger(paths.ledger)[-200:], paths.status_md)
    if _rsi_ledger is not None:
        try:
            _rsi_ledger.record_auto_upgrade_run(record, telemetry_dir=paths.state_dir)
        except Exception:
            pass


# ---------------------------------------------------------------- self-test

def run_self_test() -> dict[str, Any]:
    """Offline invariants; never touches the network, repos or systemd."""
    def at(h: int, m: int) -> datetime:
        return datetime(2000, 1, 1, h, m, tzinfo=timezone.utc)  # EST (UTC-5)
    comp_map = {c.name: c for c in COMPONENTS}
    checks = {
        "blackout_0850": in_blackout(at(8, 50)), "blackout_0950": in_blackout(at(9, 50)),
        "blackout_1204": in_blackout(at(12, 4)),
        "open_0849": not in_blackout(at(8, 49)), "open_1205": not in_blackout(at(12, 5)),
        "open_0100": not in_blackout(at(1, 0)),
        "watch_dir": watch_hit(["crates/a/b.rs"], ["crates"]),
        "watch_miss": not watch_hit(["docs/a.md"], ["crates"]),
        "watch_no_prefix_bleed": not watch_hit(["cered2/x"], ["cered"]),
        "watch_axon_daemons_loopgate_tee": watch_hit(
            ["crates/axon-loopgate-tee/src/sse.rs"], comp_map["axon_daemons"].watch_paths),
        "watch_axon_daemons_fusen_fast": watch_hit(
            ["crates/axon-fusen-fast/src/proxy.rs"], comp_map["axon_daemons"].watch_paths),
        "watch_axon_compiler_polyglot": watch_hit(
            ["crates/axon-polyglot/src/frontend_ts.rs"], comp_map["axon_compiler"].watch_paths),
        "watch_axon_compiler_superopt": watch_hit(
            ["crates/axon-superopt/src/lib.rs"], comp_map["axon_compiler"].watch_paths),
        "watch_cere_math_crate": watch_hit(
            ["crates/cere-math/src/software.rs"], comp_map["cere_math"].watch_paths),
        "watch_cere_math_safetensors": watch_hit(
            ["crates/cere-compiler/src/safetensors.rs"], comp_map["cere_math"].watch_paths),
        "watch_cere_math_models": watch_hit(
            ["executor/models/inkling-2-mini.json"], comp_map["cere_math"].watch_paths),
        "cere_math_not_gpu_gated": not comp_map["cere_math"].gpu_serving,
        "components": len(COMPONENT_NAMES) == 10,
        "gpu_gated": all(c.gpu_serving for c in COMPONENTS if c.name.startswith(
            ("gpu", "evo"))),
        "pin_parse": pinned_library_sha('library_sha256 = "' + "a" * 64 + '"\n') == "a" * 64,
    }
    return {"ok": all(checks.values()), "checks": checks}


# ---------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon ecosystem auto-upgrader")
    ap.add_argument("--apply", action="store_true", help="deploy for real")
    ap.add_argument("--dry-run", action="store_true", help="plan only (default)")
    ap.add_argument("--component", choices=COMPONENT_NAMES)
    ap.add_argument("--status", action="store_true", help="print last-run status")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--skip-selfbench", action="store_true",
                    help="skip axon-selfbench regression/WrongAcc gate (emergency fast runs)")
    ap.add_argument("--state-dir", default=str(TELEMETRY_DIR), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    paths = Paths(state_dir=Path(args.state_dir))

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1
    if args.status:
        print(json.dumps(status_report(paths.ledger, lockfile_path=paths.lockfile), indent=2, sort_keys=True))
        return 0
    apply = args.apply and not args.dry_run      # --dry-run always wins
    try:
        with exclusive_lock(paths.lock):
            record = AutoUpgrader(
                apply=apply, only=args.component, paths=paths,
                skip_selfbench=args.skip_selfbench,
            ).run()
            record_run(record, paths)
    except LockBusy as exc:
        print(json.dumps({"schema": SCHEMA, "status": "skipped_locked",
                          "detail": str(exc)}))
        return 0
    print(json.dumps(record, indent=2, sort_keys=True))
    bad = [c for c in record["components"]
           if c["status"].startswith("failed") or c["status"] == "error"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
