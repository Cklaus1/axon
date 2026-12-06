"""Unified GPU-0 lease broker, telemetry health probe, off-peak cloud burst
scheduler and affected-tests-first pytest selector (PM Product Gap #6).

All timestamps are Eastern Time (America/New_York); UTC / 'Z' / '+00:00'
timestamps are never emitted. The production endpoint :18307 is hard-blocked.
Python stdlib only.
"""
from __future__ import annotations

import ast
import contextlib
import fcntl
import json
import os
import re
import subprocess
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"

PROD_PORT = 18307
DEV_ENDPOINT = "http://127.0.0.1:18309"
CANONICAL_HOLDERS: tuple[str, ...] = ("cere-nightly-gpu", "dev-inkling-18309", "rsi-eval")

DEFAULT_READY_JSON = Path("/run/cere-inkling-dev/ready.json")
DEFAULT_STATUS_JSON = Path("/run/cere-inkling-dev/status.json")
DEFAULT_MICODE_BIN = Path("/usr/local/bin/micode")
DEFAULT_MICODE_SESSIONS_DIR = Path.home() / ".micode" / "sessions"


def now_et_str() -> str:
    """Current time in Eastern Time, e.g. '2025-01-02 03:04:05 EST'."""
    return datetime.now(ET).strftime(_TS_FMT)


def _epoch_to_et_str(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, ET).strftime(_TS_FMT)


def _to_et(dt_et: datetime | None) -> datetime:
    if dt_et is None:
        return datetime.now(ET)
    if dt_et.tzinfo is None:
        return dt_et.replace(tzinfo=ET)
    return dt_et.astimezone(ET)


# --------------------------------------------------------------------------- #
# 1. Production endpoint guard
# --------------------------------------------------------------------------- #
class ProdEndpointBlockedError(RuntimeError):
    """Raised when something tries to touch the production endpoint :18307."""


_PROD_RE = re.compile(rf":{PROD_PORT}(?!\d)")


def assert_dev_endpoint_only(endpoint: str) -> str:
    """Return ``endpoint`` unchanged, or raise if it targets :18307."""
    if _PROD_RE.search(str(endpoint)):
        raise ProdEndpointBlockedError(
            f"endpoint {endpoint!r} targets production port {PROD_PORT}; dev only ({DEV_ENDPOINT})"
        )
    return endpoint


# --------------------------------------------------------------------------- #
# 2. Unified GPU-0 lease broker
# --------------------------------------------------------------------------- #
@dataclass
class GPU0Lease:
    lease_id: str
    holder: str
    workload: str
    pid: int
    priority: int
    acquired_at_et: str
    expires_at_et: str
    expires_at_epoch: float
    endpoint: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LeaseAcquireResult:
    acquired: bool
    lease: GPU0Lease | None
    blocking_lease: GPU0Lease | None
    reason: str
    timestamp_et: str


class GPU0LeaseBroker:
    """Single-slot GPU-0 lease guarded by flock and atomically persisted."""

    def __init__(self, lease_path: Path, lock_path: Path | None = None,
                 default_ttl_sec: float = 900.0) -> None:
        self.lease_path = Path(lease_path)
        self.lock_path = Path(lock_path) if lock_path else self.lease_path.with_name(
            self.lease_path.name + ".lock")
        self.default_ttl_sec = float(default_ttl_sec)

    # -- internals -------------------------------------------------------- #
    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _read(self) -> GPU0Lease | None:
        try:
            raw = json.loads(self.lease_path.read_text(encoding="utf-8"))
            return GPU0Lease(**raw)
        except (FileNotFoundError, ValueError, TypeError):
            return None

    def _write(self, lease: GPU0Lease | None) -> None:
        if lease is None:
            with contextlib.suppress(FileNotFoundError):
                self.lease_path.unlink()
            return
        self.lease_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=self.lease_path.name + ".", suffix=".tmp",
                                   dir=self.lease_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(asdict(lease), fh, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.lease_path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

    def _live(self, now: float) -> GPU0Lease | None:
        """Read the current lease, evicting it if expired (lock must be held)."""
        lease = self._read()
        if lease is not None and lease.expires_at_epoch <= now:
            self._write(None)
            return None
        return lease

    @staticmethod
    def _now(now_epoch: float | None) -> float:
        return datetime.now(ET).timestamp() if now_epoch is None else float(now_epoch)

    def _effective_ttl(self, ttl_sec: float | None) -> float:
        raw = self.default_ttl_sec if ttl_sec is None else ttl_sec
        if isinstance(raw, bool):
            raise ValueError("ttl_sec must be > 0")
        ttl = float(raw)
        if not ttl > 0:
            raise ValueError("ttl_sec must be > 0")
        return ttl

    # -- public API ------------------------------------------------------- #
    def acquire(self, holder: str, workload: str, ttl_sec: float | None = None,
                priority: int = 50, endpoint: str = DEV_ENDPOINT,
                metadata: dict[str, Any] | None = None, pid: int | None = None,
                now_epoch: float | None = None) -> LeaseAcquireResult:
        if endpoint:
            assert_dev_endpoint_only(endpoint)
        now = self._now(now_epoch)
        ttl = self._effective_ttl(ttl_sec)
        with self._locked():
            current = self._live(now)
            if current is not None and current.holder != holder:
                return LeaseAcquireResult(
                    False, None, current,
                    f"GPU0 held by {current.holder!r} ({current.workload}) until {current.expires_at_et}",
                    now_et_str())
            lease = GPU0Lease(
                lease_id=current.lease_id if current else uuid.uuid4().hex,
                holder=holder, workload=workload,
                pid=os.getpid() if pid is None else int(pid),
                priority=int(priority),
                acquired_at_et=_epoch_to_et_str(now),
                expires_at_et=_epoch_to_et_str(now + ttl),
                expires_at_epoch=now + ttl,
                endpoint=endpoint,
                metadata=dict(metadata or {}),
            )
            self._write(lease)
            reason = "re-acquired by same holder" if current else "granted (GPU0 free)"
            return LeaseAcquireResult(True, lease, None, reason, now_et_str())

    def renew(self, lease_id: str, ttl_sec: float | None = None,
              now_epoch: float | None = None) -> GPU0Lease | None:
        now = self._now(now_epoch)
        ttl = self._effective_ttl(ttl_sec)
        with self._locked():
            current = self._live(now)
            if current is None or current.lease_id != lease_id:
                return None
            current.expires_at_epoch = now + ttl
            current.expires_at_et = _epoch_to_et_str(now + ttl)
            self._write(current)
            return current

    def release(self, lease_id: str) -> bool:
        with self._locked():
            current = self._read()
            if current is None or current.lease_id != lease_id:
                return False
            self._write(None)
            return True

    def inspect_lease(self, now_epoch: float | None = None) -> GPU0Lease | None:
        with self._locked():
            return self._live(self._now(now_epoch))

    @contextlib.contextmanager
    def lease_context(self, holder: str, workload: str, ttl_sec: float | None = None,
                      priority: int = 50, endpoint: str = DEV_ENDPOINT,
                      metadata: dict[str, Any] | None = None, pid: int | None = None,
                      now_epoch: float | None = None) -> Iterator[LeaseAcquireResult]:
        """Acquire on entry; release in ``finally`` when the lease was granted."""
        result = self.acquire(holder, workload, ttl_sec=ttl_sec, priority=priority,
                              endpoint=endpoint, metadata=metadata, pid=pid,
                              now_epoch=now_epoch)
        try:
            yield result
        finally:
            if result.acquired and result.lease is not None:
                self.release(result.lease.lease_id)


# --------------------------------------------------------------------------- #
# 3. Telemetry health probe
# --------------------------------------------------------------------------- #
@dataclass
class TelemetryHealthReport:
    status: str
    dev_endpoint: str
    ready_json_present: bool
    ready_json_state: str
    status_json_present: bool
    status_json_state: str
    micode_bin_present: bool
    micode_version: str
    micode_sessions_count: int
    issues: list[str]
    checked_at_et: str


_READY_STATES = {"ready", "healthy", "ok", "up", "serving", "true"}
_QUEUED_STATES = {"queued", "pending", "waiting", "starting", "loading", "warming"}
_SEMVER_RE = re.compile(r"\b(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.\-]+)?)")


def _read_json_state(path: Path) -> tuple[bool, str]:
    """Return (present, state) for a ready/status JSON file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False, "missing"
    except (OSError, ValueError):
        return True, "invalid"
    if isinstance(data, dict):
        for key in ("state", "status"):
            if isinstance(data.get(key), str) and data[key].strip():
                return True, data[key].strip().lower()
        if isinstance(data.get("ready"), bool):
            return True, "ready" if data["ready"] else "queued"
    return True, "unknown"


def probe_dev_and_micode_health(
    ready_json_path: Path = DEFAULT_READY_JSON,
    status_json_path: Path = DEFAULT_STATUS_JSON,
    micode_bin: Path = DEFAULT_MICODE_BIN,
    micode_sessions_dir: Path = DEFAULT_MICODE_SESSIONS_DIR,
    dev_endpoint: str = DEV_ENDPOINT,
) -> TelemetryHealthReport:
    assert_dev_endpoint_only(dev_endpoint)
    issues: list[str] = []

    ready_present, ready_state = _read_json_state(ready_json_path)
    status_present, status_state = _read_json_state(status_json_path)

    micode_present = Path(micode_bin).is_file() and os.access(micode_bin, os.X_OK)
    version = "unknown"
    if not micode_present:
        issues.append(f"micode binary missing or not executable: {micode_bin}")
    else:
        try:
            proc = subprocess.run([str(micode_bin), "--version"], capture_output=True,
                                  text=True, timeout=5, check=False)
            match = _SEMVER_RE.search((proc.stdout or "") + " " + (proc.stderr or ""))
            if match:
                version = match.group(1)
            else:
                issues.append("micode --version produced no semantic version")
            if proc.returncode != 0:
                issues.append(f"micode --version exited {proc.returncode}")
        except subprocess.TimeoutExpired:
            issues.append("micode --version timed out after 5s")
        except OSError as exc:
            issues.append(f"micode --version failed: {exc}")

    sessions = 0
    try:
        sessions = sum(1 for _ in Path(micode_sessions_dir).iterdir())
    except FileNotFoundError:
        issues.append(f"micode sessions dir missing: {micode_sessions_dir}")
    except OSError as exc:
        issues.append(f"micode sessions dir unreadable: {exc}")

    if ready_present and ready_state in _READY_STATES:
        dev_state = "ready"
    elif ready_state in _QUEUED_STATES or (not ready_present and status_state in _QUEUED_STATES):
        dev_state = "queued"
        issues.append("dev inkling queued, not yet ready")
    elif not ready_present and status_present and status_state in _READY_STATES:
        dev_state = "ready"
        issues.append("ready.json missing; relying on status.json fallback")
    elif ready_present or status_present:
        dev_state = "degraded"
        issues.append(f"dev telemetry state ready={ready_state} status={status_state}")
    else:
        dev_state = "down"
        issues.append("neither ready.json nor status.json present")

    if dev_state == "down":
        status = "unhealthy"
    elif dev_state == "queued":
        status = "queued"
    elif dev_state == "degraded" or issues:
        status = "degraded"
    else:
        status = "healthy"
    return TelemetryHealthReport(status, dev_endpoint, ready_present, ready_state,
                                 status_present, status_state, micode_present, version,
                                 sessions, issues, now_et_str())


# --------------------------------------------------------------------------- #
# 4. Off-peak cloud burst scheduler + 0-VM reaper
# --------------------------------------------------------------------------- #
OFF_PEAK_WINDOW_ET = "23:00-05:00 ET"


def is_off_peak_et(dt_et: datetime | None = None) -> bool:
    """True iff the Eastern hour is >= 23 or < 5."""
    hour = _to_et(dt_et).hour
    return hour >= 23 or hour < 5


@dataclass
class CloudBurstDecision:
    allowed: bool
    provider: str
    reason: str
    window_et: str
    estimated_cost_usd: float
    remaining_budget_usd: float
    decided_at_et: str


class OffPeakCloudBurstScheduler:
    def __init__(self, budget_cap_usd: float = 25.0, colab_free_quota_min: float = 180.0,
                 spot_g4_hourly_usd: float = 0.65) -> None:
        self.budget_cap_usd = float(budget_cap_usd)
        self.colab_free_quota_min = float(colab_free_quota_min)
        self.spot_g4_hourly_usd = float(spot_g4_hourly_usd)

    def schedule_job(self, job_id: str, duration_min: float, spent_usd: float = 0.0,
                     colab_used_min: float = 0.0,
                     now_et: datetime | None = None) -> CloudBurstDecision:
        when = _to_et(now_et)
        remaining = max(0.0, self.budget_cap_usd - spent_usd)
        decided = when.strftime(_TS_FMT)

        def decision(allowed: bool, provider: str, reason: str, cost: float) -> CloudBurstDecision:
            return CloudBurstDecision(allowed, provider, f"{reason}: job {job_id}",
                                      OFF_PEAK_WINDOW_ET, cost, remaining, decided)

        if not is_off_peak_et(when):
            return decision(False, "LOCAL", "LOCAL_ONLY_PEAK_HOURS", 0.0)
        if colab_used_min + duration_min <= self.colab_free_quota_min:
            return decision(True, "COLAB", "COLAB_FREE_TIER", 0.0)
        cost = round(duration_min / 60.0 * self.spot_g4_hourly_usd, 4)
        if spent_usd + cost <= self.budget_cap_usd:
            remaining = max(0.0, self.budget_cap_usd - spent_usd - cost)
            return decision(True, "SPOT_G4", "SPOT_G4", cost)
        return decision(False, "NONE", "BLOCKED_BUDGET_CAP", cost)


@dataclass
class CloudVMRecord:
    vm_id: str
    provider: str
    hourly_cost_usd: float
    idle_minutes: float
    active_job_id: str | None = None


@dataclass
class ReaperReport:
    reaped_vm_ids: list[str]
    remaining_vm_ids: list[str]
    remaining_idle_vms: int
    idle_hourly_burn_usd: float
    reason_by_vm: dict[str, str]
    reaped_at_et: str


def reap_idle_cloud_vms(active_vms: list[CloudVMRecord], max_idle_minutes: float = 10.0,
                        budget_exceeded: bool = False,
                        now_et: datetime | None = None) -> ReaperReport:
    """Terminate idle / off-window / over-budget VMs; no idle VM survives."""
    when = _to_et(now_et)
    off_peak = is_off_peak_et(when)
    reaped: list[str] = []
    remaining: list[CloudVMRecord] = []
    reasons: dict[str, str] = {}
    for vm in active_vms:
        reason = None
        if budget_exceeded:
            reason = "BUDGET_EXCEEDED"
        elif not off_peak:
            reason = "OUTSIDE_OFF_PEAK_WINDOW"
        elif vm.active_job_id is None:
            reason = "NO_ACTIVE_JOB"
        elif vm.idle_minutes >= max_idle_minutes:
            reason = f"IDLE_{vm.idle_minutes:g}MIN_GE_{max_idle_minutes:g}"
        if reason is None:
            remaining.append(vm)
        else:
            reaped.append(vm.vm_id)
            reasons[vm.vm_id] = reason
    idle_left = [v for v in remaining if v.active_job_id is None or v.idle_minutes >= max_idle_minutes]
    return ReaperReport(
        reaped_vm_ids=reaped,
        remaining_vm_ids=[v.vm_id for v in remaining],
        remaining_idle_vms=len(idle_left),
        idle_hourly_burn_usd=float(sum(v.hourly_cost_usd for v in idle_left)),
        reason_by_vm=reasons,
        reaped_at_et=when.strftime(_TS_FMT),
    )


# --------------------------------------------------------------------------- #
# 5. Affected-tests-first fast pytest selector
# --------------------------------------------------------------------------- #
@dataclass
class FastTestPlan:
    changed_files: list[str]
    direct_tests: list[str]
    transitive_tests: list[str]
    remaining_tests: list[str]
    ordered_pytest_targets: list[str]
    generated_at_et: str


def _imported_names(path: Path) -> set[str]:
    """Every dotted-name component imported by ``path`` (empty on parse error)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.update(node.module.split("."))
            names.update(alias.name for alias in node.names if alias.name != "*")
    return names


def select_affected_tests(changed_files: list[str], tests_root: Path) -> FastTestPlan:
    """Rank tests: direct (import / stem match), transitive (via helper modules), rest."""
    root = Path(tests_root)
    changed_stems = {Path(f).stem for f in changed_files if f.endswith(".py")}
    tests = sorted(p for p in root.rglob("test_*.py") if p.is_file())
    helpers = sorted(p for p in root.rglob("*.py")
                     if p.is_file() and not p.name.startswith("test_"))
    imports = {p: _imported_names(p) for p in tests}

    def tid(p: Path) -> str:
        return str(p)

    # Test files that are themselves changed count as direct.
    changed_paths = {Path(f).name for f in changed_files}
    direct = [p for p in tests
              if p.name in changed_paths
              or p.stem.removeprefix("test_") in changed_stems
              or imports[p] & changed_stems]

    # Helper modules (conftest, utils, ...) that reach a changed module, to fixpoint.
    helper_imports = {h.stem: _imported_names(h) for h in helpers}
    affected = set(changed_stems)
    grew = True
    while grew:
        grew = False
        for stem, imps in helper_imports.items():
            if stem not in affected and imps & affected:
                affected.add(stem)
                grew = True
    reached = affected - changed_stems
    direct_set = set(direct)
    transitive = [p for p in tests if p not in direct_set and imports[p] & reached]
    chosen = direct_set | set(transitive)
    remaining = [p for p in tests if p not in chosen]
    d, t, r = ([tid(p) for p in grp] for grp in (direct, transitive, remaining))
    return FastTestPlan(list(changed_files), d, t, r, d + t + r, now_et_str())
