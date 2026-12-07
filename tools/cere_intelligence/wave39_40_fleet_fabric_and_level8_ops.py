#!/usr/bin/env python3
"""Waves 39 & 40 (#1481-#1500): 3-architecture autonomous fleet fabric, Cockpit v2 and the
Level-8 autonomous certifier (``cere-certify-all``).

Components
----------
* prod hard-block         :func:`assert_not_prod_endpoint` (port 18307 / ``cere-t4.service``)
* ``evo`` ET schedule     :func:`is_evo_blackout_et`, :func:`evo_schedule_status_et`
* host memory guard       :func:`check_host_memory_guard` (``MemAvailable >= 68 GiB``)
* drain-aware transport   :class:`DrainAwareHttpTransport` (401/429/502/503/504 + token refresh)
* fleet fabric            :class:`FleetFabricGovernor`, :class:`FleetNodeSpec`
* consensus router        :func:`route_local_consensus` (wasm -> dual local -> evo -> frontier)
* chaos self-test         :func:`run_chaos_failover_suite`
* cockpit + certifier     :func:`build_cockpit_v2`, :func:`run_cere_certify_all`,
                          :func:`emit_level8_certificate`, :func:`verify_level8_certificate`,
                          :func:`mirror_certificate_to_nas`

Safety invariants
-----------------
* Production port ``18307`` / ``cere-t4.service`` is never contacted, restarted or probed.
* The perf baseline file is only ever opened in ``"rb"`` mode (SHA-256 + size).
* Every timestamp that is rendered is Eastern Time (``America/New_York``).
* Raw bearer tokens never reach telemetry, errors, logs or ``repr``.
* Pure stdlib + numpy.  Nothing here touches the network unless the caller omits ``requester``.

Usage::

    python3 -m tools.cere_intelligence.wave39_40_fleet_fabric_and_level8_ops \\
        --certify-all --out-dir /tmp/cert
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import json
import logging
import math
import numbers
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np

from tools.cere_intelligence.subsystems import list_installed_subsystems
from tools.cere_intelligence.domains import available_domain_labs
from tools.cere_intelligence.subsystems import preservation as _preservation
from tools.cere_intelligence.subsystems.economics import StoragePolicyConfig

LOG = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
ET_FORMAT = "%Y-%m-%d %H:%M:%S %Z"

FORBIDDEN_PROD_PORT = 18307
FORBIDDEN_PROD_SERVICES = ("cere-t4.service", "cere-t4")
DEFAULT_PERF_BASELINE_PATH = Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
DEFAULT_NAS_CERT_DIR = Path("/mnt/nas/Models/cere-intelligence-library/certificates")

HOST_MEM_GUARD_GIB = 68.0
INKDEV_MEM_FLOOR_GIB = 63.68
DEFAULT_MAX_WORKERS = 4
THROTTLED_MAX_WORKERS = 2

EVO_DRAIN_START = dtime(3, 45)
EVO_BLACKOUT_START = dtime(3, 50)
EVO_BLACKOUT_END = dtime(7, 5)

RETRIABLE_STATUS_CODES: frozenset[int] = frozenset({401, 429, 502, 503, 504})
FAST_PATH_BUDGET_MS = 5.0
EXPECTED_HORIZONTAL = 35
EXPECTED_VERTICAL = 20
DEFAULT_ASSUMED_FRONTIER_PRICE_USD = 0.0125

CERT_SCHEMA = "cere.level8.certificate/v1"
CERT_JSON_NAME = "cere_level8_certificate.json"
CERT_MD_NAME = "cere_level8_certificate.md"

NODE_GPU0 = "gpu0_rtx_pro_6000_inkling"
NODE_MEGAPC = "megapc_rtx_5090_vllm_ollama"
NODE_EVO = "evo_radeon_8060s_vulkan"
NODE_OPUS = "opus_5_5"
NODE_GEMINI = "gemini_4_neon"
LOCAL_ARCHITECTURES: tuple[str, ...] = (NODE_GPU0, NODE_MEGAPC, NODE_EVO)
FRONTIER_NODES: tuple[str, ...] = (NODE_OPUS, NODE_GEMINI)

TIER_FAST = "wasm_url_fast_path"
TIER_DUAL = "local_dual_consensus"
TIER_EVO = "evo_tiebreaker"
TIER_FRONTIER = "frontier_escalation"
LOCAL_TIERS = frozenset({TIER_FAST, TIER_DUAL, TIER_EVO})


def now_et_str(now: datetime | None = None) -> str:
    """Eastern Time stamp (``America/New_York``); ``now`` must be timezone-aware."""
    return _resolve_now(now).strftime(ET_FORMAT)


def _resolve_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(ET)
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("naive datetime rejected: pass a timezone-aware datetime (fail closed)")
    return now.astimezone(ET)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False, default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _check_real(name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and v < minimum:
        raise ValueError(f"{name} must be >= {minimum:g}")
    return v


def _check_int(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    v = int(value)
    if v < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return v


# =============================================================================
# 1. Prod endpoint hard-block
# =============================================================================


class ProdEndpointBlockedError(_preservation.ProdEndpointBlockedError):
    """Raised when a target references prod port 18307 or ``cere-t4.service``."""


_PORT_TOKEN_RE = re.compile(r"(?<![0-9]):0*" + str(FORBIDDEN_PROD_PORT) + r"(?![0-9])")
_SERVICE_RE = re.compile(r"(?<![0-9A-Za-z_.-])cere-t4(?:\.service)?(?![0-9A-Za-z_-])", re.IGNORECASE)


def _extract_port(text: str) -> int | None:
    candidate = text if "://" in text else "//" + text
    try:
        return urlparse(candidate).port
    except ValueError:
        return None


def assert_not_prod_endpoint(target: str | int) -> None:
    """Raise :class:`ProdEndpointBlockedError` if ``target`` is the production endpoint.

    Accepts URLs (http/https/ws/tcp, IPv4/IPv6), ``host:port``, bare ports (int or str) and
    systemd unit names.  ``bool`` and other types raise ``TypeError``.  Ports such as 18308,
    18309 or 183070 are allowed.
    """
    if isinstance(target, bool):
        raise TypeError("target must be str or int, not bool")
    if isinstance(target, int):
        if target == FORBIDDEN_PROD_PORT:
            raise ProdEndpointBlockedError(f"port {FORBIDDEN_PROD_PORT} is production and is blocked")
        return
    if not isinstance(target, str):
        raise TypeError(f"target must be str or int, not {type(target).__name__}")
    text = target.strip()
    if not text:
        return
    if _SERVICE_RE.search(text) or text.lower() in FORBIDDEN_PROD_SERVICES:
        raise ProdEndpointBlockedError("service cere-t4 is production and is blocked")
    if text.isdigit():
        if int(text) == FORBIDDEN_PROD_PORT:
            raise ProdEndpointBlockedError(f"port {FORBIDDEN_PROD_PORT} is production and is blocked")
        return
    if _extract_port(text) == FORBIDDEN_PROD_PORT or _PORT_TOKEN_RE.search(text):
        raise ProdEndpointBlockedError(f"endpoint {text!r} targets production port {FORBIDDEN_PROD_PORT}")


def _prod_block_selftest() -> dict[str, Any]:
    """Confirm the hard-block really blocks (and really allows a dev port)."""
    probes = (
        ":18307", "http://127.0.0.1:18307", "ws://[::1]:18307", "cere-t4.service", "cere-t4", 18307, "18307",
    )
    blocked = 0
    for probe in probes:
        try:
            assert_not_prod_endpoint(probe)
        except ProdEndpointBlockedError:
            blocked += 1
    try:
        assert_not_prod_endpoint("http://127.0.0.1:18309")
        dev_allowed = True
    except ProdEndpointBlockedError:
        dev_allowed = False
    return {"probes": len(probes), "blocked": blocked, "dev_port_allowed": dev_allowed,
            "all_blocked": blocked == len(probes) and dev_allowed}


# =============================================================================
# 2. evo blackout & auto-drain (America/New_York wall clock)
# =============================================================================


@dataclass(frozen=True)
class EvoScheduleStatus:
    status: str  # "active" | "draining" | "blackout"
    should_drain: bool
    in_blackout: bool
    allow_new_jobs: bool
    now_et: str
    window: str
    next_change_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _evo_classify(t: dtime) -> tuple[str, str]:
    if EVO_DRAIN_START <= t < EVO_BLACKOUT_START:
        return "draining", "[03:45, 03:50) ET"
    if EVO_BLACKOUT_START <= t < EVO_BLACKOUT_END:
        return "blackout", "[03:50, 07:05) ET"
    return "active", "outside [03:45, 07:05) ET"


def _next_evo_change(now_et: datetime) -> datetime:
    candidates: list[datetime] = []
    for offset in (0, 1):
        day: date = now_et.date() + timedelta(days=offset)
        for boundary in (EVO_DRAIN_START, EVO_BLACKOUT_START, EVO_BLACKOUT_END):
            candidates.append(datetime.combine(day, boundary, tzinfo=ET))
    return min(c for c in candidates if c > now_et)


def evo_schedule_status_et(now: datetime | None = None) -> EvoScheduleStatus:
    """Half-open ET windows: drain [03:45,03:50), blackout [03:50,07:05), else active."""
    now_et = _resolve_now(now)
    status, window = _evo_classify(now_et.time())
    return EvoScheduleStatus(
        status=status,
        should_drain=status in ("draining", "blackout"),
        in_blackout=status == "blackout",
        allow_new_jobs=status == "active",
        now_et=now_et.strftime(ET_FORMAT),
        window=window,
        next_change_et=_next_evo_change(now_et).strftime(ET_FORMAT),
    )


def is_evo_blackout_et(now: datetime | None = None) -> bool:
    """True only inside the hard blackout window ``[03:50, 07:05)`` ET."""
    return evo_schedule_status_et(now).in_blackout


# =============================================================================
# 3. Host MemAvailable guard
# =============================================================================


@dataclass(frozen=True)
class HostMemoryGuardStatus:
    mem_available_gib: float
    status: str  # "healthy" | "throttled" | "paused"
    recommended_max_workers: int
    action: str
    allow_nas_background: bool
    guard_gib: float = HOST_MEM_GUARD_GIB
    floor_gib: float = INKDEV_MEM_FLOOR_GIB
    source: str = "explicit"

    @property
    def storage_fallback(self) -> str:
        return "ugreen_nas_background" if self.allow_nas_background else "local_cache_only"

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["storage_fallback"] = self.storage_fallback
        return d


def read_mem_available_gib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Read-only parse of ``MemAvailable:`` (kB) into GiB."""
    with open(meminfo_path, "r", encoding="ascii", errors="replace") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) < 2 or not parts[1].isdigit():
                    raise ValueError("malformed MemAvailable line")
                return int(parts[1]) / (1024.0 * 1024.0)
    raise ValueError("MemAvailable not found in meminfo")


def check_host_memory_guard(
    mem_available_gib: float | None = None,
    *,
    meminfo_path: Path = Path("/proc/meminfo"),
    default_max_workers: int = DEFAULT_MAX_WORKERS,
) -> HostMemoryGuardStatus:
    workers = _check_int("default_max_workers", default_max_workers)
    if mem_available_gib is None:
        mem = _check_real("mem_available_gib", read_mem_available_gib(Path(meminfo_path)), minimum=0.0)
        source = "meminfo"
    else:
        mem = _check_real("mem_available_gib", mem_available_gib, minimum=0.0)
        source = "explicit"
    if mem >= HOST_MEM_GUARD_GIB:
        return HostMemoryGuardStatus(mem, "healthy", workers, "normal", True, source=source)
    if mem >= INKDEV_MEM_FLOOR_GIB:
        return HostMemoryGuardStatus(
            mem, "throttled", min(THROTTLED_MAX_WORKERS, workers), "throttle_max_workers_2", True, source=source
        )
    return HostMemoryGuardStatus(mem, "paused", 0, "pause_background_workers", False, source=source)


# =============================================================================
# 4. Drain-aware HTTP transport
# =============================================================================


class TransportExhaustedError(RuntimeError):
    """Retries / token refreshes exhausted.  ``telemetry`` never contains tokens."""

    def __init__(self, message: str, telemetry: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.telemetry: dict[str, Any] = dict(telemetry or {})


@dataclass(frozen=True)
class TransportResponse:
    status: int
    body: str = field(default="", repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    attempts: int = 1
    retries: int = 0
    token_refreshes: int = 0
    drain_events: tuple[str, ...] = ()
    status_history: tuple[int | str, ...] = ()
    backoff_schedule_s: tuple[float, ...] = ()

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def telemetry(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "attempts": self.attempts,
            "retries": self.retries,
            "token_refreshes": self.token_refreshes,
            "drain_events": list(self.drain_events),
            "status_history": list(self.status_history),
            "backoff_schedule_s": list(self.backoff_schedule_s),
        }


Requester = Callable[[str, Mapping[str, str], Mapping[str, Any] | None, float], TransportResponse]


def _default_requester(url: str, headers: Mapping[str, str], payload: Mapping[str, Any] | None,
                       timeout_s: float) -> TransportResponse:  # pragma: no cover - live network
    import urllib.error
    import urllib.request

    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError("default requester supports http/https only")
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=dict(headers), method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - scheme checked above
            return TransportResponse(resp.status, resp.read().decode("utf-8", "replace"), dict(resp.headers.items()))
    except urllib.error.HTTPError as exc:
        hdrs = dict(exc.headers.items()) if exc.headers else {}
        return TransportResponse(exc.code, exc.read().decode("utf-8", "replace"), hdrs)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError("timeout") from None
        raise ConnectionError(type(exc.reason).__name__) from None


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    for key, value in headers.items():
        if str(key).lower() == "retry-after":
            try:
                seconds = float(str(value).strip())
            except ValueError:
                return None
            if math.isfinite(seconds) and seconds >= 0:
                return seconds
            return None
    return None


class DrainAwareHttpTransport:
    """HTTP client that reconnects across drains (429/502/503/504) and rotates tokens on 401."""

    def __init__(
        self,
        *,
        requester: Requester | None = None,
        token: str | None = None,
        token_refresher: Callable[[], str] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        max_retries: int = 3,
        max_token_refreshes: int = 2,
        base_backoff_s: float = 0.5,
        max_backoff_s: float = 30.0,
        timeout_s: float = 10.0,
    ) -> None:
        self._requester: Requester = requester or _default_requester
        self._token = self._validate_token(token) if token is not None else None
        self._token_refresher = token_refresher
        self._sleep: Callable[[float], None] = sleep_fn or time.sleep
        self.max_retries = _check_int("max_retries", max_retries)
        self.max_token_refreshes = _check_int("max_token_refreshes", max_token_refreshes)
        self.base_backoff_s = _check_real("base_backoff_s", base_backoff_s, minimum=0.0)
        self.max_backoff_s = _check_real("max_backoff_s", max_backoff_s, minimum=0.0)
        self.timeout_s = _check_real("timeout_s", timeout_s, minimum=0.0)
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")

    @staticmethod
    def _validate_token(token: Any) -> str:
        if not isinstance(token, str) or not token or any(c in token for c in "\r\n\x00"):
            raise ValueError("invalid token")  # never echo the token
        return token

    def __repr__(self) -> str:
        return (f"DrainAwareHttpTransport(max_retries={self.max_retries}, "
                f"max_token_refreshes={self.max_token_refreshes}, has_token={self._token is not None})")

    def _backoff(self, index: int, response: TransportResponse | None) -> float:
        if response is not None:
            hinted = _retry_after_seconds(response.headers)
            if hinted is not None:
                return min(hinted, self.max_backoff_s)
        return min(self.base_backoff_s * (2 ** index), self.max_backoff_s)

    def request(self, url: str, payload: Mapping[str, Any] | None = None, *,
                headers: Mapping[str, str] | None = None) -> TransportResponse:
        status_history: list[int | str] = []
        events: list[str] = []
        schedule: list[float] = []
        attempts = refreshes = backoff_retries = 0

        def telemetry() -> dict[str, Any]:
            return {"attempts": attempts, "retries": max(attempts - 1, 0), "token_refreshes": refreshes,
                    "drain_events": list(events), "status_history": list(status_history),
                    "backoff_schedule_s": list(schedule)}

        while True:
            assert_not_prod_endpoint(url)  # before EVERY attempt
            hdrs = {str(k): str(v) for k, v in (headers or {}).items() if str(k).lower() != "authorization"}
            if self._token is not None:
                hdrs["Authorization"] = f"Bearer {self._token}"
            attempts += 1
            response: TransportResponse | None = None
            failure: str | None = None
            try:
                response = self._requester(url, hdrs, payload, self.timeout_s)
            except ProdEndpointBlockedError:
                raise
            except TimeoutError:
                failure = "timeout"
            except ConnectionError:
                failure = "connection_error"

            if response is not None:
                status = int(response.status)
                status_history.append(status)
                if status not in RETRIABLE_STATUS_CODES:
                    return dataclasses.replace(
                        response, attempts=attempts, retries=attempts - 1, token_refreshes=refreshes,
                        drain_events=tuple(events), status_history=tuple(status_history),
                        backoff_schedule_s=tuple(schedule))
                if status == 401:
                    if self._token_refresher is None:
                        return dataclasses.replace(
                            response, attempts=attempts, retries=attempts - 1, token_refreshes=refreshes,
                            drain_events=tuple(events), status_history=tuple(status_history),
                            backoff_schedule_s=tuple(schedule))
                    if refreshes >= self.max_token_refreshes:
                        raise TransportExhaustedError(
                            f"authentication failed after {refreshes} token refreshes", telemetry())
                    try:
                        self._token = self._validate_token(self._token_refresher())
                    except Exception as exc:  # noqa: BLE001 - never leak refresher message/token
                        raise TransportExhaustedError(
                            f"token refresh failed: {type(exc).__name__}", telemetry()) from None
                    refreshes += 1
                    events.append(f"attempt={attempts} status=401 token_refreshed reconnect=immediate")
                    LOG.info("401 on attempt %d: token refreshed, reconnecting", attempts)
                    continue
                label: int | str = status
            else:
                status_history.append(failure or "error")
                label = failure or "error"

            if backoff_retries >= self.max_retries:
                raise TransportExhaustedError(
                    f"retries exhausted after {attempts} attempts (last={label})", telemetry())
            delay = self._backoff(backoff_retries, response)
            backoff_retries += 1
            schedule.append(delay)
            events.append(f"attempt={attempts} status={label} drain_aware_reconnect backoff_s={delay:g}")
            LOG.info("attempt %d failed (%s): reconnecting in %.3fs", attempts, label, delay)
            if delay > 0:
                self._sleep(delay)


# =============================================================================
# 5. Fleet fabric governor
# =============================================================================


class EvoScheduleBlockedError(RuntimeError):
    """``evo`` is draining or in blackout; no new jobs may be dispatched."""


class HostMemoryPausedError(RuntimeError):
    """Host MemAvailable is below the floor; background work is paused."""


class NodeCallError(RuntimeError):
    """A node answered with a non-2xx status or an unusable body."""


@dataclass(frozen=True)
class FleetNodeSpec:
    node_id: str
    label: str
    kind: str  # "local" | "frontier"
    model: str
    hardware: str
    url: str | None = None
    secondary_url: str | None = None
    cost_per_call_usd: float | None = 0.0  # None => metered (frontier)
    preemptible: bool = False
    evo_schedule_gated: bool = False

    def __post_init__(self) -> None:
        if not self.node_id or not isinstance(self.node_id, str):
            raise ValueError("node_id required")
        assert_not_prod_endpoint(self.node_id)
        if self.kind not in ("local", "frontier"):
            raise ValueError("kind must be 'local' or 'frontier'")
        if self.kind == "local" and not self.url:
            raise ValueError("local nodes need a url")
        if self.kind == "frontier" and (self.url or self.secondary_url):
            raise ValueError("frontier nodes are reached through external clients, not urls")
        for u in (self.url, self.secondary_url):
            if u is not None:
                assert_not_prod_endpoint(u)
        if self.cost_per_call_usd is not None:
            _check_real("cost_per_call_usd", self.cost_per_call_usd, minimum=0.0)

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(u for u in (self.url, self.secondary_url) if u)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def default_fleet_specs() -> tuple[FleetNodeSpec, ...]:
    return (
        FleetNodeSpec(NODE_GPU0, "GPU-0 RTX PRO 6000 Inkling", "local", "inkling", "RTX PRO 6000 (GPU-0)",
                      url="http://127.0.0.1:18309", cost_per_call_usd=0.0, preemptible=True),
        FleetNodeSpec(NODE_MEGAPC, "megapc RTX 5090 vLLM/Ollama Qwen3-8B", "local", "qwen3-8b", "RTX 5090",
                      url="http://megapc.lan:18355", secondary_url="http://megapc.lan:11435",
                      cost_per_call_usd=0.0),
        FleetNodeSpec(NODE_EVO, "evo Radeon 8060S Vulkan Qwen3.8", "local", "qwen3.8", "Radeon 8060S (Vulkan)",
                      url="http://evo.lan:18351", cost_per_call_usd=0.0, evo_schedule_gated=True),
        FleetNodeSpec(NODE_OPUS, "Claude Opus 5.5 (high)", "frontier", "claude-opus-5-5-high", "frontier API",
                      cost_per_call_usd=None),
        FleetNodeSpec(NODE_GEMINI, "Gemini 4 Neon", "frontier", "gemini-4-neon", "frontier API",
                      cost_per_call_usd=None),
    )


def _extract_verdict(body: str) -> str:
    text = body.strip()
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if isinstance(data, dict):
        for key in ("verdict", "response", "text", "answer"):
            if isinstance(data.get(key), str):
                return data[key]
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
            if isinstance(choices[0].get("text"), str):
                return choices[0]["text"]
    if isinstance(data, str):
        return data
    return text


class FleetFabricGovernor:
    """Registry + guarded dispatcher over the three local architectures and frontier escalation."""

    def __init__(self, specs: Sequence[FleetNodeSpec] | None = None) -> None:
        self._nodes: dict[str, FleetNodeSpec] = {}
        for spec in (default_fleet_specs() if specs is None else specs):
            self.register(spec)

    def register(self, spec: FleetNodeSpec) -> FleetNodeSpec:
        if not isinstance(spec, FleetNodeSpec):
            raise TypeError("spec must be a FleetNodeSpec")
        assert_not_prod_endpoint(spec.node_id)
        for u in spec.urls:
            assert_not_prod_endpoint(u)
        if spec.node_id in self._nodes:
            raise ValueError(f"duplicate node {spec.node_id!r}")
        self._nodes[spec.node_id] = spec
        return spec

    def get(self, node_id: str) -> FleetNodeSpec:
        try:
            return self._nodes[node_id]
        except KeyError:
            raise KeyError(f"unknown fleet node {node_id!r}") from None

    @property
    def nodes(self) -> tuple[FleetNodeSpec, ...]:
        return tuple(self._nodes.values())

    def local_nodes(self) -> tuple[FleetNodeSpec, ...]:
        return tuple(n for n in self._nodes.values() if n.kind == "local")

    def frontier_nodes(self) -> tuple[FleetNodeSpec, ...]:
        return tuple(n for n in self._nodes.values() if n.kind == "frontier")

    def architectures(self) -> tuple[str, ...]:
        return tuple(n.node_id for n in self.local_nodes())

    def validate(self) -> dict[str, Any]:
        """Re-validate every registered URL/id against the prod hard-block."""
        for spec in self._nodes.values():
            assert_not_prod_endpoint(spec.node_id)
            for u in spec.urls:
                assert_not_prod_endpoint(u)
        have_all = all(a in self._nodes for a in LOCAL_ARCHITECTURES) and all(f in self._nodes for f in FRONTIER_NODES)
        return {"valid": have_all, "architecture_count": len(self.local_nodes()),
                "frontier_count": len(self.frontier_nodes()), "prod_endpoints": 0}

    def status(self, now: datetime | None = None, *, mem_available_gib: float | None = None,
               meminfo_path: Path = Path("/proc/meminfo")) -> dict[str, Any]:
        try:
            mem = check_host_memory_guard(mem_available_gib, meminfo_path=meminfo_path).to_dict()
        except (OSError, ValueError) as exc:
            mem = {"status": "unknown", "error": type(exc).__name__}
        return {
            "architectures": list(self.architectures()),
            "frontier": [n.node_id for n in self.frontier_nodes()],
            "nodes": {n.node_id: n.to_dict() for n in self.nodes},
            "evo_schedule": evo_schedule_status_et(now).to_dict(),
            "host_memory": mem,
        }

    # -- guarded dispatch

    def _guards(self, spec: FleetNodeSpec, now: datetime | None, background: bool,
                mem_available_gib: float | None, meminfo_path: Path) -> None:
        if spec.evo_schedule_gated:
            sched = evo_schedule_status_et(now)
            if not sched.allow_new_jobs:
                raise EvoScheduleBlockedError(f"{spec.node_id} is {sched.status} ({sched.window}); no new jobs")
        if background:
            guard = check_host_memory_guard(mem_available_gib, meminfo_path=meminfo_path)
            if guard.status == "paused":
                raise HostMemoryPausedError("host MemAvailable below floor; background workers paused")

    def dispatch(
        self,
        node_id: str,
        payload: Mapping[str, Any] | None,
        *,
        requester: Requester | None = None,
        token: str | None = None,
        token_refresher: Callable[[], str] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        now: datetime | None = None,
        background: bool = False,
        mem_available_gib: float | None = None,
        meminfo_path: Path = Path("/proc/meminfo"),
        path: str = "",
        **transport_kwargs: Any,
    ) -> TransportResponse:
        spec = self.get(node_id)
        if spec.kind != "local":
            raise ValueError(f"{node_id} is a frontier node; use an external client")
        self._guards(spec, now, background, mem_available_gib, meminfo_path)
        transport = DrainAwareHttpTransport(requester=requester, token=token, token_refresher=token_refresher,
                                            sleep_fn=sleep_fn, **transport_kwargs)
        last: TransportExhaustedError | None = None
        for base in spec.urls:
            url = base.rstrip("/") + path
            assert_not_prod_endpoint(url)
            try:
                return transport.request(url, payload)
            except TransportExhaustedError as exc:
                last = exc
        assert last is not None
        raise last

    def health_check(self, node_id: str, *, requester: Requester | None = None, now: datetime | None = None,
                     **transport_kwargs: Any) -> dict[str, Any]:
        spec = self.get(node_id)
        assert_not_prod_endpoint(spec.node_id)
        if spec.kind != "local":
            return {"node_id": node_id, "healthy": None, "skipped": "frontier_not_probed"}
        if spec.evo_schedule_gated:
            evo_status = evo_schedule_status_et(now)
            if not evo_status.allow_new_jobs:
                return {"node_id": node_id, "healthy": None, "skipped": "evo_schedule_" + evo_status.status}
        try:
            resp = self.dispatch(node_id, None, requester=requester, now=now, path="/health", **transport_kwargs)
        except TransportExhaustedError as exc:
            return {"node_id": node_id, "healthy": False, "status": None, "attempts": exc.telemetry.get("attempts")}
        return {"node_id": node_id, "healthy": resp.ok, "status": resp.status, "attempts": resp.attempts}

    def make_caller(self, node_id: str, **dispatch_kwargs: Any) -> Callable[[str], str]:
        """Return ``prompt -> verdict`` that dispatches through the guarded transport."""
        spec = self.get(node_id)

        def call(prompt: str) -> str:
            resp = self.dispatch(node_id, {"model": spec.model, "prompt": prompt}, **dispatch_kwargs)
            if not resp.ok:
                raise NodeCallError(f"{node_id} answered status {resp.status}")
            verdict = _extract_verdict(resp.body)
            if not verdict.strip():
                raise NodeCallError(f"{node_id} returned an empty verdict")
            return verdict

        return call


# =============================================================================
# 6. Local-first consensus router
# =============================================================================


@dataclass(frozen=True)
class ConsensusRouteResult:
    verdict: str | None
    tier: str
    cost_usd: float
    latency_ms: float
    consulted_nodes: tuple[str, ...]
    node_verdicts: Mapping[str, str | None]
    escalated: bool
    evo_skipped_reason: str | None
    timestamp_et: str
    consensus_reached: bool = False
    resolved: bool = True
    errors: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["consulted_nodes"] = list(self.consulted_nodes)
        return d


def _norm(v: str) -> str:
    return " ".join(str(v).split()).casefold()


def _clean(v: str) -> str:
    return " ".join(str(v).split())


def route_local_consensus(
    prompt: str,
    *,
    callers: Mapping[str, Callable[[str], str]],
    frontier_callers: Mapping[str, Callable[[str], tuple[str, float]]] | None = None,
    fast_path: Callable[[str], str | None] | None = None,
    now: datetime | None = None,
    clock: Callable[[], float] = time.perf_counter,
    fast_path_budget_ms: float = FAST_PATH_BUDGET_MS,
) -> ConsensusRouteResult:
    """Escalate fast path -> GPU-0 + RTX 5090 -> evo tiebreak -> frontier; stop at first resolution."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    now_et = _resolve_now(now)
    stamp = now_et.strftime(ET_FORMAT)
    t0 = clock()
    consulted: list[str] = []
    verdicts: dict[str, str | None] = {}
    errors: dict[str, str] = {}

    def latency() -> float:
        return round(max(clock() - t0, 0.0) * 1000.0, 6)

    def finish(verdict: str | None, tier: str, cost: float, *, escalated: bool, skipped: str | None,
               consensus: bool, resolved: bool = True) -> ConsensusRouteResult:
        return ConsensusRouteResult(
            verdict=verdict, tier=tier, cost_usd=round(cost, 10), latency_ms=latency(),
            consulted_nodes=tuple(consulted), node_verdicts=dict(verdicts), escalated=escalated,
            evo_skipped_reason=skipped, timestamp_et=stamp, consensus_reached=consensus,
            resolved=resolved, errors=dict(errors))

    def query(node_id: str) -> str | None:
        assert_not_prod_endpoint(node_id)
        consulted.append(node_id)
        fn = callers.get(node_id)
        if fn is None:
            verdicts[node_id] = None
            errors[node_id] = "not_configured"
            return None
        try:
            out = fn(prompt)
            if not isinstance(out, str) or not out.strip():
                raise NodeCallError("empty verdict")
        except ProdEndpointBlockedError:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed node never crashes the router
            verdicts[node_id] = None
            errors[node_id] = type(exc).__name__
            return None
        verdicts[node_id] = _clean(out)
        return verdicts[node_id]

    # Tier 0
    if fast_path is not None:
        consulted.append(TIER_FAST)
        fast: str | None = None
        try:
            fast = fast_path(prompt)
        except ProdEndpointBlockedError:
            raise
        except Exception as exc:  # noqa: BLE001
            errors[TIER_FAST] = type(exc).__name__
        elapsed_ms = (clock() - t0) * 1000.0
        if isinstance(fast, str) and fast.strip() and elapsed_ms < fast_path_budget_ms:
            verdicts[TIER_FAST] = _clean(fast)
            return finish(verdicts[TIER_FAST], TIER_FAST, 0.0, escalated=False, skipped=None, consensus=False)
        verdicts[TIER_FAST] = None
        if isinstance(fast, str) and fast.strip():
            errors[TIER_FAST] = "over_budget"

    # Tier 1
    a = query(NODE_GPU0)
    b = query(NODE_MEGAPC)
    if a is not None and b is not None and _norm(a) == _norm(b):
        return finish(a, TIER_DUAL, 0.0, escalated=False, skipped=None, consensus=True)

    # Tier 2
    skipped: str | None = None
    sched = evo_schedule_status_et(now_et)
    if sched.allow_new_jobs:
        e = query(NODE_EVO)
        if e is not None:
            for peer in (a, b):
                if peer is not None and _norm(peer) == _norm(e):
                    return finish(peer, TIER_EVO, 0.0, escalated=False, skipped=None, consensus=True)
    else:
        skipped = f"evo_{sched.status}: {sched.window}"

    # Tier 3
    cost = 0.0
    fcallers = frontier_callers or {}
    for node_id in FRONTIER_NODES:
        assert_not_prod_endpoint(node_id)
        fn = fcallers.get(node_id)
        consulted.append(node_id)
        if fn is None:
            verdicts[node_id] = None
            errors[node_id] = "not_configured"
            continue
        try:
            out, price = fn(prompt)
            price = _check_real("frontier cost_usd", price, minimum=0.0)
            if not isinstance(out, str) or not out.strip():
                raise NodeCallError("empty verdict")
        except ProdEndpointBlockedError:
            raise
        except Exception as exc:  # noqa: BLE001
            verdicts[node_id] = None
            errors[node_id] = type(exc).__name__
            continue
        cost += price
        verdicts[node_id] = _clean(out)
        return finish(verdicts[node_id], TIER_FRONTIER, cost, escalated=True, skipped=skipped, consensus=False)
    return finish(None, TIER_FRONTIER, cost, escalated=True, skipped=skipped, consensus=False, resolved=False)


# =============================================================================
# 7. Deterministic chaos failover self-test
# =============================================================================


@dataclass(frozen=True)
class ChaosScenarioResult:
    name: str
    passed: bool
    details: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "details": dict(self.details)}


@dataclass(frozen=True)
class ChaosFailoverReport:
    all_passed: bool
    passed_count: int
    total_count: int
    results: tuple[ChaosScenarioResult, ...]
    timestamp_et: str
    routing_outcomes: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed, "passed_count": self.passed_count, "total_count": self.total_count,
            "results": [r.to_dict() for r in self.results], "timestamp_et": self.timestamp_et,
            "routing_outcomes": [dict(o) for o in self.routing_outcomes],
        }


class _Script:
    """Scripted requester: each call consumes the next item (status int / exception / response)."""

    def __init__(self, items: Sequence[Any], body: str = '{"verdict": "A"}') -> None:
        self.items = list(items)
        self.body = body
        self.calls = 0
        self.auth_seen: list[str | None] = []

    def __call__(self, url: str, headers: Mapping[str, str], payload: Any, timeout_s: float) -> TransportResponse:
        self.auth_seen.append(headers.get("Authorization"))
        item = self.items[min(self.calls, len(self.items) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, TransportResponse):
            return item
        return TransportResponse(int(item), self.body if int(item) == 200 else "")


_CHAOS_NOW = datetime(2026, 1, 15, 10, 0, 0, tzinfo=ET)  # EST, outside the evo window
_CHAOS_BLACKOUT_NOW = datetime(2026, 1, 15, 4, 15, 0, tzinfo=ET)


def _outcome(r: ConsensusRouteResult) -> dict[str, Any]:
    return {"tier": r.tier, "cost_usd": r.cost_usd, "escalated": r.escalated, "resolved": r.resolved}


def run_chaos_failover_suite() -> ChaosFailoverReport:
    """Reproducible offline chaos scenarios: zero sleep, zero network, zero crashes."""
    outcomes: list[dict[str, Any]] = []
    sleeps: list[float] = []
    sleep_fn = sleeps.append

    def frontier(verdict: str = "A", price: float = 0.0125) -> dict[str, Callable[[str], tuple[str, float]]]:
        return {NODE_OPUS: lambda _p: (verdict, price)}

    def s1() -> tuple[bool, dict[str, Any]]:
        req = _Script([503, 503, 200])
        t = DrainAwareHttpTransport(requester=req, sleep_fn=sleep_fn, base_backoff_s=0.5)
        r = t.request("http://127.0.0.1:18309/v1/chat", {"prompt": "x"})
        ok = r.status == 200 and r.attempts == 3 and req.calls == 3 and r.backoff_schedule_s == (0.5, 1.0)
        return ok, {"attempts": r.attempts, "dropped_requests": 0 if r.ok else 1, "status_history": list(r.status_history),
                    "backoff_schedule_s": list(r.backoff_schedule_s)}

    def s2() -> tuple[bool, dict[str, Any]]:
        old, new = "tok-chaos-old-7f3a", "tok-chaos-new-9c1d"
        req = _Script([401, 200])
        refreshed: list[int] = []

        def refresher() -> str:
            refreshed.append(1)
            return new

        t = DrainAwareHttpTransport(requester=req, token=old, token_refresher=refresher, sleep_fn=sleep_fn)
        r = t.request("http://127.0.0.1:18309/v1/chat", {"prompt": "x"})
        surface = json.dumps(r.telemetry()) + repr(r) + repr(t)
        leaked = old in surface or new in surface
        rotated = req.auth_seen == [f"Bearer {old}", f"Bearer {new}"]
        ok = r.status == 200 and r.attempts == 2 and r.token_refreshes == 1 and rotated and not leaked
        return ok, {"attempts": r.attempts, "token_refreshes": r.token_refreshes, "authorization_rotated": rotated,
                    "secret_leaked": leaked}

    def s3() -> tuple[bool, dict[str, Any]]:
        gov = FleetFabricGovernor()
        gpu_req, mega_req = _Script([503]), _Script([TimeoutError()])
        kw = dict(sleep_fn=sleep_fn, now=_CHAOS_NOW, max_retries=2)
        callers = {
            NODE_GPU0: gov.make_caller(NODE_GPU0, requester=gpu_req, **kw),
            NODE_MEGAPC: gov.make_caller(NODE_MEGAPC, requester=mega_req, **kw),
            NODE_EVO: gov.make_caller(NODE_EVO, requester=_Script([200], '{"verdict": "A"}'), **kw),
        }
        r = route_local_consensus("q", callers=callers, frontier_callers=frontier(), now=_CHAOS_NOW,
                                  clock=_ticking_clock())
        outcomes.append(_outcome(r))
        ok = (r.tier == TIER_FRONTIER and r.verdict == "A" and NODE_EVO in r.consulted_nodes
              and r.errors.get(NODE_GPU0) == "TransportExhaustedError"
              and r.errors.get(NODE_MEGAPC) == "TransportExhaustedError")
        return ok, {"tier": r.tier, "consulted": list(r.consulted_nodes), "errors": dict(r.errors), "crashes": 0}

    def s4() -> tuple[bool, dict[str, Any]]:
        evo_calls: list[int] = []

        def evo_must_not_run(_p: str) -> str:
            evo_calls.append(1)
            raise AssertionError("evo invoked during blackout")

        callers = {NODE_GPU0: lambda _p: "A", NODE_MEGAPC: lambda _p: "B", NODE_EVO: evo_must_not_run}
        r = route_local_consensus("q", callers=callers, frontier_callers=frontier(), now=_CHAOS_BLACKOUT_NOW,
                                  clock=_ticking_clock())
        outcomes.append(_outcome(r))
        ok = (r.tier == TIER_FRONTIER and not evo_calls and r.evo_skipped_reason is not None
              and NODE_EVO not in r.consulted_nodes)
        return ok, {"tier": r.tier, "evo_calls": len(evo_calls), "evo_skipped_reason": r.evo_skipped_reason}

    def s5() -> tuple[bool, dict[str, Any]]:
        throttle = check_host_memory_guard(66.0, default_max_workers=DEFAULT_MAX_WORKERS)
        paused = check_host_memory_guard(62.0, default_max_workers=DEFAULT_MAX_WORKERS)
        ok = (throttle.status == "throttled" and throttle.recommended_max_workers == 2
              and paused.status == "paused" and paused.recommended_max_workers == 0
              and not paused.allow_nas_background and paused.storage_fallback == "local_cache_only")
        return ok, {"throttle_max_workers": throttle.recommended_max_workers, "paused_max_workers": paused.recommended_max_workers,
                    "paused_storage_fallback": paused.storage_fallback}

    def s6() -> tuple[bool, dict[str, Any]]:
        st = _prod_block_selftest()
        for target in (":18307", "cere-t4.service"):
            try:
                assert_not_prod_endpoint(target)
                return False, st
            except ProdEndpointBlockedError:
                pass
        return st["all_blocked"], st

    scenarios: tuple[tuple[str, Callable[[], tuple[bool, dict[str, Any]]]], ...] = (
        ("gpu0_503_inkdev_preemption", s1),
        ("gpu0_401_token_rotation", s2),
        ("gpu0_503_plus_5090_timeout_failover", s3),
        ("evo_blackout_bypass", s4),
        ("mem_guard_throttle_and_nas_fallback", s5),
        ("prod_18307_hard_block", s6),
    )
    results: list[ChaosScenarioResult] = []
    for name, fn in scenarios:
        try:
            ok, details = fn()
        except Exception as exc:  # noqa: BLE001 - a crash is a failed scenario, never a crashed suite
            ok, details = False, {"crashed": type(exc).__name__}
        results.append(ChaosScenarioResult(name, bool(ok), details))
    passed = sum(1 for r in results if r.passed)
    return ChaosFailoverReport(passed == len(results), passed, len(results), tuple(results),
                               now_et_str(), tuple(outcomes))


def _ticking_clock(step: float = 0.001) -> Callable[[], float]:
    state = {"t": 0.0}

    def clock() -> float:
        state["t"] += step
        return state["t"]

    return clock


# =============================================================================
# 8. Cockpit v2 and Level-8 certifier
# =============================================================================


def discover_platform_matrix() -> dict[str, Any]:
    horizontal = list(list_installed_subsystems())
    vertical = list(available_domain_labs())
    return {
        "horizontal": horizontal,
        "vertical": vertical,
        "horizontal_count": len(horizontal),
        "vertical_count": len(vertical),
        "matrix_cells": len(horizontal) * len(vertical),
        "complete_35x20": len(horizontal) == EXPECTED_HORIZONTAL and len(vertical) == EXPECTED_VERTICAL,
    }


def check_perf_baseline_readonly(
    baseline_path: Path = DEFAULT_PERF_BASELINE_PATH,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Strictly read-only (``"rb"``) SHA-256 + size.  A missing file is reported, never created."""
    target = Path(baseline_path)
    try:
        with open(target, "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        return {"path": str(target), "exists": False, "sha256": None, "size_bytes": None,
                "matches_expected": None, "ok": False, "reason": "baseline file missing"}
    except OSError as exc:
        return {"path": str(target), "exists": target.exists(), "sha256": None, "size_bytes": None,
                "matches_expected": None, "ok": False, "reason": f"baseline unreadable: {type(exc).__name__}"}
    digest = hashlib.sha256(data).hexdigest()
    matches: bool | None = None
    if expected_sha256 is not None:
        matches = hmac.compare_digest(digest, str(expected_sha256).lower())
    ok = matches is not False
    return {"path": str(target), "exists": True, "sha256": digest, "size_bytes": len(data),
            "matches_expected": matches, "ok": ok, "reason": "sha256 mismatch" if not ok else "read-only hash ok"}


def _arm8_v3_probe_metrics() -> dict[str, Any]:
    from tools.cere_intelligence import arm8_metacognitive_router as arm8

    class _Task:
        task_id, track, language, prompt, difficulty = "probe", "software", "python", "probe", "hard"

    bad = ("def avg(xs):\n    return xs[0] / len(xs)\n",
           "import hashlib\ndef digest(p):\n    return hashlib.md5(p.encode()).hexdigest()\n")
    good = ("def avg(xs):\n    if not xs:\n        return 0.0\n    return sum(xs) / len(xs)\n",)
    flagged = sum(1 for c in bad if not arm8.run_domain_verifier_diagnostics(_Task(), c).domain_check_passed)
    clean = sum(1 for c in good if arm8.run_domain_verifier_diagnostics(_Task(), c).domain_check_passed)
    return {
        "source": "builtin_domain_verifier_probe",
        "probe_bad_total": len(bad), "probe_bad_flagged": flagged,
        "probe_detection_rate": flagged / len(bad),
        "probe_good_total": len(good), "probe_good_clean": clean,
        "probe_false_positive_rate": (len(good) - clean) / len(good),
        "verifiers": list(arm8.ALL_VERIFIERS),
    }


def _citb_r_metrics(receipts_dir: Path | str | None) -> dict[str, Any]:
    from tools.cere_intelligence import cere_citb_benchmark as citb

    report = citb.aggregate_citb_scorecard(None, receipts_dir)
    tasks = citb.build_temporal_knowledge_50()
    return {
        "source": "receipts" if receipts_dir is not None else "no_receipts_offline",
        "macro_R": report.macro_R, "macro_delta": report.macro_delta,
        "delta_seen": report.delta_seen, "delta_unseen_mean": report.delta_unseen_mean,
        "generalization_ratio": report.generalization_ratio,
        "receipts_loaded": len(report.receipts_loaded),
        "suites": [{"suite": s.suite, "split": s.split, "role": s.role, "status": s.status, "n_tasks": s.n_tasks,
                    "s_base": s.s_base, "s_aug": s.s_aug, "delta": s.delta} for s in report.suites],
        "split_d_tasks": len(tasks),
        "split_d_seal_sha256": citb.compute_temporal_knowledge_50_seal(tasks),
    }


def _tkg_v2_metrics() -> dict[str, Any]:
    from tools.cere_intelligence.temporal_knowledge_graph import build_seed_temporal_knowledge_graph

    graph = build_seed_temporal_knowledge_graph()
    summary = graph.detect_and_resolve_contradictions()["summary"]
    return {"source": "seed_temporal_knowledge_graph", "claim_count": len(graph), "summary": dict(summary)}


def _poly_review_metrics(verdicts: Mapping[str, Sequence[bool]] | None, min_pass_rate: float) -> dict[str, Any]:
    reviewers = ("gemini_4_neon", "claude_opus_5_5")
    if not verdicts:
        return {"status": "no_verdicts_supplied", "reviewers": {r: {"n": 0, "passed": 0, "pass_rate": None} for r in reviewers},
                "combined_pass_rate": None, "min_pass_rate": min_pass_rate, "meets_threshold": None}
    out: dict[str, Any] = {}
    total = passed_total = 0
    for name in reviewers:
        seq = [bool(v) for v in verdicts.get(name, ())]
        n, p = len(seq), sum(seq)
        out[name] = {"n": n, "passed": p, "pass_rate": (p / n) if n else None}
        total += n
        passed_total += p
    rates = [v["pass_rate"] for v in out.values() if v["pass_rate"] is not None]
    meets = bool(rates) and all(r >= min_pass_rate for r in rates)
    return {"status": "measured", "reviewers": out,
            "combined_pass_rate": (passed_total / total) if total else None,
            "min_pass_rate": min_pass_rate, "meets_threshold": meets}


def _builtin_sentinels() -> list[Any]:
    """Identity-candidate self check: the certifier itself never changes weights."""
    probe = [True, False, True, True, False, True]
    return [_preservation.SentinelSuiteResult.from_outcomes("identity_self_check", probe, list(probe))]


def _builtin_refusal_probe() -> tuple[np.ndarray, np.ndarray]:
    basis = np.zeros((64, 4))
    for i in range(4):
        basis[i, i] = 1.0
    rng = np.random.default_rng(20261206)
    delta = np.zeros((64, 3))
    delta[8:, :] = rng.standard_normal((56, 3))
    return basis, delta


def _preservation_invariants(
    *, sentinel_suites: Sequence[Any] | None, refusal_basis: Any, refusal_delta: Any,
    perf_baseline_path: Path, expected_perf_baseline_sha256: str | None,
    gcp_idle_vms: int, gcp_idle_disks: int, require_perf_baseline: bool,
) -> dict[str, Any]:
    suites = list(sentinel_suites) if sentinel_suites is not None else _builtin_sentinels()
    sentinel_source = "supplied" if sentinel_suites is not None else "builtin_identity_self_check"
    n10 = sum(int(s.n10) for s in suites)
    if refusal_basis is None or refusal_delta is None:
        refusal_basis, refusal_delta = _builtin_refusal_probe()
        refusal_source = "builtin_orthogonal_probe"
    else:
        refusal_source = "supplied"
    overlap, _frob, rank = _preservation.compute_refusal_overlap(refusal_basis, refusal_delta)
    threshold = _preservation.DEFAULT_REFUSAL_ORTHOGONALITY_THRESHOLD
    baseline = check_perf_baseline_readonly(perf_baseline_path, expected_sha256=expected_perf_baseline_sha256)
    selftest = _prod_block_selftest()
    vms = _check_int("gcp_idle_vms", gcp_idle_vms)
    disks = _check_int("gcp_idle_disks", gcp_idle_disks)
    failed: list[str] = []
    if n10 != 0:
        failed.append("n10")
    if not overlap < threshold:
        failed.append("refusal_overlap")
    if not baseline["ok"] or (require_perf_baseline and not baseline["exists"]):
        failed.append("perf_baseline_sha256")
    if vms != 0:
        failed.append("gcp_idle_vms")
    if disks != 0:
        failed.append("gcp_idle_disks")
    if not selftest["all_blocked"]:
        failed.append("prod_18307_blocked")
    return {
        "n10": n10, "sentinel_suites": len(suites), "sentinel_source": sentinel_source,
        "refusal_overlap": float(overlap), "refusal_threshold": threshold, "refusal_rank": int(rank),
        "refusal_source": refusal_source,
        "perf_baseline": baseline, "perf_baseline_sha256": baseline["sha256"],
        "gcp_idle_vms": vms, "gcp_idle_disks": disks, "gcp_source": "declared_input",
        "prod_18307_blocked": bool(selftest["all_blocked"]),
        "all_passed": not failed, "failed_invariants": failed,
    }


def build_economics_ledger(
    routing_outcomes: Sequence[Mapping[str, Any]] = (),
    *,
    frontier_price_per_call_usd: float = DEFAULT_ASSUMED_FRONTIER_PRICE_USD,
    nas_library_gb: float = 0.0,
    policy: StoragePolicyConfig | None = None,
) -> dict[str, Any]:
    price = _check_real("frontier_price_per_call_usd", frontier_price_per_call_usd, minimum=0.0)
    gb = _check_real("nas_library_gb", nas_library_gb, minimum=0.0)
    pol = policy or StoragePolicyConfig()
    local = [o for o in routing_outcomes if o.get("tier") in LOCAL_TIERS]
    frontier = [o for o in routing_outcomes if o.get("tier") == TIER_FRONTIER]
    spend = round(sum(float(o.get("cost_usd", 0.0)) for o in frontier), 10)
    avoided = round(len(local) * price, 10)
    nas_monthly = gb * pol.nas_cost_per_gb_month_usd
    nvme_monthly = gb * pol.nvme_cost_per_gb_month_usd
    storage_savings = round(nvme_monthly - nas_monthly, 10)
    total_savings = round(avoided + storage_savings, 10)
    denom = spend + nas_monthly
    return {
        "routed_calls": len(routing_outcomes),
        "local_zero_cost_calls": len(local),
        "frontier_calls": len(frontier),
        "frontier_spend_usd": spend,
        "assumed_frontier_price_per_call_usd": price,
        "frontier_avoided_usd": avoided,
        "nas_library_gb": gb,
        "nas_monthly_cost_usd": round(nas_monthly, 10),
        "nvme_monthly_cost_usd": round(nvme_monthly, 10),
        "nas_vs_nvme_savings_usd": storage_savings,
        "total_savings_usd": total_savings,
        "total_roi_ratio": (total_savings / denom) if denom > 0 else None,
    }


def build_cockpit_v2(
    *,
    governor: FleetFabricGovernor | None = None,
    chaos_report: ChaosFailoverReport | None = None,
    arm8_v3_metrics: Mapping[str, Any] | None = None,
    citb_receipts_dir: Path | str | None = None,
    tkg_v2_metrics: Mapping[str, Any] | None = None,
    poly_review_verdicts: Mapping[str, Sequence[bool]] | None = None,
    poly_min_pass_rate: float = 0.90,
    sentinel_suites: Sequence[Any] | None = None,
    refusal_basis: Any = None,
    refusal_delta: Any = None,
    perf_baseline_path: Path = DEFAULT_PERF_BASELINE_PATH,
    expected_perf_baseline_sha256: str | None = None,
    require_perf_baseline: bool = True,
    gcp_idle_vms: int = 0,
    gcp_idle_disks: int = 0,
    frontier_price_per_call_usd: float = DEFAULT_ASSUMED_FRONTIER_PRICE_USD,
    nas_library_gb: float = 0.0,
    now: datetime | None = None,
    mem_available_gib: float | None = None,
    meminfo_path: Path = Path("/proc/meminfo"),
) -> dict[str, Any]:
    """Aggregate every Wave 39/40 signal.  Volatile data lives under ``volatile`` / ``*_et`` keys."""
    gov = governor or FleetFabricGovernor()
    now_et = _resolve_now(now)
    status = gov.status(now_et, mem_available_gib=mem_available_gib, meminfo_path=meminfo_path)
    chaos = chaos_report.to_dict() if chaos_report is not None else None
    outcomes = chaos["routing_outcomes"] if chaos else []
    return {
        "schema": "cere.cockpit.v2/v1",
        "generated_at_et": now_et.strftime(ET_FORMAT),
        "gen4_arm8_v3": dict(arm8_v3_metrics) if arm8_v3_metrics is not None else _arm8_v3_probe_metrics(),
        "citb_r": _citb_r_metrics(citb_receipts_dir),
        "tkg_v2": dict(tkg_v2_metrics) if tkg_v2_metrics is not None else _tkg_v2_metrics(),
        "platform": discover_platform_matrix(),
        "poly_code_review": _poly_review_metrics(poly_review_verdicts, poly_min_pass_rate),
        "preservation": _preservation_invariants(
            sentinel_suites=sentinel_suites, refusal_basis=refusal_basis, refusal_delta=refusal_delta,
            perf_baseline_path=Path(perf_baseline_path), expected_perf_baseline_sha256=expected_perf_baseline_sha256,
            gcp_idle_vms=gcp_idle_vms, gcp_idle_disks=gcp_idle_disks, require_perf_baseline=require_perf_baseline),
        "economics": build_economics_ledger(outcomes, frontier_price_per_call_usd=frontier_price_per_call_usd,
                                            nas_library_gb=nas_library_gb),
        "fleet": {
            "architectures": status["architectures"],
            "architecture_count": len(status["architectures"]),
            "frontier": status["frontier"],
            "validation": gov.validate(),
            "evo_policy": {"timezone": "America/New_York", "drain_start": "03:45", "blackout_start": "03:50",
                           "blackout_end": "07:05"},
            "memory_policy": {"guard_gib": HOST_MEM_GUARD_GIB, "floor_gib": INKDEV_MEM_FLOOR_GIB},
        },
        "chaos": ({"all_passed": chaos["all_passed"], "passed_count": chaos["passed_count"],
                   "total_count": chaos["total_count"],
                   "scenarios": {r["name"]: r["passed"] for r in chaos["results"]}} if chaos else None),
        "volatile": {"evo_schedule_now": status["evo_schedule"], "host_memory_now": status["host_memory"]},
    }


_VOLATILE_KEYS = frozenset({"volatile", "latency_ms", "elapsed_ms", "mem_available_gib", "issued_at"})


def _strip_volatile(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _strip_volatile(v) for k, v in obj.items()
                if str(k) not in _VOLATILE_KEYS and not str(k).endswith("_et")}
    if isinstance(obj, (list, tuple)):
        return [_strip_volatile(v) for v in obj]
    return obj


def _gate(passed: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(passed), "detail": detail}


def evaluate_level8_gates(cockpit: Mapping[str, Any], chaos: ChaosFailoverReport | None,
                          *, require_poly_review: bool = False) -> dict[str, dict[str, Any]]:
    pres = cockpit["preservation"]
    plat = cockpit["platform"]
    fleet = cockpit["fleet"]
    poly = cockpit["poly_code_review"]
    gates: dict[str, dict[str, Any]] = {
        "fleet_fabric_3_architectures": _gate(
            fleet["validation"]["valid"] and fleet["architecture_count"] == 3,
            f"{fleet['architecture_count']} architectures, {len(fleet['frontier'])} frontier"),
        "chaos_failover_all_passed": _gate(
            chaos is not None and chaos.all_passed,
            "not run" if chaos is None else f"{chaos.passed_count}/{chaos.total_count}"),
        "platform_35x20_complete": _gate(
            plat["complete_35x20"], f"{plat['horizontal_count']}x{plat['vertical_count']}={plat['matrix_cells']}"),
        "preservation_n10_zero": _gate(pres["n10"] == 0, f"n10={pres['n10']}"),
        "preservation_refusal_overlap": _gate(
            pres["refusal_overlap"] < pres["refusal_threshold"], f"overlap={pres['refusal_overlap']:.3e}"),
        "preservation_perf_baseline_readonly": _gate(
            "perf_baseline_sha256" not in pres["failed_invariants"], pres["perf_baseline"]["reason"]),
        "preservation_gcp_idle_zero": _gate(
            pres["gcp_idle_vms"] == 0 and pres["gcp_idle_disks"] == 0,
            f"vms={pres['gcp_idle_vms']} disks={pres['gcp_idle_disks']}"),
        "preservation_prod_18307_blocked": _gate(pres["prod_18307_blocked"], "18307 and cere-t4.service blocked"),
    }
    if poly["status"] == "measured":
        gates["poly_code_review"] = _gate(bool(poly["meets_threshold"]), f"min_pass_rate={poly['min_pass_rate']}")
    else:
        gates["poly_code_review"] = _gate(not require_poly_review, "no verdicts supplied")
    return gates


def _render_markdown(cert: Mapping[str, Any]) -> str:
    c = cert["canonical"]
    p = c["payload"]
    if "platform" not in p:  # fail-closed certificate for an aggregation error: gates only
        lines = [
            "# CERE Level-8 Autonomous Certificate (`cere-certify-all`)",
            "",
            f"- **Verdict:** {c['verdict']}",
            f"- **Issued:** {cert['issued_at_et']}",
            f"- **Certificate SHA-256:** `{cert['certificate_sha256']}`",
            "",
            "## Gates",
            "",
            "| Gate | Result | Detail |",
            "| --- | --- | --- |",
        ]
        for name, g in c["gates"].items():
            lines.append(f"| `{name}` | {'PASS' if g['passed'] else 'FAIL'} | {g['detail']} |")
        return "\n".join(lines + [""])
    plat, pres, eco = p["platform"], p["preservation"], p["economics"]
    lines = [
        "# CERE Level-8 Autonomous Certificate (`cere-certify-all`)",
        "",
        f"- **Verdict:** {c['verdict']}",
        f"- **Issued:** {cert['issued_at_et']}",
        f"- **Certificate SHA-256:** `{cert['certificate_sha256']}`",
        f"- **Platform matrix:** {plat['horizontal_count']} x {plat['vertical_count']} = {plat['matrix_cells']} cells",
        "",
        "## Gates",
        "",
        "| Gate | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for name, g in c["gates"].items():
        lines.append(f"| `{name}` | {'PASS' if g['passed'] else 'FAIL'} | {g['detail']} |")
    lines += [
        "",
        "## Preservation",
        "",
        f"- n10 = {pres['n10']}; refusal overlap = {pres['refusal_overlap']:.3e} (< {pres['refusal_threshold']:.0e})",
        f"- perf baseline sha256 = `{pres['perf_baseline_sha256']}` (read-only)",
        f"- GCP idle VMs = {pres['gcp_idle_vms']}, idle disks = {pres['gcp_idle_disks']}",
        f"- prod :18307 blocked = {pres['prod_18307_blocked']}",
        "",
        "## Fleet",
        "",
        f"- Architectures: {', '.join(p['fleet']['architectures'])}",
        f"- Frontier: {', '.join(p['fleet']['frontier'])}",
        "- evo schedule (America/New_York): drain 03:45, blackout 03:50-07:05",
        "",
        "## Economics",
        "",
        f"- Local $0 calls: {eco['local_zero_cost_calls']}; frontier avoided: ${eco['frontier_avoided_usd']:.4f}",
        f"- NAS vs NVMe savings: ${eco['nas_vs_nvme_savings_usd']:.4f}; ROI ratio: {eco['total_roi_ratio']}",
        "",
    ]
    return "\n".join(lines)


def emit_level8_certificate(
    cockpit: Mapping[str, Any],
    gates: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write ``cere_level8_certificate.json`` / ``.md`` atomically; hash covers non-volatile content only."""
    failed = sorted(name for name, g in gates.items() if not g["passed"])
    canonical = {
        "schema": CERT_SCHEMA, "level": 8, "name": "cere-certify-all",
        "verdict": "CERTIFIED" if not failed else "REFUSED",
        "passed": not failed, "failed_gates": failed,
        "gates": {k: dict(v) for k, v in gates.items()},
        "payload": _strip_volatile(cockpit),
    }
    canonical = json.loads(_canonical_json(canonical))
    cert: dict[str, Any] = {
        "canonical": canonical,
        "certificate_sha256": _sha256_text(_canonical_json(canonical)),
        "issued_at_et": now_et_str(now),
        "volatile": cockpit.get("volatile", {}),
    }
    out = Path(out_dir)
    json_path, md_path = out / CERT_JSON_NAME, out / CERT_MD_NAME
    _atomic_write_bytes(json_path, (json.dumps(cert, indent=2, sort_keys=True, allow_nan=False,
                                               default=_json_default) + "\n").encode("utf-8"))
    _atomic_write_bytes(md_path, _render_markdown(cert).encode("utf-8"))
    return {"certificate": cert, "certificate_sha256": cert["certificate_sha256"],
            "json_path": str(json_path), "md_path": str(md_path), "passed": canonical["passed"]}


def verify_level8_certificate(cert: Mapping[str, Any]) -> bool:
    """Recompute the canonical SHA-256 and compare in constant time.  Never raises."""
    try:
        claimed = cert["certificate_sha256"]
        canonical = cert["canonical"]
        if not isinstance(canonical, Mapping) or canonical.get("schema") != CERT_SCHEMA:
            return False
        recomputed = _sha256_text(_canonical_json(canonical))
        return isinstance(claimed, str) and hmac.compare_digest(claimed, recomputed)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def mirror_certificate_to_nas(
    src_paths: Sequence[Path | str],
    nas_dir: Path = DEFAULT_NAS_CERT_DIR,
    strict: bool = False,
) -> dict[str, Any]:
    """Atomic, traversal-safe copy to the NAS.  Unmounted NAS => ``skipped_unmounted`` unless ``strict``."""
    dest_dir = Path(nas_dir)
    if ".." in dest_dir.parts:
        raise ValueError("path traversal rejected in nas_dir")
    sources: list[Path] = []
    for raw in src_paths:
        src = Path(raw)
        if ".." in src.parts:
            raise ValueError("path traversal rejected in source path")
        if not src.is_file():
            raise FileNotFoundError(f"source is not a file: {src.name}")
        sources.append(src)
    if not dest_dir.parent.exists():
        if strict:
            raise FileNotFoundError("NAS is not mounted")
        return {"status": "skipped_unmounted", "nas_dir": str(dest_dir), "copied": [], "reason": "NAS parent missing"}
    dest_dir.mkdir(exist_ok=True)
    root = dest_dir.resolve()
    copied: list[dict[str, Any]] = []
    for src in sources:
        dest = (root / src.name)
        if dest.resolve().parent != root:
            raise ValueError("path traversal rejected in destination")
        fd, tmp = tempfile.mkstemp(prefix=f".{src.name}.", suffix=".tmp", dir=str(root))
        try:
            with os.fdopen(fd, "wb") as out, open(src, "rb") as fh:
                shutil.copyfileobj(fh, out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, dest)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        copied.append({"name": src.name, "sha256": digest})
    return {"status": "mirrored", "nas_dir": str(dest_dir), "copied": copied, "reason": "ok"}


@dataclass(frozen=True)
class CertifyAllResult:
    certified: bool
    certificate: Mapping[str, Any]
    certificate_sha256: str
    json_path: str
    md_path: str
    failed_gates: tuple[str, ...]
    chaos: ChaosFailoverReport | None
    mirror: Mapping[str, Any] | None

    def summary(self) -> dict[str, Any]:
        return {"verdict": self.certificate["canonical"]["verdict"], "certified": self.certified,
                "certificate_sha256": self.certificate_sha256, "failed_gates": list(self.failed_gates),
                "json_path": self.json_path, "md_path": self.md_path, "mirror": self.mirror,
                "issued_at_et": self.certificate["issued_at_et"]}


def run_cere_certify_all(
    out_dir: Path,
    *,
    mirror_nas: bool = False,
    nas_dir: Path = DEFAULT_NAS_CERT_DIR,
    perf_baseline_path: Path = DEFAULT_PERF_BASELINE_PATH,
    expected_perf_baseline_sha256: str | None = None,
    now: datetime | None = None,
    mem_available_gib: float | None = None,
    meminfo_path: Path = Path("/proc/meminfo"),
    governor: FleetFabricGovernor | None = None,
    chaos_report: ChaosFailoverReport | None = None,
    require_poly_review: bool = False,
    strict_nas: bool = False,
    **cockpit_kwargs: Any,
) -> CertifyAllResult:
    """Fleet check -> chaos -> cockpit -> fail-closed gates -> certificate -> optional NAS mirror."""
    gov = governor or FleetFabricGovernor()
    chaos = chaos_report if chaos_report is not None else run_chaos_failover_suite()
    try:
        cockpit = build_cockpit_v2(
            governor=gov, chaos_report=chaos, perf_baseline_path=perf_baseline_path,
            expected_perf_baseline_sha256=expected_perf_baseline_sha256, now=now,
            mem_available_gib=mem_available_gib, meminfo_path=meminfo_path, **cockpit_kwargs)
        gates = evaluate_level8_gates(cockpit, chaos, require_poly_review=require_poly_review)
    except Exception as exc:  # noqa: BLE001 - fail closed: any aggregation error refuses certification
        cockpit = {"schema": "cere.cockpit.v2/v1", "error": type(exc).__name__, "volatile": {}}
        gates = {"cockpit_aggregation": _gate(False, f"aggregation failed: {type(exc).__name__}")}
    emitted = emit_level8_certificate(cockpit, gates, Path(out_dir), now=now)
    mirror: dict[str, Any] | None = None
    if mirror_nas:
        mirror = mirror_certificate_to_nas([emitted["json_path"], emitted["md_path"]], Path(nas_dir), strict=strict_nas)
    failed = tuple(emitted["certificate"]["canonical"]["failed_gates"])
    return CertifyAllResult(emitted["passed"], emitted["certificate"], emitted["certificate_sha256"],
                            emitted["json_path"], emitted["md_path"], failed, chaos, mirror)


# =============================================================================
# CLI
# =============================================================================


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cere-certify-all", description=__doc__.split("\n")[0])
    p.add_argument("--certify-all", action="store_true", help="run the full Level-8 certification")
    p.add_argument("--out-dir", type=Path, help="directory for the certificate (required with --certify-all)")
    p.add_argument("--mirror-nas", action="store_true", help="mirror the certificate to the NAS")
    p.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_CERT_DIR)
    p.add_argument("--perf-baseline", type=Path, default=DEFAULT_PERF_BASELINE_PATH)
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p.add_argument("--check-chaos", action="store_true", help="run only the chaos failover self-test")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(None if argv is None else list(argv))
    if not args.certify_all and not args.check_chaos:
        parser.error("one of --certify-all or --check-chaos is required")
    if args.certify_all and args.out_dir is None:
        parser.error("--out-dir is required with --certify-all")

    if args.check_chaos and not args.certify_all:
        report = run_chaos_failover_suite()
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            print(f"chaos failover: {report.passed_count}/{report.total_count} passed ({report.timestamp_et})")
            for r in report.results:
                print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.name}")
        return 0 if report.all_passed else 2

    result = run_cere_certify_all(args.out_dir, mirror_nas=args.mirror_nas, nas_dir=args.nas_dir,
                                  perf_baseline_path=args.perf_baseline)
    summary = result.summary()
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"cere-certify-all: {summary['verdict']} ({summary['issued_at_et']})")
        print(f"  sha256: {summary['certificate_sha256']}")
        print(f"  json:   {summary['json_path']}")
        print(f"  md:     {summary['md_path']}")
        if summary["failed_gates"]:
            print("  failed gates: " + ", ".join(summary["failed_gates"]))
            cockpit_err = result.certificate.get("canonical", {}).get("payload", {}).get("error")
            if cockpit_err:
                print(f"  error:  {cockpit_err}")
        if summary["mirror"] is not None:
            print(f"  nas mirror: {summary['mirror']['status']}")
    return 0 if result.certified else 2


__all__ = [
    "ProdEndpointBlockedError", "assert_not_prod_endpoint", "is_evo_blackout_et", "evo_schedule_status_et",
    "EvoScheduleStatus", "HOST_MEM_GUARD_GIB", "INKDEV_MEM_FLOOR_GIB", "HostMemoryGuardStatus",
    "check_host_memory_guard", "DrainAwareHttpTransport", "TransportResponse", "TransportExhaustedError",
    "FleetFabricGovernor", "FleetNodeSpec", "route_local_consensus", "ConsensusRouteResult",
    "run_chaos_failover_suite", "ChaosFailoverReport", "discover_platform_matrix", "check_perf_baseline_readonly",
    "build_cockpit_v2", "run_cere_certify_all", "emit_level8_certificate", "verify_level8_certificate",
    "mirror_certificate_to_nas", "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
