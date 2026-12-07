"""Tests for Waves 39 & 40: fleet fabric, Cockpit v2 and the Level-8 certifier.

Fully offline and deterministic: no network, no real sleep, all writes isolated to ``tmp_path``.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence import wave39_40_fleet_fabric_and_level8_ops as w  # noqa: E402
from tools.cere_intelligence.wave39_40_fleet_fabric_and_level8_ops import (  # noqa: E402
    ProdEndpointBlockedError, TransportExhaustedError, TransportResponse, assert_not_prod_endpoint,
    check_host_memory_guard, evo_schedule_status_et, is_evo_blackout_et)

ET = ZoneInfo("America/New_York")


def et(h: int, m: int, *, month: int = 1, day: int = 15) -> datetime:
    return datetime(2026, month, day, h, m, tzinfo=ET)


class Script:
    """Scripted requester; each call consumes the next item (int status / exception / response)."""

    def __init__(self, items, body='{"verdict": "A"}'):
        self.items, self.body, self.calls, self.auth = list(items), body, 0, []

    def __call__(self, url, headers, payload, timeout_s):
        self.auth.append(headers.get("Authorization"))
        item = self.items[min(self.calls, len(self.items) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, TransportResponse):
            return item
        return TransportResponse(item, self.body if item == 200 else "")


def transport(items, **kw):
    sleeps: list[float] = []
    req = Script(items)
    t = w.DrainAwareHttpTransport(requester=req, sleep_fn=sleeps.append, **kw)
    return t, req, sleeps


@pytest.fixture(autouse=True)
def _no_network_no_sleep(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network/sleep forbidden in tests")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(time, "sleep", boom)


def tick_clock(step=0.001):
    s = {"t": 0.0}

    def clock():
        s["t"] += step
        return s["t"]

    return clock


# ---------------------------------------------------------------- prod hard-block


@pytest.mark.parametrize("target", [
    "http://127.0.0.1:18307", "https://host.example:18307/v1", "ws://localhost:18307", "tcp://10.0.0.5:18307",
    "http://[::1]:18307/health", "[::1]:18307", "megapc.lan:18307", ":18307", 18307, "18307", " 18307 ",
    "cere-t4.service", "cere-t4", "systemctl restart cere-t4.service", "CERE-T4.SERVICE",
])
def test_prod_endpoint_blocked(target):
    with pytest.raises(ProdEndpointBlockedError):
        assert_not_prod_endpoint(target)


@pytest.mark.parametrize("target", [
    18308, 18309, 18351, 18355, 11435, 183070, "18309", "183070", "http://127.0.0.1:18309",
    "http://megapc.lan:18355", "http://megapc.lan:11435", "http://evo.lan:18351", "http://[::1]:183070", "cere-t5.service",
])
def test_non_prod_endpoints_allowed(target):
    assert_not_prod_endpoint(target)


@pytest.mark.parametrize("bad", [True, False, 1.5, None, b"18307", ["18307"]])
def test_prod_guard_rejects_invalid_types(bad):
    with pytest.raises(TypeError):
        assert_not_prod_endpoint(bad)


def test_prod_guard_enforced_in_transport_registration_dispatch_and_health():
    t, req, _ = transport([200])
    with pytest.raises(ProdEndpointBlockedError):
        t.request("http://127.0.0.1:18307/v1")
    assert req.calls == 0
    with pytest.raises(ProdEndpointBlockedError):
        w.FleetNodeSpec("rogue", "rogue", "local", "m", "hw", url="http://127.0.0.1:18307")
    gov = w.FleetFabricGovernor()
    rogue = w.FleetNodeSpec("rogue_ok", "rogue", "local", "m", "hw", url="http://127.0.0.1:18308")
    object.__setattr__(rogue, "url", "http://127.0.0.1:18307")
    with pytest.raises(ProdEndpointBlockedError):
        gov.register(rogue)
    with pytest.raises(ProdEndpointBlockedError):
        gov.dispatch(w.NODE_GPU0, {}, requester=req, path="/relay/host:18307")
    assert req.calls == 0


# ---------------------------------------------------------------- evo schedule


@pytest.mark.parametrize("h,m,status,blackout,drain,allow", [
    (0, 0, "active", False, False, True),
    (3, 44, "active", False, False, True),
    (3, 45, "draining", False, True, False),
    (3, 49, "draining", False, True, False),
    (3, 50, "blackout", True, True, False),
    (5, 0, "blackout", True, True, False),
    (7, 4, "blackout", True, True, False),
    (7, 5, "active", False, False, True),
    (7, 6, "active", False, False, True),
    (23, 59, "active", False, False, True),
])
def test_evo_boundaries(h, m, status, blackout, drain, allow):
    now = et(h, m)
    s = evo_schedule_status_et(now)
    assert (s.status, s.in_blackout, s.should_drain, s.allow_new_jobs) == (status, blackout, drain, allow)
    assert is_evo_blackout_et(now) is blackout


def test_evo_second_level_half_open_edges():
    assert evo_schedule_status_et(datetime(2026, 1, 15, 3, 44, 59, tzinfo=ET)).status == "active"
    assert evo_schedule_status_et(datetime(2026, 1, 15, 3, 49, 59, tzinfo=ET)).status == "draining"
    assert evo_schedule_status_et(datetime(2026, 1, 15, 7, 4, 59, tzinfo=ET)).status == "blackout"


def test_evo_edt_vs_est_conversion_and_utc_input():
    # 03:50 ET is 07:50 UTC in EDT (summer) but 08:50 UTC in EST (winter).
    assert is_evo_blackout_et(datetime(2026, 7, 15, 7, 50, tzinfo=timezone.utc)) is True
    assert is_evo_blackout_et(datetime(2026, 7, 15, 7, 49, tzinfo=timezone.utc)) is False
    assert is_evo_blackout_et(datetime(2026, 1, 15, 8, 50, tzinfo=timezone.utc)) is True
    assert is_evo_blackout_et(datetime(2026, 1, 15, 7, 50, tzinfo=timezone.utc)) is False  # 02:50 EST
    assert evo_schedule_status_et(datetime(2026, 7, 15, 11, 5, tzinfo=timezone.utc)).status == "active"  # 07:05 EDT
    assert evo_schedule_status_et(datetime(2026, 7, 15, 7, 45, tzinfo=timezone.utc)).status == "draining"
    assert "EDT" in evo_schedule_status_et(et(4, 0, month=7)).now_et
    assert "EST" in evo_schedule_status_et(et(4, 0, month=1)).now_et


def test_evo_naive_datetime_rejected_and_default_now_is_et():
    with pytest.raises(ValueError):
        is_evo_blackout_et(datetime(2026, 1, 15, 4, 0))
    with pytest.raises(ValueError):
        evo_schedule_status_et(datetime(2026, 1, 15, 4, 0))
    with pytest.raises(TypeError):
        evo_schedule_status_et("04:00")  # type: ignore[arg-type]
    assert evo_schedule_status_et().now_et.split()[-1] in ("EST", "EDT")


def test_evo_next_change_et():
    assert evo_schedule_status_et(et(3, 44)).next_change_et.startswith("2026-01-15 03:45:00")
    assert evo_schedule_status_et(et(8, 0)).next_change_et.startswith("2026-01-16 03:45:00")


# ---------------------------------------------------------------- memory guard


@pytest.mark.parametrize("gib,status,workers,action,nas", [
    (68.0, "healthy", 6, "normal", True),
    (128.0, "healthy", 6, "normal", True),
    (67.99, "throttled", 2, "throttle_max_workers_2", True),
    (66.0, "throttled", 2, "throttle_max_workers_2", True),
    (63.68, "throttled", 2, "throttle_max_workers_2", True),
    (63.67, "paused", 0, "pause_background_workers", False),
    (50.0, "paused", 0, "pause_background_workers", False),
    (0.0, "paused", 0, "pause_background_workers", False),
])
def test_memory_guard_policy(gib, status, workers, action, nas):
    g = check_host_memory_guard(gib, default_max_workers=6)
    assert (g.status, g.recommended_max_workers, g.action, g.allow_nas_background) == (status, workers, action, nas)


def test_memory_guard_throttle_never_exceeds_default_workers():
    assert check_host_memory_guard(66.0, default_max_workers=1).recommended_max_workers == 1
    assert (w.HOST_MEM_GUARD_GIB, w.INKDEV_MEM_FLOOR_GIB) == (68.0, 63.68)


def test_memory_guard_reads_meminfo_from_tmp(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal:  264000000 kB\nMemAvailable:   %d kB\nBuffers: 1 kB\n" % int(70 * 1024 * 1024))
    g = check_host_memory_guard(meminfo_path=p)
    assert g.status == "healthy" and g.source == "meminfo" and math.isclose(g.mem_available_gib, 70.0)
    p.write_text("MemAvailable: %d kB\n" % int(60 * 1024 * 1024))
    assert check_host_memory_guard(meminfo_path=p).status == "paused"
    p.write_text("MemTotal: 1 kB\n")
    with pytest.raises(ValueError):
        check_host_memory_guard(meminfo_path=p)


@pytest.mark.parametrize("bad,exc", [(float("nan"), ValueError), (float("inf"), ValueError), (-1.0, ValueError),
                                     (True, TypeError), (False, TypeError), ("70", TypeError)])
def test_memory_guard_rejects_invalid(bad, exc):
    with pytest.raises(exc):
        check_host_memory_guard(bad)


# ---------------------------------------------------------------- transport


def test_transport_503_drain_aware_recovery():
    t, req, sleeps = transport([503, 503, 200], base_backoff_s=0.5)
    r = t.request("http://127.0.0.1:18309/v1")
    assert r.ok and r.attempts == 3 and r.retries == 2
    assert r.status_history == (503, 503, 200) and r.backoff_schedule_s == (0.5, 1.0)
    assert sleeps == [0.5, 1.0] and len(r.drain_events) == 2


def test_transport_429_retry_after_numeric_and_bounded():
    req = Script([TransportResponse(429, headers={"Retry-After": "7"}), TransportResponse(429, headers={"retry-after": "999"}), 200])
    sleeps: list[float] = []
    t = w.DrainAwareHttpTransport(requester=req, sleep_fn=sleeps.append, max_backoff_s=30.0)
    r = t.request("http://127.0.0.1:18309/v1")
    assert r.ok and sleeps == [7.0, 30.0]


def test_transport_retry_after_non_numeric_falls_back_to_exponential():
    req = Script([TransportResponse(503, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), 200])
    sleeps: list[float] = []
    r = w.DrainAwareHttpTransport(requester=req, sleep_fn=sleeps.append, base_backoff_s=0.25).request("http://h:18309")
    assert r.ok and sleeps == [0.25]


@pytest.mark.parametrize("status", [502, 504])
def test_transport_502_504_recovery(status):
    t, _, _ = transport([status, 200])
    r = t.request("http://127.0.0.1:18309/v1")
    assert r.ok and r.attempts == 2


def test_transport_401_token_refresh_without_leakage():
    old, new = "SECRET-OLD-aaa111", "SECRET-NEW-bbb222"
    req = Script([401, 200])
    t = w.DrainAwareHttpTransport(requester=req, token=old, token_refresher=lambda: new, sleep_fn=lambda s: None)
    r = t.request("http://127.0.0.1:18309/v1")
    assert r.ok and r.token_refreshes == 1 and r.attempts == 2
    assert req.auth == [f"Bearer {old}", f"Bearer {new}"]
    surface = json.dumps(r.telemetry()) + repr(r) + repr(t) + str(r.drain_events)
    assert old not in surface and new not in surface


def test_transport_401_exhaustion_error_does_not_leak_token():
    tokens = iter(["SECRET-T1", "SECRET-T2", "SECRET-T3"])
    req = Script([401])
    t = w.DrainAwareHttpTransport(requester=req, token="SECRET-T0", token_refresher=lambda: next(tokens),
                                  sleep_fn=lambda s: None, max_token_refreshes=2)
    with pytest.raises(TransportExhaustedError) as ei:
        t.request("http://127.0.0.1:18309/v1")
    text = str(ei.value) + json.dumps(ei.value.telemetry)
    assert not any(s in text for s in ("SECRET-T0", "SECRET-T1", "SECRET-T2", "SECRET-T3"))
    assert ei.value.telemetry["token_refreshes"] == 2 and req.calls == 3


def test_transport_refresher_failure_never_leaks_message():
    def refresher():
        raise RuntimeError("secret-in-message")

    t = w.DrainAwareHttpTransport(requester=Script([401]), token="x", token_refresher=refresher, sleep_fn=lambda s: None)
    with pytest.raises(TransportExhaustedError) as ei:
        t.request("http://127.0.0.1:18309/v1")
    assert "secret-in-message" not in str(ei.value) and ei.value.__cause__ is None


def test_transport_401_without_refresher_returns_401():
    t, _, _ = transport([401])
    assert t.request("http://127.0.0.1:18309/v1").status == 401


def test_transport_retry_exhaustion():
    t, req, sleeps = transport([503], max_retries=2, base_backoff_s=1.0)
    with pytest.raises(TransportExhaustedError) as ei:
        t.request("http://127.0.0.1:18309/v1")
    assert req.calls == 3 and sleeps == [1.0, 2.0]
    tel = ei.value.telemetry
    assert tel["attempts"] == 3 and tel["status_history"] == [503, 503, 503] and tel["backoff_schedule_s"] == [1.0, 2.0]


@pytest.mark.parametrize("exc", [TimeoutError("t"), ConnectionError("c"), ConnectionResetError("r")])
def test_transport_timeout_and_connection_retry(exc):
    t, _, _ = transport([exc, 200])
    r = t.request("http://127.0.0.1:18309/v1")
    assert r.ok and r.attempts == 2 and r.status_history[0] in ("timeout", "connection_error")


def test_transport_non_retriable_status_returned_immediately():
    t, req, sleeps = transport([404])
    assert t.request("http://127.0.0.1:18309/v1").status == 404
    assert req.calls == 1 and sleeps == []
    assert w.RETRIABLE_STATUS_CODES == frozenset({401, 429, 502, 503, 504})


def test_transport_backoff_caps_at_max():
    t, _, sleeps = transport([503, 503, 503, 200], base_backoff_s=10.0, max_backoff_s=15.0, max_retries=3)
    t.request("http://127.0.0.1:18309/v1")
    assert sleeps == [10.0, 15.0, 15.0]


def test_transport_prod_port_blocked_even_after_retries():
    t, req, _ = transport([503])
    with pytest.raises(ProdEndpointBlockedError):
        t.request("tcp://127.0.0.1:18307")
    assert req.calls == 0


# ---------------------------------------------------------------- fleet governor


def test_fleet_registers_three_architectures_and_frontier():
    gov = w.FleetFabricGovernor()
    assert gov.architectures() == (w.NODE_GPU0, w.NODE_MEGAPC, w.NODE_EVO)
    assert [n.node_id for n in gov.frontier_nodes()] == ["opus_5_5", "gemini_4_neon"]
    assert gov.get("opus_5_5").model == "claude-opus-5-5-high" and gov.get("gemini_4_neon").model == "gemini-4-neon"
    g, m, e = (gov.get(x) for x in gov.architectures())
    assert g.url == "http://127.0.0.1:18309" and g.cost_per_call_usd == 0.0 and g.preemptible
    assert m.url == "http://megapc.lan:18355" and m.secondary_url == "http://megapc.lan:11435" and m.cost_per_call_usd == 0.0
    assert e.url == "http://evo.lan:18351" and e.evo_schedule_gated and e.cost_per_call_usd == 0.0
    v = gov.validate()
    assert v["valid"] and v["architecture_count"] == 3 and v["prod_endpoints"] == 0
    with pytest.raises(ValueError):
        gov.register(g)


def test_fleet_dispatch_blocked_for_evo_during_drain_and_blackout_but_not_gpu0():
    gov = w.FleetFabricGovernor()
    req = Script([200])
    for h, m in ((3, 45), (3, 50), (6, 0)):
        with pytest.raises(w.EvoScheduleBlockedError):
            gov.dispatch(w.NODE_EVO, {}, requester=req, now=et(h, m))
    assert req.calls == 0
    assert gov.dispatch(w.NODE_GPU0, {}, requester=req, now=et(4, 0)).ok
    assert gov.dispatch(w.NODE_EVO, {}, requester=req, now=et(7, 5)).ok


def test_fleet_dispatch_memory_guard_pauses_background():
    gov = w.FleetFabricGovernor()
    req = Script([200])
    with pytest.raises(w.HostMemoryPausedError):
        gov.dispatch(w.NODE_GPU0, {}, requester=req, background=True, mem_available_gib=62.0)
    assert req.calls == 0
    assert gov.dispatch(w.NODE_GPU0, {}, requester=req, background=True, mem_available_gib=66.0).ok
    assert gov.dispatch(w.NODE_GPU0, {}, requester=req, background=False, mem_available_gib=1.0).ok


def test_fleet_megapc_falls_back_to_ollama_url():
    gov = w.FleetFabricGovernor()
    urls: list[str] = []

    def req(url, headers, payload, timeout_s):
        urls.append(url)
        return TransportResponse(503 if ":18355" in url else 200, "")

    r = gov.dispatch(w.NODE_MEGAPC, {}, requester=req, sleep_fn=lambda s: None, max_retries=1)
    assert r.ok and urls[-1].startswith("http://megapc.lan:11435") and urls[0].startswith("http://megapc.lan:18355")


def test_fleet_health_check_and_status():
    gov = w.FleetFabricGovernor()
    assert gov.health_check(w.NODE_GPU0, requester=Script([200]), now=et(10, 0))["healthy"] is True
    assert gov.health_check(w.NODE_EVO, requester=Script([200]), now=et(4, 0))["skipped"] == "evo_schedule_blackout"
    assert gov.health_check(w.NODE_OPUS)["skipped"] == "frontier_not_probed"
    st = gov.status(et(4, 0), mem_available_gib=70.0)
    assert st["evo_schedule"]["in_blackout"] and st["host_memory"]["status"] == "healthy"


# ---------------------------------------------------------------- consensus router


def route(callers, *, now=None, fast=None, frontier=None):
    return w.route_local_consensus("q?", callers=callers, frontier_callers=frontier, fast_path=fast,
                                   now=now or et(10, 0), clock=tick_clock())


def test_router_fast_path_under_5ms_returns_free():
    def never(_p):
        raise AssertionError("must not be called")

    r = route({w.NODE_GPU0: never}, fast=lambda p: "  Yes  ")
    assert (r.tier, r.verdict, r.cost_usd, r.escalated) == ("wasm_url_fast_path", "Yes", 0.0, False)
    assert r.consulted_nodes == ("wasm_url_fast_path",) and r.timestamp_et.endswith("EST")


def test_router_fast_path_over_budget_falls_through():
    r = w.route_local_consensus("q", callers={w.NODE_GPU0: lambda p: "a", w.NODE_MEGAPC: lambda p: "a"},
                                fast_path=lambda p: "a", now=et(10, 0), clock=tick_clock(step=0.010))
    assert r.tier == w.TIER_DUAL and r.errors["wasm_url_fast_path"] == "over_budget"


def test_router_fast_path_miss_or_error_falls_through():
    def broken(_p):
        raise RuntimeError("x")

    for fast in (lambda p: None, broken):
        r = route({w.NODE_GPU0: lambda p: "a", w.NODE_MEGAPC: lambda p: "a"}, fast=fast)
        assert r.tier == w.TIER_DUAL


def test_router_dual_local_agreement_normalized_free():
    r = route({w.NODE_GPU0: lambda p: "The  Answer\n", w.NODE_MEGAPC: lambda p: " the answer"})
    assert (r.tier, r.cost_usd, r.consensus_reached, r.escalated) == ("local_dual_consensus", 0.0, True, False)
    assert r.consulted_nodes == (w.NODE_GPU0, w.NODE_MEGAPC)


def test_router_disagreement_evo_tiebreak_free_outside_blackout():
    r = route({w.NODE_GPU0: lambda p: "A", w.NODE_MEGAPC: lambda p: "B", w.NODE_EVO: lambda p: "b"})
    assert (r.tier, r.verdict, r.cost_usd, r.escalated) == ("evo_tiebreaker", "B", 0.0, False)
    assert r.consulted_nodes[-1] == w.NODE_EVO and r.evo_skipped_reason is None


@pytest.mark.parametrize("h,m", [(3, 45), (3, 50), (4, 15), (7, 4)])
def test_router_evo_never_invoked_during_drain_or_blackout(h, m):
    calls: list[int] = []

    def evo(_p):
        calls.append(1)
        return "A"

    r = route({w.NODE_GPU0: lambda p: "A", w.NODE_MEGAPC: lambda p: "B", w.NODE_EVO: evo},
              now=et(h, m), frontier={w.NODE_OPUS: lambda p: ("C", 0.0421)})
    assert not calls and w.NODE_EVO not in r.consulted_nodes
    assert r.tier == "frontier_escalation" and r.escalated and r.cost_usd == 0.0421 and r.verdict == "C"
    assert r.evo_skipped_reason and ("03:" in r.evo_skipped_reason or "blackout" in r.evo_skipped_reason)


def test_router_three_way_disagreement_escalates_to_frontier_with_cost():
    r = route({w.NODE_GPU0: lambda p: "A", w.NODE_MEGAPC: lambda p: "B", w.NODE_EVO: lambda p: "C"},
              frontier={w.NODE_OPUS: lambda p: ("A", 0.05)})
    assert r.tier == w.TIER_FRONTIER and r.cost_usd == 0.05 and r.node_verdicts[w.NODE_OPUS] == "A"


def test_router_frontier_falls_back_from_opus_to_gemini():
    def bad(_p):
        raise ConnectionError("down")

    r = route({w.NODE_GPU0: lambda p: "A", w.NODE_MEGAPC: lambda p: "B", w.NODE_EVO: lambda p: "C"},
              frontier={w.NODE_OPUS: bad, w.NODE_GEMINI: lambda p: ("G", 0.01)})
    assert r.verdict == "G" and r.cost_usd == 0.01 and r.errors[w.NODE_OPUS] == "ConnectionError"


def test_router_gpu0_failure_plus_5090_and_evo_consensus_free():
    def down(_p):
        raise TimeoutError("gpu0 down")

    r = route({w.NODE_GPU0: down, w.NODE_MEGAPC: lambda p: "A", w.NODE_EVO: lambda p: "a"})
    assert (r.tier, r.verdict, r.cost_usd) == ("evo_tiebreaker", "A", 0.0)
    assert r.errors[w.NODE_GPU0] == "TimeoutError" and r.node_verdicts[w.NODE_GPU0] is None


def test_router_all_local_down_and_no_frontier_is_unresolved_not_crash():
    def down(_p):
        raise ConnectionError("x")

    r = route({w.NODE_GPU0: down, w.NODE_MEGAPC: down, w.NODE_EVO: down})
    assert r.tier == w.TIER_FRONTIER and r.verdict is None and r.resolved is False and r.cost_usd == 0.0


def test_router_validates_prompt_and_naive_now():
    with pytest.raises(ValueError):
        w.route_local_consensus("  ", callers={})
    with pytest.raises(ValueError):
        w.route_local_consensus("q", callers={}, now=datetime(2026, 1, 1, 4, 0))


def test_router_through_governor_callers_end_to_end():
    gov = w.FleetFabricGovernor()
    body = json.dumps({"choices": [{"message": {"content": "Paris"}}]})
    req = lambda u, h, p, t: TransportResponse(200, body)  # noqa: E731
    callers = {n: gov.make_caller(n, requester=req, now=et(10, 0)) for n in gov.architectures()}
    r = route(callers)
    assert r.tier == w.TIER_DUAL and r.verdict == "Paris"


# ---------------------------------------------------------------- chaos


def test_chaos_suite_all_scenarios_pass_deterministically():
    a, b = w.run_chaos_failover_suite(), w.run_chaos_failover_suite()
    assert a.all_passed and a.passed_count == a.total_count == 6
    assert [r.name for r in a.results] == [
        "gpu0_503_inkdev_preemption", "gpu0_401_token_rotation", "gpu0_503_plus_5090_timeout_failover",
        "evo_blackout_bypass", "mem_guard_throttle_and_nas_fallback", "prod_18307_hard_block"]
    strip = lambda rep: [(r.name, r.passed, dict(r.details)) for r in rep.results]  # noqa: E731
    assert strip(a) == strip(b)
    assert a.timestamp_et.endswith(("EST", "EDT"))


def test_chaos_details_match_spec():
    d = {r.name: r.details for r in w.run_chaos_failover_suite().results}
    assert d["gpu0_503_inkdev_preemption"]["attempts"] == 3 and d["gpu0_503_inkdev_preemption"]["dropped_requests"] == 0
    assert d["gpu0_401_token_rotation"]["attempts"] == 2 and d["gpu0_401_token_rotation"]["secret_leaked"] is False
    assert d["evo_blackout_bypass"]["evo_calls"] == 0
    assert d["mem_guard_throttle_and_nas_fallback"]["throttle_max_workers"] == 2
    assert d["mem_guard_throttle_and_nas_fallback"]["paused_max_workers"] == 0
    assert d["prod_18307_hard_block"]["all_blocked"] is True


# ---------------------------------------------------------------- cockpit v2


@pytest.fixture()
def baseline(tmp_path):
    p = tmp_path / "axon_tools_perf_baseline.json"
    p.write_text('{"ok": true}\n')
    return p


def test_platform_matrix_35x20_live():
    m = w.discover_platform_matrix()
    assert (m["horizontal_count"], m["vertical_count"], m["matrix_cells"]) == (35, 20, 700)
    assert m["complete_35x20"] is True


def test_perf_baseline_readonly_hash_and_missing(tmp_path, baseline):
    before = (baseline.read_bytes(), baseline.stat().st_mtime_ns)
    r = w.check_perf_baseline_readonly(baseline)
    assert r["exists"] and r["sha256"] == hashlib.sha256(before[0]).hexdigest() and r["size_bytes"] == len(before[0])
    assert (baseline.read_bytes(), baseline.stat().st_mtime_ns) == before
    missing = tmp_path / "nope" / "baseline.json"
    m = w.check_perf_baseline_readonly(missing)
    assert m["exists"] is False and m["ok"] is False and not missing.exists() and not missing.parent.exists()
    assert w.check_perf_baseline_readonly(baseline, expected_sha256="0" * 64)["ok"] is False


def test_perf_baseline_opened_only_in_rb(monkeypatch, baseline):
    modes: list[str] = []
    real_open = open

    def spy(file, mode="r", *a, **k):
        if str(file) == str(baseline):
            modes.append(mode)
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr("builtins.open", spy)
    w.check_perf_baseline_readonly(baseline)
    assert modes == ["rb"]


def cockpit(baseline, **kw):
    return w.build_cockpit_v2(perf_baseline_path=baseline, now=et(10, 0), mem_available_gib=70.0, **kw)


def test_cockpit_aggregates_all_sections(baseline):
    chaos = w.run_chaos_failover_suite()
    c = cockpit(baseline, chaos_report=chaos, poly_review_verdicts={"gemini_4_neon": [True] * 9 + [False],
                                                                     "claude_opus_5_5": [True] * 10},
                nas_library_gb=500.0)
    assert c["gen4_arm8_v3"]["probe_detection_rate"] == 1.0 and c["gen4_arm8_v3"]["probe_false_positive_rate"] == 0.0
    assert c["citb_r"]["split_d_tasks"] == 50 and len(c["citb_r"]["split_d_seal_sha256"]) == 64
    assert c["tkg_v2"]["claim_count"] >= 16 and c["tkg_v2"]["summary"]["claims_independently_verified"] >= 1
    assert c["platform"]["matrix_cells"] == 700
    assert c["poly_code_review"]["meets_threshold"] is True
    assert c["poly_code_review"]["reviewers"]["gemini_4_neon"]["pass_rate"] == 0.9
    p = c["preservation"]
    assert p["n10"] == 0 and p["refusal_overlap"] < 1e-6 and p["gcp_idle_vms"] == 0 and p["gcp_idle_disks"] == 0
    assert p["prod_18307_blocked"] is True and p["perf_baseline_sha256"] == hashlib.sha256(baseline.read_bytes()).hexdigest()
    e = c["economics"]
    assert e["local_zero_cost_calls"] >= 0
    assert e["frontier_calls"] == 2 and e["frontier_spend_usd"] > 0
    assert e["nas_vs_nvme_savings_usd"] == pytest.approx(500.0 * (0.08 - 0.004))
    assert e["total_roi_ratio"] is not None and e["total_roi_ratio"] > 1.0
    f = c["fleet"]
    assert f["architecture_count"] == 3 and f["validation"]["valid"] and f["frontier"] == ["opus_5_5", "gemini_4_neon"]
    assert c["volatile"]["host_memory_now"]["status"] == "healthy"
    assert c["volatile"]["evo_schedule_now"]["status"] == "active"


def test_economics_ledger_counts_local_free_calls_and_avoided_cost():
    eco = w.build_economics_ledger(
        [{"tier": "wasm_url_fast_path", "cost_usd": 0.0}, {"tier": "local_dual_consensus", "cost_usd": 0.0},
         {"tier": "evo_tiebreaker", "cost_usd": 0.0}, {"tier": "frontier_escalation", "cost_usd": 0.04}],
        frontier_price_per_call_usd=0.02, nas_library_gb=0.0)
    assert eco["local_zero_cost_calls"] == 3 and eco["frontier_avoided_usd"] == pytest.approx(0.06)
    assert eco["frontier_spend_usd"] == pytest.approx(0.04) and eco["total_roi_ratio"] == pytest.approx(0.06 / 0.04)
    with pytest.raises(ValueError):
        w.build_economics_ledger([], frontier_price_per_call_usd=-1.0)
    with pytest.raises(TypeError):
        w.build_economics_ledger([], nas_library_gb=True)


# ---------------------------------------------------------------- certification


def certify(tmp_path, baseline, name="out", **kw):
    kw.setdefault("now", et(10, 0))
    kw.setdefault("mem_available_gib", 70.0)
    return w.run_cere_certify_all(tmp_path / name, perf_baseline_path=baseline, **kw)


def test_certify_all_passes_and_writes_atomically(tmp_path, baseline):
    res = certify(tmp_path, baseline)
    assert res.certified and res.failed_gates == () and res.chaos is not None and res.chaos.all_passed
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["cere_level8_certificate.json", "cere_level8_certificate.md"]
    on_disk = json.loads((out / "cere_level8_certificate.json").read_text())
    assert w.verify_level8_certificate(on_disk) and on_disk["canonical"]["verdict"] == "CERTIFIED"
    assert on_disk["canonical"]["level"] == 8 and len(on_disk["certificate_sha256"]) == 64


def test_certificate_sha256_deterministic_across_runs_and_times(tmp_path, baseline):
    a = certify(tmp_path, baseline, "a", now=et(10, 0))
    b = certify(tmp_path, baseline, "b", now=et(15, 30, month=7), mem_available_gib=90.0)
    assert a.certificate_sha256 == b.certificate_sha256
    assert a.certificate["issued_at_et"] != b.certificate["issued_at_et"]


def test_certificate_changes_when_inputs_change(tmp_path, baseline):
    a = certify(tmp_path, baseline, "a")
    other = tmp_path / "other.json"
    other.write_text('{"ok": false}')
    b = certify(tmp_path, other, "b")
    assert a.certificate_sha256 != b.certificate_sha256


def test_verify_detects_tampering(tmp_path, baseline):
    cert = json.loads(json.dumps(certify(tmp_path, baseline).certificate))
    assert w.verify_level8_certificate(cert)
    tampered = json.loads(json.dumps(cert))
    tampered["canonical"]["verdict"] = "REFUSED"
    assert not w.verify_level8_certificate(tampered)
    tampered = json.loads(json.dumps(cert))
    tampered["canonical"]["payload"]["preservation"]["n10"] = 3
    assert not w.verify_level8_certificate(tampered)
    tampered = json.loads(json.dumps(cert))
    tampered["certificate_sha256"] = "0" * 64
    assert not w.verify_level8_certificate(tampered)
    for junk in ({}, {"canonical": 1}, {"certificate_sha256": 5, "canonical": {}}, None):
        assert w.verify_level8_certificate(junk) is False  # type: ignore[arg-type]


def test_fail_closed_missing_perf_baseline(tmp_path):
    res = certify(tmp_path, tmp_path / "absent" / "baseline.json")
    assert not res.certified and "preservation_perf_baseline_readonly" in res.failed_gates
    assert res.certificate["canonical"]["verdict"] == "REFUSED"
    assert not (tmp_path / "absent").exists()
    assert w.verify_level8_certificate(res.certificate)


@pytest.mark.parametrize("kw,gate", [
    ({"gcp_idle_vms": 1}, "preservation_gcp_idle_zero"),
    ({"gcp_idle_disks": 2}, "preservation_gcp_idle_zero"),
    ({"expected_perf_baseline_sha256": "f" * 64}, "preservation_perf_baseline_readonly"),
])
def test_fail_closed_preservation_gates(tmp_path, baseline, kw, gate):
    res = certify(tmp_path, baseline, **kw)
    assert not res.certified and gate in res.failed_gates


def test_fail_closed_n10_regression(tmp_path, baseline):
    bad = w._preservation.SentinelSuiteResult.from_outcomes("s", [True, True], [True, False])
    res = certify(tmp_path, baseline, sentinel_suites=[bad])
    assert not res.certified and "preservation_n10_zero" in res.failed_gates


def test_fail_closed_refusal_overlap(tmp_path, baseline):
    basis = np.eye(8)[:, :2]
    delta = np.zeros((8, 1))
    delta[0, 0] = 1.0
    res = certify(tmp_path, baseline, refusal_basis=basis, refusal_delta=delta)
    assert not res.certified and "preservation_refusal_overlap" in res.failed_gates


def test_fail_closed_chaos_failure_and_poly_review(tmp_path, baseline):
    good = w.run_chaos_failover_suite()
    bad = w.ChaosFailoverReport(False, 5, 6, good.results, good.timestamp_et, good.routing_outcomes)
    res = certify(tmp_path, baseline, chaos_report=bad)
    assert not res.certified and "chaos_failover_all_passed" in res.failed_gates
    res = certify(tmp_path, baseline, "p", poly_review_verdicts={"gemini_4_neon": [True, False], "claude_opus_5_5": [True, True]})
    assert not res.certified and "poly_code_review" in res.failed_gates
    res = certify(tmp_path, baseline, "q", require_poly_review=True)
    assert not res.certified and "poly_code_review" in res.failed_gates


def test_fail_closed_aggregation_error(tmp_path, baseline):
    res = certify(tmp_path, baseline, gcp_idle_vms=-1)
    assert not res.certified and res.failed_gates == ("cockpit_aggregation",)


def test_et_only_timestamps_in_artifacts(tmp_path, baseline):
    res = certify(tmp_path, baseline, now=et(10, 0, month=7))
    texts = [Path(res.json_path).read_text(), Path(res.md_path).read_text(), json.dumps(res.certificate)]
    bad = re.compile(r"\bUTC\b|\+00:00|\d{2}:\d{2}:\d{2}Z|\dZ\b|\bGMT\b")
    for t in texts:
        assert not bad.search(t), bad.search(t)
    stamps = re.findall(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (\w+)", texts[0])
    assert stamps and set(stamps) <= {"EST", "EDT"}
    assert res.certificate["issued_at_et"].endswith("EDT")


def test_utc_aware_now_is_rendered_in_et(tmp_path, baseline):
    res = certify(tmp_path, baseline, now=datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc))
    assert res.certificate["issued_at_et"] == "2026-07-15 10:00:00 EDT"


# ---------------------------------------------------------------- NAS mirror


def test_mirror_success_and_unmounted_skip(tmp_path, baseline):
    res = certify(tmp_path, baseline)
    srcs = [res.json_path, res.md_path]
    nas_parent = tmp_path / "nas"
    nas_parent.mkdir()
    ok = w.mirror_certificate_to_nas(srcs, nas_parent / "certificates")
    assert ok["status"] == "mirrored" and {c["name"] for c in ok["copied"]} == {Path(s).name for s in srcs}
    assert (nas_parent / "certificates" / "cere_level8_certificate.json").read_bytes() == Path(res.json_path).read_bytes()
    assert not [p for p in (nas_parent / "certificates").iterdir() if p.name.endswith(".tmp")]
    skipped = w.mirror_certificate_to_nas(srcs, tmp_path / "unmounted" / "certificates")
    assert skipped["status"] == "skipped_unmounted" and not (tmp_path / "unmounted").exists()
    with pytest.raises(FileNotFoundError):
        w.mirror_certificate_to_nas(srcs, tmp_path / "unmounted" / "certificates", strict=True)


def test_mirror_rejects_path_traversal(tmp_path, baseline):
    res = certify(tmp_path, baseline)
    with pytest.raises(ValueError):
        w.mirror_certificate_to_nas([res.json_path], tmp_path / "nas" / ".." / "x")
    with pytest.raises(ValueError):
        w.mirror_certificate_to_nas([Path(res.json_path).parent / ".." / "out" / "cere_level8_certificate.json"], tmp_path)
    with pytest.raises(FileNotFoundError):
        w.mirror_certificate_to_nas([tmp_path / "missing.json"], tmp_path)


def test_certify_with_mirror_option(tmp_path, baseline):
    (tmp_path / "nas").mkdir()
    res = certify(tmp_path, baseline, mirror_nas=True, nas_dir=tmp_path / "nas" / "certs")
    assert res.mirror["status"] == "mirrored"
    res2 = certify(tmp_path, baseline, "o2", mirror_nas=True, nas_dir=tmp_path / "gone" / "certs")
    assert res2.mirror["status"] == "skipped_unmounted" and res2.certified


# ---------------------------------------------------------------- CLI


def test_cli_certify_all_end_to_end(tmp_path, baseline, capsys):
    out = tmp_path / "cli_out"
    rc = w.main(["--certify-all", "--out-dir", str(out), "--perf-baseline", str(baseline), "--json"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["certified"] and summary["verdict"] == "CERTIFIED" and summary["mirror"] is None
    cert = json.loads((out / "cere_level8_certificate.json").read_text())
    assert w.verify_level8_certificate(cert) and cert["certificate_sha256"] == summary["certificate_sha256"]


def test_cli_missing_baseline_exits_nonzero_and_mirror_flag(tmp_path, capsys):
    rc = w.main(["--certify-all", "--out-dir", str(tmp_path / "o"), "--perf-baseline", str(tmp_path / "none.json"),
                 "--mirror-nas", "--nas-dir", str(tmp_path / "nonas" / "c")])
    text = capsys.readouterr().out
    assert rc == 2 and "REFUSED" in text and "skipped_unmounted" in text


def test_cli_check_chaos_and_arg_errors(tmp_path, capsys):
    assert w.main(["--check-chaos", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["all_passed"] is True
    assert w.main(["--check-chaos"]) == 0 and "6/6" in capsys.readouterr().out
    for argv in ([], ["--certify-all"]):
        with pytest.raises(SystemExit):
            w.main(argv)


def test_cli_module_entrypoint_exists():
    src = Path(w.__file__).read_text()
    assert 'if __name__ == "__main__"' in src and "--certify-all" in src


def test_no_writes_outside_tmp_and_prod_baseline_untouched(tmp_path, baseline):
    prod = w.DEFAULT_PERF_BASELINE_PATH
    before = prod.stat().st_mtime_ns if prod.exists() else None
    certify(tmp_path, baseline)
    assert (prod.stat().st_mtime_ns if prod.exists() else None) == before
