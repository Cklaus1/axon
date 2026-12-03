#!/usr/bin/env python3
"""Unit tests for `unified_fleet_rsi_ledger.py` (axon.fleet_rsi_ledger/1)."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import unified_fleet_rsi_ledger as ufl  # noqa: E402

UTC = __import__("datetime").timezone.utc
DT = __import__("datetime").datetime


def at(hour: int, minute: int = 0) -> DT:
    return DT(2026, 12, 2, hour, minute, tzinfo=UTC)


def fake_http(url: str, timeout_s: float = 1.5):
    if "18485" in url or "18307" in url or "18360" in url:
        return 200, {"ok": True, "latency_ms": 10.0}
    if "11435" in url:
        return 200, {"ok": True, "latency_ms": 25.0}
    return 0, {"error": "connection refused"}


def fake_nvidia(index: int):
    return {"ok": True, "name": "RTX PRO 6000 Blackwell", "util_pct": 61.0, "power_w": 200.0,
            "vram_used_gib": 48.0, "vram_total_gib": 96.0}


def turn(turn_id, model, route, target, latency_ms, **extra):
    rec = {
        "turn_id": turn_id, "session_id": extra.pop("session_id", "s1"),
        "upstream_model": model, "route": route, "upstream_target": target,
        "latency_ms": latency_ms,
    }
    rec.update(extra)
    return rec


def write_turnrefs(dirpath: Path, rows, name="turnrefs-2026-12-01.jsonl"):
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestFleetInventory(unittest.TestCase):
    def test_five_canonical_nodes(self):
        self.assertEqual(len(ufl.FLEET_NODES), 5)
        self.assertEqual(
            set(ufl.FLEET_NODES),
            {"gpumaster_gpu0", "gpumaster_gpu1", "evo", "megapc_5090", "gcp_rtx_pro_6000"},
        )

    def test_gpumaster_gpu0_entry(self):
        n = ufl.FLEET_NODES["gpumaster_gpu0"]
        self.assertEqual(n["urls"], ["http://127.0.0.1:18485"])
        self.assertEqual(n["gpu"], "RTX PRO 6000 Blackwell")
        self.assertEqual(n["vram_gib"], 96.0)
        self.assertEqual(n["cost_mode"], "owned_power")
        self.assertEqual(n["tdp_w"], 325.0)
        self.assertEqual(n["role"], "live_tier0_editswap")

    def test_gpumaster_gpu1_entry(self):
        n = ufl.FLEET_NODES["gpumaster_gpu1"]
        self.assertEqual(n["urls"], ["http://127.0.0.1:18307"])
        self.assertEqual(n["role"], "live_tier0_teacher_synthesis")
        self.assertEqual(n["cost_mode"], "owned_power")
        self.assertEqual(n["tdp_w"], 325.0)

    def test_evo_entry(self):
        n = ufl.FLEET_NODES["evo"]
        self.assertEqual(n["urls"], ["http://127.0.0.1:18351"])
        self.assertEqual(n["host"], "evo")
        self.assertEqual(n["host_ip"], "100.108.15.122")
        self.assertEqual(n["cost_mode"], "owned_power")
        self.assertEqual(n["tdp_w"], 120.0)
        self.assertEqual(n["blackout_utc"], (7, 10))
        self.assertEqual(n["role"], "federated_lora_synth_offpeak")

    def test_megapc_5090_entry(self):
        n = ufl.FLEET_NODES["megapc_5090"]
        self.assertEqual(n["host"], "megapc-wsl")
        self.assertEqual(n["urls"], ["http://100.119.214.115:11435", "http://127.0.0.1:18355"])
        self.assertEqual(n["health_paths"], ["/v1/models", "/api/tags"])  # vLLM + Ollama
        self.assertEqual(n["gpu"], "RTX 5090")
        self.assertEqual(n["vram_gib"], 32.0)
        self.assertEqual(n["cost_mode"], "owned_power")
        self.assertEqual(n["tdp_w"], 450.0)
        self.assertTrue(n["read_only"])
        self.assertEqual(n["role"], "canary_verifier_hedge")

    def test_gcp_entry(self):
        n = ufl.FLEET_NODES["gcp_rtx_pro_6000"]
        self.assertEqual(n["urls"], ["http://127.0.0.1:18360"])
        self.assertEqual(n["cost_mode"], "cloud_metered")
        self.assertEqual(n["hourly_usd"], 2.50)
        self.assertEqual(n["hourly_usd_env"], "GCP_RTX_PRO_6000_USD_HR")
        self.assertEqual(n["tdp_w"], 325.0)
        self.assertEqual(n["role"], "burst_lora_sweep_full_eval")

    def test_all_nodes_have_required_fields(self):
        for nid, n in ufl.FLEET_NODES.items():
            for key in ("node_id", "gpu", "vram_gib", "urls", "health_paths", "cost_mode", "tdp_w", "role"):
                self.assertIn(key, n, f"{nid} missing {key}")
            self.assertTrue(n["urls"] and n["health_paths"])


class TestBlackout(unittest.TestCase):
    def test_blackout_inside_window(self):
        self.assertTrue(ufl.in_blackout(at(7, 0), (7, 10)))
        self.assertTrue(ufl.in_blackout(at(8, 30), (7, 10)))
        self.assertTrue(ufl.in_blackout(at(9, 59), (7, 10)))

    def test_blackout_boundaries(self):
        self.assertFalse(ufl.in_blackout(at(6, 59), (7, 10)))
        self.assertFalse(ufl.in_blackout(at(10, 0), (7, 10)))
        self.assertFalse(ufl.in_blackout(at(23, 0), (7, 10)))

    def test_blackout_none_and_wrap(self):
        self.assertFalse(ufl.in_blackout(at(8), None))
        self.assertTrue(ufl.in_blackout(at(23), (22, 2)))
        self.assertTrue(ufl.in_blackout(at(1), (22, 2)))
        self.assertFalse(ufl.in_blackout(at(3), (22, 2)))

    def test_evo_skipped_during_blackout(self):
        probes = ufl.probe_fleet_nodes(at(8, 0), http_probe=fake_http, nvidia_probe=fake_nvidia)
        self.assertEqual(probes["evo"]["status"], "blackout_protected")
        self.assertFalse(probes["evo"]["probed"])
        self.assertEqual(probes["evo"]["checked_urls"], [])

    def test_evo_probed_outside_blackout(self):
        def http(url, timeout_s):
            return (200, {"ok": True}) if "18351" in url else fake_http(url, timeout_s)

        probes = ufl.probe_fleet_nodes(at(11, 0), http_probe=http, nvidia_probe=fake_nvidia)
        self.assertEqual(probes["evo"]["status"], "up")
        self.assertTrue(probes["evo"]["probed"])


class TestProbing(unittest.TestCase):
    def test_probe_is_get_only_and_1500ms_timeout(self):
        seen = []

        def spy(url, timeout_s):
            seen.append((url, timeout_s))
            return 200, {"ok": True}

        ufl.probe_fleet_nodes(at(12), http_probe=spy, nvidia_probe=fake_nvidia)
        self.assertTrue(seen)
        self.assertTrue(all(t == 1.5 for _, t in seen))

    def test_local_nvidia_telemetry_for_gpumaster(self):
        probes = ufl.probe_fleet_nodes(at(12), http_probe=fake_http, nvidia_probe=fake_nvidia)
        for nid in ("gpumaster_gpu0", "gpumaster_gpu1"):
            self.assertEqual(probes[nid]["power_w"], 200.0)
            self.assertEqual(probes[nid]["vram_used_gib"], 48.0)
            self.assertEqual(probes[nid]["util_pct"], 61.0)

    def test_nvidia_probe_not_called_for_remote_nodes(self):
        calls = []
        ufl.probe_fleet_nodes(
            at(12), http_probe=fake_http,
            nvidia_probe=lambda i: calls.append(i) or {"ok": False, "error": "x"},
        )
        self.assertEqual(sorted(calls), [0, 1])

    def test_megapc_read_only_never_mutates(self):
        with mock.patch.object(ufl, "subprocess") as sp:
            probes = ufl.probe_fleet_nodes(at(12), http_probe=fake_http, nvidia_probe=fake_nvidia)
            sp.run.assert_not_called()
        self.assertTrue(probes["megapc_5090"]["read_only"])
        self.assertEqual(probes["megapc_5090"]["status"], "up")  # vLLM :11435 answers

    def test_down_node_when_all_urls_fail(self):
        probes = ufl.probe_fleet_nodes(at(12), http_probe=lambda u, t: (0, {}), nvidia_probe=fake_nvidia)
        self.assertEqual(probes["megapc_5090"]["status"], "down")
        self.assertEqual(probes["gcp_rtx_pro_6000"]["status"], "down")
        self.assertEqual(probes["gpumaster_gpu0"]["status"], "up")  # power telemetry keeps it up

    def test_raising_probe_never_propagates(self):
        def boom(url, timeout_s):
            raise RuntimeError("tunnel dead")

        probes = ufl.probe_fleet_nodes(at(12), http_probe=boom, nvidia_probe=fake_nvidia)
        self.assertEqual(probes["gcp_rtx_pro_6000"]["status"], "down")
        self.assertIn("tunnel dead", probes["gcp_rtx_pro_6000"]["error"])

    def test_default_http_probe_uses_get(self):
        with mock.patch.object(ufl.urllib.request, "urlopen") as op:
            op.return_value.__enter__.return_value = mock.Mock(status=200, read=lambda n: b'{"ok": true}')
            status, body = ufl._default_http_probe("http://127.0.0.1:18485/healthz", 1.5)
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        req = op.call_args[0][0]
        self.assertEqual(req.get_method(), "GET")


class TestEconomics(unittest.TestCase):
    def setUp(self):
        self.probes = ufl.probe_fleet_nodes(at(12), http_probe=fake_http, nvidia_probe=fake_nvidia)

    def test_owned_vs_cloud_split(self):
        econ = ufl.compute_fleet_economics(self.probes, kwh_usd=0.14, hourly_usd=2.50)
        self.assertEqual(sorted(econ["owned_power_nodes"]),
                         ["evo", "gpumaster_gpu0", "gpumaster_gpu1", "megapc_5090"])
        self.assertEqual(econ["cloud_metered_nodes"], ["gcp_rtx_pro_6000"])

    def test_cloud_metered_60_usd_per_day(self):
        econ = ufl.compute_fleet_economics(self.probes, kwh_usd=0.14, hourly_usd=2.50)
        self.assertEqual(econ["cloud_metered_usd_per_day"], 60.0)

    def test_owned_electricity_math(self):
        econ = ufl.compute_fleet_economics(self.probes, kwh_usd=0.14, hourly_usd=2.50)
        # gpu0/gpu1 use live nvidia-smi 200W each; evo (no SMI) 120W; megapc 450W.
        self.assertEqual(econ["owned_watts"], 970.0)
        self.assertAlmostEqual(econ["owned_kwh_per_day"], 970 * 24 / 1000, places=3)
        self.assertAlmostEqual(econ["owned_electricity_usd_per_day"], 970 * 24 / 1000 * 0.14, places=3)

    def test_fleet_vram_total(self):
        econ = ufl.compute_fleet_economics(self.probes)
        self.assertEqual(econ["total_fleet_vram_gib"], 96 + 96 + 96 + 32 + 96)

    def test_active_and_blackout_accounting(self):
        probes = ufl.probe_fleet_nodes(at(8), http_probe=fake_http, nvidia_probe=fake_nvidia)
        econ = ufl.compute_fleet_economics(probes)
        self.assertEqual(econ["blackout_protected_nodes"], ["evo"])
        self.assertEqual(econ["active_nodes"], 4)  # gpu0, gpu1, megapc, gcp
        self.assertEqual(econ["read_only_nodes"], ["megapc_5090"])

    def test_gcp_rate_env_override(self):
        self.assertEqual(ufl.gcp_hourly_usd({}), 2.50)
        self.assertEqual(ufl.gcp_hourly_usd({"GCP_RTX_PRO_6000_USD_HR": "1.20"}), 1.20)
        self.assertEqual(ufl.gcp_hourly_usd({"GCP_RTX_PRO_6000_USD_HR": "junk"}), 2.50)
        econ = ufl.compute_fleet_economics(self.probes, hourly_usd=ufl.gcp_hourly_usd({"GCP_RTX_PRO_6000_USD_HR": "1.00"}))
        self.assertEqual(econ["cloud_metered_usd_per_day"], 24.0)


class TestDedupedLocalVsFrontier(unittest.TestCase):
    def test_outer_inner_fusen_double_count_fixed(self):
        with self.subTest("dedup"):
            rows = [
                turn("t1", "claude-fusen", "auto", "http://127.0.0.1:18485", 300),
                turn("t1", "claude-fusen", "auto", "http://127.0.0.1:18485", 300),  # inner hop
                turn("t2", "claude-sonnet-4-5", "frontier", "https://api.anthropic.com", 9000),
                turn("t3", "claude-qwen", "model-substitute", "http://127.0.0.1:18307", 400),
            ]
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                write_turnrefs(d, rows)
                ded = ufl.compute_deduped_local_vs_frontier(d)
                self.assertEqual(ded["raw_rows"], 4)
                self.assertEqual(ded["fusen_raw_rows"], 2)
                self.assertEqual(ded["fusen_unique_turns"], 1)
                self.assertEqual(ded["dropped_duplicate_hops"], 1)
                self.assertEqual(ded["deduped_total_turns"], 3)
                self.assertEqual(ded["local_turns"], 2)  # fusen hop served by the local GPU + direct claude-qwen
                self.assertEqual(ded["sonnet_turns"], 1)
                self.assertEqual(ded["frontier_turns"], 0)
                self.assertEqual(ded["zero_dollar_local_share_pct"], round(100 * 2 / 3, 2))

    def test_fusen_by_upstream_model_not_turn_identity(self):
        rows = [
            turn("t1", "claude-fusen", "auto", "http://127.0.0.1:18485", 300, hop="outer"),
            turn("t1", "claude-fusen", "auto", "http://127.0.0.1:18485", 320, hop="inner"),
            turn("t2", "claude-fusen", "auto", "http://127.0.0.1:18485", 500, hop="outer"),
        ]
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, rows)
            ded = ufl.compute_deduped_local_vs_frontier(d)
            self.assertEqual(ded["fusen_unique_turns"], 1)  # one unique upstream_model
            self.assertEqual(ded["fusen_unique_models"], ["claude-fusen"])
            self.assertEqual(ded["deduped_total_turns"], 1)

    def test_sonnet_and_local_latency_stats(self):
        rows = [
            turn("a", "claude-sonnet-4-5", "frontier", "https://api.anthropic.com", 1000),
            turn("b", "claude-sonnet-4-5", "frontier", "https://api.anthropic.com", 3000),
            turn("c", "claude-sonnet-4-5", "frontier", "https://api.anthropic.com", 5000),
            turn("d", "Inkling-2-Mini", "local", "http://127.0.0.1:18485", 100),
            turn("e", "Inkling-2-Mini", "local", "http://127.0.0.1:18485", 200),
        ]
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, rows)
            ded = ufl.compute_deduped_local_vs_frontier(d)
            self.assertEqual(ded["sonnet_p50_ms"], 3000.0)
            self.assertEqual(ded["sonnet_p95_ms"], 5000.0)
            self.assertEqual(ded["sonnet_wait_min"], 0.15)
            self.assertEqual(ded["local_p50_ms"], 150.0)
            self.assertEqual(ded["local_p95_ms"], 200.0)
            self.assertAlmostEqual(ded["local_wait_min"], 0.005, places=3)
            self.assertEqual(ded["speedup_ratio"], 20.0)

    def test_missing_dir_is_failsoft(self):
        ded = ufl.compute_deduped_local_vs_frontier("/nonexistent/turnrefs-dir")
        self.assertEqual(ded["raw_rows"], 0)
        self.assertIsNone(ded["zero_dollar_local_share_pct"])
        self.assertIsNone(ded["speedup_ratio"])

    def test_junk_lines_tolerated(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            d.mkdir(exist_ok=True)
            (d / "turnrefs-2026-12-01.jsonl").write_text(
                "not json\n" + json.dumps(turn("x", "claude-qwen", "local", "http://127.0.0.1:18307", 100)) + "\n",
                encoding="utf-8")
            ded = ufl.compute_deduped_local_vs_frontier(d)
            self.assertEqual(ded["deduped_total_turns"], 1)
            self.assertEqual(ded["local_turns"], 1)


class TestBuildLedger(unittest.TestCase):
    def _fx(self, td: str):
        d = Path(td)
        write_turnrefs(d, [
            turn("t1", "claude-fusen", "auto", "http://127.0.0.1:18485", 300),
            turn("t1", "claude-fusen", "auto", "http://127.0.0.1:18485", 300),
            turn("t2", "claude-sonnet-4-5", "frontier", "https://api.anthropic.com", 9000),
            turn("t3", "claude-qwen", "model-substitute", "http://127.0.0.1:18307", 400),
        ])
        return d

    def test_atomic_json_and_md_outputs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = self._fx(td)
            ledger = ufl.build_fleet_rsi_ledger(
                d, out_dir=d / "out", now_utc=at(12), http_probe=fake_http, nvidia_probe=fake_nvidia)
            j = Path(ledger["outputs"]["json"])
            m = Path(ledger["outputs"]["markdown"])
            self.assertTrue(j.is_file() and m.is_file())
            data = json.loads(j.read_text())
            self.assertEqual(data["schema"], "axon.fleet_rsi_ledger/1")
            md = m.read_text()
            self.assertIn("Unified Fleet RSI Ledger", md)
            self.assertIn("cloud metered", md)
            self.assertIn("outer+inner Loopgate double-count fixed", md)
            self.assertEqual(list((d / "out").glob(".*.tmp")), [])

    def test_kj_per_verified_session(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = self._fx(td)
            (d / "rsi_cycle_ledger.jsonl").write_text(json.dumps({
                "resources": {"est_gpu_joules": 5000.0},
                "data_funnel": {"hard_outcome_verified_passes": 10},
            }) + "\n", encoding="utf-8")
            ledger = ufl.build_fleet_rsi_ledger(
                d, out_dir=d / "out", now_utc=at(12), http_probe=fake_http, nvidia_probe=fake_nvidia)
            self.assertEqual(ledger["kj_per_verified_session"], 0.5)

    def test_no_probe_mode_marks_not_probed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = self._fx(td)
            ledger = ufl.build_fleet_rsi_ledger(d, out_dir=d / "out", now_utc=at(12), probe=False)
            self.assertEqual(ledger["probes"]["evo"]["status"], "not_probed")

    def test_write_failure_is_captured_not_raised(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = self._fx(td)
            with mock.patch.object(ufl, "_atomic_write", side_effect=OSError("read-only fs")):
                ledger = ufl.build_fleet_rsi_ledger(
                    d, out_dir=d / "out", now_utc=at(12), http_probe=fake_http, nvidia_probe=fake_nvidia)
            self.assertIn("error", ledger["outputs"])

    def test_summary_block_never_raises(self):
        with mock.patch.object(ufl, "build_fleet_rsi_ledger", side_effect=RuntimeError("boom")):
            block = ufl.fleet_summary_block("/nope")
        self.assertIn("error", block)

    def test_cli_json_and_self_test(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = self._fx(td)
            rc = ufl.main(["--turnrefs-dir", str(d), "--out-dir", str(Path(td) / "cli-out"), "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(ufl.main(["--self-test"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
