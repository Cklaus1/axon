#!/usr/bin/env python3
"""
Unit tests for Fleet Networking, Context Optimization & Observability Suite
(#144-#146, #151-#160, #191-#197, #199-#200).

Run with:
  python3 -m unittest tests_fleet_mesh_and_observability.py -v
"""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import fleet_mesh_and_observability as fmo


class Test144To146ContextAndPrefixHygiene(unittest.TestCase):
    def test_144_subagent_context_isolator_caps_under_2k_and_scrubs_secrets(self) -> None:
        bloat = (
            "Normal signal line about module A.\n"
            "<tool_output>" + ("verbose log line\n" * 400) + "</tool_output>\n"
            "Secret leak sk-ant-api03-1234567890abcdefghijklmnop should vanish.\n"
            + ("A" * 260 + "\n") * 50
        )
        iso = fmo.SubagentContextIsolator(max_tokens=1500)
        res = iso.isolate(
            bloat,
            objective="Verify GPU thermal thresholds",
            target_files=["fleet_mesh_and_observability.py"],
            constraints=["Read-only inspection"],
        )
        self.assertTrue(res.within_2k_budget)
        self.assertLess(res.brief_est_tokens, 2000)
        self.assertGreater(res.reduction_pct, 75.0)
        self.assertNotIn("sk-ant-api03", res.brief_text)
        self.assertIn("raw_tool_stdout", res.stripped_bloat_items)
        self.assertIn("base64_blob", res.stripped_bloat_items)

    def test_145_cross_client_prefix_normalizer_identical_sha256(self) -> None:
        norm = fmo.CrossClientPrefixNormalizer()
        claude = norm.normalize(
            "You are Claude Code CLI v2.1\r\n"
            "Current date: 2026-12-02\r\n"
            "Session ID: 550e8400-e29b-41d4-a716-446655440000\r\n"
            "Follow strict zero-warning Rust rules.\r\n",
            repo_map=["./src/router.rs", "src/main.rs", "Cargo.toml"],
        )
        micode = norm.normalize(
            "You are MiCode Agent\n"
            "Timestamp: 2026-12-02T19:44:00Z\n"
            "Client: micode-ide\n"
            "Follow strict zero-warning Rust rules.\n",
            repo_map="Cargo.toml\n- src/main.rs\n- src/router.rs\n",
        )
        omp = norm.normalize(
            "You are OMP Multi-Agent\n"
            "Request ID: 123e4567-e89b-12d3-a456-426614174000\n"
            "Harness: omp\n"
            "Follow strict zero-warning Rust rules.\n",
            repo_map=["src/main.rs", "Cargo.toml", "src/router.rs"],
        )
        self.assertEqual(claude.client_detected, "claude_code")
        self.assertEqual(micode.client_detected, "micode")
        self.assertEqual(omp.client_detected, "omp")
        self.assertEqual(claude.prefix_sha256, micode.prefix_sha256)
        self.assertEqual(claude.prefix_sha256, omp.prefix_sha256)

    def test_146_differential_git_diff_summarizer(self) -> None:
        verbose_diff = (
            "diff --git a/src/foo.py b/src/foo.py\n"
            "--- a/src/foo.py\n"
            "+++ b/src/foo.py\n"
            "@@ -1,20 +1,21 @@\n"
            + "".join(f" context_line_{i}\n" for i in range(1, 10))
            + "-old_val = 1\n"
            + "+new_val = 2\n"
            + "+extra_val = 3\n"
            + "".join(f" tail_context_{i}\n" for i in range(1, 12))
        )
        summ = fmo.DifferentialGitDiffSummarizer(context_lines=1).summarize(verbose_diff)
        self.assertEqual(summ.files_changed, 1)
        self.assertEqual(summ.insertions, 2)
        self.assertEqual(summ.deletions, 1)
        self.assertIn("src/foo.py | +2 -1", summ.stat_block)
        self.assertIn(" context_line_9", summ.compact_hunks)
        self.assertIn(" tail_context_1", summ.compact_hunks)
        self.assertNotIn(" context_line_1\n", summ.compact_hunks)
        self.assertNotIn(" tail_context_9", summ.compact_hunks)
        self.assertGreater(summ.compression_ratio_x, 1.3)


class Test151To160FleetMeshAndScheduling(unittest.TestCase):
    def test_151_tailscale_mesh_peer_registry(self) -> None:
        fake_status = {
            "Self": {"HostName": "gpumaster", "TailscaleIPs": ["100.83.207.2"]},
            "Peer": {
                "p1": {
                    "HostName": "wsl-chris",
                    "TailscaleIPs": ["100.119.214.115"],
                    "Online": True,
                    "CurAddr": "192.168.50.144:54356",
                    "Relay": "mia",
                },
                "p2": {
                    "HostName": "evo",
                    "TailscaleIPs": ["100.108.15.122"],
                    "Online": True,
                    "CurAddr": "192.168.50.152:41641",
                    "Relay": "mia",
                },
            },
        }
        reg = fmo.TailscaleMeshPeerRegistry(status_cmd_fn=lambda: fake_status)
        rep = reg.discover_peers()
        self.assertTrue(rep["autossh_replaced"])
        self.assertEqual(rep["direct_wireguard_peers"], 2)
        self.assertEqual(
            rep["fleet_peers"]["megapc-wsl"]["direct_service_urls"]["vllm_5090"],
            "http://100.119.214.115:11435",
        )
        self.assertTrue(rep["fleet_peers"]["evo"]["direct_wireguard"])

    def test_152_and_153_nvml_udp_heartbeat_and_kv_prefix_scorer(self) -> None:
        hb = fmo.NvmlUdpHeartbeat(ttl_s=5.0)
        now_ms = 1_700_000_000_000
        pkt_a = fmo.NodeHeartbeatPacket(
            node_id="gpumaster",
            gpu_index=0,
            temp_c=49.0,
            power_w=45.0,
            vram_used_mb=32000.0,
            vram_total_mb=97887.0,
            util_pct=10.0,
            queue_depth=0,
            max_queue=8,
            tok_s=180.0,
            prefix_hashes=["deadbeef"],
            ts_unix_ms=now_ms,
        )
        pkt_b = fmo.NodeHeartbeatPacket(
            node_id="megapc-wsl",
            gpu_index=0,
            temp_c=55.0,
            power_w=120.0,
            vram_used_mb=14000.0,
            vram_total_mb=32768.0,
            util_pct=35.0,
            queue_depth=4,
            max_queue=8,
            tok_s=200.0,
            prefix_hashes=[],
            ts_unix_ms=now_ms,
        )

        # Real loopback UDP roundtrip test on ephemeral port
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as srv:
            srv.bind(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            srv.settimeout(1.0)
            sent = hb.send_udp(pkt_a, "127.0.0.1", port)
            self.assertLess(sent, 512)
            raw, _ = srv.recvfrom(1024)
            hb.ingest_datagram(raw)

        hb.ingest_datagram(pkt_b.encode_datagram())
        active = hb.active_nodes(now_ms=now_ms + 1000)
        self.assertEqual(len(active), 2)

        scorer = fmo.KvPrefixAwareFleetScorer()
        ranked = scorer.score_nodes(active, request_prefix_hash="deadbeef")
        # gpumaster:gpu0 has prefix_hit=1.0 (0.6) + queue_free=1.0 (0.3) + tok_s_norm=0.9 (0.09) = 0.99
        self.assertEqual(ranked[0].node_key, "gpumaster:gpu0")
        self.assertAlmostEqual(ranked[0].score, 0.99, places=4)
        # megapc-wsl has 0 + 0.15 + 0.10 = 0.25
        self.assertAlmostEqual(ranked[1].score, 0.25, places=4)

    def test_154_cross_host_spec_pipeline(self) -> None:
        pipe = fmo.CrossHostSpecPipeline()
        lan = pipe.plan("gpumaster:gpu0", "evo:gpu0", 2.0, 22.0, 0.80, tailscale_rtt_ms=0.8)
        self.assertTrue(lan["spec_enabled"])
        self.assertGreater(lan["best_candidate"]["speedup_x"], 1.1)

        wan = pipe.plan("gpumaster:gpu0", "remote:gpu", 2.0, 22.0, 0.60, tailscale_rtt_ms=120.0)
        self.assertFalse(wan["spec_enabled"])
        self.assertEqual(wan["recommended_gamma"], 0)

    def test_155_zstd_artifact_sync_planner(self) -> None:
        planner = fmo.ZstdArtifactSyncPlanner(level=3)
        raw = (b"adapter_weight_block_0123456789" * 400)
        comp, codec = planner.compress_bytes(raw)
        self.assertLess(len(comp), len(raw) * 0.15)
        self.assertEqual(planner.decompress_bytes(comp, codec=codec), raw)

        plan = planner.plan_sync(
            local_manifest={"a.safetensors": ("sha1", 10_000_000), "b.json": ("sha2", 4096)},
            remote_manifest={"b.json": ("sha2", 4096)},
            target_peer_ip="100.119.214.115",
            target_dir="/var/cache/loras",
        )
        self.assertEqual(plan["changed_files"], ["a.safetensors"])
        self.assertEqual(plan["skipped_unchanged_files"], ["b.json"])
        self.assertIn("zstd", plan["dry_run_command"])

    def test_156_dynamic_power_cap_governor(self) -> None:
        gov = fmo.DynamicPowerCapGovernor(min_watts=225, mid_watts=275, max_watts=325, dry_run=True)
        eco = gov.recommend(0, util_pct=2.0, queue_depth=0, temp_c=48.0, current_limit_w=325.0, idle_seconds=90.0)
        self.assertEqual(eco["target_limit_w"], 225)
        self.assertFalse(eco["applied"])

        burst = gov.recommend(0, util_pct=75.0, queue_depth=3, temp_c=60.0, current_limit_w=225.0)
        self.assertEqual(burst["target_limit_w"], 325)

        hot = gov.recommend(0, util_pct=80.0, queue_depth=3, temp_c=81.0, current_limit_w=325.0)
        self.assertEqual(hot["target_limit_w"], 225)
        self.assertEqual(hot["mode"], "THERMAL_ECO_CAP")

    def test_157_cuda_mps_5090_profile_protects_audio_budget(self) -> None:
        prof = fmo.CudaMps5090Profile().build_profile(audio_reserved_vram_gb=5.5, audio_sm_pct=25)
        self.assertTrue(prof["audio_sla_protected"])
        self.assertEqual(prof["audio_partition"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "25")
        self.assertEqual(prof["llm_partition"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "75")
        self.assertLessEqual(prof["total_allocated_vram_gb"], 32.0)
        with self.assertRaises(ValueError):
            fmo.CudaMps5090Profile().build_profile(audio_reserved_vram_gb=3.0)

    def test_158_prefill_decode_disaggregator(self) -> None:
        dis = fmo.PrefillDecodeDisaggregator()
        long_req = dis.plan_request(prompt_tokens=8192, expected_output_tokens=512)
        self.assertEqual(long_req["route_mode"], "DISAGGREGATED_GPU0_PREFILL_TO_GPU1_DECODE")
        self.assertTrue(long_req["gpu1_prod_port_18307_untouched"])
        short_req = dis.plan_request(prompt_tokens=256, expected_output_tokens=128)
        self.assertEqual(short_req["route_mode"], "COLOCATED")

    def test_159_idle_opportunistic_train_scheduler_and_evo_blackout(self) -> None:
        sched = fmo.IdleOpportunisticTrainScheduler()
        blackout_dt = datetime(2026, 12, 2, 8, 30, tzinfo=timezone.utc)
        d_blk = sched.decide(2.0, 45.0, 300.0, 5, target_host="evo", now_utc=blackout_dt)
        self.assertEqual(d_blk["action"], "DEFER")

        ok_dt = datetime(2026, 12, 2, 19, 0, tzinfo=timezone.utc)
        d_ok = sched.decide(3.0, 48.0, 120.0, 5, target_host="gpumaster", now_utc=ok_dt)
        self.assertEqual(d_ok["action"], "LAUNCH_BACKGROUND_TRAIN")

        d_busy = sched.decide(3.0, 48.0, 5.0, 5, target_host="gpumaster", now_utc=ok_dt)
        self.assertEqual(d_busy["action"], "PREEMPT_OR_WAIT")

    def test_160_gcp_spot_price_arbitrageur(self) -> None:
        arb = fmo.GcpSpotPriceArbitrageur()
        offers = [
            fmo.SpotGpuOffer("gcp", "us-central1-a", "L4-spot", 0.28, 75.0, 0.04),
            fmo.SpotGpuOffer("gcp", "us-east4-b", "RTX6000-spot", 0.95, 320.0, 0.05),
        ]
        # Fits SLA locally -> LOCAL_GPU
        res_loc = arb.evaluate(100_000, local_queue_wait_min=2.0, sla_deadline_min=30.0, offers=offers)
        self.assertEqual(res_loc["decision"], "LOCAL_GPU")
        # Exceeds SLA locally -> GCP_SPOT_BURST choosing cheaper $/Mtok offer (RTX6000-spot)
        res_burst = arb.evaluate(2_000_000, local_queue_wait_min=45.0, sla_deadline_min=30.0, offers=offers)
        self.assertEqual(res_burst["decision"], "GCP_SPOT_BURST")
        self.assertEqual(res_burst["chosen"]["gpu_type"], "RTX6000-spot")


class Test191To200ObservabilityAndRlMetaRouter(unittest.TestCase):
    def test_191_waterfall_flamegraph_renderer(self) -> None:
        spans = [
            {"trace_id": "t-1", "component": "fusen_router", "stage": "route_and_plan", "duration_ms": 12.5, "status": "ok"},
            {"trace_id": "t-1", "component": "cere", "stage": "wave_infer_gpu0", "duration_ms": 62.5, "status": "ok"},
            {"trace_id": "t-1", "component": "loopgate", "stage": "audit", "duration_ms": 25.0, "status": "ok"},
        ]
        wf = fmo.WaterfallFlamegraphRenderer().render(spans, trace_id="t-1")
        self.assertEqual(wf["trace_total_ms"], 100.0)
        self.assertEqual(len(wf["trace_spans"]), 3)
        self.assertIn("cere.wave_infer_gpu0", wf["ascii_flamegraph"])
        self.assertIn("#", wf["ascii_flamegraph"])

    def test_192_perf_regression_bisector_isolates_exact_culprit(self) -> None:
        commits = [f"c{i:02d}" for i in range(16)]
        # Regression (>3% drop) introduced at c11
        def eval_fn(c: str) -> fmo.PerfSample:
            idx = int(c[1:])
            if idx < 11:
                return fmo.PerfSample(c, tok_s=120.0, ttft_ms=40.0)
            return fmo.PerfSample(c, tok_s=112.0, ttft_ms=44.0)

        rep = fmo.PerfRegressionBisector(regression_threshold_pct=3.0).bisect_commits(commits, eval_fn)
        self.assertEqual(rep["culprit_commit"], "c11")
        self.assertEqual(rep["last_good_commit"], "c10")
        self.assertLessEqual(rep["steps"], 6)

    def test_193_fusen_top_dashboard_snapshot_and_render(self) -> None:
        fake_gpus = [
            {"gpu_index": 0, "name": "RTX PRO 6000", "temp_c": 48.0, "power_w": 37.0, "power_limit_w": 325.0, "vram_used_mb": 32835.0, "vram_total_mb": 97887.0, "util_pct": 2.0}
        ]

        def fake_get(url: str, timeout_s: float):
            if "18496" in url:
                return True, 200, {"stats": {"total_requests": 10, "tier0_wasm_hits": 4}}, 1.2
            if "18495" in url:
                return True, 200, {"device": "cuda:0", "decisions_served": 44, "prefix_cache_hits": 21, "prefix_cache_misses": 3}, 0.9
            return True, 200, {"active_delegates": 0, "total_delegates": 2, "stats": {"triage_calls": 2, "avg_triage_ms": 20.0}}, 0.8

        dash = fmo.FusenTopDashboard(gpu_sampler_fn=lambda: fake_gpus, http_get_fn=fake_get)
        txt = dash.render_dashboard()
        self.assertIn("FUSEN-TOP LIVE DASHBOARD", txt)
        self.assertIn("RTX PRO 6000", txt)
        self.assertIn(":18496 Fusen Router", txt)
        self.assertIn(":18495 Warm WeightLab", txt)
        self.assertIn(":18497 Venus Bridge", txt)

    def test_194_prompt_cache_miss_differ_pinpoints_mutation(self) -> None:
        differ = fmo.PromptCacheMissDiffer()
        req_a = {
            "model": "claude-sonnet-4-5",
            "tools": [{"name": "read_file"}, {"name": "edit_file"}],
            "system": [{"type": "text", "text": "Current time: 2026-12-02T19:00:00Z. Rules..."}],
            "messages": [{"role": "user", "content": "hi"}],
        }
        req_b = {
            "model": "claude-sonnet-4-5",
            "tools": [{"name": "edit_file"}, {"name": "read_file"}],
            "system": [{"type": "text", "text": "Current time: 2026-12-02T19:01:00Z. Rules..."}],
            "messages": [{"role": "user", "content": "hi"}],
        }
        diff = differ.diff_requests(
            req_a,
            req_b,
            headers_a={"anthropic-beta": "prompt-caching-2024-07-31"},
            headers_b={"anthropic-beta": "prompt-caching-2024-07-31"},
        )
        self.assertFalse(diff["cache_hit_expected"])
        self.assertEqual(diff["first_breaking_field"], "tools")
        self.assertEqual(diff["first_breaking_cause"], "tool_order_changed")
        self.assertTrue(any(m["cause"] == "timestamp_drift_in_system" for m in diff["mutations"]))

    def test_195_pareto_solve_frontier_tracker(self) -> None:
        tracker = fmo.ParetoSolveFrontierTracker()
        # Add a strictly dominated model (lower pass@1, higher cost, slower than Inkling-4B)
        tracker.add_point(fmo.ModelEvalPoint("SlowExpensiveBad", 0.50, 0.10, 8.0))
        rep = tracker.compute_frontier()
        self.assertEqual(rep["dominated_count"], 1)
        self.assertEqual(rep["dominated"][0]["model_name"], "SlowExpensiveBad")
        self.assertEqual(rep["best_pass_per_dollar"], "Inkling-4B (GPU0)")

    def test_196_shadow_canary_replayer_fail_closed_gate(self) -> None:
        replayer = fmo.ShadowCanaryReplayer()
        samples = [{"id": i} for i in range(10)]
        ok_rep = replayer.replay(
            samples,
            baseline_fn=lambda s: {"verified_pass": True, "latency_ms": 50.0},
            candidate_fn=lambda s: {"verified_pass": True, "wrong_accepted": False, "latency_ms": 52.0},
        )
        self.assertTrue(ok_rep["promote"])

        bad_rep = replayer.replay(
            samples,
            baseline_fn=lambda s: {"verified_pass": True, "latency_ms": 50.0},
            candidate_fn=lambda s: {"verified_pass": True, "wrong_accepted": s["id"] == 3, "latency_ms": 48.0},
        )
        self.assertFalse(bad_rep["promote"])
        self.assertEqual(bad_rep["wrong_accepted"], 1)

    def test_197_token_waste_audit_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            f = Path(tmpdir) / "turnrefs-2026-12-02.jsonl"
            rows = [
                {
                    "turn_id": "cheap-1",
                    "session_id": "s1",
                    "upstream_model": "Qwen3.8-Flash-Next",
                    "output": {"usage": {"input_tokens": 200, "output_tokens": 50}},
                },
                {
                    "turn_id": "expensive-miss",
                    "session_id": "s2",
                    "upstream_model": "claude-opus-5-5",
                    "output": {
                        "usage": {
                            "input_tokens": 10,
                            "cache_creation_input_tokens": 400_000,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 200,
                        }
                    },
                },
            ]
            f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            dig = fmo.TokenWasteAuditDigest().audit_files(turnrefs_paths=[f], top_k=10)
            self.assertEqual(dig["turns_scanned"], 2)
            self.assertEqual(dig["top_expensive_turns"][0]["turn_id"], "expensive-miss")
            self.assertIn("cold_cache_write_burst", dig["top_expensive_turns"][0]["waste_flags"])
            self.assertGreater(dig["top_expensive_turns"][0]["est_cost_usd"], 5.0)

    def test_199_thermal_acoustic_throttle_guard(self) -> None:
        fake_gpus = [
            {"gpu_index": 0, "name": "GPU0", "temp_c": 80.0, "power_w": 310.0},
            {"gpu_index": 1, "name": "GPU1", "temp_c": 42.0, "power_w": 40.0},
            {"gpu_index": 2, "name": "GPU2", "temp_c": 46.0, "power_w": 35.0},
        ]
        guard = fmo.ThermalAcousticThrottleGuard(gpu_sampler_fn=lambda: fake_gpus)
        # Job with forbid_gpu1_prod=True must migrate from hot GPU 0 -> cool GPU 2 (skipping GPU 1 prod!)
        rep = guard.evaluate(
            running_background_jobs=[
                {"job_id": "dapo-bg-1", "gpu_index": 0, "forbid_gpu1_prod": True}
            ]
        )
        self.assertTrue(rep["throttle_triggered"])
        self.assertEqual(rep["actions"][0]["action"], "MIGRATE")
        self.assertEqual(rep["actions"][0]["to_gpu"], 2)

    def test_200_rl_meta_router_policy_compiler(self) -> None:
        rl = fmo.RlMetaRouterPolicyCompiler()
        easy_ctx = rl.extract_context(prompt_tokens=512, complexity=0.15, cache_warm=True, fleet_load=0.1)
        hard_ctx = rl.extract_context(prompt_tokens=12000, complexity=0.95, cache_warm=False, fleet_load=0.6)

        for _ in range(30):
            # Local Inkling (arm 0) crushes easy tasks: high Verified Solves / ($ * s)
            rl.update(0, easy_ctx, rl.compute_reward(True, 0.0001, 0.8))
            rl.update(4, easy_ctx, rl.compute_reward(True, 0.08, 6.0))
            # Cloud Sonnet (arm 4) solves hard tasks while Inkling fails them
            rl.update(0, hard_ctx, rl.compute_reward(False, 0.0001, 1.0))
            rl.update(4, hard_ctx, rl.compute_reward(True, 0.05, 5.0))

        arm_easy, act_easy, _ = rl.select_action(easy_ctx, explore=False)
        arm_hard, act_hard, _ = rl.select_action(hard_ctx, explore=False)
        self.assertEqual(arm_easy, 0)
        self.assertEqual(act_easy.model, "Inkling-4B")
        self.assertEqual(arm_hard, 4)
        self.assertEqual(act_hard.model, "Claude-Sonnet")
        self.assertEqual(len(act_easy.as_tuple()), 6)
        compiled = rl.compile_policy()
        self.assertEqual(compiled["episodes_trained"], 120)
        self.assertEqual(len(compiled["arms"]), 5)


if __name__ == "__main__":
    unittest.main()
