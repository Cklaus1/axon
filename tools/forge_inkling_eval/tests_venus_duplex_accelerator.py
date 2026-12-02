#!/usr/bin/env python3
"""
Comprehensive unit + benchmark tests for Realtime-Venus Full-Duplex Multimodal
Accelerator Suite (#181, #183, #184, #185, #186, #187, #188, #190).

Run:
    python3 -m unittest tests_venus_duplex_accelerator.py -v
"""

from __future__ import annotations

import math
import struct
import sys
import threading
import unittest
from pathlib import Path
from typing import List

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import venus_duplex_accelerator as vda  # noqa: E402


def _make_sine_pcm16(
    sample_rate: int = 16000,
    duration_s: float = 0.2,
    freq_hz: float = 440.0,
    amp: float = 10000.0,
    channels: int = 1,
) -> bytes:
    n = int(round(sample_rate * duration_s))
    samples: List[int] = []
    for i in range(n):
        val = int(amp * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        for _ in range(channels):
            samples.append(val)
    return struct.pack(f"<{len(samples)}h", *samples)


class Test181Opus20msFramePacketizer(unittest.TestCase):
    def test_exact_20ms_slicing_and_roundtrip_decode(self) -> None:
        pkt = vda.Opus20msFramePacketizer(sample_rate=16000, channels=1, codec="opus_framed")
        pcm = _make_sine_pcm16(sample_rate=16000, duration_s=0.10)  # 100 ms = 5 frames
        frames = pkt.slice_pcm16(pcm, capture_ts_ms=100.0)
        self.assertEqual(len(frames), 5)
        for idx, f in enumerate(frames):
            self.assertEqual(f.seq, idx)
            self.assertAlmostEqual(f.duration_ms, 20.0)
            self.assertAlmostEqual(f.timestamp_ms, idx * 20.0)
            self.assertTrue(f.is_speech)
            recovered = pkt.decode_payload(f)
            self.assertEqual(len(recovered), 640)
            self.assertEqual(recovered, pcm[idx * 640 : (idx + 1) * 640])

    def test_partial_frame_buffering_and_zero_pad_flush(self) -> None:
        pkt = vda.Opus20msFramePacketizer(sample_rate=16000, channels=1, codec="pcm16")
        # 500 bytes is < 640 bytes (20 ms @ 16 kHz mono)
        self.assertEqual(pkt.slice_pcm16(b"\x01\x00" * 250), [])
        # Another 200 bytes -> 1 complete frame (640B) + 60B remainder
        frames = pkt.slice_pcm16(b"\x02\x00" * 100)
        self.assertEqual(len(frames), 1)
        flushed = pkt.flush(pad_zero=True)
        self.assertIsNotNone(flushed)
        assert flushed is not None
        self.assertEqual(len(flushed.payload), 640)
        self.assertIsNone(pkt.flush())

    def test_jitter_buffer_reordering_dedup_late_and_plc(self) -> None:
        pkt = vda.Opus20msFramePacketizer(sample_rate=16000, channels=1, codec="opus_framed")
        pcm = _make_sine_pcm16(sample_rate=16000, duration_s=0.10)
        frames = pkt.slice_pcm16(pcm, capture_ts_ms=0.0)  # seq 0..4

        # Deliver out of order: 0, 2, 1, dup(1), skip 3, deliver 4
        self.assertTrue(pkt.push_to_jitter_buffer(frames[0], arrival_ts_ms=10.0))
        self.assertTrue(pkt.push_to_jitter_buffer(frames[2], arrival_ts_ms=56.0))
        self.assertTrue(pkt.push_to_jitter_buffer(frames[1], arrival_ts_ms=34.0))
        self.assertFalse(pkt.push_to_jitter_buffer(frames[1], arrival_ts_ms=35.0))  # dup
        self.assertTrue(pkt.push_to_jitter_buffer(frames[4], arrival_ts_ms=105.0))

        # Pop sequential playout: 0, 1, 2, PLC(3), 4
        out = [pkt.pop_for_playout() for _ in range(5)]
        self.assertEqual([f.seq for f in out if f is not None], [0, 1, 2, 3, 4])
        self.assertFalse(out[0].is_plc)  # type: ignore[union-attr]
        self.assertTrue(out[3].is_plc)   # type: ignore[union-attr]
        self.assertFalse(out[4].is_plc)  # type: ignore[union-attr]

        # Late arrival of seq 3 after playout advanced past it must be dropped
        self.assertFalse(pkt.push_to_jitter_buffer(frames[3], arrival_ts_ms=150.0))
        st = pkt.stats()
        self.assertEqual(st["packets_dropped_dup"], 1)
        self.assertEqual(st["packets_dropped_late"], 1)
        self.assertEqual(st["plc_frames_synthesized"], 1)
        self.assertGreater(st["jitter_ms"], 0.0)
        self.assertGreaterEqual(st["target_delay_ms"], pkt.min_jitter_delay_ms)

    def test_e2e_voice_latency_budget_under_250ms(self) -> None:
        pkt = vda.Opus20msFramePacketizer(sample_rate=24000, channels=1)
        bd = pkt.record_e2e_turn(
            audio_encoder_ms=2.5,
            backbone_ttft_ms=72.0,
            vocoder_ttfa_ms=42.0,
            playout_overhead_ms=8.0,
        )
        self.assertTrue(bd.within_target(250.0))
        self.assertLess(bd.total_e2e_ms, 200.0)
        self.assertTrue(pkt.stats()["within_250ms_budget"])


class Test183StreamingS3VocoderPipeline(unittest.TestCase):
    def test_first_chunk_triggers_at_6_to_8_tokens_under_80ms_ttfa(self) -> None:
        for trigger in (6, 7, 8):
            voc = vda.StreamingS3VocoderPipeline(
                first_chunk_tokens=trigger,
                steady_chunk_tokens=16,
                sample_rate=24000,
            )
            voc.start_utterance(f"utt_{trigger}")
            for i in range(trigger - 1):
                self.assertIsNone(voc.push_token(100 + i))

            first = voc.push_token(200)
            self.assertIsNotNone(first)
            assert first is not None
            self.assertTrue(first.is_first_chunk)
            self.assertFalse(first.is_final_chunk)
            self.assertEqual(len(first.token_ids), trigger)
            self.assertIsNotNone(first.ttfa_ms)
            assert first.ttfa_ms is not None
            self.assertLess(first.ttfa_ms, 80.0)
            self.assertGreater(len(first.pcm16_bytes), 0)
            self.assertLess(voc.estimate_gpu_ttfa_ms(), 80.0)
            self.assertTrue(voc.stats()["meets_80ms_ttfa"])

    def test_invalid_first_chunk_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            vda.StreamingS3VocoderPipeline(first_chunk_tokens=5)
        with self.assertRaises(ValueError):
            vda.StreamingS3VocoderPipeline(first_chunk_tokens=9)

    def test_streaming_chunks_flush_and_barge_in_abort(self) -> None:
        voc = vda.StreamingS3VocoderPipeline(first_chunk_tokens=6, steady_chunk_tokens=12)
        voc.start_utterance("stream_1")
        # 6 (first) + 12 (second) + 4 (queued remainder) = 22 tokens
        chunks = voc.push_tokens(range(22))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0].token_ids), 6)
        self.assertEqual(len(chunks[1].token_ids), 12)
        final = voc.flush()
        self.assertIsNotNone(final)
        assert final is not None
        self.assertTrue(final.is_final_chunk)
        self.assertEqual(len(final.token_ids), 4)

        # Barge-in abort drops queued tokens and ignores subsequent pushes until next utterance
        voc.start_utterance("stream_2")
        self.assertEqual(voc.push_tokens([1, 2, 3]), [])
        dropped = voc.abort_barge_in()
        self.assertEqual(dropped, 3)
        self.assertEqual(voc.push_tokens(range(10)), [])
        self.assertIsNone(voc.flush())


class Test184AdaptiveVideoFrameDiffGate(unittest.TestCase):
    def test_dhash_identical_vs_inverted_frames(self) -> None:
        w, h = 64, 36
        # Horizontal gradient left->right
        grad = bytearray(w * h * 3)
        inv = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                val = int(255 * x / (w - 1))
                p = (y * w + x) * 3
                grad[p] = grad[p + 1] = grad[p + 2] = val
                inv[p] = inv[p + 1] = inv[p + 2] = 255 - val
        h_grad = vda.AdaptiveVideoFrameDiffGate.compute_dhash64(grad, w, h)
        h_inv = vda.AdaptiveVideoFrameDiffGate.compute_dhash64(inv, w, h)
        self.assertEqual(vda.AdaptiveVideoFrameDiffGate.hamming_distance(h_grad, h_grad), 0)
        self.assertGreaterEqual(vda.AdaptiveVideoFrameDiffGate.hamming_distance(h_grad, h_inv), 56)

    def test_static_skip_and_heartbeat_keyframe(self) -> None:
        gate = vda.AdaptiveVideoFrameDiffGate(max_skip_interval=5, tokens_per_frame=256)
        frame = bytes([40, 45, 55]) * (64 * 36)
        d0 = gate.evaluate(frame, 64, 36)
        self.assertTrue(d0.should_encode)
        self.assertEqual(d0.reason, "initial_keyframe")
        for _ in range(5):
            d = gate.evaluate(frame, 64, 36)
            self.assertFalse(d.should_encode)
            self.assertEqual(d.vision_tokens_cost, 0)
        # 6th static frame hits max_skip_interval heartbeat
        d_hb = gate.evaluate(frame, 64, 36)
        self.assertTrue(d_hb.should_encode)
        self.assertEqual(d_hb.reason, "heartbeat_keyframe")

    def test_coding_screenshare_benchmark_70_to_90_pct_savings(self) -> None:
        gate = vda.AdaptiveVideoFrameDiffGate(max_skip_interval=20, tokens_per_frame=256)
        report = gate.benchmark_coding_screenshare(num_frames=120)
        self.assertGreaterEqual(report["vision_token_savings_pct"], 70.0)
        self.assertLessEqual(report["vision_token_savings_pct"], 92.0)
        self.assertEqual(report["major_event_recall_pct"], 100.0)
        self.assertLess(report["avg_gate_latency_ms"], 5.0)


class Test185DualResScreenCropper(unittest.TestCase):
    def test_exact_1440p_token_reduction_math(self) -> None:
        cropper = vda.DualResScreenCropper(
            global_max_dim=256,
            crop_max_dim=768,
            patch_size=14,
            spatial_merge=2,
            preserve_aspect=True,
        )
        m = cropper.calculate_token_savings(2560, 1440)
        self.assertEqual(m["source_resolution"], "2560x1440")
        self.assertEqual(m["global_overview_resolution"], "256x144")
        self.assertEqual(m["active_crop_resolution"], "768x432")
        # ceil(2560/14)=183, ceil(1440/14)=103 -> 18849 raw patches
        self.assertEqual(m["full_res_raw_patches"], 183 * 103)
        # Global 256x144 -> 19*11=209; Crop 768x432 -> 55*31=1705 -> 1914 total
        self.assertEqual(m["dual_res_raw_patches"], 209 + 1705)
        self.assertGreater(m["vision_token_reduction_pct"], 85.0)
        self.assertGreater(m["compression_factor"], 8.0)

    def test_square_256_and_768_mode_vs_1440p(self) -> None:
        cropper = vda.DualResScreenCropper(
            global_max_dim=256,
            crop_max_dim=768,
            patch_size=16,
            spatial_merge=1,
            preserve_aspect=False,
        )
        m = cropper.calculate_token_savings(2560, 1440)
        # 2560/16 * 1440/16 = 160 * 90 = 14400
        # 256/16^2 + 768/16^2 = 256 + 2304 = 2560 -> 82.22% reduction
        self.assertEqual(m["full_res_vision_tokens"], 14400)
        self.assertEqual(m["dual_res_vision_tokens"], 2560)
        self.assertAlmostEqual(m["vision_token_reduction_pct"], 82.22, places=2)

    def test_actual_image_crop_and_resize_buffers(self) -> None:
        w, h = 640, 360
        buf = bytearray(w * h * 3)
        # Mark bottom-right quadrant bright green so crop preserves it
        for y in range(180, 360):
            row = y * w * 3
            for x in range(320, 640):
                p = row + x * 3
                buf[p + 1] = 220

        cropper = vda.DualResScreenCropper(
            global_max_dim=256, crop_max_dim=768, patch_size=14, spatial_merge=2
        )
        res = cropper.crop_and_resize(
            buf, w, h, channels=3, focus_box=(320, 180, 640, 360)
        )
        self.assertEqual(res.global_size, (256, 144))
        self.assertEqual(res.crop_size, (768, 432))
        self.assertEqual(len(res.global_frame), 256 * 144 * 3)
        self.assertEqual(len(res.active_crop_frame), 768 * 432 * 3)
        # Every pixel in active_crop_frame should be green (0, 220, 0)
        self.assertEqual(res.active_crop_frame[:3], bytes([0, 220, 0]))
        self.assertEqual(res.active_crop_frame[-3:], bytes([0, 220, 0]))


class Test186TensorRtEncoderPlanner5090(unittest.TestCase):
    def test_fp8_and_int8_trtexec_commands_for_sm120(self) -> None:
        planner = vda.TensorRtEncoderPlanner5090()
        siglip_fp8 = planner.build_plan("siglip2_dualres_256_768", precision="fp8")
        whisper_int8 = planner.build_plan("whisper_medium_encoder_1s", precision="int8")

        self.assertEqual(siglip_fp8.target_sm, "sm_120")
        self.assertIn("trtexec", siglip_fp8.trtexec_cmd)
        self.assertIn("--fp8", siglip_fp8.trtexec_cmd)
        self.assertIn("--stronglyTyped", siglip_fp8.trtexec_cmd)
        self.assertIn("sm_120.plan", siglip_fp8.engine_path)
        self.assertGreater(siglip_fp8.speedup_vs_fp16, 1.1)

        self.assertIn("--int8", whisper_int8.trtexec_cmd)
        self.assertIn("--calib=", whisper_int8.trtexec_cmd)
        self.assertLess(whisper_int8.predicted_latency_ms, 3.0)

    def test_full_duplex_stack_fits_rtx5090_32gb(self) -> None:
        planner = vda.TensorRtEncoderPlanner5090()
        stack = planner.plan_duplex_stack(
            vision_precision="fp8",
            audio_precision="fp8",
            backbone_vram_gb=12.0,
            vocoder_vram_gb=1.4,
        )
        self.assertTrue(stack["fits_rtx5090"])
        self.assertLess(stack["sidecar_vram_gb"], 2.0)
        self.assertGreater(stack["vram_headroom_gb"], 15.0)
        self.assertLess(stack["combined_1s_encode_ms"], 5.0)


class Test187PredictiveBackchannelCache(unittest.TestCase):
    def test_required_phrases_pre_rendered_and_served_under_0_5ms(self) -> None:
        cache = vda.PredictiveBackchannelCache(sample_rate=24000)
        for phrase in ("mm-hmm", "got it", "checking...", "one moment..."):
            clip, serve_ms = cache.get(phrase)
            self.assertIsNotNone(clip)
            assert clip is not None
            self.assertEqual(clip.phrase, phrase)
            self.assertGreater(len(clip.pcm16_bytes), 4000)
            self.assertGreater(len(clip.frames_20ms), 10)
            self.assertLess(serve_ms, 0.5)

        # Stress lookup latency over 500 calls
        for _ in range(500):
            clip, serve_ms = cache.select_for_delegate("delegate_heavy")
            self.assertIn(clip.phrase, ("one moment...", "checking..."))
            self.assertLess(serve_ms, 0.5)

        st = cache.stats()
        self.assertTrue(st["meets_sub_0_5ms"])
        self.assertLess(st["serve_p99_ms"], 0.1)

    def test_anti_repetition_rotation(self) -> None:
        cache = vda.PredictiveBackchannelCache()
        c1, _ = cache.select_for_delegate("delegate_fast", avoid_repeat=True)
        c2, _ = cache.select_for_delegate("delegate_fast", avoid_repeat=True)
        self.assertNotEqual(c1.key, c2.key)


class Test188StreamingMilestoneCallbackEmitter(unittest.TestCase):
    def test_emits_xml_rate_limits_dedups_and_invokes_callbacks(self) -> None:
        received: List[vda.DelegateMilestone] = []
        emitter = vda.StreamingMilestoneCallbackEmitter(min_interval_ms=1000.0, max_words=10)
        emitter.register_callback(received.append)

        m1 = emitter.emit_event("vdel_1", "triage_selected", target="fusen-max", now_ms=100.0)
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertIn('<delegate_progress id="vdel_1" stage="triage_selected" seq="1"', m1.xml)

        # Within 1000 ms low-priority event -> suppressed
        m2 = emitter.emit_event("vdel_1", "file_search", detail="src/lib.rs", now_ms=500.0)
        self.assertIsNone(m2)

        # High-priority event bypasses rate limiter immediately
        m3 = emitter.emit_event("vdel_1", "test_failed", now_ms=650.0)
        self.assertIsNotNone(m3)
        assert m3 is not None
        self.assertEqual(m3.seq, 2)
        self.assertEqual(m3.priority, "high")

        # Exact consecutive duplicate is suppressed even after interval
        m4 = emitter.emit_event("vdel_1", "test_failed", now_ms=3000.0)
        self.assertIsNone(m4)

        # Sanitization strips URLs/code/long paths and enforces word budget
        m5 = emitter.emit_event(
            "vdel_1",
            "code_edit",
            override_text="Updating /home/cklaus/projects/axon/crates/axon-audio-mel/src/lib.rs https://example.com `foo()` with clean SIMD loops and extra words here",
            now_ms=4500.0,
        )
        self.assertIsNotNone(m5)
        assert m5 is not None
        self.assertNotIn("https://", m5.spoken_text)
        self.assertNotIn("`", m5.spoken_text)
        self.assertIn("lib.rs", m5.spoken_text)
        self.assertLessEqual(len(m5.spoken_text.split()), 10)
        self.assertEqual(len(received), 3)

    def test_cancelled_delegate_suppresses_all_future_events(self) -> None:
        emitter = vda.StreamingMilestoneCallbackEmitter(min_interval_ms=0.0)
        self.assertIsNotNone(emitter.emit_event("vdel_c", "build_running", detail="mel", now_ms=0.0))
        emitter.cancel_delegate("vdel_c")
        self.assertIsNone(emitter.emit_event("vdel_c", "completed", detail="mel", now_ms=500.0))
        self.assertEqual(emitter.stats()["cancelled_delegates"], 1)


class Test190SharedMultimodalRingCache(unittest.TestCase):
    def test_cross_session_dedup_and_modality_isolation(self) -> None:
        ring = vda.SharedMultimodalRingCache(max_entries=16, max_bytes=1024 * 1024)
        payload = b"COMPILER_ERROR_DIALOG_BYTES" * 128

        e1, hit1 = ring.get_or_compute(
            "vision",
            payload,
            lambda: (b"vis_embed_1", 256, 2.8),
            session_id="sess_a",
            metadata_tag="256x144",
        )
        self.assertFalse(hit1)
        self.assertEqual(e1.embedding_payload, b"vis_embed_1")

        # Same payload in a different session -> cross-session cache hit!
        e2, hit2 = ring.get_or_compute(
            "vision",
            payload,
            lambda: (b"should_not_run", 256, 2.8),
            session_id="sess_b",
            metadata_tag="256x144",
        )
        self.assertTrue(hit2)
        self.assertEqual(e2.digest, e1.digest)
        self.assertEqual(e2.embedding_payload, b"vis_embed_1")

        # Same raw bytes under "audio" modality must NOT collide with "vision"
        e3 = ring.get("audio", payload, session_id="sess_b", metadata_tag="256x144")
        self.assertIsNone(e3)

        st = ring.stats()
        self.assertEqual(st["hits"], 1)
        self.assertEqual(st["cross_session_hits"], 1)
        self.assertEqual(st["saved_tokens"], 256)
        self.assertAlmostEqual(st["saved_encode_ms"], 2.8, places=2)

    def test_lru_ring_eviction_and_thread_safety(self) -> None:
        ring = vda.SharedMultimodalRingCache(max_entries=3, max_bytes=1024)
        for i in range(5):
            ring.put("vision", f"frame_{i}".encode(), b"x" * 100, session_id="s1")
        st = ring.stats()
        self.assertEqual(st["entries"], 3)
        self.assertEqual(st["evictions"], 2)
        self.assertIsNone(ring.get("vision", b"frame_0"))
        self.assertIsNotNone(ring.get("vision", b"frame_4"))

        # Concurrent readers/writers across 4 threads
        errors: List[Exception] = []

        def _worker(tid: int) -> None:
            try:
                for k in range(50):
                    raw = f"shared_{k % 6}".encode()
                    ring.get_or_compute(
                        "audio",
                        raw,
                        lambda: (b"a" * 32, 50, 0.8),
                        session_id=f"t{tid}",
                    )
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


class TestFullBenchmarkSmoke(unittest.TestCase):
    def test_run_full_benchmark_passes_all_slas(self) -> None:
        rep = vda.run_full_benchmark()
        self.assertTrue(rep["#181_opus_packetizer"]["within_250ms_budget"])
        self.assertTrue(rep["#183_s3_vocoder"]["meets_80ms_ttfa"])
        self.assertGreaterEqual(rep["#184_video_diff_gate"]["vision_token_savings_pct"], 70.0)
        self.assertGreater(rep["#185_dual_res_cropper_1440p"]["vision_token_reduction_pct"], 80.0)
        self.assertTrue(rep["#186_trt_5090_planner"]["fits_rtx5090"])
        self.assertTrue(rep["#187_backchannel_cache"]["meets_sub_0_5ms"])
        self.assertGreaterEqual(rep["#188_milestone_emitter"]["emitted"], 3)
        self.assertEqual(rep["#190_multimodal_ring_cache"]["cross_session_hits"], 4)


if __name__ == "__main__":
    unittest.main()
