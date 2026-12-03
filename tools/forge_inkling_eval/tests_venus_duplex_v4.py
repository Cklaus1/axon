#!/usr/bin/env python3
"""
Unit tests for venus_duplex_v4.py (Wave 4 Pillar 8, #371-#380).

Run:
    python3 -m unittest -v tools/forge_inkling_eval/tests_venus_duplex_v4.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import venus_duplex_v4 as v  # noqa: E402


class Test371ShmAudioMelRingBuffer(unittest.TestCase):
    def test_roundtrip_and_partial_tail(self) -> None:
        ring = v.ShmAudioMelRingBuffer(capacity_frames=8)
        pcm = v.synth_pcm(300, 50)                       # 2.5 frames
        self.assertEqual(ring.write_pcm(pcm), 2)
        self.assertEqual(ring.write_pcm(v.synth_pcm(300, 10)), 1)   # tail completes frame 3
        self.assertEqual(len(ring), 3)
        self.assertEqual(ring.read_frame(), pcm[:v.FRAME_BYTES])

    def test_overrun_and_underrun_counters(self) -> None:
        ring = v.ShmAudioMelRingBuffer(capacity_frames=2)
        f = v.synth_pcm(200)
        self.assertTrue(ring.write_frame(f))
        self.assertTrue(ring.write_frame(f))
        self.assertFalse(ring.write_frame(f))
        self.assertEqual(ring.overruns, 1)
        ring.read_frame()
        ring.read_frame()
        self.assertIsNone(ring.read_frame())
        self.assertEqual(ring.underruns, 1)

    def test_wraparound_preserves_order(self) -> None:
        ring = v.ShmAudioMelRingBuffer(capacity_frames=3)
        frames = [v.synth_pcm(100 + 50 * i) for i in range(7)]
        out = []
        for f in frames:
            ring.write_frame(f)
            out.append(ring.read_frame())
        self.assertEqual(out, frames)

    def test_mel_shape_budget_and_energy(self) -> None:
        ring = v.ShmAudioMelRingBuffer(capacity_frames=4)
        ring.write_frame(v.synth_pcm(500))
        mel = ring.read_mel()
        self.assertEqual(len(mel), v.N_MELS)
        silent = ring.pcm_to_mel(b"\x00" * v.FRAME_BYTES)
        self.assertGreater(max(mel), max(silent))
        self.assertLess(ring.stats()["mel_p95_ms"], v.MEL_FRAME_BUDGET_MS)
        self.assertTrue(ring.stats()["meets_budget"])

    def test_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            v.ShmAudioMelRingBuffer(capacity_frames=1)
        with self.assertRaises(ValueError):
            v.ShmAudioMelRingBuffer().write_frame(b"x")


class Test372SpeculativePartialIntentPrewarmer(unittest.TestCase):
    def test_fires_once_before_eou(self) -> None:
        calls: list[tuple[str, str]] = []
        pre = v.SpeculativePartialIntentPrewarmer(
            repo_lookup=lambda t: calls.append(("repo", t)),
            fusen_warm=lambda i: calls.append(("warm", i)))
        self.assertFalse(pre.on_partial("fix")["fired"])
        r = pre.on_partial("fix the bug in router", 120)
        self.assertTrue(r["fired"])
        self.assertEqual(r["intent"], "edit_code")
        self.assertFalse(pre.on_partial("fix the bug in router today", 200)["fired"])
        self.assertEqual([c[0] for c in calls], ["repo", "warm"])

    def test_no_repo_lookup_for_run_tests(self) -> None:
        calls: list[str] = []
        pre = v.SpeculativePartialIntentPrewarmer(repo_lookup=calls.append, fusen_warm=calls.append)
        pre.on_partial("run tests please")
        self.assertEqual(calls, ["run_tests"])

    def test_hit_miss_and_lead_time(self) -> None:
        pre = v.SpeculativePartialIntentPrewarmer()
        pre.on_partial("run tests now", 100)
        hit = pre.on_final("run tests now", 350)
        self.assertTrue(hit["hit"])
        self.assertEqual(hit["lead_ms"], 250)
        pre.on_partial("run tests now", 0)
        miss = pre.on_final("actually explain this function", 50)
        self.assertFalse(miss["hit"])
        st = pre.stats()
        self.assertEqual((st["hits"], st["misses"], st["hit_rate"]), (1, 1, 0.5))

    def test_word_boundary_and_short_partials(self) -> None:
        pre = v.SpeculativePartialIntentPrewarmer()
        self.assertEqual(pre.classify("prefix the thing"), (None, 0.0))
        self.assertEqual(pre.classify("fix"), (None, 0.0))


class Test373StreamingTTSChunker(unittest.TestCase):
    def test_first_clause_released_early(self) -> None:
        c = v.StreamingTTSChunker()
        self.assertEqual(c.feed("Sure, I will fix"), [])      # no boundary yet
        c2 = v.StreamingTTSChunker()
        out = c2.feed("Sure, I will fix that. Then I run tests. ")
        self.assertEqual(out[0], "Sure, I will fix that.")
        self.assertEqual(out[1], "Then I run tests.")

    def test_streaming_token_by_token_and_flush(self) -> None:
        c = v.StreamingTTSChunker()
        got: list[str] = []
        for tok in "Okay. Editing the router now and then running tests".split(" "):
            got += c.feed(tok + " ")
        got += c.flush()
        self.assertEqual(got[0], "Okay.")
        self.assertEqual(" ".join(got), "Okay. Editing the router now and then running tests")

    def test_max_chars_forces_split(self) -> None:
        c = v.StreamingTTSChunker(max_chars=30)
        out = c.feed("word " * 20)
        self.assertTrue(out and all(len(x) <= 30 for x in out))

    def test_first_byte_budget_with_fake_clock(self) -> None:
        t = [0.0]
        c = v.StreamingTTSChunker(clock=lambda: t[0], synth_first_byte_ms=lambda s: 20.0)
        c.feed("Hello")
        t[0] = 0.030
        c.feed(" there. More")
        st = c.stats()
        self.assertAlmostEqual(st["first_byte_p95_ms"], 50.0, places=3)
        self.assertTrue(st["first_byte_ok"])

    def test_barge_in_cancel(self) -> None:
        c = v.StreamingTTSChunker()
        c.feed("Starting a long explanation that never")
        res = c.cancel()
        self.assertTrue(res["cancelled"])
        self.assertGreater(res["dropped_chars"], 0)
        self.assertTrue(res["within_budget"])
        self.assertLess(res["cancel_ms"], v.BARGE_IN_CANCEL_BUDGET_MS)
        self.assertEqual(c.feed("anything. else."), [])
        c.new_turn()
        self.assertFalse(c.cancelled)
        self.assertTrue(c.stats()["cancel_ok"])


class Test374AV1DiffKeyframeSelector(unittest.TestCase):
    def _grid(self, val: int = 10, n: int = 8):
        return {(r, c): val for r in range(n) for c in range(n)}

    def test_first_frame_is_full_then_skip(self) -> None:
        s = v.AV1DiffKeyframeSelector()
        a = s.push(self._grid())
        self.assertEqual((a["kind"], len(a["tiles"])), ("full", 64))
        b = s.push(self._grid())
        self.assertEqual((b["kind"], b["tokens"]), ("skip", 0))

    def test_diff_keyframe_only_changed_tiles(self) -> None:
        s = v.AV1DiffKeyframeSelector()
        s.push(self._grid())
        f = self._grid()
        f[(2, 3)] = 200
        f[(2, 4)] = 90
        r = s.push(f)
        self.assertEqual(r["kind"], "diff")
        self.assertEqual(r["tiles"], [(2, 3), (2, 4)])
        self.assertEqual(r["tokens"], 2 * v.TOKENS_PER_TILE)

    def test_small_noise_below_threshold_ignored(self) -> None:
        s = v.AV1DiffKeyframeSelector(threshold=4.0)
        s.push(self._grid())
        f = self._grid()
        f[(0, 0)] = 12
        self.assertEqual(s.push(f)["kind"], "skip")

    def test_scene_cut_and_gop_force_full(self) -> None:
        s = v.AV1DiffKeyframeSelector(gop=3)
        s.push(self._grid())
        self.assertEqual(s.push(self._grid(200))["kind"], "full")
        s2 = v.AV1DiffKeyframeSelector(gop=2)
        s2.push(self._grid())
        kinds = []
        for i in range(4):
            g = self._grid()
            g[(0, 0)] = 50 + 30 * i
            kinds.append(s2.push(g)["kind"])
        self.assertEqual(kinds, ["diff", "diff", "full", "diff"])

    def test_token_reduction_at_least_80_percent(self) -> None:
        s = v.AV1DiffKeyframeSelector(gop=1000)
        s.push(self._grid())
        for i in range(60):
            g = self._grid()
            g[(7, i % 8)] = 20 + 40 * (i % 3)       # terminal cursor line only
            s.push(g)
        st = s.stats()
        self.assertGreaterEqual(st["token_reduction"], v.VISION_REDUCTION_TARGET)
        self.assertTrue(st["meets_target"])

    def test_out_of_grid_tile_rejected(self) -> None:
        with self.assertRaises(ValueError):
            v.AV1DiffKeyframeSelector(rows=2, cols=2).push({(5, 5): 1})


class Test375DynamicVisionTilePruner(unittest.TestCase):
    ROLES = {(0, 0): "sidebar", (0, 1): "code", (1, 0): "chrome", (1, 1): "terminal",
             (2, 0): "statusbar", (2, 1): "sidebar"}

    def test_keeps_code_and_terminal_full_res(self) -> None:
        p = v.DynamicVisionTilePruner(static_after=1)
        plan = p.plan(self.ROLES)
        self.assertEqual(plan["full"], [(0, 1), (1, 1)])
        self.assertEqual(len(plan["downsampled"]), 4)

    def test_token_math(self) -> None:
        p = v.DynamicVisionTilePruner(static_after=1, factor=2)
        plan = p.plan(self.ROLES)
        self.assertEqual(plan["baseline_tokens"], 6 * 64)
        self.assertEqual(plan["tokens"], 2 * 64 + 4 * 16)

    def test_recently_changed_chrome_stays_full_until_static(self) -> None:
        p = v.DynamicVisionTilePruner(static_after=2)
        self.assertIn((0, 0), p.plan(self.ROLES, changed=[(0, 0)])["full"])
        self.assertIn((0, 0), p.plan(self.ROLES)["full"])
        self.assertIn((0, 0), p.plan(self.ROLES)["downsampled"])

    def test_prefill_speedup_tracked(self) -> None:
        p = v.DynamicVisionTilePruner(static_after=1, attn_quadratic=1e-5)
        for _ in range(3):
            p.plan(self.ROLES)
        st = p.stats()
        self.assertGreater(st["prefill_speedup"], 1.3)
        self.assertGreater(st["token_reduction"], 0.4)
        self.assertEqual(st["frames"], 3)

    def test_factor_validation(self) -> None:
        with self.assertRaises(ValueError):
            v.DynamicVisionTilePruner(factor=0)


class Test376VoiceDiffAndUndoController(unittest.TestCase):
    def _turn(self, tid: str = "t1", **kw):
        files = kw.pop("files", [{"path": "crates/axon-core/src/kv_cache.rs", "status": "modified",
                                  "added": 3, "removed": 2}])
        return v.TurnDiffSummary(tid, files, **kw)

    def test_one_sentence_no_paths(self) -> None:
        c = v.VoiceDiffAndUndoController()
        text = c.summarize(self._turn(tests_passed=42))
        self.assertEqual(text, "Changed five lines in kv cache, 42 tests pass.")
        self.assertEqual(text.count("."), 1)
        self.assertNotIn("/", text)
        self.assertNotIn("_", text)

    def test_multi_file_and_overflow(self) -> None:
        c = v.VoiceDiffAndUndoController(max_files_spoken=2)
        files = [{"path": "a/one.py", "status": "added"}, {"path": "b/two.py", "status": "deleted"},
                 {"path": "c/three.py"}, {"path": "d/four.py"}]
        text = c.summarize({"turn_id": "x", "files": files})
        self.assertEqual(text, "Added one, deleted two and two more files.")
        self.assertEqual(c.summarize(self._turn(files=[])), "No files changed.")

    def test_failing_tests_spoken(self) -> None:
        c = v.VoiceDiffAndUndoController()
        self.assertIn("2 tests fail", c.summarize(self._turn(tests_passed=5, tests_failed=2)))

    def test_undo_that_is_atomic_single_call(self) -> None:
        calls: list[list[str]] = []
        c = v.VoiceDiffAndUndoController(undo_fn=lambda ids: calls.append(ids))
        c.record_turn(self._turn("t1"))
        c.record_turn(self._turn("t2"))
        res = c.handle_utterance("Undo that!")
        self.assertTrue(res["ok"])
        self.assertEqual(calls, [["t2"]])
        self.assertEqual(c.depth, 1)
        self.assertEqual(res["spoken"], "Undid one change.")

    def test_undo_last_two_newest_first(self) -> None:
        calls: list[list[str]] = []
        c = v.VoiceDiffAndUndoController(undo_fn=lambda ids: calls.append(ids))
        for t in ("t1", "t2", "t3"):
            c.record_turn(self._turn(t))
        res = c.handle_utterance("undo the last two changes")
        self.assertEqual(calls, [["t3", "t2"]])
        self.assertEqual(res["undone"], ["t3", "t2"])
        self.assertEqual(c.depth, 1)

    def test_failed_undo_leaves_stack_untouched(self) -> None:
        def boom(ids):
            raise RuntimeError("disk busy")
        c = v.VoiceDiffAndUndoController(undo_fn=boom)
        c.record_turn(self._turn("t1"))
        res = c.handle_utterance("undo that")
        self.assertFalse(res["ok"])
        self.assertEqual(c.depth, 1)
        c2 = v.VoiceDiffAndUndoController(undo_fn=lambda ids: False)
        c2.record_turn(self._turn("t1"))
        self.assertEqual(c2.handle_utterance("revert")["reason"], "undo_rejected")
        self.assertEqual(c2.depth, 1)

    def test_undo_everything_needs_confirmation(self) -> None:
        c = v.VoiceDiffAndUndoController()
        c.record_turn(self._turn("t1"))
        c.record_turn(self._turn("t2"))
        self.assertEqual(c.handle_utterance("undo everything")["reason"], "needs_confirmation")
        self.assertEqual(c.depth, 2)
        self.assertTrue(c.handle_utterance("undo everything", confirm=True)["ok"])
        self.assertEqual(c.depth, 0)

    def test_nothing_to_undo_and_non_undo(self) -> None:
        c = v.VoiceDiffAndUndoController()
        self.assertEqual(c.handle_utterance("undo that")["reason"], "nothing_to_undo")
        self.assertEqual(c.handle_utterance("run the tests"), {"handled": False})
        self.assertEqual(c.handle_utterance("undo the colour scheme"), {"handled": False})
        self.assertEqual(c.parse_undo("never mind"), {"action": "undo", "count": 1})


class Test377DuplexWaterfallTelemetry(unittest.TestCase):
    HOPS = {"vad": 10, "asr": 60, "llm": 90, "tool": 20, "tts": 40}

    def test_record_and_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "w.jsonl"
            t = v.DuplexWaterfallTelemetry(path, clock=lambda: 123.0)
            row = t.record("t1", self.HOPS)
            t.record("t2", {"llm": 5})
            self.assertEqual(row["total_ms"], 220.0)
            self.assertEqual(row["slowest_hop"], "llm")
            self.assertFalse(row["over_sla"])
            rows = v.DuplexWaterfallTelemetry.load(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["hops_ms"]["asr"], 0.0)
            self.assertEqual(list(rows[0]["hops_ms"]), list(v.HOPS))

    def test_unknown_hop_rejected(self) -> None:
        with self.assertRaises(ValueError):
            v.DuplexWaterfallTelemetry().record("t", {"gpu": 1})

    def test_canary_ok_breach_and_insufficient(self) -> None:
        t = v.DuplexWaterfallTelemetry(min_samples=5)
        for i in range(3):
            t.record(f"t{i}", self.HOPS)
        self.assertEqual(t.canary()["status"], "insufficient_samples")
        for i in range(3, 20):
            t.record(f"t{i}", self.HOPS)
        c = t.canary()
        self.assertEqual(c["status"], "ok")
        self.assertLess(c["p95_ms"], v.DUPLEX_P95_SLA_MS)
        self.assertEqual(c["bottleneck_hop"], "llm")
        slow = {**self.HOPS, "llm": 400}
        for i in range(5):
            t.record(f"s{i}", slow)
        self.assertEqual(t.canary()["status"], "breach")
        self.assertTrue(t.rows[-1]["over_sla"])


class Test378EchoCancelVADJitterBuffer(unittest.TestCase):
    def test_in_order_release_and_reorder(self) -> None:
        jb = v.EchoCancelVADJitterBuffer()
        f = [bytes([i]) * 4 for i in range(3)]
        jb.push(0, f[0], 0.0)
        jb.push(2, f[2], 41.0)
        jb.push(1, f[1], 42.0)
        got = [jb.pop(100.0) for _ in range(3)]
        self.assertEqual([g["frame"] for g in got], f)
        self.assertIsNone(jb.pop(100.0))

    def test_hold_never_exceeds_10ms_even_with_wild_jitter(self) -> None:
        jb = v.EchoCancelVADJitterBuffer(max_hold_ms=50.0)
        t = 0.0
        for i in range(40):
            t += 20.0 + (45.0 if i % 2 else -15.0)
            jb.push(i, b"\x00\x00", t)
        self.assertLessEqual(jb.hold_ms, v.JITTER_MAX_MS)
        self.assertTrue(jb.stats()["hold_ok"])

    def test_lost_frame_declared_after_hold_and_late_dropped(self) -> None:
        jb = v.EchoCancelVADJitterBuffer()
        jb.push(0, b"a\x00", 0.0)
        jb.push(2, b"c\x00", 20.0)
        self.assertEqual(jb.pop(30.0)["seq"], 0)
        lost = jb.pop(30.0)
        self.assertTrue(lost["lost"] and lost["seq"] == 1)
        self.assertEqual(jb.pop(30.0)["seq"], 2)
        jb.push(1, b"b\x00", 31.0)
        self.assertEqual((jb.lost, jb.late), (1, 1))

    def test_echo_of_playback_suppressed_no_self_barge_in(self) -> None:
        jb = v.EchoCancelVADJitterBuffer()
        tts = v.synth_pcm(440, amp=0.4)
        jb.play(tts, 0.0)
        echo = v.synth_pcm(440, amp=0.15)               # attenuated room echo
        r = jb.vad(echo, 40.0, tts_playing=True)
        self.assertTrue(r["echo"] and not r["speech"] and not r["barge_in"])
        self.assertEqual(jb.stats()["echo_suppressed"], 1)

    def test_real_double_talk_passes_gate(self) -> None:
        jb = v.EchoCancelVADJitterBuffer()
        jb.play(v.synth_pcm(440), 0.0)
        user = v.synth_pcm(1700, amp=0.5, phase=1.3)
        r = jb.vad(user, 40.0, tts_playing=True)
        self.assertTrue(r["speech"] and r["barge_in"] and not r["echo"])

    def test_silence_and_old_reference_not_echo(self) -> None:
        jb = v.EchoCancelVADJitterBuffer(echo_tail_ms=100.0)
        tone = v.synth_pcm(440)
        jb.play(tone, 0.0)
        self.assertFalse(jb.vad(b"\x00" * v.FRAME_BYTES, 20.0)["speech"])
        self.assertFalse(jb.vad(tone, 1000.0)["echo"])     # beyond tail
        self.assertTrue(jb.vad(tone, 1000.0, tts_playing=False)["speech"])


class Test379MultimodalSlidingKVWindow(unittest.TestCase):
    def test_ttl_evicts_vision_keeps_text(self) -> None:
        kv = v.MultimodalSlidingKVWindow(budget_tokens=10_000, vision_ttl_ms=1000, clock=lambda: 0.0)
        kv.add_text(500, label="system")
        kv.add_vision("f1", 800, ts_ms=0)
        evicted = kv.add_vision("f2", 800, ts_ms=2000)
        self.assertEqual(evicted, ["f1"])
        self.assertEqual(kv.frames(), ["f2"])
        self.assertEqual(kv.stats()["pinned_text_tokens"], 500)
        self.assertEqual(kv.stats()["evicted_vision_tokens"], 800)

    def test_budget_pressure_evicts_oldest_vision_first(self) -> None:
        kv = v.MultimodalSlidingKVWindow(budget_tokens=1000, vision_ttl_ms=10_000, clock=lambda: 0.0)
        kv.add_text(400)
        for i in range(4):
            kv.add_vision(f"f{i}", 300, ts_ms=i)
        self.assertEqual(kv.frames(), ["f2", "f3"])
        self.assertLessEqual(kv.used(), 1000)

    def test_pinned_text_never_evicted_even_over_budget(self) -> None:
        kv = v.MultimodalSlidingKVWindow(budget_tokens=500, clock=lambda: 0.0)
        kv.add_text(800)
        kv.add_vision("f", 100, ts_ms=0)
        st = kv.stats()
        self.assertEqual(st["vision_frames"], 0)
        self.assertEqual(st["text_tokens"], 800)
        self.assertTrue(st["over_budget"])

    def test_unpinned_text_evicted_after_vision(self) -> None:
        kv = v.MultimodalSlidingKVWindow(budget_tokens=1000, clock=lambda: 0.0)
        kv.add_text(300, pinned=False, label="scratch")
        kv.add_text(300, pinned=True)
        kv.add_vision("f", 300, ts_ms=0)
        ev = kv.add_text(500, pinned=True)   # 1400 > 1000: drop f (1100), then scratch (800)
        self.assertEqual(ev, ["f", "scratch"])
        self.assertEqual(kv.stats()["evicted_text_tokens"], 300)

    def test_negative_tokens_rejected(self) -> None:
        with self.assertRaises(ValueError):
            v.MultimodalSlidingKVWindow().add_text(-1)


class Test380OfflineLocalVoiceFallback(unittest.TestCase):
    def _remote(self, log):
        return {"asr": lambda a: log.append("asr") or "remote text",
                "llm": lambda t: log.append("llm") or "remote reply",
                "tts": lambda t: log.append("tts") or b"remote"}

    def test_online_uses_remote_stack(self) -> None:
        log: list[str] = []
        fb = v.OfflineLocalVoiceFallback(remote=self._remote(log))
        r = fb.run_turn("hi")
        self.assertEqual((r["mode"], r["reply"], r["audio"]), ("online", "remote reply", b"remote"))
        self.assertEqual(log, ["asr", "llm", "tts"])

    def test_offline_switches_to_100pct_local(self) -> None:
        log: list[str] = []
        fb = v.OfflineLocalVoiceFallback(probe=lambda: False, remote=self._remote(log))
        r = fb.run_turn(b"Run The Tests")
        self.assertEqual(r["mode"], "local")
        self.assertEqual(r["reason"], "offline")
        self.assertEqual(r["stack"]["llm"], "fusen-local")
        self.assertEqual(r["reply"], "local: run the tests")
        self.assertEqual(log, [])                                   # no remote call at all

    def test_probe_exception_counts_as_offline(self) -> None:
        def boom():
            raise OSError("no route")
        self.assertEqual(v.OfflineLocalVoiceFallback(probe=boom).evaluate()["reason"], "offline")

    def test_budget_cap_forces_local_until_reset(self) -> None:
        fb = v.OfflineLocalVoiceFallback(budget_cap_usd=1.0, recover_after=1)
        fb.add_spend(1.5)
        self.assertEqual(fb.evaluate()["reason"], "budget_capped")
        self.assertEqual(fb.evaluate()["mode"], "local")
        fb.reset_budget()
        self.assertEqual(fb.evaluate()["mode"], "online")

    def test_hysteresis_prevents_flapping(self) -> None:
        up = [False]
        fb = v.OfflineLocalVoiceFallback(probe=lambda: up[0], recover_after=3)
        fb.evaluate()
        up[0] = True
        modes = [fb.evaluate()["mode"] for _ in range(3)]
        self.assertEqual(modes, ["local", "local", "online"])
        self.assertEqual(fb.switches, 2)
        up[0] = False
        self.assertEqual(fb.evaluate()["mode"], "local")


class TestCLIAndSelfTest(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = v.main(argv)
        return rc, buf.getvalue()

    def test_self_test_all_items_pass(self) -> None:
        rc, out = self._run(["--self-test"])
        data = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(sorted(data["checks"]), [str(i) for i in range(371, 381)])
        self.assertTrue(all(data["checks"].values()))

    def test_summary_json(self) -> None:
        rc, out = self._run(["--summary"])
        data = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual((data["wave"], data["pillar"], data["items"]), (4, 8, "371-380"))
        self.assertTrue(data["self_test_ok"])
        self.assertEqual(len(data["components"]), 10)
        self.assertEqual(data["targets"]["duplex_p95_ms"], 250.0)

    def test_no_args_prints_help(self) -> None:
        rc, out = self._run([])
        self.assertEqual(rc, 0)
        self.assertIn("--self-test", out)


if __name__ == "__main__":
    unittest.main()
