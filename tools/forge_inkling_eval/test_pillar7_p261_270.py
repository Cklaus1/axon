"""Tests for Pillar 7 #261-#270 (venus_multimodal_stack_p261_270)."""
import json
import os
import subprocess
import sys
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import venus_multimodal_stack_p261_270 as m  # noqa: E402

MOD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venus_multimodal_stack_p261_270.py")
FRAME = m.FRAME_BYTES_S16LE


def tone(freq, ms=20, amp=0.4, harmonics=(1.0,)):
    return m._tone(freq, ms, amp, harmonics)


class T261Deployment(unittest.TestCase):
    def test_default_spec_valid(self):
        s = m.GcpVenusFp8DeploymentSpec()
        self.assertEqual(s.validate(), [])
        self.assertTrue(s.is_deployable())
        units = s.render_all()
        self.assertEqual(len(units), 3)
        self.assertIn("venus-omni-fp8.service", units)
        self.assertEqual(json.loads(s.to_json())["kind"], s.to_manifest()["kind"])

    def test_port_conflict_blocks(self):
        s = m.GcpVenusFp8DeploymentSpec(inference_port=18497)
        self.assertFalse(s.is_deployable())
        self.assertTrue(s.conflicts())
        self.assertTrue(s.validate())
        self.assertIn("18497", s.conflicts()[0].describe())

    def test_extra_occupied_port(self):
        s = m.GcpVenusFp8DeploymentSpec(extra_occupied_ports={18500: "other"})
        self.assertFalse(s.is_deployable())


class T262VoiceClient(unittest.TestCase):
    def test_packetize_and_fsm(self):
        c = m.FusenVoiceClient(codec="opus")
        self.assertEqual(c.state, "idle")
        c.open()
        frames = c.send_pcm(b"\x00\x00" * m.FRAME_SAMPLES * 3, end_of_turn=True)
        self.assertEqual(len(frames), 3)
        self.assertEqual([f.seq for f in frames], [0, 1, 2])
        self.assertEqual([f.pts_ms for f in frames], [0, 20, 40])
        self.assertTrue(all(f.pcm_bytes == FRAME for f in frames))
        self.assertEqual(c.summary()["stats"]["frames_tx"], 3)
        c.close()
        self.assertEqual(c.state, "closed")

    def test_pcm_roundtrip_lossless(self):
        c = m.FusenVoiceClient(codec="pcm_s16le")
        c.open()
        pcm = tone(440, 60)
        self.assertEqual(c.pcm_round_trip(pcm), pcm)

    def test_delegate_diff_render(self):
        c = m.FusenVoiceClient()
        c.open()
        c.feed_delegate({"add": "hello wrld"})
        self.assertEqual(c.feed_delegate({"remove": "wrld", "add": "world"}), "hello world")
        c.feed_delegate({"type": "final", "text": "hello world"})
        self.assertEqual(c.renderer.transcript(), "hello world")

    def test_closed_client_cannot_receive(self):
        with self.assertRaises(RuntimeError):
            m.FusenVoiceClient().feed_delegate({"add": "x"})


class T263ScreenCropper(unittest.TestCase):
    OUT = "   Compiling x\nerror[E0308]: mismatched types\n --> src/main.rs:12:5\n  |\n"

    def make(self, **kw):
        win = m.ActiveWindow("term", "kitty", m.ScreenRegion(0, 0, 1280, 720), 1, True)
        return m.ScreenWatchErrorCropper(capture=lambda r: b"PNG", active_window_provider=lambda: win, **kw)

    def test_plan_768(self):
        plan = self.make().plan(self.OUT)
        self.assertGreaterEqual(plan["error_count"], 1)
        self.assertEqual(plan["crop_count"], len(plan["crops"]))
        for c in plan["crops"]:
            self.assertLessEqual(max(c["model_region"]["width"], c["model_region"]["height"]), 768)
            self.assertTrue(c["within_max_edge"])
        self.assertEqual(plan["errors"][0]["code"], "E0308")
        self.assertTrue(any(e["file"] == "src/main.rs" and e["line"] == 12 for e in plan["errors"]))

    def test_payloads_per_provider(self):
        cr = self.make()
        self.assertEqual(cr.build_vision_payload(self.OUT, provider="anthropic")["provider"], "anthropic")
        self.assertEqual(cr.build_vision_payload(self.OUT, provider="openai")["provider"], "openai")

    def test_region_math_and_fallback(self):
        r = m.ScreenRegion(3800, 2100, 500, 500).clamp_to(3840, 2160)
        self.assertLessEqual(r.x + r.width, 3840)
        self.assertLessEqual(r.y + r.height, 2160)
        s = m.ScreenRegion(0, 0, 3000, 1500).scaled_to_max_edge(768)
        self.assertLessEqual(max(s.width, s.height), 768)
        self.assertIn("error[E0308]", m.ScreenWatchErrorCropper.text_fallback(self.OUT))


class T264Media(unittest.TestCase):
    def pipe(self, hw):
        if hw:
            p = m.HardwareProbe(True, "6", True, True, True, ["h264_cuvid"], ["h264_nvenc", "av1_nvenc"],
                                "RTX", True, "1", 0.0, [])
        else:
            p = m.HardwareProbe(True, "6", False, False, False, [], [], None, False, None, 0.0, [])
        return m.NvencNvdecMediaPipeline(probe=p, runner=lambda a: (0, "", ""))

    def test_hw_commands(self):
        p = self.pipe(True)
        enc = p.encode_command("a.mp4", "b.mkv", codec="av1")
        self.assertIn("av1_nvenc", enc.argv)
        self.assertTrue(enc.hwaccel)
        self.assertIn("h264_cuvid", p.decode_command("a.mp4").argv)

    def test_software_fallback(self):
        p = self.pipe(False)
        argv = p.encode_command("a", "b").argv
        self.assertIn("libx264", argv)
        self.assertNotIn("h264_nvenc", argv)
        self.assertIsInstance(p.plan("a", "b"), dict)

    def test_parse_stats(self):
        self.assertIn("used_hwaccel", m.NvencNvdecMediaPipeline.parse_nvdec_stats("frame=10 fps=30"))


class T265BargeIn(unittest.TestCase):
    def test_backchannel_vs_interrupt(self):
        c = m.SemanticBargeInClassifier()
        for u in ("uh-huh", "yeah", "okay", "mm-hmm"):
            d = c.classify(u)
            self.assertEqual(d.label, "backchannel", u)
            self.assertFalse(d.should_yield)
        for u in ("stop", "wait a second", "use Rust instead", "cancel"):
            d = c.classify(u)
            self.assertEqual(d.label, "interrupt", u)
            self.assertTrue(d.should_yield)
        self.assertEqual(c.classify("").label, "none")

    def test_latency_budget_and_eval(self):
        c = m.SemanticBargeInClassifier()
        pcm = tone(300, 20, 0.5)
        self.assertLess(c.classify("stop", pcm=pcm).latency_ms, 4.0)
        r = c.evaluate([("yeah", "backchannel"), ("stop", "interrupt"), ("use rust instead", "interrupt")])
        self.assertEqual(r["accuracy"], 1.0)
        self.assertTrue(r["within_budget"])

    def test_tiebreaker_and_low_energy(self):
        c = m.SemanticBargeInClassifier(tiebreaker=lambda t, ctx: "interrupt")
        d = c.classify("banana")
        self.assertTrue(d.used_tiebreaker)
        self.assertEqual(d.label, "interrupt")
        quiet = b"\x01\x00" * 320
        self.assertNotEqual(m.SemanticBargeInClassifier().classify("stop", pcm=quiet).label, "backchannel")


class T266Whisper(unittest.TestCase):
    def _post(self, srv, body, ctype):
        req = urllib.request.Request(srv.base_url + "/v1/audio/transcriptions", data=body,
                                     headers={"Content-Type": ctype}, method="POST")
        return urllib.request.urlopen(req, timeout=5)

    def test_http_ephemeral_port(self):
        mp = m.WhisperTurboSidecarServer.build_multipart
        with m.WhisperTurboSidecarServer(port=0, backend=m.MockWhisperBackend("hello fusen")) as srv:
            self.assertNotEqual(srv.port, 0)
            with urllib.request.urlopen(srv.base_url + "/healthz", timeout=5) as r:
                h = json.loads(r.read())
            self.assertEqual(h["status"], "ok")
            self.assertTrue(h["within_vram_budget"])
            with self._post(srv, *mp(tone(300, 100))) as r:
                self.assertEqual(json.loads(r.read())["text"], "hello fusen")
            with self._post(srv, *mp(tone(300, 100), fields={"model": "x", "response_format": "text"})) as r:
                self.assertEqual(r.read().decode(), "hello fusen")
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(srv.base_url + "/nope", timeout=5)
            self.assertEqual(cm.exception.code, 404)
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self._post(srv, *mp(b"x", fields={"response_format": "srt"}))
            self.assertEqual(cm.exception.code, 400)

    def test_transcribe_request_requires_file(self):
        self.assertEqual(m.WhisperTurboSidecarServer().transcribe_request({}, b"")[0], 400)


class T267ShmRing(unittest.TestCase):
    def test_write_read_unlink(self):
        ring = m.ZeroCopyShmAudioRing(capacity_frames=4)
        name = ring.name
        try:
            f1, f2 = tone(300), tone(500)
            self.assertTrue(ring.write_frame(f1))
            self.assertTrue(ring.write_frame(f2))
            self.assertEqual(len(ring), 2)
            reader = m.ZeroCopyShmAudioRing(name, create=False)       # second attachment
            self.assertEqual(reader.read_frame(), f1)
            view = reader.peek_view()
            self.assertEqual(bytes(view), f2)
            view.release()
            reader.advance()
            self.assertIsNone(reader.read_frame())
            reader.close()
            self.assertEqual(ring.write_pcm(f1 * 6), 4)           # fills, then stops
            self.assertFalse(ring.write_frame(f1))
            self.assertGreaterEqual(ring.dropped, 1)
            self.assertEqual(len(ring.read_all()), 4 * FRAME)
            with self.assertRaises(ValueError):
                ring.write_frame(b"short")
        finally:
            ring.close()
            ring.unlink()
        with self.assertRaises(FileNotFoundError):
            m.ZeroCopyShmAudioRing(name, create=False)


class T268Macros(unittest.TestCase):
    def test_routes_zero_tokens_under_15ms(self):
        r = m.VoiceMacroFastPath()
        for utt, macro in (("run tests", "run_tests"), ("Hey Fusen, git status", "git_status"),
                           ("show fusen top", "fusen_top"), ("cancel that", "cancel")):
            a = r.route(utt)
            self.assertEqual(a.macro, macro, utt)
            self.assertTrue(a.matched)
            self.assertEqual(a.llm_tokens, 0)
            self.assertLess(a.latency_ms, 15.0)
        self.assertEqual(r.route("run tests").argv[:2], ["cargo", "test"])

    def test_unmatched_and_safety(self):
        r = m.VoiceMacroFastPath()
        self.assertFalse(r.route("write me a poem about rust").matched)
        self.assertFalse(r.is_safe(["rm", "-rf", "/"]))
        self.assertFalse(r.is_safe(["git", "push", "--force"]))
        self.assertTrue(r.is_safe(["git", "status"]))
        bad = m.VoiceMacroFastPath(extra_macros=[("nuke it", "nuke", ["rm", "-rf", "x"], "bad")])
        a = bad.route("nuke it")
        self.assertFalse(a.safe)
        self.assertEqual(a.kind, "none")
        self.assertIn("run_tests", r.supported())


class T269WakeGate(unittest.TestCase):
    H = (1.0, 0.5, 0.3)

    def test_vad_wake(self):
        g = m.SpeakerDiarizationWakeGate()
        self.assertFalse(g.evaluate(b"\x00\x00" * m.FRAME_SAMPLES, "hey fusen").accepted)
        voice = tone(250, 20, 0.4, self.H)
        self.assertTrue(g.vad(voice))
        d = g.evaluate(voice, "hey fusen run tests")
        self.assertEqual(d.wake_word, "hey fusen")
        self.assertTrue(d.accepted)
        self.assertFalse(g.evaluate(voice, "random chatter").accepted)
        self.assertTrue(g.evaluate(voice, "random chatter", awake=True).accepted)
        self.assertEqual(m.SpeakerDiarizationWakeGate.strip_wake_word("Hey Fusen, run tests"), "run tests")

    def test_primary_speaker_gate(self):
        g = m.SpeakerDiarizationWakeGate()
        with self.assertRaises(ValueError):
            g.enroll([tone(250, 20, 0.4, self.H)])
        self.assertEqual(g.enroll([tone(250, 20, 0.4, self.H)] * 6), 6)
        self.assertTrue(g.enrolled)
        ok = g.evaluate(tone(250, 20, 0.3, self.H), "axon")
        self.assertTrue(ok.accepted, ok.as_dict())
        tv = g.evaluate(tone(1400, 20, 0.4), "axon")
        self.assertFalse(tv.accepted)
        self.assertIn("non-primary", tv.reason)


class T270Narrator(unittest.TestCase):
    DIFF = (
        "diff --git a/src/kv_cache.rs b/src/kv_cache.rs\n--- a/src/kv_cache.rs\n+++ b/src/kv_cache.rs\n"
        "@@ -1,3 +1,3 @@ fn evict_cold(x: u8) {\n-    old();\n+    new();\n"
        "diff --git a/lib/new_mod.py b/lib/new_mod.py\nnew file mode 100644\n--- /dev/null\n+++ b/lib/new_mod.py\n"
        "@@ -0,0 +1,2 @@\n+def foo_bar():\n+    pass\n"
        "diff --git a/old.txt b/old.txt\ndeleted file mode 100644\n--- a/old.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
    )

    def test_narrate(self):
        s = m.AstSpokenDiffNarrator().narrate(self.DIFF, tests_passed=42)
        self.assertIn("Updated one line in kv cache dot r s in evict cold", s)
        self.assertIn("Added new mod", s)
        self.assertIn("Deleted old", s)
        self.assertIn("42 tests pass", s)
        for ch in "/_`{}()":
            self.assertNotIn(ch, s)

    def test_parse_and_limits(self):
        files = m.AstSpokenDiffNarrator.parse(self.DIFF)
        self.assertEqual([f.status for f in files], ["modified", "added", "deleted"])
        self.assertIn("evict_cold", files[0].symbols)
        s = m.AstSpokenDiffNarrator(max_files=1).narrate(self.DIFF, tests_passed=3, tests_failed=1)
        self.assertIn("and two more files", s)
        self.assertIn("1 fail", s)
        self.assertEqual(m.AstSpokenDiffNarrator().narrate(""), "No changes")

    def test_helpers(self):
        n = m.AstSpokenDiffNarrator
        self.assertEqual(n.spoken_identifier("EvictCold"), "evict cold")
        self.assertEqual(n.spoken_identifier("kv_cache"), "kv cache")
        self.assertEqual(n.spoken_number(3), "three")
        self.assertNotIn("/", n.sanitize_for_tts("see src/a/b_c.rs `now`"))


class TSmoke(unittest.TestCase):
    def test_smoke_report_and_cli(self):
        rep = m.smoke_report()
        for k in range(261, 271):
            self.assertIn(str(k), rep, k)
        self.assertEqual(rep["pillar"], 7)
        proc = subprocess.run([sys.executable, MOD, "--smoke"], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["items"], "261-270")
        self.assertTrue(out["261"]["valid"])
        self.assertTrue(out["267"]["roundtrip_ok"])
        self.assertEqual(out["268"]["llm_tokens"], 0)
        self.assertTrue(out["269"]["background_rejected"])


if __name__ == "__main__":
    unittest.main()
