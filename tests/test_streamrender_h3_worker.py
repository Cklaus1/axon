import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

import axon_neural_relight_lens as lens_mod
import streamrender_h3_cerepack_worker as h3w


class TestStreamRenderH3Worker(unittest.TestCase):
    def test_cerepack_plan_synthetic_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            (md / "backbone").mkdir()
            (md / "causal_decoder").mkdir()
            (md / "tae").mkdir()
            (md / "qwen_model").mkdir()
            (md / "qwen_dcp").mkdir()
            gib = 1024 ** 3
            (md / "backbone" / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": int(61.73 * gib)}, "weight_map": {f"t{i}": "s.safetensors" for i in range(535)}}),
                encoding="utf-8",
            )
            (md / "causal_decoder" / "causal_vit24_step6000.safetensors").write_bytes(b"x" * 1024)
            (md / "tae" / "taeh3_official.pth").write_bytes(b"y" * 2048)
            (md / "qwen_model" / "m.bin").write_bytes(b"z" * 4096)
            (md / "qwen_dcp" / "dup.bin").write_bytes(b"d" * 8192)
            out_m = md / "plan.json"
            plan = h3w.build_streamrender_h3_cerepack_plan(md, out_manifest=out_m)
            self.assertEqual(plan["wrong_acc"], 0)
            self.assertEqual(plan["backbone"]["tensors"], 535)
            self.assertAlmostEqual(plan["backbone"]["nvfp4_1x16_gib"], 61.73 * 9.0 / 32.0, places=2)
            self.assertTrue(plan["co_resident_with_cereworld_35b_96gb"])
            self.assertTrue(plan["qwen_dcp_skipped"]["skipped"])
            self.assertTrue(out_m.exists())

    def test_taeh3_codec_shapes_causal_memory_and_strict_reload(self) -> None:
        import torch

        codec = h3w.make_taeh3_codec(None, device="cpu")
        sd = codec.state_dict()
        # Verify exact 128-tensor official TAEH3 state_dict cardinality and strict=True reload
        self.assertEqual(len(sd), 128)
        with tempfile.TemporaryDirectory() as td:
            wpath = Path(td) / "tae.pth"
            torch.save(sd, str(wpath))
            reloaded = h3w.make_taeh3_codec(wpath, device="cpu")
            self.assertTrue(getattr(reloaded, "loaded_real_weights", False))
            img1 = Image.new("RGB", (64, 48), (120, 90, 60))
            img2 = Image.new("RGB", (64, 48), (125, 92, 62))
            o1 = reloaded.encode_and_render(img1, width=64, height=48, steps=2)
            o2 = reloaded.encode_and_render(img2, width=64, height=48, steps=2)
            self.assertEqual(o1.size, (64, 48))
            self.assertEqual(o2.size, (64, 48))
            reloaded.reset_stream()
            self.assertEqual(len(reloaded._enc_mem), 0)
            self.assertIsNone(reloaded._prev_latent)

    def test_http_worker_and_streamrender_lens_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            worker = h3w.StreamRenderH3Worker(Path(td), device="cpu", load_weights=False)
            srv = h3w.create_http_server(worker, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    health = json.loads(r.read().decode())
                self.assertTrue(health["ok"])
                self.assertEqual(health["backend"], "streamrender_h3")

                lens = lens_mod.StreamRenderH3Lens(model_dir=Path(td), endpoint=f"http://127.0.0.1:{port}")
                src = Image.new("RGB", (64, 48), (80, 120, 160))
                out, stats = lens.relight_image(src, "test prompt", width=64, height=48, seed=7)
                self.assertEqual(out.size, (64, 48))
                self.assertEqual(stats["runtime_mode"], "endpoint")
                self.assertEqual(stats["backend"], "streamrender_h3")
                self.assertIn("worker_runtime_mode", stats)

                # Binary /render_raw fast path (zero base64 / zero PNG overhead)
                import io
                raw_buf = io.BytesIO()
                src.save(raw_buf, format="JPEG", quality=90)
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/render_raw?width=64&height=48&steps=2&format=jpeg",
                    data=raw_buf.getvalue(),
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.headers.get("Content-Type"), "image/jpeg")
                    self.assertIsNotNone(r.headers.get("X-H3-Elapsed-Ms"))
                    out_raw = Image.open(io.BytesIO(r.read()))
                    self.assertEqual(out_raw.size, (64, 48))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_nvfp4_1x16_roundtrip_and_synthetic_cerepack(self) -> None:
        import math
        import torch
        from safetensors.torch import save_file

        gen = torch.Generator().manual_seed(123)
        w = torch.randn((128, 64), generator=gen, dtype=torch.bfloat16)
        packed, scales, meta = h3w.quantize_tensor_nvfp4_1x16(w)
        self.assertGreaterEqual(meta["compression_ratio"], 3.0)
        rec = h3w.dequantize_tensor_nvfp4_1x16(packed, scales, meta["orig_shape"])
        self.assertEqual(tuple(rec.shape), (128, 64))
        ref = w.float()
        snr_db = 10.0 * math.log10(float((ref * ref).mean()) / max(1e-12, float(((ref - rec) ** 2).mean())))
        self.assertGreaterEqual(snr_db, 12.0)

        with tempfile.TemporaryDirectory() as td:
            md = Path(td) / "model"
            (md / "backbone").mkdir(parents=True)
            save_file(
                {"dit.blocks.0.mlp.fc1.weight": w, "dit.blocks.0.norm1.weight": torch.ones(64, dtype=torch.bfloat16)},
                str(md / "backbone" / "model-00001-of-00001.safetensors"),
            )
            od = Path(td) / "packed"
            receipt = h3w.pack_streamrender_h3_nvfp4_cerepack(md, od, verify_roundtrip=True)
            self.assertTrue(receipt["ok"])
            self.assertEqual(receipt["wrong_acc"], 0)
            self.assertEqual(receipt["tensors_nvfp4_packed"], 1)
            self.assertEqual(receipt["tensors_bf16_kept"], 1)
            self.assertGreaterEqual(receipt["compression_ratio"], 3.0)
            self.assertGreaterEqual(receipt["mean_snr_db"], 12.0)
            self.assertTrue((od / "CEREPACK_NVFP4_RECEIPT.json").is_file())
            self.assertTrue((od / "cerepack_nvfp4_00001.safetensors").is_file())

    def test_all_eight_worlds_have_trim_sheet_styles(self) -> None:
        expected = {
            "aethergate_frontier",
            "neon_harbor",
            "sunken_catacombs",
            "founders_campus",
            "sunset_speedway",
            "zen_sanctuary",
            "taste_arena",
            "chat_sandbox",
        }
        self.assertTrue(expected.issubset(set(lens_mod.WORLD_TO_ARCH_STYLE.keys())))
        for wid in expected:
            style = lens_mod.WORLD_TO_ARCH_STYLE[wid]
            self.assertIn(style, lens_mod._ARCH_STYLE_TINTS)
        dev = h3w.select_best_cuda_device()
        self.assertTrue(dev == "cpu" or dev.startswith("cuda:"))


if __name__ == "__main__":
    unittest.main()
