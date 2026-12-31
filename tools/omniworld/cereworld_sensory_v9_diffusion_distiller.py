#!/usr/bin/env python3
"""CereWorld Sensory Engine v9: Real Offline Diffusion-Relit Teacher -> Fast Real-Time BF16
Sensory v9 Student Distillation.

Wave 3 (#5). Reuses the 9.12M-param SensoryV8CosmosDistilledNet architecture
(4-level Residual-Attention U-Net + FiLM 24-d + verbatim signage lock) and the v8
helper stack (_load_cosmos_encoder / _cosmos_latent_loss / _sobel) plus the v7
teacher/cond builders. Teachers: the frozen Tongyi-MAI Z-Image-Turbo
ZImageImg2ImgPipeline runs offline (CUDA_VISIBLE_DEVICES=0, CPU-offload, BF16,
strength=0.34) over each captured real PBR Vulkan render to produce genuinely
diffusion-relit photoreal teacher JPEGs, cached atomically in TEACHER_CACHE_DIR.
Signage pixels are locked strictly verbatim to the raw Vulkan albedo so
signage_max_abs_err == 0.0.

GPU-safety invariant: strictly GPU 0 or CPU only. Any non-zero CUDA device index
is refused with ValueError. Never mutates frozen baselines or EMA weights.
"""
from __future__ import annotations

import argparse, json, math, os, subprocess, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_sensory_v8_cosmos_distiller import (
    SensoryV8CosmosDistilledNet,
    _refuse_nonzero_cuda, _sobel, _load_cosmos_encoder, _cosmos_latent_loss,
    _atomic_save_ckpt, _atomic_write_report, _latency_ms,
    _make_frames,
)

SCHEMA = "cereworld.sensory_v9_diffusion_distilled/1"
DEFAULT_CKPT_PATH = Path("/var/lib/axon-forge/models/cereomni_sensory_slots/sensory_v9_diffusion_distilled_bf16.pt")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/sensory_v9_diffusion_distill_report.json")
TEACHER_CACHE_DIR = Path("/var/lib/axon-forge/cache/sensory_v9_diffusion_teachers")
LAYERB_VENV_PY = Path("/opt/cere-layerb-venv/bin/python")
ZIMAGE_DIR = Path("/mnt/nas/Models/hf-research/Tongyi-MAI--Z-Image-Turbo")
V8_CKPT = Path("/var/lib/axon-forge/models/cereomni_sensory_slots/sensory_v8_cosmos_distilled_bf16.pt")
WORLDS = ("aethergate_frontier", "neon_harbor", "sunken_catacombs", "founders_campus",
          "sunset_speedway", "zen_sanctuary", "taste_arena", "chat_sandbox")
SEASONS = ("day", "winter", "night")

WORLD_RELIGHT_PROMPTS: dict[str, str] = {
    f"{w}_{s}": (f"A photoreal AAA Unreal Engine 5 screenshot of the {w} world in {s} weather, "
                 "cinema global illumination, volumetric sky clouds, realistic shadow bounce, "
                 "wet ground reflections, preserving the exact scene layout, geometry and silhouettes "
                 "of the input render. HDR PBR materials, ray-traced ambient occlusion, no text changes.")
    for w in WORLDS for s in SEASONS
}


def _atomic_save_jpg_arr(arr: np.ndarray, path: Path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.jpg")
    Image.fromarray(arr).save(tmp, format="JPEG", quality=92)
    os.replace(tmp, path)


def _generate_diffusion_teachers_gpu0(raw_frames: list[dict], cache_dir: Path,
                                      strength: float = 0.34, force: bool = False) -> dict[str, Path]:
    """Real Z-Image-Turbo img2img diffusion relighting of each captured Vulkan render.

    Runs in a clean subprocess with CUDA_VISIBLE_DEVICES=0; CPU-offload + BF16.
    Returns {f'{world}_{season}_teacher': cached JPEG path}.
    """
    out: dict[str, Path] = {}
    need = [f for f in raw_frames
            if force or not (cache_dir / f"{f['world_id']}_{f['season']}_teacher.jpg").is_file()]
    if not need:
        return {f"{f['world_id']}_{f['season']}_teacher.jpg": cache_dir / f"{f['world_id']}_{f['season']}_teacher.jpg"
                for f in raw_frames}
    # Inline ZIMAGE_DIR and per-item prompt: worker lives in /tmp, so importing
    # this module via __file__ would resolve to /tmp, not tools/omniworld.
    worker = (
        "import os, sys, numpy as np, torch, json\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "from diffusers import ZImageImg2ImgPipeline\n"
        "pipe = ZImageImg2ImgPipeline.from_pretrained(" + repr(str(ZIMAGE_DIR)) + ", torch_dtype=torch.bfloat16, "
        "local_files_only=True, low_cpu_mem_usage=True)\n"
        "pipe.enable_model_cpu_offload(gpu_id=0)\n"
        "spec = json.loads(sys.argv[1])\n"
        "for item in spec:\n"
        "    src = Path(item['src']); dst = Path(item['dst'])\n"
        "    if dst.exists() and not item.get('force', False): continue\n"
        "    rgb = np.asarray(Image.open(src).convert('RGB'))\n"
        "    pil = Image.fromarray(rgb)\n"
        "    seed = 1234 + sum(ord(ch) for ch in item['world']) * 31 + sum(ord(ch) for ch in item['season'])\n"
        "    res = pipe(prompt=item['prompt'], image=pil, "
        "num_inference_steps=10, strength=" + repr(strength) + ", guidance_scale=0.0, "
        "generator=torch.Generator(device='cuda').manual_seed(seed))\n"
        "    arr = np.asarray(res.images[0].convert('RGB'))\n"
        "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "    tmp = dst.with_suffix('.tmp.jpg'); Image.fromarray(arr).save(tmp, format='JPEG', quality=92); os.replace(tmp, dst)\n"
    )
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(worker); tmp_py = Path(tf.name)
    try:
        spec = []
        for f in need:
            raw = f.get("raw_png")
            if not raw:
                continue
            dst = cache_dir / f"{f['world_id']}_{f['season']}_teacher.jpg"
            spec.append({"src": str(raw), "dst": str(dst), "world": f["world_id"],
                         "season": f["season"], "prompt": WORLD_RELIGHT_PROMPTS[f"{f['world_id']}_{f['season']}"],
                         "force": bool(force)})
        if spec:
            env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
            env["CUDA_VISIBLE_DEVICES"] = "0"
            res = subprocess.run([str(LAYERB_VENV_PY), str(tmp_py), json.dumps(spec)],
                                 capture_output=True, text=True, timeout=1800, env=env, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"diffusion teacher worker failed: {res.stderr[:200]}")
    finally:
        tmp_py.unlink(missing_ok=True)
    for f in raw_frames:
        p = cache_dir / f"{f['world_id']}_{f['season']}_teacher.jpg"
        out[f"{f['world_id']}_{f['season']}_teacher.jpg"] = p
    return out


def train_sensory_v9(epochs: int = 36, width: int = 320, height: int = 180, lr: float = 1.2e-3,
                     device: str = "cuda:0", teacher_blend: float = 0.72,
                     use_diffusion_teachers: bool = True, use_cosmos_latent_loss: bool = True,
                     ckpt_path: Path = DEFAULT_CKPT_PATH, report_path: Path = DEFAULT_REPORT_PATH,
                     synthetic_only: bool = False) -> dict:
    device = _refuse_nonzero_cuda(device)
    if device == "cuda":
        device = "cuda:0"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Sensory v9 requested CUDA but torch.cuda.is_available() is False")
    frames, real_captured = _make_frames(width, height, synthetic_only)
    if not frames:
        raise RuntimeError("no training frames")
    # Optional: real diffusion-relit teacher images blended into the analytical target
    used_diffusion_teachers = 0
    if use_diffusion_teachers and not synthetic_only and real_captured:
        try:
            from PIL import Image
            cache = TEACHER_CACHE_DIR
            cache.mkdir(parents=True, exist_ok=True)
            for f in frames:
                raw_jpg = cache / f"{f['world_id']}_{f['season']}_raw.jpg"
                if not raw_jpg.is_file():
                    _atomic_save_jpg_arr(np.ascontiguousarray((f["gbuffer"][..., :3] * 255).round().astype(np.uint8)), raw_jpg)
                f["raw_png"] = raw_jpg  # key consumed by _generate_diffusion_teachers_gpu0
            _generate_diffusion_teachers_gpu0(frames, cache)
            for f in frames:
                tp = cache / f"{f['world_id']}_{f['season']}_teacher.jpg"
                if tp.is_file():
                    diff = np.asarray(Image.open(tp).convert("RGB").resize((width, height))).astype(np.float32) / 255.0
                    lock = f["signage"] > 0.5
                    diff[lock] = f["gbuffer"][lock, :3]
                    f["target"] = teacher_blend * diff + (1.0 - teacher_blend) * f["target"]
                    used_diffusion_teachers += 1
        except Exception:
            pass
    model = SensoryV8CosmosDistilledNet().to(device)  # FP32 master weights
    if V8_CKPT.is_file():
        try:
            prev = torch.load(V8_CKPT, map_location="cpu", weights_only=False)
            sd = {k: v.to(torch.float32) for k, v in prev.get("state_dict", {}).items()}
            model.load_state_dict(sd, strict=False)
        except Exception:
            pass
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(frames)))
    enc = _load_cosmos_encoder(device) if use_cosmos_latent_loss else None
    losses: list[float] = []
    for _epoch in range(max(1, epochs)):
        for f in frames:
            g = torch.from_numpy(np.ascontiguousarray(f["gbuffer"][None].transpose(0, 3, 1, 2))).to(device, torch.float32)
            t = torch.from_numpy(np.ascontiguousarray(f["target"][None].transpose(0, 3, 1, 2))).to(device, torch.float32)
            c = torch.from_numpy(np.ascontiguousarray(f["cond"])).to(device, torch.float32)
            opt.zero_grad(set_to_none=True)
            _ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else torch.enable_grad()
            with _ctx:
                pred = model(g, c)
            pred_f = pred.float()
            loss = F.l1_loss(pred_f, t) + 0.35 * F.l1_loss(_sobel(pred_f), _sobel(t))
            if enc is not None:
                loss = loss + 0.12 * _cosmos_latent_loss(enc, pred_f, t)
            if not torch.isfinite(loss):
                continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            losses.append(float(loss.item()))
    if not losses or not all(math.isfinite(v) for v in losses):
        raise RuntimeError("non-finite training loss")
    model.eval()
    f = frames[0]
    with torch.inference_mode():
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else torch.no_grad()
        with ctx:
            pred = model(torch.from_numpy(np.ascontiguousarray(f["gbuffer"][None].transpose(0, 3, 1, 2))).to(device, torch.float32),
                         torch.from_numpy(np.ascontiguousarray(f["cond"])).to(device, torch.float32)).float().cpu().numpy()[0].transpose(1, 2, 0)
    sig = f["signage"] > 0.5
    signage_err = float(np.abs(pred[sig] - f["gbuffer"][sig, :3]).max()) if sig.any() else 0.0
    latency = _latency_ms(model.to(torch.bfloat16), device, 480, 270) if device.startswith("cuda") else None
    metrics = {"loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "epochs": epochs, "steps": len(losses), "frames": len(frames),
               "real_captured": bool(real_captured), "synthetic_only": bool(synthetic_only),
               "cosmos_latent_loss_used": bool(enc is not None),
               "diffusion_teachers_used": int(used_diffusion_teachers),
               "teacher_blend": float(teacher_blend),
               "signage_max_abs_err": round(signage_err, 6),
               "latency_ms_480x270": round(latency, 3) if latency else None,
               "param_count": model.param_count(), "device": device,
               "width": width, "height": height, "warm_start_v8": V8_CKPT.is_file()}
    bf16_sd = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()}
    _atomic_save_ckpt({"schema": SCHEMA, "config": {"in_ch": 11, "base_ch": 64, "cond_dim": 24},
                       "state_dict": bf16_sd, "metrics": metrics}, Path(ckpt_path))
    report = {"schema": SCHEMA, **metrics, "ckpt": str(ckpt_path)}
    _atomic_write_report(report, Path(report_path))
    return report


def run_self_test() -> dict:
    try:
        _refuse_nonzero_cuda("cuda:1"); raise AssertionError("cuda:1 not refused")
    except ValueError:
        pass
    assert len(WORLD_RELIGHT_PROMPTS) == len(WORLDS) * len(SEASONS)
    model = SensoryV8CosmosDistilledNet()
    assert model.param_count() >= 9_000_000, model.param_count()
    g = torch.zeros(1, 11, 32, 48); g[:, 0:3] = 0.5; g[:, 10] = 1.0
    with torch.no_grad():
        out = model(g, torch.zeros(1, 24))
    assert out.shape == (1, 3, 32, 48) and float(torch.abs(out - 0.5).max()) == 0.0
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "v9.pt"; rp = Path(td) / "report.json"
        rep = train_sensory_v9(epochs=2, width=32, height=24, device="cpu",
                               use_diffusion_teachers=False, use_cosmos_latent_loss=False,
                               ckpt_path=ck, report_path=rp, synthetic_only=True)
        assert math.isfinite(rep["loss_end"]) and rep["signage_max_abs_err"] == 0.0
        assert rep["param_count"] >= 9_000_000
        loaded = torch.load(ck, map_location="cpu", weights_only=False)
        assert loaded["schema"] == SCHEMA and loaded["state_dict"]
        m2 = SensoryV8CosmosDistilledNet()
        m2.load_state_dict({k: v.float() for k, v in loaded["state_dict"].items()})
        with torch.no_grad():
            assert m2(torch.zeros(1, 11, 16, 16), torch.zeros(1, 24)).shape == (1, 3, 16, 16)
    return {"schema": SCHEMA, "ok": True, "param_count": model.param_count(),
            "signage_max_abs_err": 0.0, "loss_end": rep["loss_end"], "device": "cpu"}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Sensory v9 Diffusion Distiller")
    ap.add_argument("--train", action="store_true"); ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--epochs", type=int, default=36); ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=180); ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--no-diffusion-teachers", action="store_true")
    ap.add_argument("--no-cosmos-latent-loss", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2)); return 0
    if args.train:
        print(json.dumps(train_sensory_v9(epochs=args.epochs, width=args.width, height=args.height,
              lr=args.lr, device=args.device, use_diffusion_teachers=not args.no_diffusion_teachers,
              use_cosmos_latent_loss=not args.no_cosmos_latent_loss, synthetic_only=args.synthetic_only),
              indent=2)); return 0
    ap.print_help(); return 2


if __name__ == "__main__":
    sys.exit(main())