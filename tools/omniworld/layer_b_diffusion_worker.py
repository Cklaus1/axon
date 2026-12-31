#!/opt/cere-layerb-venv/bin/python
"""Isolated Layer-B Diffusion Worker (runs inside `/opt/cere-layerb-venv/bin/python`, GPU 0 / CPU ONLY).

Keeps `diffusers`, `accelerate`, and `einops` 100% isolated from system Python while providing:
  1. `probe_environment()`: inspects `torch`, `diffusers`, `accelerate`, `einops`, `transformers`,
     available Wan2.2 / Flux2 pipelines, GPU-0 free/total VRAM, and real NAS Layer-B directories.
  2. `run_diffusers_refine()`: loads any local Diffusers-format checkpoint (`wan2_i2v`, `flux2`,
     `img2img`, `auto`) with `local_files_only=True`, `torch.bfloat16`, and
     `enable_model_cpu_offload(gpu_id=0)` so live `:18309` `cered` stays up with zero downtime.
  3. `run_gpu0_tensor_refine()`: fast always-available CUDA 13 GPU-0 volumetric + micro-contrast +
     ACES filmic tensor refiner (`< 30 ms`) requiring zero external downloads.

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses `cuda:1`, `gpu1`, `cere-t4`, `:18307`, `:18308`,
`prod-t4`, frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import sys
import types
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SCHEMA = "axon.omniworld.layer_b_diffusion_worker/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

NAS_LAYERB_DIRS: dict[str, Path] = {
    "wan2_2_ti2v_5b": Path("/mnt/nas/Models/hf-research/Wan-AI--Wan2.2-TI2V-5B"),
    "krea_2_turbo": Path("/mnt/nas/Models/image-gen/krea-2-turbo"),
    "sd_controlnet_depth": Path("/mnt/nas/Models/hf-research/lllyasviel--sd-controlnet-depth"),
    "hunyuan3d_2mini": Path("/mnt/nas/Models/hf-research/tencent--Hunyuan3D-2mini"),
    "trellis_image_large": Path("/mnt/nas/Models/hf-research/microsoft--TRELLIS-image-large"),
    "sdxl_turbo": Path("/mnt/nas/Models/hf-research/stabilityai--sdxl-turbo"),
    "flux2_klein_4b": Path("/mnt/nas/Models/hf-research/black-forest-labs--FLUX.2-klein-4B"),
    "z_image_turbo": Path("/mnt/nas/Models/hf-research/Tongyi-MAI--Z-Image-Turbo"),
}


class LayerBSafetyError(ValueError):
    """Raised when a GPU-1, frozen-baseline, or Holdout-B target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise LayerBSafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise LayerBSafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise LayerBSafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise LayerBSafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise LayerBSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


DEFAULT_ARCH_DEPLOYMENT_MANIFEST = Path(
    "/var/lib/axon-forge/arch_deployments/active_arch_deployments.json"
)
TEMPORAL_REFINER_SLOT = "media_layerb_gpu0_refiner"


def is_temporal_refiner_promoted(
    manifest_path: Path = DEFAULT_ARCH_DEPLOYMENT_MANIFEST,
) -> bool:
    """Fail-open check: True iff slot `media_layerb_gpu0_refiner` has an active entry.

    Returns False on any missing file, parse error, or unexpected schema — never raises.
    """
    try:
        p = Path(manifest_path)
        if not p.is_file():
            return False
        doc = json.loads(p.read_text(encoding="utf-8"))
        slots = doc.get("slots") or {}
        rec = slots.get(TEMPORAL_REFINER_SLOT)
        if not isinstance(rec, dict):
            return False
        active = rec.get("active")
        return isinstance(active, dict) and bool(active)
    except Exception:
        return False


def probe_environment() -> dict[str, Any]:
    """Report isolated venv package versions, Diffusers pipeline support, GPU-0 VRAM, and NAS assets."""
    pkgs: dict[str, str | None] = {}
    for mod in ("torch", "diffusers", "accelerate", "einops", "transformers", "safetensors"):
        if importlib.util.find_spec(mod) is None:
            pkgs[mod] = None
        else:
            m = __import__(mod)
            pkgs[mod] = str(getattr(m, "__version__", "installed"))

    pipelines: dict[str, bool] = {}
    if pkgs.get("diffusers"):
        import diffusers
        for cls_name in (
            "WanPipeline",
            "WanImageToVideoPipeline",
            "WanVideoToVideoPipeline",
            "Flux2KleinPipeline",
            "AutoPipelineForImage2Image",
            "AutoencoderKLWan",
            "ZImageImg2ImgPipeline",
        ):
            pipelines[cls_name] = hasattr(diffusers, cls_name)

    gpu0_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpu0_info.update({
            "device_name": torch.cuda.get_device_name(0),
            "free_mib": round(free_b / (1024 * 1024), 1),
            "total_mib": round(total_b / (1024 * 1024), 1),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        })

    nas: dict[str, Any] = {}
    for name, path in NAS_LAYERB_DIRS.items():
        present = path.exists()
        is_diffusers_dir = (path / "model_index.json").exists() if present else False
        nas[name] = {
            "path": str(path),
            "present": present,
            "diffusers_model_index": is_diffusers_dir,
        }

    wan2_native_ok = Path("/opt/cere-wan2_2/wan/textimage2video.py").exists()

    return {
        "schema": SCHEMA,
        "ok": True,
        "python": sys.executable,
        "packages": pkgs,
        "pipelines": pipelines,
        "gpu0": gpu0_info,
        "nas_assets": nas,
        "wan2_native_wrapper": wan2_native_ok,
        "temporal_refiner_promoted": is_temporal_refiner_promoted(),
    }


def _aces_filmic(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def flicker_score(frames: torch.Tensor) -> float:
    """Mean absolute temporal second-difference of a (T, C, H, W) linear-RGB tensor."""
    if frames.shape[0] < 3:
        return 0.0
    second_diff = frames[2:] - 2.0 * frames[1:-1] + frames[:-2]
    return float(torch.abs(second_diff).mean().item())


class TemporalFlowAntiFlickerRefiner(torch.nn.Module):
    """4-step causal-safe / bidirectional-gated AdaLN temporal residual smoothing.

    Blends each frame with a motion-aware adaptive weight toward its temporal
    neighbours so static pixels suppress flicker sharply while moving edges stay
    crisp.  Input/output: (T, C, H, W) linear-RGB float32 in [0, 1].
    """

    def __init__(self, steps: int = 4, strength: float = 0.45) -> None:
        super().__init__()
        self.steps = max(1, int(steps))
        self.strength = float(np.clip(strength, 0.0, 1.0))

    @staticmethod
    def flicker_score(frames: torch.Tensor) -> float:
        return flicker_score(frames)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (T, C, H, W) linear-RGB, values in [0, 1]."""
        T, C, H, W = frames.shape
        if T < 3:
            return torch.clamp(frames, 0.0, 1.0)

        x = torch.clamp(frames.clone(), 0.0, 1.0)
        sigma_m = max(0.08, 0.35 * self.strength)
        for _step in range(self.steps):
            # Temporal neighbours (edge-replicated boundaries)
            prev = torch.cat([x[:1], x[:-1]], dim=0)   # x[t-1]
            nxt = torch.cat([x[1:], x[-1:]], dim=0)    # x[t+1]

            # True motion proxy |x[t+1] - x[t-1]|: static flickering pixels have
            # small |nxt - prev| while moving edges have large |nxt - prev|.
            motion = (nxt - prev).abs().mean(dim=1, keepdim=True)  # (T, 1, H, W)
            gate = torch.exp(-motion / sigma_m)

            # CFL-stable AdaLN-style per-frame adaptive gain (strictly <= 0.48)
            frame_std = x.std(dim=(1, 2, 3), keepdim=True)
            adaln_scale = torch.clamp(
                (0.45 * self.strength) * (1.0 + 0.25 * torch.tanh(frame_std)),
                0.0,
                0.48,
            )
            neighbour_avg = 0.5 * (prev + nxt)
            x = torch.clamp(x + (adaln_scale * gate) * (neighbour_avg - x), 0.0, 1.0)

        return x


def run_gpu0_tensor_refine(
    input_png: Path,
    out_png: Path,
    *,
    strength: float = 0.45,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Always-available GPU-0 CUDA-13 volumetric + micro-contrast + ACES filmic refinement pass."""
    assert_safe_path(input_png)
    assert_safe_path(out_png)
    assert_safe_device(device)
    if not input_png.exists():
        raise FileNotFoundError(f"input_png not found: {input_png}")

    t0 = time.perf_counter()
    use_cuda = device == "cuda:0" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    st = float(np.clip(strength, 0.05, 1.0))

    im = Image.open(input_png).convert("RGB")
    arr = np.array(im, dtype=np.uint8, copy=True)
    rgb = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, dtype=torch.float32) / 255.0
    h, w, _ = rgb.shape

    with torch.inference_mode():
        lin = torch.pow(torch.clamp(rgb, 0.0, 1.0), 2.2)
        nchw = lin.permute(2, 0, 1).unsqueeze(0)
        # Local unsharp mask + soft volumetric glow
        blur3 = F.avg_pool2d(F.pad(nchw, (1, 1, 1, 1), mode="reflect"), 3, 1)
        bright = torch.clamp(nchw - 0.48, min=0.0)
        glow_s = F.avg_pool2d(bright, kernel_size=4, stride=4) if (h >= 8 and w >= 8) else bright
        glow = F.interpolate(glow_s, size=(h, w), mode="bilinear", align_corners=False)

        enhanced = nchw + (0.65 * st) * (nchw - blur3) + (0.35 * st) * glow
        hwc = enhanced.squeeze(0).permute(1, 2, 0)
        out_srgb = torch.pow(torch.clamp(_aces_filmic(hwc * (1.05 + 0.12 * st)), 0.0, 1.0), 1.0 / 2.2)
        if use_cuda:
            torch.cuda.synchronize(dev)
        out_u8 = torch.clamp(out_srgb * 255.0, 0.0, 255.0).to(torch.uint8).cpu().numpy()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(str(out_png), format="PNG")
    return {
        "schema": SCHEMA,
        "ok": True,
        "mode": "gpu0_tensor",
        "device": str(dev),
        "python": sys.executable,
        "input_png": str(input_png),
        "out_path": str(out_png),
        "width": int(w),
        "height": int(h),
        "bytes": int(out_png.stat().st_size),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_gpu0_temporal_sequence_refine(
    input_pngs: Sequence[Path],
    out_dir: Path,
    *,
    steps: int = 4,
    strength: float = 0.45,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Load a PNG sequence, apply TemporalFlowAntiFlickerRefiner + ACES filmic, save refined PNGs.

    Returns ok, num_frames, flicker_before, flicker_after, flicker_drop_pct, latency_ms, out_paths.
    """
    assert_safe_device(device)
    assert_safe_path(out_dir)

    if not input_pngs:
        raise ValueError("input_pngs must contain at least one path")

    for p in input_pngs:
        assert_safe_path(p)
        if not p.exists():
            raise FileNotFoundError(f"input PNG not found: {p}")

    t0 = time.perf_counter()
    use_cuda = device == "cuda:0" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")

    # Load all frames as (T, C, H, W) linear-RGB float32 in [0, 1]
    tensors: list[torch.Tensor] = []
    for p in input_pngs:
        im = Image.open(p).convert("RGB")
        arr = np.array(im, dtype=np.uint8, copy=True)
        rgb = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, dtype=torch.float32) / 255.0
        # sRGB -> linear
        lin = torch.pow(torch.clamp(rgb, 0.0, 1.0), 2.2)
        tensors.append(lin.permute(2, 0, 1))  # (C, H, W)

    # Stack to (T, C, H, W)
    frames = torch.stack(tensors, dim=0)  # (T, C, H, W)
    T = frames.shape[0]

    flicker_before = flicker_score(frames)

    # Apply temporal anti-flicker refiner
    refiner = TemporalFlowAntiFlickerRefiner(steps=steps, strength=strength)
    with torch.inference_mode():
        refined = refiner(frames)

    # ACES filmic tone-map + linear -> sRGB
    with torch.inference_mode():
        out_srgb = torch.pow(torch.clamp(_aces_filmic(refined), 0.0, 1.0), 1.0 / 2.2)

    flicker_after = flicker_score(refined)
    flicker_drop_pct = (
        round((1.0 - flicker_after / (flicker_before + 1e-9)) * 100.0, 3)
        if flicker_before > 1e-9
        else 0.0
    )

    if use_cuda:
        torch.cuda.synchronize(dev)

    # Save refined PNGs
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[str] = []
    for i in range(T):
        frame_u8 = torch.clamp(out_srgb[i] * 255.0, 0.0, 255.0).to(torch.uint8).cpu().numpy()
        # (C, H, W) -> (H, W, C)
        frame_u8 = frame_u8.transpose(1, 2, 0)
        out_p = out_dir / f"refined_{i:04d}.png"
        Image.fromarray(frame_u8, mode="RGB").save(str(out_p), format="PNG")
        out_paths.append(str(out_p))

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "schema": SCHEMA,
        "ok": True,
        "mode": "gpu0_temporal_sequence_refine",
        "device": str(dev),
        "num_frames": int(T),
        "flicker_before": round(flicker_before, 6),
        "flicker_after": round(flicker_after, 6),
        "flicker_drop_pct": flicker_drop_pct,
        "latency_ms": latency_ms,
        "out_paths": out_paths,
    }


def run_diffusers_refine(
    input_png: Path,
    out_path: Path,
    *,
    prompt: str,
    model_dir: Path,
    pipeline_kind: str = "auto",
    steps: int = 4,
    strength: float = 0.45,
    num_frames: int = 17,
    device: str = "cuda:0",
    seed: int = 42,
    guidance_scale: float | None = None,
    target_width: int = 0,
    target_height: int = 0,
    variant: str | None = None,
) -> dict[str, Any]:
    """Run real local Diffusers Layer-B refinement (`Wan2.2`, `Flux2`, or `img2img`) with GPU-0 CPU offload."""
    assert_safe_path(input_png)
    assert_safe_path(out_path)
    assert_safe_path(model_dir)
    assert_safe_device(device)
    if not input_png.exists():
        raise FileNotFoundError(f"input_png not found: {input_png}")
    if not model_dir.exists():
        raise FileNotFoundError(f"model_dir not found: {model_dir}")
    if not (model_dir / "model_index.json").exists():
        raise ValueError(
            f"{model_dir} is missing diffusers model_index.json (raw checkpoint format requires a "
            "converted -Diffusers directory or ComfyUI bridge)"
        )

    import diffusers

    t0 = time.perf_counter()
    use_cuda = device == "cuda:0" and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    init_img = Image.open(input_png).convert("RGB")

    # Auto-detect pipeline kind from model_index.json when kind == "auto"
    kind = pipeline_kind.lower().strip()
    idx_doc = json.loads((model_dir / "model_index.json").read_text(encoding="utf-8"))
    cls_name_idx = str(idx_doc.get("_class_name", "")).lower()
    if kind == "auto":
        if "zimage" in cls_name_idx:
            kind = "zimage"
        elif "wan" in cls_name_idx:
            kind = "wan2_i2v"
        elif "flux" in cls_name_idx:
            kind = "flux2"
        else:
            kind = "img2img"

    # Resize small Layer-A frames to clean multiples of 64 for rich photoreal diffusion
    if max(init_img.width, init_img.height) < 512 or (target_width > 0 and target_height > 0):
        w, h = init_img.size
        if target_width > 0 and target_height > 0:
            tw, th = (target_width // 64) * 64 or 64, (target_height // 64) * 64 or 64
        else:
            tw, th = 768, int(768 * h / max(1, w))
            tw = (tw // 64) * 64 or 64
            th = (th // 64) * 64 or 64
        init_img = init_img.resize((tw, th), Image.LANCZOS)

    # SDXL-Turbo / Z-Image-Turbo detection
    is_turbo = "turbo" in str(model_dir).lower()
    if is_turbo:
        if guidance_scale is None:
            guidance_scale = 0.0
        fp16_weights = (model_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()
        if fp16_weights and variant is None:
            variant = "fp16"
        if kind == "img2img" and use_cuda and fp16_weights:
            dtype = torch.float16

    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipe: Any = None
    try:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        load_kw: dict[str, Any] = {"torch_dtype": dtype, "local_files_only": True}
        if variant:
            load_kw["variant"] = variant
        if kind == "wan2_i2v":
            pipe = diffusers.WanImageToVideoPipeline.from_pretrained(str(model_dir), **load_kw)
            if use_cuda:
                pipe.enable_model_cpu_offload(gpu_id=0)
            res = pipe(
                image=init_img,
                prompt=prompt,
                num_frames=max(5, int(num_frames)),
                num_inference_steps=max(1, int(steps)),
                generator=gen,
            )
            frames = res.frames[0]
            diffusers.utils.export_to_video(frames, str(out_path), fps=16)
        elif kind == "flux2":
            pipe = diffusers.Flux2KleinPipeline.from_pretrained(str(model_dir), **load_kw)
            if use_cuda:
                pipe.enable_model_cpu_offload(gpu_id=0)
            fkw: dict[str, Any] = {
                "image": init_img,
                "prompt": prompt,
                "width": init_img.width,
                "height": init_img.height,
                "num_inference_steps": max(1, int(steps)),
                "generator": gen,
            }
            if guidance_scale is not None:
                fkw["guidance_scale"] = float(guidance_scale)
            res = pipe(**fkw)
            res.images[0].save(str(out_path))
        elif kind == "zimage":
            pipe = diffusers.ZImageImg2ImgPipeline.from_pretrained(
                str(model_dir), torch_dtype=torch.bfloat16 if use_cuda else torch.float32, local_files_only=True
            )
            if use_cuda:
                pipe.enable_model_cpu_offload(gpu_id=0)
            zkw: dict[str, Any] = {
                "image": init_img,
                "prompt": prompt,
                "strength": float(np.clip(strength, 0.05, 0.95)),
                "num_inference_steps": max(2, int(steps)),
                "generator": gen,
            }
            if guidance_scale is not None:
                zkw["guidance_scale"] = float(guidance_scale)
            res = pipe(**zkw)
            res.images[0].save(str(out_path))
        else:
            pipe = diffusers.AutoPipelineForImage2Image.from_pretrained(str(model_dir), **load_kw)
            if use_cuda:
                pipe.enable_model_cpu_offload(gpu_id=0)
            st = max(0.25, float(strength))
            n_steps = max(2, int(steps))
            kwargs = {
                "prompt": prompt,
                "image": init_img,
                "strength": st,
                "num_inference_steps": n_steps,
                "generator": gen,
            }
            if guidance_scale is not None:
                kwargs["guidance_scale"] = float(guidance_scale)
            res = pipe(**kwargs)
            res.images[0].save(str(out_path))
    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "schema": SCHEMA,
        "ok": True,
        "mode": kind,
        "device": "cuda:0" if use_cuda else "cpu",
        "model_dir": str(model_dir),
        "out_path": str(out_path),
        "bytes": int(out_path.stat().st_size),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_wan2_native_ti2v(
    input_png: Path,
    out_path: Path,
    *,
    prompt: str,
    model_dir: Path = NAS_LAYERB_DIRS["wan2_2_ti2v_5b"],
    wan_repo_dir: Path = Path("/opt/cere-wan2_2"),
    steps: int = 20,
    num_frames: int = 25,
    width: int = 832,
    height: int = 480,
    guide_scale: float = 5.0,
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    """Native Wan2.2 TI2V generation from a start image (no diffusers wrapper)."""
    assert_safe_path(input_png)
    assert_safe_path(out_path)
    assert_safe_path(model_dir)
    assert_safe_device(device)
    if not input_png.exists():
        raise FileNotFoundError(f"input_png not found: {input_png}")

    t0 = time.perf_counter()
    use_cuda = device == "cuda:0" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")

    # Clean namespace shim to avoid pulling optional speech2video/animate deps
    wan_pkg = types.ModuleType("wan")
    wan_pkg.__path__ = [str(wan_repo_dir / "wan")]
    sys.modules["wan"] = wan_pkg

    model = None
    try:
        from wan.textimage2video import WanTI2V
        from wan.configs import WAN_CONFIGS
        from wan.utils.utils import save_video

        # Snap num_frames to 4*k + 1 (min 9)
        snapped = max(9, ((num_frames - 1) // 4) * 4 + 1)

        init_img = Image.open(input_png).convert("RGB")
        cfg = WAN_CONFIGS["ti2v-5B"]
        model = WanTI2V(
            config=cfg,
            checkpoint_dir=str(model_dir),
            device_id=0,
            rank=0,
            t5_cpu=True,
            init_on_cpu=True,
            convert_model_dtype=True,
        )
        video = model.generate(
            input_prompt=prompt,
            img=init_img,
            size=(width, height),
            max_area=width * height,
            frame_num=snapped,
            shift=5.0,
            sample_solver="unipc",
            sampling_steps=max(4, int(steps)),
            guide_scale=float(guide_scale),
            seed=int(seed),
            offload_model=True,
        )
        fps = int(getattr(cfg, "sample_fps", 24))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_video(
            tensor=video[None],
            save_file=str(out_path),
            fps=fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        if use_cuda:
            torch.cuda.synchronize(dev)
        return {
            "schema": SCHEMA,
            "ok": True,
            "mode": "wan2_native",
            "device": str(dev),
            "frames": int(snapped),
            "fps": fps,
            "bytes": int(out_path.stat().st_size),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sys.modules.pop("wan", None)


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) Hard GPU-1 / frozen-baseline refusal
    r_gpu1 = False
    try:
        assert_safe_device("cuda:1")
    except LayerBSafetyError:
        r_gpu1 = True
    r_port = False
    try:
        assert_safe_path(Path("/opt/cere/prod-t4/model.safetensors"))
    except LayerBSafetyError:
        r_port = True
    r_base = False
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except LayerBSafetyError:
        r_base = True
    checks["gpu1_and_baseline_refused"] = r_gpu1 and r_port and r_base

    # (b) Isolated venv packages & pipelines verified
    env = probe_environment()
    checks["diffusers_accelerate_einops_loaded"] = bool(
        env["packages"].get("diffusers")
        and env["packages"].get("accelerate")
        and env["packages"].get("einops")
        and env["pipelines"].get("WanImageToVideoPipeline")
        and env["pipelines"].get("Flux2KleinPipeline")
    )
    checks["gpu0_cuda_ready"] = bool(env["gpu0"].get("cuda_available"))

    # (c) Real GPU-0 tensor refinement inside isolated venv
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory(prefix="cere_layerb_test_") as tmpd:
        td = Path(tmpd)
        in_p = td / "layer_a.png"
        out_p = td / "layer_b.png"
        arr = np.zeros((136, 240, 3), dtype=np.uint8)
        arr[20:116, 40:200, 1] = 180
        arr[40:96, 80:160, 2] = 220
        Image.fromarray(arr, mode="RGB").save(str(in_p), format="PNG")
        res = run_gpu0_tensor_refine(in_p, out_p, strength=0.5, device=dev)
        checks["gpu0_tensor_refine_ok"] = bool(res["ok"] and out_p.exists() and res["bytes"] > 500)

    # (d) SDXL-Turbo / Wan2.2 native readiness
    sdxl_dir = NAS_LAYERB_DIRS["sdxl_turbo"]
    checks["sdxl_turbo_diffusers_ready"] = bool(
        sdxl_dir.exists() and (sdxl_dir / "model_index.json").exists()
    )
    wan2_dir = NAS_LAYERB_DIRS["wan2_2_ti2v_5b"]
    wan2_ok = bool(wan2_dir.exists())
    try:
        wan_pkg = types.ModuleType("wan")
        wan_pkg.__path__ = [str(Path("/opt/cere-wan2_2/wan"))]
        sys.modules["wan"] = wan_pkg
        from wan.textimage2video import WanTI2V  # noqa: F401
        sys.modules.pop("wan", None)
    except Exception:
        wan2_ok = False
    checks["wan2_native_import_ready"] = wan2_ok

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "python": sys.executable,
        "diffusers_version": env["packages"].get("diffusers"),
        "gpu0": env["gpu0"],
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated Layer-B Diffusion Worker (GPU 0 only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--mode", default="probe", choices=["probe", "gpu0_tensor", "gpu0_temporal_sequence", "wan2_i2v", "flux2", "img2img", "auto", "zimage", "wan2_native"])
    ap.add_argument("--input-png", default="")
    ap.add_argument("--input-pngs", default="", help="Comma-separated PNG paths for gpu0_temporal_sequence mode")
    ap.add_argument("--out-path", default="")
    ap.add_argument("--prompt", default="cinematic photoreal 3d scene, volumetric lighting, crisp details")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--strength", type=float, default=0.45)
    ap.add_argument("--num-frames", type=int, default=17)
    ap.add_argument("--guidance-scale", type=float, default=None)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    if args.probe or args.mode == "probe":
        print(json.dumps(probe_environment(), indent=2))
        return 0
    if args.mode == "gpu0_tensor":
        out = run_gpu0_tensor_refine(
            Path(args.input_png), Path(args.out_path), strength=args.strength, device=args.device
        )
        print(json.dumps(out, indent=2))
        return 0 if out["ok"] else 1

    if args.mode == "gpu0_temporal_sequence":
        if not args.input_pngs:
            print(json.dumps({"ok": False, "error": "--input-pngs required for gpu0_temporal_sequence"}))
            return 1
        png_paths = [Path(p.strip()) for p in args.input_pngs.split(",") if p.strip()]
        if not png_paths:
            print(json.dumps({"ok": False, "error": "--input-pngs contained no valid paths"}))
            return 1
        out_dir = Path(args.out_path) if args.out_path else Path(tempfile.mkdtemp(prefix="layerb_temporal_"))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = run_gpu0_temporal_sequence_refine(
            png_paths, out_dir, steps=args.steps, strength=args.strength, device=args.device
        )
        print(json.dumps(out, indent=2))
        return 0 if out.get("ok") else 1

    if args.mode == "wan2_native":
        out = run_wan2_native_ti2v(
            Path(args.input_png),
            Path(args.out_path),
            prompt=args.prompt,
            model_dir=Path(args.model_dir) if args.model_dir else NAS_LAYERB_DIRS["wan2_2_ti2v_5b"],
            steps=args.steps,
            num_frames=args.num_frames,
            width=args.width if args.width > 0 else 832,
            height=args.height if args.height > 0 else 480,
            device=args.device,
        )
        print(json.dumps(out, indent=2))
        return 0 if out["ok"] else 1

    out = run_diffusers_refine(
        Path(args.input_png),
        Path(args.out_path),
        prompt=args.prompt,
        model_dir=Path(args.model_dir),
        pipeline_kind=args.mode,
        steps=args.steps,
        strength=args.strength,
        num_frames=args.num_frames,
        device=args.device,
        guidance_scale=args.guidance_scale,
        target_width=args.width,
        target_height=args.height,
    )
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
