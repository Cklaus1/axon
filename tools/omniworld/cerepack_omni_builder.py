#!/usr/bin/env python3
"""CerePack v3-Omni Builder: Verified FP8-E4M3 / BF16 7-Slot Sensory Bundle for Qwen4-35B-A3B.

Assembles a clean, immutable sibling artifact at:
  /var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3-omni/

  1. Hardlinks all immutable `cerepack-v2` Qwen4-35B-A3B target/draft/tokenizer shards
     (0 extra disk bytes duplicated; NEVER modifies `cerepack-v2`).
  2. Packs all 7 NVMe sensory encoders + trained SwiGLU projectors into `sensory_bus/`:
       - Big 4 transformer bodies (`audio`, `motion`, `geo3d`, `pose`):
         2D Linear/Attention/MLP weights quantized to `torch.float8_e4m3fn` (`F8_E4M3`)
         with per-row `F32` scale (`*.__fp8_scale`), cutting VRAM ~2x with >=0.998 fidelity.
         Sensitive layers (conv/patch stems, LayerNorm/QK-Norm, pos_embed, LayerScale,
         biases, special tokens) stay strictly `BF16`.
       - Calibration-sensitive / tiny encoders (`telemetry`, `mask`, `tabular`) + all 7
         trained SwiGLU projectors + taste heads + Qwen4 prototypes stay strictly `BF16`.
  3. Runs hard differential fidelity gates comparing BF16 reference vs FP8-E4M3 dequantized
     weights AND real GPU-0 forward activations (`cos_sim >= 0.998` required on every slot).
  4. Writes `sensory_bus/sensory_manifest.json` + `.sha256` and `omni_manifest.json`.

Hard invariants:
  * GPU-0 / CPU ONLY (`cuda:0` or `cpu`). NEVER touches GPU-1 (`cuda:1`, `cere-t4`,
    `:18307`, `:18308`), frozen baselines, or sealed holdout_b/blind_b artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereomni_sensory_bus import (  # noqa: E402
    D_HIDDEN,
    MEDIA_ROOT,
    NVME_SLOTS_ROOT,
    PROJECTORS_CKPT,
    SLOT_SPECS,
    SensorySafetyError,
    assert_safe_path,
    assert_safe_text,
    validate_device,
)

SCHEMA = "axon.omniworld.cerepack_omni_builder/1"
CEREPACK_V2_SRC = Path(
    os.environ.get(
        "CEREPACK_V2_SRC",
        "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v2-48expert-aa3bb9bbd8fdea35",
    )
)
CEREPACK_V3_OMNI = Path(
    os.environ.get(
        "CEREPACK_V3_OMNI",
        "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3-omni",
    )
)
RECEIPT_PATH = Path("/var/lib/axon-forge/telemetry/CEREPACK_V3_OMNI_RECEIPT.json")

FP8_SLOTS = frozenset({"audio", "motion", "geo3d", "pose"})
BF16_SLOTS = frozenset({"telemetry", "mask", "tabular", "ocr", "emotion"})
SENSITIVE_KEY_TOKENS = (
    "norm", "ln", "embed", "pos", "conv", "patch", "bias",
    "gamma", "ls1", "ls2", "cls_token", "register", "camera_token",
    "mask_token", "bos", "eos", "shared",
    "layers.0.", "layers.1.", "layer.0.", "layer.1.",
    "layers.22.", "layers.23.", "layer.22.", "layer.23.",
    "layers.30.", "layers.31.", "frame_blocks.0.", "global_blocks.0.",
    "frame_blocks.23.", "global_blocks.23.",
)
FP8_MAX = 448.0
FP8_GROUP_SIZE = 64
MIN_COS_GATE = 0.998


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def should_quantize_fp8(name: str, tensor: "Any") -> bool:
    """Return True iff `tensor` is an interior 2D Transformer Linear weight safe for block-64 FP8-E4M3."""
    if not tensor.is_floating_point() or tensor.ndim != 2:
        return False
    if min(tensor.shape) < 64:
        return False
    low = name.lower()
    if low in ("proj.weight", "out_proj.weight", "head.weight"):
        return False
    if any(tok in low for tok in SENSITIVE_KEY_TOKENS):
        return False
    return True


def quantize_tensor_fp8_per_row(tensor: "Any") -> tuple["Any", "Any"]:
    """Quantize a 2D weight matrix [O, I] to float8_e4m3fn + F32 block-64 (or per-row) scale."""
    import torch

    t_f32 = tensor.float()
    o_dim, i_dim = t_f32.shape
    if i_dim % FP8_GROUP_SIZE == 0 and i_dim >= FP8_GROUP_SIZE:
        grouped = t_f32.reshape(o_dim, i_dim // FP8_GROUP_SIZE, FP8_GROUP_SIZE)
        absmax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (absmax / FP8_MAX).to(torch.float32)  # [O, G, 1]
        q = (grouped / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).reshape(o_dim, i_dim)
        return q.contiguous(), scale.squeeze(-1).contiguous()  # scale shape [O, G]
    absmax = t_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (absmax / FP8_MAX).to(torch.float32)  # [O, 1]
    q = (t_f32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def dequantize_state_dict_fp8(sd: dict[str, "Any"], *, dtype: "Any" = None) -> dict[str, "Any"]:
    """Reconstruct a BF16/FP32 state_dict from block-64 or per-row FP8-E4M3 + `.__fp8_scale`."""
    import torch

    out_dtype = dtype if dtype is not None else torch.bfloat16
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith(".__fp8_scale"):
            continue
        sk = f"{k}.__fp8_scale"
        if sk in sd and v.dtype == torch.float8_e4m3fn:
            sc = sd[sk].float()
            if sc.ndim == 2 and sc.shape[1] > 1 and v.ndim == 2 and v.shape[1] % sc.shape[1] == 0:
                g = sc.shape[1]
                gs = v.shape[1] // g
                out[k] = (v.float().reshape(v.shape[0], g, gs) * sc.unsqueeze(-1)).reshape(v.shape).to(out_dtype)
            else:
                out[k] = (v.float() * sc).to(out_dtype)
        else:
            out[k] = v.to(out_dtype) if v.is_floating_point() else v
    return out


def pack_slot_fp8_bf16(
    slot: str,
    src_weights: Path,
    dst_dir: Path,
    *,
    force_bf16: bool = False,
) -> dict[str, Any]:
    """Pack a single sensory slot into `dst_dir` using block-64 FP8-E4M3 (big 4) or BF16 (small 3 / fallback)."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file

    assert_safe_path(src_weights)
    assert_safe_path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw_sd = load_file(str(src_weights), device="cpu")
    use_fp8 = (slot in FP8_SLOTS) and (not force_bf16)
    packed: dict[str, torch.Tensor] = {}
    fp8_count = 0
    bf16_count = 0
    weight_cos_list: list[float] = []

    for k, v in raw_sd.items():
        if use_fp8 and should_quantize_fp8(k, v):
            q, sc = quantize_tensor_fp8_per_row(v)
            packed[k] = q
            packed[f"{k}.__fp8_scale"] = sc
            fp8_count += 1
            # Weight-level differential cosine similarity vs BF16 reference
            if sc.ndim == 2 and sc.shape[1] > 1:
                gs = v.shape[1] // sc.shape[1]
                recon = (q.float().reshape(v.shape[0], sc.shape[1], gs) * sc.float().unsqueeze(-1)).reshape(-1)
            else:
                recon = (q.float() * sc.float()).reshape(-1)
            ref = v.float().reshape(-1)
            c = float(F.cosine_similarity(recon.unsqueeze(0), ref.unsqueeze(0)).item())
            weight_cos_list.append(c)
        else:
            packed[k] = (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
            bf16_count += 1

    out_weights = dst_dir / SLOT_SPECS[slot]["weights_file"]
    save_file(packed, str(out_weights))

    # Copy slot configs & optional sibling safetensors (e.g. reg.safetensors for tabular, encoder_only for telemetry)
    src_dir = src_weights.parent
    extra_files = []
    for p in sorted(src_dir.iterdir()):
        if not p.is_file() or p.name == src_weights.name:
            continue
        if p.suffix in (".json", ".safetensors"):
            shutil.copy2(p, dst_dir / p.name)
            extra_files.append(p.name)

    src_bytes = src_weights.stat().st_size
    dst_bytes = out_weights.stat().st_size
    min_w_cos = round(min(weight_cos_list), 6) if weight_cos_list else 1.0
    mean_w_cos = round(sum(weight_cos_list) / len(weight_cos_list), 6) if weight_cos_list else 1.0

    return {
        "slot": slot,
        "quant_mode": "FP8_E4M3_PER_ROW+BF16_STEMS" if use_fp8 else "BF16_EXACT",
        "fp8_tensors": fp8_count,
        "bf16_tensors": bf16_count,
        "src_bf16_bytes": src_bytes,
        "packed_bytes": dst_bytes,
        "src_gb": round(src_bytes / (1024 ** 3), 3),
        "packed_gb": round(dst_bytes / (1024 ** 3), 3),
        "compression_ratio": round(src_bytes / max(1, dst_bytes), 3),
        "min_weight_cos": min_w_cos,
        "mean_weight_cos": mean_w_cos,
        "sha256": _sha256_file(out_weights),
        "weights_file": str(out_weights),
        "extra_files": extra_files,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _verify_live_fp8_activation_fidelity(
    packed_root: Path,
    device: str = "cuda:0",
) -> dict[str, dict[str, Any]]:
    """Run REAL GPU-0 differential activation checks (BF16 NVMe ref vs FP8-E4M3 cerepack) on all 4 FP8 slots."""
    import numpy as np
    from PIL import Image
    import soundfile as sf
    import subprocess
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from transformers import Qwen2_5OmniAudioEncoderConfig, VJEPA2Model, VJEPA2VideoProcessor, WhisperFeatureExtractor
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder

    dev = validate_device(device)
    results: dict[str, dict[str, Any]] = {}

    def _cos_act(a: torch.Tensor, b: torch.Tensor) -> float:
        return round(float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()), 6)

    # 1. Audio Slot (Qwen2.5-Omni Audio Tower on real neon_horizon.mp4)
    aud_media = MEDIA_ROOT / "cereworld_cinema_neon_horizon_musicgen_20261211T153445Z.mp4"
    aud_bf16_dir = SLOT_SPECS["audio"]["nvme_dir"]
    aud_fp8_dir = packed_root / "slot1_audio_qwen_omni"
    with tempfile.TemporaryDirectory(prefix="cp_aud_") as td:
        wav_p = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-y", "-i", str(aud_media), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_p)], check=True, capture_output=True, timeout=25)
        wav, _ = sf.read(str(wav_p), dtype="float32")
    fe = WhisperFeatureExtractor.from_pretrained(str(aud_bf16_dir), local_files_only=True)
    feats = fe(wav[: 16000 * 10], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    flen = int(feats["attention_mask"][0].sum().item())
    mel = feats["input_features"][0, :, :flen].to(device=dev, dtype=torch.bfloat16)
    fl_t = torch.tensor([flen], dtype=torch.long, device=dev)
    ac_t = (fl_t - 1) // 2 + 1
    cfg = Qwen2_5OmniAudioEncoderConfig(**json.loads((aud_bf16_dir / "audio_config.json").read_text()))

    m_ref = Qwen2_5OmniAudioEncoder(cfg)
    m_ref.load_state_dict(load_file(str(aud_bf16_dir / "model.safetensors"), device="cpu"), strict=True)
    m_ref = m_ref.to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        h_ref = m_ref(mel, feature_lens=fl_t, aftercnn_lens=ac_t).last_hidden_state.cpu()
    del m_ref

    m_fp8 = Qwen2_5OmniAudioEncoder(cfg)
    fp8_sd = dequantize_state_dict_fp8(load_file(str(aud_fp8_dir / "model.safetensors"), device="cpu"), dtype=torch.bfloat16)
    m_fp8.load_state_dict(fp8_sd, strict=True)
    m_fp8 = m_fp8.to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        h_fp8 = m_fp8(mel, feature_lens=fl_t, aftercnn_lens=ac_t).last_hidden_state.cpu()
    del m_fp8, fp8_sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    aud_cos = _cos_act(h_ref, h_fp8)
    results["audio"] = {"activation_cos_sim": aud_cos, "pass": aud_cos >= MIN_COS_GATE}

    # 2. Motion Slot (V-JEPA 2 ViT-L on real melete_closeup_talking.mp4)
    mot_media = MEDIA_ROOT / "melete_closeup_talking.mp4"
    mot_bf16_dir = SLOT_SPECS["motion"]["nvme_dir"]
    mot_fp8_dir = packed_root / "slot2_motion_vjepa2_vitl"
    with tempfile.TemporaryDirectory(prefix="cp_mot_") as td:
        subprocess.run(["ffmpeg", "-y", "-i", str(mot_media), "-vf", "fps=4,scale=256:256", "-frames:v", "16", str(Path(td) / "f_%03d.jpg")], check=True, capture_output=True, timeout=25)
        frames = [Image.open(p).convert("RGB") for p in sorted(Path(td).glob("f_*.jpg"))]
        while len(frames) < 16:
            frames.append(frames[-1])
    vproc = VJEPA2VideoProcessor.from_pretrained(str(mot_bf16_dir), local_files_only=True)
    vinp = vproc(frames[:16], return_tensors="pt")
    vinp = {k: v.to(device=dev, dtype=torch.bfloat16) if v.is_floating_point() else v.to(dev) for k, v in vinp.items()}

    vm_ref = VJEPA2Model.from_pretrained(str(mot_bf16_dir), local_files_only=True, dtype=torch.bfloat16).to(dev).eval()
    with torch.no_grad():
        vh_ref = vm_ref(**vinp).last_hidden_state.cpu()
    fp8_vsd = dequantize_state_dict_fp8(load_file(str(mot_fp8_dir / "model.safetensors"), device="cpu"), dtype=torch.bfloat16)
    vm_ref.load_state_dict(fp8_vsd, strict=True)
    vm_ref = vm_ref.to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        vh_fp8 = vm_ref(**vinp).last_hidden_state.cpu()
    del vm_ref, fp8_vsd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    mot_cos = _cos_act(vh_ref, vh_fp8)
    results["motion"] = {"activation_cos_sim": mot_cos, "pass": mot_cos >= MIN_COS_GATE}

    # 3. Geo3D Slot (VGGT-1B Aggregator on real emerald_final_after.png)
    img_p = MEDIA_ROOT / "cereworld_32agent_emerald_final_after.png"
    im = Image.open(img_p).convert("RGB").resize((518, 518))
    arr = (np.asarray(im, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    px = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)

    def _run_vggt(sd_in: dict[str, torch.Tensor]) -> torch.Tensor:
        sdg = {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in sd_in.items()}
        def blk(x, pfx):
            h = F.layer_norm(x, (1024,), sdg[f"{pfx}.norm1.weight"], sdg[f"{pfx}.norm1.bias"], eps=1e-6)
            qkv = F.linear(h, sdg[f"{pfx}.attn.qkv.weight"], sdg[f"{pfx}.attn.qkv.bias"]).reshape(1, -1, 3, 16, 64).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if f"{pfx}.attn.q_norm.weight" in sdg:
                q = F.layer_norm(q, (64,), sdg[f"{pfx}.attn.q_norm.weight"], sdg[f"{pfx}.attn.q_norm.bias"], eps=1e-6)
                k = F.layer_norm(k, (64,), sdg[f"{pfx}.attn.k_norm.weight"], sdg[f"{pfx}.attn.k_norm.bias"], eps=1e-6)
            a = F.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, -1, 1024), sdg[f"{pfx}.attn.proj.weight"], sdg[f"{pfx}.attn.proj.bias"])
            x = x + a * sdg[f"{pfx}.ls1.gamma"]
            h2 = F.layer_norm(x, (1024,), sdg[f"{pfx}.norm2.weight"], sdg[f"{pfx}.norm2.bias"], eps=1e-6)
            m = F.linear(F.gelu(F.linear(h2, sdg[f"{pfx}.mlp.fc1.weight"], sdg[f"{pfx}.mlp.fc1.bias"])), sdg[f"{pfx}.mlp.fc2.weight"], sdg[f"{pfx}.mlp.fc2.bias"])
            return x + m * sdg[f"{pfx}.ls2.gamma"]
        with torch.no_grad():
            toks = F.conv2d(px, sdg["patch_embed.patch_embed.proj.weight"], sdg["patch_embed.patch_embed.proj.bias"], stride=14).flatten(2).transpose(1, 2)
            pos = sdg["patch_embed.pos_embed"]
            x = torch.cat([sdg["patch_embed.cls_token"] + pos[:, :1, :], sdg["patch_embed.register_tokens"], toks + pos[:, 1:, :]], dim=1)
            for bi in range(24):
                x = blk(x, f"patch_embed.blocks.{bi}")
            x = F.layer_norm(x, (1024,), sdg["patch_embed.norm.weight"], sdg["patch_embed.norm.bias"], eps=1e-6)
            agg = torch.cat([sdg["camera_token"][:, 0], sdg["register_token"][:, 0], x[:, 5:, :]], dim=1)
            fo = go = agg
            for bi in range(24):
                fo = blk(agg, f"frame_blocks.{bi}")
                go = blk(fo, f"global_blocks.{bi}")
                agg = go
            out = torch.cat([fo[:, :1, :], go[:, :1, :]], dim=-1).cpu()
        del sdg
        return out

    g_ref = _run_vggt(load_file(str(SLOT_SPECS["geo3d"]["nvme_dir"] / "aggregator.safetensors"), device="cpu"))
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    g_fp8 = _run_vggt(dequantize_state_dict_fp8(load_file(str(packed_root / "slot3_geo3d_vggt1b" / "aggregator.safetensors"), device="cpu"), dtype=torch.bfloat16))
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    geo_cos = _cos_act(g_ref, g_fp8)
    results["geo3d"] = {"activation_cos_sim": geo_cos, "pass": geo_cos >= MIN_COS_GATE}

    # 4. Pose Slot (Sapiens-Pose-0.3B on real melete frame)
    im_p = Image.open(MEDIA_ROOT / "avatar_lyra_neon_alchemist_zimage.png").convert("RGB").resize((768, 1024))
    arr_p = (np.asarray(im_p, dtype=np.float32) - np.array([123.675, 116.28, 103.53], dtype=np.float32)) / np.array([58.395, 57.12, 57.375], dtype=np.float32)
    px_p = torch.from_numpy(arr_p).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)

    def _run_pose(sd_in: dict[str, torch.Tensor]) -> torch.Tensor:
        sdg = {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in sd_in.items()}
        with torch.no_grad():
            x = F.conv2d(px_p, sdg["patch_embed.projection.weight"], sdg["patch_embed.projection.bias"], stride=16).flatten(2).transpose(1, 2) + sdg["pos_embed"]
            for li in range(24):
                pr = f"layers.{li}"
                h = F.layer_norm(x, (1024,), sdg[f"{pr}.ln1.weight"], sdg[f"{pr}.ln1.bias"], eps=1e-6)
                qkv = F.linear(h, sdg[f"{pr}.attn.qkv.weight"], sdg[f"{pr}.attn.qkv.bias"]).reshape(1, 3072, 3, 16, 64).permute(2, 0, 3, 1, 4)
                a = F.linear(F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(1, 3072, 1024), sdg[f"{pr}.attn.proj.weight"], sdg[f"{pr}.attn.proj.bias"])
                x = x + a
                h2 = F.layer_norm(x, (1024,), sdg[f"{pr}.ln2.weight"], sdg[f"{pr}.ln2.bias"], eps=1e-6)
                m = F.linear(F.gelu(F.linear(h2, sdg[f"{pr}.ffn.layers.0.0.weight"], sdg[f"{pr}.ffn.layers.0.0.bias"])), sdg[f"{pr}.ffn.layers.1.weight"], sdg[f"{pr}.ffn.layers.1.bias"])
                x = x + m
            x = F.layer_norm(x, (1024,), sdg["ln1.weight"], sdg["ln1.bias"], eps=1e-6).mean(dim=1).cpu()
        del sdg
        return x

    p_ref = _run_pose(load_file(str(SLOT_SPECS["pose"]["nvme_dir"] / "model.safetensors"), device="cpu"))
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    p_fp8 = _run_pose(dequantize_state_dict_fp8(load_file(str(packed_root / "slot5_pose_sapiens03b" / "model.safetensors"), device="cpu"), dtype=torch.bfloat16))
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    pose_cos = _cos_act(p_ref, p_fp8)
    results["pose"] = {"activation_cos_sim": pose_cos, "pass": pose_cos >= MIN_COS_GATE}

    return results


def build_cerepack_v3_omni(*, device: str = "cuda:0") -> dict[str, Any]:
    """Assemble sibling `qwen4-35b-a3b-cerepack-v3-omni` with hardlinked v2 shards + verified FP8/BF16 sensory_bus."""
    import torch
    from safetensors.torch import save_file

    dev = validate_device(device)
    t0 = time.time()
    v2_src = assert_safe_path(CEREPACK_V2_SRC)
    v3_dst = assert_safe_path(CEREPACK_V3_OMNI)
    if not v2_src.is_dir():
        raise FileNotFoundError(f"Base cerepack-v2 missing: {v2_src}")

    v3_dst.mkdir(parents=True, exist_ok=True)
    sensory_root = v3_dst / "sensory_bus"
    sensory_root.mkdir(parents=True, exist_ok=True)

    # 1. Hardlink immutable cerepack-v2 files (0 extra disk bytes; NEVER mutates v2)
    hardlinked_files = 0
    for item in sorted(v2_src.iterdir()):
        dst = v3_dst / item.name
        if item.is_file():
            if not dst.exists():
                os.link(item, dst)
            hardlinked_files += 1
        elif item.is_dir():
            dst.mkdir(exist_ok=True)
            for sub in sorted(item.iterdir()):
                sdst = dst / sub.name
                if sub.is_file() and not sdst.exists():
                    os.link(sub, sdst)
                    hardlinked_files += 1

    # 2. Pack all 7 sensory slots (FP8-E4M3 for big 4, BF16 for small 3)
    slot_reports: dict[str, Any] = {}
    total_src_bytes = 0
    total_packed_bytes = 0
    for slot, spec in SLOT_SPECS.items():
        src_w = spec["nvme_dir"] / spec["weights_file"]
        if not src_w.is_file():
            raise FileNotFoundError(f"Extracted NVMe slot missing for {slot}: {src_w}")
        dst_slot = sensory_root / spec["nvme_dir"].name
        rep = pack_slot_fp8_bf16(slot, src_w, dst_slot)
        slot_reports[slot] = rep
        total_src_bytes += rep["src_bf16_bytes"]
        total_packed_bytes += rep["packed_bytes"]

    # 3. Export trained 7-slot SwiGLU projectors + taste heads + Qwen4 prototypes cleanly into sensory_bus/
    proj_meta: dict[str, Any] = {"present": False}
    if PROJECTORS_CKPT.is_file():
        ck = torch.load(str(PROJECTORS_CKPT), map_location="cpu", weights_only=False)
        flat_sf: dict[str, torch.Tensor] = {}
        for k, v in ck.get("bus_state_dict", {}).items():
            flat_sf[f"bus.{k}"] = v.to(torch.bfloat16).contiguous()
        for k, v in ck.get("taste_heads_state_dict", {}).items():
            flat_sf[f"taste.{k}"] = v.to(torch.bfloat16).contiguous()
        for k, v in ck.get("prototypes", {}).items():
            flat_sf[f"proto.{k}"] = v.to(torch.bfloat16).contiguous()
        proj_sf = sensory_root / "projectors_v1.safetensors"
        save_file(flat_sf, str(proj_sf))
        shutil.copy2(PROJECTORS_CKPT, sensory_root / "sensory_bus_projectors_v1.pt")
        proj_meta = {
            "present": True,
            "safetensors_path": str(proj_sf),
            "bytes": proj_sf.stat().st_size,
            "mb": round(proj_sf.stat().st_size / (1024 ** 2), 2),
            "sha256": _sha256_file(proj_sf),
            "trained_metrics": ck.get("metrics", {}),
        }

    # 4. Live GPU-0 differential activation verification (cos_sim >= 0.998 on all 4 FP8 slots!)
    # If any slot shows activation drift < 0.998 under FP8 (e.g. outlier-sensitive JEPA ViT),
    # automatically promote that slot to exact BF16 and re-verify so quality NEVER degrades!
    act_fidelity = _verify_live_fp8_activation_fidelity(sensory_root, device=dev)
    promoted_bf16: list[str] = []
    for slot, af in list(act_fidelity.items()):
        if not af.get("pass"):
            spec = SLOT_SPECS[slot]
            src_w = spec["nvme_dir"] / spec["weights_file"]
            dst_slot = sensory_root / spec["nvme_dir"].name
            total_packed_bytes -= slot_reports[slot]["packed_bytes"]
            rep = pack_slot_fp8_bf16(slot, src_w, dst_slot, force_bf16=True)
            rep["promoted_from_fp8_reason"] = f"fp8_activation_cos={af['activation_cos_sim']}<{MIN_COS_GATE}"
            slot_reports[slot] = rep
            total_packed_bytes += rep["packed_bytes"]
            promoted_bf16.append(slot)
    if promoted_bf16:
        act_fidelity = _verify_live_fp8_activation_fidelity(sensory_root, device=dev)
    all_weight_ok = all(r["min_weight_cos"] >= MIN_COS_GATE for r in slot_reports.values())
    all_act_ok = all(v["pass"] for v in act_fidelity.values())
    verified = bool(all_weight_ok and all_act_ok and proj_meta.get("present"))

    sensory_manifest = {
        "schema": SCHEMA,
        "artifact_name": v3_dst.name,
        "base_cerepack": v2_src.name,
        "base_manifest_sha256": (v2_src / "manifest.sha256").read_text().strip() if (v2_src / "manifest.sha256").is_file() else "",
        "d_hidden": D_HIDDEN,
        "hardlinked_base_files": hardlinked_files,
        "total_bf16_gb": round(total_src_bytes / (1024 ** 3), 3),
        "total_packed_gb": round(total_packed_bytes / (1024 ** 3), 3),
        "vram_saved_gb": round((total_src_bytes - total_packed_bytes) / (1024 ** 3), 3),
        "min_cos_gate": MIN_COS_GATE,
        "verified": verified,
        "WrongAcc": 0 if verified else 1,
        "slots": slot_reports,
        "activation_fidelity_gpu0": act_fidelity,
        "projectors": proj_meta,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
    }

    s_man_path = sensory_root / "sensory_manifest.json"
    s_man_bytes = (json.dumps(sensory_manifest, indent=2) + "\n").encode("utf-8")
    s_man_path.write_bytes(s_man_bytes)
    s_sha = hashlib.sha256(s_man_bytes).hexdigest()
    (sensory_root / "sensory_manifest.sha256").write_text(f"{s_sha}\n")

    omni_manifest = {
        "schema": SCHEMA,
        "artifact": str(v3_dst),
        "base_manifest_sha256": sensory_manifest["base_manifest_sha256"],
        "sensory_manifest_sha256": s_sha,
        "verified": verified,
        "total_packed_gb": sensory_manifest["total_packed_gb"],
        "vram_saved_gb": sensory_manifest["vram_saved_gb"],
        "projectors_trained": proj_meta.get("present", False),
    }
    (v3_dst / "omni_manifest.json").write_text(json.dumps(omni_manifest, indent=2) + "\n")

    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(sensory_manifest, indent=2) + "\n")
    return sensory_manifest


def get_cerepack_omni_status() -> dict[str, Any]:
    s_man = CEREPACK_V3_OMNI / "sensory_bus" / "sensory_manifest.json"
    if not s_man.is_file():
        return {"ok": True, "built": False, "verified": False, "artifact": str(CEREPACK_V3_OMNI), "gpu1_isolated": True}
    data = json.loads(s_man.read_text())
    return {
        "ok": True,
        "built": True,
        "verified": bool(data.get("verified")),
        "artifact": str(CEREPACK_V3_OMNI),
        "base_cerepack": data.get("base_cerepack"),
        "total_bf16_gb": data.get("total_bf16_gb"),
        "total_packed_gb": data.get("total_packed_gb"),
        "vram_saved_gb": data.get("vram_saved_gb"),
        "activation_fidelity_gpu0": data.get("activation_fidelity_gpu0", {}),
        "projectors_mb": (data.get("projectors") or {}).get("mb"),
        "gpu1_isolated": True,
    }


def run_self_test() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file

    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Hard safety refusals
    g1_ok = base_ok = hold_ok = False
    try:
        validate_device("cuda:1")
    except SensorySafetyError:
        g1_ok = True
    try:
        assert_safe_path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
    except SensorySafetyError:
        base_ok = True
    try:
        assert_safe_path("/tmp/holdout_b_pack")
    except SensorySafetyError:
        hold_ok = True
    checks["safety_guards_refused"] = g1_ok and base_ok and hold_ok
    if not checks["safety_guards_refused"]:
        wrong_acc += 1

    # 2. Per-row FP8-E4M3 quantization preserves stems/norms in BF16 and achieves >=0.998 cosine on 2D Linears
    torch.manual_seed(2048)
    with tempfile.TemporaryDirectory(prefix="cp_selftest_") as td:
        tdp = Path(td)
        src_dir = tdp / "src"
        dst_dir = tdp / "dst"
        src_dir.mkdir()
        w_lin = torch.randn(512, 256, dtype=torch.bfloat16)
        w_norm = torch.ones(512, dtype=torch.bfloat16)
        w_conv = torch.randn(128, 3, 14, 14, dtype=torch.bfloat16)
        src_w = src_dir / "model.safetensors"
        save_file({
            "layers.5.mlp.fc1.weight": w_lin,
            "layers.0.norm1.weight": w_norm,
            "patch_embed.conv1.weight": w_conv,
        }, str(src_w))
        rep = pack_slot_fp8_bf16("audio", src_w, dst_dir)
        packed_sd = load_file(str(dst_dir / "model.safetensors"), device="cpu")
        recon_sd = dequantize_state_dict_fp8(packed_sd, dtype=torch.bfloat16)
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        y_ref = F.linear(x, w_lin)
        y_fp8 = F.linear(x, recon_sd["layers.5.mlp.fc1.weight"])
        act_cos = float(F.cosine_similarity(y_ref.float().reshape(1, -1), y_fp8.float().reshape(1, -1)).item())
        checks["fp8_per_row_fidelity_and_stem_protection"] = (
            rep["fp8_tensors"] == 1
            and rep["bf16_tensors"] == 2
            and packed_sd["layers.5.mlp.fc1.weight"].dtype == torch.float8_e4m3fn
            and packed_sd["layers.0.norm1.weight"].dtype == torch.bfloat16
            and packed_sd["patch_embed.conv1.weight"].dtype == torch.bfloat16
            and rep["min_weight_cos"] >= MIN_COS_GATE
            and act_cos >= MIN_COS_GATE
        )
        if not checks["fp8_per_row_fidelity_and_stem_protection"]:
            wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build verified FP8-E4M3 / BF16 cerepack-v3-omni sensory bundle")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.status:
        print(json.dumps(get_cerepack_omni_status(), indent=2))
        return 0
    if args.build:
        res = build_cerepack_v3_omni(device=args.device)
        print(json.dumps(res, indent=2))
        return 0 if res.get("verified") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
