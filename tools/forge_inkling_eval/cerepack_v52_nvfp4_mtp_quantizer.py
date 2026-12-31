#!/usr/bin/env python3
"""CerePack v5.2 Hardware Bandwidth Unlock: NVFP4 W4A16 MTP-0 Expert Quantizer (CPU-only).

Quantizes `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` from 1.611 GB BF16 -> 0.403 GB
NVFP4 W4A16 matching `ai-cere/executor/cuda/src/kernels/k13_moe_bf16.h:39-47` & `model.cpp:298-305`:
  - Packed E2M1 nibbles (two per uint8 byte, even column in low nibble, odd in high nibble)
  - Block-16 `F8_E4M3` (`float8_e4m3fn`) scales
  - F32 globals: `gate_up_proj_scale_2 [E, 2]` (gate, up) and `down_proj_scale_2 [E]`
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MTP_GATE_UP_KEY = "mtp.layers.0.mlp.experts.gate_up_proj"
MTP_DOWN_KEY = "mtp.layers.0.mlp.experts.down_proj"
MTP_SHARD_NAME = "model-00010-of-00012.safetensors"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def quantize_nvfp4_block16(weight_f32: Any) -> tuple[Any, Any, float]:
    """Quantize 2D [M, K] (K % 16 == 0) tensor to NVFP4 E2M1 + block-16 E4M3FN + F32 global."""
    import torch

    w = weight_f32.detach().to(dtype=torch.float32, device="cpu")
    if w.ndim != 2 or (w.shape[1] % 16) != 0:
        raise ValueError(f"Expected 2D [M, K] with K % 16 == 0, got {tuple(w.shape)}")
    m, k = int(w.shape[0]), int(w.shape[1])
    amax = float(w.abs().max().item()) if w.numel() > 0 else 0.0
    global_scale = max(amax / (6.0 * 448.0), 1e-12)

    blocks = w.view(m, k // 16, 16)
    blk_amax = blocks.abs().amax(dim=-1)
    scales_f32 = torch.clamp(blk_amax / (6.0 * global_scale), min=0.0, max=448.0)
    scales_e4m3 = scales_f32.to(torch.float8_e4m3fn)
    eff_scale = (scales_e4m3.to(torch.float32) * global_scale).unsqueeze(-1)
    safe_scale = torch.where(eff_scale > 0.0, eff_scale, torch.ones_like(eff_scale))
    normed = torch.where(eff_scale > 0.0, blocks / safe_scale, torch.zeros_like(blocks))

    signs = (normed < 0.0).to(torch.uint8) << 3
    mags = normed.abs().clamp(max=6.0)
    lut = torch.tensor(E2M1_POS, dtype=torch.float32)
    # Vectorized nearest E2M1 magnitude code (0..7)
    idx = (mags.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    # Zero magnitude never carries negative sign
    codes = torch.where(idx == 0, torch.zeros_like(idx), signs | idx).view(m, k)
    even = codes[:, 0::2]
    odd = codes[:, 1::2]
    packed = (even & 0x0F) | ((odd & 0x0F) << 4)
    return packed.contiguous(), scales_e4m3.contiguous(), float(global_scale)


def dequantize_nvfp4_block16(q_u8: Any, scales_e4m3: Any, global_scale: float) -> Any:
    """Exact k13_moe_bf16.h dequantize: BF16(RN(RN(e2m1 * scale) * global))."""
    import torch

    m, half_k = int(q_u8.shape[0]), int(q_u8.shape[1])
    k = half_k * 2
    even = q_u8 & 0x0F
    odd = (q_u8 >> 4) & 0x0F
    codes = torch.empty((m, k), dtype=torch.uint8)
    codes[:, 0::2] = even
    codes[:, 1::2] = odd
    lut = torch.tensor(E2M1_POS, dtype=torch.float32)
    mags = lut[(codes & 0x07).to(torch.long)]
    vals = torch.where((codes & 0x08) != 0, -mags, mags)
    sc = scales_e4m3.to(torch.float32).repeat_interleave(16, dim=-1)
    return ((vals * sc) * float(global_scale)).to(torch.bfloat16)


def _cosine_sim(a: Any, b: Any) -> float:
    import torch

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom <= 0.0:
        return 1.0
    return float(torch.dot(af, bf).item() / denom)


def quantize_mtp_experts_nvfp4(gate_up_bf16: Any, down_bf16: Any) -> dict[str, Any]:
    """Quantize [E, 2*I, H] gate_up and [E, H, I] down to the 6 k13 NVFP4 tensors."""
    import torch

    e, two_i, h = [int(x) for x in gate_up_bf16.shape]
    i_dim = two_i // 2
    if down_bf16.shape != (e, h, i_dim):
        raise ValueError(f"down shape {tuple(down_bf16.shape)} mismatches gate_up {tuple(gate_up_bf16.shape)}")

    gu_q = torch.empty((e, two_i, h // 2), dtype=torch.uint8)
    gu_sc = torch.empty((e, two_i, h // 16), dtype=torch.float8_e4m3fn)
    gu_gl = torch.empty((e, 2), dtype=torch.float32)

    dn_q = torch.empty((e, h, i_dim // 2), dtype=torch.uint8)
    dn_sc = torch.empty((e, h, i_dim // 16), dtype=torch.float8_e4m3fn)
    dn_gl = torch.empty((e,), dtype=torch.float32)

    cos_gu: list[float] = []
    cos_dn: list[float] = []
    for idx in range(e):
        g_q, g_s, g_g = quantize_nvfp4_block16(gate_up_bf16[idx, :i_dim, :])
        u_q, u_s, u_g = quantize_nvfp4_block16(gate_up_bf16[idx, i_dim:, :])
        gu_q[idx, :i_dim, :] = g_q
        gu_q[idx, i_dim:, :] = u_q
        gu_sc[idx, :i_dim, :] = g_s
        gu_sc[idx, i_dim:, :] = u_s
        gu_gl[idx, 0] = g_g
        gu_gl[idx, 1] = u_g

        d_q, d_s, d_g = quantize_nvfp4_block16(down_bf16[idx])
        dn_q[idx] = d_q
        dn_sc[idx] = d_s
        dn_gl[idx] = d_g

        if idx < 8 or idx == e - 1:
            rec_g = dequantize_nvfp4_block16(g_q, g_s, g_g)
            rec_u = dequantize_nvfp4_block16(u_q, u_s, u_g)
            rec_d = dequantize_nvfp4_block16(d_q, d_s, d_g)
            cos_gu.append(0.5 * (_cosine_sim(gate_up_bf16[idx, :i_dim, :], rec_g) + _cosine_sim(gate_up_bf16[idx, i_dim:, :], rec_u)))
            cos_dn.append(_cosine_sim(down_bf16[idx], rec_d))

    orig_bytes = gate_up_bf16.numel() * 2 + down_bf16.numel() * 2
    quant_bytes = gu_q.numel() + gu_sc.numel() + gu_gl.numel() * 4 + dn_q.numel() + dn_sc.numel() + dn_gl.numel() * 4
    return {
        "tensors": {
            f"{MTP_GATE_UP_KEY}": gu_q,
            f"{MTP_GATE_UP_KEY}_scale": gu_sc,
            f"{MTP_GATE_UP_KEY}_scale_2": gu_gl,
            f"{MTP_DOWN_KEY}": dn_q,
            f"{MTP_DOWN_KEY}_scale": dn_sc,
            f"{MTP_DOWN_KEY}_scale_2": dn_gl,
        },
        "orig_bytes": int(orig_bytes),
        "quant_bytes": int(quant_bytes),
        "bytes_saved": int(orig_bytes - quant_bytes),
        "compression_ratio": round(orig_bytes / max(1, quant_bytes), 4),
        "mean_cos_gate_up": round(sum(cos_gu) / max(1, len(cos_gu)), 6),
        "mean_cos_down": round(sum(cos_dn) / max(1, len(cos_dn)), 6),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safetensors_header_meta(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        n = struct.unpack("<Q", raw_len)[0]
        hdr_raw = fh.read(n)
    parsed = json.loads(hdr_raw.decode("utf-8"))
    return {
        "header_bytes": int(8 + n),
        "header_sha256": hashlib.sha256(raw_len + hdr_raw).hexdigest(),
        "tensors": int(len(parsed) - (1 if "__metadata__" in parsed else 0)),
    }


def stage_v52_mtp_nvfp4_artifact(src_dir: Path, dst_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
    if not src_dir.is_dir():
        return {"ok": False, "wrong_acc": 1, "reason": "src_missing"}
    if src_dir.resolve() == dst_dir.resolve():
        return {"ok": False, "wrong_acc": 1, "reason": "refuse_inplace_mutation"}
    mtp_shard = src_dir / MTP_SHARD_NAME
    if not mtp_shard.is_file():
        return {"ok": False, "wrong_acc": 1, "reason": "mtp_shard_missing"}

    if dry_run:
        return {
            "schema": "axon.forge.cerepack_v52_mtp_nvfp4/1",
            "ok": True,
            "wrong_acc": 0,
            "dry_run": True,
            "src_dir": str(src_dir),
            "dst_dir": str(dst_dir),
            "target_shard": MTP_SHARD_NAME,
        }

    from safetensors import safe_open
    from safetensors.torch import save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    # Copy small metadata via shutil.copy2 (NEVER os.link on small files -> preserves source ctime!)
    # Symlink untouched multi-GB safetensors shards to preserve source ctime AND use 0 extra disk!
    for entry in sorted(src_dir.iterdir()):
        dst_entry = dst_dir / entry.name
        if entry.name in (MTP_SHARD_NAME, "manifest.json", "manifest.sha256", "model.safetensors.index.json"):
            continue
        if entry.is_dir():
            if dst_entry.exists():
                shutil.rmtree(dst_entry)
            shutil.copytree(entry, dst_entry)
        elif entry.is_file():
            if dst_entry.exists() or dst_entry.is_symlink():
                dst_entry.unlink()
            if entry.suffix == ".safetensors" and entry.stat().st_size > 100 * 1024 * 1024:
                os.symlink(entry.resolve(), dst_entry)
            else:
                shutil.copy2(entry, dst_entry)

    tensors: dict[str, Any] = {}
    with safe_open(str(mtp_shard), framework="pt", device="cpu") as sf:
        gate_up = sf.get_tensor(MTP_GATE_UP_KEY)
        down = sf.get_tensor(MTP_DOWN_KEY)
        for k in sf.keys():
            if k not in (MTP_GATE_UP_KEY, MTP_DOWN_KEY):
                tensors[k] = sf.get_tensor(k)

    qres = quantize_mtp_experts_nvfp4(gate_up, down)
    tensors.update(qres["tensors"])

    tmp_shard = dst_dir / (MTP_SHARD_NAME + ".tmp")
    save_file(tensors, str(tmp_shard), metadata={"format": "pt"})
    os.replace(tmp_shard, dst_dir / MTP_SHARD_NAME)

    # Update model.safetensors.index.json
    idx_path = src_dir / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = idx_data.get("weight_map", {})
    for new_k in qres["tensors"]:
        wm[new_k] = MTP_SHARD_NAME
    if "metadata" in idx_data and "total_size" in idx_data["metadata"]:
        idx_data["metadata"]["total_size"] = int(idx_data["metadata"]["total_size"]) - qres["bytes_saved"]
    _atomic_write_text(dst_dir / "model.safetensors.index.json", json.dumps(idx_data, indent=2, sort_keys=True) + "\n")

    # Refresh manifest.json & manifest.sha256
    base_manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest = copy.deepcopy(base_manifest)
    for fentry in manifest.get("files", []):
        rel = str(fentry.get("path", ""))
        if rel in (MTP_SHARD_NAME, "model.safetensors.index.json"):
            tpath = dst_dir / rel
            fentry["bytes"] = int(tpath.stat().st_size)
            fentry["sha256"] = _sha256_file(tpath)
            if rel.endswith(".safetensors"):
                fentry["safetensors"] = _safetensors_header_meta(tpath)
    m_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    m_sha = hashlib.sha256(m_text.encode("utf-8")).hexdigest()
    _atomic_write_text(dst_dir / "manifest.json", m_text)
    _atomic_write_text(dst_dir / "manifest.sha256", m_sha + "\n")

    return {
        "schema": "axon.forge.cerepack_v52_mtp_nvfp4/1",
        "ok": True,
        "wrong_acc": 0,
        "dry_run": False,
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "manifest_sha256": m_sha,
        "orig_bytes": qres["orig_bytes"],
        "quant_bytes": qres["quant_bytes"],
        "bytes_saved": qres["bytes_saved"],
        "compression_ratio": qres["compression_ratio"],
        "mean_cos_gate_up": qres["mean_cos_gate_up"],
        "mean_cos_down": qres["mean_cos_down"],
    }


def _run_self_test() -> dict[str, Any]:
    import torch

    torch.manual_seed(42)
    gu = torch.randn((4, 32, 64), dtype=torch.bfloat16) * 0.05
    dn = torch.randn((4, 64, 16), dtype=torch.bfloat16) * 0.05
    res = quantize_mtp_experts_nvfp4(gu, dn)
    t = res["tensors"]
    assert t[MTP_GATE_UP_KEY].shape == (4, 32, 32) and t[MTP_GATE_UP_KEY].dtype == torch.uint8
    assert t[f"{MTP_GATE_UP_KEY}_scale"].shape == (4, 32, 4) and t[f"{MTP_GATE_UP_KEY}_scale"].dtype == torch.float8_e4m3fn
    assert t[f"{MTP_GATE_UP_KEY}_scale_2"].shape == (4, 2) and t[f"{MTP_GATE_UP_KEY}_scale_2"].dtype == torch.float32
    assert t[MTP_DOWN_KEY].shape == (4, 64, 8) and t[MTP_DOWN_KEY].dtype == torch.uint8
    assert t[f"{MTP_DOWN_KEY}_scale"].shape == (4, 64, 1) and t[f"{MTP_DOWN_KEY}_scale"].dtype == torch.float8_e4m3fn
    assert t[f"{MTP_DOWN_KEY}_scale_2"].shape == (4,) and t[f"{MTP_DOWN_KEY}_scale_2"].dtype == torch.float32
    assert res["mean_cos_gate_up"] >= 0.990 and res["mean_cos_down"] >= 0.990, res
    assert res["compression_ratio"] >= 3.4, res
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        bad = stage_v52_mtp_nvfp4_artifact(p, p)
        assert not bad["ok"] and bad["wrong_acc"] == 1
    return {
        "ok": True,
        "wrong_acc": 0,
        "selftest": "cerepack_v52_nvfp4_mtp_quantizer",
        "mean_cos_gate_up": res["mean_cos_gate_up"],
        "mean_cos_down": res["mean_cos_down"],
        "compression_ratio": res["compression_ratio"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--src", default="/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v5-cyber-grpo-v1-l15-top24-pure-staged")
    ap.add_argument("--dst", default="/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v52-mtp-nvfp4-staged")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0
    if args.run_live:
        rep = stage_v52_mtp_nvfp4_artifact(Path(args.src), Path(args.dst), dry_run=args.dry_run)
        _atomic_write_text(
            Path("/var/lib/axon-forge/telemetry/CEREPACK_V52_MTP_NVFP4_REPORT.json"),
            json.dumps(rep, indent=2, sort_keys=True) + "\n",
        )
        print(json.dumps(rep, sort_keys=True))
        return 0 if rep.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
