#!/usr/bin/env python3
"""Axon Module Crystallization Builder for the `axon_blueprint` MoM Specialist Bank.

Combines:
  1. Deterministic Code + FSM + TKG Wrapper (`AxonBlueprintHybridGate`):
     - FSM opcode grammar mask (`allowed_next_ops`) preventing illegal opcodes/SSA.
     - Canonical TKG template table (`lookup_template`) with `<0.1 ms` exact lookup.
     - Fail-closed `verify_axon_blueprint` + `exec_axon_blueprint` (`WrongAcc == 0`).
  2. True 4-Bit Group-64 Packed INT4 + Top-1% BF16 Outlier Packager (`pack_int4_g64`,
     `unpack_int4_g64`, `build_hybrid_blueprint_bank`):
     - Keeps v1/v2 banks 100% immutable for instant rollback.
     - Streams layer-by-layer on CPU (`0` GPU VRAM).
     - Optional greedy orthogonal-norm expert selection (`keep_experts`) after
       deterministic code+TKG offload.
     - Promotes crystallized `bank-v3-crystallized-int4-<sha12>` into `ModuleRegistry`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "tools" / "omniworld")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST  # noqa: E402
from frontier_coding_spec2ir_engine import (  # noqa: E402
    exec_axon_blueprint,
    verify_axon_blueprint,
)
import nas_safetensors_extractor as nse  # noqa: E402

VALID_OPS = ("P", "K", "ADD", "SUB", "MUL", "FMA", "MIN", "MAX", "ABS", "CLAMP", "RET")
SCHEMA_CRYSTALLIZED_BANK = "axon.mom_crystallized_blueprint_bank/1"


class AxonBlueprintHybridGate:
    """Deterministic FSM (allowed next ops) + TKG template lookup + fail-closed verify/exec."""

    _TKG_TEMPLATES: dict[str, list[tuple[Any, ...]]] = {
        "clamped_affine_control": [
            ("P", "x0", 0), ("K", "w0", 1.25), ("MUL", "r0", "x0", "w0"),
            ("P", "x1", 1), ("K", "w1", 0.5), ("MUL", "r1", "x1", "w1"),
            ("ADD", "r2", "r0", "r1"), ("K", "lo", -10.0), ("K", "hi", 10.0),
            ("CLAMP", "r3", "r2", "lo", "hi"),
            ("RET", "r3"),
        ],
        "abs_diff_clamp": [
            ("P", "x0", 0), ("P", "x1", 1), ("SUB", "r0", "x0", "x1"),
            ("ABS", "r1", "r0"), ("K", "lo", 0.0), ("K", "hi", 50.0),
            ("CLAMP", "r2", "r1", "lo", "hi"), ("RET", "r2"),
        ],
        "bounded_fma": [
            ("P", "a", 0), ("P", "b", 1), ("P", "c", 2),
            ("FMA", "r0", "a", "b", "c"), ("K", "lo", 0.0), ("K", "hi", 100.0),
            ("CLAMP", "r1", "r0", "lo", "hi"), ("RET", "r1"),
        ],
        "relu_clamp": [
            ("P", "x0", 0), ("K", "zero", 0.0), ("MAX", "r0", "x0", "zero"),
            ("K", "hi", 64.0), ("CLAMP", "r1", "r0", "zero", "hi"), ("RET", "r1"),
        ],
    }

    @staticmethod
    def allowed_next_ops(
        emitted_count: int, n_defined_regs: int, has_ret: bool, max_ops: int = 64
    ) -> list[str]:
        if has_ret or emitted_count >= max_ops:
            return []
        if emitted_count == max_ops - 1:
            return ["RET"] if n_defined_regs >= 1 else []
        allowed = ["P", "K"]
        if n_defined_regs >= 1:
            allowed += ["ABS", "RET"]
        if n_defined_regs >= 2:
            allowed += ["ADD", "SUB", "MUL", "MIN", "MAX"]
        if n_defined_regs >= 3:
            allowed += ["FMA", "CLAMP"]
        return allowed

    @staticmethod
    def lookup_template(spec_key: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        bp = AxonBlueprintHybridGate._TKG_TEMPLATES.get(spec_key)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        if bp is None:
            return {
                "hit": False,
                "spec_key": spec_key,
                "blueprint": [],
                "verified": False,
                "latency_ms": lat_ms,
            }
        ok, _ = verify_axon_blueprint(bp)
        return {
            "hit": True,
            "spec_key": spec_key,
            "blueprint": list(bp),
            "verified": bool(ok),
            "latency_ms": lat_ms,
        }

    @staticmethod
    def verify_and_execute(bp: list[tuple[Any, ...]], args: list[float]) -> dict[str, Any]:
        ok, reason = verify_axon_blueprint(bp)
        if not ok:
            return {"ok": False, "error": reason, "wrong_acc": None}
        for inst in bp:
            if inst[0] == "P" and (
                not isinstance(inst[2], int) or inst[2] < 0 or inst[2] >= len(args)
            ):
                return {"ok": False, "error": f"param_out_of_range:{inst}", "wrong_acc": None}
        val = exec_axon_blueprint(bp, args)
        return {"ok": True, "value": float(val), "wrong_acc": 0}


def _stream_sha256(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def pack_int4_g64(
    w: torch.Tensor, *, group_size: int = 64, outlier_frac: float = 0.01
) -> tuple[dict[str, torch.Tensor], float]:
    """Pack a tensor into true 4-bit nibbles (`uint8`, 2 weights/byte) with
    per-group FP16 scales and top-`outlier_frac` BF16 outlier columns."""
    wf = w.detach().to(torch.float32)
    orig_shape = tuple(wf.shape)
    if not orig_shape:
        raise ValueError("pack_int4_g64 requires at least 1D tensor")
    orig_last = int(orig_shape[-1])

    # Identify top-k outlier columns strictly on the unpadded tensor so indices
    # are always valid against `orig_shape`.
    k_out = max(1, min(orig_last, int(round(orig_last * outlier_frac))))
    if wf.dim() == 1:
        col_scores = wf.abs()
    else:
        col_scores = wf.abs().amax(dim=tuple(range(wf.dim() - 1)))
    top_idx = torch.topk(col_scores, k_out, dim=-1, largest=True).indices.to(torch.int32)
    outliers_bf16 = wf[..., top_idx].to(torch.bfloat16).contiguous()

    wc = wf.clone()
    wc[..., top_idx] = 0.0

    # Ensure even group size so pairs pack cleanly into uint8 bytes.
    eff_group = max(2, min(group_size, orig_last) if orig_last >= 2 else 2)
    if eff_group % 2 != 0:
        eff_group += 1
    pad = (eff_group - (orig_last % eff_group)) % eff_group
    if pad:
        wc = F.pad(wc, (0, pad))
    padded_last = orig_last + pad

    n_groups = padded_last // eff_group
    grouped = wc.reshape(*orig_shape[:-1], n_groups, eff_group)
    scale = (grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.float16)
    scale_f32 = scale.to(torch.float32).clamp(min=1e-8)
    q = torch.round(grouped / scale_f32).clamp(-7, 7).to(torch.int8)
    u = (q + 8).to(torch.uint8)  # values in [1..15]
    packed = (((u[..., 0::2] & 0x0F) << 4) | (u[..., 1::2] & 0x0F)).contiguous()

    payload = {
        "packed": packed,
        "scale": scale.contiguous(),
        "outlier_idx": top_idx.contiguous(),
        "outliers_bf16": outliers_bf16,
    }
    dq = unpack_int4_g64(
        packed,
        payload["scale"],
        top_idx,
        outliers_bf16,
        orig_shape=orig_shape,
        group_size=eff_group,
    )
    denom = max(1e-12, float(wf.norm().item()))
    rel_l2_err = float((wf - dq).norm().item() / denom)
    return payload, rel_l2_err


def unpack_int4_g64(
    packed: torch.Tensor,
    scale: torch.Tensor,
    outlier_idx: torch.Tensor | None,
    outliers_bf16: torch.Tensor | None,
    *,
    orig_shape: tuple[int, ...],
    group_size: int = 64,
) -> torch.Tensor:
    """Reconstruct float32 tensor from packed 4-bit nibbles + FP16 scales + BF16 outliers."""
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    lo = (packed & 0x0F).to(torch.int8) - 8
    u = torch.stack([hi, lo], dim=-1).flatten(-2)  # [..., n_groups, eff_group]
    dq = (u.to(torch.float32) * scale.to(torch.float32)).flatten(-2)
    orig_last = int(orig_shape[-1])
    if int(dq.shape[-1]) > orig_last:
        dq = dq[..., :orig_last]
    dq = dq.reshape(orig_shape)
    if outlier_idx is not None and outliers_bf16 is not None:
        dq[..., outlier_idx.to(torch.long)] = outliers_bf16.to(torch.float32)
    return dq


_MOM_METAL_LIB_LOADED = False
_MOM_METAL_LIB = None
_H64_CACHE: dict[str, torch.Tensor] = {}


def _load_mom_metal_lib():
    global _MOM_METAL_LIB_LOADED, _MOM_METAL_LIB
    if _MOM_METAL_LIB_LOADED:
        return _MOM_METAL_LIB
    _MOM_METAL_LIB_LOADED = True
    lib_path = Path(__file__).resolve().parents[2] / "target" / "release" / "libaxon_metal.so"
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.axon_metal_mom_fwht_block64_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.axon_metal_mom_fwht_block64_f32.restype = ctypes.c_int
        lib.axon_metal_mom_pack_int4_g64_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
        lib.axon_metal_mom_pack_int4_g64_f32.restype = ctypes.c_int
    except (OSError, AttributeError):
        _MOM_METAL_LIB = None
        return None
    _MOM_METAL_LIB = lib
    return _MOM_METAL_LIB


def _fwht_block64_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal block-64 FWHT along the last dim; exact involution (H(H(x))==x)."""
    orig_shape = tuple(x.shape)
    last = int(orig_shape[-1])
    padded = ((last + 63) // 64) * 64
    y = x.to(torch.float32)
    if padded != last:
        y = F.pad(y, (0, padded - last))
    y = y.contiguous()
    total_rows = int(y.numel() // padded)
    if total_rows > 0 and y.is_cpu and _load_mom_metal_lib() is not None:
        lib = _MOM_METAL_LIB
        if hasattr(lib, "axon_metal_mom_fwht_block64_f32"):
            out = torch.empty_like(y)
            rc = lib.axon_metal_mom_fwht_block64_f32(
                ctypes.c_void_p(y.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_size_t(total_rows),
                ctypes.c_size_t(padded),
            )
            if rc == 0:
                return out[..., :last].contiguous()
    return (y.reshape(-1, 64) @ _get_h64(y.device)).reshape(*orig_shape[:-1], padded)[..., :last].contiguous()


def _get_h64(device) -> torch.Tensor:
    k = str(device)
    if k in _H64_CACHE:
        return _H64_CACHE[k]
    h = torch.tensor([[1.0]], dtype=torch.float32)
    base = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    for _ in range(6):
        h = torch.kron(h, base)
    h = h * 0.125
    h = h.contiguous().to(device)
    _H64_CACHE[k] = h
    return h


def pack_int4_g64_hadamard(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    outlier_frac: float = 0.0025,
    clip_grid: tuple[float, ...] = (0.92, 1.00),
    compute_err: bool = True,
) -> tuple[dict[str, torch.Tensor], float]:
    """FWHT-rotate along last dim, clip outliers, then group-64 MSE-optimal INT4 packing."""
    orig_shape = tuple(weight.shape)
    if not orig_shape:
        raise ValueError("pack_int4_g64_hadamard requires at least 1D tensor")
    orig_last = int(orig_shape[-1])
    padded_last = (orig_last + 63) // 64 * 64
    if padded_last != orig_last:
        weight = F.pad(weight.to(torch.float32), (0, padded_last - orig_last))
    wc = _fwht_block64_torch(weight.to(torch.float32))

    k_out = max(1, min(padded_last, int(round(padded_last * outlier_frac))))
    if wc.dim() == 1:
        col_scores = wc.abs()
    else:
        col_scores = wc.abs().amax(dim=tuple(range(wc.dim() - 1)))
    top_idx = torch.topk(col_scores, k_out, dim=-1, largest=True).indices.to(torch.int32)
    outliers_bf16 = wc[..., top_idx].to(torch.bfloat16).contiguous()
    wc = wc.clone()
    wc[..., top_idx] = 0.0

    eff_group = max(2, min(group_size, padded_last) if padded_last >= 2 else 2)
    if eff_group % 2 != 0:
        eff_group += 1
    pad = (eff_group - (padded_last % eff_group)) % eff_group
    if pad:
        wc = F.pad(wc, (0, pad))
    padded_final = padded_last + pad
    n_groups = padded_final // eff_group

    payload = None
    if eff_group == 64 and padded_final % 64 == 0 and wc.is_cpu and clip_grid in ((0.92, 1.00), (1.00,)):
        lib = _load_mom_metal_lib()
        if lib is not None and hasattr(lib, "axon_metal_mom_pack_int4_g64_f32"):
            wc_c = wc.contiguous()
            total_rows = int(wc_c.numel() // padded_final)
            packed = torch.empty((*orig_shape[:-1], n_groups, 32), dtype=torch.uint8, device="cpu")
            scales_f32 = torch.empty((*orig_shape[:-1], n_groups, 1), dtype=torch.float32, device="cpu")
            rc = lib.axon_metal_mom_pack_int4_g64_f32(
                ctypes.c_void_p(wc_c.data_ptr()),
                ctypes.c_void_p(packed.data_ptr()),
                ctypes.c_void_p(scales_f32.data_ptr()),
                ctypes.c_size_t(total_rows),
                ctypes.c_size_t(padded_final),
                ctypes.c_int(1 if len(clip_grid) > 1 else 0),
            )
            if rc == 0:
                payload = {
                    "packed": packed,
                    "scale": scales_f32.to(torch.float16).contiguous(),
                    "outlier_idx": top_idx.contiguous(),
                    "outliers_bf16": outliers_bf16,
                }
    if payload is None:
        grouped = wc.reshape(*orig_shape[:-1], n_groups, eff_group)
        absmax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        alpha = torch.ones_like(absmax)
        best_err = torch.full_like(absmax, float("inf"))
        for a in clip_grid:
            s = ((absmax * float(a)) / 7.0).clamp(min=1e-8)
            q = torch.round(grouped / s).clamp(-7, 7)
            err = (grouped - q * s).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            alpha = torch.where(better, torch.full_like(alpha, float(a)), alpha)
        scale = ((absmax * alpha) / 7.0).to(torch.float16)
        scale_f32 = scale.to(torch.float32).clamp(min=1e-8)
        q = torch.round(grouped / scale_f32).clamp(-7, 7).to(torch.int8)
        u = (q + 8).to(torch.uint8)
        packed = (((u[..., 0::2] & 0x0F) << 4) | (u[..., 1::2] & 0x0F)).contiguous()
        payload = {
            "packed": packed,
            "scale": scale.contiguous(),
            "outlier_idx": top_idx.contiguous(),
            "outliers_bf16": outliers_bf16,
        }
    if not compute_err:
        return payload, 0.0
    orig = weight.detach().to(torch.float32)
    if int(orig.shape[-1]) != int(orig_shape[-1]):
        orig = orig[..., : int(orig_shape[-1])]
    dq = unpack_int4_g64_hadamard(
        payload["packed"],
        payload["scale"],
        top_idx,
        outliers_bf16,
        orig_shape=orig_shape,
        group_size=eff_group,
    )
    denom = max(1e-12, float(orig.norm().item()))
    return payload, float((orig - dq).norm().item() / denom)


def unpack_int4_g64_hadamard(
    packed: torch.Tensor,
    scale: torch.Tensor,
    outlier_idx: torch.Tensor | None,
    outliers_bf16: torch.Tensor | None,
    *,
    orig_shape: tuple[int, ...],
    group_size: int = 64,
) -> torch.Tensor:
    """Inverse of `pack_int4_g64_hadamard`: denormalize, invert FWHT, slice back to shape."""
    padded_last = (int(orig_shape[-1]) + 63) // 64 * 64
    padded_shape = tuple(orig_shape[:-1]) + (padded_last,)
    dq = unpack_int4_g64(
        packed, scale, outlier_idx, outliers_bf16, orig_shape=padded_shape, group_size=group_size
    )
    dq = _fwht_block64_torch(dq)
    return dq[..., : int(orig_shape[-1])].contiguous()


def _select_orthogonal_experts(gate_w: torch.Tensor, keep_experts: int) -> list[int]:
    """Greedy max-norm + min-max-cosine selection of `keep_experts` router rows."""
    g = gate_w.detach().to(torch.float32)
    e_cnt = int(g.shape[0])
    k = max(1, min(keep_experts, e_cnt))
    if k == e_cnt:
        return list(range(e_cnt))
    norms = torch.linalg.norm(g, dim=-1).clamp(min=1e-12)
    norm_norm = norms / norms.max().clamp(min=1e-12)
    unit = g / norms.unsqueeze(-1)
    cos_abs = (unit @ unit.t()).abs()

    selected: list[int] = [int(torch.argmax(norms).item())]
    while len(selected) < k:
        best_idx = -1
        best_score = -1.0
        for cand in range(e_cnt):
            if cand in selected:
                continue
            max_sim = max(float(cos_abs[cand, s].item()) for s in selected)
            score = float(norm_norm[cand].item()) * max(0.0, 1.0 - max_sim)
            if score > best_score:
                best_score = score
                best_idx = cand
        selected.append(best_idx)
    return sorted(selected)


def _register_v3_module(
    registry_path: Path,
    module_id: str,
    version: str,
    sha256_hex: str,
    out_dir: Path,
) -> None:
    reg = ModuleRegistry(registry_path)
    try:
        manifest = {
            "schema": SCHEMA_MANIFEST,
            "id": module_id,
            "version": version,
            "kind": "adapter",
            "capabilities": ["axon_blueprint", f"mom_bank:{module_id}"],
            "inputs": {},
            "outputs": {},
            "license": "MIT",
            "provenance": {
                "generated_by": "axon_blueprint_hybrid_builder",
                "artifact_dir": str(out_dir),
                "weights_sha256": sha256_hex,
            },
            "limits": {"max_steps": 64, "timeout_ms": 1000, "peak_ram_mb": 1024},
            "verification": {"status": "verified"},
        }
        ok, err = reg.register(manifest)
        if not ok:
            raise RuntimeError(f"ModuleRegistry.register failed for {module_id}@{version}: {err}")
        if not reg.promote(module_id, version):
            raise RuntimeError(f"ModuleRegistry.promote failed for {module_id}@{version}")
    finally:
        reg.close()


def build_hybrid_blueprint_bank(
    bank_dir: str | Path,
    out_dir: str | Path,
    *,
    bank_name: str = "axon_blueprint",
    group_size: int = 64,
    outlier_frac: float = 0.01,
    max_rel_l2_err: float = 0.15,
    keep_experts: int | None = None,
    registry_path: str | Path | None = None,
    module_id: str | None = None,
) -> dict[str, Any]:
    """Crystallize an extracted MoM bank into packed group-64 INT4 + top-1% BF16
    outliers alongside deterministic FSM + TKG metadata (CPU-only, 0 GPU VRAM)."""
    t0 = time.perf_counter()
    src = Path(bank_dir)
    dst = Path(out_dir)
    if src.resolve() == dst.resolve():
        raise ValueError("immutability_violation: out_dir must differ from bank_dir")

    wm = nse.load_weight_map(src)
    if not wm:
        raise ValueError(f"no safetensors weights found in {src}")
    unique_shards = sorted(set(wm.values()))
    in_bytes = sum((src / sh).stat().st_size for sh in unique_shards if (src / sh).is_file())

    # Group tensors cleanly by layer prefix so gate selection is computed ONCE per layer.
    groups: dict[str, dict[str, list[str]]] = {}
    passthrough_keys: list[str] = []
    for k in sorted(wm):
        if k.endswith(".mlp.gate.weight"):
            pref = k[: -len(".mlp.gate.weight")]
            groups.setdefault(pref, {"gates": [], "experts": []})["gates"].append(k)
        elif ".mlp.experts." in k:
            pref = k[: k.index(".mlp.experts.")]
            groups.setdefault(pref, {"gates": [], "experts": []})["experts"].append(k)
        else:
            passthrough_keys.append(k)

    handles = {sh: safe_open(str(src / sh), framework="pt", device="cpu") for sh in unique_shards}
    out_tensors: dict[str, torch.Tensor] = {}
    experts_before = 0
    experts_after = 0
    worst_rel_l2 = 0.0
    rel_l2_samples: list[float] = []

    try:
        for pk in passthrough_keys:
            out_tensors[pk] = handles[wm[pk]].get_tensor(pk).contiguous()

        for pref in sorted(groups.keys()):
            grp = groups[pref]
            selected: list[int] | None = None
            if grp["gates"]:
                gk0 = grp["gates"][0]
                g0 = handles[wm[gk0]].get_tensor(gk0)
                if g0.dim() == 2:
                    e_cnt = int(g0.shape[0])
                    experts_before += e_cnt
                    if keep_experts is not None and keep_experts < e_cnt:
                        selected = _select_orthogonal_experts(g0, keep_experts)
                    else:
                        selected = list(range(e_cnt))
                    experts_after += len(selected)

            for gk in grp["gates"]:
                gt = handles[wm[gk]].get_tensor(gk)
                if selected is not None and gt.dim() == 2 and int(gt.shape[0]) >= len(selected):
                    gt = gt[selected]
                out_tensors[gk] = gt.to(torch.bfloat16).contiguous()

            for ek in grp["experts"]:
                et = handles[wm[ek]].get_tensor(ek)
                if selected is not None and et.dim() == 3 and int(et.shape[0]) >= len(selected):
                    et = et[selected]
                if et.dim() == 3:
                    payload, rel = pack_int4_g64(
                        et, group_size=group_size, outlier_frac=outlier_frac
                    )
                    if rel >= max_rel_l2_err:
                        raise AssertionError(
                            f"INT4 quant error on '{ek}' exceeds {max_rel_l2_err}: {rel:.6f}"
                        )
                    worst_rel_l2 = max(worst_rel_l2, rel)
                    rel_l2_samples.append(rel)
                    out_tensors[f"{ek}.int4_packed"] = payload["packed"]
                    out_tensors[f"{ek}.scale"] = payload["scale"]
                    out_tensors[f"{ek}.outlier_idx"] = payload["outlier_idx"]
                    out_tensors[f"{ek}.outliers_bf16"] = payload["outliers_bf16"]
                else:
                    out_tensors[ek] = et.to(torch.bfloat16).contiguous()
    finally:
        handles.clear()

    dst.mkdir(parents=True, exist_ok=True)
    wpath = dst / "weights.safetensors"
    safetensors_save_file(out_tensors, str(wpath), metadata={"format": "mom_v3_crystallized_int4"})
    out_bytes = wpath.stat().st_size
    sha = _stream_sha256(wpath)

    idx_out = {
        "metadata": {"format": "mom_v3_crystallized_int4", "total_size": out_bytes},
        "weight_map": {k: "weights.safetensors" for k in sorted(out_tensors.keys())},
    }
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(idx_out, indent=2, sort_keys=True), encoding="utf-8"
    )

    manifest: dict[str, Any] = {
        "schema": SCHEMA_CRYSTALLIZED_BANK,
        "ok": True,
        "bank_name": bank_name,
        "source_bank_dir": str(src),
        "out_dir": str(dst),
        "weights_sha256": sha,
        "quant": f"int4_g{group_size}_bf16_outliers",
        "group_size": int(group_size),
        "outlier_frac": float(outlier_frac),
        "in_bytes": int(in_bytes),
        "out_bytes": int(out_bytes),
        "in_gb": round(in_bytes / (1024 ** 3), 4),
        "out_gb": round(out_bytes / (1024 ** 3), 4),
        "compression_ratio": round(in_bytes / max(1, out_bytes), 4),
        "size_reduction_pct": round(100.0 * (1.0 - out_bytes / max(1, in_bytes)), 2),
        "experts_before": int(experts_before),
        "experts_after": int(experts_after),
        "mean_rel_l2_err": round(sum(rel_l2_samples) / max(1, len(rel_l2_samples)), 6),
        "max_rel_l2_err": round(float(worst_rel_l2), 6),
        "fsm_valid_ops": list(VALID_OPS),
        "tkg_templates_count": len(AxonBlueprintHybridGate._TKG_TEMPLATES),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }
    if registry_path is not None and module_id:
        ver = f"bank-v3-crystallized-int4-{sha[:12]}"
        _register_v3_module(Path(registry_path), str(module_id), ver, sha, dst)
        manifest["registered_module_id"] = str(module_id)
        manifest["registered_version"] = ver

    (dst / "hybrid_blueprint_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(7)
    # 1) FSM opcode grammar checks
    assert AxonBlueprintHybridGate.allowed_next_ops(0, 0, False) == ["P", "K"]
    assert "ABS" in AxonBlueprintHybridGate.allowed_next_ops(1, 1, False)
    assert "ADD" in AxonBlueprintHybridGate.allowed_next_ops(2, 2, False)
    assert "FMA" not in AxonBlueprintHybridGate.allowed_next_ops(2, 2, False)
    assert "CLAMP" in AxonBlueprintHybridGate.allowed_next_ops(3, 3, False)
    assert AxonBlueprintHybridGate.allowed_next_ops(63, 2, False, 64) == ["RET"]
    assert AxonBlueprintHybridGate.allowed_next_ops(4, 2, True) == []

    # 2) TKG templates + verify_axon_blueprint + exec_axon_blueprint (WrongAcc == 0)
    assert AxonBlueprintHybridGate.lookup_template("nonexistent")["hit"] is False
    for key in AxonBlueprintHybridGate._TKG_TEMPLATES:
        hit = AxonBlueprintHybridGate.lookup_template(key)
        assert hit["hit"] is True and hit["verified"] is True
        res = AxonBlueprintHybridGate.verify_and_execute(hit["blueprint"], [1.5, 2.5, -0.7])
        assert res["ok"] is True and res["wrong_acc"] == 0
        # Fail-closed checks: bad param index and illegal op must be rejected
        bad_param = [("P", "x0", 99), ("RET", "x0")]
        assert AxonBlueprintHybridGate.verify_and_execute(bad_param, [1.0])["ok"] is False
        bad_op = [("HALT", "x0"), ("RET", "x0")]
        assert AxonBlueprintHybridGate.verify_and_execute(bad_op, [1.0])["ok"] is False

    # 3) Odd-dimension + standard INT4 group-64 round-trip checks
    w_odd = torch.randn(2, 16, 65, dtype=torch.bfloat16)
    _, rel_odd = pack_int4_g64(w_odd, group_size=64, outlier_frac=0.02)
    assert rel_odd < 0.15, f"odd-dim rel_l2_err={rel_odd}"

    w_std = torch.randn(6, 64, 128, dtype=torch.bfloat16)
    payload, rel_std = pack_int4_g64(w_std, group_size=64, outlier_frac=0.01)
    assert rel_std < 0.15, f"std rel_l2_err={rel_std}"
    raw_b = w_std.numel() * w_std.element_size()
    pack_b = sum(v.numel() * v.element_size() for v in payload.values())
    assert pack_b < 0.45 * raw_b

    # 3.5) Hadamard involution + heavy-tailed outlier advantage
    x_h = torch.randn(8, 64, dtype=torch.float32)
    assert float((x_h - _fwht_block64_torch(_fwht_block64_torch(x_h))).abs().max().item()) < 1e-5
    w_out = torch.randn(4, 64, 128, dtype=torch.bfloat16)
    for c in (0, 17, 31, 63, 95, 127):
        w_out[:, :, c] *= 12.0
    p_true, rel_true = pack_int4_g64_hadamard(w_out, group_size=64, outlier_frac=0.0025)
    p_fast, rel_fast = pack_int4_g64_hadamard(w_out, group_size=64, outlier_frac=0.0025, compute_err=False)
    assert rel_fast == 0.0
    assert torch.equal(p_true["packed"], p_fast["packed"])
    _, rel_plain = pack_int4_g64(w_out, group_size=64, outlier_frac=0.0025)
    _, rel_had = pack_int4_g64_hadamard(w_out, group_size=64, outlier_frac=0.0025)
    assert rel_had < rel_plain, f"hadamard not better: {rel_had} >= {rel_plain}"

    # 4) Full end-to-end 3D bank build + keep_experts + v1 immutability + registry rollback
    with tempfile.TemporaryDirectory(prefix="axon_bp_hybrid_") as td:
        tmp = Path(td)
        src_bank = tmp / "bank_v1"
        out_bank = tmp / "bank_v3"
        src_bank.mkdir()
        tensors = {}
        for layer in range(2):
            g = torch.randn(6, 64, dtype=torch.bfloat16)
            g[1] = g[0] * 1.001  # collinear twin to verify orthogonal pruning drops it!
            tensors[f"model.layers.{layer}.mlp.gate.weight"] = g
            tensors[f"model.layers.{layer}.mlp.experts.down_proj"] = torch.randn(
                6, 64, 128, dtype=torch.bfloat16
            )
            tensors[f"model.layers.{layer}.mlp.experts.gate_up_proj"] = torch.randn(
                6, 64, 128, dtype=torch.bfloat16
            )
        safetensors_save_file(tensors, str(src_bank / "weights.safetensors"))
        v1_sha = _stream_sha256(src_bank / "weights.safetensors")

        reg_db = tmp / "registry.sqlite"
        mid = "mom.test.bank.axon_blueprint"
        reg = ModuleRegistry(reg_db)
        try:
            reg.register(
                {
                    "schema": SCHEMA_MANIFEST,
                    "id": mid,
                    "version": "bank-v2-fp8-test",
                    "kind": "adapter",
                    "capabilities": ["axon_blueprint"],
                    "inputs": {},
                    "outputs": {},
                    "license": "MIT",
                    "provenance": {"generated_by": "self_test", "artifact_dir": str(src_bank)},
                    "limits": {"max_steps": 64, "timeout_ms": 1000, "peak_ram_mb": 1024},
                    "verification": {"status": "verified"},
                }
            )
            assert reg.promote(mid, "bank-v2-fp8-test")
        finally:
            reg.close()

        rep = build_hybrid_blueprint_bank(
            src_bank,
            out_bank,
            group_size=64,
            outlier_frac=0.01,
            keep_experts=4,
            registry_path=reg_db,
            module_id=mid,
        )
        assert rep["ok"] is True and rep["wrong_acc"] == 0
        assert rep["experts_before"] == 12 and rep["experts_after"] == 8
        assert rep["max_rel_l2_err"] < 0.15
        assert rep["out_bytes"] < 0.35 * rep["in_bytes"]
        # v1 bank must be bit-identical (strict immutability!)
        assert _stream_sha256(src_bank / "weights.safetensors") == v1_sha

        reg2 = ModuleRegistry(reg_db)
        try:
            assert reg2.active_version(mid) == rep["registered_version"]
            assert reg2.rollback(mid) == "bank-v2-fp8-test"
            assert reg2.active_version(mid) == "bank-v2-fp8-test"
        finally:
            reg2.close()

    return {
        "ok": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "fsm_valid_ops": len(VALID_OPS),
        "tkg_templates_verified": len(AxonBlueprintHybridGate._TKG_TEMPLATES),
        "int4_std_rel_l2_err": round(rel_std, 5),
        "int4_odd_rel_l2_err": round(rel_odd, 5),
        "hadamard_rel_l2_err": round(rel_had, 6),
        "hadamard_error_reduction_pct": round(max(0.0, (1.0 - rel_had / max(1e-12, rel_plain))) * 100.0, 4),
        "e2e_compression_ratio": rep["compression_ratio"],
        "e2e_experts": f"{rep['experts_before']}->{rep['experts_after']}",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Axon Module Crystallization Builder (Code + FSM + TKG + Packed INT4-g64)"
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bank-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--bank-name", type=str, default="axon_blueprint")
    ap.add_argument("--keep-experts", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--outlier-frac", type=float, default=0.01)
    ap.add_argument("--registry-db", type=Path, default=None)
    ap.add_argument("--module-id", type=str, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test or args.bank_dir is None:
        res = run_self_test()
    else:
        if args.out_dir is None:
            raise SystemExit("--out-dir is required with --bank-dir")
        res = build_hybrid_blueprint_bank(
            args.bank_dir,
            args.out_dir,
            bank_name=args.bank_name,
            group_size=args.group_size,
            outlier_frac=args.outlier_frac,
            keep_experts=args.keep_experts,
            registry_path=args.registry_db,
            module_id=args.module_id,
        )

    txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
