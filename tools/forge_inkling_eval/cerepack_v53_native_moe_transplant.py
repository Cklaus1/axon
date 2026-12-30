#!/usr/bin/env python3
"""CerePack v5.3 Physical L32..L39 Frontier MoM Expert Transplant (CPU-only).

De-quantizes `chimera-4family-coding-superbank-16e` (int4_g64 + BF16 outliers + 2048-dim bridge),
packs transplanted experts into exact CerePack NVFP4 W4A16 format (`quantize_nvfp4_block16`),
replaces the top redundant `replace_id` expert slots in `L32..L39` on top of `v5.2` NVFP4 MTP-0,
applies norm-preserving bounded-KL router blending (`alpha`), and refreshes `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cerepack_v51_physical_transplant import scan_l32_l39_router_redundancy  # noqa: E402
from cerepack_v52_nvfp4_mtp_quantizer import (  # noqa: E402
    _cosine_sim,
    dequantize_nvfp4_block16,
    quantize_nvfp4_block16,
)
from cerepack_v5_stager import recompute_manifest  # noqa: E402

DEFAULT_V52_SRC = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v52-mtp-nvfp4-staged")
DEFAULT_V53_DST = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v53-mom-transplant-staged")
DEFAULT_CHIMERA = Path("/mnt/nas/Models/axon-extracted/chimera-4family-coding-superbank-16e")
DEFAULT_REPORT = Path("/var/lib/axon-forge/telemetry/CEREPACK_V53_MOM_TRANSPLANT_REPORT.json")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def dequantize_chimera_int4_g64(
    packed_u8: Any,
    scale_fp16: Any,
    outlier_idx: Any,
    outliers_bf16: Any,
) -> Any:
    """Unpack int4_g64 [E, M, G, 32] + scale_fp16 [E, M, G, 1] + BF16 outliers -> F32 [E, M, G*64]."""
    import torch

    p = packed_u8.to(dtype=torch.int16, device="cpu")
    e, m, g, half_grp = [int(x) for x in p.shape]
    if half_grp != 32:
        raise ValueError(f"Expected int4_g64 last dim 32, got {half_grp}")
    lo = (p & 0x0F) - 8
    hi = ((p >> 4) & 0x0F) - 8
    unpacked = torch.empty((e, m, g, 64), dtype=torch.float32)
    unpacked[..., 0::2] = lo.to(torch.float32)
    unpacked[..., 1::2] = hi.to(torch.float32)
    w = (unpacked * scale_fp16.to(dtype=torch.float32, device="cpu")).reshape(e, m, g * 64)
    if outlier_idx is not None and outliers_bf16 is not None and int(outlier_idx.numel()) > 0:
        idx = outlier_idx.to(dtype=torch.long, device="cpu")
        w[:, :, idx] = outliers_bf16.to(dtype=torch.float32, device="cpu")
    return w


def apply_closed_form_2048_bridge(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    in_a: Any,
    in_b: Any,
    out_a: Any,
    out_b: Any,
    *,
    target_i: int = 512,
) -> tuple[Any, Any, Any]:
    """Closed-form 2048-dim bridge projection: P_in = in_a @ in_b [2048, D], P_out = out_a @ out_b [D, 2048]."""
    import torch

    p_in = in_a.float() @ in_b.float()    # [2048, D_donor]
    p_out = out_a.float() @ out_b.float()  # [D_donor, 2048]
    wg = w_gate.float() @ p_in.T           # [I_donor, 2048]
    wu = w_up.float() @ p_in.T             # [I_donor, 2048]
    wd = p_out.T @ w_down.float()          # [2048, I_donor]

    i_cur = int(wg.shape[0])
    if i_cur > target_i:
        importance = wg.norm(dim=1) + wu.norm(dim=1) + wd.norm(dim=0)
        keep = torch.topk(importance, k=target_i, largest=True, sorted=True).indices
        wg, wu, wd = wg[keep, :], wu[keep, :], wd[:, keep]
    elif i_cur < target_i:
        pad = target_i - i_cur
        wg = torch.cat([wg, torch.zeros((pad, wg.shape[1]), dtype=torch.float32)], dim=0)
        wu = torch.cat([wu, torch.zeros((pad, wu.shape[1]), dtype=torch.float32)], dim=0)
        wd = torch.cat([wd, torch.zeros((wd.shape[0], pad), dtype=torch.float32)], dim=1)
    return wg.contiguous(), wu.contiguous(), wd.contiguous()


def frobenius_norm_match(
    donor_w: Any, orig_q_u8: Any, orig_scale_e4m3: Any, orig_global_f32: Any, *, gain: float = 1.0
) -> Any:
    """Scale a donor weight to exactly match the Frobenius norm of the replaced NVFP4 expert (residual-shock guard)."""
    orig_w = dequantize_nvfp4_block16(orig_q_u8, orig_scale_e4m3, float(orig_global_f32.item()))
    orig_norm = float(orig_w.float().norm().item())
    donor_norm = max(float(donor_w.float().norm().item()), 1e-12)
    return (donor_w.float() * ((orig_norm * gain) / donor_norm)).to(donor_w.dtype)


def blend_router_row_bounded_kl(
    orig_row: Any, donor_row: Any, *, alpha: float = 0.0, cold_scale: float = 0.15
) -> Any:
    """Norm-preserving bounded trust-region blend of a router gate row.

    `alpha <= 0.0` (cold-start safe default) starts the replaced slot cold at `cold_scale`.
    `alpha > 0.0` performs the norm-preserving bounded-KL blend.
    """
    import torch

    if alpha <= 0.0:
        return (orig_row.float() * cold_scale).to(orig_row.dtype)
    o = orig_row.float()
    d = donor_row.float()
    o_norm = float(o.norm().item())
    d_norm = float(d.norm().item())
    if o_norm <= 1e-12 or d_norm <= 1e-12:
        return orig_row.clone()
    d_scaled = d * (o_norm / d_norm)
    blended = (1.0 - alpha) * o + alpha * d_scaled
    b_norm = float(blended.norm().item())
    if b_norm > 1e-12:
        blended = blended * (o_norm / b_norm)
    return blended.to(orig_row.dtype)


def stage_v53_frontier_mom_transplant(
    src_v52_dir: Path,
    dst_v53_dir: Path,
    chimera_dir: Path,
    *,
    max_slots_per_layer: int = 4,
    router_alpha: float = 0.0,
    gain: float = 1.0,
    router_cold_scale: float = 0.15,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not src_v52_dir.is_dir():
        return {"ok": False, "wrong_acc": 1, "reason": "src_missing"}
    if src_v52_dir.resolve() == dst_v53_dir.resolve():
        return {"ok": False, "wrong_acc": 1, "reason": "refuse_inplace_mutation"}
    chimera_sf = chimera_dir / "weights.safetensors"
    if not chimera_sf.is_file():
        return {"ok": False, "wrong_acc": 1, "reason": "chimera_weights_missing"}

    scan = scan_l32_l39_router_redundancy(src_v52_dir, top_k_per_layer=max_slots_per_layer, min_cos=0.50)
    layer_slots: dict[int, list[int]] = {
        int(k[1:]): [p["replace_id"] for p in pairs[:max_slots_per_layer]]
        for k, pairs in sorted(scan["pairs_by_layer"].items())
        if pairs
    }
    if dry_run:
        return {
            "schema": "axon.forge.cerepack_v53_native_moe_transplant/1",
            "ok": True,
            "wrong_acc": 0,
            "dry_run": True,
            "planned_slots": sum(len(v) for v in layer_slots.values()),
            "layer_slots": {f"L{k}": v for k, v in sorted(layer_slots.items())},
        }

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    # 1. Dequantize chimera-4family-coding-superbank-16e (16 fused frontier experts at exact 2048/512 geometry)
    with safe_open(str(chimera_sf), framework="pt", device="cpu") as csf:
        gu_all = dequantize_chimera_int4_g64(
            csf.get_tensor("model.layers.32.mlp.experts.gate_up_proj.int4_packed"),
            csf.get_tensor("model.layers.32.mlp.experts.gate_up_proj.scale_fp16"),
            csf.get_tensor("model.layers.32.mlp.experts.gate_up_proj.outlier_idx"),
            csf.get_tensor("model.layers.32.mlp.experts.gate_up_proj.outliers_bf16"),
        )
        dn_all = dequantize_chimera_int4_g64(
            csf.get_tensor("model.layers.32.mlp.experts.down_proj.int4_packed"),
            csf.get_tensor("model.layers.32.mlp.experts.down_proj.scale_fp16"),
            csf.get_tensor("model.layers.32.mlp.experts.down_proj.outlier_idx"),
            csf.get_tensor("model.layers.32.mlp.experts.down_proj.outliers_bf16"),
        )
        in_a = csf.get_tensor("bridge.layers.32.in_a")
        in_b = csf.get_tensor("bridge.layers.32.in_b")
        out_a = csf.get_tensor("bridge.layers.32.out_a")
        out_b = csf.get_tensor("bridge.layers.32.out_b")
        donor_router = csf.get_tensor("model.layers.32.mlp.gate.weight")

    n_donors = int(gu_all.shape[0])
    # Pre-project & NVFP4-pack all 16 donor experts once (fast!)
    packed_donors: list[dict[str, Any]] = []
    cos_vals: list[float] = []
    for d_idx in range(n_donors):
        wg, wu, wd = apply_closed_form_2048_bridge(
            gu_all[d_idx, :512, :], gu_all[d_idx, 512:, :], dn_all[d_idx],
            in_a, in_b, out_a, out_b, target_i=512,
        )
        gq, gs, gg = quantize_nvfp4_block16(wg)
        uq, us, ug = quantize_nvfp4_block16(wu)
        dq, ds, dg = quantize_nvfp4_block16(wd)
        if d_idx < 4:
            cos_vals.append(_cosine_sim(wg, dequantize_nvfp4_block16(gq, gs, gg)))
            cos_vals.append(_cosine_sim(wd, dequantize_nvfp4_block16(dq, ds, dg)))
        packed_donors.append({
            "gate": (gq, gs, torch.tensor(gg, dtype=torch.float32)),
            "up": (uq, us, torch.tensor(ug, dtype=torch.float32)),
            "down": (dq, ds, torch.tensor(dg, dtype=torch.float32)),
            "f32": {"gate": wg, "up": wu, "down": wd},
            "router": donor_router[d_idx],
        })

    # 2. Identify which shards own the touched L32..L39 experts and routers
    idx_map = json.loads((src_v52_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    touched_shards: set[str] = set()
    for lnum, slots in layer_slots.items():
        rkey = f"model.language_model.layers.{lnum}.mlp.gate.weight"
        if rkey in idx_map:
            touched_shards.add(idx_map[rkey])
        for e in slots:
            ekey = f"model.language_model.layers.{lnum}.mlp.experts.{e}.gate_proj.weight"
            if ekey in idx_map:
                touched_shards.add(idx_map[ekey])

    # 3. Copy metadata via shutil.copy2, hardlink untouched shards
    dst_v53_dir.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src_v52_dir.iterdir()):
        dst_entry = dst_v53_dir / entry.name
        if entry.name in touched_shards or entry.name in ("manifest.json", "manifest.sha256"):
            continue
        if entry.is_dir():
            if dst_entry.exists():
                shutil.rmtree(dst_entry)
            shutil.copytree(entry, dst_entry)
        elif entry.is_file():
            if dst_entry.exists() or dst_entry.is_symlink():
                dst_entry.unlink()
            if entry.suffix == ".safetensors" and entry.stat().st_size > 100 * 1024 * 1024:
                os.link(entry, dst_entry)
            else:
                shutil.copy2(entry, dst_entry)

    # 4. Rewrite only the touched shards in-shape with transplanted NVFP4 experts + norm-preserved router blend
    transplanted = 0
    for sname in sorted(touched_shards):
        tensors: dict[str, Any] = {}
        with safe_open(str(src_v52_dir / sname), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)
        for lnum, slots in layer_slots.items():
            rkey = f"model.language_model.layers.{lnum}.mlp.gate.weight"
            if rkey in tensors:
                rmat = tensors[rkey].clone()
                for s_i, e_id in enumerate(slots):
                    d_row = packed_donors[(lnum * max_slots_per_layer + s_i) % n_donors]["router"]
                    rmat[e_id] = blend_router_row_bounded_kl(
                        rmat[e_id], d_row, alpha=router_alpha, cold_scale=router_cold_scale
                    )
                tensors[rkey] = rmat
            for s_i, e_id in enumerate(slots):
                pref = f"model.language_model.layers.{lnum}.mlp.experts.{e_id}"
                donor = packed_donors[(lnum * max_slots_per_layer + s_i) % n_donors]
                wrote_any = False
                for proj in ("gate", "up", "down"):
                    wkey = f"{pref}.{proj}_proj.weight"
                    if wkey not in tensors:
                        continue
                    q, sc, gl = donor[proj]
                    skey = f"{pref}.{proj}_proj.weight_scale"
                    s2key = f"{pref}.{proj}_proj.weight_scale_2"
                    if skey in tensors and s2key in tensors:
                        matched = frobenius_norm_match(
                            donor["f32"][proj], tensors[wkey], tensors[skey], tensors[s2key], gain=gain
                        )
                        q, sc, gl = quantize_nvfp4_block16(matched)
                    tensors[wkey] = q.clone()
                    tensors[f"{pref}.{proj}_proj.weight_scale"] = sc.clone()
                    tensors[f"{pref}.{proj}_proj.weight_scale_2"] = torch.tensor(float(gl), dtype=torch.float32)
                    wrote_any = True
                if wrote_any and f"{pref}.gate_proj.weight" in tensors:
                    transplanted += 1
        tmp_sf = dst_v53_dir / (sname + ".tmp")
        save_file(tensors, str(tmp_sf), metadata={"format": "pt"})
        os.replace(tmp_sf, dst_v53_dir / sname)

    base_manifest = json.loads((src_v52_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest, msha = recompute_manifest(dst_v53_dir, base_manifest, touched_shards)
    return {
        "schema": "axon.forge.cerepack_v53_native_moe_transplant/1",
        "ok": True,
        "wrong_acc": 0,
        "dry_run": False,
        "src_v52_dir": str(src_v52_dir),
        "dst_v53_dir": str(dst_v53_dir),
        "touched_shards": sorted(touched_shards),
        "transplanted_experts": transplanted,
        "router_alpha": router_alpha,
        "mean_nvfp4_cos": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
        "manifest_sha256": msha,
        "model_hash": manifest["model_hash"],
    }


def _run_self_test() -> dict[str, Any]:
    import torch

    torch.manual_seed(9)
    packed = torch.randint(0, 256, (2, 8, 2, 32), dtype=torch.uint8)
    scale = torch.full((2, 8, 2, 1), 0.1, dtype=torch.float16)
    oidx = torch.tensor([0, 7], dtype=torch.int32)
    ovals = torch.full((2, 8, 2), 3.5, dtype=torch.bfloat16)
    deq = dequantize_chimera_int4_g64(packed, scale, oidx, ovals)
    assert deq.shape == (2, 8, 128) and torch.allclose(deq[:, :, 0], torch.full((2, 8), 3.5), atol=1e-2)

    wg, wu, wd = apply_closed_form_2048_bridge(
        torch.randn(640, 1024), torch.randn(640, 1024), torch.randn(1024, 640),
        torch.randn(2048, 32), torch.randn(32, 1024),
        torch.randn(1024, 32), torch.randn(32, 2048),
        target_i=512,
    )
    assert wg.shape == (512, 2048) and wu.shape == (512, 2048) and wd.shape == (2048, 512)

    orig_row = torch.randn(2048, dtype=torch.bfloat16)
    donor_row = torch.randn(2048, dtype=torch.bfloat16) * 5.0
    cold = blend_router_row_bounded_kl(orig_row, donor_row, alpha=0.0, cold_scale=0.15)
    assert abs(float(cold.float().norm().item()) - 0.15 * float(orig_row.float().norm().item())) < 1e-3
    blended = blend_router_row_bounded_kl(orig_row, donor_row, alpha=0.25)
    assert abs(float(blended.float().norm().item()) - float(orig_row.float().norm().item())) < 0.2

    oq, osc, og = quantize_nvfp4_block16(torch.randn(128, 256))
    match = frobenius_norm_match(torch.randn(128, 256) * 3.0, oq, osc, torch.tensor(og, dtype=torch.float32))
    deq_orig = dequantize_nvfp4_block16(oq, osc, float(og))
    assert abs(float(match.float().norm().item()) - float(deq_orig.float().norm().item())) < 0.02 * float(
        deq_orig.float().norm().item()
    )

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        bad = stage_v53_frontier_mom_transplant(p, p, p)
        assert not bad["ok"] and bad["wrong_acc"] == 1
    return {"ok": True, "wrong_acc": 0, "selftest": "cerepack_v53_native_moe_transplant"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--src", default=str(DEFAULT_V52_SRC))
    ap.add_argument("--dst", default=str(DEFAULT_V53_DST))
    ap.add_argument("--chimera", default=str(DEFAULT_CHIMERA))
    ap.add_argument("--max-slots-per-layer", type=int, default=4)
    ap.add_argument("--router-alpha", type=float, default=0.0)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--router-cold-scale", type=float, default=0.15)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0
    if args.run_live:
        rep = stage_v53_frontier_mom_transplant(
            Path(args.src), Path(args.dst), Path(args.chimera),
            max_slots_per_layer=args.max_slots_per_layer,
            router_alpha=args.router_alpha,
            gain=args.gain,
            router_cold_scale=args.router_cold_scale,
            dry_run=args.dry_run,
        )
        _atomic_write_json(DEFAULT_REPORT, rep)
        print(json.dumps(rep, sort_keys=True))
        return 0 if rep.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
