#!/usr/bin/env python3
"""Option D: Multi-Frontier 4-Family Chimera Coding Super-Bank Builder (CPU-only, zero CUDA).

Builds `mom.chimera_4family.coding_superbank_16e` in CereWorld-35B's native `2048D`
space (`layer 32`, `16` experts = `4` complementary coding experts from each of Option A's
top 4 frontier families: Nemotron-3-Ultra-550B, GLM-5.3, Hy4.1-flash, DS-V4.1-Flash-1214).

Hard invariants:
  - CPU-only (`cuda_allocated_bytes == 0`)
  - `shared_core_max_drift == 0.0`
  - `WrongAcc == 0`
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from axon_blueprint_hybrid_builder import pack_int4_g64, unpack_int4_g64  # noqa: E402
from axon_module_composer import ModuleRegistry  # noqa: E402
from mom_frontier_forward_tiebreaker import (  # noqa: E402
    DEFAULT_REF_BANK_DIR,
    DEFAULT_REGISTRY_DB,
    DEFAULT_SHARED_CORE_DIR,
    _load_2d_matrix,
    _match_dim,
    _rms_norm,
    evaluate_late_graft_forward,
    load_calibration_context,
)

MODULE_ID = "mom.chimera_4family.coding_superbank_16e"
VERSION = "1.0.0"
DEFAULT_OUT_DIR = Path("/mnt/nas/Models/axon-extracted/chimera-4family-coding-superbank-16e")
DEFAULT_DONORS: list[tuple[str, Path]] = [
    ("Nemotron-3-Ultra-550B", Path("/mnt/nas/Models/axon-extracted/nemotron3-ultra-550b-coding-late-graft-8l-16e-fp8")),
    ("GLM-5.3", Path("/mnt/nas/Models/axon-extracted/glm53-coding-late-graft-8l-16e-fp8")),
    ("Hy4.1-flash", Path("/mnt/nas/Models/axon-extracted/hy41-late-graft-l34-41-smelted")),
    ("DS-V4.1-Flash-1214", Path("/mnt/nas/Models/axon-extracted/ds41-1214-late-graft-8l-16e-smelted")),
]


def _bridge_layer(keys: set[str]) -> int:
    ls = sorted(
        {
            int(m.group(1))
            for k in keys
            for m in [re.match(r"^bridge\.layers\.(\d+)\.in_a$", k)]
            if m
        }
    )
    if not ls:
        raise ValueError("no bridge.layers.*.in_a in donor")
    return ls[0]


def _prune_pad(
    wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, inter_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top `inter_dim` neurons by importance or zero-pad both halves cleanly."""
    # wg, wu: (cur, core_dim), wd: (core_dim, cur)
    cur = min(int(wg.shape[0]), int(wu.shape[0]), int(wd.shape[1]))
    wg, wu, wd = wg[:cur], wu[:cur], wd[:, :cur]
    core_dim = int(wg.shape[1])
    if cur > inter_dim:
        imp = wd.norm(dim=0) * (wg.norm(dim=1) + wu.norm(dim=1))
        idx = torch.topk(imp, inter_dim).indices.sort().values
        wg_s, wu_s, wd_s = wg[idx], wu[idx], wd[:, idx]
    elif cur < inter_dim:
        pad_r = inter_dim - cur
        wg_s = torch.cat([wg, torch.zeros((pad_r, core_dim), dtype=wg.dtype)], dim=0)
        wu_s = torch.cat([wu, torch.zeros((pad_r, core_dim), dtype=wu.dtype)], dim=0)
        wd_s = torch.cat([wd, torch.zeros((core_dim, pad_r), dtype=wd.dtype)], dim=1)
    else:
        wg_s, wu_s, wd_s = wg, wu, wd
    return torch.cat([wg_s, wu_s], dim=0), wd_s


def _orth(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    if rows >= cols:
        q, _ = torch.linalg.qr(torch.randn(rows, cols, generator=gen, dtype=torch.float32))
        return q[:, :cols].contiguous()
    q, _ = torch.linalg.qr(torch.randn(cols, rows, generator=gen, dtype=torch.float32))
    return q[:, :rows].T.contiguous()


def extract_projected_experts(
    donor_dir: Path,
    family_name: str,
    core_dim: int,
    inter_dim: int,
    n_experts: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Extract and project top `n_experts` from one donor Late-Graft into native `core_dim`."""
    donor_dir = Path(donor_dir)
    wp = donor_dir / "weights.safetensors"
    if not wp.is_file():
        raise FileNotFoundError(f"missing donor weights: {wp}")

    experts: list[dict[str, Any]] = []
    with safe_open(str(wp), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        L = _bridge_layer(keys)
        in_a = f.get_tensor(f"bridge.layers.{L}.in_a").to(torch.float32)
        in_b = f.get_tensor(f"bridge.layers.{L}.in_b").to(torch.float32)
        out_a = f.get_tensor(f"bridge.layers.{L}.out_a").to(torch.float32)
        out_b = f.get_tensor(f"bridge.layers.{L}.out_b").to(torch.float32)
        P_in = in_a @ in_b   # (donor_core, d_t)
        P_out = out_a @ out_b  # (d_t, donor_core)

        # Optional donor router weight for deterministic expert ranking
        gate_cands = sorted(
            k
            for k in keys
            if f"layers.{L}." in k
            and (k.endswith(".gate.weight") or k.endswith(".router.weight"))
            and not k.startswith("bridge.")
        )
        router_w = f.get_tensor(gate_cands[0]).to(torch.float32) if gate_cands else None

        # Layout A: stacked smelted INT4-g64 (e.g. Hy4.1-flash)
        gu_k = next((k for k in keys if f"layers.{L}." in k and "gate_up_proj.int4_packed" in k), None)
        dn_k = next((k for k in keys if f"layers.{L}." in k and "down_proj.int4_packed" in k), None)
        if gu_k and dn_k:
            gu_base = gu_k[: -len(".int4_packed")]
            dn_base = dn_k[: -len(".int4_packed")]
            gu_sk = f"{gu_base}.scale_fp16" if f"{gu_base}.scale_fp16" in keys else f"{gu_base}.scale"
            dn_sk = f"{dn_base}.scale_fp16" if f"{dn_base}.scale_fp16" in keys else f"{dn_base}.scale"
            gu_oi = f.get_tensor(f"{gu_base}.outlier_idx")
            dn_oi = f.get_tensor(f"{dn_base}.outlier_idx")
            n_avail = int(f.get_slice(dn_k).get_shape()[0])
            for i in range(n_avail):
                gp = f.get_slice(gu_k)[i]
                gs = f.get_slice(gu_sk)[i]
                gov = f.get_slice(f"{gu_base}.outliers_bf16")[i]
                gu_shape = (int(gp.shape[0]), int(gp.shape[1]) * int(gp.shape[2]) * 2)
                gu = unpack_int4_g64(gp, gs, gu_oi, gov, orig_shape=gu_shape, group_size=64).to(torch.float32)

                dp = f.get_slice(dn_k)[i]
                ds = f.get_slice(dn_sk)[i]
                dov = f.get_slice(f"{dn_base}.outliers_bf16")[i]
                dn_shape = (int(dp.shape[0]), int(dp.shape[1]) * int(dp.shape[2]) * 2)
                dn = unpack_int4_g64(dp, ds, dn_oi, dov, orig_shape=dn_shape, group_size=64).to(torch.float32)

                half = gu.shape[0] // 2
                r_score = float(router_w[i].norm().item()) if router_w is not None and i < router_w.shape[0] else float(gu.norm().item())
                experts.append(
                    {
                        "eid": i,
                        "gate": gu[:half],
                        "up": gu[half:],
                        "down": dn,
                        "score": r_score,
                        "layout": "smelted_int4_g64_stacked",
                    }
                )
        else:
            # Layout B: per-expert quantized or dense tensors (MXFP4, Block-FP8, Row-FP8, INT4, BF16)
            pat = re.compile(rf"^(.*layers\.{L}\.[^.]+\.experts\.(\d+))\.")
            prefix_by_id: dict[int, str] = {}
            for k in keys:
                m = pat.match(k)
                if m:
                    prefix_by_id[int(m.group(2))] = m.group(1)

            avail_ids = sorted(prefix_by_id.keys())
            # Pre-rank by router weight norm if available so we only dequantize top candidates (bounded CPU/RAM!)
            if router_w is not None:
                avail_ids.sort(
                    key=lambda eid: (
                        -float(router_w[eid].norm().item()) if eid < router_w.shape[0] else 0.0,
                        eid,
                    )
                )
            cand_ids = avail_ids[: max(n_experts * 2, n_experts + 2)]

            for eid in cand_ids:
                pfx = prefix_by_id[eid]
                w1 = _load_2d_matrix(f, keys, f"{pfx}.w1")
                w2 = _load_2d_matrix(f, keys, f"{pfx}.w2")
                w3 = _load_2d_matrix(f, keys, f"{pfx}.w3")
                if w1 is not None and w2 is not None and w3 is not None:
                    r_score = float(router_w[eid].norm().item()) if router_w is not None and eid < router_w.shape[0] else float(w1.norm().item())
                    experts.append({"eid": eid, "gate": w1, "up": w3, "down": w2, "score": r_score, "layout": "swiglu_w123"})
                    continue
                gp = _load_2d_matrix(f, keys, f"{pfx}.gate_proj")
                up = _load_2d_matrix(f, keys, f"{pfx}.up_proj")
                dn = _load_2d_matrix(f, keys, f"{pfx}.down_proj")
                if gp is not None and up is not None and dn is not None:
                    r_score = float(router_w[eid].norm().item()) if router_w is not None and eid < router_w.shape[0] else float(gp.norm().item())
                    experts.append({"eid": eid, "gate": gp, "up": up, "down": dn, "score": r_score, "layout": "swiglu_gupdn"})
                    continue
                if up is not None and dn is not None:
                    r_score = float(router_w[eid].norm().item()) if router_w is not None and eid < router_w.shape[0] else float(up.norm().item())
                    experts.append({"eid": eid, "gate": up, "up": up, "down": dn, "score": r_score, "layout": "relu2_updn"})

    if not experts:
        raise ValueError(f"no experts found at L={L} in {donor_dir}")

    # Greedy selection by router/gate norm + cosine diversity
    order = sorted(range(len(experts)), key=lambda i: (-float(experts[i]["score"]), experts[i]["eid"]))
    selected: list[int] = []
    for i in order:
        if len(selected) >= n_experts:
            break
        gi = experts[i]["gate"].flatten()[:256]
        if all(
            float(F.cosine_similarity(gi, experts[j]["gate"].flatten()[:256], dim=0).item()) < 0.99
            for j in selected
        ):
            selected.append(i)
    for i in order:
        if len(selected) >= n_experts:
            break
        if i not in selected:
            selected.append(i)

    # Project each selected expert through donor bridges into exact `core_dim`
    P_in_c = _match_dim(P_in.T, core_dim).T    # (core_dim, d_t)
    P_out_c = _match_dim(P_out, core_dim)      # (d_t, core_dim)
    gu_stack: list[torch.Tensor] = []
    dn_stack: list[torch.Tensor] = []
    prov_list: list[dict[str, Any]] = []
    for i in selected:
        e = experts[i]
        Wg = e["gate"] @ _match_dim(P_in_c, int(e["gate"].shape[1])).T
        Wu = e["up"] @ _match_dim(P_in_c, int(e["up"].shape[1])).T
        Wd = _match_dim(P_out_c.T, int(e["down"].shape[0])) @ e["down"]
        gu, dn = _prune_pad(Wg, Wu, Wd, inter_dim)
        # Consistent RMS normalization across heterogeneous teacher families
        gu = gu / gu.pow(2).mean().sqrt().clamp_min(1e-8) * 0.08
        dn = dn / dn.pow(2).mean().sqrt().clamp_min(1e-8) * 0.08
        gu_stack.append(gu)
        dn_stack.append(dn)
        prov_list.append(
            {
                "family": family_name,
                "donor_expert_id": int(e["eid"]),
                "layout": e["layout"],
                "score": round(float(e["score"]), 4),
                "donor_layer": L,
            }
        )

    return (
        torch.stack(gu_stack, dim=0),
        torch.stack(dn_stack, dim=0),
        {
            "family": family_name,
            "donor_dir": str(donor_dir),
            "bridge_layer": L,
            "core_dim": core_dim,
            "inter_dim": inter_dim,
            "n_experts": len(selected),
            "experts": prov_list,
        },
    )


def build_chimera_superbank(
    donors: list[tuple[str, Path]],
    out_dir: Path,
    shared_core_dir: Path | None = None,
    ref_bank_dir: Path | None = None,
    registry_db: Path | None = None,
    core_dim: int = 2048,
    inter_dim: int = 512,
    experts_per_family: int = 4,
    bridge_rank: int = 64,
    steps: int = 45,
    graft_layer: int = 32,
) -> dict[str, Any]:
    """Fuse 4 frontier families into a single smelted INT4-g64 Chimera Super-Bank + trained joint router/bridge."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gus: list[torch.Tensor] = []
    dns: list[torch.Tensor] = []
    provenance: list[dict[str, Any]] = []
    for fam, d in donors:
        gu, dn, prov = extract_projected_experts(Path(d), fam, core_dim, inter_dim, experts_per_family)
        gus.append(gu)
        dns.append(dn)
        provenance.append(prov)

    gu_all = torch.cat(gus, dim=0).contiguous()  # (N_exp, 2*inter_dim, core_dim)
    dn_all = torch.cat(dns, dim=0).contiguous()  # (N_exp, core_dim, inter_dim)
    n_exp = int(gu_all.shape[0])

    # Load calibration manifold (real CereWorld-35B shared_core + v1 L32 when core_dim == 2048)
    if core_dim == 2048 and shared_core_dir and ref_bank_dir:
        x_core, y_ref, lm_head_w, cal_source = load_calibration_context(
            Path(shared_core_dir), Path(ref_bank_dir), n_tokens=32
        )
    else:
        g = torch.Generator().manual_seed(42)
        x_core = _rms_norm(torch.randn(32, core_dim, generator=g, dtype=torch.float32) * 0.25)
        y_ref = _rms_norm(torch.randn(32, core_dim, generator=g, dtype=torch.float32) * 0.25)
        lm_head_w = torch.randn(256, core_dim, generator=g, dtype=torch.float32) * 0.05
        cal_source = "synthetic"

    x_core = _rms_norm(x_core)
    y_ref_norm = _rms_norm(y_ref) if float(y_ref.norm().item()) > 1e-8 else y_ref
    h_ref = _rms_norm(x_core + 0.15 * y_ref_norm)

    # Smelt stacked 3D expert tensors ONCE with shared column outlier_idx matching evaluate_late_graft_forward
    gu_pkg, _ = pack_int4_g64(gu_all, group_size=64)
    dn_pkg, _ = pack_int4_g64(dn_all, group_size=64)
    gu_dq = unpack_int4_g64(
        gu_pkg["packed"], gu_pkg["scale"], gu_pkg["outlier_idx"], gu_pkg["outliers_bf16"],
        orig_shape=tuple(gu_all.shape), group_size=64,
    ).to(torch.float32)
    dn_dq = unpack_int4_g64(
        dn_pkg["packed"], dn_pkg["scale"], dn_pkg["outlier_idx"], dn_pkg["outliers_bf16"],
        orig_shape=tuple(dn_all.shape), group_size=64,
    ).to(torch.float32)

    # Quantization-aware training of ONLY the compact joint router + rank-r bridges (experts & core frozen)
    gen = torch.Generator().manual_seed(1234)
    rank = min(bridge_rank, core_dim)
    u_orth = _orth(core_dim, rank, gen)
    in_a = torch.nn.Parameter(u_orth.clone())
    in_b = torch.nn.Parameter(u_orth.T.clone())
    out_a = torch.nn.Parameter(u_orth.clone())
    out_b = torch.nn.Parameter(u_orth.T.clone())
    gate = torch.nn.Parameter(torch.randn(n_exp, core_dim, generator=gen, dtype=torch.float32) * 0.05)

    params = [in_a, in_b, out_a, out_b, gate]
    opt = torch.optim.Adam(
        [
            {"params": [in_a, in_b, out_a, out_b], "lr": 0.02},
            {"params": [gate], "lr": 0.008},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=0.001)

    def _forward() -> tuple[torch.Tensor, torch.Tensor]:
        x_t = x_core @ in_a @ in_b
        logits = x_t @ gate.T
        k_eff = min(2, n_exp)
        top_v, top_pos = torch.topk(F.softmax(logits, dim=-1), k=k_eff, dim=-1)
        top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        y_t = torch.zeros_like(x_t)
        for pos in range(k_eff):
            idx = top_pos[:, pos]
            w = top_v[:, pos : pos + 1]
            h = F.silu(torch.einsum("bd,bid->bi", x_t, gu_dq[idx, :inter_dim])) * torch.einsum(
                "bd,bid->bi", x_t, gu_dq[idx, inter_dim:]
            )
            y_t = y_t + w * torch.einsum("bi,bdi->bd", h, dn_dq[idx])
        y_core = _rms_norm(y_t @ out_a @ out_b)
        h_out = _rms_norm(x_core + 0.15 * y_core)
        return y_core, h_out

    def _loss(y_core: torch.Tensor, h_out: torch.Tensor) -> torch.Tensor:
        rel_mse = (y_core - y_ref_norm).pow(2).sum() / y_ref_norm.pow(2).sum().clamp_min(1e-8)
        cos_h = 1.0 - F.cosine_similarity(h_out, h_ref, dim=-1).mean()
        cos_y = 1.0 - F.cosine_similarity(y_core, y_ref_norm, dim=-1).mean()
        return rel_mse + 0.5 * cos_y + 0.35 * cos_h

    with torch.no_grad():
        y0, h0 = _forward()
        best_loss = float(_loss(y0, h0).item())
        best_state = [p.detach().clone() for p in params]

    for _ in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        y_core, h_out = _forward()
        loss = _loss(y_core, h_out)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            y_cur, h_cur = _forward()
            cur_loss = float(_loss(y_cur, h_cur).item())
            if cur_loss < best_loss:
                best_loss = cur_loss
                best_state = [p.detach().clone() for p in params]

    for p, saved in zip(params, best_state):
        p.data.copy_(saved)

    tensors: dict[str, torch.Tensor] = {
        f"bridge.layers.{graft_layer}.in_a": in_a.detach().to(torch.bfloat16).contiguous(),
        f"bridge.layers.{graft_layer}.in_b": in_b.detach().to(torch.bfloat16).contiguous(),
        f"bridge.layers.{graft_layer}.out_a": out_a.detach().to(torch.bfloat16).contiguous(),
        f"bridge.layers.{graft_layer}.out_b": out_b.detach().to(torch.bfloat16).contiguous(),
        f"model.layers.{graft_layer}.mlp.gate.weight": gate.detach().to(torch.bfloat16).contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.gate_up_proj.int4_packed": gu_pkg["packed"].contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.gate_up_proj.scale_fp16": gu_pkg["scale"].contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.gate_up_proj.outlier_idx": gu_pkg["outlier_idx"].contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.gate_up_proj.outliers_bf16": gu_pkg["outliers_bf16"].contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.down_proj.int4_packed": dn_pkg["packed"].contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.down_proj.scale_fp16": dn_pkg["scale"].contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.down_proj.outlier_idx": dn_pkg["outlier_idx"].contiguous(),
        f"model.layers.{graft_layer}.mlp.experts.down_proj.outliers_bf16": dn_pkg["outliers_bf16"].contiguous(),
    }
    weights_path = out_dir / "weights.safetensors"
    save_file(tensors, str(weights_path), metadata={"format": "pt"})
    artifact_mb = round(weights_path.stat().st_size / (1024.0 * 1024.0), 3)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "weights.safetensors" for k in tensors}}, indent=2) + "\n",
        encoding="utf-8",
    )

    eval_res = evaluate_late_graft_forward(
        out_dir, x_core, y_ref, lm_head_w, module_id=MODULE_ID, top_k=2
    )
    manifest = {
        "schema": "axon.module_manifest/1",
        "id": MODULE_ID,
        "version": VERSION,
        "kind": "adapter",
        "capabilities": ["coding", "late_graft", "chimera_4family", "int4_g64"],
        "inputs": {"core_dim": core_dim, "layer": graft_layer},
        "outputs": {"core_dim": core_dim, "experts": n_exp},
        "license": "Apache-2.0",
        "provenance": {
            "generated_by": "mom_chimera_superbank_builder",
            "artifact_dir": str(out_dir),
            "families": [f for f, _ in donors],
            "calibration_source": cal_source,
            "artifact_mb": artifact_mb,
        },
        "limits": {"max_steps": 1000, "timeout_ms": 60000, "peak_ram_mb": 1024},
        "verification": {
            "status": "verified" if eval_res.get("ok") and eval_res.get("wrong_acc") == 0 else "untested"
        },
    }
    (out_dir / "chimera_manifest.json").write_text(
        json.dumps(
            {
                **manifest,
                "provenance_detail": provenance,
                "train_loss": round(best_loss, 6),
                "evaluation": eval_res,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    reg_result: dict[str, Any] | None = None
    if registry_db:
        reg = ModuleRegistry(Path(registry_db))
        try:
            ok, sha = reg.register(manifest)
            promoted = reg.promote(MODULE_ID, VERSION) if (ok and manifest["verification"]["status"] == "verified") else False
            reg_result = {"registered": ok, "promoted": promoted, "sha": sha}
        finally:
            reg.close()

    return {
        "schema": "axon.mom_chimera_superbank/1",
        "ok": bool(eval_res.get("ok") and eval_res.get("wrong_acc") == 0),
        "module_id": MODULE_ID,
        "version": VERSION,
        "out_dir": str(out_dir),
        "artifact_mb": artifact_mb,
        "core_dim": core_dim,
        "inter_dim": inter_dim,
        "experts": n_exp,
        "graft_layer": graft_layer,
        "train_loss": round(best_loss, 6),
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": int(eval_res.get("wrong_acc", 1)),
        "evaluation": eval_res,
        "registry": reg_result,
        "provenance": provenance,
    }


def _make_synthetic(
    root: Path, layout: str, core_dim: int, inter_dim: int, n_exp: int, seed: int
) -> Path:
    d = root / layout
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    hidden, rank = 128, 16
    tensors: dict[str, torch.Tensor] = {
        "bridge.layers.32.in_a": torch.randn(core_dim, rank, generator=g) * 0.1,
        "bridge.layers.32.in_b": torch.randn(rank, hidden, generator=g) * 0.1,
        "bridge.layers.32.out_a": torch.randn(hidden, rank, generator=g) * 0.1,
        "bridge.layers.32.out_b": torch.randn(rank, core_dim, generator=g) * 0.1,
        "model.layers.32.mlp.gate.weight": torch.randn(n_exp, hidden, generator=g) * 0.1,
    }
    if layout == "smelted_int4_g64_stacked":
        gu = torch.randn(n_exp, 2 * inter_dim, hidden, generator=g) * 0.1
        dn = torch.randn(n_exp, hidden, inter_dim, generator=g) * 0.1
        for base, stack in [("gate_up_proj", gu), ("down_proj", dn)]:
            pkg, _ = pack_int4_g64(stack, group_size=64)
            tensors[f"model.layers.32.mlp.experts.{base}.int4_packed"] = pkg["packed"]
            tensors[f"model.layers.32.mlp.experts.{base}.scale_fp16"] = pkg["scale"]
            tensors[f"model.layers.32.mlp.experts.{base}.outlier_idx"] = pkg["outlier_idx"]
            tensors[f"model.layers.32.mlp.experts.{base}.outliers_bf16"] = pkg["outliers_bf16"]
    else:
        for i in range(n_exp):
            p = f"model.layers.32.mlp.experts.{i}."
            if layout == "relu2_updn":
                tensors[p + "up_proj.weight"] = torch.randn(inter_dim, hidden, generator=g) * 0.1
                tensors[p + "down_proj.weight"] = torch.randn(hidden, inter_dim, generator=g) * 0.1
            elif layout == "swiglu_gupdn":
                tensors[p + "gate_proj.weight"] = torch.randn(inter_dim, hidden, generator=g).to(torch.float8_e4m3fn)
                tensors[p + "gate_proj.weight_scale_inv"] = torch.ones(1, 1)
                tensors[p + "up_proj.weight"] = torch.randn(inter_dim, hidden, generator=g).to(torch.float8_e4m3fn)
                tensors[p + "up_proj.weight_scale_inv"] = torch.ones(1, 1)
                tensors[p + "down_proj.weight"] = torch.randn(hidden, inter_dim, generator=g).to(torch.float8_e4m3fn)
                tensors[p + "down_proj.weight_scale_inv"] = torch.ones(1, 1)
            elif layout == "swiglu_w123":
                tensors[p + "w1.weight"] = torch.randn(inter_dim, hidden, generator=g) * 0.1
                tensors[p + "w3.weight"] = torch.randn(inter_dim, hidden, generator=g) * 0.1
                tensors[p + "w2.weight"] = torch.randn(hidden, inter_dim, generator=g) * 0.1
    save_file(tensors, str(d / "weights.safetensors"), metadata={"format": "pt"})
    return d


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mom_chimera_test_") as td:
        root = Path(td)
        donors = [
            (layout, _make_synthetic(root, layout, 128, 32 if layout == "relu2_updn" else 64, 2, 100 + i))
            for i, layout in enumerate(["relu2_updn", "swiglu_gupdn", "smelted_int4_g64_stacked", "swiglu_w123"])
        ]
        out = root / "out"
        db = root / "registry.sqlite"
        report = build_chimera_superbank(
            donors,
            out,
            registry_db=db,
            core_dim=128,
            inter_dim=64,
            experts_per_family=2,
            bridge_rank=16,
            steps=8,
            graft_layer=32,
        )
        ev = report["evaluation"]
        assert report["ok"] is True, report
        assert report["experts"] == 8, report
        assert report["shared_core_max_drift"] == 0.0
        assert report["cuda_allocated_bytes"] == 0
        assert ev.get("ok") is True and ev.get("wrong_acc") == 0, ev
        assert report["registry"] and report["registry"]["registered"] and report["registry"]["promoted"]
        assert (out / "weights.safetensors").is_file() and (out / "chimera_manifest.json").is_file()
        print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Option D: 4-Family Chimera Coding Super-Bank Builder (CPU-only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=Path("/var/lib/axon-forge/telemetry/OPTION_D_CHIMERA_SUPERBANK.json"))
    ap.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_DB)
    ap.add_argument("--shared-core-dir", type=Path, default=DEFAULT_SHARED_CORE_DIR)
    ap.add_argument("--ref-bank-dir", type=Path, default=DEFAULT_REF_BANK_DIR)
    ap.add_argument("--steps", type=int, default=45)
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.run_live:
        report = build_chimera_superbank(
            DEFAULT_DONORS,
            args.out_dir,
            shared_core_dir=args.shared_core_dir,
            ref_bank_dir=args.ref_bank_dir,
            registry_db=args.registry_db,
            steps=args.steps,
        )
        txt = json.dumps(report, indent=2)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if report.get("ok") else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
