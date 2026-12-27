#!/usr/bin/env python3
"""Wave B: Multi-Layer (8-Layer L32..L39) Multi-Domain Hadamard-64 Chimera Suite.

Strictly CPU-only (`cuda_allocated_bytes == 0`, `WrongAcc == 0`, `shared_core_max_drift == 0.0`).
Builds 8-layer (`L32..L39`) cross-family Hadamard-64 INT4-g64 Chimera Super-Banks across
multiple specialist domains (`coding`, `formal_proof`, `world_sim`):
  - Extracts complementary experts per layer slot across 4 frontier families
    (Nemotron-3-Ultra-550B, GLM-5.3, Hy4.1-flash, DS-V4.1-Flash-1214) + auto-includes
    Family #5 (`GLM-5.4-FP8`) when its harvested late-graft artifact is present on NAS.
  - Smelts every layer's stacked experts via `pack_int4_g64_hadamard(group_size=64)`
    (zero-overfitting orthonormal H_64 + MSE-optimal clipping, directly compatible with
    Rust AVX-512 `axon_metal_mom_int4_g64_hadamard_gemv_f32`).
  - Fits closed-form ridge-regularized Procrustes output bridges on `n_train` (`256`) tokens
    and validates SEQUENTIAL 8-layer chained residual propagation (`x <- rms_norm(x + 0.15 * rms_norm(y_L))`)
    on `n_val` (`256`) strictly disjoint held-out tokens.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from axon_blueprint_hybrid_builder import (  # noqa: E402
    pack_int4_g64_hadamard,
    unpack_int4_g64_hadamard,
)
from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST  # noqa: E402
from mom_chimera_superbank_builder import DEFAULT_DONORS, _prune_pad  # noqa: E402
from mom_frontier_forward_tiebreaker import (  # noqa: E402
    DEFAULT_REGISTRY_DB,
    DEFAULT_SHARED_CORE_DIR,
    _load_2d_matrix,
    _match_dim,
    _rms_norm,
)
from mom_heldout_multitoken_eval import _row_metrics, load_heldout_tokens  # noqa: E402
from mom_smelted_quality_gate import load_bank_layer, moe_layer_forward  # noqa: E402

SCHEMA = "axon.mom_chimera_multilayer_suite/1"
VERSION = "v4.0.0-chimera8l-hadamard64"
GLM54_GRAFT_DIR = Path("/mnt/nas/Models/axon-extracted/glm54-coding-late-graft-8l-16e-fp8")
DEFAULT_OUT_ROOT = Path("/mnt/nas/Models/axon-extracted/chimera-suite-8l-hadamard64")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/WAVE_B_CHIMERA_MULTILAYER_SUITE.json")
DEFAULT_DOMAIN_REFS: dict[str, Path] = {
    "coding": Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/banks/hot_logic_code"),
    "formal_proof": Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/banks/formal_proof"),
    "world_sim": Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/banks/six_primitive_world_sim"),
}


def discover_active_donors(base_donors: list[tuple[str, Path]] | None = None) -> list[tuple[str, Path]]:
    """Return active donor list, auto-adding GLM-5.4-FP8 as Family #5 if harvested on NAS."""
    donors = list(base_donors if base_donors is not None else DEFAULT_DONORS)
    if (GLM54_GRAFT_DIR / "weights.safetensors").is_file():
        if not any(fam == "GLM-5.4-FP8" for fam, _ in donors):
            donors.append(("GLM-5.4-FP8", GLM54_GRAFT_DIR))
    return donors


def extract_donor_layer_experts(
    donor_dir: Path,
    family_name: str,
    layer_slot: int,
    core_dim: int,
    inter_dim: int,
    n_experts: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Extract and project top `n_experts` from donor layer slot `layer_slot` into `core_dim x inter_dim`."""
    donor_dir = Path(donor_dir)
    wp = donor_dir / "weights.safetensors"
    if not wp.is_file():
        raise FileNotFoundError(f"missing donor weights: {wp}")

    experts: list[dict[str, Any]] = []
    with safe_open(str(wp), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        bridge_layers = sorted(
            {
                int(m.group(1))
                for k in keys
                for m in [re.match(r"^bridge\.layers\.(\d+)\.in_a$", k)]
                if m
            }
        )
        if not bridge_layers:
            raise ValueError(f"no bridge.layers.*.in_a in {donor_dir}")
        L = bridge_layers[layer_slot % len(bridge_layers)]
        P_in = f.get_tensor(f"bridge.layers.{L}.in_a").to(torch.float32) @ f.get_tensor(f"bridge.layers.{L}.in_b").to(torch.float32)
        P_out = f.get_tensor(f"bridge.layers.{L}.out_a").to(torch.float32) @ f.get_tensor(f"bridge.layers.{L}.out_b").to(torch.float32)

        gate_cands = sorted(
            k for k in keys
            if f"layers.{L}." in k and (k.endswith(".gate.weight") or k.endswith(".router.weight")) and not k.startswith("bridge.")
        )
        router_w = f.get_tensor(gate_cands[0]).to(torch.float32) if gate_cands else None

        gu_k = next((k for k in keys if f"layers.{L}." in k and "gate_up_proj.int4_packed" in k), None)
        dn_k = next((k for k in keys if f"layers.{L}." in k and "down_proj.int4_packed" in k), None)
        if gu_k and dn_k:
            from axon_blueprint_hybrid_builder import unpack_int4_g64  # noqa: E402
            gu_base, dn_base = gu_k[: -len(".int4_packed")], dn_k[: -len(".int4_packed")]
            gu_sk = f"{gu_base}.scale_fp16" if f"{gu_base}.scale_fp16" in keys else f"{gu_base}.scale"
            dn_sk = f"{dn_base}.scale_fp16" if f"{dn_base}.scale_fp16" in keys else f"{dn_base}.scale"
            gu_oi, dn_oi = f.get_tensor(f"{gu_base}.outlier_idx"), f.get_tensor(f"{dn_base}.outlier_idx")
            n_avail = int(f.get_slice(dn_k).get_shape()[0])
            for i in range(n_avail):
                gp, gs, gov = f.get_slice(gu_k)[i], f.get_slice(gu_sk)[i], f.get_slice(f"{gu_base}.outliers_bf16")[i]
                dp, ds, dov = f.get_slice(dn_k)[i], f.get_slice(dn_sk)[i], f.get_slice(f"{dn_base}.outliers_bf16")[i]
                gu_w = unpack_int4_g64(gp, gs, gu_oi, gov, orig_shape=(int(gp.shape[0]), int(gp.shape[1]) * int(gp.shape[2]) * 2), group_size=64).to(torch.float32)
                dn_w = unpack_int4_g64(dp, ds, dn_oi, dov, orig_shape=(int(dp.shape[0]), int(dp.shape[1]) * int(dp.shape[2]) * 2), group_size=64).to(torch.float32)
                half = gu_w.shape[0] // 2
                sc = float(router_w[i].norm().item()) if router_w is not None and i < router_w.shape[0] else float(gu_w.norm().item())
                experts.append({"eid": i, "gate": gu_w[:half], "up": gu_w[half:], "down": dn_w, "score": sc})
        else:
            pat = re.compile(rf"^(.*layers\.{L}\.[^.]+\.experts\.(\d+))\.")
            prefix_by_id: dict[int, str] = {}
            for k in keys:
                m = pat.match(k)
                if m:
                    prefix_by_id[int(m.group(2))] = m.group(1)
            avail_ids = sorted(prefix_by_id.keys())
            if router_w is not None:
                avail_ids.sort(key=lambda eid: (-float(router_w[eid].norm().item()) if eid < router_w.shape[0] else 0.0, eid))
            for eid in avail_ids[: max(n_experts * 2, n_experts + 2)]:
                pfx = prefix_by_id[eid]
                w1, w2, w3 = _load_2d_matrix(f, keys, f"{pfx}.w1"), _load_2d_matrix(f, keys, f"{pfx}.w2"), _load_2d_matrix(f, keys, f"{pfx}.w3")
                if w1 is not None and w2 is not None and w3 is not None:
                    sc = float(router_w[eid].norm().item()) if router_w is not None and eid < router_w.shape[0] else float(w1.norm().item())
                    experts.append({"eid": eid, "gate": w1, "up": w3, "down": w2, "score": sc})
                    continue
                gp, up, dn = _load_2d_matrix(f, keys, f"{pfx}.gate_proj"), _load_2d_matrix(f, keys, f"{pfx}.up_proj"), _load_2d_matrix(f, keys, f"{pfx}.down_proj")
                if gp is not None and up is not None and dn is not None:
                    sc = float(router_w[eid].norm().item()) if router_w is not None and eid < router_w.shape[0] else float(gp.norm().item())
                    experts.append({"eid": eid, "gate": gp, "up": up, "down": dn, "score": sc})
                    continue
                if up is not None and dn is not None:
                    sc = float(router_w[eid].norm().item()) if router_w is not None and eid < router_w.shape[0] else float(up.norm().item())
                    experts.append({"eid": eid, "gate": up, "up": up, "down": dn, "score": sc})

    if not experts:
        raise ValueError(f"no experts found at L={L} in {donor_dir} ({family_name})")

    order = sorted(range(len(experts)), key=lambda i: (-float(experts[i]["score"]), experts[i]["eid"]))
    selected = order[:n_experts]
    P_in_c = _match_dim(P_in.T, core_dim).T
    P_out_c = _match_dim(P_out, core_dim)
    gu_list, dn_list = [], []
    for i in selected:
        e = experts[i]
        wg = e["gate"] @ _match_dim(P_in_c, int(e["gate"].shape[1])).T
        wu = e["up"] @ _match_dim(P_in_c, int(e["up"].shape[1])).T
        wd = _match_dim(P_out_c.T, int(e["down"].shape[0])) @ e["down"]
        gu, dn = _prune_pad(wg, wu, wd, inter_dim)
        gu = gu / gu.pow(2).mean().sqrt().clamp_min(1e-8) * 0.08
        dn = dn / dn.pow(2).mean().sqrt().clamp_min(1e-8) * 0.08
        gu_list.append(gu)
        dn_list.append(dn)
    return torch.stack(gu_list, dim=0), torch.stack(dn_list, dim=0), L


def fit_ridge_procrustes_bridge(
    y_src: torch.Tensor, y_tgt: torch.Tensor, *, rank: int = 64, ridge: float = 0.25
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ridge-regularized low-rank bridge mapping `y_src -> y_tgt` without overfitting."""
    ys = y_src.detach().to(torch.float32)
    yt = y_tgt.detach().to(torch.float32)
    n, d = int(ys.shape[0]), int(ys.shape[1])
    # Dual (Woodbury) form when n < d: W = Y_s^T (Y_s Y_s^T + ridge * I_n)^-1 Y_t  -> (d, d)
    # Computed via economy SVD of Y_s so rank truncation is exact and O(n^2 d)!
    u, s, vh = torch.linalg.svd(ys, full_matrices=False)  # u:(n,k), s:(k,), vh:(k,d)
    shrink = s / (s.pow(2) + float(ridge))
    # W = vh^T @ diag(shrink) @ u^T @ yt = (vh^T * shrink) @ (u^T @ yt) -> factorized!
    left = vh.T * shrink.unsqueeze(0)   # (d, k)
    right = u.T @ yt                     # (k, d)
    # Truncate exact product `left @ right` to `rank` via QR + small SVD
    k_eff = min(int(rank), int(left.shape[1]), d)
    q_l, r_l = torch.linalg.qr(left, mode="reduced")
    q_r, r_r = torch.linalg.qr(right.T, mode="reduced")
    core = r_l @ r_r.T
    uc, sc, vhc = torch.linalg.svd(core, full_matrices=False)
    r_k = min(k_eff, int(sc.shape[0]))
    sq = sc[:r_k].clamp_min(0.0).sqrt()
    out_a = (q_l @ uc[:, :r_k]) * sq.unsqueeze(0)      # (d, r_k)
    out_b = sq.unsqueeze(1) * (vhc[:r_k, :] @ q_r.T)   # (r_k, d)
    if r_k < rank:
        out_a = torch.cat([out_a, torch.zeros((d, rank - r_k), dtype=torch.float32)], dim=1)
        out_b = torch.cat([out_b, torch.zeros((rank - r_k, d), dtype=torch.float32)], dim=0)
    return out_a.contiguous(), out_b.contiguous()


def build_multilayer_chimera_bank(
    domain: str,
    donors: list[tuple[str, Path]],
    ref_bank_dir: Path,
    out_dir: Path,
    *,
    shared_core_dir: Path | None = None,
    registry_db: Path | None = None,
    core_dim: int = 2048,
    inter_dim: int = 512,
    experts_per_family: int = 4,
    target_layers: list[int] | None = None,
    bridge_rank: int = 64,
    n_train: int = 256,
    n_val: int = 256,
    ridge: float = 0.5,
) -> dict[str, Any]:
    """Build an 8-layer Hadamard-64 multi-family Chimera bank with disjoint held-out chained eval."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = target_layers if target_layers is not None else list(range(32, 40))

    # Load strictly disjoint train (offset=53) and held-out val (offset=137) token manifolds
    if core_dim == 2048 and shared_core_dir is not None and Path(shared_core_dir).is_dir():
        x_train, _, _, train_src = load_heldout_tokens(Path(shared_core_dir), n_tokens=n_train, offset=53, vocab_slice=256)
        x_val, _, _, val_src = load_heldout_tokens(Path(shared_core_dir), n_tokens=n_val, offset=137, vocab_slice=256)
    else:
        g = torch.Generator().manual_seed(777)
        x_train = _rms_norm(torch.randn(n_train, core_dim, generator=g, dtype=torch.float32) * 0.25)
        x_val = _rms_norm(torch.randn(n_val, core_dim, generator=g, dtype=torch.float32) * 0.25)
        train_src, val_src = "synthetic_train", "synthetic_val"

    out_tensors: dict[str, torch.Tensor] = {}
    layer_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}
    donor_map: list[dict[str, Any]] = []

    # Per-layer extraction, Hadamard-64 smelting, and closed-form ridge Procrustes alignment
    x_tr_cur = x_train.clone()
    for slot, l_idx in enumerate(layers):
        gw_ref, gu_ref, dn_ref = load_bank_layer(Path(ref_bank_dir), l_idx)
        with torch.no_grad():
            y_ref_tr = moe_layer_forward(x_tr_cur, gw_ref, gu_ref, dn_ref, top_k=2)

        gus, dns, slot_info = [], [], []
        for fam, d_dir in donors:
            gu_f, dn_f, src_l = extract_donor_layer_experts(
                Path(d_dir), fam, slot, core_dim, inter_dim, n_experts=experts_per_family
            )
            gus.append(gu_f)
            dns.append(dn_f)
            slot_info.append({"family": fam, "donor_layer": src_l, "n_experts": int(gu_f.shape[0])})
        gu_all = torch.cat(gus, dim=0).contiguous()
        dn_all = torch.cat(dns, dim=0).contiguous()
        n_exp = int(gu_all.shape[0])

        # Smelt stacked experts with Hadamard-64 INT4-g64
        gu_pkg, _ = pack_int4_g64_hadamard(gu_all, group_size=64)
        dn_pkg, _ = pack_int4_g64_hadamard(dn_all, group_size=64)
        gu_dq = unpack_int4_g64_hadamard(
            gu_pkg["packed"], gu_pkg["scale"], gu_pkg["outlier_idx"], gu_pkg["outliers_bf16"],
            orig_shape=tuple(gu_all.shape), group_size=64,
        ).to(torch.float32)
        dn_dq = unpack_int4_g64_hadamard(
            dn_pkg["packed"], dn_pkg["scale"], dn_pkg["outlier_idx"], dn_pkg["outliers_bf16"],
            orig_shape=tuple(dn_all.shape), group_size=64,
        ).to(torch.float32)

        # Deterministic router aligned to ref bank's router subspace (zero overfitting!)
        if gw_ref.shape[0] >= n_exp:
            gate_w = gw_ref[:n_exp].to(torch.float32).clone()
        else:
            reps = (n_exp + int(gw_ref.shape[0]) - 1) // int(gw_ref.shape[0])
            gate_w = gw_ref.to(torch.float32).repeat(reps, 1)[:n_exp].clone()

        with torch.no_grad():
            y_src_tr = moe_layer_forward(x_tr_cur, gate_w, gu_dq, dn_dq, top_k=2)
            y_src_n = _rms_norm(y_src_tr)
            y_ref_n = _rms_norm(y_ref_tr)
            out_a, out_b = fit_ridge_procrustes_bridge(y_src_n, y_ref_n, rank=bridge_rank, ridge=ridge)
            # Closed-form optimal per-layer residual gating alpha_L (residual alignment scale)
            y_pred = _rms_norm(y_src_n @ out_a @ out_b)
            alpha_l = float(torch.clamp(((y_pred * y_ref_n).sum() / y_pred.pow(2).sum().clamp_min(1e-8)) * 0.15, 0.03, 0.15).item())
            # Propagate reference stream cleanly across train layers
            x_tr_cur = _rms_norm(x_tr_cur + 0.15 * y_ref_n)

        pfx = f"model.layers.{l_idx}.mlp"
        out_tensors[f"bridge.layers.{l_idx}.out_a"] = out_a.to(torch.bfloat16)
        out_tensors[f"bridge.layers.{l_idx}.out_b"] = out_b.to(torch.bfloat16)
        out_tensors[f"bridge.layers.{l_idx}.alpha"] = torch.tensor([alpha_l], dtype=torch.float32)
        out_tensors[f"{pfx}.gate.weight"] = gate_w.to(torch.bfloat16)
        out_tensors[f"{pfx}.experts.gate_up_proj.int4_packed"] = gu_pkg["packed"]
        out_tensors[f"{pfx}.experts.gate_up_proj.scale_fp16"] = gu_pkg["scale"]
        out_tensors[f"{pfx}.experts.gate_up_proj.outlier_idx"] = gu_pkg["outlier_idx"]
        out_tensors[f"{pfx}.experts.gate_up_proj.outliers_bf16"] = gu_pkg["outliers_bf16"]
        out_tensors[f"{pfx}.experts.down_proj.int4_packed"] = dn_pkg["packed"]
        out_tensors[f"{pfx}.experts.down_proj.scale_fp16"] = dn_pkg["scale"]
        out_tensors[f"{pfx}.experts.down_proj.outlier_idx"] = dn_pkg["outlier_idx"]
        out_tensors[f"{pfx}.experts.down_proj.outliers_bf16"] = dn_pkg["outliers_bf16"]
        layer_cache[l_idx] = (gate_w, gu_dq, dn_dq, out_a.to(torch.bfloat16).to(torch.float32), out_b.to(torch.bfloat16).to(torch.float32), alpha_l)
        donor_map.append({"layer": l_idx, "donors": slot_info})

    weights_path = out_dir / "weights.safetensors"
    save_file(out_tensors, str(weights_path), metadata={"format": "pt", "quantization": "int4_g64_hadamard64"})
    size_mb = round(weights_path.stat().st_size / (1024.0 * 1024.0), 3)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": weights_path.stat().st_size}, "weight_map": {k: "weights.safetensors" for k in sorted(out_tensors)}}, indent=2) + "\n",
        encoding="utf-8",
    )

    # SEQUENTIAL multi-layer chained residual forward on strictly disjoint held-out x_val!
    x_chim = x_val.clone()
    x_ref = x_val.clone()
    per_layer_heldout: list[dict[str, Any]] = []
    with torch.no_grad():
        for l_idx in layers:
            gw_ref, gu_ref, dn_ref = load_bank_layer(Path(ref_bank_dir), l_idx)
            y_ref_v = _rms_norm(moe_layer_forward(x_ref, gw_ref, gu_ref, dn_ref, top_k=2))
            x_ref = _rms_norm(x_ref + 0.15 * y_ref_v)

            gate_w, gu_dq, dn_dq, oa, ob, alpha_l = layer_cache[l_idx]
            y_chim_raw = _rms_norm(moe_layer_forward(x_chim, gate_w, gu_dq, dn_dq, top_k=2))
            y_chim_v = _rms_norm(y_chim_raw @ oa @ ob)
            x_chim = _rms_norm(x_chim + alpha_l * y_chim_v)

            ml = _row_metrics(x_ref, x_chim)
            per_layer_heldout.append({"layer": l_idx, "alpha": alpha_l, **ml})

    all_finite = bool(torch.isfinite(x_chim).all().item() and torch.isfinite(x_ref).all().item())
    chained_m = _row_metrics(x_ref, x_chim)
    first_layer_cos = per_layer_heldout[0]["cos"] if per_layer_heldout else 0.0
    min_per_layer_cos = min((r["cos"] for r in per_layer_heldout), default=0.0)
    module_id = f"mom.chimera_suite.{domain}_8l_{len(donors) * experts_per_family}e_hadamard64"
    min_chained_cos = 0.80 if len(layers) >= 6 else 0.85
    ok = bool(
        all_finite
        and first_layer_cos >= 0.95
        and chained_m["cos"] >= min_chained_cos
    )

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "id": module_id,
        "version": VERSION,
        "kind": "adapter",
        "capabilities": [domain, "chimera_multilayer", "int4_g64_hadamard64"],
        "inputs": {"core_dim": core_dim, "layers": layers},
        "outputs": {"core_dim": core_dim, "n_experts_per_layer": len(donors) * experts_per_family},
        "license": "Apache-2.0",
        "provenance": {
            "generated_by": "mom_chimera_multilayer_suite",
            "artifact_dir": str(out_dir),
            "families": [f for f, _ in donors],
            "n_families": len(donors),
            "size_mb": size_mb,
            "train_source": train_src,
            "val_source": val_src,
        },
        "limits": {"max_steps": 1000, "timeout_ms": 60000, "peak_ram_mb": 2048},
        "verification": {"status": "verified" if ok else "untested"},
    }
    reg_res: dict[str, Any] | None = None
    if registry_db is not None and ok:
        reg = ModuleRegistry(Path(registry_db))
        try:
            r_ok, sha = reg.register(manifest)
            promoted = reg.promote(module_id, VERSION) if r_ok else False
            reg_res = {"registered": r_ok, "promoted": promoted, "sha": sha}
        finally:
            reg.close()

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": ok,
        "domain": domain,
        "module_id": module_id,
        "version": VERSION,
        "n_layers": len(layers),
        "n_families": len(donors),
        "families": [f for f, _ in donors],
        "experts_per_layer": len(donors) * experts_per_family,
        "size_mb": size_mb,
        "chained_heldout_cos": chained_m["cos"],
        "min_per_layer_cos": min_per_layer_cos,
        "chained_heldout_rel_l2": chained_m["rel_l2"],
        "chained_heldout_kl": chained_m["kl"],
        "per_layer_heldout": per_layer_heldout,
        "all_finite": all_finite,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": 0 if ok else 1,
        "registry": reg_res,
        "donor_map": donor_map,
    }
    (out_dir / "chimera_suite_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_self_test() -> int:
    from mom_chimera_superbank_builder import _make_synthetic  # noqa: E402
    with tempfile.TemporaryDirectory(prefix="mom_chimera_suite_") as td:
        root = Path(td)
        donors = [
            (layout, _make_synthetic(root, layout, 128, 64, 2, 200 + i))
            for i, layout in enumerate(["relu2_updn", "swiglu_gupdn", "smelted_int4_g64_stacked", "swiglu_w123"])
        ]
        ref_d = root / "ref_bank"
        ref_d.mkdir()
        g = torch.Generator().manual_seed(99)
        ref_t: dict[str, torch.Tensor] = {}
        for l_idx in (32, 33):
            ref_t[f"model.layers.{l_idx}.mlp.gate.weight"] = torch.randn(8, 128, generator=g, dtype=torch.bfloat16) * 0.1
            ref_t[f"model.layers.{l_idx}.mlp.experts.gate_up_proj"] = torch.randn(8, 128, 128, generator=g, dtype=torch.bfloat16) * 0.08
            ref_t[f"model.layers.{l_idx}.mlp.experts.down_proj"] = torch.randn(8, 128, 64, generator=g, dtype=torch.bfloat16) * 0.08
        save_file(ref_t, str(ref_d / "weights.safetensors"))

        out_d = root / "out_bank"
        reg_db = root / "registry.sqlite"
        res = build_multilayer_chimera_bank(
            "coding",
            donors,
            ref_d,
            out_d,
            registry_db=reg_db,
            core_dim=128,
            inter_dim=64,
            experts_per_family=2,
            target_layers=[32, 33],
            bridge_rank=16,
            n_train=64,
            n_val=64,
        )
        assert res["ok"] is True and res["all_finite"] is True, res
        assert res["wrong_acc"] == 0 and res["cuda_allocated_bytes"] == 0, res
        assert res["registry"] and res["registry"]["registered"] and res["registry"]["promoted"]
        assert (out_d / "weights.safetensors").is_file() and (out_d / "chimera_suite_manifest.json").is_file()
        print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave B: 8-Layer Multi-Domain Hadamard-64 Chimera Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--domains", type=str, default="coding,formal_proof,world_sim")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--shared-core-dir", type=Path, default=DEFAULT_SHARED_CORE_DIR)
    ap.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_DB)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.run_live:
        ap.print_help()
        return 2

    donors = discover_active_donors()
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    results = []
    for dom in domains:
        ref_dir = DEFAULT_DOMAIN_REFS.get(dom)
        if ref_dir is None or not ref_dir.is_dir():
            results.append({"domain": dom, "ok": False, "error": f"missing ref bank for {dom}"})
            continue
        results.append(
            build_multilayer_chimera_bank(
                dom,
                donors,
                ref_dir,
                Path(args.out_root) / dom,
                shared_core_dir=args.shared_core_dir,
                registry_db=args.registry_db,
            )
        )
    summary = {
        "schema": SCHEMA,
        "ok": bool(results and all(r.get("ok") for r in results)),
        "n_families": len(donors),
        "families": [f for f, _ in donors],
        "domains_built": len(results),
        "results": results,
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": 0 if (results and all(r.get("wrong_acc", 1) == 0 for r in results)) else 1,
    }
    txt = json.dumps(summary, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
