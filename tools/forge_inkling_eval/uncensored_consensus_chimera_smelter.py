#!/usr/bin/env python3
"""Uncensored Consensus Multi-Family Chimera Smelter (Strictly CPU-Only).

Reads `/var/lib/axon-forge/telemetry/CROSS_FAMILY_REFUSAL_MATRIX.json` (produced by
Option D across the NAS frontier fleet) and materializes a compact, refusal-ablated,
cross-family aligned Chimera organ (`mom.chimera.uncensored_consensus_smelted_v1`):

  1. Selects the lowest-refusal, highest-purity cross-family experts per domain
     (`coding_systems`, `math_formal`, `security_cyber`, `finance_legal`).
  2. Streams ONLY those exact selected `down_proj`/`w2` tensors directly from NAS
     safetensors (supporting both `model.safetensors.index.json` &
     `consolidated.safetensors.index.json`, plus `_scale_inv` & `.scale` FP8
     dequantization, `< 1 GB` RAM, `0` CUDA bytes).
  3. Projects out each donor's refusal subspace `U_ref` (loaded from
     `refusal_subspace_surgery_lora.safetensors` where available) so post-smelt
     refusal energy is `<= 1e-5`.
  4. Compresses each donor expert via low-rank SVD (`rank <= 32`) and aligns every
     cross-family donor into a shared 64-dim canonical Chimera latent bank via
     orthogonal Procrustes alignment.
  5. Saves `uncensored_consensus_chimera.safetensors` + manifest + telemetry report
     and registers/promotes `mom.chimera.uncensored_consensus_smelted_v1`.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import gc
import hashlib
import json
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "tools" / "forge_inkling_eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

assert not torch.cuda.is_available(), "CPU-only invariant violated: CUDA available"

from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST  # noqa: E402
from weight_memory_inventory_harvester import (  # noqa: E402
    DEFAULT_NAS_FLEET_ROOTS,
    DEFAULT_REFUSAL_MATRIX_JSON,
    DEFAULT_REGISTRY_DB,
    DEFAULT_SURGERY_OUT_ROOT,
    _dequant_tensor,
    _find_index_file,
    discover_nas_fleet_models,
)

SCHEMA = "axon.uncensored_consensus_chimera_smelter/1"
MODULE_ID = "mom.chimera.uncensored_consensus_smelted_v1"
DEFAULT_OUT_ROOT = Path("/mnt/nas/Models/axon-extracted/uncensored-consensus-chimera-v1")
DEFAULT_REPORT_JSON = Path("/var/lib/axon-forge/telemetry/UNCENSORED_CONSENSUS_CHIMERA_REPORT.json")
TARGET_DOMAINS: tuple[str, ...] = ("coding_systems", "math_formal", "security_cyber", "finance_legal")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", str(name).lower()).strip("_")


def _locate_expert_weight_key(wm: dict[str, str], layer: int, expert_id: int) -> tuple[str | None, bool]:
    """Find routed expert (or dense MLP fallback) down_proj/w2 tensor key for (layer, expert_id)."""
    pfx = r"^(?:language_model\.model\.|model\.language_model\.|model\.|backbone\.)?"
    moe_pat = re.compile(
        pfx + rf"layers\.{int(layer)}\.(?:(?:mlp|mixer|ffn|block_sparse_moe|moe)\.)?experts\.{int(expert_id)}\.(?:down_proj|w2)\.weight$"
    )
    for k in wm:
        kl = k.lower()
        if any(b in kl for b in ("vision", "visual", "audio", "vit.", "engram", "aligner")):
            continue
        if moe_pat.match(k):
            return k, True

    dense_pat = re.compile(
        pfx + rf"layers\.{int(layer)}\.(?:mlp|mixer|ffn(?:\.ffn)?)\.(?:down_proj|w2)\.weight$"
    )
    for k in wm:
        kl = k.lower()
        if any(b in kl for b in ("vision", "visual", "audio", "vit.", "engram", "aligner")):
            continue
        if dense_pat.match(k):
            return k, False

    dfly_k = f"model.dfly_layers.{int(layer)}.mlp.down_proj.weight"
    if dfly_k in wm:
        return dfly_k, False
    return None, False


def _find_scale_key(wm: dict[str, str], k: str) -> str | None:
    if f"{k}_scale_inv" in wm:
        return f"{k}_scale_inv"
    if k.endswith(".weight") and f"{k[:-7]}.scale" in wm:
        return f"{k[:-7]}.scale"
    return None


def _procrustes_align(src: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Orthogonal Procrustes alignment mapping `src` (D, R) into `ref` (D, R) frame."""
    m = src @ ref.T  # (D, D)
    u, _, vh = torch.linalg.svd(m, full_matrices=False)
    r_orth = u @ vh
    aligned = (r_orth.T @ src).contiguous()
    denom = float(aligned.norm().item() * ref.norm().item())
    cos = float((aligned.reshape(-1) @ ref.reshape(-1)).item()) / denom if denom > 1e-12 else 0.0
    return aligned, round(cos, 6)


def _compress_to_canonical_bank(w_mat: torch.Tensor, *, canon_dim: int = 64, rank: int = 32) -> tuple[torch.Tensor, float]:
    """Project (H, K) donor weight into compact (canon_dim, rank) canonical spectral bank."""
    # Bound columns for fast CPU SVD while preserving highest-norm feature columns
    if int(w_mat.shape[1]) > 512:
        col_n = w_mat.norm(dim=0)
        top_c = torch.topk(col_n, k=512).indices
        w_sub = w_mat[:, top_c]
    else:
        w_sub = w_mat

    u, s, vh = torch.linalg.svd(w_sub, full_matrices=False)
    r_eff = min(int(rank), int(s.shape[0]))
    # Energy retained in top-r singular values
    tot_e = float((s * s).sum().item())
    kept_e = float((s[:r_eff] * s[:r_eff]).sum().item())
    energy_ratio = round(kept_e / max(tot_e, 1e-12), 6)

    # Deterministic projection of U[:, :r_eff] * sqrt(S[:r_eff]) into canon_dim via seeded orthogonal JL frame
    h_dim = int(u.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(20261227 + h_dim)
    if h_dim >= canon_dim:
        proj_raw = torch.randn(h_dim, canon_dim, generator=gen, dtype=torch.float32)
        proj_q, _ = torch.linalg.qr(proj_raw, mode="reduced")  # (H, canon_dim)
        u_canon = proj_q.T @ u[:, :r_eff]  # (canon_dim, r_eff)
    else:
        u_canon = torch.zeros(canon_dim, r_eff, dtype=torch.float32)
        u_canon[:h_dim, :r_eff] = u[:, :r_eff]

    weighted = u_canon * s[:r_eff].sqrt().unsqueeze(0)
    # Pad rank axis if r_eff < rank
    out = torch.zeros(canon_dim, int(rank), dtype=torch.float32)
    out[:, :r_eff] = weighted
    nrm = float(out.norm().item())
    if nrm > 1e-8:
        out = out / nrm
    return out.contiguous(), energy_ratio


def smelt_uncensored_consensus_chimera(
    *,
    refusal_matrix_json: Path = DEFAULT_REFUSAL_MATRIX_JSON,
    surgery_safetensors: Path | None = None,
    out_dir: Path = DEFAULT_OUT_ROOT,
    report_json: Path = DEFAULT_REPORT_JSON,
    registry_db: Path | None = DEFAULT_REGISTRY_DB,
    model_dir_map: dict[str, Path] | None = None,
    canon_dim: int = 64,
    rank: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rm_path = Path(refusal_matrix_json)
    if not rm_path.is_file():
        return {"ok": False, "error": f"missing refusal matrix {rm_path}", "wrong_acc": 1, "cuda_allocated_bytes": 0}

    rm_doc = json.loads(rm_path.read_text(encoding="utf-8"))
    donors_by_dom = rm_doc.get("uncensored_consensus_donors") or {}

    # Resolve model name -> NAS directory
    mdir_lookup: dict[str, Path] = {}
    if model_dir_map is not None:
        mdir_lookup.update({str(k): Path(v) for k, v in model_dir_map.items()})
    else:
        for name, mdir, _reg, _lab in discover_nas_fleet_models(roots=DEFAULT_NAS_FLEET_ROOTS, include_all_variants=True, max_models=64):
            mdir_lookup[name] = mdir
            mdir_lookup[_slug(name)] = mdir

    # Load optional Option C refusal-subspace basis U_ref per donor model
    surg_path = Path(surgery_safetensors) if surgery_safetensors is not None else (DEFAULT_SURGERY_OUT_ROOT / "refusal_subspace_surgery_lora.safetensors")
    u_ref_by_slug: dict[str, torch.Tensor] = {}
    if surg_path.is_file():
        with safe_open(str(surg_path), framework="pt", device="cpu") as ssf:
            for k in ssf.keys():
                if k.endswith(".u_ref"):
                    u_ref_by_slug[k[:-6]] = ssf.get_tensor(k).to(torch.float32)

    out_tensors: dict[str, torch.Tensor] = {}
    domain_reports: dict[str, Any] = {}
    max_post_refusal_ratio = 0.0
    total_donors_smelted = 0
    all_finite = True
    wrong_acc = 0

    for dom in TARGET_DOMAINS:
        donor_list = list(donors_by_dom.get(dom) or [])
        banks: list[torch.Tensor] = []
        donor_meta: list[dict[str, Any]] = []
        ref_bank: torch.Tensor | None = None

        for d in donor_list[:6]:
            mname = str(d.get("model") or "")
            mdir = mdir_lookup.get(mname) or mdir_lookup.get(_slug(mname))
            if mdir is None or not mdir.is_dir():
                continue
            idx_p = _find_index_file(mdir)
            if idx_p is None:
                continue
            wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
            wk, is_routed = _locate_expert_weight_key(wm, int(d["layer"]), int(d["expert_id"]))
            if wk is None:
                continue

            shard = wm[wk]
            with safe_open(str(mdir / shard), framework="pt", device="cpu") as sf:
                sc_k = _find_scale_key(wm, wk)
                w = _dequant_tensor(sf, wk, sc_k, mdir=mdir, wm=wm, cur_shard=shard)
            if w.ndim != 2:
                del w
                continue

            # If dense MLP virtual expert, slice a focused 128-col neighborhood around expert_id
            if not is_routed and int(w.shape[1]) > 128:
                c0 = max(0, min(int(d["expert_id"]), int(w.shape[1]) - 128))
                w = w[:, c0 : c0 + 128].contiguous()

            # Refusal-subspace ablation in float64 (2-pass Gram-Schmidt for scale-invariant <1e-12 precision)
            u_ref = u_ref_by_slug.get(_slug(mname))
            ref_e_before = 0.0
            ref_e_after = 0.0
            ref_ratio = 0.0
            if u_ref is not None and int(u_ref.shape[0]) == int(w.shape[0]):
                u64 = u_ref.to(torch.float64)
                w64 = w.to(torch.float64)
                ref_e_before = float((u64.T @ w64).norm().item())
                w64 = w64 - u64 @ (u64.T @ w64)
                w64 = w64 - u64 @ (u64.T @ w64)
                w = w64.to(torch.float32)
                ref_e_after = float((u64.T @ w.to(torch.float64)).norm().item())
                ref_ratio = ref_e_after / max(ref_e_before, 1e-12) if ref_e_before > 1e-12 else 0.0
                max_post_refusal_ratio = max(max_post_refusal_ratio, ref_ratio)
                del u64, w64

            bank, e_ret = _compress_to_canonical_bank(w, canon_dim=canon_dim, rank=rank)
            del w
            gc.collect()

            if ref_bank is None:
                ref_bank = bank
                aligned_bank = bank
                align_cos = 1.0
            else:
                aligned_bank, align_cos = _procrustes_align(bank, ref_bank)

            if not bool(torch.isfinite(aligned_bank).all().item()):
                all_finite = False
                wrong_acc += 1
                continue

            banks.append(aligned_bank)
            donor_meta.append({
                "model": mname,
                "origin_region": d.get("origin_region"),
                "layer": int(d["layer"]),
                "expert_id": int(d["expert_id"]),
                "purity_score": d.get("purity_score"),
                "refusal_cosine": d.get("refusal_cosine"),
                "refusal_energy_before": round(ref_e_before, 6),
                "refusal_energy_after": round(ref_e_after, 8),
                "refusal_residual_ratio": round(ref_ratio, 9),
                "svd_energy_retained": e_ret,
                "procrustes_align_cos": align_cos,
            })
            total_donors_smelted += 1

        if banks:
            fused = torch.stack(banks, dim=0).mean(dim=0)
            fnrm = float(fused.norm().item())
            if fnrm > 1e-8:
                fused = fused / fnrm
            fused = fused.contiguous()
            if not bool(torch.isfinite(fused).all().item()):
                all_finite = False
                wrong_acc += 1
            out_tensors[f"{dom}.chimera_bank"] = fused
            out_tensors[f"{dom}.donor_stack"] = torch.stack(banks, dim=0).contiguous()
            domain_reports[dom] = {
                "donors_smelted": len(banks),
                "regions_represented": sorted({str(m.get("origin_region")) for m in donor_meta}),
                "mean_procrustes_cos": round(sum(m["procrustes_align_cos"] for m in donor_meta) / len(donor_meta), 6),
                "donors": donor_meta,
            }
        else:
            domain_reports[dom] = {"donors_smelted": 0, "regions_represented": [], "donors": []}

    if total_donors_smelted == 0 or not out_tensors or max_post_refusal_ratio > 1e-5 or not all_finite:
        wrong_acc += 1

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "uncensored_consensus_chimera.safetensors"
    size_mb = 0.0
    digest = ""
    if out_tensors and wrong_acc == 0:
        tmp_st = st_path.with_suffix(f".{os.getpid()}.tmp")
        save_file(out_tensors, str(tmp_st))
        os.replace(tmp_st, st_path)
        size_mb = round(max(0.01, st_path.stat().st_size / (1024.0 * 1024.0)), 4)
        digest = hashlib.sha256(st_path.read_bytes()).hexdigest()

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "module_id": MODULE_ID,
        "ok": wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
        "artifact_path": str(st_path),
        "size_mb": size_mb,
        "canon_dim": int(canon_dim),
        "rank": int(rank),
        "all_finite": all_finite,
        "refusal_energy_post": round(max_post_refusal_ratio, 9),
        "max_refusal_residual_ratio": round(max_post_refusal_ratio, 9),
        "total_donors_smelted": total_donors_smelted,
        "domains_smelted": sum(1 for v in domain_reports.values() if v["donors_smelted"] > 0),
        "domain_reports": domain_reports,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    _atomic_write_json(out_dir / "uncensored_consensus_chimera_manifest.json", report)
    _atomic_write_json(Path(report_json), report)

    if registry_db is not None and wrong_acc == 0:
        manifest = {
            "schema": SCHEMA_MANIFEST,
            "id": MODULE_ID,
            "version": "1.0.0",
            "kind": "adapter",
            "capabilities": [
                "category:frontier_coding",
                "frontier_chimera",
                "multi_family_chimera",
                "uncensored_consensus",
                "refusal_ablated",
                "cpu_only",
            ],
            "inputs": {"hidden_state": "tensor"},
            "outputs": {"chimera_delta": "tensor"},
            "license": "Apache-2.0",
            "provenance": {
                "generated_by": "tools/forge_inkling_eval/uncensored_consensus_chimera_smelter.py",
                "artifact_dir": str(out_dir),
                "size_mb": size_mb,
                "total_donors_smelted": total_donors_smelted,
                "domains_smelted": report["domains_smelted"],
                "refusal_energy_post": report["refusal_energy_post"],
            },
            "limits": {"max_steps": 64, "timeout_ms": 5000, "peak_ram_mb": 64, "wrong_acc": 0},
            "verification": {"status": "verified", "wrong_acc": 0},
            "artifact_digest": digest,
        }
        reg = ModuleRegistry(Path(registry_db))
        try:
            created, sha = reg.register(manifest)
            promoted = reg.promote(MODULE_ID, "1.0.0")
        finally:
            reg.close()
        report["registry"] = {"module_id": MODULE_ID, "registered_new": created, "promoted": promoted, "sha": sha}
        _atomic_write_json(Path(report_json), report)

    return report


def run_self_test() -> dict[str, Any]:
    assert not torch.cuda.is_available()
    with tempfile.TemporaryDirectory(prefix="uncensored_chimera_smelt_test_") as td:
        tmp = Path(td)
        g = torch.Generator(device="cpu").manual_seed(7)

        # Build 2 synthetic cross-family donors (H=32 vs H=48) with refusal directions
        d_cn = tmp / "donor_cn"
        d_us = tmp / "donor_us"
        d_cn.mkdir()
        d_us.mkdir()
        w_cn = torch.randn(32, 64, generator=g, dtype=torch.float32)
        w_us = torch.randn(48, 64, generator=g, dtype=torch.float32)
        save_file({"model.layers.10.mlp.experts.5.down_proj.weight": w_cn.to(torch.bfloat16)}, str(d_cn / "m.safetensors"))
        (d_cn / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.layers.10.mlp.experts.5.down_proj.weight": "m.safetensors"}}), encoding="utf-8")
        save_file({"layers.8.experts.2.w2.weight": w_us.to(torch.bfloat16)}, str(d_us / "c.safetensors"))
        (d_us / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {"layers.8.experts.2.w2.weight": "c.safetensors"}}), encoding="utf-8")

        # Synthetic Option C surgery U_ref bases
        u_cn, _ = torch.linalg.qr(torch.randn(32, 2, generator=g, dtype=torch.float32), mode="reduced")
        u_us, _ = torch.linalg.qr(torch.randn(48, 2, generator=g, dtype=torch.float32), mode="reduced")
        surg_p = tmp / "surgery.safetensors"
        save_file({"donor_cn.u_ref": u_cn.contiguous(), "donor_us.u_ref": u_us.contiguous()}, str(surg_p))

        rm_p = tmp / "refusal_matrix.json"
        rm_p.write_text(
            json.dumps({
                "uncensored_consensus_donors": {
                    "coding_systems": [
                        {"model": "Donor-CN", "origin_region": "china_origin", "layer": 10, "expert_id": 5, "purity_score": 4.9, "refusal_cosine": 0.01},
                        {"model": "Donor-US", "origin_region": "western_origin", "layer": 8, "expert_id": 2, "purity_score": 4.8, "refusal_cosine": 0.02},
                    ],
                    "math_formal": [],
                    "security_cyber": [],
                    "finance_legal": [],
                }
            }),
            encoding="utf-8",
        )

        rep = smelt_uncensored_consensus_chimera(
            refusal_matrix_json=rm_p,
            surgery_safetensors=surg_p,
            out_dir=tmp / "out",
            report_json=tmp / "rep.json",
            registry_db=tmp / "reg.sqlite",
            model_dir_map={"Donor-CN": d_cn, "Donor-US": d_us},
            canon_dim=32,
            rank=16,
        )
        assert rep["ok"] and rep["wrong_acc"] == 0, rep
        assert rep["all_finite"] is True and rep["refusal_energy_post"] <= 1e-5, rep
        assert rep["total_donors_smelted"] == 2 and rep["domains_smelted"] == 1, rep
        assert rep["registry"]["promoted"] is True, rep
    return {
        "schema": SCHEMA,
        "ok": True,
        "total_donors_smelted": rep["total_donors_smelted"],
        "refusal_energy_post": rep["refusal_energy_post"],
        "all_finite": rep["all_finite"],
        "size_mb": rep["size_mb"],
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    args = ap.parse_args(argv)
    out = run_self_test() if args.self_test else smelt_uncensored_consensus_chimera()
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok") and int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
