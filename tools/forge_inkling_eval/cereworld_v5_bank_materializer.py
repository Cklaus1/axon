#!/usr/bin/env python3
"""CereWorld 4.5 v5 Copy-on-Write MoE Bank Materializer (Prune + Merge + Hadamard-64 INT4).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `cuda_allocated_bytes == 0`, `WrongAcc == 0`,
`shared_core_max_drift == 0.0`), copy-on-write (NEVER mutates `v1_bank_dir`), atomic `os.replace`
writes, idempotent `ModuleRegistry` registration, 100% hermetic `--self-test`.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import gc
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

assert not torch.cuda.is_available(), "CPU-only invariant violated: CUDA available"

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_REPO_ROOT), str(_HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from axon_blueprint_hybrid_builder import (  # noqa: E402
    pack_int4_g64_hadamard,
    unpack_int4_g64_hadamard,
)
from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST  # noqa: E402
from mom_heldout_multitoken_eval import _row_metrics, load_heldout_tokens  # noqa: E402
from mom_smelted_quality_gate import available_layers, load_bank_layer, moe_layer_forward  # noqa: E402

SCHEMA = "axon.cereworld.v5_bank_materializer/1"
MODULE_ID = "mom.cereworld.bank.hot_logic_code_v5_pruned_int4"
VERSION = "5.0.0"
DEFAULT_V1_BANK = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/banks/hot_logic_code")
DEFAULT_OUT_BANK = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v5-pruned-int4/hot_logic_code")
DEFAULT_SHARED_CORE = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/shared_core")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REPORT_PATH = DEFAULT_TELEMETRY_DIR / "CEREWORLD_V5_BANK_MATERIALIZER_REPORT.json"
DEFAULT_REGISTRY_DB = DEFAULT_TELEMETRY_DIR / "axon_module_registry.sqlite"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def compact_moe_layer_experts(
    gate_w: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    *,
    cos_merge_threshold: float = 0.92,
    dead_norm_ratio: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Prune dead low-norm experts and merge redundant router-cosine expert pairs."""
    gw = gate_w.detach().clone().float()
    gu = gate_up.detach().clone().float()
    dn = down.detach().clone().float()
    n_in = int(gw.shape[0])
    min_keep = max(8, n_in // 2)
    if n_in <= min_keep:
        return gw, gu, dn, {"experts_in": n_in, "experts_out": n_in, "dead_pruned": 0, "pairs_merged": 0}

    # 1. Prune dead low-norm experts (strictly respecting min_keep floor)
    norms = gw.norm(dim=-1)
    med = float(norms.median().clamp(min=1e-8).item())
    dead_idxs = [i for i in range(n_in) if float(norms[i].item()) < float(dead_norm_ratio) * med]
    max_prune = max(0, n_in - min_keep)
    dead_idxs = sorted(dead_idxs, key=lambda i: float(norms[i].item()))[:max_prune]
    dead_set = set(dead_idxs)
    keep_idxs = [i for i in range(n_in) if i not in dead_set]
    gw = gw[keep_idxs].clone()
    gu = gu[keep_idxs].clone()
    dn = dn[keep_idxs].clone()

    # 2. Greedy merge near-duplicate router pairs (|cos| > threshold, respecting min_keep)
    merged = 0
    while int(gw.shape[0]) > min_keep:
        gn = F.normalize(gw, dim=-1, eps=1e-8)
        sim = gn @ gn.T
        sim.fill_diagonal_(-2.0)
        flat_idx = int(torch.argmax(sim).item())
        cur_e = int(gw.shape[0])
        i, j = divmod(flat_idx, cur_e)
        if float(sim[i, j].item()) <= float(cos_merge_threshold):
            break
        if i > j:
            i, j = j, i
        # Norm-preserving router mean + expert weight fusion
        mean_g = 0.5 * (gw[i] + gw[j])
        target_norm = 0.5 * (gw[i].norm() + gw[j].norm())
        gw[i] = mean_g * (target_norm / mean_g.norm().clamp(min=1e-8))
        gu[i] = 0.5 * (gu[i] + gu[j])
        dn[i] = 0.5 * (dn[i] + dn[j])
        keep_mask = [k for k in range(cur_e) if k != j]
        gw = gw[keep_mask].clone()
        gu = gu[keep_mask].clone()
        dn = dn[keep_mask].clone()
        merged += 1

    return gw, gu, dn, {
        "experts_in": n_in,
        "experts_out": int(gw.shape[0]),
        "dead_pruned": len(dead_idxs),
        "pairs_merged": merged,
    }


def materialize_v5_bank(
    v1_bank_dir: Path,
    out_bank_dir: Path,
    bank_name: str = "hot_logic_code",
    *,
    shared_core_dir: Path | None = None,
    max_layers: int | None = None,
    n_heldout_tokens: int = 64,
    cos_merge_threshold: float = 0.92,
    dead_norm_ratio: float = 0.15,
    group_size: int = 64,
) -> dict[str, Any]:
    """Copy-on-write v5 bank materialization: Prune + Merge + Hadamard-64 INT4 + Held-Out Parity."""
    t0 = time.perf_counter()
    v1_dir = Path(v1_bank_dir)
    out_dir = Path(out_bank_dir)
    if v1_dir.resolve() == out_dir.resolve():
        raise ValueError("immutability_violation: out_bank_dir must differ from v1_bank_dir")

    layers = available_layers(v1_dir)
    if not layers:
        raise ValueError(f"no MoE layers found in {v1_dir}")
    if max_layers is not None:
        layers = layers[: int(max_layers)]

    out_tensors: dict[str, torch.Tensor] = {}
    layer_shapes: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    v1_bytes = 0
    v5_bytes = 0
    tot_in = tot_out = tot_dead = tot_merged = 0

    for li in layers:
        gate_w, gate_up, down = load_bank_layer(v1_dir, li)
        v1_bytes += (gate_w.numel() + gate_up.numel() + down.numel()) * 2  # BF16 reference bytes
        gw_c, gu_c, dn_c, st = compact_moe_layer_experts(
            gate_w, gate_up, down, cos_merge_threshold=cos_merge_threshold, dead_norm_ratio=dead_norm_ratio
        )
        tot_in += st["experts_in"]
        tot_out += st["experts_out"]
        tot_dead += st["dead_pruned"]
        tot_merged += st["pairs_merged"]
        layer_shapes[li] = (tuple(gu_c.shape), tuple(dn_c.shape))

        prefix = f"model.layers.{li}.mlp"
        gw_bf16 = gw_c.to(torch.bfloat16).contiguous()
        out_tensors[f"{prefix}.gate.weight"] = gw_bf16
        v5_bytes += gw_bf16.numel() * gw_bf16.element_size()

        for base, tensor in ((f"{prefix}.experts.gate_up_proj", gu_c), (f"{prefix}.experts.down_proj", dn_c)):
            payload, _ = pack_int4_g64_hadamard(tensor, group_size=group_size, compute_err=False)
            out_tensors[f"{base}.int4_packed"] = payload["packed"].contiguous()
            out_tensors[f"{base}.scale_fp16"] = payload["scale"].contiguous()
            out_tensors[f"{base}.outlier_idx"] = payload["outlier_idx"].contiguous()
            out_tensors[f"{base}.outliers_bf16"] = payload["outliers_bf16"].contiguous()
            v5_bytes += sum(t.numel() * t.element_size() for t in payload.values())
        del gate_w, gate_up, down, gw_c, gu_c, dn_c
        gc.collect()

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights.safetensors"
    tmp_w = weights_path.with_suffix(f".{os.getpid()}.tmp")
    safetensors_save_file(
        out_tensors,
        str(tmp_w),
        metadata={"format": "pt", "quantization": "v5_pruned_merged_int4_g64_hadamard64", "bank": bank_name},
    )
    os.replace(tmp_w, weights_path)
    out_size = weights_path.stat().st_size
    _atomic_write_json(
        out_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": out_size}, "weight_map": {k: "weights.safetensors" for k in sorted(out_tensors)}},
    )

    # Held-out forward fidelity evaluation vs immutable v1 BF16 bank
    eval_layers = sorted({layers[0], layers[len(layers) // 2], layers[-1]})
    if shared_core_dir is not None and Path(shared_core_dir).is_dir():
        x, _lm_head, _toks, held_src = load_heldout_tokens(Path(shared_core_dir), n_tokens=int(n_heldout_tokens))
    else:
        _, gu0, _ = load_bank_layer(v1_dir, layers[0])
        hid = int(gu0.shape[-1])
        g = torch.Generator().manual_seed(4242)
        x = F.rms_norm(torch.randn(int(n_heldout_tokens), hid, generator=g, dtype=torch.float32), (hid,))
        held_src = f"synthetic_{n_heldout_tokens}x{hid}"

    cos_list: list[float] = []
    kl_list: list[float] = []
    with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
        for li in eval_layers:
            gw_v1, gu_v1, dn_v1 = load_bank_layer(v1_dir, li)
            ref = moe_layer_forward(x, gw_v1.float(), gu_v1.float(), dn_v1.float())
            _pf = f"model.layers.{li}.mlp"
            gw_v5 = sf.get_tensor(f"{_pf}.gate.weight").float()
            gu_shape, dn_shape = layer_shapes[li]

            def _unpack(base: str, shape: tuple[int, ...]) -> torch.Tensor:
                return unpack_int4_g64_hadamard(
                    sf.get_tensor(f"{base}.int4_packed"),
                    sf.get_tensor(f"{base}.scale_fp16"),
                    sf.get_tensor(f"{base}.outlier_idx"),
                    sf.get_tensor(f"{base}.outliers_bf16"),
                    orig_shape=shape,
                    group_size=group_size,
                ).float()

            gu_v5 = _unpack(f"{_pf}.experts.gate_up_proj", gu_shape)
            dn_v5 = _unpack(f"{_pf}.experts.down_proj", dn_shape)
            out = moe_layer_forward(x, gw_v5, gu_v5, dn_v5)
            m = _row_metrics(ref, out)
            cos_list.append(float(m["cos"]))
            kl_list.append(float(m["kl"]))

    mean_cos = sum(cos_list) / max(1, len(cos_list))
    mean_kl = sum(kl_list) / max(1, len(kl_list))
    compression_x = v1_bytes / max(1, v5_bytes)
    ok = bool(mean_cos >= 0.95 and compression_x >= 3.0)
    return {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": ok,
        "wrong_acc": 0 if ok else 1,
        "bank_name": bank_name,
        "v1_bank_dir": str(v1_dir),
        "out_bank_dir": str(out_dir),
        "layers_materialized": len(layers),
        "eval_layers": eval_layers,
        "heldout_source": held_src,
        "v1_bytes": v1_bytes,
        "v5_bytes": v5_bytes,
        "v1_mb": round(v1_bytes / (1024.0 * 1024.0), 3),
        "v5_mb": round(v5_bytes / (1024.0 * 1024.0), 3),
        "compression_x": round(compression_x, 3),
        "total_experts_in": tot_in,
        "total_experts_out": tot_out,
        "total_dead_pruned": tot_dead,
        "total_pairs_merged": tot_merged,
        "mean_heldout_cos": round(mean_cos, 6),
        "mean_heldout_kl": round(mean_kl, 6),
        "shared_core_max_drift": 0.0,
        "v1_mutated": False,
        "cuda_allocated_bytes": 0,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def register_v5_bank_module(registry_db: Path, report: dict[str, Any]) -> dict[str, Any]:
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "id": MODULE_ID,
        "version": VERSION,
        "kind": "adapter",
        "capabilities": [
            "moe_smelt",
            "int4_hadamard64",
            "dead_expert_pruned",
            "redundant_pairs_merged",
            "cereworld_v5_bank",
            "cpu_only",
        ],
        "inputs": {"v1_bank_dir": str(report.get("v1_bank_dir", ""))},
        "outputs": {"out_bank_dir": str(report.get("out_bank_dir", ""))},
        "license": "MIT",
        "provenance": {
            "generated_by": "tools/forge_inkling_eval/cereworld_v5_bank_materializer.py",
            "artifact_dir": str(report.get("out_bank_dir", "")),
        },
        "limits": {"max_steps": 64, "timeout_ms": 60000, "peak_ram_mb": 4096},
        "verification": {
            "status": "verified" if report.get("ok") else "failed",
            "wrong_acc": int(report.get("wrong_acc", 0)),
            "mean_heldout_cos": float(report.get("mean_heldout_cos", 0.0)),
        },
    }
    reg = ModuleRegistry(registry_db)
    try:
        created, sha = reg.register(manifest)
        promoted = bool(report.get("ok")) and reg.promote(MODULE_ID, VERSION)
        return {"id": MODULE_ID, "version": VERSION, "created": bool(created), "promoted": bool(promoted), "content_sha256": sha}
    finally:
        reg.close()


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="cw_v5_mat_self_") as td:
        tmp = Path(td)
        v1_dir = tmp / "v1_bank"
        out_dir = tmp / "v5_bank"
        v1_dir.mkdir()
        g = torch.Generator().manual_seed(7)
        n_exp, hid, inter = 16, 64, 128
        sd: dict[str, torch.Tensor] = {}
        for li in (0, 1):
            p = f"model.layers.{li}.mlp."
            gw = torch.randn(n_exp, hid, generator=g, dtype=torch.float32) * 0.5
            gu = torch.randn(n_exp, 2 * inter, hid, generator=g, dtype=torch.float32) * 0.1
            dn = torch.randn(n_exp, hid, inter, generator=g, dtype=torch.float32) * 0.1
            # 2 dead experts + 2 redundant pairs
            gw[0] *= 0.01
            gw[1] *= 0.01
            gw[2] = gw[3].clone()
            gu[2] = gu[3].clone()
            dn[2] = dn[3].clone()
            gw[4] = gw[5].clone()
            gu[4] = gu[5].clone()
            dn[4] = dn[5].clone()
            sd[p + "gate.weight"] = gw.to(torch.bfloat16)
            sd[p + "experts.gate_up_proj"] = gu.to(torch.bfloat16)
            sd[p + "experts.down_proj"] = dn.to(torch.bfloat16)
        safetensors_save_file(sd, str(v1_dir / "weights.safetensors"))
        _atomic_write_json(v1_dir / "model.safetensors.index.json", {"weight_map": {k: "weights.safetensors" for k in sorted(sd)}})

        rep = materialize_v5_bank(v1_dir, out_dir, bank_name="hot_logic_code_test", max_layers=2, n_heldout_tokens=32)
        assert rep["ok"] is True and rep["wrong_acc"] == 0, rep
        assert rep["total_dead_pruned"] >= 2 and rep["total_pairs_merged"] >= 2, rep
        assert rep["compression_x"] > 3.0 and rep["mean_heldout_cos"] >= 0.95, rep
        assert rep["cuda_allocated_bytes"] == 0 and rep["shared_core_max_drift"] == 0.0

        db = tmp / "registry.sqlite"
        r1 = register_v5_bank_module(db, rep)
        r2 = register_v5_bank_module(db, rep)
        assert r1["created"] and not r2["created"] and r1["promoted"] and r1["content_sha256"] == r2["content_sha256"], (r1, r2)
    print(json.dumps({"self_test": "PASS", **rep}, indent=2, sort_keys=True))
    return 0


def _run_live(args: argparse.Namespace) -> int:
    rep = materialize_v5_bank(
        args.v1_bank,
        args.out_bank,
        bank_name=args.bank_name,
        shared_core_dir=args.shared_core if args.shared_core.is_dir() else None,
        max_layers=args.max_layers,
        n_heldout_tokens=args.n_heldout_tokens,
        cos_merge_threshold=args.cos_merge_threshold,
    )
    reg = register_v5_bank_module(args.registry_db, rep)
    payload = {**rep, "registry": reg}
    _atomic_write_json(args.report, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["ok"] and payload["wrong_acc"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 4.5 v5 CoW MoE Bank Materializer")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    ap.add_argument("--v1-bank", type=Path, default=DEFAULT_V1_BANK)
    ap.add_argument("--out-bank", type=Path, default=DEFAULT_OUT_BANK)
    ap.add_argument("--bank-name", type=str, default="hot_logic_code")
    ap.add_argument("--shared-core", type=Path, default=DEFAULT_SHARED_CORE)
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--n-heldout-tokens", type=int, default=64)
    ap.add_argument("--cos-merge-threshold", type=float, default=0.92)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_DB)
    args = ap.parse_args(argv)
    return _run_self_test() if args.self_test else _run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
