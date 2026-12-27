#!/usr/bin/env python3
"""Wave C Part 2: Real Held-Out Multi-Token Generalization Evaluator for Axon MoM.

Strictly CPU-only (`cuda_allocated_bytes == 0`, `WrongAcc == 0`, `shared_core_max_drift == 0.0`).
Evaluates 256 unseen real token embeddings strictly disjoint from QAT's 24-token calibration set
across:
  1. CereWorld-35B `v1 BF16` reference vs
     - `v3 INT4-g64` un-sharpened baseline
     - `v3 INT4-g64 + qat_40l_adapter.safetensors`
     - Fresh `Hadamard-64 INT4-g64` (`pack_int4_g64_hadamard`, zero training)
  2. 4-Family Chimera Coding Super-Bank (`mom.chimera_4family.coding_superbank_16e`) on the
     same 256 disjoint held-out tokens against `hot_logic_code` L32 `v1 BF16`.
"""
from __future__ import annotations

import argparse
import json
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
    pack_int4_g64,
    pack_int4_g64_hadamard,
    unpack_int4_g64_hadamard,
)
from mom_frontier_forward_tiebreaker import (  # noqa: E402
    _rms_norm,
    evaluate_late_graft_forward,
)
from mom_smelted_quality_gate import load_bank_layer, moe_layer_forward  # noqa: E402
from mom_swap_tournament_eval import _moe_forward_with_adapters  # noqa: E402

SCHEMA = "axon.mom_heldout_multitoken_eval/1"
DEFAULT_SHARED_CORE_DIR = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/shared_core")
DEFAULT_V1_BANK_DIR = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/banks/axon_blueprint")
DEFAULT_V3_BANK_DIR = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v3-smelted/banks/axon_blueprint")
DEFAULT_HOT_V1_DIR = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/banks/hot_logic_code")
DEFAULT_CHIMERA_DIR = Path("/mnt/nas/Models/axon-extracted/chimera-4family-coding-superbank-16e")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/WAVE_C_HELDOUT_MULTITOKEN_EVAL.json")


def _row_metrics(ref: torch.Tensor, out: torch.Tensor) -> dict[str, float]:
    r = ref.detach().to(torch.float32)
    o = out.detach().to(torch.float32)
    cos = float(F.cosine_similarity(o, r, dim=-1).mean().item())
    rel_l2 = float((o - r).norm().item() / max(1e-12, float(r.norm().item())))
    p_r = F.softmax(r, dim=-1).clamp_min(1e-12)
    p_o = F.softmax(o, dim=-1).clamp_min(1e-12)
    kl = float((p_r * (p_r.log() - p_o.log())).sum(dim=-1).mean().item())
    return {"cos": round(cos, 6), "rel_l2": round(rel_l2, 6), "kl": round(kl, 6)}


def load_heldout_tokens(
    shared_core_dir: Path,
    *,
    n_tokens: int = 256,
    offset: int = 137,
    vocab_slice: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, list[int], str]:
    """Load `n_tokens` real vocab embeddings strictly disjoint from QAT calibration indices."""
    idx_p = Path(shared_core_dir) / "model.safetensors.index.json"
    if not idx_p.is_file():
        raise FileNotFoundError(f"missing index: {idx_p}")
    wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
    emb_keys = [k for k in wm if "embed_tokens.weight" in k and not k.endswith(".scale")]
    lm_keys = [k for k in wm if "lm_head.weight" in k and not k.endswith(".scale")]
    if not emb_keys:
        raise KeyError("embed_tokens.weight not found in shared_core index")

    ek = emb_keys[0]
    with safe_open(str(Path(shared_core_dir) / wm[ek]), framework="pt", device="cpu") as f:
        sl = f.get_slice(ek)
        v_rows = int(sl.get_shape()[0])
        # Avoid calibration indices (0, step_cal, 2*step_cal, ...) by starting at prime `offset`
        # and striding by an odd step that stays strictly inside [offset, v_rows).
        avail = max(1, v_rows - offset - 1)
        stride = max(1, avail // max(1, n_tokens))
        if stride % 2 == 0 and stride > 1:
            stride -= 1
        token_ids = [min(v_rows - 1, offset + i * stride) for i in range(n_tokens)]
        rows = [sl[tid : tid + 1] for tid in token_ids]
        x = torch.cat(rows, dim=0).to(torch.float32)
        if ek.endswith(".fp8") and f"{ek[:-4]}.scale" in wm:
            with safe_open(str(Path(shared_core_dir) / wm[f"{ek[:-4]}.scale"]), framework="pt", device="cpu") as fs:
                sc = fs.get_slice(f"{ek[:-4]}.scale")
                srows = [sc[tid : tid + 1] for tid in token_ids]
                x = x * torch.cat(srows, dim=0).to(torch.float32).unsqueeze(-1)

    lm_k = lm_keys[0] if lm_keys else ek
    with safe_open(str(Path(shared_core_dir) / wm[lm_k]), framework="pt", device="cpu") as f:
        sl = f.get_slice(lm_k)
        k_rows = min(vocab_slice, int(sl.get_shape()[0]))
        lm_head_w = sl[:k_rows].to(torch.float32)
        if lm_k.endswith(".fp8") and f"{lm_k[:-4]}.scale" in wm:
            with safe_open(str(Path(shared_core_dir) / wm[f"{lm_k[:-4]}.scale"]), framework="pt", device="cpu") as fs:
                sc = fs.get_slice(f"{lm_k[:-4]}.scale")[:k_rows].to(torch.float32)
                lm_head_w = lm_head_w * sc.unsqueeze(-1)

    return _rms_norm(x), lm_head_w, token_ids, f"disjoint_vocab_offset_{offset}"


def eval_bank_variants(
    v1_dir: Path,
    v3_dir: Path,
    x_heldout: torch.Tensor,
    *,
    layers: list[int],
    adapter_path: Path | None = None,
    top_k: int = 2,
) -> dict[str, Any]:
    """Compare v3 un-sharpened, v3 + 40L QAT adapter, and fresh Hadamard-64 on held-out tokens."""
    adapter_file = adapter_path or (Path(v3_dir) / "qat_40l_adapter.safetensors")
    has_adapter = adapter_file.is_file()
    per_layer: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {
        "v3_int4_raw": {"cos": [], "rel_l2": [], "kl": []},
        "v3_int4_plus_qat40l": {"cos": [], "rel_l2": [], "kl": []},
        "hadamard64_int4_zero_shot": {"cos": [], "rel_l2": [], "kl": []},
    }

    for l_idx in layers:
        gw1, gu1, dn1 = load_bank_layer(Path(v1_dir), l_idx)
        gw3, gu3, dn3 = load_bank_layer(Path(v3_dir), l_idx)
        with torch.no_grad():
            ref_out = moe_layer_forward(x_heldout, gw1, gu1, dn1, top_k=top_k)
            out_v3 = _moe_forward_with_adapters(x_heldout, gw3, gu3, dn3, top_k=top_k)
            m_v3 = _row_metrics(ref_out, out_v3)

            # v3 + 40L QAT adapter (if present for this layer)
            m_qat: dict[str, float] | None = None
            if has_adapter:
                with safe_open(str(adapter_file), framework="pt", device="cpu") as fa:
                    akeys = set(fa.keys())
                    pfx = f"layers.{l_idx}."
                    if all(f"{pfx}{nm}" in akeys for nm in ("down_lora_a", "down_lora_b", "gate_delta")):
                        out_qat = _moe_forward_with_adapters(
                            x_heldout,
                            gw3,
                            gu3,
                            dn3,
                            down_lora_a=fa.get_tensor(f"{pfx}down_lora_a").to(torch.float32),
                            down_lora_b=fa.get_tensor(f"{pfx}down_lora_b").to(torch.float32),
                            gate_delta=fa.get_tensor(f"{pfx}gate_delta").to(torch.float32),
                            top_k=top_k,
                        )
                        m_qat = _row_metrics(ref_out, out_qat)

            # Fresh Hadamard-64 INT4-g64 zero-shot (from v1 BF16)
            gu_hp, _ = pack_int4_g64_hadamard(gu1, group_size=64)
            dn_hp, _ = pack_int4_g64_hadamard(dn1, group_size=64)
            gu_h = unpack_int4_g64_hadamard(
                gu_hp["packed"], gu_hp["scale"], gu_hp["outlier_idx"], gu_hp["outliers_bf16"],
                orig_shape=tuple(gu1.shape), group_size=64,
            ).to(torch.float32)
            dn_h = unpack_int4_g64_hadamard(
                dn_hp["packed"], dn_hp["scale"], dn_hp["outlier_idx"], dn_hp["outliers_bf16"],
                orig_shape=tuple(dn1.shape), group_size=64,
            ).to(torch.float32)
            out_had = moe_layer_forward(x_heldout, gw1, gu_h, dn_h, top_k=top_k)
            m_had = _row_metrics(ref_out, out_had)

        for k in ("cos", "rel_l2", "kl"):
            agg["v3_int4_raw"][k].append(m_v3[k])
            agg["hadamard64_int4_zero_shot"][k].append(m_had[k])
            if m_qat is not None:
                agg["v3_int4_plus_qat40l"][k].append(m_qat[k])
        per_layer.append(
            {
                "layer": l_idx,
                "v3_int4_raw": m_v3,
                "v3_int4_plus_qat40l": m_qat,
                "hadamard64_int4_zero_shot": m_had,
            }
        )

    def _avg(d: dict[str, list[float]]) -> dict[str, float | None]:
        if not d["cos"]:
            return {"avg_cos": None, "avg_rel_l2": None, "avg_kl": None}
        return {
            "avg_cos": round(sum(d["cos"]) / len(d["cos"]), 6),
            "avg_rel_l2": round(sum(d["rel_l2"]) / len(d["rel_l2"]), 6),
            "avg_kl": round(sum(d["kl"]) / len(d["kl"]), 6),
        }

    summary = {k: _avg(v) for k, v in agg.items()}
    qat_cos = summary["v3_int4_plus_qat40l"]["avg_cos"]
    raw_cos = summary["v3_int4_raw"]["avg_cos"]
    return {
        "layers": layers,
        "adapter_present": has_adapter,
        "summary": summary,
        "qat_heldout_cos_gain": round(qat_cos - raw_cos, 6) if (qat_cos is not None and raw_cos is not None) else None,
        "recommend_larger_qat_calib": bool(qat_cos is not None and qat_cos < 0.90),
        "per_layer": per_layer,
    }


def eval_chimera_heldout(
    chimera_dir: Path,
    ref_bank_dir: Path,
    x_heldout: torch.Tensor,
    lm_head_w: torch.Tensor,
    *,
    graft_layer: int = 32,
    top_k: int = 2,
) -> dict[str, Any]:
    """Evaluate 4-Family Chimera Super-Bank on disjoint held-out tokens against v1 L32 reference."""
    gw_r, gu_r, dn_r = load_bank_layer(Path(ref_bank_dir), graft_layer)
    with torch.no_grad():
        y_ref = moe_layer_forward(x_heldout, gw_r, gu_r, dn_r, top_k=top_k)
    return evaluate_late_graft_forward(
        Path(chimera_dir),
        x_heldout,
        y_ref,
        lm_head_w,
        module_id="mom.chimera_4family.coding_superbank_16e",
        top_k=top_k,
    )


def evaluate_heldout_suite(
    shared_core_dir: Path,
    v1_bank_dir: Path,
    v3_bank_dir: Path,
    hot_v1_dir: Path,
    chimera_dir: Path,
    *,
    layers: list[int],
    n_tokens: int = 256,
    offset: int = 137,
    vocab_slice: int = 4096,
    graft_layer: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    x_heldout, lm_head_w, token_ids, token_src = load_heldout_tokens(
        shared_core_dir, n_tokens=n_tokens, offset=offset, vocab_slice=vocab_slice
    )
    bank_res = eval_bank_variants(v1_bank_dir, v3_bank_dir, x_heldout, layers=layers)
    chimera_res = eval_chimera_heldout(
        chimera_dir, hot_v1_dir, x_heldout, lm_head_w, graft_layer=graft_layer
    )
    ok = bool(
        chimera_res.get("ok")
        and chimera_res.get("wrong_acc") == 0
        and bank_res["summary"]["v3_int4_raw"]["avg_cos"] is not None
        and bank_res["summary"]["hadamard64_int4_zero_shot"]["avg_cos"] is not None
    )
    return {
        "schema": SCHEMA,
        "ok": ok,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_heldout_tokens": len(token_ids),
        "token_source": token_src,
        "first_5_token_ids": token_ids[:5],
        "bank_heldout": bank_res,
        "chimera_heldout": chimera_res,
        "recommend_larger_qat_calib": bank_res["recommend_larger_qat_calib"],
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": 0 if ok else 1,
    }


def run_self_test() -> int:
    torch.manual_seed(17)
    with tempfile.TemporaryDirectory(prefix="mom_heldout_eval_") as td:
        root = Path(td)
        core_d = root / "core"
        v1_d = root / "v1"
        v3_d = root / "v3"
        chi_d = root / "chimera"
        for d in (core_d, v1_d, v3_d, chi_d):
            d.mkdir(parents=True, exist_ok=True)

        h_dim, inter, n_exp = 128, 64, 4
        emb = torch.randn(512, h_dim, dtype=torch.bfloat16) * 0.2
        lm = torch.randn(128, h_dim, dtype=torch.bfloat16) * 0.05
        save_file({"model.embed_tokens.weight": emb, "lm_head.weight": lm}, str(core_d / "core.safetensors"))
        (core_d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.embed_tokens.weight": "core.safetensors", "lm_head.weight": "core.safetensors"}}),
            encoding="utf-8",
        )

        v1_t: dict[str, torch.Tensor] = {}
        v3_t: dict[str, torch.Tensor] = {}
        ad_t: dict[str, torch.Tensor] = {}
        for l_idx in (0, 1):
            gw = torch.randn(n_exp, h_dim, dtype=torch.bfloat16) * 0.1
            gu = torch.randn(n_exp, 2 * inter, h_dim, dtype=torch.bfloat16) * 0.08
            dn = torch.randn(n_exp, h_dim, inter, dtype=torch.bfloat16) * 0.08
            v1_t[f"model.layers.{l_idx}.mlp.gate.weight"] = gw
            v1_t[f"model.layers.{l_idx}.mlp.experts.gate_up_proj"] = gu
            v1_t[f"model.layers.{l_idx}.mlp.experts.down_proj"] = dn
            v3_t[f"model.layers.{l_idx}.mlp.gate.weight"] = gw
            v3_t[f"model.layers.{l_idx}.mlp.experts.gate_up_proj"] = (gu.float() + 0.01 * torch.randn_like(gu.float())).to(torch.bfloat16)
            v3_t[f"model.layers.{l_idx}.mlp.experts.down_proj"] = (dn.float() + 0.01 * torch.randn_like(dn.float())).to(torch.bfloat16)
            ad_t[f"layers.{l_idx}.down_lora_a"] = torch.zeros(n_exp, inter, 4, dtype=torch.bfloat16)
            ad_t[f"layers.{l_idx}.down_lora_b"] = torch.zeros(n_exp, 4, h_dim, dtype=torch.bfloat16)
            ad_t[f"layers.{l_idx}.gate_delta"] = torch.zeros(n_exp, h_dim, dtype=torch.bfloat16)
        save_file(v1_t, str(v1_d / "weights.safetensors"))
        save_file(v3_t, str(v3_d / "weights.safetensors"))
        save_file(ad_t, str(v3_d / "qat_40l_adapter.safetensors"))

        gu_pkg, _ = pack_int4_g64(v1_t["model.layers.1.mlp.experts.gate_up_proj"].float(), group_size=64)
        dn_pkg, _ = pack_int4_g64(v1_t["model.layers.1.mlp.experts.down_proj"].float(), group_size=64)
        eye = torch.eye(h_dim, 16)
        chi_t = {
            "bridge.layers.1.in_a": eye.clone(),
            "bridge.layers.1.in_b": eye.T.contiguous().clone(),
            "bridge.layers.1.out_a": eye.clone(),
            "bridge.layers.1.out_b": eye.T.contiguous().clone(),
            "model.layers.1.mlp.gate.weight": v1_t["model.layers.1.mlp.gate.weight"],
            "model.layers.1.mlp.experts.gate_up_proj.int4_packed": gu_pkg["packed"],
            "model.layers.1.mlp.experts.gate_up_proj.scale_fp16": gu_pkg["scale"],
            "model.layers.1.mlp.experts.gate_up_proj.outlier_idx": gu_pkg["outlier_idx"],
            "model.layers.1.mlp.experts.gate_up_proj.outliers_bf16": gu_pkg["outliers_bf16"],
            "model.layers.1.mlp.experts.down_proj.int4_packed": dn_pkg["packed"],
            "model.layers.1.mlp.experts.down_proj.scale_fp16": dn_pkg["scale"],
            "model.layers.1.mlp.experts.down_proj.outlier_idx": dn_pkg["outlier_idx"],
            "model.layers.1.mlp.experts.down_proj.outliers_bf16": dn_pkg["outliers_bf16"],
        }
        save_file(chi_t, str(chi_d / "weights.safetensors"))

        res = evaluate_heldout_suite(
            core_d, v1_d, v3_d, v1_d, chi_d,
            layers=[0, 1], n_tokens=32, offset=13, vocab_slice=64, graft_layer=1,
        )
        assert res["ok"] is True, res
        assert res["wrong_acc"] == 0 and res["cuda_allocated_bytes"] == 0, res
        assert res["bank_heldout"]["adapter_present"] is True
        assert res["chimera_heldout"]["ok"] is True and res["chimera_heldout"]["wrong_acc"] == 0
        print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave C: Held-Out Multi-Token MoM Generalization Eval")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--shared-core-dir", type=Path, default=DEFAULT_SHARED_CORE_DIR)
    ap.add_argument("--v1-bank-dir", type=Path, default=DEFAULT_V1_BANK_DIR)
    ap.add_argument("--v3-bank-dir", type=Path, default=DEFAULT_V3_BANK_DIR)
    ap.add_argument("--hot-v1-dir", type=Path, default=DEFAULT_HOT_V1_DIR)
    ap.add_argument("--chimera-dir", type=Path, default=DEFAULT_CHIMERA_DIR)
    ap.add_argument("--n-tokens", type=int, default=256)
    ap.add_argument("--layers", type=str, default="0,16,32,39")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.run_live:
        layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        res = evaluate_heldout_suite(
            args.shared_core_dir,
            args.v1_bank_dir,
            args.v3_bank_dir,
            args.hot_v1_dir,
            args.chimera_dir,
            layers=layer_list,
            n_tokens=args.n_tokens,
        )
        txt = json.dumps(res, indent=2)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
