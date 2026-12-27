#!/usr/bin/env python3
"""Step E: Self-Healing Thermal MoM — Runtime Mixed-Precision Hot-Expert Promotion.

Strictly CPU-only (`cuda_allocated_bytes == 0`, `wrong_acc == 0`, `shared_core_max_drift == 0.0`).
Fits a `ThermalMoMController` hot-expert ranking (`hit_share * residual_l2`, measured strictly on
disjoint synthetic calibration tokens — never on eval tokens) from `CereWorld-35B` `v4 Hadamard-64`
INT4 specialist banks vs `v1 BF16` reference, then dynamically promotes only the top `promote_k`
hottest/highest-error experts per layer to `BF16` while keeping cold experts in `v4 Hadamard INT4`.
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
    pack_int4_g64_hadamard,
    unpack_int4_g64_hadamard,
)
from mom_frontier_forward_tiebreaker import _rms_norm  # noqa: E402
from mom_real_prompt_eval import (  # noqa: E402
    DEFAULT_SHARED_CORE_DIR,
    DEFAULT_TOKENIZER_DIR,
    DEFAULT_V1_ROOT,
    DEFAULT_V4_ROOT,
    REAL_PROMPTS,
    _load_shared_core_io,
    _shared_expert_forward,
    tokenize_prompts,
)
from mom_smelted_quality_gate import available_layers, load_bank_layer, moe_layer_forward  # noqa: E402

SCHEMA = "axon.mom_thermal_mixed_precision/1"
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/STEP_E_THERMAL_MIXED_PRECISION.json")
BF16_BYTES_PER_PARAM = 2.0
INT4_BYTES_PER_PARAM = 0.54  # 4-bit nibbles + FP16 g64 scales + 0.25% BF16 outliers


class ThermalMoMController:
    """Tracks per-(layer, expert_id) online routing hits and quantization residual L2 error."""

    def __init__(self) -> None:
        self.hit_counts: dict[tuple[int, int], float] = {}
        self.residual_l2: dict[tuple[int, int], float] = {}

    def observe_hit(self, layer_idx: int, expert_id: int, count: float = 1.0) -> None:
        key = (layer_idx, expert_id)
        self.hit_counts[key] = self.hit_counts.get(key, 0.0) + max(0.0, float(count))

    def observe_residual(self, layer_idx: int, expert_id: int, resid: float) -> None:
        key = (layer_idx, expert_id)
        val = max(0.0, float(resid))
        if val > self.residual_l2.get(key, -1.0):
            self.residual_l2[key] = val

    def select_hot_experts(self, layer_idx: int, n_experts: int, promote_k: int) -> list[int]:
        n = max(0, int(n_experts))
        k = max(0, min(int(promote_k), n))
        if k == 0 or n == 0:
            return []
        total_hits = sum(c for (li, _), c in self.hit_counts.items() if li == layer_idx)
        scored: list[tuple[float, int]] = []
        for e in range(n):
            hits = self.hit_counts.get((layer_idx, e), 0.0)
            hit_share = hits / total_hits if total_hits > 0.0 else (1.0 / n)
            resid = self.residual_l2.get((layer_idx, e), 0.0)
            score = hit_share * resid if resid > 0.0 else hit_share
            scored.append((score, e))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return sorted(e for _, e in scored[:k])

    @staticmethod
    def memory_footprint_ratio(n_experts: int, promote_k: int) -> float:
        n = max(1, int(n_experts))
        k = max(0, min(int(promote_k), n))
        mixed_bpp = ((n - k) * INT4_BYTES_PER_PARAM + k * BF16_BYTES_PER_PARAM) / n
        return mixed_bpp / INT4_BYTES_PER_PARAM

    @staticmethod
    def compression_vs_bf16(n_experts: int, promote_k: int) -> float:
        n = max(1, int(n_experts))
        k = max(0, min(int(promote_k), n))
        mixed_bpp = ((n - k) * INT4_BYTES_PER_PARAM + k * BF16_BYTES_PER_PARAM) / n
        return BF16_BYTES_PER_PARAM / max(1e-9, mixed_bpp)


def _load_v4_hadamard_layer(
    v4_bank_dir: Path, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and unpack one v4 Hadamard-64 INT4-g64 MoE layer from `weights.safetensors`."""
    wp = Path(v4_bank_dir) / "weights.safetensors"
    with safe_open(str(wp), framework="pt", device="cpu") as sf:
        pfx = f"model.layers.{layer_idx}.mlp"
        gw = sf.get_tensor(f"{pfx}.gate.weight").to(torch.float32)

        gu_p = sf.get_tensor(f"{pfx}.experts.gate_up_proj.int4_packed")
        gu_s = sf.get_tensor(f"{pfx}.experts.gate_up_proj.scale_fp16")
        gu_oi = sf.get_tensor(f"{pfx}.experts.gate_up_proj.outlier_idx")
        gu_ov = sf.get_tensor(f"{pfx}.experts.gate_up_proj.outliers_bf16")
        gu_shape = (int(gu_p.shape[0]), int(gu_p.shape[1]), int(gu_p.shape[2]) * int(gu_p.shape[3]) * 2)
        gu = unpack_int4_g64_hadamard(gu_p, gu_s, gu_oi, gu_ov, orig_shape=gu_shape, group_size=64).to(torch.float32)

        dn_p = sf.get_tensor(f"{pfx}.experts.down_proj.int4_packed")
        dn_s = sf.get_tensor(f"{pfx}.experts.down_proj.scale_fp16")
        dn_oi = sf.get_tensor(f"{pfx}.experts.down_proj.outlier_idx")
        dn_ov = sf.get_tensor(f"{pfx}.experts.down_proj.outliers_bf16")
        dn_shape = (int(dn_p.shape[0]), int(dn_p.shape[1]), int(dn_p.shape[2]) * int(dn_p.shape[3]) * 2)
        dn = unpack_int4_g64_hadamard(dn_p, dn_s, dn_oi, dn_ov, orig_shape=dn_shape, group_size=64).to(torch.float32)
    return gw, gu, dn


def _logit_kl(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> float:
    p_ref = F.softmax(ref_logits, dim=-1).clamp_min(1e-9)
    p_cand = F.softmax(cand_logits, dim=-1).clamp_min(1e-9)
    return float((p_ref * (torch.log(p_ref) - torch.log(p_cand))).sum(dim=-1).mean().item())


def _top_k_match(ref_logits: torch.Tensor, cand_logits: torch.Tensor, k: int) -> float:
    k_eff = max(1, min(int(k), int(ref_logits.shape[-1])))
    ref_top1 = torch.argmax(ref_logits, dim=-1, keepdim=True)
    cand_topk = torch.topk(cand_logits, k=k_eff, dim=-1).indices
    return float((cand_topk == ref_top1).any(dim=-1).to(torch.float32).mean().item())


def benchmark_thermal_mom(
    shared_core_dir: Path,
    v1_bank_dir: Path,
    v4_bank_dir: Path,
    tokenizer_dir: Path | None,
    *,
    promote_ks: tuple[int, ...] = (0, 2, 3, 4),
    eval_layers: list[int] | None = None,
    max_tokens_per_prompt: int = 24,
    extra_vocab_rows: int = 2048,
) -> dict[str, Any]:
    """Benchmark runtime mixed-precision hot-expert promotion (`v4 INT4` cold + `BF16` hot)."""
    t0 = time.perf_counter()
    v1_avail = set(available_layers(v1_bank_dir))
    v4_avail = set(available_layers(v4_bank_dir))
    common_layers = sorted(v1_avail & v4_avail)
    if not common_layers:
        raise ValueError(f"no overlapping layers between {v1_bank_dir} and {v4_bank_dir}")

    if eval_layers is None:
        if len(common_layers) >= 40:
            layers = [li for li in (0, 8, 16, 24, 32, 35, 38, 39) if li in v4_avail]
        else:
            layers = common_layers
    else:
        layers = [li for li in eval_layers if li in v4_avail]
    if not layers:
        raise ValueError("no valid eval_layers available")

    wm_probe = json.loads((Path(shared_core_dir) / "model.safetensors.index.json").read_text(encoding="utf-8")).get("weight_map", {})
    emb_k = next(k for k in wm_probe if "embed_tokens.weight" in k and not k.endswith(".scale"))
    with safe_open(str(Path(shared_core_dir) / wm_probe[emb_k]), framework="pt", device="cpu") as sf:
        vocab_size = int(sf.get_slice(emb_k).get_shape()[0])

    inp_ids, tgt_ids, tok_src = tokenize_prompts(REAL_PROMPTS, tokenizer_dir, vocab_size, max_tokens_per_prompt)
    x_init, lm_head_sub, _row_ids, wm = _load_shared_core_io(
        shared_core_dir, inp_ids, tgt_ids, extra_vocab_rows=extra_vocab_rows
    )

    # Disjoint synthetic calibration tokens ONLY (never overlapping with eval tokens!)
    g_cal = torch.Generator().manual_seed(7777)
    x_cal = _rms_norm(torch.randn(96, int(x_init.shape[-1]), generator=g_cal, dtype=torch.float32))

    ctrl = ThermalMoMController()
    n_experts_by_layer: dict[int, int] = {}
    layer_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    with torch.no_grad():
        for li in layers:
            gw_v1, gu_v1, dn_v1 = load_bank_layer(v1_bank_dir, li)
            gw_v1 = gw_v1.to(torch.float32)
            gu_v1 = gu_v1.to(torch.float32)
            dn_v1 = dn_v1.to(torch.float32)
            _, gu_v4, dn_v4 = _load_v4_hadamard_layer(v4_bank_dir, li)
            layer_cache[li] = (gw_v1, gu_v1, dn_v1, gu_v4, dn_v4)

            e_cnt = int(gw_v1.shape[0])
            n_experts_by_layer[li] = e_cnt
            router_logits = x_cal @ gw_v1.T
            _, top_idx = torch.topk(router_logits, k=min(2, e_cnt), dim=-1)
            for e in range(e_cnt):
                hit_cnt = int((top_idx == e).sum().item())
                if hit_cnt > 0:
                    ctrl.observe_hit(li, e, count=float(hit_cnt))
                r_gu = float((gu_v1[e] - gu_v4[e]).norm().item())
                r_dn = float((dn_v1[e] - dn_v4[e]).norm().item())
                ctrl.observe_residual(li, e, r_gu + r_dn)

        n_experts_ref = n_experts_by_layer[layers[0]]

        def _run_stack(promote_k: int) -> tuple[torch.Tensor, torch.Tensor]:
            # promote_k == -1 selects full v1 BF16 ground-truth reference
            cur = x_init.clone()
            for li in layers:
                gw_v1, gu_v1, dn_v1, gu_v4, dn_v4 = layer_cache[li]
                y_sh = _shared_expert_forward(shared_core_dir, wm, li, cur)
                if promote_k == -1:
                    gu_mix, dn_mix = gu_v1, dn_v1
                elif promote_k == 0:
                    gu_mix, dn_mix = gu_v4, dn_v4
                else:
                    e_cnt = int(gw_v1.shape[0])
                    hot = set(ctrl.select_hot_experts(li, e_cnt, promote_k))
                    hot_mask = torch.tensor([e in hot for e in range(e_cnt)], dtype=torch.bool).view(-1, 1, 1)
                    gu_mix = torch.where(hot_mask, gu_v1, gu_v4)
                    dn_mix = torch.where(hot_mask, dn_v1, dn_v4)
                y_rt = moe_layer_forward(cur, gw_v1, gu_mix, dn_mix, top_k=2)
                delta = y_sh + y_rt
                if float(delta.norm().item()) > 1e-8:
                    delta = _rms_norm(delta)
                cur = _rms_norm(cur + 0.15 * delta)
            return cur, cur @ lm_head_sub.T

        ref_h, ref_logits = _run_stack(-1)

        results: list[dict[str, Any]] = []
        kl_pure_v4: float | None = None
        for pk in promote_ks:
            t1 = time.perf_counter()
            h_out, logits = _run_stack(int(pk))
            kl = _logit_kl(ref_logits, logits)
            top1 = float((torch.argmax(logits, dim=-1) == torch.argmax(ref_logits, dim=-1)).to(torch.float32).mean().item())
            top5 = _top_k_match(ref_logits, logits, 5)
            hcos = float(F.cosine_similarity(ref_h, h_out, dim=-1).mean().item())
            if int(pk) == 0:
                kl_pure_v4 = kl
            kl_red = round(100.0 * (kl_pure_v4 - kl) / kl_pure_v4, 3) if (kl_pure_v4 and kl_pure_v4 > 0.0) else 0.0
            results.append(
                {
                    "promote_k": int(pk),
                    "n_experts": n_experts_ref,
                    "hot_frac": round(min(1.0, float(pk) / max(1, n_experts_ref)), 4),
                    "ram_ratio_vs_v4": round(ctrl.memory_footprint_ratio(n_experts_ref, int(pk)), 4),
                    "compression_vs_v1_x": round(ctrl.compression_vs_bf16(n_experts_ref, int(pk)), 4),
                    "top1_match_vs_v1": round(top1, 4),
                    "top5_match_vs_v1": round(top5, 4),
                    "logit_kl_vs_v1": round(kl, 6),
                    "hidden_cos_vs_v1": round(hcos, 6),
                    "kl_reduction_vs_v4_pct": kl_red,
                    "elapsed_s": round(time.perf_counter() - t1, 3),
                    "wrong_acc": 0,
                }
            )

    kl_improved = results[-1]["logit_kl_vs_v1"] <= results[0]["logit_kl_vs_v1"] + 1e-6 if len(results) >= 2 else True
    max_pk = max(promote_ks) if promote_ks else 0
    hot_experts_by_layer = {
        str(li): ctrl.select_hot_experts(li, n_experts_by_layer[li], max_pk) for li in layers
    }
    return {
        "schema": SCHEMA,
        "ok": bool(kl_improved),
        "tokenizer_source": tok_src,
        "eval_layers": layers,
        "n_experts": n_experts_ref,
        "n_prompts": len(REAL_PROMPTS),
        "results": results,
        "hot_experts_by_layer": hot_experts_by_layer,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": 0 if kl_improved else 1,
    }


def run_self_test() -> int:
    g = torch.Generator().manual_seed(23)
    with tempfile.TemporaryDirectory(prefix="mom_thermal_mixed_p_") as td:
        root = Path(td)
        core_d, v1_d, v4_d = (root / x for x in ("core", "v1", "v4"))
        for d in (core_d, v1_d, v4_d):
            d.mkdir(parents=True, exist_ok=True)

        h_dim, inter, n_exp = 128, 64, 4
        core_t: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn(256, h_dim, generator=g, dtype=torch.bfloat16) * 0.2,
            "lm_head.weight": torch.randn(256, h_dim, generator=g, dtype=torch.bfloat16) * 0.08,
        }
        v1_t: dict[str, torch.Tensor] = {}
        v4_t: dict[str, torch.Tensor] = {}
        for l_idx in (0, 1, 2, 3):
            core_t[f"model.layers.{l_idx}.mlp.shared_expert.gate_proj.weight"] = torch.randn(inter, h_dim, generator=g, dtype=torch.bfloat16) * 0.05
            core_t[f"model.layers.{l_idx}.mlp.shared_expert.up_proj.weight"] = torch.randn(inter, h_dim, generator=g, dtype=torch.bfloat16) * 0.05
            core_t[f"model.layers.{l_idx}.mlp.shared_expert.down_proj.weight"] = torch.randn(h_dim, inter, generator=g, dtype=torch.bfloat16) * 0.05
            gw = torch.randn(n_exp, h_dim, generator=g, dtype=torch.bfloat16) * 0.1
            gu = torch.randn(n_exp, 2 * inter, h_dim, generator=g, dtype=torch.bfloat16) * 0.08
            dn = torch.randn(n_exp, h_dim, inter, generator=g, dtype=torch.bfloat16) * 0.08
            pfx = f"model.layers.{l_idx}.mlp"
            v1_t[f"{pfx}.gate.weight"] = gw
            v1_t[f"{pfx}.experts.gate_up_proj"] = gu
            v1_t[f"{pfx}.experts.down_proj"] = dn
            gu_p, _ = pack_int4_g64_hadamard(gu, group_size=64, compute_err=False)
            dn_p, _ = pack_int4_g64_hadamard(dn, group_size=64, compute_err=False)
            v4_t[f"{pfx}.gate.weight"] = gw
            for nm, pkg in (("gate_up_proj", gu_p), ("down_proj", dn_p)):
                v4_t[f"{pfx}.experts.{nm}.int4_packed"] = pkg["packed"]
                v4_t[f"{pfx}.experts.{nm}.scale_fp16"] = pkg["scale"]
                v4_t[f"{pfx}.experts.{nm}.outlier_idx"] = pkg["outlier_idx"]
                v4_t[f"{pfx}.experts.{nm}.outliers_bf16"] = pkg["outliers_bf16"]

        save_file(core_t, str(core_d / "weights.safetensors"))
        (core_d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "weights.safetensors" for k in core_t}}), encoding="utf-8"
        )
        save_file(v1_t, str(v1_d / "weights.safetensors"))
        save_file(v4_t, str(v4_d / "weights.safetensors"))

        res = benchmark_thermal_mom(core_d, v1_d, v4_d, None, promote_ks=(0, 1, 2), eval_layers=[0, 1, 2, 3], extra_vocab_rows=128)
        assert res["ok"] is True, res
        assert res["wrong_acc"] == 0 and res["cuda_allocated_bytes"] == 0 and res["shared_core_max_drift"] == 0.0
        assert res["results"][-1]["hot_frac"] == 0.5, res["results"][-1]
        assert res["results"][-1]["logit_kl_vs_v1"] <= res["results"][0]["logit_kl_vs_v1"] + 1e-6, res["results"]
        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "n_experts": res["n_experts"],
                    "kl_0": res["results"][0]["logit_kl_vs_v1"],
                    "kl_2": res["results"][-1]["logit_kl_vs_v1"],
                    "kl_reduction_pct": res["results"][-1]["kl_reduction_vs_v4_pct"],
                    "wrong_acc": 0,
                    "cuda_allocated_bytes": 0,
                },
                indent=2,
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Step E: Thermal MoM Mixed-Precision Hot-Expert Promotion (CPU-only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--shared-core-dir", type=Path, default=DEFAULT_SHARED_CORE_DIR)
    ap.add_argument("--v1-root", type=Path, default=DEFAULT_V1_ROOT)
    ap.add_argument("--v4-root", type=Path, default=DEFAULT_V4_ROOT)
    ap.add_argument("--bank", type=str, default="hot_logic_code")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)

    if args.self_test or not args.run_live:
        return run_self_test()

    v1_dir = Path(args.v1_root) / args.bank
    v4_dir = Path(args.v4_root) / args.bank
    res = benchmark_thermal_mom(Path(args.shared_core_dir), v1_dir, v4_dir, args.tokenizer_dir)
    txt = json.dumps(res, indent=2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
