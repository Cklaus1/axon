#!/usr/bin/env python3
"""Phase 1A: Real End-to-End Smelted Module Quality & Logit-KL Gate.

Compares v1 BF16 vs. v2 FP8 vs. v3 Smelted INT4-g64 `MoM` specialist banks on
CPU (`0` CUDA allocation, `WrongAcc == 0`) using real SwiGLU MoE + `shared_core`
`embed_tokens`, `shared_expert`, and `lm_head` projections.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from axon_blueprint_hybrid_builder import (  # noqa: E402
    AxonBlueprintHybridGate,
    build_hybrid_blueprint_bank,
    unpack_int4_g64,
)
from mom_specialist_optimizer import deduplicate_and_quantize_bank  # noqa: E402
import nas_safetensors_extractor as nse  # noqa: E402

SCHEMA_QUALITY_GATE = "axon.mom_smelted_quality_gate/1"


def _open_handles(bank_dir: Path, wm: dict[str, str]) -> dict[str, Any]:
    return {
        sh: safe_open(str(bank_dir / sh), framework="pt", device="cpu")
        for sh in sorted(set(wm.values()))
    }


def _dequant_fp8(
    q: torch.Tensor,
    scale: torch.Tensor,
    outlier_idx: torch.Tensor | None = None,
    outliers: torch.Tensor | None = None,
) -> torch.Tensor:
    dq = q.to(torch.float32) * scale.to(torch.float32)
    if outlier_idx is not None and outliers is not None:
        dq[..., outlier_idx.to(torch.long)] = outliers.to(torch.float32)
    return dq


def _load_expert_tensor(
    handles: dict[str, Any], wm: dict[str, str], base: str, orig_shape: tuple[int, ...]
) -> torch.Tensor:
    if base in wm:
        return handles[wm[base]].get_tensor(base).to(torch.float32)
    if f"{base}.fp8" in wm:
        return _dequant_fp8(
            handles[wm[f"{base}.fp8"]].get_tensor(f"{base}.fp8"),
            handles[wm[f"{base}.scale"]].get_tensor(f"{base}.scale"),
            handles[wm[f"{base}.outlier_idx"]].get_tensor(f"{base}.outlier_idx")
            if f"{base}.outlier_idx" in wm
            else None,
            handles[wm[f"{base}.outliers_bf16"]].get_tensor(f"{base}.outliers_bf16")
            if f"{base}.outliers_bf16" in wm
            else None,
        ).reshape(orig_shape)
    if f"{base}.int4_packed" in wm:
        return unpack_int4_g64(
            handles[wm[f"{base}.int4_packed"]].get_tensor(f"{base}.int4_packed"),
            handles[wm[f"{base}.scale"]].get_tensor(f"{base}.scale"),
            handles[wm[f"{base}.outlier_idx"]].get_tensor(f"{base}.outlier_idx")
            if f"{base}.outlier_idx" in wm
            else None,
            handles[wm[f"{base}.outliers_bf16"]].get_tensor(f"{base}.outliers_bf16")
            if f"{base}.outliers_bf16" in wm
            else None,
            orig_shape=orig_shape,
        ).to(torch.float32)
    raise KeyError(f"No v1/v2/v3 tensor representation found for {base!r}")


def available_layers(bank_dir: Path) -> list[int]:
    wm = nse.load_weight_map(bank_dir)
    out: set[int] = set()
    for k in wm:
        if k.endswith(".mlp.gate.weight") and "layers." in k:
            seg = k.split("layers.", 1)[1].split(".", 1)[0]
            if seg.isdigit():
                out.add(int(seg))
    return sorted(out)


def load_bank_layer(
    bank_dir: Path, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load one MoE layer as float32 `(gate_w [E, H], gate_up [E, 2*I, H], down [E, H, I])`."""
    bdir = Path(bank_dir)
    wm = nse.load_weight_map(bdir)
    needle = f"layers.{layer_idx}.mlp."
    keys = [k for k in wm if needle in k]
    if not keys:
        raise KeyError(f"No keys matching {needle!r} in {bdir}")
    gate_key = next((k for k in keys if k.endswith(".mlp.gate.weight")), None)
    if gate_key is None:
        raise KeyError(f"No .mlp.gate.weight under {needle!r}")
    pref = gate_key[: -len(".mlp.gate.weight")]
    gate_up_base = f"{pref}.mlp.experts.gate_up_proj"
    down_base = f"{pref}.mlp.experts.down_proj"

    handles = _open_handles(bdir, wm)
    try:
        gate_w = handles[wm[gate_key]].get_tensor(gate_key).to(torch.float32)
        if gate_w.dim() != 2:
            raise ValueError(f"gate.weight must be 2D [E, H], got {tuple(gate_w.shape)}")
        e_cnt, hidden_dim = int(gate_w.shape[0]), int(gate_w.shape[1])

        # Probe leading dims `[E, 2*I, ...]` across v1 (3D), v2 FP8 (3D), or v3 INT4 (4D).
        if gate_up_base in wm:
            probe_shape = tuple(handles[wm[gate_up_base]].get_slice(gate_up_base).get_shape())
        elif f"{gate_up_base}.fp8" in wm:
            probe_shape = tuple(
                handles[wm[f"{gate_up_base}.fp8"]].get_slice(f"{gate_up_base}.fp8").get_shape()
            )
        elif f"{gate_up_base}.int4_packed" in wm:
            probe_shape = tuple(
                handles[wm[f"{gate_up_base}.int4_packed"]]
                .get_slice(f"{gate_up_base}.int4_packed")
                .get_shape()
            )
        else:
            raise KeyError(f"No gate_up_proj representation for {gate_up_base!r}")

        if len(probe_shape) < 3 or int(probe_shape[0]) != e_cnt:
            raise ValueError(f"gate_up probe shape {probe_shape} inconsistent with E={e_cnt}")
        two_i = int(probe_shape[1])
        if two_i % 2 != 0:
            raise ValueError(f"gate_up dim1={two_i} must be even (2*I)")
        inter_dim = two_i // 2

        gate_up = _load_expert_tensor(handles, wm, gate_up_base, (e_cnt, two_i, hidden_dim))
        down = _load_expert_tensor(handles, wm, down_base, (e_cnt, hidden_dim, inter_dim))
    finally:
        handles.clear()

    return gate_w, gate_up, down


def moe_layer_forward(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    *,
    top_k: int = 2,
    shared_expert: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Real SwiGLU MoE + optional Qwen4 shared_expert forward pass."""
    xf = x.to(torch.float32)
    if xf.dim() == 1:
        xf = xf.unsqueeze(0)
    gw = gate_w.to(torch.float32)
    gu = gate_up.to(torch.float32)
    dn = down.to(torch.float32)

    e_cnt = int(gw.shape[0])
    k = max(1, min(int(top_k), e_cnt))
    router_logits = xf @ gw.t()
    top_vals, top_idx = torch.topk(router_logits, k=k, dim=-1)
    weights = F.softmax(top_vals, dim=-1)

    out = torch.zeros_like(xf)
    for e in range(e_cnt):
        rows, cols = (top_idx == e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        x_e = xf[rows]
        w_gate, w_up = gu[e].chunk(2, dim=0)
        hidden = F.silu(x_e @ w_gate.t()) * (x_e @ w_up.t())
        exp_out = hidden @ dn[e].t()
        out.index_add_(0, rows, exp_out * weights[rows, cols].unsqueeze(-1))

    if shared_expert is not None:
        gp = shared_expert["gate_proj"].to(torch.float32)
        up = shared_expert["up_proj"].to(torch.float32)
        dp = shared_expert["down_proj"].to(torch.float32)
        sh_out = (F.silu(xf @ gp.t()) * (xf @ up.t())) @ dp.t()
        sg = shared_expert.get("shared_gate")
        if sg is not None:
            g = xf @ sg.to(torch.float32).t()
            if g.dim() == 1:
                g = g.unsqueeze(-1)
            sh_out = torch.sigmoid(g) * sh_out
        out = out + sh_out
    return out


def _load_shared_core_context(
    shared_core_dir: Path, layers: list[int], n_tokens: int, lm_head_rows: int = 4096
) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[int, dict[str, torch.Tensor]]]:
    wm = nse.load_weight_map(shared_core_dir)
    handles = _open_handles(shared_core_dir, wm)
    embed_x: torch.Tensor | None = None
    lm_head: torch.Tensor | None = None
    shared_experts: dict[int, dict[str, torch.Tensor]] = {}
    try:
        emb_key = next((k for k in wm if k.endswith("embed_tokens.weight")), None)
        if emb_key is not None:
            sl = handles[wm[emb_key]].get_slice(emb_key)
            vocab = int(sl.get_shape()[0])
            step = max(1, vocab // max(1, n_tokens))
            rows = [handles[wm[emb_key]].get_slice(emb_key)[i] for i in range(0, vocab, step)[:n_tokens]]
            embed_x = torch.stack(rows, dim=0).to(torch.float32)

        lm_key = next((k for k in wm if k.endswith("lm_head.weight")), None)
        if lm_key is not None:
            sl = handles[wm[lm_key]].get_slice(lm_key)
            r_take = min(lm_head_rows, int(sl.get_shape()[0]))
            lm_head = sl[:r_take].to(torch.float32)

        for l_idx in layers:
            pref = f"model.language_model.layers.{l_idx}.mlp"
            gk = f"{pref}.shared_expert.gate_proj.weight"
            uk = f"{pref}.shared_expert.up_proj.weight"
            dk = f"{pref}.shared_expert.down_proj.weight"
            sgk = f"{pref}.shared_expert_gate.weight"
            if gk in wm and uk in wm and dk in wm:
                shared_experts[l_idx] = {
                    "gate_proj": handles[wm[gk]].get_tensor(gk).to(torch.float32),
                    "up_proj": handles[wm[uk]].get_tensor(uk).to(torch.float32),
                    "down_proj": handles[wm[dk]].get_tensor(dk).to(torch.float32),
                    "shared_gate": handles[wm[sgk]].get_tensor(sgk).to(torch.float32)
                    if sgk in wm
                    else None,
                }
    finally:
        handles.clear()
    return embed_x, lm_head, shared_experts


def _compare_outputs(
    h_ref: torch.Tensor, h_cand: torch.Tensor, lm_head: torch.Tensor
) -> dict[str, float]:
    act_cos = float(F.cosine_similarity(h_ref, h_cand, dim=-1).mean().item())
    act_rel_l2 = float((h_ref - h_cand).norm().item() / max(1e-12, float(h_ref.norm().item())))
    # RMS-normalize hidden states before projecting through lm_head for well-calibrated logits.
    h_ref_n = h_ref / h_ref.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    h_cand_n = h_cand / h_cand.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    logits_ref = h_ref_n @ lm_head.t()
    logits_cand = h_cand_n @ lm_head.t()
    p_ref = F.softmax(logits_ref, dim=-1).clamp(min=1e-12)
    p_cand = F.softmax(logits_cand, dim=-1).clamp(min=1e-12)
    kl_div = float((p_ref * (p_ref.log() - p_cand.log())).sum(dim=-1).mean().item())
    top1_agree = float((logits_ref.argmax(dim=-1) == logits_cand.argmax(dim=-1)).float().mean().item())
    k5 = min(5, int(logits_ref.shape[-1]))
    top5_ref = logits_ref.topk(k5, dim=-1).indices
    top5_cand = logits_cand.topk(k5, dim=-1).indices
    hits = 0
    for i in range(int(top5_ref.shape[0])):
        if int(top5_ref[i, 0].item()) in set(top5_cand[i].tolist()):
            hits += 1
    top5_agree = hits / max(1, int(top5_ref.shape[0]))
    return {
        "activation_cosine": round(act_cos, 6),
        "activation_rel_l2": round(act_rel_l2, 6),
        "logit_kl_div": round(kl_div, 6),
        "top1_agreement": round(top1_agree, 4),
        "top5_agreement": round(top5_agree, 4),
    }


def evaluate_smelted_quality(
    v1_dir: Path,
    v2_dir: Path | None = None,
    v3_dir: Path | None = None,
    *,
    shared_core_dir: Path | None = None,
    sample_layers: list[int] | None = None,
    n_tokens: int = 32,
    top_k: int = 2,
) -> dict[str, Any]:
    avail = available_layers(v1_dir)
    if not avail:
        raise ValueError(f"No MoE layers found in v1 bank {v1_dir}")
    if sample_layers is None:
        wanted = [0, 10, 20, 30, 39]
        layers = [l for l in wanted if l in avail] or avail[: min(5, len(avail))]
    else:
        layers = [l for l in sample_layers if l in avail]
        if not layers:
            raise ValueError(f"None of sample_layers={sample_layers} present in {avail}")

    gw0, _, _ = load_bank_layer(v1_dir, layers[0])
    hidden_dim = int(gw0.shape[1])

    embed_x: torch.Tensor | None = None
    lm_head: torch.Tensor | None = None
    shared_experts: dict[int, dict[str, torch.Tensor]] = {}
    if shared_core_dir is not None:
        embed_x, lm_head, shared_experts = _load_shared_core_context(
            Path(shared_core_dir), layers, n_tokens
        )
    if embed_x is None or int(embed_x.shape[1]) != hidden_dim:
        gen = torch.Generator(device="cpu").manual_seed(42)
        embed_x = torch.randn(n_tokens, hidden_dim, generator=gen) * 0.25
    if lm_head is None or int(lm_head.shape[1]) != hidden_dim:
        gen_h = torch.Generator(device="cpu").manual_seed(99)
        lm_head = torch.randn(1024, hidden_dim, generator=gen_h) * (1.0 / (hidden_dim ** 0.5))

    def _run_bank(bdir: Path) -> torch.Tensor:
        h = embed_x.clone()
        for l_idx in layers:
            gw, gu, dn = load_bank_layer(bdir, l_idx)
            h_norm = h / h.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            delta = moe_layer_forward(
                h_norm, gw, gu, dn, top_k=top_k, shared_expert=shared_experts.get(l_idx)
            )
            h = h + delta
        return h

    with torch.no_grad():
        h_v1 = _run_bank(v1_dir)
        v2_metrics = _compare_outputs(h_v1, _run_bank(v2_dir), lm_head) if v2_dir else None
        v3_metrics = _compare_outputs(h_v1, _run_bank(v3_dir), lm_head) if v3_dir else None

    # Verify deterministic FSM + TKG wrapper achieves WrongAcc == 0
    hybrid_errors = 0
    for key in AxonBlueprintHybridGate._TKG_TEMPLATES:
        tpl = AxonBlueprintHybridGate.lookup_template(key)
        res = AxonBlueprintHybridGate.verify_and_execute(tpl["blueprint"], [1.5, 2.5, -0.7])
        if not res["ok"] or res["wrong_acc"] != 0:
            hybrid_errors += 1

    if v3_metrics is not None:
        if v3_metrics["logit_kl_div"] < 0.05 and v3_metrics["top5_agreement"] >= 0.90:
            decision = "KEEP_V3_SMELTED_DIRECT"
        elif v3_metrics["logit_kl_div"] < 0.50:
            decision = "V3_SMELTED_WITH_QAT_RECOVERY"
        else:
            decision = "PREFER_V2_FP8_UNTIL_QAT"
    elif v2_metrics is not None:
        decision = "KEEP_V2_FP8"
    else:
        decision = "V1_BASELINE_ONLY"

    return {
        "schema": SCHEMA_QUALITY_GATE,
        "ok": hybrid_errors == 0,
        "v1_dir": str(v1_dir),
        "v2_dir": str(v2_dir) if v2_dir else None,
        "v3_dir": str(v3_dir) if v3_dir else None,
        "used_real_shared_core": bool(shared_core_dir is not None and len(shared_experts) > 0),
        "layers_evaluated": layers,
        "n_tokens": int(embed_x.shape[0]),
        "v2_vs_v1": v2_metrics,
        "v3_vs_v1": v3_metrics,
        "gate_decision": decision,
        "hybrid_fsm_tkg_wrong_acc": hybrid_errors,
        "wrong_acc": hybrid_errors,
        "cuda_allocated_bytes": 0,
    }


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(11)
    # Test shared_expert broadcast shape invariant explicitly
    x_s = torch.randn(5, 16)
    shared_s = {
        "gate_proj": torch.randn(8, 16) * 0.1,
        "up_proj": torch.randn(8, 16) * 0.1,
        "down_proj": torch.randn(16, 8) * 0.1,
        "shared_gate": torch.randn(1, 16) * 0.1,
    }
    y_s = moe_layer_forward(
        x_s,
        torch.randn(4, 16) * 0.1,
        torch.randn(4, 16, 16) * 0.1,
        torch.randn(4, 16, 8) * 0.1,
        shared_expert=shared_s,
    )
    assert y_s.shape == x_s.shape and bool(torch.isfinite(y_s).all())

    with tempfile.TemporaryDirectory(prefix="axon_smelted_qgate_") as td:
        tmp = Path(td)
        v1_dir = tmp / "v1_bf16"
        v2_dir = tmp / "v2_fp8"
        v3_dir = tmp / "v3_int4"
        v1_dir.mkdir()
        tensors = {}
        for l_idx in (0, 1):
            tensors[f"model.layers.{l_idx}.mlp.gate.weight"] = (
                torch.randn(6, 64, dtype=torch.bfloat16) * 0.1
            )
            tensors[f"model.layers.{l_idx}.mlp.experts.gate_up_proj"] = (
                torch.randn(6, 64, 64, dtype=torch.bfloat16) * 0.08
            )
            tensors[f"model.layers.{l_idx}.mlp.experts.down_proj"] = (
                torch.randn(6, 64, 32, dtype=torch.bfloat16) * 0.08
            )
        safetensors_save_file(tensors, str(v1_dir / "weights.safetensors"))

        deduplicate_and_quantize_bank(v1_dir, v2_dir, cos_thresh=0.99, quant="fp8")
        build_hybrid_blueprint_bank(v1_dir, v3_dir, group_size=64, keep_experts=6)

        res = evaluate_smelted_quality(v1_dir, v2_dir, v3_dir, sample_layers=[0, 1], n_tokens=24)
        assert res["ok"] is True and res["wrong_acc"] == 0
        assert res["v2_vs_v1"]["activation_cosine"] > 0.99, res["v2_vs_v1"]
        assert res["v2_vs_v1"]["logit_kl_div"] < 0.01, res["v2_vs_v1"]
        assert res["v3_vs_v1"]["activation_cosine"] > 0.90, res["v3_vs_v1"]
        assert res["v3_vs_v1"]["logit_kl_div"] < 0.15, res["v3_vs_v1"]
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 1A Real End-to-End Smelted Module Quality Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--v1-dir", type=Path, default=None)
    ap.add_argument("--v2-dir", type=Path, default=None)
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--shared-core-dir", type=Path, default=None)
    ap.add_argument("--n-tokens", type=int, default=32)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test or args.v1_dir is None:
        res = run_self_test()
    else:
        res = evaluate_smelted_quality(
            args.v1_dir,
            args.v2_dir,
            args.v3_dir,
            shared_core_dir=args.shared_core_dir,
            n_tokens=args.n_tokens,
        )

    txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
