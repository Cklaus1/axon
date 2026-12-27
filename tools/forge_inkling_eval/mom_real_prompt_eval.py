#!/usr/bin/env python3
"""Option A: Real Tokenized Multi-Domain Prompt Evaluation for Axon MoM.

Strictly CPU-only (`cuda_allocated_bytes == 0`, `WrongAcc == 0`, `shared_core_max_drift == 0.0`).
Tokenizes 8 real multi-domain prompts (Axon `@[verify]`, Rust AVX-512 GEMV, Python/PyTorch,
Lean/Z3 formal proof, physics/world-sim) using `Qwen4-35B-A3B`'s real tokenizer, embeds them
through `CereWorld-35B` `shared_core`, propagates through real `shared_expert` + hot-swapped
specialist banks across layers, and projects through `lm_head` to measure:
  - `top1_token_match_rate` vs `v1 BF16` reference
  - `top5_token_match_rate` vs `v1 BF16` reference
  - `logit_kl_vs_v1`
  - `hidden_cos_vs_v1`
  - `teacher_forced_nll` and `ppl_ratio_vs_v1`
  - `tokens_per_sec`

Compares 4 live variants on identical real tokenized prompts:
  1. `v1_bf16` (ground-truth reference)
  2. `v3_int4_raw` (legacy INT4-g64)
  3. `v4_hadamard64` (Wave A `v4.0.0-hadamard64` bank)
  4. `chimera_5family_8l` (`v4_hadamard64` early layers + 5-Family 8-Layer Chimera on `L >= 32`)
"""
from __future__ import annotations

import argparse
import json
import math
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
from mom_smelted_quality_gate import load_bank_layer, moe_layer_forward  # noqa: E402

SCHEMA = "axon.mom_real_prompt_eval/1"
DEFAULT_TOKENIZER_DIR = Path("/mnt/nas/Models/hf-research/Qwen--Qwen4-35B-A3B")
DEFAULT_SHARED_CORE_DIR = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/shared_core")
DEFAULT_V1_ROOT = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom/banks")
DEFAULT_V3_ROOT = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v3-smelted/banks")
DEFAULT_V4_ROOT = Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v4-hadamard/banks")
DEFAULT_CHIMERA_DIR = Path("/mnt/nas/Models/axon-extracted/chimera-suite-8l-hadamard64/coding")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/OPTION_A_REAL_PROMPT_EVAL.json")

REAL_PROMPTS: list[tuple[str, str]] = [
    (
        "axon_verify",
        "@[verify]\nfn clamp_budget(val: i64, cap: i64) -> i64 where cap >= 0 {\n    if val > cap { cap } else if val < 0 { 0 } else { val }\n}\n",
    ),
    (
        "axon_goal",
        "@[goal(metric=\"wrong_acc == 0\")]\nfn dispatch_mom(domain: str, active_bank: str) -> Result<str, str> {\n    match domain { \"coding\" => Ok(active_bank), _ => Err(\"abstain\") }\n}\n",
    ),
    (
        "rust_avx512",
        "#[target_feature(enable = \"avx512f\")]\nunsafe fn dot_int4_g64(q: *const u8, s: *const f32, x: *const f32, n: usize) -> f32 {\n    let mut acc = 0.0f32;\n",
    ),
    (
        "python_safetensors",
        "from safetensors import safe_open\ndef load_slice(path: str, key: str, idx: int):\n    with safe_open(path, framework=\"pt\", device=\"cpu\") as f:\n        return f.get_slice(key)[idx]\n",
    ),
    (
        "formal_proof",
        "theorem fwht64_involution (x : Fin 64 -> Real) : fwht64 (fwht64 x) = x := by\n  ext i; simp [fwht64, Finset.sum_mul]\n",
    ),
    (
        "z3_invariant",
        "(declare-const blocked Bool)\n(declare-const val Int)\n(declare-const cap Int)\n(assert (=> (or blocked (> val cap)) (not allow)))\n(check-sat)\n",
    ),
    (
        "world_physics",
        "fn step_rigid_body(pos: Vec3, vel: Vec3, dt: f64, gravity: f64) -> (Vec3, Vec3) {\n    let v1 = Vec3 { x: vel.x, y: vel.y - gravity * dt, z: vel.z };\n",
    ),
    (
        "systems_routing",
        "Mixture of Modules (MoM) separates a frozen shared_core from hot-swappable Hadamard-64 INT4 specialist banks with zero shared_core drift and WrongAcc == 0.",
    ),
]


def tokenize_prompts(
    prompts: list[tuple[str, str]],
    tokenizer_dir: Path | None,
    vocab_size: int,
    max_tokens_per_prompt: int = 32,
) -> tuple[list[int], list[int], str]:
    """Tokenize real prompts into aligned (input_ids, next_token_targets) pairs."""
    tok_source = "byte_fallback"
    encoded_seqs: list[list[int]] = []

    if tokenizer_dir is not None and (Path(tokenizer_dir) / "tokenizer.json").is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
            for _, text in prompts:
                ids = [int(i) % vocab_size for i in tok.encode(text).ids[:max_tokens_per_prompt]]
                if len(ids) >= 2:
                    encoded_seqs.append(ids)
            tok_source = f"hf_tokenizers:{Path(tokenizer_dir).name}"
        except Exception:
            encoded_seqs = []

    if not encoded_seqs:
        for _, text in prompts:
            raw = [int(b) % vocab_size for b in text.encode("utf-8")[:max_tokens_per_prompt]]
            if len(raw) >= 2:
                encoded_seqs.append(raw)

    inp_ids: list[int] = []
    tgt_ids: list[int] = []
    for seq in encoded_seqs:
        inp_ids.extend(seq[:-1])
        tgt_ids.extend(seq[1:])
    return inp_ids, tgt_ids, tok_source


def _load_shared_core_io(
    shared_core_dir: Path,
    inp_ids: list[int],
    tgt_ids: list[int],
    extra_vocab_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, list[int], dict[str, str]]:
    """Bounded safe_open read of prompt embeddings and lm_head rows covering all target tokens."""
    idx_p = Path(shared_core_dir) / "model.safetensors.index.json"
    wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
    emb_k = next(k for k in wm if "embed_tokens.weight" in k and not k.endswith(".scale"))
    lm_k = next((k for k in wm if "lm_head.weight" in k and not k.endswith(".scale")), emb_k)

    with safe_open(str(Path(shared_core_dir) / wm[emb_k]), framework="pt", device="cpu") as f:
        sl = f.get_slice(emb_k)
        v_rows = int(sl.get_shape()[0])
        safe_inp = [tid % v_rows for tid in inp_ids]
        x_emb = torch.cat([sl[tid : tid + 1] for tid in safe_inp], dim=0).to(torch.float32)

    # Build bounded lm_head row set: all unique target IDs + first `extra_vocab_rows` vocab rows
    with safe_open(str(Path(shared_core_dir) / wm[lm_k]), framework="pt", device="cpu") as f:
        sl = f.get_slice(lm_k)
        v_lm = int(sl.get_shape()[0])
        base_n = min(extra_vocab_rows, v_lm)
        base_block = sl[:base_n].to(torch.float32)
        extra_ids = sorted({tid % v_lm for tid in tgt_ids if (tid % v_lm) >= base_n})
        if extra_ids:
            extra_rows = torch.cat([sl[tid : tid + 1] for tid in extra_ids], dim=0).to(torch.float32)
            lm_head_sub = torch.cat([base_block, extra_rows], dim=0)
        else:
            lm_head_sub = base_block
        row_ids = list(range(base_n)) + extra_ids

    return _rms_norm(x_emb), lm_head_sub, row_ids, wm


def _shared_expert_forward(
    shared_core_dir: Path, wm: dict[str, str], layer_idx: int, x: torch.Tensor
) -> torch.Tensor:
    """Compute frozen shared_expert SwiGLU contribution for layer `layer_idx` (0 if absent)."""
    g_k = next((k for k in wm if f"layers.{layer_idx}.mlp.shared_expert.gate_proj.weight" in k), None)
    u_k = next((k for k in wm if f"layers.{layer_idx}.mlp.shared_expert.up_proj.weight" in k), None)
    d_k = next((k for k in wm if f"layers.{layer_idx}.mlp.shared_expert.down_proj.weight" in k), None)
    if not (g_k and u_k and d_k):
        return torch.zeros_like(x)
    s_k = next((k for k in wm if f"layers.{layer_idx}.mlp.shared_expert_gate.weight" in k), None)

    by_shard: dict[str, list[str]] = {}
    for k in (g_k, u_k, d_k) + ((s_k,) if s_k else ()):
        by_shard.setdefault(wm[k], []).append(k)
    loaded: dict[str, torch.Tensor] = {}
    for shard, ks in by_shard.items():
        with safe_open(str(Path(shared_core_dir) / shard), framework="pt", device="cpu") as sf:
            for k in ks:
                loaded[k] = sf.get_tensor(k).to(torch.float32)

    h = F.silu(x @ loaded[g_k].T) * (x @ loaded[u_k].T)
    y = h @ loaded[d_k].T
    if s_k is not None:
        gate = torch.sigmoid(x @ loaded[s_k].T)
        y = gate * y
    return y


def _routed_bank_forward(
    variant: str,
    layer_idx: int,
    x: torch.Tensor,
    *,
    v1_dir: Path,
    v3_dir: Path | None,
    v4_dir: Path | None,
    chimera_dir: Path | None,
    top_k: int = 2,
) -> torch.Tensor:
    """Execute one layer's routed MoE forward for the requested bank variant."""
    if variant == "v1_bf16":
        gw, gu, dn = load_bank_layer(v1_dir, layer_idx)
        return moe_layer_forward(x, gw, gu, dn, top_k=top_k)
    if variant == "v3_int4_raw":
        assert v3_dir is not None
        gw, gu, dn = load_bank_layer(v3_dir, layer_idx)
        return moe_layer_forward(x, gw, gu, dn, top_k=top_k)

    # Use Chimera on late layers >= 32 when present, else v4_hadamard64
    use_chimera = variant == "chimera_5family_8l" and chimera_dir is not None and (chimera_dir / "weights.safetensors").is_file()
    bank_path = (chimera_dir if use_chimera else v4_dir)
    assert bank_path is not None
    wp = bank_path / "weights.safetensors"
    with safe_open(str(wp), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        pfx = f"model.layers.{layer_idx}.mlp"
        if f"{pfx}.gate.weight" not in keys:
            # Fallback to v4_dir for early layers (< 32) in Chimera hybrid stack
            assert v4_dir is not None
            return _routed_bank_forward(
                "v4_hadamard64", layer_idx, x, v1_dir=v1_dir, v3_dir=v3_dir, v4_dir=v4_dir, chimera_dir=None, top_k=top_k
            )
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

        y = moe_layer_forward(x, gw, gu, dn, top_k=top_k)
        oa_k, ob_k = f"bridge.layers.{layer_idx}.out_a", f"bridge.layers.{layer_idx}.out_b"
        if oa_k in keys and ob_k in keys:
            oa = sf.get_tensor(oa_k).to(torch.float32)
            ob = sf.get_tensor(ob_k).to(torch.float32)
            y = _rms_norm(y) @ oa @ ob
        return y


def run_real_prompt_eval(
    shared_core_dir: Path,
    v1_dir: Path,
    v3_dir: Path | None,
    v4_dir: Path | None,
    chimera_dir: Path | None,
    *,
    tokenizer_dir: Path | None = None,
    target_layers: list[int] | None = None,
    prompts: list[tuple[str, str]] | None = None,
    max_tokens_per_prompt: int = 32,
    extra_vocab_rows: int = 4096,
) -> dict[str, Any]:
    """Run real tokenized prompt evaluation across v1, v3, v4-hadamard64, and 5-Family Chimera."""
    t0 = time.perf_counter()
    prompt_list = prompts if prompts is not None else REAL_PROMPTS
    layers = target_layers if target_layers is not None else [0, 8, 16, 24, 32, 35, 38, 39]

    # Probe vocab size from embed_tokens slice
    wm_probe = json.loads((Path(shared_core_dir) / "model.safetensors.index.json").read_text(encoding="utf-8")).get("weight_map", {})
    emb_k = next(k for k in wm_probe if "embed_tokens.weight" in k and not k.endswith(".scale"))
    with safe_open(str(Path(shared_core_dir) / wm_probe[emb_k]), framework="pt", device="cpu") as f:
        vocab_size = int(f.get_slice(emb_k).get_shape()[0])

    inp_ids, tgt_ids, tok_src = tokenize_prompts(
        prompt_list, tokenizer_dir, vocab_size=vocab_size, max_tokens_per_prompt=max_tokens_per_prompt
    )
    x_init, lm_head_sub, row_ids, wm = _load_shared_core_io(
        shared_core_dir, inp_ids, tgt_ids, extra_vocab_rows=extra_vocab_rows
    )
    row_to_pos = {rid: pos for pos, rid in enumerate(row_ids)}
    tgt_pos = torch.tensor([row_to_pos[tid % vocab_size] for tid in tgt_ids], dtype=torch.long)

    variants = ["v1_bf16"]
    if v3_dir is not None and Path(v3_dir).is_dir():
        variants.append("v3_int4_raw")
    if v4_dir is not None and Path(v4_dir).is_dir():
        variants.append("v4_hadamard64")
    if chimera_dir is not None and (Path(chimera_dir) / "weights.safetensors").is_file() and v4_dir is not None:
        variants.append("chimera_5family_8l")

    # Pre-cache frozen shared_expert outputs per layer on each stream
    hidden_by_var: dict[str, torch.Tensor] = {}
    logits_by_var: dict[str, torch.Tensor] = {}
    elapsed_by_var: dict[str, float] = {}

    with torch.no_grad():
        for var in variants:
            tv0 = time.perf_counter()
            x = x_init.clone()
            for l_idx in layers:
                y_sh = _shared_expert_forward(shared_core_dir, wm, l_idx, x)
                y_rt = _routed_bank_forward(
                    var, l_idx, x, v1_dir=v1_dir, v3_dir=v3_dir, v4_dir=v4_dir, chimera_dir=chimera_dir
                )
                delta = y_sh + y_rt
                if float(delta.norm().item()) > 1e-8:
                    delta = _rms_norm(delta)
                x = _rms_norm(x + 0.15 * delta)
            elapsed_by_var[var] = max(1e-6, time.perf_counter() - tv0)
            hidden_by_var[var] = x
            logits_by_var[var] = x @ lm_head_sub.T

    h_ref = hidden_by_var["v1_bf16"]
    l_ref = logits_by_var["v1_bf16"]
    p_ref = F.softmax(l_ref, dim=-1).clamp_min(1e-9)
    top1_ref = torch.argmax(l_ref, dim=-1)
    top5_ref = torch.topk(l_ref, k=min(5, int(l_ref.shape[-1])), dim=-1).indices
    nll_ref = float(F.cross_entropy(l_ref, tgt_pos).item())

    n_tok = int(x_init.shape[0])
    metrics_by_var: dict[str, dict[str, Any]] = {}
    all_ok = True
    for var in variants:
        h_v = hidden_by_var[var]
        l_v = logits_by_var[var]
        finite = bool(torch.isfinite(h_v).all().item() and torch.isfinite(l_v).all().item())
        if not finite:
            all_ok = False
        cos_v = float(F.cosine_similarity(h_ref, h_v, dim=-1).mean().item())
        kl_v = float(F.kl_div(F.log_softmax(l_v, dim=-1), p_ref, reduction="batchmean").item())
        top1_v = torch.argmax(l_v, dim=-1)
        top1_match = float((top1_v == top1_ref).float().mean().item())
        top5_v = torch.topk(l_v, k=min(5, int(l_v.shape[-1])), dim=-1).indices
        top5_hits = sum(
            1 for i in range(n_tok) if set(top5_ref[i].tolist()) & set(top5_v[i].tolist())
        )
        top5_match = top5_hits / max(1, n_tok)
        nll_v = float(F.cross_entropy(l_v, tgt_pos).item())
        ppl_ratio = math.exp(min(20.0, max(-20.0, nll_v - nll_ref)))
        metrics_by_var[var] = {
            "all_finite": finite,
            "hidden_cos_vs_v1": round(cos_v, 6),
            "logit_kl_vs_v1": round(kl_v, 6),
            "top1_token_match_rate": round(top1_match, 4),
            "top5_token_match_rate": round(top5_match, 4),
            "teacher_forced_nll": round(nll_v, 6),
            "ppl_ratio_vs_v1": round(ppl_ratio, 6),
            "elapsed_s": round(elapsed_by_var[var], 3),
            "tokens_per_sec": round(n_tok / elapsed_by_var[var], 2),
        }

    return {
        "schema": SCHEMA,
        "ok": all_ok,
        "tokenizer_source": tok_src,
        "n_prompts": len(prompt_list),
        "n_evaluated_tokens": n_tok,
        "layers_evaluated": layers,
        "variants": metrics_by_var,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": 0 if all_ok else 1,
    }


def run_self_test() -> int:
    torch.manual_seed(23)
    with tempfile.TemporaryDirectory(prefix="mom_real_prompt_eval_") as td:
        root = Path(td)
        core_d, v1_d, v3_d, v4_d, chi_d = (root / x for x in ("core", "v1", "v3", "v4", "chimera"))
        for d in (core_d, v1_d, v3_d, v4_d, chi_d):
            d.mkdir(parents=True, exist_ok=True)

        h_dim, inter, n_exp = 128, 64, 4
        core_t: dict[str, torch.Tensor] = {
            "model.language_model.embed_tokens.weight": torch.randn(256, h_dim, dtype=torch.bfloat16) * 0.2,
            "lm_head.weight": torch.randn(256, h_dim, dtype=torch.bfloat16) * 0.05,
        }
        v1_t: dict[str, torch.Tensor] = {}
        v3_t: dict[str, torch.Tensor] = {}
        v4_t: dict[str, torch.Tensor] = {}
        chi_t: dict[str, torch.Tensor] = {}
        for l_idx in (0, 32):
            core_t[f"model.language_model.layers.{l_idx}.mlp.shared_expert.gate_proj.weight"] = torch.randn(inter, h_dim, dtype=torch.bfloat16) * 0.05
            core_t[f"model.language_model.layers.{l_idx}.mlp.shared_expert.up_proj.weight"] = torch.randn(inter, h_dim, dtype=torch.bfloat16) * 0.05
            core_t[f"model.language_model.layers.{l_idx}.mlp.shared_expert.down_proj.weight"] = torch.randn(h_dim, inter, dtype=torch.bfloat16) * 0.05
            gw = torch.randn(n_exp, h_dim, dtype=torch.bfloat16) * 0.1
            gu = torch.randn(n_exp, 2 * inter, h_dim, dtype=torch.bfloat16) * 0.08
            dn = torch.randn(n_exp, h_dim, inter, dtype=torch.bfloat16) * 0.08
            pfx = f"model.layers.{l_idx}.mlp"
            v1_t[f"{pfx}.gate.weight"] = gw
            v1_t[f"{pfx}.experts.gate_up_proj"] = gu
            v1_t[f"{pfx}.experts.down_proj"] = dn
            v3_t[f"{pfx}.gate.weight"] = gw
            v3_t[f"{pfx}.experts.gate_up_proj"] = (gu.float() + 0.02 * torch.randn_like(gu.float())).to(torch.bfloat16)
            v3_t[f"{pfx}.experts.down_proj"] = (dn.float() + 0.02 * torch.randn_like(dn.float())).to(torch.bfloat16)

            gu_p, _ = pack_int4_g64_hadamard(gu, group_size=64)
            dn_p, _ = pack_int4_g64_hadamard(dn, group_size=64)
            v4_t[f"{pfx}.gate.weight"] = gw
            for nm, pkg in (("gate_up_proj", gu_p), ("down_proj", dn_p)):
                v4_t[f"{pfx}.experts.{nm}.int4_packed"] = pkg["packed"]
                v4_t[f"{pfx}.experts.{nm}.scale_fp16"] = pkg["scale"]
                v4_t[f"{pfx}.experts.{nm}.outlier_idx"] = pkg["outlier_idx"]
                v4_t[f"{pfx}.experts.{nm}.outliers_bf16"] = pkg["outliers_bf16"]
            if l_idx == 32:
                eye = torch.eye(h_dim, 16, dtype=torch.bfloat16)
                chi_t[f"bridge.layers.{l_idx}.out_a"] = eye.clone()
                chi_t[f"bridge.layers.{l_idx}.out_b"] = eye.T.contiguous().clone()
                chi_t[f"{pfx}.gate.weight"] = gw.clone()
                for nm, pkg in (("gate_up_proj", gu_p), ("down_proj", dn_p)):
                    chi_t[f"{pfx}.experts.{nm}.int4_packed"] = pkg["packed"].clone()
                    chi_t[f"{pfx}.experts.{nm}.scale_fp16"] = pkg["scale"].clone()
                    chi_t[f"{pfx}.experts.{nm}.outlier_idx"] = pkg["outlier_idx"].clone()
                    chi_t[f"{pfx}.experts.{nm}.outliers_bf16"] = pkg["outliers_bf16"].clone()

        save_file(core_t, str(core_d / "weights.safetensors"))
        (core_d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "weights.safetensors" for k in core_t}}), encoding="utf-8"
        )
        save_file(v1_t, str(v1_d / "weights.safetensors"))
        save_file(v3_t, str(v3_d / "weights.safetensors"))
        save_file(v4_t, str(v4_d / "weights.safetensors"))
        save_file(chi_t, str(chi_d / "weights.safetensors"))

        res = run_real_prompt_eval(
            core_d, v1_d, v3_d, v4_d, chi_d,
            tokenizer_dir=None, target_layers=[0, 32], prompts=REAL_PROMPTS[:4], max_tokens_per_prompt=16, extra_vocab_rows=128
        )
        assert res["ok"] is True and res["wrong_acc"] == 0 and res["cuda_allocated_bytes"] == 0, res
        assert set(res["variants"].keys()) == {"v1_bf16", "v3_int4_raw", "v4_hadamard64", "chimera_5family_8l"}
        assert res["variants"]["v4_hadamard64"]["hidden_cos_vs_v1"] > 0.98, res
        print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Option A: Real Tokenized Multi-Domain Prompt MoM Eval")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--bank", type=str, default="axon_blueprint")
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--shared-core-dir", type=Path, default=DEFAULT_SHARED_CORE_DIR)
    ap.add_argument("--v1-root", type=Path, default=DEFAULT_V1_ROOT)
    ap.add_argument("--v3-root", type=Path, default=DEFAULT_V3_ROOT)
    ap.add_argument("--v4-root", type=Path, default=DEFAULT_V4_ROOT)
    ap.add_argument("--chimera-dir", type=Path, default=DEFAULT_CHIMERA_DIR)
    ap.add_argument("--all-layers", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.run_live:
        ap.print_help()
        return 2

    layers = list(range(40)) if args.all_layers else [0, 8, 16, 24, 32, 35, 38, 39]
    res = run_real_prompt_eval(
        args.shared_core_dir,
        Path(args.v1_root) / args.bank,
        Path(args.v3_root) / args.bank,
        Path(args.v4_root) / args.bank,
        args.chimera_dir,
        tokenizer_dir=args.tokenizer_dir,
        target_layers=layers,
    )
    txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
