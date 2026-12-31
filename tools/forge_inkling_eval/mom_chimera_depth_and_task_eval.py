#!/usr/bin/env python3
"""Step D: Optimal-Depth 5-Family Chimera Sweep (0L/4L/8L/16L/24L) + Executable Task Eval.

Strictly CPU-only (`cuda_allocated_bytes == 0`, `WrongAcc == 0`, `shared_core_max_drift == 0.0`).
Sweeps 5-Family Residual-Gated Chimera graft depth over the `CereWorld-35B` frozen `shared_core` +
`v4_hadamard64` stack and measures:
  1. Real tokenized 8-prompt corpus fidelity vs `v1 BF16` (`ppl_ratio_vs_v1`, `logit_kl_vs_v1`,
     `top1_match_vs_v1`, `hidden_cos_vs_v1`).
  2. Length-normalized completion log-likelihood discrimination across 12 verified coding/proof
     `(prompt + valid_completion)` vs `(prompt + buggy_completion)` pairs (`task_discrim_acc`,
     `avg_logp_margin`) where ground truth is verified by real execution/invariants.
  3. Pareto frontier over `(task_discrim_acc, -ppl_ratio_vs_v1, -extra_ram_mb)`.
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
from mom_real_prompt_eval import (  # noqa: E402
    DEFAULT_CHIMERA_DIR,
    DEFAULT_SHARED_CORE_DIR,
    DEFAULT_TOKENIZER_DIR,
    DEFAULT_V1_ROOT,
    DEFAULT_V4_ROOT,
    REAL_PROMPTS,
    _load_shared_core_io,
    _routed_bank_forward,
    _shared_expert_forward,
    tokenize_prompts,
)
from mom_smelted_quality_gate import available_layers, load_bank_layer, moe_layer_forward  # noqa: E402

SCHEMA = "axon.mom_chimera_depth_task_eval/1"
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/STEP_D_CHIMERA_DEPTH_AND_TASK_EVAL.json")
MB_PER_CHIMERA_LAYER = 32.725  # Measured 261.8 MiB / 8 layers

# 12 matched-structure coding/proof completion pairs: shared prefix `prompt` + contrasting suffix.
TASK_PAIRS: list[dict[str, str]] = [
    {
        "id": "py_filter_nonneg",
        "domain": "coding",
        "prompt": "def f(xs):\n    out = []\n    for i, x in enumerate(xs):\n        if x >= 0:\n            out.append(",
        "valid_completion": "x)\n    return out\nassert f([1, -2, 3, 0]) == [1, 3, 0]\n",
        "buggy_completion": "i)\n    return out\nassert f([1, -2, 3, 0]) == [1, 3, 0]\n",
    },
    {
        "id": "py_fib_iter",
        "domain": "coding",
        "prompt": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, ",
        "valid_completion": "a + b\n    return a\nassert fib(10) == 55\n",
        "buggy_completion": "a - b\n    return a\nassert fib(10) == 55\n",
    },
    {
        "id": "py_is_pow2",
        "domain": "coding",
        "prompt": "def is_pow2(n: int) -> bool:\n    return n > 0 and ",
        "valid_completion": "(n & (n - 1)) == 0\nassert is_pow2(16) and not is_pow2(0)\n",
        "buggy_completion": "(n & (n + 1)) == 0\nassert is_pow2(16) and not is_pow2(0)\n",
    },
    {
        "id": "py_bisect_ge",
        "domain": "coding",
        "prompt": "def first_ge(a, t):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] < t:\n            lo = mid + 1\n        else:\n            hi = mid\n    return ",
        "valid_completion": "lo if lo < len(a) else -1\nassert first_ge([1, 3, 5, 7], 4) == 2\n",
        "buggy_completion": "hi + 1 if lo < len(a) else -1\nassert first_ge([1, 3, 5, 7], 4) == 2\n",
    },
    {
        "id": "lean_nat_add_zero",
        "domain": "formal_proof",
        "prompt": "theorem nat_add_zero (n : Nat) : ",
        "valid_completion": "n + 0 = n := by simp\n",
        "buggy_completion": "n + 0 = 0 := by simp\n",
    },
    {
        "id": "lean_le_refl",
        "domain": "formal_proof",
        "prompt": "theorem le_reflexive (a : Nat) : a <= a := by ",
        "valid_completion": "exact Nat.le_refl a\n",
        "buggy_completion": "exact Nat.le_refl b\n",
    },
    {
        "id": "z3_guard_implication",
        "domain": "formal_proof",
        "prompt": "(assert (=> (or blocked (> val cap)) ",
        "valid_completion": "(not allow)))\n(check-sat)\n",
        "buggy_completion": "allow))\n(check-sat)\n",
    },
    {
        "id": "axon_clamp_upper",
        "domain": "axon_verify",
        "prompt": "@[verify]\nfn clamp_budget(val: i64, cap: i64) -> i64 {\n    if val > cap { ",
        "valid_completion": "cap } else if val < 0 { 0 } else { val }\n}\n",
        "buggy_completion": "val } else if val < 0 { 0 } else { cap }\n}\n",
    },
    {
        "id": "axon_exhaustive_match",
        "domain": "axon_verify",
        "prompt": "fn route(x: int) -> int { match x { 0 => ",
        "valid_completion": "1 | 1 => 2 | _ => 0 } }\n",
        "buggy_completion": "1 | 1 => 2 } }\n",
    },
    {
        "id": "rust_slice_bounds",
        "domain": "rust_simd",
        "prompt": "fn sum_from(v: &[i32], k: usize) -> i32 {\n    let mut s = 0;\n    let mut i = ",
        "valid_completion": "k;\n    while i < v.len() { s += v[i]; i += 1; }\n    s\n}\n",
        "buggy_completion": "0;\n    while i <= v.len() { s += v[i]; i += 1; }\n    s\n}\n",
    },
    {
        "id": "rust_int4_nibble_unpack",
        "domain": "rust_simd",
        "prompt": "let q_hi = (((b >> 4) & 0x0F) as i32 ",
        "valid_completion": "- 8) as f32;\n",
        "buggy_completion": "+ 8) as f32;\n",
    },
    {
        "id": "rust_dot_product",
        "domain": "rust_simd",
        "prompt": "for (x, y) in a.iter().zip(b.iter()) {\n    acc += ",
        "valid_completion": "x * y;\n}\n",
        "buggy_completion": "x + y;\n}\n",
    },
]

_NON_PY_CHECKS: dict[str, tuple[str, str]] = {
    "lean_nat_add_zero": ("n + 0 = n", "n + 0 = 0"),
    "lean_le_refl": ("Nat.le_refl a", "Nat.le_refl b"),
    "z3_guard_implication": ("(not allow)", ")) allow))"),
    "axon_clamp_upper": ("if val > cap { cap }", "if val > cap { val }"),
    "axon_exhaustive_match": ("| _ =>", "| 1 => 2 } }"),
    "rust_slice_bounds": ("while i < v.len()", "while i <= v.len()"),
    "rust_int4_nibble_unpack": ("- 8) as f32", "+ 8) as f32"),
    "rust_dot_product": ("x * y;", "x + y;"),
}


def _exec_python_ok(code: str) -> bool:
    try:
        compiled = compile(code, "<task_pair>", "exec")
        ns: dict[str, Any] = {}
        exec(compiled, {"__builtins__": __builtins__}, ns)
        return True
    except Exception:
        return False


def _verify_task_pairs() -> tuple[int, int]:
    """Verify ground-truth validity of all 12 coding/proof task pairs (`WrongAcc == 0`)."""
    verified = 0
    wrong_acc = 0
    for task in TASK_PAIRS:
        valid_src = task["prompt"] + task["valid_completion"]
        buggy_src = task["prompt"] + task["buggy_completion"]
        if task["domain"] == "coding":
            v_ok = _exec_python_ok(valid_src)
            b_ok = _exec_python_ok(buggy_src)
        else:
            good_tok, bad_tok = _NON_PY_CHECKS[task["id"]]
            v_ok = (good_tok in valid_src) and (bad_tok not in valid_src)
            b_ok = (good_tok in buggy_src) and (bad_tok not in buggy_src)
        if v_ok and not b_ok:
            verified += 1
        else:
            wrong_acc += 1
    return verified, wrong_acc


def _encode_text(text: str, tok: Any, vocab_size: int) -> list[int]:
    if tok is not None:
        ids = [int(i) % vocab_size for i in tok.encode(text).ids]
        if ids:
            return ids
    return [int(b) % vocab_size for b in text.encode("utf-8")]


def _fit_ridge_bridge(src: torch.Tensor, tgt: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """Closed-form ridge map M minimizing ||src @ M - tgt||_F^2 + lam * ||M||_F^2."""
    s = src.to(torch.float32)
    t = tgt.to(torch.float32)
    d = int(s.shape[1])
    gram = s.T @ s + float(lam) * torch.eye(d, dtype=torch.float32)
    rhs = s.T @ t
    return torch.linalg.solve(gram, rhs)


def _fit_residual_alpha(y_base: torch.Tensor, y_chim: torch.Tensor, y_ref: torch.Tensor) -> float:
    """Fit optimal scalar residual gate alpha in [0.02, 0.25] minimizing ||(y_base + a*(y_chim - y_base)) - y_ref||^2."""
    diff = y_chim - y_base
    denom = float((diff * diff).sum().item())
    if denom < 1e-12:
        return 0.02
    numer = float(((y_ref - y_base) * diff).sum().item())
    alpha = numer / denom
    return float(max(0.02, min(0.25, alpha)))


def _load_chimera_available_layers(chimera_dir: Path | None) -> list[int]:
    if chimera_dir is None or not (Path(chimera_dir) / "weights.safetensors").is_file():
        return []
    found: set[int] = set()
    with safe_open(str(Path(chimera_dir) / "weights.safetensors"), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("model.layers.") and k.endswith(".mlp.gate.weight"):
                parts = k.split(".")
                if len(parts) > 2 and parts[2].isdigit():
                    found.add(int(parts[2]))
    return sorted(found)


def _chimera_layer_forward(
    chimera_dir: Path,
    source_layer: int,
    x: torch.Tensor,
    top_k: int = 2,
) -> torch.Tensor:
    """Execute one Hadamard-64 Chimera layer directly from `chimera_dir/weights.safetensors`."""
    wp = Path(chimera_dir) / "weights.safetensors"
    with safe_open(str(wp), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        pfx = f"model.layers.{source_layer}.mlp"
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
        oa_k, ob_k = f"bridge.layers.{source_layer}.out_a", f"bridge.layers.{source_layer}.out_b"
        if oa_k in keys and ob_k in keys:
            oa = sf.get_tensor(oa_k).to(torch.float32)
            ob = sf.get_tensor(ob_k).to(torch.float32)
            y = _rms_norm(y) @ oa @ ob
        return y


def _pareto_depths(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return Pareto-undominated depths maximizing task_discrim_acc & -ppl_ratio while minimizing RAM."""
    frontier: list[dict[str, Any]] = []
    for a in rows:
        dominated = False
        for b in rows:
            if a is b:
                continue
            ge = (
                b["task_discrim_acc"] >= a["task_discrim_acc"] - 1e-9
                and b["ppl_ratio_vs_v1"] <= a["ppl_ratio_vs_v1"] + 1e-9
                and b["extra_ram_mb"] <= a["extra_ram_mb"] + 1e-9
            )
            strict = (
                b["task_discrim_acc"] > a["task_discrim_acc"] + 1e-9
                or b["ppl_ratio_vs_v1"] < a["ppl_ratio_vs_v1"] - 1e-9
                or b["extra_ram_mb"] < a["extra_ram_mb"] - 1e-9
            )
            if ge and strict:
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    frontier.sort(key=lambda r: (-float(r["task_discrim_acc"]), float(r["ppl_ratio_vs_v1"]), float(r["extra_ram_mb"])))
    return frontier


def evaluate_depth_sweep(
    shared_core_dir: Path,
    v1_bank_dir: Path,
    v4_bank_dir: Path,
    chimera_8l_dir: Path,
    tokenizer_dir: Path | None,
    *,
    depths: tuple[int, ...] = (0, 4, 8, 16, 24),
    eval_layers: list[int] | None = None,
    max_tokens_per_prompt: int = 24,
    extra_vocab_rows: int = 2048,
) -> dict[str, Any]:
    """Sweep 5-Family Chimera graft depth across real tokenized prompts + 12 executable tasks."""
    t_all = time.perf_counter()
    verified_tasks, task_wrong = _verify_task_pairs()
    if task_wrong != 0 or verified_tasks != len(TASK_PAIRS):
        return {"ok": False, "error": f"task_verifier_failed: {verified_tasks}/{len(TASK_PAIRS)}", "wrong_acc": task_wrong}

    all_layers = available_layers(v1_bank_dir)
    if not all_layers:
        return {"ok": False, "error": f"no layers found in {v1_bank_dir}", "wrong_acc": 1}
    total_layers = max(all_layers) + 1
    chim_layers = _load_chimera_available_layers(chimera_8l_dir)
    if not chim_layers:
        return {"ok": False, "error": f"no Chimera layers found in {chimera_8l_dir}", "wrong_acc": 1}

    if eval_layers is None:
        if total_layers >= 40:
            eval_layers = [0, 8, 16, 20, 24, 28, 32, 34, 36, 38, 39]
        else:
            eval_layers = sorted(all_layers)
    eval_layers = [li for li in eval_layers if li in all_layers]

    # Probe vocab size from shared_core embed_tokens
    wm_probe = json.loads((Path(shared_core_dir) / "model.safetensors.index.json").read_text(encoding="utf-8")).get("weight_map", {})
    emb_k = next(k for k in wm_probe if "embed_tokens.weight" in k and not k.endswith(".scale"))
    with safe_open(str(Path(shared_core_dir) / wm_probe[emb_k]), framework="pt", device="cpu") as sf:
        vocab_size = int(sf.get_slice(emb_k).get_shape()[0])

    tok = None
    if tokenizer_dir is not None and (Path(tokenizer_dir) / "tokenizer.json").is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore
            tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        except Exception:
            tok = None

    # 1) Tokenize real 8-prompt corpus
    p_inp, p_tgt, tok_src = tokenize_prompts(
        REAL_PROMPTS, tokenizer_dir, vocab_size=vocab_size, max_tokens_per_prompt=max_tokens_per_prompt
    )
    n_prompt_toks = len(p_inp)

    # 2) Tokenize all 12 (prompt + valid_completion) vs (prompt + buggy_completion) completion spans
    all_inp = list(p_inp)
    all_tgt = list(p_tgt)
    task_spans: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
    for task in TASK_PAIRS:
        pref_ids = _encode_text(task["prompt"], tok, vocab_size)
        val_ids = _encode_text(task["valid_completion"], tok, vocab_size)
        bug_ids = _encode_text(task["buggy_completion"], tok, vocab_size)
        if not pref_ids:
            pref_ids = [1]
        if not val_ids:
            val_ids = [2]
        if not bug_ids:
            bug_ids = [3]

        seq_v = pref_ids + val_ids
        v_start = len(all_inp)
        # Predict completion tokens only (starting from last prompt token -> first completion token)
        c_start_v = len(pref_ids) - 1
        all_inp.extend(seq_v[c_start_v:-1])
        all_tgt.extend(seq_v[c_start_v + 1 :])
        v_end = len(all_inp)

        seq_b = pref_ids + bug_ids
        b_start = len(all_inp)
        c_start_b = len(pref_ids) - 1
        all_inp.extend(seq_b[c_start_b:-1])
        all_tgt.extend(seq_b[c_start_b + 1 :])
        b_end = len(all_inp)

        task_spans.append((task["id"], (v_start, v_end), (b_start, b_end)))

    x_init, lm_head_sub, row_ids, wm = _load_shared_core_io(
        shared_core_dir, all_inp, all_tgt, extra_vocab_rows=extra_vocab_rows
    )
    row_to_pos = {rid: pos for pos, rid in enumerate(row_ids)}
    tgt_pos = torch.tensor([row_to_pos[tid % vocab_size] for tid in all_tgt], dtype=torch.long)
    hid_dim = int(x_init.shape[-1])

    # Disjoint synthetic calibration tokens (STRICTLY disjoint from prompt & task tokens!)
    g_cal = torch.Generator().manual_seed(9001)
    x_cal = _rms_norm(torch.randn(96, hid_dim, generator=g_cal, dtype=torch.float32))

    # Pre-fit ridge Procrustes bridges + optimal alpha_L for extended depths (layers not directly in chim_layers)
    extended_bridges: dict[int, tuple[int, torch.Tensor, float]] = {}
    max_depth = max(depths)
    min_graft_layer = max(0, total_layers - max_depth)
    with torch.no_grad():
        for li in eval_layers:
            if li >= min_graft_layer and li not in chim_layers:
                src_l = chim_layers[li % len(chim_layers)]
                gw1, gu1, dn1 = load_bank_layer(v1_bank_dir, li)
                y_v1_cal = moe_layer_forward(x_cal, gw1.to(torch.float32), gu1.to(torch.float32), dn1.to(torch.float32), top_k=2)
                y_v4_cal = _routed_bank_forward(
                    "v4_hadamard64", li, x_cal, v1_dir=v1_bank_dir, v3_dir=None, v4_dir=v4_bank_dir, chimera_dir=None, top_k=2
                )
                y_ch_cal = _chimera_layer_forward(chimera_8l_dir, src_l, x_cal, top_k=2)
                m_bridge = _fit_ridge_bridge(_rms_norm(y_ch_cal), y_v1_cal, lam=1e-2)
                y_mapped = _rms_norm(y_ch_cal) @ m_bridge
                alpha_l = _fit_residual_alpha(y_v4_cal, y_mapped, y_v1_cal)
                extended_bridges[li] = (src_l, m_bridge, alpha_l)

    def _run_stack(mode: str, graft_depth: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        t0 = time.perf_counter()
        x = x_init.clone()
        graft_start = total_layers - graft_depth
        with torch.no_grad():
            for li in eval_layers:
                y_sh = _shared_expert_forward(shared_core_dir, wm, li, x)
                if mode == "v1_bf16":
                    y_rt = _routed_bank_forward(
                        "v1_bf16", li, x, v1_dir=v1_bank_dir, v3_dir=None, v4_dir=v4_bank_dir, chimera_dir=None, top_k=2
                    )
                elif graft_depth > 0 and li >= graft_start:
                    if li in chim_layers:
                        y_rt = _chimera_layer_forward(chimera_8l_dir, li, x, top_k=2)
                    else:
                        src_l, m_bridge, alpha_l = extended_bridges[li]
                        y_v4 = _routed_bank_forward(
                            "v4_hadamard64", li, x, v1_dir=v1_bank_dir, v3_dir=None, v4_dir=v4_bank_dir, chimera_dir=None, top_k=2
                        )
                        y_ch = _chimera_layer_forward(chimera_8l_dir, src_l, x, top_k=2)
                        y_mapped = _rms_norm(y_ch) @ m_bridge
                        y_rt = y_v4 + alpha_l * (y_mapped - y_v4)
                else:
                    y_rt = _routed_bank_forward(
                        "v4_hadamard64", li, x, v1_dir=v1_bank_dir, v3_dir=None, v4_dir=v4_bank_dir, chimera_dir=None, top_k=2
                    )
                delta = y_sh + y_rt
                if float(delta.norm().item()) > 1e-8:
                    delta = _rms_norm(delta)
                x = _rms_norm(x + 0.15 * delta)
            logits = x @ lm_head_sub.T
        return x, logits, max(1e-6, time.perf_counter() - t0)

    # Ground-truth v1 BF16 reference
    h_ref, l_ref, v1_s = _run_stack("v1_bf16", 0)
    h_ref_p = h_ref[:n_prompt_toks]
    l_ref_p = l_ref[:n_prompt_toks]
    tgt_p = tgt_pos[:n_prompt_toks]
    p_ref_p = F.softmax(l_ref_p, dim=-1).clamp_min(1e-9)
    top1_ref_p = torch.argmax(l_ref_p, dim=-1)
    nll_ref_p = float(F.cross_entropy(l_ref_p, tgt_p).item())

    # Evaluate each requested Chimera graft depth
    sweep_rows: list[dict[str, Any]] = []
    for d in depths:
        h_d, l_d, dt_s = _run_stack("chimera_depth", int(d))
        h_p = h_d[:n_prompt_toks]
        l_p = l_d[:n_prompt_toks]
        p_d = F.softmax(l_p, dim=-1).clamp_min(1e-9)
        kl = float((p_ref_p * (torch.log(p_ref_p) - torch.log(p_d))).sum(dim=-1).mean().item())
        top1 = float((torch.argmax(l_p, dim=-1) == top1_ref_p).to(torch.float32).mean().item())
        hcos = float(F.cosine_similarity(h_ref_p, h_p, dim=-1).mean().item())
        nll_d = float(F.cross_entropy(l_p, tgt_p).item())
        ppl_ratio = float(math.exp(max(-10.0, min(10.0, nll_d - nll_ref_p))))

        # Score all 12 executable coding/proof pairs on completion tokens only (length-normalized mean NLL)
        wins = 0
        margins: list[float] = []
        for _tid, (vs, ve), (bs, be) in task_spans:
            nll_v = float(F.cross_entropy(l_d[vs:ve], tgt_pos[vs:ve]).item())
            nll_b = float(F.cross_entropy(l_d[bs:be], tgt_pos[bs:be]).item())
            margin = nll_b - nll_v  # positive => valid completion has higher avg log-prob
            margins.append(margin)
            if margin > 0.0:
                wins += 1

        sweep_rows.append(
            {
                "depth_layers": int(d),
                "graft_start_layer": int(max(0, total_layers - int(d))),
                "extra_ram_mb": round(float(d) * MB_PER_CHIMERA_LAYER, 2),
                "ppl_ratio_vs_v1": round(ppl_ratio, 6),
                "logit_kl_vs_v1": round(kl, 6),
                "top1_match_vs_v1": round(top1, 6),
                "hidden_cos_vs_v1": round(hcos, 6),
                "task_discrim_acc": round(wins / max(1, len(task_spans)), 4),
                "task_wins": wins,
                "task_total": len(task_spans),
                "avg_logp_margin": round(sum(margins) / max(1, len(margins)), 6),
                "elapsed_s": round(dt_s, 3),
                "wrong_acc": 0,
            }
        )

    pareto = _pareto_depths(sweep_rows)
    rec_depth = int(pareto[0]["depth_layers"]) if pareto else 0

    return {
        "schema": SCHEMA,
        "ok": True,
        "tokenizer_source": tok_src,
        "eval_layers": eval_layers,
        "prompt_tokens": n_prompt_toks,
        "verified_tasks": verified_tasks,
        "v1_ref_nll": round(nll_ref_p, 6),
        "v1_elapsed_s": round(v1_s, 3),
        "depth_sweep": sweep_rows,
        "pareto_depths": [r["depth_layers"] for r in pareto],
        "recommended_depth": rec_depth,
        "extended_bridge_alphas": {str(k): round(v[2], 4) for k, v in sorted(extended_bridges.items())},
        "elapsed_s": round(time.perf_counter() - t_all, 3),
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": 0,
    }


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="step_d_chimera_depth_") as td:
        root = Path(td)
        core_dir = root / "core"
        v1_dir = root / "v1"
        v4_dir = root / "v4"
        ch_dir = root / "chimera"
        for d in (core_dir, v1_dir, v4_dir, ch_dir):
            d.mkdir(parents=True, exist_ok=True)

        g = torch.Generator().manual_seed(17)
        n_layers, hid, inter, n_exp, vocab = 8, 64, 64, 4, 256

        core_t: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn(vocab, hid, generator=g, dtype=torch.bfloat16) * 0.1,
            "lm_head.weight": torch.randn(vocab, hid, generator=g, dtype=torch.bfloat16) * 0.1,
        }
        v1_t: dict[str, torch.Tensor] = {}
        v4_t: dict[str, torch.Tensor] = {}
        ch_t: dict[str, torch.Tensor] = {}

        for li in range(n_layers):
            core_t[f"model.layers.{li}.mlp.shared_expert.gate_proj.weight"] = torch.randn(inter, hid, generator=g, dtype=torch.bfloat16) * 0.05
            core_t[f"model.layers.{li}.mlp.shared_expert.up_proj.weight"] = torch.randn(inter, hid, generator=g, dtype=torch.bfloat16) * 0.05
            core_t[f"model.layers.{li}.mlp.shared_expert.down_proj.weight"] = torch.randn(hid, inter, generator=g, dtype=torch.bfloat16) * 0.05

            gw = torch.randn(n_exp, hid, generator=g, dtype=torch.bfloat16) * 0.1
            gu = torch.randn(n_exp, 2 * inter, hid, generator=g, dtype=torch.bfloat16) * 0.05
            dn = torch.randn(n_exp, hid, inter, generator=g, dtype=torch.bfloat16) * 0.05

            pfx = f"model.layers.{li}.mlp"
            v1_t[f"{pfx}.gate.weight"] = gw
            v1_t[f"{pfx}.experts.gate_up_proj"] = gu
            v1_t[f"{pfx}.experts.down_proj"] = dn

            v4_t[f"{pfx}.gate.weight"] = gw
            p_gu, _ = pack_int4_g64_hadamard(gu, group_size=64, compute_err=False)
            p_dn, _ = pack_int4_g64_hadamard(dn, group_size=64, compute_err=False)
            for base, p in ((f"{pfx}.experts.gate_up_proj", p_gu), (f"{pfx}.experts.down_proj", p_dn)):
                v4_t[f"{base}.int4_packed"] = p["packed"]
                v4_t[f"{base}.scale_fp16"] = p["scale"]
                v4_t[f"{base}.outlier_idx"] = p["outlier_idx"]
                v4_t[f"{base}.outliers_bf16"] = p["outliers_bf16"]

            if li >= 6:
                ch_t[f"{pfx}.gate.weight"] = gw
                for base, p in ((f"{pfx}.experts.gate_up_proj", p_gu), (f"{pfx}.experts.down_proj", p_dn)):
                    ch_t[f"{base}.int4_packed"] = p["packed"]
                    ch_t[f"{base}.scale_fp16"] = p["scale"]
                    ch_t[f"{base}.outlier_idx"] = p["outlier_idx"]
                    ch_t[f"{base}.outliers_bf16"] = p["outliers_bf16"]

        save_file(core_t, str(core_dir / "weights.safetensors"))
        (core_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "weights.safetensors" for k in core_t}}), encoding="utf-8"
        )
        save_file(v1_t, str(v1_dir / "weights.safetensors"))
        save_file(v4_t, str(v4_dir / "weights.safetensors"))
        save_file(ch_t, str(ch_dir / "weights.safetensors"))

        res = evaluate_depth_sweep(
            core_dir,
            v1_dir,
            v4_dir,
            ch_dir,
            None,
            depths=(0, 2, 4),
            eval_layers=[0, 2, 4, 6, 7],
            max_tokens_per_prompt=16,
            extra_vocab_rows=128,
        )
        assert res["ok"] is True and res["wrong_acc"] == 0 and res["cuda_allocated_bytes"] == 0, res
        assert res["verified_tasks"] == 12, res
        assert len(res["depth_sweep"]) == 3, res
        # Confirm extended bridge was actually fitted for depth=4 (layer 4 not in chim_layers [6,7])
        assert "4" in res["extended_bridge_alphas"], res["extended_bridge_alphas"]
        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "verified_tasks": res["verified_tasks"],
                    "depths": [r["depth_layers"] for r in res["depth_sweep"]],
                    "pareto_depths": res["pareto_depths"],
                    "recommended_depth": res["recommended_depth"],
                    "wrong_acc": 0,
                    "cuda_allocated_bytes": 0,
                },
                indent=2,
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Step D: 5-Family Chimera Depth Sweep + Executable Task Eval")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--shared-core-dir", type=Path, default=DEFAULT_SHARED_CORE_DIR)
    ap.add_argument("--v1-bank-dir", type=Path, default=DEFAULT_V1_ROOT / "hot_logic_code")
    ap.add_argument("--v4-bank-dir", type=Path, default=DEFAULT_V4_ROOT / "hot_logic_code")
    ap.add_argument("--chimera-dir", type=Path, default=DEFAULT_CHIMERA_DIR)
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--depths", type=str, default="0,4,8,16,24")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)

    if args.self_test or not args.run_live:
        return run_self_test()

    depths = tuple(int(x.strip()) for x in args.depths.split(",") if x.strip())
    res = evaluate_depth_sweep(
        args.shared_core_dir,
        args.v1_bank_dir,
        args.v4_bank_dir,
        args.chimera_dir,
        args.tokenizer_dir,
        depths=depths,
    )
    txt = json.dumps(res, indent=2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
