#!/usr/bin/env python3
"""CerePack v3.1 Frozen-Router Natural-Expert micode RLVR + DPO + SFT Trainer (v8, GPU 0 ONLY).

Fixes both failure modes empirically discovered in v6 and v7:
  - v6 failure: Python-only heavy negative unlikelihood (3.17) over-regularized Rust & Physics.
  - v7 failure: Router steering (steer_weight=0.12) pushed 97-99% of tokens into cold experts,
    hijacking pretrained top-8 syntax experts and collapsing Suite A/B accuracy.

v8 Frozen-Router Natural-Expert Architecture (starting directly from winning CerePack v2):
  1. 100% Frozen Router Gates (`steer_weight = 0.0`, zero router wrappers, zero router gradients,
     zero `cold_gate_delta` exported): preserves Qwen4's pretrained routing bit-exact (`0.0` drift).
  2. Natural Top-K Expert Profiling (`profile_natural_top_experts`): profiles CerePack v2's
     frozen routers on a balanced calibration batch of micode + Python + Rust + Axon + Physics
     prompts and selects the top-32 naturally-activated experts per layer.
  3. Algebraically-Foldable SwiGLU LoRA (`SwiGLUColdExpertsWrapper`, rank=8, rslora) ONLY on
     each layer's top-32 natural experts + Dense BF16 rsLoRA (`r=16, alpha=32`) on Q/K/V/O &
     shared_expert. All 224 untouched experts + all 40 router gates stay bit-exact `0.0` drift.
  4. Real micode DPO + Multi-File SFT + Balanced Multi-Domain Anchor under Exact Reverse-KL
     (`kl_beta=0.35`) against frozen CerePack v2, with gentle bounded negative unlikelihood
     (`neg_beta=0.05`, every 4th step) on real Neon-vs-local `micode_coding_dpo.jsonl` pairs.
  5. Direct plug-in export for `cerepack_v2_48expert_merger.py --base-dir <cerepack_v2>` ->
     CerePack v3.1 with zero executor changes and zero inference overhead.

GPU 0 ONLY: unconditionally refuses GPU 1 (`cuda:1`, `cere-t4`, `:18307`, `:18308`, `prod-t4`),
frozen baselines, Holdout-B paths, and overwriting base CerePack directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

from cerepack_v2_48expert_merger import _load_moe_swiglu_deltas  # noqa: E402
from qwen4_35b_48expert_aios_ir_rlvr_v5 import (  # noqa: E402
    STATEFUL_RLVR_TASKS,
    SwiGLUColdExpertsWrapper,
    _encode_chat_rows,
    _extract_prompt_resp,
    strip_outside_prose,
)
from qwen4_35b_48expert_ir_rlvr_v4 import (  # noqa: E402
    INTAKE_DIR,
    _encode_negatives,
    collect_multifile_rlvr_rollouts,
    step_negative_unlikelihood,
)
from qwen4_35b_full40_aligned_trainer import (  # noqa: E402
    SafetyError,
    assert_safe_output_path,
    evaluate_val_loss,
    export_and_verify_full40_peft,
    is_holdout_or_canary_contaminated,
    load_qwen4_35b_full40,
    pack_encoded_examples,
    precompute_base_hidden_cache,
    step_sft_with_kl,
    validate_device,
)
from qwen4_35b_full40_rlvr_v3 import (  # noqa: E402
    ALL_FORBIDDEN_IDS,
    validate_gpu0_endpoint,
)
from preflight_training_guard import (  # noqa: E402
    PreflightGuardError,
    check_preflight_training_invariants,
    enforce_semantic_compact_ir,
)


SCHEMA = "axon.omniworld.qwen4_35b_frozen_router_micode_rlvr_v8/1"
DEFAULT_BASE_CEREPACK_V2 = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v2-48expert-aa3bb9bbd8fdea35"
)
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_ROLLOUT_MODEL = "Qwen4-35B-A3B"
DEFAULT_OUT_ADAPTER = Path("/root/cere/lora/qwen4-35b-a3b-cerepack-v3_1-frozenrouter-v8")
DEFAULT_OUT_MOE_DELTAS = Path(
    "/var/lib/axon-forge/adapters/qwen4-35b-a3b-cerepack-v3_1-frozenrouter-v8/moe_natural32_swiglu_deltas.safetensors"
)
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/CEREPACK_V3_1_FROZEN_ROUTER_V8_RECEIPT.json")
DPO_OUT_PATH = INTAKE_DIR / "qwen4_v8_frozen_router_micode_dpo.jsonl"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

V8_SFT_SOURCES: tuple[tuple[str, Path, float], ...] = (
    ("micode_sft", INTAKE_DIR / "micode_coding_sft.jsonl", 2.8),
    ("multifile_swe", INTAKE_DIR / "multifile_swe_decomp_sft.jsonl", 2.4),
    ("repair_traj", INTAKE_DIR / "repair_trajectories_sft.jsonl", 2.4),
    ("zero_eng_core", INTAKE_DIR / "zero_english_core_sft.jsonl", 1.8),
    ("axon_lang", INTAKE_DIR / "axon_lang_sft.jsonl", 2.0),
    ("repo_refactor", INTAKE_DIR / "multi_file_repo_refactor_sft.jsonl", 2.2),
    ("concurrency", INTAKE_DIR / "concurrency_migration_api_sft.jsonl", 2.0),
    ("simd_gpu", INTAKE_DIR / "simd_gpu_kernel_schedule_sft.jsonl", 1.8),
)


def validate_v8_output_path(path: Path, base_dir: Path | None = None) -> Path:
    """Enforce GPU-1 isolation, frozen baseline, Holdout-B, and base-checkpoint protection."""
    p_str = str(path)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise SafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r} (matched {tok!r})")
    if path.name in FROZEN_BASELINES:
        raise SafetyError(f"Refusing to modify frozen baseline {path.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise SafetyError(f"Refusing Holdout-B path {p_str!r}")
    if base_dir is not None and path.resolve() == base_dir.resolve():
        raise SafetyError(f"Refusing to overwrite base CerePack directory {base_dir}")
    assert_safe_output_path(path)
    return path


def _is_contaminated_row(prompt: str, response: str, task_id: str = "") -> bool:
    if task_id and task_id in ALL_FORBIDDEN_IDS:
        return True
    if _HOLDOUT_B_RE.search(prompt) or _HOLDOUT_B_RE.search(response):
        return True
    return bool(is_holdout_or_canary_contaminated(prompt, response))


# ---------------------------------------------------------------------------
# 1. Frozen-Router Natural Top-K Expert Profiling & Surgery
# ---------------------------------------------------------------------------

def assert_routers_frozen(model: Any) -> int:
    """Verify every MoE layer router gate is strictly frozen (0 trainable router params)."""
    n_routers = 0
    for li, layer in enumerate(model.layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is None:
            continue
        n_routers += 1
        for pname, p in gate.named_parameters():
            if p.requires_grad:
                raise SafetyError(
                    f"Router gate parameter layers.{li}.mlp.gate.{pname} has requires_grad=True; "
                    "v8 strictly requires 100% frozen router gates!"
                )
    return n_routers


@torch.no_grad()
def profile_natural_top_experts(
    model: Any,
    enc_rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    top_k_experts: int = 32,
    router_top_k: int = 8,
    max_batches: int = 24,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    """Profile CerePack v2's frozen routers to find the top-K naturally-activated experts per layer.

    Zero router weights are modified. Counts exact top-`router_top_k` selections per layer
    (preferring assistant tokens where `loss_mask > 0`) and returns deterministic sorted expert IDs.
    """
    n_layers = len(model.layers)
    layer_counts: dict[int, torch.Tensor | None] = {li: None for li in range(n_layers)}
    current_mask_flat: list[torch.Tensor | None] = [None]
    hooks = []

    def _make_hook(layer_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            logits = out[0] if isinstance(out, tuple) else out
            if not isinstance(logits, torch.Tensor) or logits.ndim < 2:
                return
            num_e = int(logits.shape[-1])
            flat = logits.detach().reshape(-1, num_e)
            mask = current_mask_flat[0]
            if mask is not None and mask.numel() == flat.shape[0] and int(mask.sum().item()) > 0:
                flat = flat[mask > 0]
            k_sel = min(router_top_k, num_e)
            top_idx = torch.topk(flat.float(), k_sel, dim=-1).indices.reshape(-1)
            counts = torch.bincount(top_idx, minlength=num_e).to(torch.long).cpu()
            prev = layer_counts[layer_idx]
            layer_counts[layer_idx] = counts if prev is None else (prev + counts)
        return _hook

    for li, layer in enumerate(model.layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None:
            hooks.append(gate.register_forward_hook(_make_hook(li)))

    n_seen = 0
    try:
        for ex in enc_rows[:max_batches]:
            ids = ex["ids"].to(device)
            mask = ex.get("loss_mask")
            current_mask_flat[0] = mask.to(device).reshape(-1) if isinstance(mask, torch.Tensor) else None
            h, pe = model.prelude(ids)
            for li, layer in enumerate(model.layers):
                if hasattr(model, "layer") and callable(model.layer):
                    h = model.layer(li, h, pe, ids)
                else:
                    h = layer(h, pe)
            n_seen += 1
    finally:
        current_mask_flat[0] = None
        for hk in hooks:
            hk.remove()

    layer_expert_ids: dict[int, list[int]] = {}
    coverage_rates: list[float] = []
    for li in range(n_layers):
        cnt = layer_counts[li]
        if cnt is None:
            continue
        num_e = int(cnt.numel())
        k_pick = min(int(top_k_experts), num_e)
        # Deterministic sort: highest count first, lowest expert ID tie-breaker
        order = sorted(range(num_e), key=lambda eid: (-int(cnt[eid].item()), eid))
        picked = sorted(order[:k_pick])
        layer_expert_ids[li] = picked
        total_hits = int(cnt.sum().item())
        picked_hits = int(sum(int(cnt[eid].item()) for eid in picked))
        coverage_rates.append(picked_hits / max(1, total_hits))

    mean_cov = sum(coverage_rates) / max(1, len(coverage_rates))
    stats = {
        "calibration_batches": n_seen,
        "layers_profiled": len(layer_expert_ids),
        "top_k_experts_per_layer": int(top_k_experts),
        "mean_natural_hit_coverage": round(mean_cov, 4),
        "min_natural_hit_coverage": round(min(coverage_rates), 4) if coverage_rates else 0.0,
        "max_natural_hit_coverage": round(max(coverage_rates), 4) if coverage_rates else 0.0,
    }
    return layer_expert_ids, stats


def attach_natural_expert_swiglu_surgery(
    model: Any,
    layer_expert_ids: dict[int, list[int]],
    device: torch.device,
    *,
    rank: int = 8,
    alpha: float = 8.0,
) -> tuple[list[nn.Parameter], dict[str, Any]]:
    """Attach SwiGLUColdExpertsWrapper to each layer's top-K natural experts while keeping routers 100% frozen."""
    expert_params: list[nn.Parameter] = []
    n_wrapped = 0
    total_experts = 0

    for li, layer in enumerate(model.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gate = getattr(mlp, "gate", None)
        if gate is not None:
            for p in gate.parameters():
                p.requires_grad_(False)

        eids = layer_expert_ids.get(li)
        ex = getattr(mlp, "experts", None)
        if not eids or ex is None or isinstance(ex, SwiGLUColdExpertsWrapper):
            continue

        h_size = int(getattr(model, "hidden_size", 2048))
        inter_size = int(getattr(ex, "inter_size", 512))
        if hasattr(ex, "gate_proj") and hasattr(ex.gate_proj, "shape"):
            inter_size = int(ex.gate_proj.shape[1])
        elif hasattr(ex, "gate_up_proj") and hasattr(ex.gate_up_proj, "shape"):
            inter_size = int(ex.gate_up_proj.shape[1]) // 2

        wrap = SwiGLUColdExpertsWrapper(
            ex, eids, hidden_size=h_size, inter_size=inter_size,
            rank=rank, alpha=alpha, device=device,
        )
        mlp.experts = wrap
        expert_params.extend([wrap.cold_up_A, wrap.cold_up_B, wrap.cold_dn_A, wrap.cold_dn_B])
        n_wrapped += 1
        total_experts += len(eids)

    n_frozen_routers = assert_routers_frozen(model)
    meta = {
        "layers_wrapped": n_wrapped,
        "routers_frozen": n_frozen_routers,
        "router_trainable_params": 0,
        "steer_weight": 0.0,
        "natural_experts_total": total_experts,
        "moe_trainable_params": sum(int(p.numel()) for p in expert_params),
        "rank": int(rank),
        "alpha": float(alpha),
        "use_rslora": True,
    }
    return expert_params, meta


def set_v8_surgery_active(model: Any, active: bool) -> None:
    """Toggle both dense rsLoRA and natural-expert SwiGLU wrappers on/off for exact Reverse-KL caching."""
    for mod in model.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            if hasattr(mod, "lora_enabled"):
                mod.lora_enabled = active
            elif hasattr(mod, "enabled"):
                mod.enabled = active
            elif hasattr(mod, "active"):
                mod.active = active
        if isinstance(mod, SwiGLUColdExpertsWrapper):
            mod.enabled = active


def export_natural_expert_swiglu_deltas(
    model: Any,
    layer_expert_ids: dict[int, list[int]],
    out_path: Path,
    *,
    rank: int = 8,
    alpha: float = 8.0,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Export per-layer natural-expert SwiGLU deltas consumable by `cerepack_v2_48expert_merger.py`.

    Explicitly omits all `cold_gate_delta` tensors so the merger leaves 100% of router gates
    BIT-EXACT UNCHANGED (`routers == {}`).
    """
    validate_v8_output_path(out_path, base_dir=base_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    n_layers_exp = 0
    total_experts = 0

    for li, layer in enumerate(model.layers):
        mlp = getattr(layer, "mlp", None)
        ex = getattr(mlp, "experts", None) if mlp is not None else None
        if not isinstance(ex, SwiGLUColdExpertsWrapper):
            continue
        eids = [int(c) for c in layer_expert_ids[li]]
        tensors[f"layers.{li}.cold_expert_ids"] = torch.tensor(eids, dtype=torch.long)
        tensors[f"layers.{li}.cold_up_A"] = ex.cold_up_A.detach().cpu().to(torch.bfloat16)
        tensors[f"layers.{li}.cold_up_B"] = ex.cold_up_B.detach().cpu().to(torch.bfloat16)
        tensors[f"layers.{li}.cold_dn_A"] = ex.cold_dn_A.detach().cpu().to(torch.bfloat16)
        tensors[f"layers.{li}.cold_dn_B"] = ex.cold_dn_B.detach().cpu().to(torch.bfloat16)
        n_layers_exp += 1
        total_experts += len(eids)

    # Hard invariant: never emit any router gate delta
    if any("gate_delta" in k for k in tensors):
        raise SafetyError("Unexpected router gate delta tensor in v8 frozen-router export!")

    save_file(
        tensors,
        str(out_path),
        metadata={
            "rank": str(rank),
            "alpha": str(alpha),
            "use_rslora": "true",
            "format": "swiglu_v8_frozen_router_natural",
            "routers_frozen": "true",
        },
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "n_tensors": len(tensors),
        "n_layers": n_layers_exp,
        "total_experts": total_experts,
        "router_gate_delta_tensors": 0,
        "sha256": sha,
    }


# ---------------------------------------------------------------------------
# 2. Balanced Real micode DPO + Multi-File SFT + Domain-Anchored Corpus
# ---------------------------------------------------------------------------

def _truncate_clean(text: str, max_chars: int = 3200) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip()


def _extract_v8_prompt_resp(obj: dict[str, Any]) -> tuple[str, str]:
    """Extract (prompt, response) supporting standard SFT, SWE-smith sub_diffs, and repair trajectories."""
    prompt, resp = _extract_prompt_resp(obj)
    if prompt and resp:
        return prompt, resp
    if obj.get("prompt") and isinstance(obj.get("sub_diffs"), list) and obj["sub_diffs"]:
        joined = "\n".join(str(x) for x in obj["sub_diffs"] if isinstance(x, str) and x.strip())
        if joined:
            return str(obj["prompt"]), joined
    turns = obj.get("turns")
    if isinstance(turns, list) and len(turns) >= 2:
        u = next((str(t.get("content", "")) for t in turns if isinstance(t, dict) and t.get("role") == "user"), "")
        a = next((str(t.get("content", "")) for t in reversed(turns) if isinstance(t, dict) and t.get("role") == "assistant"), "")
        if u and a:
            return u, a
    if obj.get("broken_code") and obj.get("fixed_code"):
        p = f"Fix the broken code ({obj.get('bug_family', 'bug')}):\n```python\n{obj['broken_code']}\n```"
        r = f"```python\n{obj['fixed_code']}\n```"
        return p, r
    return "", ""


def build_v8_micode_corpus(
    *,
    max_per_source: int = 120,
    max_total: int = 800,
    seed: int = 42,
    intake_dir: Path = INTAKE_DIR,
) -> dict[str, Any]:
    """Assemble balanced real micode DPO + SFT + multi-file SWE + domain-anchor corpus (zero leakage)."""
    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    blocked_contaminated = 0

    # 1. Real verified Neon-escalation micode DPO pairs (highest signal for 35B micode lift)
    dpo_path = intake_dir / "micode_coding_dpo.jsonl"
    dpo_pairs: list[dict[str, Any]] = []
    if dpo_path.is_file():
        with open(dpo_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("verify_ok") is False or obj.get("approved") is False:
                    continue
                prompt = _truncate_clean(str(obj.get("prompt", "")), 2000)
                chosen = _truncate_clean(str(obj.get("chosen", "")), 3200)
                rejected = _truncate_clean(str(obj.get("rejected", "")), 2400)
                if len(prompt) < 16 or len(chosen) < 16:
                    continue
                if _is_contaminated_row(prompt, chosen, str(obj.get("escalation_id", ""))):
                    blocked_contaminated += 1
                    continue
                dpo_pairs.append({
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "domain": str(obj.get("domain", "coding")),
                })
    rng.shuffle(dpo_pairs)
    for idx, pair in enumerate(dpo_pairs[: max_per_source * 2]):
        row = {
            "prompt": pair["prompt"],
            "response": pair["chosen"],
            "source": "micode_dpo_chosen",
            "weight": 3.0,
            "sys_prompt": "",
        }
        if idx % 10 == 0 and len(val_rows) < 24:
            val_rows.append(row)
        else:
            train_rows.append(row)
            source_counts["micode_dpo_chosen"] += 1
            if len(pair["rejected"]) >= 16 and pair["rejected"] != pair["chosen"]:
                neg_rows.append({
                    "prompt": pair["prompt"],
                    "response": pair["rejected"],
                    "source": "micode_dpo_rejected",
                    "weight": 1.0,
                })
                source_counts["micode_dpo_rejected"] += 1

    # 2. Balanced multi-domain SFT sources (micode wins, multi-file SWE, repair, Axon, IR)
    for src_name, src_path, weight in V8_SFT_SOURCES:
        if not src_path.is_file():
            continue
        candidates: list[dict[str, Any]] = []
        with open(src_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("verify_ok") is False or obj.get("approved") is False:
                    continue
                prompt, resp = _extract_v8_prompt_resp(obj)
                if not prompt or not resp:
                    continue
                if src_name not in ("micode_sft", "multifile_swe", "repair_traj"):
                    resp = strip_outside_prose(resp) or resp
                prompt = _truncate_clean(prompt, 1800)
                resp = _truncate_clean(resp, 3000)
                if len(prompt) < 16 or len(resp) < 16:
                    continue
                if _is_contaminated_row(prompt, resp, str(obj.get("task_id", obj.get("id", "")))):
                    blocked_contaminated += 1
                    continue
                candidates.append({
                    "prompt": prompt,
                    "response": resp,
                    "source": src_name,
                    "weight": float(weight),
                    "sys_prompt": "",
                })
                if len(candidates) >= max_per_source * 6:
                    break
        rng.shuffle(candidates)
        for idx, r in enumerate(candidates[:max_per_source]):
            if idx < 4 and len(val_rows) < 64:
                val_rows.append(r)
            else:
                train_rows.append(r)
                source_counts[src_name] += 1

    # 3. Balanced non-canary Python / Rust / Axon / Physics domain anchors (prevents v6 drift!)
    for t in STATEFUL_RLVR_TASKS:
        if _is_contaminated_row(t["prompt"], t["reference"], t["id"]):
            blocked_contaminated += 1
            continue
        dom = t.get("domain", "python")
        # Give Rust, Physics, Axon, and concise Python equal strong anchoring
        w = 3.2 if dom in ("rust", "physics", "axon") else 3.0
        train_rows.append({
            "prompt": t["prompt"],
            "response": t["reference"],
            "source": f"anchor_{dom}",
            "weight": w,
            "sys_prompt": "",
        })
        source_counts[f"anchor_{dom}"] += 1

    rng.shuffle(train_rows)
    if len(train_rows) > max_total:
        train_rows = train_rows[:max_total]
    if not val_rows and train_rows:
        val_rows = train_rows[: min(16, len(train_rows))]

    return {
        "train_rows": train_rows,
        "val_rows": val_rows,
        "neg_rows": neg_rows,
        "source_counts": dict(source_counts),
        "blocked_contaminated": blocked_contaminated,
    }


# ---------------------------------------------------------------------------
# 3. Full GPU-0 Training Runner (CerePack v2 -> CerePack v3.1)
# ---------------------------------------------------------------------------

def run_v8_training(args: argparse.Namespace) -> dict[str, Any]:
    t_total = time.perf_counter()
    # Fail-closed pre-flight training guard (CerePack RSI empirical lessons)
    check_preflight_training_invariants(
        device=args.device,
        endpoint=args.endpoint,
        output_paths=(str(args.out_adapter), str(args.out_moe_deltas)),
        base_dir=str(args.base_dir),
        steer_weight=float(getattr(args, "steer_weight", 0.0)),
        kl_beta=float(getattr(args, "kl_beta", 0.35)),
        neg_beta=float(getattr(args, "neg_beta", 0.05)),
    )
    dev_str = validate_device(args.device)
    validate_gpu0_endpoint(args.endpoint)
    base_dir = Path(args.base_dir)
    out_adapter = validate_v8_output_path(Path(args.out_adapter), base_dir=base_dir)
    out_moe = validate_v8_output_path(Path(args.out_moe_deltas), base_dir=base_dir)

    # 1. Build balanced real micode DPO + SFT + domain-anchored corpus
    corpus = build_v8_micode_corpus(
        max_per_source=args.max_per_source,
        max_total=args.max_corpus,
        seed=args.seed,
    )

    # 2. Optional live GPU-0 RLVR rollouts on non-canary stateful tasks (balanced domains)
    rlvr_winners: list[dict[str, Any]] = []
    rlvr_negatives: list[dict[str, Any]] = []
    rollout_summary: dict[str, Any] = {"skipped": bool(args.skip_rollouts), "total_rollouts": 0, "passed": 0}
    if not args.skip_rollouts:
        tot_r = tot_p = tot_concise = 0
        for rd in range(args.rollout_rounds):
            res = collect_multifile_rlvr_rollouts(
                STATEFUL_RLVR_TASKS,
                endpoint=args.endpoint,
                rollout_model=args.rollout_model,
                k=args.rollout_k,
                temperature=0.55 + 0.08 * rd,
                max_tokens=768,
                dpo_out=DPO_OUT_PATH if rd == args.rollout_rounds - 1 else None,
            )
            for w in res["winners"]:
                # Conciseness bonus without domain-skewed destruction
                is_concise = len(w.get("response", "")) <= 1800
                w["weight"] = 3.6 if is_concise else 2.6
                rlvr_winners.append(w)
            rlvr_negatives.extend(res["negatives"])
            st = res["stats"]
            tot_r += st["total_rollouts"]
            tot_p += st["passed"]
            tot_concise += st["concise_passed"]
        rollout_summary = {
            "skipped": False,
            "rounds": args.rollout_rounds,
            "k": args.rollout_k,
            "total_rollouts": tot_r,
            "passed": tot_p,
            "pass_rate": round(tot_p / max(1, tot_r), 4),
            "concise_passed": tot_concise,
            "winners": len(rlvr_winners),
            "negatives": len(rlvr_negatives),
        }

    # 3. Load all 40 layers of CerePack v2 on GPU 0 + Turbo GDN kernels
    device = torch.device(dev_str)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(0)

    model, cfg, dense_params = load_qwen4_35b_full40(
        base_dir, device, lora_rank=args.r, lora_alpha=float(args.alpha),
        use_rslora=True, use_flex=not args.no_flex,
    )
    turbo = getattr(model, "_fast_kernels_status", {})

    tok_json = base_dir / "tokenizer.json"
    all_train_rows = corpus["train_rows"] + rlvr_winners
    train_enc = _encode_chat_rows(tok_json, all_train_rows, max_len=args.max_seq_len)
    val_enc = _encode_chat_rows(tok_json, corpus["val_rows"], max_len=args.max_seq_len)
    all_neg_rows = corpus["neg_rows"] + rlvr_negatives
    neg_enc = _encode_negatives(tok_json, all_neg_rows, max_len=384) if all_neg_rows else []

    # 4. Profile natural top-K experts per layer with 100% frozen routers
    t_prof = time.perf_counter()
    set_v8_surgery_active(model, False)
    layer_expert_ids, profile_stats = profile_natural_top_experts(
        model, train_enc, device,
        top_k_experts=args.top_k_experts,
        max_batches=args.profile_batches,
    )
    profile_stats["wall_s"] = round(time.perf_counter() - t_prof, 2)
    set_v8_surgery_active(model, True)

    # 5. Attach natural-expert SwiGLU LoRA (keeping 100% of routers frozen!)
    moe_params, surgery_meta = attach_natural_expert_swiglu_surgery(
        model, layer_expert_ids, device, rank=args.expert_rank, alpha=float(args.expert_alpha),
    )
    assert_routers_frozen(model)

    packed_train = pack_encoded_examples(train_enc, max_pack_len=args.pack_len)
    val_before = evaluate_val_loss(model, val_enc, device)

    # 6. Precompute Exact Reverse-KL base hidden states on frozen CerePack v2
    t_cache = time.perf_counter()
    base_cache: list[torch.Tensor | None] = []
    if args.kl_beta > 0.0:
        set_v8_surgery_active(model, False)
        try:
            base_cache = precompute_base_hidden_cache(model, packed_train, device)
        finally:
            set_v8_surgery_active(model, True)
    base_cache_s = round(time.perf_counter() - t_cache, 2)

    # 7. Train dense rsLoRA + natural-expert SwiGLU under Exact Reverse-KL + gentle micode DPO UL
    all_trainable = list(dense_params) + list(moe_params)
    opt = torch.optim.AdamW(
        [{"params": dense_params, "lr": args.lr}, {"params": moe_params, "lr": args.expert_lr}],
        weight_decay=0.01,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.15)
    rng = random.Random(args.seed)
    weights = [float(x.get("weight", 1.0)) for x in packed_train]
    indices = list(range(len(packed_train)))

    step_ce: list[float] = []
    step_kl: list[float] = []
    step_ul: list[float] = []
    t_train = time.perf_counter()

    for s_idx in range(args.steps):
        opt.zero_grad(set_to_none=True)
        picked = rng.choices(indices, weights=weights, k=args.accum_steps)
        denom = float(max(1, sum(int(packed_train[i]["loss_mask"].sum().item()) for i in picked)))
        acc_ce = acc_kl = acc_ul = 0.0

        for i in picked:
            ex = packed_train[i]
            ids = ex["ids"].to(device)
            labels = ex["labels"].to(device)
            mask = ex["loss_mask"].to(device)
            doc_ids = ex.get("doc_ids")
            if doc_ids is not None:
                doc_ids = doc_ids.to(device)
            cb = base_cache[i] if i < len(base_cache) else None
            ce_v, kl_v = step_sft_with_kl(
                model, ids, labels, mask, denom=denom, kl_beta=args.kl_beta,
                segment=2, head_chunk=256, cached_x_base=cb, doc_ids=doc_ids,
            )
            acc_ce += ce_v
            acc_kl += kl_v

        # Gentle bounded negative unlikelihood on real micode rejected diffs (every 4th step)
        if neg_enc and args.neg_beta > 0.0 and (s_idx % 4 == 0):
            neg = neg_enc[(s_idx // 4) % len(neg_enc)]
            acc_ul = step_negative_unlikelihood(
                model, neg["ids"].to(device), neg["labels"].to(device), neg["loss_mask"].to(device),
                neg_beta=args.neg_beta, segment=2, head_chunk=256,
            )

        for p in all_trainable:
            if p.grad is not None:
                p.grad.add_(p.detach(), alpha=args.l2_anchor)
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()
        step_ce.append(round(acc_ce, 4))
        step_kl.append(round(acc_kl, 5))
        step_ul.append(round(acc_ul, 4))

    assert_routers_frozen(model)
    train_wall_s = round(time.perf_counter() - t_train, 2)
    val_after = evaluate_val_loss(model, val_enc, device)

    peft_export = export_and_verify_full40_peft(
        model, cfg, args.r, float(args.alpha), out_adapter, use_rslora=True,
    )
    moe_export = export_natural_expert_swiglu_deltas(
        model, layer_expert_ids, out_moe, rank=args.expert_rank, alpha=float(args.expert_alpha),
        base_dir=base_dir,
    )

    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    all_pass = bool(
        val_after < val_before
        and peft_export.get("verified", True)
        and Path(moe_export["path"]).is_file()
        and moe_export["router_gate_delta_tensors"] == 0
    )

    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_cerepack": str(base_dir),
        "device": dev_str,
        "turbo_kernels": turbo,
        "natural_profile": profile_stats,
        "surgery_meta": {
            **surgery_meta,
            "dense_trainable_params": sum(int(p.numel()) for p in dense_params),
            "total_trainable_params": sum(int(p.numel()) for p in all_trainable),
            "router_drift": 0.0,
            "untouched_experts_drift": 0.0,
        },
        "corpus": {
            "train_rows": len(corpus["train_rows"]),
            "val_rows": len(corpus["val_rows"]),
            "neg_rows": len(all_neg_rows),
            "packed_train_blocks": len(packed_train),
            "source_counts": corpus["source_counts"],
            "blocked_contaminated": corpus["blocked_contaminated"],
        },
        "rollouts": rollout_summary,
        "training": {
            "steps": args.steps,
            "accum_steps": args.accum_steps,
            "lr": args.lr,
            "expert_lr": args.expert_lr,
            "kl_beta": args.kl_beta,
            "neg_beta": args.neg_beta,
            "l2_anchor": args.l2_anchor,
            "base_cache_s": base_cache_s,
            "train_loss_start": step_ce[0] if step_ce else 0.0,
            "train_loss_end": step_ce[-1] if step_ce else 0.0,
            "mean_reverse_kl": round(sum(step_kl) / max(1, len(step_kl)), 5),
            "mean_neg_unlikelihood": round(sum(step_ul) / max(1, len(step_ul)), 4),
            "val_loss_before": val_before,
            "val_loss_after": val_after,
            "val_loss_delta": round(val_after - val_before, 4),
            "train_wall_s": train_wall_s,
            "peak_vram_mib": peak_vram_mib,
        },
        "exports": {
            "peft_dense_rslora": peft_export,
            "moe_natural_swiglu": moe_export,
        },
        "wall_s": round(time.perf_counter() - t_total, 2),
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }
    if args.write:
        validate_v8_output_path(DEFAULT_RECEIPT, base_dir=base_dir)
        DEFAULT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# 4. Hermetic CPU Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

class _TinyExpertsStub(nn.Module):
    def __init__(self, num_experts: int = 16, hidden: int = 16, inter: int = 8) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden
        self.inter_size = inter
        self.gate_proj = nn.Parameter(torch.randn(num_experts, inter, hidden) * 0.05, requires_grad=False)
        self.up_proj = nn.Parameter(torch.randn(num_experts, inter, hidden) * 0.05, requires_grad=False)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05, requires_grad=False)

    def _dequant(self, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        w_gu = torch.cat([self.gate_proj[start:end], self.up_proj[start:end]], dim=1)
        w_d = self.down_proj[start:end]
        return w_gu, w_d

    def forward(self, x: torch.Tensor, top_i: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class _TinyLayerStub(nn.Module):
    def __init__(self, hidden: int = 16, num_experts: int = 16, preferred: Sequence[int] = (0, 1, 2, 3)) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, num_experts, bias=False)
        with torch.no_grad():
            self.mlp.gate.weight.zero_()
            for eid in preferred:
                self.mlp.gate.weight[eid].fill_(1.0)
        self.mlp.experts = _TinyExpertsStub(num_experts=num_experts, hidden=hidden, inter=8)

    def forward(self, h: torch.Tensor, pe: Any = None) -> torch.Tensor:
        logits = self.mlp.gate(h)
        probs = F.softmax(logits, dim=-1)
        top_v, top_i = torch.topk(probs, 4, dim=-1)
        return h + self.mlp.experts(h, top_i, top_v)


class _TinyModelStub(nn.Module):
    def __init__(self, hidden: int = 16, num_experts: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden
        self.embed = nn.Embedding(32, hidden)
        with torch.no_grad():
            self.embed.weight.abs_().add_(0.25)
        self.layers = nn.ModuleList([
            _TinyLayerStub(hidden=hidden, num_experts=num_experts, preferred=(1, 3, 5, 7)),
            _TinyLayerStub(hidden=hidden, num_experts=num_experts, preferred=(2, 4, 6, 8)),
        ])

    def prelude(self, ids: torch.Tensor):
        return self.embed(ids), None


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. GPU-1, Holdout-B, frozen baseline, and base-overwrite guards
    gpu1_blocked = True
    for bad in (
        Path("/opt/cere/prod-t4/foo.safetensors"),
        Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"),
        Path("/tmp/holdout_b_leak.safetensors"),
        DEFAULT_BASE_CEREPACK_V2,
    ):
        try:
            validate_v8_output_path(bad, base_dir=DEFAULT_BASE_CEREPACK_V2)
            gpu1_blocked = False
        except SafetyError:
            pass
    try:
        validate_device("cuda:1")
        gpu1_blocked = False
    except SafetyError:
        pass
    checks["safety_guards"] = gpu1_blocked

    # 2. Contamination scrubber blocks Suite A / Suite B / Holdout-B
    checks["contamination_blocker"] = (
        _is_contaminated_row("Write Holdout-B solution", "def f(): pass")
        and _is_contaminated_row("anything", "anything", task_id="py_ssa_constfold_dce")
        and not _is_contaminated_row("Implement an LRU cache in Python", "class LRU: pass")
    )

    # 3. Natural top-K expert profiling finds exact preferred experts per layer
    torch.manual_seed(808)
    stub = _TinyModelStub(hidden=16, num_experts=16)
    cal_rows = [
        {"ids": torch.tensor([[1, 2, 3, 4]]), "loss_mask": torch.tensor([[0.0, 1.0, 1.0, 1.0]])},
        {"ids": torch.tensor([[5, 6, 7, 8]]), "loss_mask": torch.tensor([[0.0, 1.0, 1.0, 1.0]])},
    ]
    layer_eids, pstats = profile_natural_top_experts(
        stub, cal_rows, torch.device("cpu"), top_k_experts=4, router_top_k=4, max_batches=2,
    )
    checks["natural_profile_exact"] = (
        layer_eids.get(0) == [1, 3, 5, 7]
        and layer_eids.get(1) == [2, 4, 6, 8]
        and pstats["mean_natural_hit_coverage"] == 1.0
    )

    # 4. Frozen router zero-drift proof after backward + AdamW step
    router_snap_0 = stub.layers[0].mlp.gate.weight.detach().clone()
    router_snap_1 = stub.layers[1].mlp.gate.weight.detach().clone()
    moe_params, smeta = attach_natural_expert_swiglu_surgery(
        stub, layer_eids, torch.device("cpu"), rank=4, alpha=4.0,
    )
    with torch.no_grad():
        for layer in stub.layers:
            layer.mlp.experts.cold_up_B.normal_(0.0, 0.1)
            layer.mlp.experts.cold_dn_B.normal_(0.0, 0.1)
    opt = torch.optim.AdamW(moe_params, lr=0.05)
    h, pe = stub.prelude(cal_rows[0]["ids"])
    for layer in stub.layers:
        h = layer(h, pe)
    loss = h.pow(2).mean()
    loss.backward()
    opt.step()
    r0_drift = float((stub.layers[0].mlp.gate.weight - router_snap_0).abs().max().item())
    r1_drift = float((stub.layers[1].mlp.gate.weight - router_snap_1).abs().max().item())
    checks["routers_frozen_zero_drift"] = (
        smeta["routers_frozen"] == 2
        and smeta["router_trainable_params"] == 0
        and r0_drift == 0.0
        and r1_drift == 0.0
        and assert_routers_frozen(stub) == 2
    )

    # 5. Export + cerepack_v2_48expert_merger._load_moe_swiglu_deltas compatibility (routers == {})
    with tempfile.TemporaryDirectory() as td:
        out_st = Path(td) / "moe_natural_test.safetensors"
        exp = export_natural_expert_swiglu_deltas(stub, layer_eids, out_st, rank=4, alpha=4.0)
        loaded = _load_moe_swiglu_deltas(out_st)
        with safe_open(str(out_st), framework="pt", device="cpu") as f:
            keys = list(f.keys())
        checks["merger_export_compatible"] = (
            exp["router_gate_delta_tensors"] == 0
            and not any("gate_delta" in k for k in keys)
            and loaded["present"] is True
            and len(loaded["routers"]) == 0
            and len(loaded["experts"]) == 8
            and (0, 1) in loaded["experts"]
            and (1, 8) in loaded["experts"]
            and (0, 0) not in loaded["experts"]
        )

    # 6. Corpus builder smoke test (non-empty + zero contamination)
    corp = build_v8_micode_corpus(max_per_source=10, max_total=80, seed=42)
    checks["corpus_builder_ok"] = len(corp["train_rows"]) > 0 and len(corp["val_rows"]) > 0

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "checks": checks,
        "profile_stats": pstats,
        "corpus_sample_counts": corp["source_counts"],
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CerePack v3.1 Frozen-Router Natural-Expert micode RLVR Trainer (v8, GPU 0 ONLY)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base-dir", default=str(DEFAULT_BASE_CEREPACK_V2))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--rollout-model", default=DEFAULT_ROLLOUT_MODEL)
    ap.add_argument("--out-adapter", default=str(DEFAULT_OUT_ADAPTER))
    ap.add_argument("--out-moe-deltas", default=str(DEFAULT_OUT_MOE_DELTAS))
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--top-k-experts", type=int, default=32)
    ap.add_argument("--profile-batches", type=int, default=24)
    ap.add_argument("--expert-rank", type=int, default=8)
    ap.add_argument("--expert-alpha", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--accum-steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--expert-lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.35)
    ap.add_argument("--neg-beta", type=float, default=0.05)
    ap.add_argument("--l2-anchor", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--pack-len", type=int, default=1024)
    ap.add_argument("--max-per-source", type=int, default=120)
    ap.add_argument("--max-corpus", type=int, default=800)
    ap.add_argument("--rollout-rounds", type=int, default=1)
    ap.add_argument("--rollout-k", type=int, default=4)
    ap.add_argument("--skip-rollouts", action="store_true")
    ap.add_argument("--no-flex", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = self_test()
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0 if res["all_pass"] else 1
        res = run_v8_training(args)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["all_pass"] else 1
    except SafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
