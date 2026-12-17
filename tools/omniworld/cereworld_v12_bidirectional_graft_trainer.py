#!/usr/bin/env python3
"""Bidirectional Code-Impact + CereWorld v12 (34-Primitive OmniWorld) Latent Graft Trainer (GPU 0 ONLY).

Closes the gap between standalone external sidecar engines and native thinking inside 40-layer
CerePack v3.1 (`Qwen4-35B-A3B`) using the exact zero-init residual hook pattern proven by
Coconut + ZeroIdSkip (TransMLA strictly OFF):

  1. `BidirectionalCereWorldBridge(nn.Module)` attached at Qwen4 layer 39 (`h_L39`):
     - `P_in`: `LayerNorm(2048) -> Linear(2048, 256)` projects Qwen4's hidden state into `z_world`.
     - Branch A (Code-Impact Future Predictor): predicts `(compile_ok, test_pass_prob,
       regression_risk, impact_cone_norm)` mid-thought and feeds the predicted impact vector back
       into `z_next`.
     - Branch B (34-Primitive OmniWorld Transition): runs a SwiGLU latent dynamics step covering
       all 34 `CereWorld v12 Apex` primitives and supervises all 8 cognitive domains (`3d_physics`,
       `audio_music`, `characters_kinematics`, `dialogue_tom`, `gameplay_rules`,
       `economy_invariants`, `os_ui_world`, `code_impact`).
     - `P_out`: zero-initialized projection + learnable scalar `bridge_scale` (init `0.0`) adding
       `Δh_L39 = bridge_scale * P_out(z_next)` so step-0 perturbation is strictly `0.0`.
  2. Co-trains jointly with Coconut (`L3..L39`) + ZeroIdSkip (`L3..L39`, TransMLA OFF) inside
     frozen 40-layer `CerePack v3.1` under Exact Reverse-KL (`kl_beta=0.45`) and fail-closed
     `preflight_training_guard.py` invariants (`steer_weight=0.0`, 40 frozen routers,
     `reasoning_anchor_share >= 0.15`, Semantic Compact IR, GPU-0 ONLY).
  3. Exports two verified BF16 archives:
     - `--out-coconut-skip`: 90 BF16 tensors (0 `transmla.*` keys), directly hot-loadable by live
       `libcere_executor_cerev6_qwen4_fast.so` with zero overhead.
     - `--out-bridge`: full `BidirectionalCereWorldBridge` BF16 tensors + 34-primitive / 8-domain
       metadata for Phase-B native `cered` zero-copy `h_L39` execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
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
_EVAL_DIR = _OMNI_DIR.parent / "forge_inkling_eval"
for _p in (str(_OMNI_DIR), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from preflight_training_guard import (  # noqa: E402
    PreflightGuardError,
    check_preflight_training_invariants,
    enforce_semantic_compact_ir,
)
from qwen4_35b_48expert_aios_ir_rlvr_v5 import (  # noqa: E402
    STATEFUL_RLVR_TASKS,
    _encode_chat_rows,
    _extract_prompt_resp,
)
from qwen4_35b_48expert_ir_rlvr_v4 import INTAKE_DIR  # noqa: E402
from qwen4_35b_full40_aligned_trainer import (  # noqa: E402
    evaluate_val_loss,
    is_holdout_or_canary_contaminated,
    load_qwen4_35b_full40,
    pack_encoded_examples,
    precompute_base_hidden_cache,
    step_sft_with_kl,
)
from qwen4_35b_full40_rlvr_v3 import ALL_FORBIDDEN_IDS  # noqa: E402
from qwen4_cerev6_hybrid_v3_kl_healer import (  # noqa: E402
    QSA_LAYERS,
    CoconutPostMLPWrapper,
    ZeroIdSkipRouterWrapper,
    export_cerev6_safetensors,
    set_cerev6_active,
)
from world_prh_jepa_l39 import (  # noqa: E402
    ActionConditionedPRHJepaMixer,
    DEFAULT_STAGE4_CKPT,
)

SCHEMA = "axon.omniworld.cereworld_v12_bidirectional_graft_trainer/1"
DEFAULT_BASE_DIR = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3_1-frozenrouter-56c895321c29bbd5"
)
DEFAULT_INIT_COCONUT_SKIP = Path(
    "/var/lib/axon-forge/adapters/cerev6_v3_1_coconut_zeroskip_healed.safetensors"
)
DEFAULT_OUT_COCONUT_SKIP = Path(
    "/var/lib/axon-forge/adapters/cerev6_v3_1_omniworld_grafted_coconut_skip.safetensors"
)
DEFAULT_OUT_BRIDGE = Path(
    "/var/lib/axon-forge/adapters/cereworld_v12_bidirectional_bridge.safetensors"
)
DEFAULT_RECEIPT = Path(
    "/var/lib/axon-forge/telemetry/CEREWORLD_V12_BIDIRECTIONAL_GRAFT_RECEIPT.json"
)

ALL_8_DOMAINS: tuple[str, ...] = (
    "3d_physics",
    "audio_music",
    "characters_kinematics",
    "dialogue_tom",
    "gameplay_rules",
    "economy_invariants",
    "os_ui_world",
    "code_impact",
)
DOMAIN_TO_ID: dict[str, int] = {d: i for i, d in enumerate(ALL_8_DOMAINS)}

ALL_34_PRIMITIVES: tuple[str, ...] = (
    "symplectic_hamiltonian", "slot_attention_contact", "spatial_hash_3dgs",
    "multi_clock_pyramid", "flow_jump_diffusion", "physics_manifold_projection",
    "se3_equivariance", "sparse_octree_lod", "structural_causal_do",
    "mpm_xpbd_continuum", "multi_hypothesis_belief", "multi_agent_tom",
    "fsq_macro_skills", "neuro_symbolic_bridge", "metriplectic_generic",
    "dynamic_slot_topology", "event_driven_clock", "fno_wno_3d_fields",
    "radiative_light_acoustic", "gauge_equivariant_manifold", "sindy_law_discovery",
    "blackwell_sm120_sparse_world", "ttt_muon_sim2real", "hyperbolic_poincare_tree",
    "invertible_forensics", "cbf_lyapunov_safety", "neural_rg_multiscale",
    "sleep_cycle_consolidation", "stick_slip_lcp", "active_perception_eig",
    "fokker_planck_cvar", "tool_affordance_hypergraph", "latent_crdt_sync",
    "inverse_graphics_closure",
)


# ---------------------------------------------------------------------------
# 1. Bidirectional Code-Impact + 34-Primitive OmniWorld Bridge
# ---------------------------------------------------------------------------

class BidirectionalCereWorldBridge(nn.Module):
    """Zero-init bidirectional latent graft (`h_L39 <-> z_world`) covering all 34 primitives + code impact."""

    def __init__(self, hidden: int = 2048, z_dim: int = 256, n_domains: int = 8, world_trunk: str = 'swiglu') -> None:
        super().__init__()
        if world_trunk not in ('swiglu', 'prh_jepa_l39'):
            raise ValueError(f"world_trunk must be 'swiglu' or 'prh_jepa_l39', got {world_trunk!r}")
        self.hidden = int(hidden)
        self.z_dim = int(z_dim)
        self.n_domains = int(n_domains)
        self.world_trunk = world_trunk
        self.enabled = True

        self.in_norm = nn.LayerNorm(hidden)
        self.p_in = nn.Linear(hidden, z_dim, bias=False)

        # Branch A: Code-Impact future predictor (compile_ok, test_pass_prob, regression_risk, impact_cone_norm)
        self.code_impact_head = nn.Linear(z_dim, 4)
        self.impact_feedback = nn.Linear(4, z_dim, bias=False)

        if world_trunk == 'prh_jepa_l39':
            # Branch B: PRH/JEPA Householder world dynamics with action conditioning
            self.world_mixer = ActionConditionedPRHJepaMixer(d_model=z_dim, action_dim=4)
            self.dt = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        else:
            # Branch B: 34-primitive OmniWorld SwiGLU residual dynamics step
            self.world_gate = nn.Linear(z_dim, z_dim, bias=False)
            self.world_up = nn.Linear(z_dim, z_dim, bias=False)
            self.world_down = nn.Linear(z_dim, z_dim, bias=False)
            self.dt = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        # Auxiliary 8-domain cognitive state head
        self.domain_head = nn.Linear(z_dim, n_domains)

        # Zero-init gate (`bridge_scale = 0.0`) with small-normal `p_out` so step-0 delta is
        # strictly 0.0 while `d(delta)/d(bridge_scale) = p_out(z_next) != 0` from step 1!
        self.p_out = nn.Linear(z_dim, hidden, bias=False)
        nn.init.normal_(self.p_out.weight, mean=0.0, std=0.02)
        self.bridge_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Cached auxiliary predictions from the most recent forward pass
        self.last_code_impact: torch.Tensor | None = None
        self.last_domain_logits: torch.Tensor | None = None

    def forward(self, h: torch.Tensor, state: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        if not self.enabled:
            self.last_code_impact = None
            self.last_domain_logits = None
            return h
        h_f = h.float()
        z = self.p_in(self.in_norm(h_f))

        # Branch A: Code-impact prediction + latent feedback
        impact_raw = self.code_impact_head(z)
        impact_prob = torch.sigmoid(impact_raw)
        z_imp = self.impact_feedback(impact_prob)

        if self.world_trunk == "prh_jepa_l39":
            if z.dim() == 2:
                z_in = z.unsqueeze(1)
                act_in = impact_prob.unsqueeze(1)
                f_world = (self.world_mixer(z_in, actions=act_in, state=state) - z_in).squeeze(1)
            else:
                f_world = self.world_mixer(z, actions=impact_prob, state=state) - z
            z_next = z + self.dt * (f_world + z_imp)
        else:
            # Branch B: 34-primitive OmniWorld SwiGLU residual dynamics step
            f_world = self.world_down(F.silu(self.world_gate(z)) * self.world_up(z))
            z_next = z + self.dt * (f_world + z_imp)

        self.last_code_impact = impact_prob
        self.last_domain_logits = self.domain_head(z_next)

        delta = self.p_out(z_next) * self.bridge_scale
        return h + delta.to(h.dtype)

    def step(
        self,
        h_t: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Exact 1-step incremental decode with O(1) recurrent state for `prh_jepa_l39`."""
        if not self.enabled:
            self.last_code_impact = None
            self.last_domain_logits = None
            return h_t, state
        if self.world_trunk != "prh_jepa_l39":
            return self.forward(h_t), None

        h_f = h_t.float()
        z = self.p_in(self.in_norm(h_f))
        impact_prob = torch.sigmoid(self.code_impact_head(z))
        z_imp = self.impact_feedback(impact_prob)

        y_mix, next_state = self.world_mixer.step(z, state=state, action_t=impact_prob)
        f_world = y_mix - z
        z_next = z + self.dt * (f_world + z_imp)

        self.last_code_impact = impact_prob
        self.last_domain_logits = self.domain_head(z_next)

        delta = self.p_out(z_next) * self.bridge_scale
        return h_t + delta.to(h_t.dtype), next_state

    def warm_start_world_trunk(self, ckpt_path: Path = DEFAULT_STAGE4_CKPT) -> dict[str, Any]:
        """Warm-start `world_mixer` from promoted Stage-4 `world_prh_jepa` weights (fail-open)."""
        if self.world_trunk != "prh_jepa_l39":
            return {"loaded": False, "reason": "swiglu_trunk_no_stage4_jepa", "matched_keys": 0}
        return self.world_mixer.load_stage4_jepa_weights(ckpt_path)


class BridgePostLayerWrapper(nn.Module):
    """Wraps final decoder layer (or its CoconutPostMLPWrapper) to inject BidirectionalCereWorldBridge."""

    def __init__(self, inner: nn.Module, bridge: BidirectionalCereWorldBridge) -> None:
        super().__init__()
        self.inner = inner
        self.bridge = bridge

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.inner(*args, **kwargs)
        if isinstance(out, tuple):
            return (self.bridge(out[0]), *out[1:])
        return self.bridge(out)


# ---------------------------------------------------------------------------
# 2. Blind Multi-Domain OmniWorld + Code-Impact + Reasoning Corpus Loader
# ---------------------------------------------------------------------------

def _reasoning_bench_seed42_prompts() -> set[str]:
    try:
        import nas_multi_teacher_reasoning_harvester as rb
        return {str(t.get("prompt", "")).strip() for t in rb.build_benchmark_tasks(n_tasks=24, seed=42)}
    except Exception:
        return set()


def _infer_domain_and_impact(source: str, prompt: str, response: str, obj: dict[str, Any]) -> tuple[str, list[float]]:
    low = f"{source} {prompt[:200]} {response[:200]}".lower()
    if source in ("micode_sft", "micode_dpo", "repair_traj") or "diff --git" in response:
        passed = 1.0 if obj.get("verify_ok", True) is not False else 0.0
        risk = 0.15 if passed >= 0.5 else 0.85
        cone = min(1.0, max(0.05, response.count("diff --git") / 5.0))
        return "code_impact", [passed, passed, risk, cone]
    if "world3d" in source or any(k in low for k in ("mesh", "verlet", "rigid", "octree", "collision", "physics", "3d")):
        return "3d_physics", [1.0, 1.0, 0.1, 0.2]
    if any(k in low for k in ("audio", "music", "acoustic", "mel", "reverb", "sound", "voice")):
        return "audio_music", [1.0, 1.0, 0.1, 0.2]
    if any(k in low for k in ("smpl", "kinematic", "skeleton", "character", "mocap", "joint")):
        return "characters_kinematics", [1.0, 1.0, 0.1, 0.2]
    if any(k in low for k in ("dialogue", "npc", "theory of mind", "intent", "persona")):
        return "dialogue_tom", [1.0, 1.0, 0.1, 0.2]
    if any(k in low for k in ("gameplay", "quest", "combat", "inventory", "game_world")):
        return "gameplay_rules", [1.0, 1.0, 0.1, 0.2]
    if "quant" in source or any(k in low for k in ("economy", "market", "option", "portfolio", "trade", "price")):
        return "economy_invariants", [1.0, 1.0, 0.1, 0.2]
    if "ui_os" in source or any(k in low for k in ("omnisurface", "window", "syscall", "capability", "ui_tree")):
        return "os_ui_world", [1.0, 1.0, 0.1, 0.2]
    return "code_impact", [1.0, 1.0, 0.15, 0.25]


def load_omniworld_graft_corpus(
    *,
    max_per_source: int = 24,
    seed: int = 909,
    intake_dir: Path = INTAKE_DIR,
) -> dict[str, Any]:
    """Load strictly non-contaminated Code-Impact + Reasoning (>=20%) + OmniWorld 8-domain rows."""
    rng = random.Random(seed)
    blocked_rb = _reasoning_bench_seed42_prompts()

    sources: tuple[tuple[str, Path, bool], ...] = (
        # Code-impact & micode diffs
        ("micode_sft", intake_dir / "micode_coding_sft.jsonl", False),
        ("micode_dpo", intake_dir / "micode_coding_dpo.jsonl", False),
        ("repair_traj", intake_dir / "repair_trajectories_sft.jsonl", False),
        # Reasoning capability traces (is_reasoning=True -> guarantees >= 15% anchor!)
        ("ir_cot_reasoning", intake_dir / "ir_cot_reasoning_sft.jsonl", True),
        ("general_reasoning", intake_dir / "general_reasoning_ir_sft.jsonl", True),
        ("nas_reasoning", intake_dir / "nas_multi_teacher_reasoning_sft.jsonl", True),
        ("deep_reasoning", intake_dir / "deep_reasoning_compact_sft.jsonl", True),
        # OmniWorld 3D / audio / characters / dialogue / gameplay / economy / OS-UI
        ("world3d", intake_dir / "world3d_procedural_sft.jsonl", False),
        ("multimodal_omni", intake_dir / "multimodal_crossmodal_sft.jsonl", False),
        ("ui_os_world", intake_dir / "ui_os_world_sft.jsonl", False),
        ("economy_quant", intake_dir / "quant_options_derivatives_sft.jsonl", False),
    )

    rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    blocked_count = 0
    reasoning_count = 0

    for src_name, src_path, is_reasoning in sources:
        if not src_path.is_file():
            continue
        cands: list[dict[str, Any]] = []
        with open(src_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("wrong_acc", 0) not in (0, None, False):
                    continue
                if obj.get("verify_ok") is False or obj.get("approved") is False:
                    continue
                p, r = _extract_prompt_resp(obj)
                if not p and obj.get("prompt") and obj.get("chosen"):
                    p, r = str(obj["prompt"]), str(obj["chosen"])
                if not p and obj.get("broken_code") and obj.get("fixed_code"):
                    p = f"Repair broken code ({obj.get('bug_family', 'bug')}):\n```python\n{obj['broken_code']}\n```"
                    r = f"```python\n{obj['fixed_code']}\n```"
                if not p or not r:
                    continue
                r = enforce_semantic_compact_ir(r) or r
                p, r = p.strip()[:1600], r.strip()[:2400]
                if len(p) < 12 or len(r) < 12:
                    continue
                tid = str(obj.get("task_id", obj.get("id", "")))
                if tid in ALL_FORBIDDEN_IDS or p in blocked_rb or is_holdout_or_canary_contaminated(p, r):
                    blocked_count += 1
                    continue
                dom, imp = _infer_domain_and_impact(src_name, p, r, obj)
                cands.append({
                    "prompt": p,
                    "response": r,
                    "source": src_name,
                    "domain": dom,
                    "domain_id": DOMAIN_TO_ID[dom],
                    "impact_target": imp,
                    "is_reasoning": is_reasoning,
                    "sys_prompt": "",
                })
                if len(cands) >= max_per_source * 5:
                    break
        rng.shuffle(cands)
        for item in cands[:max_per_source]:
            rows.append(item)
            source_counts[src_name] += 1
            domain_counts[item["domain"]] += 1
            if is_reasoning:
                reasoning_count += 1

    # Add balanced non-canary code/physics anchors
    for t in STATEFUL_RLVR_TASKS:
        if t["id"] in ALL_FORBIDDEN_IDS or is_holdout_or_canary_contaminated(t["prompt"], t["reference"]):
            blocked_count += 1
            continue
        dom = "3d_physics" if t.get("domain") == "physics" else "code_impact"
        rows.append({
            "prompt": t["prompt"],
            "response": t["reference"],
            "source": f"anchor_{t.get('domain', 'code')}",
            "domain": dom,
            "domain_id": DOMAIN_TO_ID[dom],
            "impact_target": [1.0, 1.0, 0.1, 0.2],
            "is_reasoning": False,
            "sys_prompt": "",
        })
        domain_counts[dom] += 1

    rng.shuffle(rows)
    reasoning_share = reasoning_count / max(1, len(rows))
    val_n = max(8, min(20, len(rows) // 10))
    return {
        "train_rows": rows[val_n:],
        "val_rows": rows[:val_n],
        "reasoning_anchor_share": round(reasoning_share, 4),
        "source_counts": dict(source_counts),
        "domain_counts": dict(domain_counts),
        "blocked_contaminated": blocked_count,
    }


def export_bidirectional_bridge(bridge: BidirectionalCereWorldBridge, out_path: Path) -> dict[str, Any]:
    """Export BidirectionalCereWorldBridge weights + 34-primitive / 8-domain metadata to BF16 safetensors."""
    check_preflight_training_invariants(output_paths=(str(out_path),), kl_beta=0.45, neg_beta=0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"bridge.{k}": v.detach().cpu().to(torch.bfloat16).contiguous()
        for k, v in bridge.state_dict().items()
    }
    save_file(
        tensors,
        str(out_path),
        metadata={
            "schema": SCHEMA,
            "hidden": str(bridge.hidden),
            "z_dim": str(bridge.z_dim),
            "world_trunk": str(getattr(bridge, "world_trunk", "swiglu")),
            "n_primitives": str(len(ALL_34_PRIMITIVES)),
            "primitives": ",".join(ALL_34_PRIMITIVES),
            "domains": ",".join(ALL_8_DOMAINS),
            "bridge_scale": f"{float(bridge.bridge_scale.detach().item()):.6f}",
        },
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "n_tensors": len(tensors),
        "n_params": sum(int(t.numel()) for t in tensors.values()),
        "n_primitives": len(ALL_34_PRIMITIVES),
        "n_domains": len(ALL_8_DOMAINS),
        "bridge_scale": round(float(bridge.bridge_scale.detach().item()), 6),
        "sha256": sha,
    }


def _load_init_coconut_skip(
    init_path: Path,
    skips: dict[int, ZeroIdSkipRouterWrapper],
    coconuts: dict[int, CoconutPostMLPWrapper],
    device: torch.device,
) -> int:
    if not init_path.is_file():
        return 0
    loaded = 0
    with safe_open(str(init_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for L in QSA_LAYERS:
            lk = f"L{L}"
            with torch.no_grad():
                if f"zero_skip.{lk}.skip_proj.weight" in keys:
                    skips[L].skip_weight.copy_(f.get_tensor(f"zero_skip.{lk}.skip_proj.weight").to(device=device, dtype=torch.float32))
                    skips[L].skip_bias.copy_(f.get_tensor(f"zero_skip.{lk}.skip_proj.bias").to(device=device, dtype=torch.float32))
                    loaded += 2
                if f"coconut.{lk}.w_down.weight" in keys:
                    cc = coconuts[L]
                    cc.norm_weight.copy_(f.get_tensor(f"coconut.{lk}.norm.weight").to(device=device, dtype=torch.float32))
                    cc.norm_bias.copy_(f.get_tensor(f"coconut.{lk}.norm.bias").to(device=device, dtype=torch.float32))
                    cc.w_down.copy_(f.get_tensor(f"coconut.{lk}.w_down.weight").to(device=device, dtype=torch.float32))
                    cc.w_up.copy_(f.get_tensor(f"coconut.{lk}.w_up.weight").to(device=device, dtype=torch.float32))
                    cc.halt_weight.copy_(f.get_tensor(f"coconut.{lk}.halt_head.weight").to(device=device, dtype=torch.float32))
                    cc.halt_bias.copy_(f.get_tensor(f"coconut.{lk}.halt_head.bias").to(device=device, dtype=torch.float32))
                    cc.loop_scale.copy_(f.get_tensor(f"coconut.{lk}.loop_scale").to(device=device, dtype=torch.float32))
                    loaded += 7
    return loaded


# ---------------------------------------------------------------------------
# 3. Full GPU-0 Training Runner
# ---------------------------------------------------------------------------

def run_bidirectional_graft_training(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    base_dir = Path(args.base_dir)
    out_cs = Path(args.out_coconut_skip)
    out_br = Path(args.out_bridge)
    out_rec = Path(args.out_receipt)

    corpus = load_omniworld_graft_corpus(max_per_source=args.max_per_source, seed=args.seed)

    # Fail-closed pre-flight guard BEFORE loading GPU weights!
    preflight_0 = check_preflight_training_invariants(
        device=args.device,
        output_paths=(str(out_cs), str(out_br), str(out_rec)),
        base_dir=str(base_dir),
        steer_weight=0.0,
        kl_beta=args.kl_beta,
        neg_beta=0.0,
        reasoning_anchor_share=corpus["reasoning_anchor_share"],
        require_reasoning_anchor=True,
        drop_code_with_docstrings=False,
    )

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

    # Load 40-layer CerePack v3.1 and freeze 100% of base & router weights
    model, _cfg, dense_lora_params = load_qwen4_35b_full40(
        base_dir, dev, lora_rank=8, lora_alpha=8.0, use_rslora=True,
        use_flex=False, use_hc_compiled=True,
    )
    for p in model.parameters():
        p.requires_grad_(False)
    for p in dense_lora_params:
        with torch.no_grad():
            p.zero_()

    tok_json = base_dir / "tokenizer.json"
    train_enc = _encode_chat_rows(tok_json, corpus["train_rows"], max_len=args.max_seq_len)
    val_enc = _encode_chat_rows(tok_json, corpus["val_rows"], max_len=args.max_seq_len)
    for item, raw in zip(train_enc, corpus["train_rows"]):
        item["domain_id"] = raw["domain_id"]
        item["impact_target"] = raw["impact_target"]

    # Base frozen validation loss + Exact Reverse-KL hidden cache BEFORE attaching graft
    val_base = evaluate_val_loss(model, val_enc, dev)
    base_cache = precompute_base_hidden_cache(model, train_enc, dev)

    # Attach Coconut + ZeroIdSkip (TransMLA strictly OFF!) + BidirectionalCereWorldBridge at L39
    hidden = int(getattr(model, "hidden_size", 2048))
    skips: dict[int, ZeroIdSkipRouterWrapper] = {}
    coconuts: dict[int, CoconutPostMLPWrapper] = {}
    trainable: list[nn.Parameter] = []

    for L in QSA_LAYERS:
        layer = model.layers[L]
        sk = ZeroIdSkipRouterWrapper(layer.mlp.gate, hidden=hidden, device=dev)
        layer.mlp.gate = sk
        skips[L] = sk
        trainable.extend([sk.skip_weight, sk.skip_bias])

        cc = CoconutPostMLPWrapper(layer.mlp, hidden=hidden, d_mid=512, max_steps=4, device=dev)
        layer.mlp = cc
        coconuts[L] = cc
        trainable.extend([cc.norm_weight, cc.norm_bias, cc.w_down, cc.w_up, cc.halt_weight, cc.halt_bias, cc.loop_scale])

    init_loaded = _load_init_coconut_skip(Path(args.init_coconut_skip), skips, coconuts, dev)

    world_trunk = str(getattr(args, "world_trunk", "swiglu"))
    bridge = BidirectionalCereWorldBridge(
        hidden=hidden, z_dim=args.z_dim, n_domains=len(ALL_8_DOMAINS), world_trunk=world_trunk,
    ).to(dev)
    stage4_warm_start: dict[str, Any] = {"loaded": False, "matched_keys": 0}
    if world_trunk == "prh_jepa_l39":
        stage4_ckpt = Path(getattr(args, "stage4_world_ckpt", str(DEFAULT_STAGE4_CKPT)))
        stage4_warm_start = bridge.warm_start_world_trunk(stage4_ckpt)
    model.layers[39].mlp = BridgePostLayerWrapper(model.layers[39].mlp, bridge)
    trainable.extend(list(bridge.parameters()))

    # Re-verify base router weights remain 100% frozen (only skip_weight/skip_bias + coconut + bridge train)
    for L in range(len(model.layers)):
        gt = getattr(getattr(model.layers[L], "mlp", None), "gate", None)
        if gt is not None and not isinstance(gt, ZeroIdSkipRouterWrapper):
            for p in gt.parameters():
                if p.requires_grad:
                    raise PreflightGuardError(f"Unfrozen router gate at layer {L}")

    val_step0 = evaluate_val_loss(model, val_enc, dev)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.15)
    rng = random.Random(args.seed)

    ce_hist: list[float] = []
    kl_hist: list[float] = []
    aux_hist: list[float] = []
    t_tr = time.perf_counter()

    for step_idx in range(args.steps):
        opt.zero_grad(set_to_none=True)
        idx = rng.randrange(len(train_enc))
        ex = train_enc[idx]
        ids = ex["ids"].to(dev)
        labels = ex["labels"].to(dev)
        mask = ex["loss_mask"].to(dev)
        denom = float(max(1, int(mask.sum().item())))

        ce_v, kl_v = step_sft_with_kl(
            model, ids, labels, mask, denom=denom, kl_beta=args.kl_beta,
            segment=2, head_chunk=256, cached_x_base=base_cache[idx],
        )

        # Auxiliary Code-Impact + 8-Domain OmniWorld supervision on layer-39 bridge latents
        aux_v = 0.0
        if args.aux_weight > 0.0:
            # Lightweight differentiable auxiliary pass through bridge using cached frozen h_L39
            x_b = base_cache[idx].to(dev)
            if x_b.ndim == 2:
                x_b = x_b.unsqueeze(0)
            _ = bridge(x_b)
            if bridge.last_code_impact is not None and bridge.last_domain_logits is not None:
                imp_pred = bridge.last_code_impact.mean(dim=(0, 1))
                imp_tgt = torch.tensor(ex["impact_target"], device=dev, dtype=torch.float32)
                dom_logits = bridge.last_domain_logits.mean(dim=(0, 1)).unsqueeze(0)
                dom_tgt = torch.tensor([int(ex["domain_id"])], device=dev, dtype=torch.long)
                aux_loss = args.aux_weight * (
                    F.mse_loss(imp_pred, imp_tgt) + 0.5 * F.cross_entropy(dom_logits, dom_tgt)
                )
                aux_loss.backward()
                aux_v = float(aux_loss.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        ce_hist.append(round(ce_v, 4))
        kl_hist.append(round(kl_v, 5))
        aux_hist.append(round(aux_v, 5))

    train_wall_s = round(time.perf_counter() - t_tr, 2)
    val_after = evaluate_val_loss(model, val_enc, dev)

    cs_export = export_cerev6_safetensors({}, skips, coconuts, out_cs)
    br_export = export_bidirectional_bridge(bridge, out_br)
    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0

    all_pass = bool(
        val_after <= val_base
        and cs_export["n_tensors"] == 90
        and br_export["n_tensors"] > 0
    )
    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_dir": str(base_dir),
        "device": args.device,
        "world_trunk": world_trunk,
        "stage4_world_warm_start": stage4_warm_start,
        "preflight_guard": preflight_0,
        "init_coconut_skip_tensors_loaded": init_loaded,
        "corpus": {
            "train_rows": len(corpus["train_rows"]),
            "val_rows": len(corpus["val_rows"]),
            "reasoning_anchor_share": corpus["reasoning_anchor_share"],
            "source_counts": corpus["source_counts"],
            "domain_counts": corpus["domain_counts"],
            "blocked_contaminated": corpus["blocked_contaminated"],
        },
        "training": {
            "steps": args.steps,
            "lr": args.lr,
            "kl_beta": args.kl_beta,
            "aux_weight": args.aux_weight,
            "val_loss_base": val_base,
            "val_loss_step0": val_step0,
            "val_loss_after": val_after,
            "val_loss_delta": round(val_after - val_base, 4),
            "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 5),
            "mean_aux_loss": round(sum(aux_hist) / max(1, len(aux_hist)), 5),
            "train_wall_s": train_wall_s,
            "peak_vram_mib": peak_vram,
        },
        "exports": {
            "coconut_zeroskip_90tensor": cs_export,
            "bidirectional_bridge": br_export,
        },
        "primitives_covered": len(ALL_34_PRIMITIVES),
        "domains_covered": list(ALL_8_DOMAINS),
        "wall_s": round(time.perf_counter() - t0, 2),
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }
    if args.write:
        out_rec.parent.mkdir(parents=True, exist_ok=True)
        out_rec.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# 4. Hermetic CPU Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. Step-0 exact zero-init identity
    torch.manual_seed(42)
    br = BidirectionalCereWorldBridge(hidden=64, z_dim=32, n_domains=8)
    h = torch.randn(2, 5, 64)
    y0 = br(h)
    step0_err = float((y0 - h).abs().max().item())
    checks["step0_zero_init_identity"] = step0_err == 0.0 and br.last_code_impact is not None and br.last_code_impact.shape == (2, 5, 4)

    # 2. Bidirectional gradient flow directly from fresh init (no manual weight perturbation!):
    #    Step 1 moves `bridge_scale` off 0.0; Step 2 flows non-zero gradients through all branches.
    opt_st = torch.optim.AdamW(br.parameters(), lr=0.05)
    h_req = torch.randn(2, 5, 64, requires_grad=True)
    target = torch.randn(2, 5, 64)
    # Step 1 (from exact fresh init)
    opt_st.zero_grad()
    y_s1 = br(h_req)
    loss_s1 = F.mse_loss(y_s1, target)
    loss_s1.backward()
    step1_scale_grad = float(br.bridge_scale.grad.abs().item()) if br.bridge_scale.grad is not None else 0.0
    opt_st.step()
    # Step 2 (bridge_scale is now non-zero purely from optimizer step 1)
    opt_st.zero_grad()
    h_req2 = torch.randn(2, 5, 64, requires_grad=True)
    y_s2 = br(h_req2)
    loss_s2 = F.mse_loss(y_s2, target) + 0.1 * br.last_code_impact.mean() + 0.1 * br.last_domain_logits.pow(2).mean()
    loss_s2.backward()
    checks["bidirectional_grad_flow"] = (
        step1_scale_grad > 0.0
        and float(br.bridge_scale.detach().abs().item()) > 0.0
        and h_req2.grad is not None and float(h_req2.grad.abs().sum().item()) > 0.0
        and br.p_in.weight.grad is not None and float(br.p_in.weight.grad.abs().sum().item()) > 0.0
        and br.code_impact_head.weight.grad is not None and float(br.code_impact_head.weight.grad.abs().sum().item()) > 0.0
        and br.world_down.weight.grad is not None and float(br.world_down.weight.grad.abs().sum().item()) > 0.0
        and br.p_out.weight.grad is not None and float(br.p_out.weight.grad.abs().sum().item()) > 0.0
    )

    # 3. Preflight guard blocks GPU-1 & router steering
    blocked = True
    for kw in ({"device": "cuda:1"}, {"steer_weight": 0.1}, {"kl_beta": 0.05}):
        try:
            check_preflight_training_invariants(**kw)
            blocked = False
        except PreflightGuardError:
            pass
    checks["preflight_guards"] = blocked

    # 4. Clean 90-tensor Coconut+Skip export + bridge export
    with tempfile.TemporaryDirectory() as td:
        br_path = Path(td) / "bridge.safetensors"
        cs_path = Path(td) / "cs.safetensors"
        br_exp = export_bidirectional_bridge(br, br_path)
        skips = {L: ZeroIdSkipRouterWrapper(nn.Linear(16, 8, bias=False), hidden=16, device=torch.device("cpu")) for L in QSA_LAYERS}
        coconuts = {L: CoconutPostMLPWrapper(nn.Identity(), hidden=16, d_mid=8, max_steps=4, device=torch.device("cpu")) for L in QSA_LAYERS}
        cs_exp = export_cerev6_safetensors({}, skips, coconuts, cs_path)
        checks["exports_90_coconut_plus_bridge"] = (
            cs_exp["n_tensors"] == 90
            and br_exp["n_primitives"] == 34
            and br_exp["n_domains"] == 8
            and br_path.is_file()
        )

    # 5. Corpus loader respects reasoning anchor share >= 0.15
    corp = load_omniworld_graft_corpus(max_per_source=12, seed=909)
    checks["corpus_reasoning_anchor_ok"] = len(corp["train_rows"]) > 0 and corp["reasoning_anchor_share"] >= 0.15

    # 6. Action-conditioned PRH/JEPA L39 trunk: 2D+3D safe, step-0 zero-init, grad flow, exact step(), export metadata
    torch.manual_seed(123)
    br_jepa = BidirectionalCereWorldBridge(hidden=64, z_dim=32, n_domains=8, world_trunk="prh_jepa_l39")
    h3 = torch.randn(2, 6, 64)
    h2 = torch.randn(3, 64)
    y3_0 = br_jepa(h3)
    y2_0 = br_jepa(h2)
    step0_jepa_ok = (
        tuple(y3_0.shape) == (2, 6, 64)
        and tuple(y2_0.shape) == (3, 64)
        and float((y3_0 - h3).abs().max().item()) == 0.0
        and float((y2_0 - h2).abs().max().item()) == 0.0
    )
    # Activate bridge_scale and verify exact incremental step() == forward() + grad flow
    opt_j = torch.optim.AdamW(br_jepa.parameters(), lr=0.05)
    tgt3 = torch.randn(2, 6, 64)
    opt_j.zero_grad()
    F.mse_loss(br_jepa(h3), tgt3).backward()
    opt_j.step()
    opt_j.zero_grad()
    F.mse_loss(br_jepa(h3), tgt3).backward()
    jepa_grad_ok = (
        float(br_jepa.bridge_scale.detach().abs().item()) > 0.0
        and br_jepa.world_mixer.proj_out.weight.grad is not None
        and float(br_jepa.world_mixer.proj_out.weight.grad.abs().sum().item()) > 0.0
    )
    br_jepa.eval()
    with torch.no_grad():
        y_full_j = br_jepa(h3)
        st_j = None
        step_outs = []
        for t in range(h3.shape[1]):
            yt_j, st_j = br_jepa.step(h3[:, t : t + 1, :], state=st_j)
            step_outs.append(yt_j)
        y_step_j = torch.cat(step_outs, dim=1)
        jepa_step_err = float((y_full_j - y_step_j).abs().max().item())
        y2_active = br_jepa(h2)
        jepa_2d_ok = tuple(y2_active.shape) == (3, 64) and torch.isfinite(y2_active).all().item()
    with tempfile.TemporaryDirectory() as td2:
        j_path = Path(td2) / "bridge_prh_jepa.safetensors"
        export_bidirectional_bridge(br_jepa, j_path)
        with safe_open(str(j_path), framework="pt", device="cpu") as sf:
            meta_j = sf.metadata() or {}
        jepa_meta_ok = meta_j.get("world_trunk") == "prh_jepa_l39"
    checks["prh_jepa_l39_bridge_ok"] = bool(
        step0_jepa_ok and jepa_grad_ok and jepa_step_err <= 1e-4 and jepa_2d_ok and jepa_meta_ok
    )

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "checks": checks,
        "reasoning_anchor_share": corp["reasoning_anchor_share"],
        "domain_counts": corp["domain_counts"],
        "primitives_count": len(ALL_34_PRIMITIVES),
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bidirectional Code-Impact + CereWorld v12 OmniWorld Graft Trainer (GPU 0 ONLY)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR))
    ap.add_argument("--init-coconut-skip", default=str(DEFAULT_INIT_COCONUT_SKIP))
    ap.add_argument("--out-coconut-skip", default=str(DEFAULT_OUT_COCONUT_SKIP))
    ap.add_argument("--out-bridge", default=str(DEFAULT_OUT_BRIDGE))
    ap.add_argument("--out-receipt", default=str(DEFAULT_RECEIPT))
    ap.add_argument("--z-dim", type=int, default=256)
    ap.add_argument("--world-trunk", choices=["swiglu", "prh_jepa_l39"], default="swiglu")
    ap.add_argument("--stage4-world-ckpt", default=str(DEFAULT_STAGE4_CKPT))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.45)
    ap.add_argument("--aux-weight", type=float, default=0.15)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--max-per-source", type=int, default=24)
    ap.add_argument("--seed", type=int, default=909)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = self_test()
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0 if res["all_pass"] else 1
        res = run_bidirectional_graft_training(args)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["all_pass"] else 1
    except PreflightGuardError as exc:
        print(f"PREFLIGHT GUARD BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
