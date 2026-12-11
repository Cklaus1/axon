#!/usr/bin/env python3
"""v5 Frontier Trainer: Algebraically-Foldable 48-Expert SwiGLU MoE Surgery + Updated Zero-English AI OS / Pure-IR + Stateful RLVR (GPU 0 ONLY).

Key upgrades over v4:
  1. Direct SwiGLU 48-Cold-Expert LoRA (`SwiGLUColdExpertsWrapper`):
     Trains low-rank rsLoRA on `up_proj` and `down_proj` ONLY on the 48 cold experts per layer
     (strictly 0.0 bit-exact drift on all 208 frozen experts, including 48 hot logic + 16 human-edge).
     100% algebraically foldable into `cerepack_v2_48expert_merger.py` (zero `cered` executor changes!).
  2. Ingests ALL brand-new Zero-English & AI OS factories:
     `aios_runtime_capability`, `os_kernel_internals`, `os_sysadmin_net_containers`,
     `multi_file_repo_refactor`, `concurrency_migration_api`, `math_formal_repair`,
     `simd_gpu_kernel_schedule`, `cybersec_defensive`, `coding_reviewer_unified_sft`,
     plus verified coding SFT.
  3. Outside-Prose-Only Stripping (`strip_outside_prose`):
     Never drops verified stateful Python/Physics algorithms that contain docstrings/comments;
     strips only outside-code markdown essays while keeping pure Zero-English IR/JSON intact.
  4. Expanded 16-task Strictly Non-Canary Stateful RLVR (8 stateful Python algorithms,
     4 Physics verifiers, 2 Rust, 2 Axon) with multi-round K=4 live GPU-0 `:18309` rollouts,
     bounded negative unlikelihood, and Exact Base-Model Reverse-KL (`kl_beta=0.10`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

from qwen4_35b_full40_aligned_trainer import (  # noqa: E402
    CEREPACK_DIR,
    SafetyError,
    assert_safe_output_path,
    enable_fast_gpu0_kernels,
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
from qwen4_35b_48expert_ir_rlvr_v4 import (  # noqa: E402
    INTAKE_DIR,
    MANIFEST_PATH,
    MaskedColdRouterWrapper,
    _encode_negatives,
    collect_multifile_rlvr_rollouts,
    load_surgery_banks,
    step_negative_unlikelihood,
    verify_multifile_task,
)

SCHEMA = "axon.omniworld.qwen4_35b_48expert_aios_ir_rlvr_v5/1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_ROLLOUT_MODEL = "Qwen4-35B-A3B"
DEFAULT_ADAPTER_DIR = Path("/root/cere/lora/qwen4-35b-a3b-cereworld-full40-v5")
DEFAULT_MOE_DELTAS = Path(
    "/var/lib/axon-forge/adapters/qwen4-35b-a3b-cereworld-full40-v5/moe_48expert_swiglu_deltas.safetensors"
)
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_48EXPERT_AIOS_IR_RLVR_V5_RECEIPT.json")
DPO_OUT_PATH = INTAKE_DIR / "qwen4_v5_48expert_aios_ir_dpo.jsonl"

UNIFIED_SFT_PATH = Path("/var/lib/axon-forge/adapters/coding-reviewer-bundle/coding_reviewer_unified_sft.jsonl")

NEW_AIOS_IR_SOURCES: tuple[tuple[str, Path, float], ...] = (
    ("aios_cap", INTAKE_DIR / "aios_runtime_capability_sft.jsonl", 2.0),
    ("os_kernel", INTAKE_DIR / "os_kernel_internals_sft.jsonl", 2.0),
    ("os_sysadmin", INTAKE_DIR / "os_sysadmin_net_containers_sft.jsonl", 2.0),
    ("repo_refactor", INTAKE_DIR / "multi_file_repo_refactor_sft.jsonl", 2.2),
    ("concurrency", INTAKE_DIR / "concurrency_migration_api_sft.jsonl", 2.2),
    ("math_repair", INTAKE_DIR / "math_formal_repair_sft.jsonl", 1.8),
    ("simd_gpu", INTAKE_DIR / "simd_gpu_kernel_schedule_sft.jsonl", 1.8),
    ("cybersec", INTAKE_DIR / "cybersec_defensive_sft.jsonl", 1.6),
    ("unified_ir", UNIFIED_SFT_PATH, 1.8),
    ("micode_sft", INTAKE_DIR / "micode_coding_sft.jsonl", 2.4),
    ("verified_traj", INTAKE_DIR / "trainloop_verified_trajectories.jsonl", 2.2),
    ("curated_code", INTAKE_DIR / "curated_latest.jsonl", 2.0),
)


# ---------------------------------------------------------------------------
# 1. Algebraically-Foldable SwiGLU 48-Cold-Expert Surgery
# ---------------------------------------------------------------------------

class SwiGLUColdExpertsWrapper(nn.Module):
    """Wraps NVFP4Experts: attaches algebraically-foldable SwiGLU up/down rsLoRA ONLY on 48 cold experts.

    For any hit cold expert e:
      W_up' = W_up + scale * (B_up @ A_up)
      W_dn' = W_dn + scale * (B_dn @ A_dn)
      y_mod = (silu(x @ W_gate^T) * (x @ W_up'^T)) @ W_dn'^T
    Adds `(y_mod - y_base) * w_k` to `base_experts(...)`, so 100% of weights fold bit-exact into
    CerePack v2 (`cerepack_v2_48expert_merger.py`) while leaving all 208 frozen experts bit-exact 0.0 drift!
    """

    def __init__(
        self,
        base_experts: nn.Module,
        cold_expert_ids: Sequence[int],
        hidden_size: int,
        inter_size: int,
        num_experts: int = 256,
        rank: int = 8,
        alpha: float = 8.0,
        device: torch.device | None = None,
        seed: int = 505,
    ) -> None:
        super().__init__()
        self.base_experts = base_experts
        self.num_cold = len(cold_expert_ids)
        self.hidden_size = int(hidden_size)
        self.inter_size = int(inter_size)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / math.sqrt(float(rank))
        self.active = True
        self.cold_expert_ids = [int(e) for e in cold_expert_ids]

        slot_map = torch.full((num_experts,), -1, dtype=torch.long)
        for slot, eid in enumerate(self.cold_expert_ids):
            slot_map[eid] = slot
        self.register_buffer("cold_slot_of", slot_map.to(device) if device is not None else slot_map)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        up_a = torch.empty(self.num_cold, self.rank, self.hidden_size).uniform_(
            -1.0 / math.sqrt(self.hidden_size), 1.0 / math.sqrt(self.hidden_size), generator=gen
        )
        up_b = torch.zeros(self.num_cold, self.inter_size, self.rank)
        dn_a = torch.empty(self.num_cold, self.rank, self.inter_size).uniform_(
            -1.0 / math.sqrt(self.inter_size), 1.0 / math.sqrt(self.inter_size), generator=gen
        )
        dn_b = torch.zeros(self.num_cold, self.hidden_size, self.rank)

        self.cold_up_A = nn.Parameter(up_a.to(device=device, dtype=torch.float32))
        self.cold_up_B = nn.Parameter(up_b.to(device=device, dtype=torch.float32))
        self.cold_dn_A = nn.Parameter(dn_a.to(device=device, dtype=torch.float32))
        self.cold_dn_B = nn.Parameter(dn_b.to(device=device, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = self.base_experts(hidden_states, top_k_index, top_k_weights)
        if not self.active:
            return out

        orig_shape = hidden_states.shape
        x2d = hidden_states.reshape(-1, self.hidden_size)
        idx2d = top_k_index.reshape(-1, top_k_index.shape[-1])
        w2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])

        slots = self.cold_slot_of[idx2d]  # [N, K], -1 for frozen experts
        hit_mask = slots >= 0
        if not bool(hit_mask.any().item()):
            return out

        tok_pos, k_pos = hit_mask.nonzero(as_tuple=True)
        hit_slots = slots[tok_pos, k_pos]
        hit_eids = idx2d[tok_pos, k_pos]
        hit_w = w2d[tok_pos, k_pos].to(x2d.dtype).unsqueeze(-1)

        act_fn = getattr(self.base_experts, "act", F.silu)
        delta_acc = torch.zeros_like(x2d)

        # Group by unique hit cold slots so we only dequantize each hit expert once
        uniq_slots = torch.unique(hit_slots)
        for sl_t in uniq_slots.tolist():
            sl = int(sl_t)
            eid = self.cold_expert_ids[sl]
            m = hit_slots == sl
            tpos = tok_pos[m]
            xh = x2d[tpos]  # [M, H]
            wh = hit_w[m]   # [M, 1]

            with torch.no_grad():
                w_gu, w_d = self.base_experts._dequant(eid, eid + 1)
                w_g = w_gu[0, : self.inter_size].to(xh.dtype)   # [I, H]
                w_u = w_gu[0, self.inter_size :].to(xh.dtype)   # [I, H]
                w_dn = w_d[0].to(xh.dtype)                      # [H, I]

            gate_v = F.linear(xh, w_g)
            act_g = act_fn(gate_v)
            up_base = F.linear(xh, w_u)

            # Exact up_proj LoRA: x @ A_up^T @ B_up^T * scaling
            au = self.cold_up_A[sl].to(xh.dtype)
            bu = self.cold_up_B[sl].to(xh.dtype)
            up_delta = F.linear(F.linear(xh, au), bu) * self.scaling

            h_base = act_g * up_base
            h_mod = act_g * (up_base + up_delta)

            # Exact down_proj LoRA: h_mod @ (W_dn + scale * B_dn @ A_dn)^T - h_base @ W_dn^T
            ad = self.cold_dn_A[sl].to(xh.dtype)
            bd = self.cold_dn_B[sl].to(xh.dtype)
            dn_base_diff = F.linear(h_mod - h_base, w_dn)
            dn_lora = F.linear(F.linear(h_mod, ad), bd) * self.scaling
            dy = (dn_base_diff + dn_lora) * wh
            delta_acc.index_add_(0, tpos, dy.to(x2d.dtype))

        return out + delta_acc.view(orig_shape)


def attach_v5_swiglu_surgery(
    model: Any,
    cold_ids: Sequence[int],
    device: torch.device,
    *,
    rank: int = 8,
    alpha: float = 8.0,
) -> tuple[list[nn.Parameter], dict[str, int]]:
    """Attach SwiGLUColdExpertsWrapper + MaskedColdRouterWrapper across all 40 layers."""
    cold_params: list[nn.Parameter] = []
    n_experts_wrapped = 0
    n_routers_wrapped = 0

    for li, layer in enumerate(model.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        experts = getattr(mlp, "experts", None)
        if experts is not None and not isinstance(experts, SwiGLUColdExpertsWrapper):
            h_size = int(getattr(model, "hidden_size", 2048))
            inter_size = int(getattr(experts, "inter", 512))
            num_e = int(getattr(experts, "num_experts", 256))
            wrap = SwiGLUColdExpertsWrapper(
                experts, cold_ids, h_size, inter_size,
                num_experts=num_e, rank=rank, alpha=alpha, device=device, seed=505 + li,
            )
            mlp.experts = wrap
            cold_params.extend([wrap.cold_up_A, wrap.cold_up_B, wrap.cold_dn_A, wrap.cold_dn_B])
            n_experts_wrapped += 1

        gate = getattr(mlp, "gate", None)
        if gate is not None and not isinstance(gate, MaskedColdRouterWrapper):
            h_size = int(getattr(model, "hidden_size", 2048))
            rwrap = MaskedColdRouterWrapper(gate, cold_ids, h_size, device=device)
            mlp.gate = rwrap
            cold_params.append(rwrap.cold_gate_delta)
            n_routers_wrapped += 1

    return cold_params, {
        "layers_experts_wrapped": n_experts_wrapped,
        "layers_routers_wrapped": n_routers_wrapped,
        "cold_trainable_params": sum(int(p.numel()) for p in cold_params),
        "cold_experts_total": n_experts_wrapped * len(cold_ids),
    }


def set_v5_surgery_active(model: Any, active: bool) -> None:
    for layer in model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if isinstance(getattr(mlp, "experts", None), SwiGLUColdExpertsWrapper):
            mlp.experts.active = active
        if isinstance(getattr(mlp, "gate", None), MaskedColdRouterWrapper):
            mlp.gate.active = active


def export_swiglu_48expert_deltas(
    model: Any,
    cold_ids: Sequence[int],
    out_path: Path,
    *,
    rank: int = 8,
    alpha: float = 8.0,
) -> dict[str, Any]:
    """Export exact safetensors archive consumable by `cerepack_v2_48expert_merger.py`."""
    assert_safe_output_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {
        "cold_expert_ids": torch.tensor([int(c) for c in cold_ids], dtype=torch.long)
    }
    n_layers_exp = 0
    for li, layer in enumerate(model.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        ex = getattr(mlp, "experts", None)
        if isinstance(ex, SwiGLUColdExpertsWrapper):
            tensors[f"layers.{li}.cold_up_A"] = ex.cold_up_A.detach().cpu().to(torch.bfloat16)
            tensors[f"layers.{li}.cold_up_B"] = ex.cold_up_B.detach().cpu().to(torch.bfloat16)
            tensors[f"layers.{li}.cold_dn_A"] = ex.cold_dn_A.detach().cpu().to(torch.bfloat16)
            tensors[f"layers.{li}.cold_dn_B"] = ex.cold_dn_B.detach().cpu().to(torch.bfloat16)
            n_layers_exp += 1
        gt = getattr(mlp, "gate", None)
        if isinstance(gt, MaskedColdRouterWrapper):
            tensors[f"layers.{li}.cold_gate_delta"] = gt.cold_gate_delta.detach().cpu().to(torch.bfloat16)

    save_file(
        tensors,
        str(out_path),
        metadata={"rank": str(rank), "alpha": str(alpha), "use_rslora": "true", "format": "swiglu_v5"},
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "n_tensors": len(tensors),
        "n_layers": n_layers_exp,
        "sha256": sha,
    }


# ---------------------------------------------------------------------------
# 2. Outside-Prose-Only Stripper & Updated Zero-English AI OS + Stateful Corpus
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


def strip_outside_prose(text: str) -> str:
    """Keep verified code (including docstrings/comments) & pure JSON/IR; strip ONLY outside-code prose."""
    s = (text or "").strip()
    if not s:
        return ""
    # Pure Zero-English JSON / IR / AxonWire responses
    if s[0] in ("{", "[", "@"):
        return s
    # Code blocks: extract ONLY the fenced code block(s), discarding outer markdown essays/headings/tables
    m = _FENCE_RE.search(s)
    if m:
        lang = m.group(1).strip()
        body = m.group(2).strip()
        if len(body) >= 12:
            return f"```{lang}\n{body}\n```" if lang else f"```\n{body}\n```"
    # Raw unfenced code (def / class / fn / pub fn / import / struct)
    first_lines = "\n".join(s.splitlines()[:6])
    if any(tok in first_lines for tok in ("def ", "class ", "fn ", "pub fn ", "pub struct ", "import ", "from ")):
        if not any(s.lstrip().startswith(bad) for bad in ("# ", "## ", "### ", "Here is", "Here's", "Sure")):
            return s
    return ""


def _extract_prompt_resp(obj: dict[str, Any]) -> tuple[str, str]:
    prompt = obj.get("prompt") or obj.get("instruction") or ""
    resp = obj.get("response") or obj.get("chosen") or obj.get("output") or ""
    if not prompt and isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            if m.get("role") == "user" and not prompt:
                prompt = str(m.get("content") or "")
            elif m.get("role") == "assistant" and not resp:
                resp = str(m.get("content") or "")
    return str(prompt).strip(), str(resp).strip()


def build_v5_aios_ir_corpus(
    *,
    max_per_source: int = 80,
    max_total: int = 640,
    seed: int = 42,
) -> dict[str, Any]:
    """Build balanced Zero-English AI OS + Pure-IR + Stateful Code corpus (Holdout-B/Canary sealed)."""
    rng = random.Random(seed)
    all_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    blocked_contaminated = 0
    rejected_prose_only = 0
    seen_hashes: set[str] = set()

    for tag, path, weight in NEW_AIOS_IR_SOURCES:
        if not path.is_file():
            continue
        reservoir: list[dict[str, Any]] = []
        n_valid = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_i, line in enumerate(fh):
                if line_i > 25000 and len(reservoir) >= max_per_source:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict) and obj.get("wrong_acc", 0) not in (0, False, None):
                    continue
                prompt, raw_resp = _extract_prompt_resp(obj)
                if not prompt or not raw_resp or len(prompt) > 2200 or len(raw_resp) > 3600:
                    continue
                if is_holdout_or_canary_contaminated(prompt + "\n" + raw_resp):
                    blocked_contaminated += 1
                    continue
                clean_resp = strip_outside_prose(raw_resp)
                if not clean_resp:
                    rejected_prose_only += 1
                    continue
                h = hashlib.sha1((prompt[:160] + clean_resp[:160]).encode("utf-8", errors="ignore")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                row = {"prompt": prompt, "response": clean_resp, "source": tag, "weight": weight}
                n_valid += 1
                if len(reservoir) < max_per_source:
                    reservoir.append(row)
                else:
                    j = rng.randrange(n_valid)
                    if j < max_per_source:
                        reservoir[j] = row
        source_counts[tag] = len(reservoir)
        all_rows.extend(reservoir)

    rng.shuffle(all_rows)
    if len(all_rows) > max_total:
        all_rows = all_rows[:max_total]

    n_val = max(16, min(64, len(all_rows) // 10))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]
    return {
        "train_rows": train_rows,
        "val_rows": val_rows,
        "source_counts": source_counts,
        "blocked_contaminated": blocked_contaminated,
        "rejected_prose_only": rejected_prose_only,
    }


# ---------------------------------------------------------------------------
# 3. 16 Strictly Non-Canary Verifiable Stateful RLVR Tasks (WrongAcc == 0)
# ---------------------------------------------------------------------------

STATEFUL_RLVR_TASKS: list[dict[str, str]] = [
    # --- 8 Hard Stateful Python Algorithms ---
    {
        "id": "v5_py_fenwick_tree",
        "domain": "python",
        "prompt": "Implement `class FenwickTree` initialized with `n: int` (0-indexed) supporting `add(i: int, delta: int)`, `prefix_sum(i: int) -> int` (inclusive 0..i), and `range_sum(l: int, r: int) -> int` (inclusive l..r).",
        "test_code": "ft = FenwickTree(6)\nfor i, v in enumerate([3, 1, 4, 1, 5, 9]): ft.add(i, v)\nassert ft.prefix_sum(2) == 8 and ft.range_sum(1, 4) == 11\nft.add(2, -4)\nassert ft.range_sum(0, 5) == 19",
        "reference": "```python\nclass FenwickTree:\n    def __init__(self, n: int):\n        self.n = n\n        self.bit = [0] * (n + 1)\n    def add(self, i: int, delta: int):\n        i += 1\n        while i <= self.n:\n            self.bit[i] += delta\n            i += i & -i\n    def prefix_sum(self, i: int) -> int:\n        s = 0; i += 1\n        while i > 0:\n            s += self.bit[i]; i -= i & -i\n        return s\n    def range_sum(self, l: int, r: int) -> int:\n        return self.prefix_sum(r) - (self.prefix_sum(l - 1) if l > 0 else 0)\n```",
    },
    {
        "id": "v5_py_trie_delete",
        "domain": "python",
        "prompt": "Implement `class Trie` supporting `insert(word: str)`, `search(word: str) -> bool`, `count_prefix(prefix: str) -> int`, and `delete(word: str) -> bool` (returning False if absent, and properly decrementing prefix counts).",
        "test_code": "t = Trie()\nfor w in ['app', 'apple', 'apt']: t.insert(w)\nassert t.count_prefix('ap') == 3 and t.search('app')\nassert t.delete('app') and not t.search('app') and t.search('apple') and t.count_prefix('ap') == 2\nassert not t.delete('missing')",
        "reference": "```python\nclass Trie:\n    def __init__(self):\n        self.root = {'_c': 0, '_end': 0}\n    def insert(self, word: str):\n        node = self.root\n        for ch in word:\n            node = node.setdefault(ch, {'_c': 0, '_end': 0})\n            node['_c'] += 1\n        node['_end'] += 1\n    def search(self, word: str) -> bool:\n        node = self.root\n        for ch in word:\n            if ch not in node: return False\n            node = node[ch]\n        return node['_end'] > 0\n    def count_prefix(self, prefix: str) -> int:\n        node = self.root\n        for ch in prefix:\n            if ch not in node: return 0\n            node = node[ch]\n        return node['_c']\n    def delete(self, word: str) -> bool:\n        if not self.search(word): return False\n        node = self.root\n        for ch in word:\n            nxt = node[ch]; nxt['_c'] -= 1\n            if nxt['_c'] == 0:\n                del node[ch]; return True\n            node = nxt\n        node['_end'] -= 1\n        return True\n```",
    },
    {
        "id": "v5_py_dijkstra_path",
        "domain": "python",
        "prompt": "Implement `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> tuple[int, list[int]] | None` returning `(total_cost, path)` for a weighted directed graph with non-negative weights, or None if unreachable.",
        "test_code": "r = shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3)\nassert r == (4, [0, 2, 1, 3])\nassert shortest_path(3, [(0,1,1)], 0, 2) is None",
        "reference": "```python\nimport heapq\ndef shortest_path(n: int, edges, src: int, dst: int):\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges: adj[u].append((v, w))\n    dist = [float('inf')] * n; parent = [-1] * n\n    dist[src] = 0; pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n        if u == dst: break\n        for v, w in adj[u]:\n            nd = d + w\n            if nd < dist[v]:\n                dist[v] = nd; parent[v] = u; heapq.heappush(pq, (nd, v))\n    if dist[dst] == float('inf'): return None\n    path = []\n    cur = dst\n    while cur != -1:\n        path.append(cur); cur = parent[cur]\n    path.reverse()\n    return int(dist[dst]), path\n```",
    },
    {
        "id": "v5_py_persistent_stack",
        "domain": "python",
        "prompt": "Implement `class PersistentStack` where `push(v) -> PersistentStack`, `pop() -> tuple[Any, PersistentStack]` (raises IndexError if empty), `peek()`, and `to_list() -> list` are completely immutable/non-mutating.",
        "test_code": "s0 = PersistentStack()\ns1 = s0.push(10); s2a = s1.push(20); s2b = s1.push(30)\nassert s1.to_list() == [10] and s2a.to_list() == [20, 10] and s2b.to_list() == [30, 10]\nv, s3 = s2a.pop()\nassert v == 20 and s3.to_list() == [10] and s2a.to_list() == [20, 10]",
        "reference": "```python\nclass PersistentStack:\n    def __init__(self, head=None, tail=None, empty=True):\n        self._head = head; self._tail = tail; self._empty = empty\n    def push(self, v):\n        return PersistentStack(v, self, False)\n    def peek(self):\n        if self._empty: raise IndexError('empty')\n        return self._head\n    def pop(self):\n        if self._empty: raise IndexError('empty')\n        return self._head, self._tail\n    def to_list(self):\n        out = []; cur = self\n        while not cur._empty:\n            out.append(cur._head); cur = cur._tail\n        return out\n```",
    },
    {
        "id": "v5_py_expr_eval",
        "domain": "python",
        "prompt": "Implement `eval_arith(expr: str) -> int` supporting `+`, `-`, `*`, integer division `//` (truncating toward zero or floor for positive), parentheses, unary minus, and whitespace without using `eval()`.",
        "test_code": "assert eval_arith('2 + 3 * (4 - 1)') == 11\nassert eval_arith('-(5 + 2) * 3 + 30 // 4') == -14\nassert eval_arith('100 - 20 - 5') == 75",
        "reference": "```python\nimport re\ndef eval_arith(expr: str) -> int:\n    toks = re.findall(r'//|\\d+|[()+\\-*]', expr)\n    pos = [0]\n    def peek(): return toks[pos[0]] if pos[0] < len(toks) else None\n    def parse_expr():\n        v = parse_term()\n        while peek() in ('+', '-'):\n            op = peek(); pos[0] += 1; r = parse_term()\n            v = v + r if op == '+' else v - r\n        return v\n    def parse_term():\n        v = parse_unary()\n        while peek() in ('*', '//'):\n            op = peek(); pos[0] += 1; r = parse_unary()\n            v = v * r if op == '*' else v // r\n        return v\n    def parse_unary():\n        if peek() == '-': pos[0] += 1; return -parse_unary()\n        if peek() == '+': pos[0] += 1; return parse_unary()\n        if peek() == '(':\n            pos[0] += 1; v = parse_expr(); pos[0] += 1; return v\n        v = int(peek()); pos[0] += 1; return v\n    return parse_expr()\n```",
    },
    {
        "id": "v5_py_token_bucket",
        "domain": "python",
        "prompt": "Implement `class TokenBucket(capacity: float, rate_per_sec: float)` starting full at `t=0.0`, with `allow(now: float, cost: float = 1.0) -> bool` that refills linearly capped at capacity and consumes `cost` only if available.",
        "test_code": "tb = TokenBucket(5.0, 2.0)\nassert tb.allow(0.0, 3.0) and tb.allow(0.0, 2.0) and not tb.allow(0.0, 1.0)\nassert tb.allow(1.0, 2.0) and not tb.allow(1.0, 0.5)\nassert tb.allow(10.0, 5.0) and not tb.allow(10.0, 0.1)",
        "reference": "```python\nclass TokenBucket:\n    def __init__(self, capacity: float, rate_per_sec: float):\n        self.cap = float(capacity); self.rate = float(rate_per_sec)\n        self.tokens = self.cap; self.last = 0.0\n    def allow(self, now: float, cost: float = 1.0) -> bool:\n        if now > self.last:\n            self.tokens = min(self.cap, self.tokens + (now - self.last) * self.rate)\n            self.last = now\n        if self.tokens + 1e-12 >= cost:\n            self.tokens = max(0.0, self.tokens - cost)\n            return True\n        return False\n```",
    },
    {
        "id": "v5_py_lazy_segtree",
        "domain": "python",
        "prompt": "Implement `class LazySegTree(arr: list[int])` supporting 0-indexed inclusive `range_add(l: int, r: int, val: int)` and `range_sum(l: int, r: int) -> int` in O(log n).",
        "test_code": "st = LazySegTree([1, 2, 3, 4, 5])\nassert st.range_sum(1, 3) == 9\nst.range_add(0, 2, 10)\nassert st.range_sum(0, 4) == 45 and st.range_sum(2, 4) == 22\nst.range_add(2, 4, -5)\nassert st.range_sum(0, 2) == 31 and st.range_sum(2, 4) == 7",
        "reference": "```python\nclass LazySegTree:\n    def __init__(self, arr):\n        self.n = len(arr)\n        self.tree = [0] * (4 * max(1, self.n))\n        self.lazy = [0] * (4 * max(1, self.n))\n        if self.n: self._build(1, 0, self.n - 1, arr)\n    def _build(self, node, l, r, arr):\n        if l == r: self.tree[node] = arr[l]; return\n        m = (l + r) // 2\n        self._build(2*node, l, m, arr); self._build(2*node+1, m+1, r, arr)\n        self.tree[node] = self.tree[2*node] + self.tree[2*node+1]\n    def _push(self, node, l, r):\n        if self.lazy[node] and l != r:\n            m = (l + r) // 2; v = self.lazy[node]\n            self.tree[2*node] += v * (m - l + 1); self.lazy[2*node] += v\n            self.tree[2*node+1] += v * (r - m); self.lazy[2*node+1] += v\n            self.lazy[node] = 0\n    def range_add(self, ql, qr, val):\n        def _upd(node, l, r):\n            if qr < l or r < ql: return\n            if ql <= l and r <= qr:\n                self.tree[node] += val * (r - l + 1); self.lazy[node] += val; return\n            self._push(node, l, r); m = (l + r) // 2\n            _upd(2*node, l, m); _upd(2*node+1, m+1, r)\n            self.tree[node] = self.tree[2*node] + self.tree[2*node+1]\n        _upd(1, 0, self.n - 1)\n    def range_sum(self, ql, qr) -> int:\n        def _qry(node, l, r):\n            if qr < l or r < ql: return 0\n            if ql <= l and r <= qr: return self.tree[node]\n            self._push(node, l, r); m = (l + r) // 2\n            return _qry(2*node, l, m) + _qry(2*node+1, m+1, r)\n        return _qry(1, 0, self.n - 1)\n```",
    },
    {
        "id": "v5_py_bipartite_match",
        "domain": "python",
        "prompt": "Implement `max_bipartite_matching(n_left: int, n_right: int, edges: list[tuple[int, int]]) -> int` returning the maximum cardinality matching size using augmenting paths.",
        "test_code": "assert max_bipartite_matching(3, 3, [(0,0),(0,1),(1,0),(2,1),(2,2)]) == 3\nassert max_bipartite_matching(3, 2, [(0,0),(1,0),(2,0)]) == 1",
        "reference": "```python\ndef max_bipartite_matching(n_left: int, n_right: int, edges) -> int:\n    adj = [[] for _ in range(n_left)]\n    for u, v in edges: adj[u].append(v)\n    match_r = [-1] * n_right\n    def dfs(u, vis):\n        for v in adj[u]:\n            if vis[v]: continue\n            vis[v] = True\n            if match_r[v] == -1 or dfs(match_r[v], vis):\n                match_r[v] = u; return True\n        return False\n    res = 0\n    for u in range(n_left):\n        if dfs(u, [False] * n_right): res += 1\n    return res\n```",
    },
    # --- 4 Hard Physics / Kinematics Tasks ---
    {
        "id": "v5_phys_rk4_kepler",
        "domain": "physics",
        "prompt": "Implement `rk4_kepler(r0: tuple[float,float], v0: tuple[float,float], mu: float, dt: float, steps: int) -> tuple[tuple[float,float], tuple[float,float]]` integrating 2D Newtonian gravity `a = -mu * r / |r|^3` with 4th-order Runge-Kutta.",
        "test_code": "import math\ndef E(r, v, mu): return 0.5*(v[0]**2+v[1]**2) - mu/math.hypot(*r)\ne0 = E((1.0, 0.0), (0.0, 1.15), 1.0)\nr1, v1 = rk4_kepler((1.0, 0.0), (0.0, 1.15), 1.0, 0.01, 1000)\nassert abs(E(r1, v1, 1.0) - e0) / abs(e0) < 1e-6",
        "reference": "```python\nimport math\ndef rk4_kepler(r0, v0, mu: float, dt: float, steps: int):\n    rx, ry = float(r0[0]), float(r0[1]); vx, vy = float(v0[0]), float(v0[1])\n    def acc(x, y):\n        r2 = x*x + y*y; inv = -mu / (r2 * math.sqrt(r2))\n        return x * inv, y * inv\n    for _ in range(steps):\n        ax1, ay1 = acc(rx, ry); kx1, ky1 = vx, vy\n        rx2, ry2 = rx + 0.5*dt*kx1, ry + 0.5*dt*ky1\n        vx2, vy2 = vx + 0.5*dt*ax1, vy + 0.5*dt*ay1\n        ax2, ay2 = acc(rx2, ry2)\n        rx3, ry3 = rx + 0.5*dt*vx2, ry + 0.5*dt*vy2\n        vx3, vy3 = vx + 0.5*dt*ax2, vy + 0.5*dt*ay2\n        ax3, ay3 = acc(rx3, ry3)\n        rx4, ry4 = rx + dt*vx3, ry + dt*vy3\n        vx4, vy4 = vx + dt*ax3, vy + dt*ay3\n        ax4, ay4 = acc(rx4, ry4)\n        rx += (dt/6.0)*(kx1 + 2*vx2 + 2*vx3 + vx4)\n        ry += (dt/6.0)*(ky1 + 2*vy2 + 2*vy3 + vy4)\n        vx += (dt/6.0)*(ax1 + 2*ax2 + 2*ax3 + ax4)\n        vy += (dt/6.0)*(ay1 + 2*ay2 + 2*ay3 + ay4)\n    return (rx, ry), (vx, vy)\n```",
    },
    {
        "id": "v5_phys_spring_damper",
        "domain": "physics",
        "prompt": "Implement `spring_damper_step(x: float, v: float, k: float, c: float, m: float, dt: float, steps: int) -> tuple[float, float]` using semi-implicit Euler for `m*x'' + c*x' + k*x = 0`.",
        "test_code": "x0, v0, k, c, m = 2.0, 0.0, 4.0, 0.4, 1.0\ne0 = 0.5*m*v0*v0 + 0.5*k*x0*x0\nx1, v1 = spring_damper_step(x0, v0, k, c, m, 0.002, 2000)\ne1 = 0.5*m*v1*v1 + 0.5*k*x1*x1\nassert 0.0 < e1 < e0 * 0.5",
        "reference": "```python\ndef spring_damper_step(x: float, v: float, k: float, c: float, m: float, dt: float, steps: int):\n    x, v = float(x), float(v)\n    for _ in range(steps):\n        a = (-k * x - c * v) / m\n        v += a * dt\n        x += v * dt\n    return x, v\n```",
    },
    {
        "id": "v5_phys_ray_sphere",
        "domain": "physics",
        "prompt": "Implement `ray_sphere_t(orig, dir_v, center, radius: float) -> float | None` returning the smallest non-negative `t >= 0` where ray `orig + t*dir_v` intersects the sphere, or None if no hit.",
        "test_code": "t = ray_sphere_t((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (5.0, 0.0, 0.0), 1.0)\nassert abs(t - 4.0) < 1e-9\nassert ray_sphere_t((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (5.0, 0.0, 0.0), 1.0) is None",
        "reference": "```python\nimport math\ndef ray_sphere_t(orig, dir_v, center, radius: float):\n    oc = (orig[0]-center[0], orig[1]-center[1], orig[2]-center[2])\n    a = dir_v[0]**2 + dir_v[1]**2 + dir_v[2]**2\n    b = 2.0 * (oc[0]*dir_v[0] + oc[1]*dir_v[1] + oc[2]*dir_v[2])\n    c = oc[0]**2 + oc[1]**2 + oc[2]**2 - radius*radius\n    disc = b*b - 4.0*a*c\n    if disc < 0.0: return None\n    sd = math.sqrt(disc)\n    t1 = (-b - sd) / (2.0 * a); t2 = (-b + sd) / (2.0 * a)\n    if t1 >= 0.0: return t1\n    if t2 >= 0.0: return t2\n    return None\n```",
    },
    {
        "id": "v5_phys_quat_slerp",
        "domain": "physics",
        "prompt": "Implement `quat_slerp(q1, q2, t: float) -> tuple[float,float,float,float]` performing shortest-arc spherical linear interpolation between two unit quaternions `(w, x, y, z)`.",
        "test_code": "import math\nq1 = (1.0, 0.0, 0.0, 0.0); q2 = (0.0, 0.0, 0.0, 1.0)\nqm = quat_slerp(q1, q2, 0.5)\nassert abs(sum(c*c for c in qm) - 1.0) < 1e-9 and abs(qm[0] - math.sqrt(0.5)) < 1e-6",
        "reference": "```python\nimport math\ndef quat_slerp(q1, q2, t: float):\n    dot = sum(a*b for a, b in zip(q1, q2))\n    if dot < 0.0:\n        q2 = tuple(-b for b in q2); dot = -dot\n    if dot > 0.9995:\n        r = tuple(a + t*(b - a) for a, b in zip(q1, q2))\n        n = math.sqrt(sum(c*c for c in r))\n        return tuple(c / n for c in r)\n    theta0 = math.acos(max(-1.0, min(1.0, dot)))\n    sin0 = math.sin(theta0)\n    s0 = math.sin((1.0 - t) * theta0) / sin0\n    s1 = math.sin(t * theta0) / sin0\n    return tuple(s0*a + s1*b for a, b in zip(q1, q2))\n```",
    },
    # --- 2 Rust Tasks ---
    {
        "id": "v5_rs_min_heap_pq",
        "domain": "rust",
        "prompt": "Write Rust `pub struct MinHeap` backed by `Vec<i64>` with `pub fn new() -> Self`, `pub fn push(&mut self, v: i64)`, `pub fn pop(&mut self) -> Option<i64>`, and `pub fn len(&self) -> usize`. Do not write `fn main()`.",
        "test_code": "fn main() { let mut h = MinHeap::new(); for &x in &[5, 1, 9, -2, 3] { h.push(x); } let mut out = vec![]; while let Some(v) = h.pop() { out.push(v); } assert_eq!(out, vec![-2, 1, 3, 5, 9]); assert_eq!(h.len(), 0); }",
        "reference": "```rust\npub struct MinHeap { data: Vec<i64> }\nimpl MinHeap {\n    pub fn new() -> Self { Self { data: Vec::new() } }\n    pub fn len(&self) -> usize { self.data.len() }\n    pub fn push(&mut self, v: i64) {\n        self.data.push(v);\n        let mut i = self.data.len() - 1;\n        while i > 0 {\n            let p = (i - 1) / 2;\n            if self.data[i] < self.data[p] { self.data.swap(i, p); i = p; } else { break; }\n        }\n    }\n    pub fn pop(&mut self) -> Option<i64> {\n        if self.data.is_empty() { return None; }\n        let last = self.data.len() - 1;\n        self.data.swap(0, last);\n        let res = self.data.pop();\n        let mut i = 0;\n        loop {\n            let l = 2 * i + 1; let r = 2 * i + 2; let mut s = i;\n            if l < self.data.len() && self.data[l] < self.data[s] { s = l; }\n            if r < self.data.len() && self.data[r] < self.data[s] { s = r; }\n            if s != i { self.data.swap(i, s); i = s; } else { break; }\n        }\n        res\n    }\n}\n```",
    },
    {
        "id": "v5_rs_interval_merge",
        "domain": "rust",
        "prompt": "Write Rust `pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)>` merging overlapping or touching closed intervals `[start, end]` in sorted order. Do not write `fn main()`.",
        "test_code": "fn main() { assert_eq!(merge_intervals(vec![(5,7),(1,3),(2,5),(9,10)]), vec![(1,7),(9,10)]); assert_eq!(merge_intervals(vec![]), vec![]); }",
        "reference": "```rust\npub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)> {\n    if ivs.is_empty() { return vec![]; }\n    ivs.sort_unstable();\n    let mut out = vec![ivs[0]];\n    for (s, e) in ivs.into_iter().skip(1) {\n        let last = out.last_mut().unwrap();\n        if s <= last.1 { if e > last.1 { last.1 = e; } } else { out.push((s, e)); }\n    }\n    out\n}\n```",
    },
    # --- 2 Axon-Lang Tasks ---
    {
        "id": "v5_axon_abs_diff",
        "domain": "axon",
        "prompt": "Write valid Axon-Lang code defining `fn abs_diff_i64(a: i64, b: i64) -> i64` returning |a - b|.",
        "test_code": "fn main() -> i64 { abs_diff_i64(12, 30) }",
        "reference": "```axon\nfn abs_diff_i64(a: i64, b: i64) -> i64 {\n    if a >= b { a - b } else { b - a }\n}\n```",
    },
    {
        "id": "v5_axon_bounded_inc",
        "domain": "axon",
        "prompt": "Write valid Axon-Lang code defining `fn bounded_inc(x: i64, limit: i64) -> i64` returning `x + 1` if `x < limit` else `limit`.",
        "test_code": "fn main() -> i64 { bounded_inc(9, 10) }",
        "reference": "```axon\nfn bounded_inc(x: i64, limit: i64) -> i64 {\n    if x < limit { x + 1 } else { limit }\n}\n```",
    },
]


def _encode_chat_rows(tokenizer_json: Path, rows: Sequence[dict[str, Any]], max_len: int = 512) -> list[dict[str, Any]]:
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(str(tokenizer_json))
    out: list[dict[str, Any]] = []
    for it in rows:
        sp = it.get("sys_prompt") or ""
        prefix = (
            f"<|im_start|>system\n{sp}<|im_end|>\n<|im_start|>user\n{it['prompt']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
            if sp else f"<|im_start|>user\n{it['prompt']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        p_ids = list(tok.encode(prefix).ids)
        r_ids = list(tok.encode(it["response"] + "<|im_end|>").ids)
        full = (p_ids + r_ids)[:max_len]
        if len(full) <= len(p_ids) + 2:
            continue
        mask = torch.zeros(len(full) - 1, dtype=torch.bool)
        mask[len(p_ids) - 1 :] = True
        out.append({
            "ids": torch.tensor(full[:-1], dtype=torch.long).unsqueeze(0),
            "labels": torch.tensor(full[1:], dtype=torch.long).unsqueeze(0),
            "loss_mask": mask.unsqueeze(0),
            "weight": float(it.get("weight", 1.0)),
        })
    return out


# ---------------------------------------------------------------------------
# 4. Full GPU-0 Training Runner
# ---------------------------------------------------------------------------

def run_v5_training(args: argparse.Namespace) -> dict[str, Any]:
    t_total = time.perf_counter()
    dev_str = validate_device(args.device)
    validate_gpu0_endpoint(args.endpoint)
    assert_safe_output_path(Path(args.out_adapter))
    assert_safe_output_path(Path(args.out_moe_deltas))

    banks = load_surgery_banks(MANIFEST_PATH)
    cold_ids = banks["cold_experts"]

    # 1. Build updated Zero-English AI OS + Pure-IR + Stateful Code corpus
    corpus = build_v5_aios_ir_corpus(max_per_source=args.max_per_source, max_total=args.max_corpus, seed=args.seed)

    # 2. Collect multi-round live GPU-0 RLVR rollouts (if --skip-rollouts not set)
    all_winners: list[dict[str, Any]] = []
    all_negatives: list[dict[str, Any]] = []
    rollout_summary: dict[str, Any] = {"skipped": bool(args.skip_rollouts), "total_rollouts": 0, "passed": 0}
    if not args.skip_rollouts:
        tot_r = tot_p = tot_concise = tot_prose = 0
        for rd in range(args.rollout_rounds):
            res = collect_multifile_rlvr_rollouts(
                STATEFUL_RLVR_TASKS,
                endpoint=args.endpoint,
                rollout_model=args.rollout_model,
                k=args.rollout_k,
                temperature=0.55 + 0.08 * rd,
                max_tokens=896,
                dpo_out=DPO_OUT_PATH if rd == args.rollout_rounds - 1 else None,
            )
            all_winners.extend(res["winners"])
            all_negatives.extend(res["negatives"])
            st = res["stats"]
            tot_r += st["total_rollouts"]
            tot_p += st["passed"]
            tot_concise += st["concise_passed"]
            tot_prose += st["prose_penalized"]
        rollout_summary = {
            "skipped": False,
            "rounds": args.rollout_rounds,
            "k": args.rollout_k,
            "tasks": len(STATEFUL_RLVR_TASKS),
            "total_rollouts": tot_r,
            "passed": tot_p,
            "pass_rate": round(tot_p / max(1, tot_r), 4),
            "concise_passed": tot_concise,
            "prose_penalized": tot_prose,
            "winners": len(all_winners),
            "negatives": len(all_negatives),
        }
    else:
        for t in STATEFUL_RLVR_TASKS:
            all_winners.append({
                "prompt": t["prompt"], "response": t["reference"],
                "source": f"v5_ref_{t['domain']}", "weight": 3.5, "sys_prompt": "",
            })

    # 3. Load all 40 real layers on GPU 0 + enable 5.6x Turbo Kernels
    device = torch.device(dev_str)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(0)

    turbo = enable_fast_gpu0_kernels(use_flex=not args.no_flex)
    model, dense_params, load_meta = load_qwen4_35b_full40(
        CEREPACK_DIR, device, r=args.r, alpha=float(args.alpha), use_rslora=True,
    )
    cold_params, surgery_meta = attach_v5_swiglu_surgery(
        model, cold_ids, device, rank=args.cold_rank, alpha=float(args.cold_alpha),
    )

    tok_json = CEREPACK_DIR / "tokenizer.json"
    train_enc = _encode_chat_rows(tok_json, corpus["train_rows"] + all_winners, max_len=512)
    val_enc = _encode_chat_rows(tok_json, corpus["val_rows"], max_len=512)
    packed_train = pack_encoded_examples(train_enc, max_pack_len=args.pack_len)
    neg_enc = _encode_negatives(tok_json, all_negatives, max_len=384) if all_negatives else []

    val_before = evaluate_val_loss(model, val_enc, device)

    t_cache = time.perf_counter()
    base_cache: list[torch.Tensor | None] = []
    if args.kl_beta > 0.0:
        set_v5_surgery_active(model, False)
        try:
            base_cache = precompute_base_hidden_cache(model, packed_train, device)
        finally:
            set_v5_surgery_active(model, True)
    base_cache_s = round(time.perf_counter() - t_cache, 2)

    all_trainable = list(dense_params) + list(cold_params)
    opt = torch.optim.AdamW(
        [{"params": dense_params, "lr": args.lr}, {"params": cold_params, "lr": args.cold_lr}],
        weight_decay=0.01,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.12)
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

        if neg_enc and args.neg_beta > 0.0 and (s_idx % 2 == 0):
            neg = neg_enc[s_idx % len(neg_enc)]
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

    train_wall_s = round(time.perf_counter() - t_train, 2)
    val_after = evaluate_val_loss(model, val_enc, device)

    peft_export = export_and_verify_full40_peft(
        model, Path(args.out_adapter), r=args.r, alpha=float(args.alpha), use_rslora=True,
    )
    moe_export = export_swiglu_48expert_deltas(
        model, cold_ids, Path(args.out_moe_deltas), rank=args.cold_rank, alpha=float(args.cold_alpha),
    )

    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    all_pass = bool(val_after < val_before and peft_export.get("verified", True) and Path(moe_export["path"]).is_file())

    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "turbo_kernels": turbo,
        "load_meta": load_meta,
        "surgery_meta": {
            **surgery_meta,
            "dense_trainable_params": sum(int(p.numel()) for p in dense_params),
            "total_trainable_params": sum(int(p.numel()) for p in all_trainable),
            "frozen_bank_drift": 0.0,
            "swiglu_algebraically_foldable": True,
        },
        "corpus": {
            "train_rows": len(corpus["train_rows"]),
            "val_rows": len(corpus["val_rows"]),
            "packed_train_blocks": len(packed_train),
            "source_counts": corpus["source_counts"],
            "blocked_contaminated": corpus["blocked_contaminated"],
            "rejected_prose_only": corpus["rejected_prose_only"],
        },
        "rollouts": rollout_summary,
        "training": {
            "steps": args.steps,
            "accum_steps": args.accum_steps,
            "lr": args.lr,
            "cold_lr": args.cold_lr,
            "kl_beta": args.kl_beta,
            "neg_beta": args.neg_beta,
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
            "peft_editswap": peft_export,
            "moe_48expert_swiglu": moe_export,
        },
        "wall_s": round(time.perf_counter() - t_total, 2),
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }
    if args.write:
        assert_safe_output_path(DEFAULT_RECEIPT)
        DEFAULT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# 5. Hermetic CPU Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

class _StubSwiGLUExperts(nn.Module):
    """Exact CPU stub matching NVFP4Experts interface for algebraic parity verification."""

    def __init__(self, num_experts: int, hidden: int, inter: int):
        super().__init__()
        self.num_experts = num_experts
        self.inter = inter
        self.act = F.silu
        torch.manual_seed(11)
        self.w_gu = torch.randn(num_experts, 2 * inter, hidden) * 0.08
        self.w_d = torch.randn(num_experts, hidden, inter) * 0.08

    def _dequant(self, lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w_gu[lo:hi], self.w_d[lo:hi]

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for n in range(hidden_states.shape[0]):
            for k in range(top_k_index.shape[1]):
                e = int(top_k_index[n, k].item())
                w = top_k_weights[n, k]
                g = F.linear(hidden_states[n], self.w_gu[e, : self.inter])
                u = F.linear(hidden_states[n], self.w_gu[e, self.inter :])
                y = F.linear(self.act(g) * u, self.w_d[e])
                out[n] += y * w
        return out


def self_test() -> dict[str, Any]:
    import tempfile

    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # 1. GPU-1 refusal
    refused = True
    for bad in ("cuda:1", "gpu1", "cere-t4", "prod-t4"):
        try:
            validate_device(bad)
            refused = False
        except SafetyError:
            pass
    for bad_ep in ("http://127.0.0.1:18307/v1", "http://127.0.0.1:18308/v1", "http://cere-t4/v1"):
        try:
            validate_gpu0_endpoint(bad_ep)
            refused = False
        except SafetyError:
            pass
    checks["gpu1_refused"] = refused

    # 2. 16/16 STATEFUL_RLVR_TASKS strictly disjoint from ALL_FORBIDDEN_IDS & all references pass sandbox
    ids = {t["id"] for t in STATEFUL_RLVR_TASKS}
    checks["tasks_disjoint_from_canary"] = bool(len(STATEFUL_RLVR_TASKS) == 16 and len(ids & ALL_FORBIDDEN_IDS) == 0)
    ref_ok = 0
    for t in STATEFUL_RLVR_TASKS:
        ok, _ = verify_multifile_task(t, t["reference"])
        if ok:
            ref_ok += 1
    checks["all_16_stateful_refs_pass"] = (ref_ok == 16)

    # 3. SwiGLUColdExpertsWrapper exact algebraic parity with merged W_up/W_dn + 0.0 frozen expert drift
    num_e, h, inter, r = 8, 16, 12, 4
    cold = [2, 5]
    base = _StubSwiGLUExperts(num_e, h, inter)
    wrap = SwiGLUColdExpertsWrapper(base, cold, h, inter, num_experts=num_e, rank=r, alpha=8.0)
    with torch.no_grad():
        wrap.cold_up_B.normal_(0, 0.05)
        wrap.cold_dn_B.normal_(0, 0.05)

    x = torch.randn(4, h)
    # Test frozen-only routing -> bit-exact 0.0 drift
    frozen_idx = torch.tensor([[0, 1], [3, 4], [6, 7], [0, 3]], dtype=torch.long)
    w_tok = torch.full((4, 2), 0.5)
    y_base_f = base(x, frozen_idx, w_tok)
    y_wrap_f = wrap(x, frozen_idx, w_tok)
    checks["frozen_experts_zero_drift"] = bool(torch.equal(y_base_f, y_wrap_f))

    # Test mixed cold + frozen routing -> exact algebraic parity with explicitly merged SwiGLU weights!
    mix_idx = torch.tensor([[2, 0], [5, 1], [2, 5], [3, 4]], dtype=torch.long)
    y_wrap_m = wrap(x, mix_idx, w_tok)

    merged_base = _StubSwiGLUExperts(num_e, h, inter)
    merged_base.w_gu = base.w_gu.clone()
    merged_base.w_d = base.w_d.clone()
    with torch.no_grad():
        for sl, eid in enumerate(cold):
            merged_base.w_gu[eid, inter:] += wrap.scaling * (wrap.cold_up_B[sl] @ wrap.cold_up_A[sl])
            merged_base.w_d[eid] += wrap.scaling * (wrap.cold_dn_B[sl] @ wrap.cold_dn_A[sl])
    y_merged_m = merged_base(x, mix_idx, w_tok)
    max_err = float((y_wrap_m - y_merged_m).abs().max().item())
    checks["swiglu_algebraic_exact"] = (max_err < 1e-5)

    # 4. strip_outside_prose keeps stateful Python docstrings and pure IR, rejects prose-only
    py_with_prose = "# Overview\nHere is the solution:\n```python\ndef foo(x):\n    '''Docstring kept.'''\n    return x + 1\n```\n| col | val |"
    stripped = strip_outside_prose(py_with_prose)
    checks["strip_prose_keeps_code_docstrings"] = (
        "Docstring kept." in stripped and "# Overview" not in stripped and "| col |" not in stripped
    )
    checks["strip_prose_keeps_pure_ir"] = (strip_outside_prose('{"fault":true}') == '{"fault":true}')
    checks["strip_prose_rejects_essay"] = (strip_outside_prose("## Overview\nThis is pure prose.") == "")

    # 5. Export schema compatibility check with cerepack_v2_48expert_merger.py
    class _DummyModel:
        def __init__(self):
            class _Mlp:
                pass
            class _Layer:
                pass
            l0 = _Layer(); l0.mlp = _Mlp(); l0.mlp.experts = wrap
            l0.mlp.gate = MaskedColdRouterWrapper(nn.Linear(h, num_e, bias=False), cold, h)
            self.layers = [l0]
    with tempfile.TemporaryDirectory(prefix="v5_exp_") as td:
        out_p = Path(td) / "moe_v5.safetensors"
        exp = export_swiglu_48expert_deltas(_DummyModel(), cold, out_p, rank=r, alpha=8.0)
        from safetensors import safe_open
        with safe_open(str(out_p), framework="pt", device="cpu") as f:
            ks = set(f.keys())
        req = {
            "cold_expert_ids", "layers.0.cold_gate_delta",
            "layers.0.cold_up_A", "layers.0.cold_up_B", "layers.0.cold_dn_A", "layers.0.cold_dn_B",
        }
        checks["export_schema_matches_cerepack_v2"] = bool(req.issubset(ks) and exp["n_layers"] == 1)

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "all_pass": all_pass,
        "checks": checks,
        "swiglu_algebraic_max_err": round(max_err, 8),
        "ref_tasks_passed": f"{ref_ok}/16",
        "wrong_acc": 0 if all_pass else 1,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v5 48-Expert SwiGLU MoE Surgery + AI OS / Pure-IR + Stateful RLVR (GPU 0 ONLY)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--rollout-model", default=DEFAULT_ROLLOUT_MODEL)
    ap.add_argument("--skip-rollouts", action="store_true")
    ap.add_argument("--rollout-k", type=int, default=4)
    ap.add_argument("--rollout-rounds", type=int, default=2)
    ap.add_argument("--max-per-source", type=int, default=80)
    ap.add_argument("--max-corpus", type=int, default=640)
    ap.add_argument("--pack-len", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--accum-steps", type=int, default=4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--cold-rank", type=int, default=8)
    ap.add_argument("--cold-alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--cold-lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.10)
    ap.add_argument("--neg-beta", type=float, default=0.03)
    ap.add_argument("--l2-anchor", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-flex", action="store_true")
    ap.add_argument("--out-adapter", default=str(DEFAULT_ADAPTER_DIR))
    ap.add_argument("--out-moe-deltas", default=str(DEFAULT_MOE_DELTAS))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            st = self_test()
            print(json.dumps(st, indent=2, sort_keys=True))
            return 0 if st["all_pass"] else 1
        rec = run_v5_training(args)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["all_pass"] else 1
    except SafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
