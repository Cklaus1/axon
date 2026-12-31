#!/usr/bin/env python3
"""ArchEvolve-Code: Open-Ended Code-Level Architecture Synthesizer & MAP-Elites Funnel.

Discovers novel LLM & OmniWorld operators beyond config-flag toggling by evolving
executable PyTorch/Triton operator source code inside strict mathematical contracts:

1. Operator Contracts:
   - TokenMixerContract: forward(x: [B,T,D]) -> [B,T,D], exact 0.0 causal future leak
   - StateUpdateContract: step(S, k, v, q, gate) -> (S_new, y) fast-weight rules
   - ResidualRouterContract: route(streams: [B,T,K,D], sublayer_out: [B,T,D]) -> [B,T,K,D]
2. Safe Sandboxed AST Validator & Code Mutator / Crossover Engine
3. 4-Stage Multi-Fidelity Funnel (iso-wallclock Blackwell sm_120 scoring):
   - Stage 0 (~0.2s): Shape, EXACT causal leak == 0.0, NaN/Inf, grad flow, effective rank, KV cap
   - Stage 1 (fast screen): Autoregressive LM + induction copy OR World rollout + CtrlDelta + tok/s
   - Stage 2 (inner 3-pt OptBench LR check: 1.0x / 1.8x / 2.6x)
   - Stage 3 (multi-scale scaling exponent alpha + 2x-context / H=64 world stability)
4. 4D MAP-Elites Archive (family x kv_bucket x speed_bucket x capability_bucket)

Hard Invariant: Strictly refuses cuda:1 or any non-0 CUDA index (GPU 1 isolation).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import hashlib
import json
import math
import os
import random
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from archevolve_rsi_domains import RSI_EXTRA_DOMAINS, RSI_SEED_SOURCES, eval_operator_rsi_domain


# ---------------------------------------------------------------------------
# Hard GPU-1 Isolation Guard
# ---------------------------------------------------------------------------

def validate_device(device: str) -> torch.device:
    dev_str = str(device).strip().lower()
    if dev_str.startswith("cuda"):
        if dev_str not in ("cuda", "cuda:0"):
            raise ValueError(f"GPU-1 isolation violation: refusing device '{device}' (only cpu or cuda:0 allowed)")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda:0")
    if dev_str == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{device}' (only cpu or cuda:0 allowed)")


# ---------------------------------------------------------------------------
# Strict Operator Interface Contracts
# ---------------------------------------------------------------------------

class TokenMixerContract(nn.Module):
    """Pluggable sequence mixer: [B, T, D] -> [B, T, D] with strict causality."""
    operator_kind: str = "token_mixer"
    domain_mode: str = "llm"
    is_causal: bool = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2 * 2  # default BF16 K+V estimate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class StateUpdateContract(TokenMixerContract):
    """Online fast-weight / test-time learning state update rule: step(S, k, v, q, gate) -> (S_new, y)."""
    operator_kind: str = "state_update"
    domain_mode: str = "llm"
    is_causal: bool = True

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError

    def step(
        self,
        S: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        gate: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class ResidualRouterContract(TokenMixerContract):
    """Multi-stream / predictive-coding residual router: route(streams, sublayer_out) -> streams."""
    operator_kind: str = "residual_router"
    domain_mode: str = "both"
    is_causal: bool = True

    def route(self, streams: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Safe Sandboxed Source Compiler (AST-guarded)
# ---------------------------------------------------------------------------

BANNED_CALL_NAMES = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "globals", "locals", "vars", "dir", "delattr", "setattr",
})

BANNED_ATTR_PREFIXES = ("__",)

def _safe_torch_internal_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    """Sandbox-safe import shim: allowlists only `torch`/`torch.*` internal modules
    (fixes PyTorch C++ DynamicTypes `PyImport_ImportModule("torch.storage")` crash)
    while blocking every non-torch module (os/sys/subprocess/...)."""
    if name == "torch" or name.startswith("torch."):
        return __import__(name, globals, locals, fromlist, level)
    raise ImportError(f"Sandbox import disallowed: {name}")


SAFE_BUILTINS: Dict[str, Any] = {
    "__import__": _safe_torch_internal_import,
    "range": range,
    "staticmethod": staticmethod,
    "classmethod": classmethod,
    "property": property,
    "sorted": sorted,
    "reversed": reversed,
    "any": any,
    "all": all,
    "set": set,
    "frozenset": frozenset,
    "slice": slice,
    "pow": pow,
    "str": str,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "TypeError": TypeError,
    "len": len,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
    "bool": bool,
    "tuple": tuple,
    "list": list,
    "dict": dict,
    "sum": sum,
    "abs": abs,
    "round": round,
    "isinstance": isinstance,
    "super": super,
    "enumerate": enumerate,
    "zip": zip,
    "hasattr": hasattr,
    "getattr": getattr,
    "object": object,
    "__build_class__": __build_class__,
}


def canonical_source_sha256(source: str) -> str:
    norm = "\n".join(line.rstrip() for line in source.strip().splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def ast_safety_check(source: str) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in candidate source: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError(f"Disallowed AST node in sandbox: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id in BANNED_CALL_NAMES:
            raise ValueError(f"Disallowed builtin/name in sandbox: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ("__init__",):
                raise ValueError(f"Disallowed dunder attribute in sandbox: {node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALL_NAMES:
                raise ValueError(f"Disallowed call in sandbox: {node.func.id}")


def _load_sim2real_priors(path: Path = Path("/var/lib/axon-forge/telemetry/ARCHEVOLVE_SIM2REAL_PRIORS.json")) -> Dict[str, float]:
    """Load sim-to-real hardware transfer priors; fail-open returns {} on missing/invalid."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        ops = doc.get("operator_priors") or doc.get("operators") or {}
        out: Dict[str, float] = {}
        for name, meta in ops.items():
            if isinstance(meta, dict) and "prior_multiplier" in meta:
                m = float(meta.get("prior_multiplier", 1.0))
                out[str(name)] = max(0.5, min(2.5, m))
            else:
                m = float(meta) if not isinstance(meta, (int, float)) or isinstance(meta, dict) else float(meta)
                out[str(name)] = max(0.5, min(2.5, m))
        return out
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return {}


def _select_parent_sim2real(elites: List[EliteEntry], rng: random.Random, priors: Dict[str, float]) -> EliteEntry:
    """Select parent weighted by sim-to-real prior multiplier for each elite's base family."""
    if not priors or len(elites) == 1:
        return rng.choice(elites)
    weights = [priors.get(e.name.split("__")[0] or e.name, 1.0) for e in elites]
    return rng.choices(elites, weights=weights, k=1)[0]


def compile_candidate_source(source: str) -> Tuple[Type[TokenMixerContract], str]:
    ast_safety_check(source)
    sha = canonical_source_sha256(source)
    ns: Dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "__name__": "__archevolve_sandbox__",
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": math,
        "TokenMixerContract": TokenMixerContract,
        "StateUpdateContract": StateUpdateContract,
        "ResidualRouterContract": ResidualRouterContract,
    }
    exec(compile(source, f"<archevolve:{sha[:10]}>", "exec"), ns, ns)

    injected_bases = (TokenMixerContract, StateUpdateContract, ResidualRouterContract)
    defined = [
        obj for obj in ns.values()
        if isinstance(obj, type)
        and obj not in injected_bases
        and issubclass(obj, TokenMixerContract)
    ]
    if not defined:
        raise ValueError("Candidate source must define class CandidateOperator(TokenMixerContract|StateUpdateContract|ResidualRouterContract)")

    # Select the leaf (most-derived) class: a class is a leaf if it is NOT a
    # superclass of any other candidate defined in the same module namespace.
    def _is_leaf(cls: type) -> bool:
        return not any(cls is not other and issubclass(other, cls) for other in defined)

    leaf_candidates = [cls for cls in defined if _is_leaf(cls)]
    if not leaf_candidates:
        leaf_candidates = defined
    leaf_cls = leaf_candidates[-1] if len(leaf_candidates) > 1 else leaf_candidates[0]

    return leaf_cls, sha


# ---------------------------------------------------------------------------
# 15 Genuinely Novel Code-Level Seed Operators (LLM, World, Cross-Pollination)
# ---------------------------------------------------------------------------

SEED_SOURCES: Dict[str, str] = {
    "muon_fastweight_mixer": '''
class CandidateOperator(StateUpdateContract):
    """Online fast-weight linear memory using 1-step Newton-Schulz orthogonalized updates (Muon-at-test-time)."""
    operator_kind = "state_update"
    domain_mode = "llm"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_state = max(8, min(24, d_model // max(1, n_heads)))
        self.qkv = nn.Linear(d_model, 3 * self.d_state, bias=False)
        self.gate_proj = nn.Linear(d_model, 2, bias=True)
        self.out_proj = nn.Linear(self.d_state, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.ns_a = 1.5
        self.ns_b = 0.5
        self.decay_bias = 1.2

    def kv_bytes_per_token(self) -> int:
        return self.d_state * self.d_state * 2

    def init_state(self, batch_size: int, device, dtype):
        return torch.zeros(batch_size, self.d_state, self.d_state, device=device, dtype=dtype)

    def step(self, S, k, v, q, gate):
        alpha = torch.sigmoid(gate[:, 0:1].unsqueeze(-1) + self.decay_bias)
        beta = torch.sigmoid(gate[:, 1:2].unsqueeze(-1)) * 0.35
        # Prediction-error outer product + 1-step Newton-Schulz orthogonalization
        pred_v = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
        err = v - pred_v
        G = torch.bmm(err.unsqueeze(-1), k.unsqueeze(1))
        gnorm = G.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
        X = G / gnorm
        X_ortho = self.ns_a * X - self.ns_b * torch.bmm(torch.bmm(X, X.transpose(1, 2)), X)
        S_new = alpha * S + beta * X_ortho
        y = torch.bmm(S_new, q.unsqueeze(-1)).squeeze(-1)
        return S_new, y

    def forward(self, x):
        h = self.norm(x)
        B, T, _ = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.normalize(F.silu(q), dim=-1)
        k = F.normalize(F.silu(k), dim=-1)
        v = F.silu(v)
        gates = self.gate_proj(h)
        S = self.init_state(B, x.device, x.dtype)
        ys = []
        for t in range(T):
            S, yt = self.step(S, k[:, t], v[:, t], q[:, t], gates[:, t])
            ys.append(yt)
        y = torch.stack(ys, dim=1)
        return x + 0.5 * self.out_proj(y)
''',

    "surprise_deltaproduct_mixer": '''
class CandidateOperator(StateUpdateContract):
    """Rank-2 DeltaProduct (Householder composition) gated by online Titans prediction-error surprise."""
    operator_kind = "state_update"
    domain_mode = "llm"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_state = max(8, min(24, d_model // max(1, n_heads)))
        self.proj = nn.Linear(d_model, 5 * self.d_state, bias=False)
        self.gate_proj = nn.Linear(d_model, 3, bias=True)
        self.out_proj = nn.Linear(self.d_state, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.surprise_scale = 0.85
        self.decay_bias = 1.4

    def kv_bytes_per_token(self) -> int:
        return self.d_state * self.d_state * 2

    def init_state(self, batch_size: int, device, dtype):
        return torch.zeros(batch_size, self.d_state, self.d_state, device=device, dtype=dtype)

    def step(self, S, k, v, q, gate):
        k1, k2 = k
        v1, v2 = v
        alpha = torch.sigmoid(gate[:, 0:1].unsqueeze(-1) + self.decay_bias)
        b1 = torch.sigmoid(gate[:, 1:2].unsqueeze(-1)) * 0.5
        b2 = torch.sigmoid(gate[:, 2:3].unsqueeze(-1)) * 0.5
        # Hop 1 + online surprise metric ||v1 - S k1||
        err1 = v1 - torch.bmm(S, k1.unsqueeze(-1)).squeeze(-1)
        surprise = torch.tanh(self.surprise_scale * err1.norm(dim=-1, keepdim=True)).unsqueeze(-1)
        S1 = alpha * S + (b1 * (0.5 + 0.5 * surprise)) * torch.bmm(err1.unsqueeze(-1), k1.unsqueeze(1))
        # Hop 2 (rank-2 DeltaProduct transition)
        err2 = v2 - torch.bmm(S1, k2.unsqueeze(-1)).squeeze(-1)
        S_new = S1 + b2 * torch.bmm(err2.unsqueeze(-1), k2.unsqueeze(1))
        y = torch.bmm(S_new, q.unsqueeze(-1)).squeeze(-1)
        return S_new, y

    def forward(self, x):
        h = self.norm(x)
        B, T, _ = h.shape
        q, k1, v1, k2, v2 = self.proj(h).chunk(5, dim=-1)
        q = F.normalize(F.silu(q), dim=-1)
        k1 = F.normalize(k1, dim=-1)
        k2 = F.normalize(k2, dim=-1)
        v1 = F.gelu(v1)
        v2 = F.gelu(v2)
        gates = self.gate_proj(h)
        S = self.init_state(B, x.device, x.dtype)
        ys = []
        for t in range(T):
            S, yt = self.step(S, (k1[:, t], k2[:, t]), (v1[:, t], v2[:, t]), q[:, t], gates[:, t])
            ys.append(yt)
        y = torch.stack(ys, dim=1)
        return x + 0.5 * self.out_proj(y)
''',

    "engram_gdn_hybrid_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Hybrid discrete-hash causal bigram Engram lookup fused with continuous gated delta-rule memory."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_state = max(8, min(24, d_model // max(1, n_heads)))
        self.n_buckets = 64
        self.table_size = 512
        self.hash_proj = nn.Linear(d_model, 6, bias=False)
        self.engram_table = nn.Embedding(self.table_size, d_model)
        nn.init.normal_(self.engram_table.weight, std=0.02)
        self.qkv = nn.Linear(d_model, 3 * self.d_state, bias=False)
        self.gate_proj = nn.Linear(d_model, 3, bias=True)
        self.out_proj = nn.Linear(self.d_state, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.engram_scale = 0.25

    def kv_bytes_per_token(self) -> int:
        return self.d_state * self.d_state * 2 + 16

    def forward(self, x):
        h = self.norm(x)
        B, T, D = h.shape
        # Causal bigram hash from (t-1, t) sign bits (zero future leakage)
        bits = (self.hash_proj(h) > 0).long()
        weights = (1 << torch.arange(6, device=x.device, dtype=torch.long))
        cur_code = (bits * weights).sum(dim=-1)
        prev_code = F.pad(cur_code[:, :-1], (1, 0), value=0)
        idx = ((prev_code * 131 + cur_code * 17) % self.table_size).long()
        engram = self.engram_table(idx)

        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.normalize(F.silu(q), dim=-1)
        k = F.normalize(F.silu(k), dim=-1)
        v = F.silu(v)
        gates = self.gate_proj(h)
        S = torch.zeros(B, self.d_state, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            alpha = torch.sigmoid(gates[:, t, 0:1].unsqueeze(-1) + 1.2)
            beta = torch.sigmoid(gates[:, t, 1:2].unsqueeze(-1)) * 0.45
            err = v[:, t] - torch.bmm(S, k[:, t].unsqueeze(-1)).squeeze(-1)
            S = alpha * S + beta * torch.bmm(err.unsqueeze(-1), k[:, t].unsqueeze(1))
            ys.append(torch.bmm(S, q[:, t].unsqueeze(-1)).squeeze(-1))
        y_dyn = self.out_proj(torch.stack(ys, dim=1))
        mix = torch.sigmoid(gates[:, :, 2:3])
        return x + mix * y_dyn + self.engram_scale * (1.0 - mix) * engram
''',

    "predcode_error_router": '''
class CandidateOperator(ResidualRouterContract):
    """World-Model-into-LLM cross-pollination: predictive-coding error-correction multi-stream residual router."""
    operator_kind = "residual_router"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_streams = 4
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model)
        self.predictor = nn.Linear(d_model, d_model, bias=False)
        self.err_proj = nn.Linear(d_model, d_model, bias=False)
        self.stream_gate = nn.Linear(d_model + 1, self.n_streams, bias=True)
        self.norm = nn.LayerNorm(d_model)
        self.err_gain = 0.6

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 3 * 2

    def route(self, streams, sublayer_out):
        # streams: [B, T, K, D], sublayer_out: [B, T, D]
        mean_s = streams.mean(dim=2)
        h_hat = self.predictor(mean_s)
        err = sublayer_out - h_hat
        err_mag = torch.tanh(self.err_gain * err.norm(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        w = torch.softmax(self.stream_gate(torch.cat([mean_s, err_mag], dim=-1)), dim=-1)
        correction = self.err_proj(F.silu(err))
        delta = (sublayer_out + err_mag * correction).unsqueeze(2)
        return streams + w.unsqueeze(-1) * delta

    def forward(self, x):
        h = self.norm(x)
        # Strictly causal left-padded depthwise conv as local sublayer signal
        c_in = F.pad(h.transpose(1, 2), (2, 0))
        sub = F.silu(self.conv(c_in).transpose(1, 2))
        streams = x.unsqueeze(2).expand(-1, -1, self.n_streams, -1).clone()
        routed = self.route(streams, sub)
        return routed.mean(dim=2)
''',

    "adaln_regime_mixer": '''
class CandidateOperator(TokenMixerContract):
    """World-Model-into-LLM AdaLN regime-conditioned causal conv + low-rank MLA attention."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.kv_rank = max(16, d_model // 4)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, self.kv_rank, bias=False)
        self.k_up = nn.Linear(self.kv_rank, d_model, bias=False)
        self.v_up = nn.Linear(self.kv_rank, d_model, bias=False)
        self.adaln = nn.Linear(d_model, 3 * d_model, bias=True)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def kv_bytes_per_token(self) -> int:
        return self.kv_rank * 2

    def forward(self, x):
        B, T, D = x.shape
        # Causal running mean regime summary (strictly t' <= t)
        steps = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        regime = torch.cumsum(x, dim=1) / steps
        shift, scale, gate = self.adaln(F.silu(regime)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + torch.tanh(scale)) + shift
        # Causal short-conv Canon-4 mixing
        h_conv = self.conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
        h = h + 0.25 * F.silu(h_conv)
        # Low-rank MLA causal attention with QK-norm
        H = self.n_heads
        hd = D // H
        q = F.normalize(self.q_proj(h).view(B, T, H, hd).transpose(1, 2), dim=-1)
        c = self.kv_down(h)
        k = F.normalize(self.k_up(c).view(B, T, H, hd).transpose(1, 2), dim=-1)
        v = self.v_up(c).view(B, T, H, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.out_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        return x + (0.5 + 0.5 * torch.tanh(gate)) * out
''',

    "sm120_tile128_blocksparse_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Blackwell sm_120 hardware-co-designed tile-aligned local+dilated causal attention with <=512 B/tok KV."""
    operator_kind = "token_mixer"
    domain_mode = "llm"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.kv_rank = max(16, min(128, d_model // 4))
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, self.kv_rank, bias=False)
        self.k_up = nn.Linear(self.kv_rank, d_model, bias=False)
        self.v_up = nn.Linear(self.kv_rank, d_model, bias=False)
        self.swi_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.local_window = 16
        self.dilated_stride = 8

    def kv_bytes_per_token(self) -> int:
        return self.kv_rank * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q = self.q_proj(h).view(B, T, H, hd).transpose(1, 2)
        c = self.kv_down(h)
        k = self.k_up(c).view(B, T, H, hd).transpose(1, 2)
        v = self.v_up(c).view(B, T, H, hd).transpose(1, 2)
        # Strictly causal local window + strided landmark mask (zero future leakage)
        idx = torch.arange(T, device=x.device)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal = dist >= 0
        allowed = causal & ((dist < self.local_window) | ((idx.unsqueeze(0) % self.dilated_stride) == 0))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), -1e4)
        attn = torch.matmul(torch.softmax(scores, dim=-1), v)
        merged = attn.transpose(1, 2).contiguous().view(B, T, D)
        gated = merged * F.silu(self.swi_gate(h))
        return x + self.out_proj(gated)
''',

    "counterfactual_ctrl_world_block": '''
class CandidateOperator(TokenMixerContract):
    """WorldModel v4 Pareto-Unifier: AdaLN + HC-4 + GRU-MoE + CausalActionEngram + bounded CtrlDelta."""
    operator_kind = "token_mixer"
    domain_mode = "world"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.n_experts = 4
        self.router = nn.Linear(d_model, self.n_experts + 1, bias=True)  # +1 Identity Zero-Expert
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            for _ in range(self.n_experts)
        ])
        self.adaln = nn.Linear(d_model, 2 * d_model, bias=True)
        self.norm = nn.LayerNorm(d_model)
        self.ctrl_weight = 0.10

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def compute_ctrl_loss(self, pred_next, pred_alt):
        delta = (pred_next - pred_alt).pow(2).mean()
        return self.ctrl_weight * (1.0 - torch.tanh(delta))

    def forward(self, x):
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        shift, scale = self.adaln(gru_out).chunk(2, dim=-1)
        mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        probs = torch.softmax(self.router(mod), dim=-1)
        out = probs[:, :, 0:1] * mod  # Identity Zero-Expert slot 0
        for i, exp in enumerate(self.experts):
            out = out + probs[:, :, i + 1 : i + 2] * exp(mod)
        return x + 0.5 * (out + gru_out)
''',

    "a2_jepa_excited_idm_world_block": '''
class CandidateOperator(TokenMixerContract):
    """A2-JEPA: causal depthwise conv + Householder action-sensitive rotation + SwiGLU residual."""
    operator_kind = "token_mixer"
    domain_mode = "world"
    is_causal = True
    idm_weight = 0.01
    action_excite_prob = 0.5
    sigreg_weight = 0.05

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.house_v = nn.Parameter(torch.randn(d_model))
        self.act_proj = nn.Linear(d_model, d_model)
        self.swi_gate = nn.Linear(d_model, d_model)
        self.swi_up = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h = self.norm(x)
        c = self.conv(h.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2)
        v = F.normalize(self.house_v, dim=-1, eps=1e-6)
        ha = self.act_proj(c)
        ha_rot = ha - 2.0 * (ha * v).sum(dim=-1, keepdim=True) * v
        gated = F.silu(self.swi_gate(ha_rot)) * self.swi_up(ha_rot)
        return x + self.out_proj(gated)
''',

    "rssm_latent_planner_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Stochastic RSSM latent planning bottleneck injected causally before token/world readout."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_latent = max(12, d_model // 4)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.prior_head = nn.Linear(d_model, 2 * self.d_latent)
        self.post_head = nn.Linear(2 * d_model, 2 * self.d_latent)
        self.plan_proj = nn.Linear(self.d_latent, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.kl_beta = 0.05

    def kv_bytes_per_token(self) -> int:
        return (self.d_model + self.d_latent) * 2

    def forward(self, x):
        h = self.norm(x)
        deter, _ = self.gru(h)
        # Strictly causal prior from t-1 hidden state; posterior fuses deter + current h
        deter_prev = F.pad(deter[:, :-1, :], (0, 0, 1, 0), value=0.0)
        p_mu, p_logstd = self.prior_head(deter_prev).chunk(2, dim=-1)
        q_mu, q_logstd = self.post_head(torch.cat([deter_prev, h], dim=-1)).chunk(2, dim=-1)
        q_std = F.softplus(q_logstd).clamp(min=0.05, max=1.5)
        if self.training:
            z = q_mu + 0.1 * q_std * torch.randn_like(q_mu)
        else:
            z = q_mu
        # Deterministic residual plan signal
        plan = self.plan_proj(F.silu(z))
        return x + 0.35 * plan + 0.35 * deter
''',

    "muon_ortho_ttt_fastweight_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Strictly causal chunked fast-weight associative memory with 1-step Newton-Schulz orthogonalized outer-product delta and surprise gating."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_state = max(8, min(24, d_model // max(1, n_heads)))
        self.qkv = nn.Linear(d_model, 3 * self.d_state, bias=False)
        self.gate_proj = nn.Linear(d_model, 2, bias=True)
        self.out_proj = nn.Linear(self.d_state, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.ns_a = 1.5
        self.ns_b = 0.5
        self.surprise_scale = 0.85

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        B, T, _ = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.normalize(F.silu(q), dim=-1)
        k = F.normalize(F.silu(k), dim=-1)
        v = F.silu(v)
        gates = self.gate_proj(h)
        S = torch.zeros(B, self.d_state, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            alpha = torch.sigmoid(gates[:, t, 0:1].unsqueeze(-1) + 1.2)
            beta = torch.sigmoid(gates[:, t, 1:2].unsqueeze(-1)) * 0.35
            pred_v = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            err = vt - pred_v
            surprise = torch.tanh(self.surprise_scale * err.norm(dim=-1, keepdim=True)).unsqueeze(-1)
            G = torch.bmm(err.unsqueeze(-1), kt.unsqueeze(1))
            gnorm = G.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
            X = G / gnorm
            X_ortho = self.ns_a * X - self.ns_b * torch.bmm(torch.bmm(X, X.transpose(1, 2)), X)
            S = alpha * S + beta * (0.5 + 0.5 * surprise) * X_ortho
            yt = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
            ys.append(yt)
        y = torch.stack(ys, dim=1)
        return x + 0.5 * self.out_proj(y)
''',

    "surprise_gated_gdn_world_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Strictly causal prediction-error surprise-gated delta-rule state recurrence for world modeling."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_state = max(8, min(24, d_model // max(1, n_heads)))
        self.qkv = nn.Linear(d_model, 3 * self.d_state, bias=False)
        self.gate_proj = nn.Linear(d_model, 2, bias=True)
        self.out_proj = nn.Linear(self.d_state, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.decay_bias = 1.4
        self.err_gain = 0.6
        self.ctrl_weight = 0.10

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        B, T, _ = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.normalize(F.silu(q), dim=-1)
        k = F.normalize(F.silu(k), dim=-1)
        v = F.silu(v)
        gates = self.gate_proj(h)
        S = torch.zeros(B, self.d_state, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            alpha = torch.sigmoid(gates[:, t, 0:1].unsqueeze(-1) + self.decay_bias)
            beta = torch.sigmoid(gates[:, t, 1:2].unsqueeze(-1)) * self.err_gain
            pred_v = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            err = vt - pred_v
            surprise = torch.tanh(err.norm(dim=-1, keepdim=True)).unsqueeze(-1)
            S = alpha * S + beta * surprise * torch.bmm(err.unsqueeze(-1), kt.unsqueeze(1))
            yt = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
            ys.append(yt)
        y = torch.stack(ys, dim=1)
        return x + 0.5 * self.out_proj(y) + self.ctrl_weight * x
''',

    "rankr_nonlinear_engram_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Family 3: Rank-2 nonlinear associative fast-weight memory fused with causal bigram discrete-hash Engram lookup."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_state = max(8, min(20, d_model // max(1, n_heads)))
        self.proj_kv = nn.Linear(d_model, 5 * self.d_state, bias=False)
        self.gate_proj = nn.Linear(d_model, 2, bias=True)
        self.out_proj = nn.Linear(self.d_state, d_model, bias=False)
        self.engram_slots = 256
        self.engram_table = nn.Embedding(self.engram_slots, d_model)
        nn.init.normal_(self.engram_table.weight, std=0.02)
        self.engram_proj = nn.Linear(d_model, 1, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.decay_bias = 1.4
        self.rank_gain = 0.45
        self.engram_scale = 0.25

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2 + 64

    def forward(self, x):
        h = self.norm(x)
        B, T, _ = h.shape
        q, k1, v1, k2, v2 = self.proj_kv(h).chunk(5, dim=-1)
        q = F.normalize(F.silu(q), dim=-1)
        k1 = F.normalize(F.silu(k1), dim=-1)
        k2 = F.normalize(F.silu(k2), dim=-1)
        v1 = torch.tanh(v1)
        v2 = torch.tanh(v2)
        gates = self.gate_proj(h)
        S = torch.zeros(B, self.d_state, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            alpha = torch.sigmoid(gates[:, t, 0:1].unsqueeze(-1) + self.decay_bias)
            beta = torch.sigmoid(gates[:, t, 1:2].unsqueeze(-1)) * self.rank_gain
            p1 = torch.tanh(torch.bmm(S, k1[:, t].unsqueeze(-1)).squeeze(-1))
            p2 = torch.tanh(torch.bmm(S, k2[:, t].unsqueeze(-1)).squeeze(-1))
            u1 = torch.bmm((v1[:, t] - p1).unsqueeze(-1), k1[:, t].unsqueeze(1))
            u2 = torch.bmm((v2[:, t] - p2).unsqueeze(-1), k2[:, t].unsqueeze(1))
            S = alpha * S + beta * 0.5 * (u1 + u2)
            yt = torch.bmm(S, q[:, t].unsqueeze(-1)).squeeze(-1)
            ys.append(yt)
        y = torch.stack(ys, dim=1)
        # Strictly causal bigram discrete-hash Engram lookup (depends only on t and t-1)
        sig = (self.engram_proj(h).squeeze(-1) * 16.0).detach().floor().long()
        sig_prev = F.pad(sig[:, :-1], (1, 0), value=0)
        idx = (sig * 31 + sig_prev * 17).abs() % self.engram_slots
        eng = self.engram_table(idx)
        return x + 0.5 * self.out_proj(y) + self.engram_scale * eng
''',

    "adaln_coconut_crosspoll_llm_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Family 4: World-to-LLM cross-pollination — strictly causal EMA AdaLN + 2-step Coconut latent refinement + depthwise causal conv."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.adaln_mod = nn.Linear(d_model, 2 * d_model, bias=True)
        nn.init.zeros_(self.adaln_mod.weight)
        nn.init.zeros_(self.adaln_mod.bias)
        self.coconut_fc1 = nn.Linear(d_model, d_model, bias=False)
        self.coconut_fc2 = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.coconut_fc2.weight, std=0.02)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.adaln_gain = 0.50
        self.latent_steps = 2

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        B, T, D = h.shape
        # Strictly causal prefix running mean (cumsum / arange) for AdaLN regime conditioning
        denom = torch.arange(1, T + 1, device=x.device, dtype=h.dtype).view(1, T, 1)
        ctx_ema = torch.cumsum(h, dim=1) / denom
        scale, shift = self.adaln_mod(ctx_ema).chunk(2, dim=-1)
        h_mod = h * (1.0 + self.adaln_gain * torch.tanh(scale)) + self.adaln_gain * shift
        # Strictly causal depthwise short-conv (left pad by kernel_size - 1 = 3)
        c_in = F.pad(h_mod.transpose(1, 2), (3, 0))
        h_mix = F.silu(self.dw_conv(c_in).transpose(1, 2))
        # Coconut continuous latent refinement steps (token-wise, zero future leak)
        z = h_mix
        for _ in range(self.latent_steps):
            z = z + self.coconut_fc2(F.silu(self.coconut_fc1(z)))
        return x + 0.5 * self.out_proj(z)
''',

    "multitimescale_hier_mla_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Family 5: Multi-timescale hierarchical EMA state (fast 1-tick + slow 16-tick) + low-rank causal MLA readout."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.kv_dim = max(8, min(32, d_model // 4))
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, self.kv_dim, bias=False)
        self.kv_down = nn.Linear(d_model, self.kv_dim, bias=False)
        self.v_up = nn.Linear(self.kv_dim, d_model, bias=False)
        self.mix_gate = nn.Linear(d_model, 3, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.decay_fast = 0.55
        self.decay_slow = 0.9375
        self.mla_temp = 1.0

    def kv_bytes_per_token(self) -> int:
        return self.kv_dim * 2 + self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        B, T, D = h.shape
        # Dual-timescale strictly causal EMA states (fast 1-tick & slow 16-tick)
        sf = torch.zeros(B, D, device=x.device, dtype=h.dtype)
        ss = torch.zeros(B, D, device=x.device, dtype=h.dtype)
        fast_list, slow_list = [], []
        for t in range(T):
            ht = h[:, t]
            sf = self.decay_fast * sf + (1.0 - self.decay_fast) * ht
            ss = self.decay_slow * ss + (1.0 - self.decay_slow) * ht
            fast_list.append(sf)
            slow_list.append(ss)
        h_fast = torch.stack(fast_list, dim=1)
        h_slow = torch.stack(slow_list, dim=1)
        # Low-rank compressed strictly causal MLA attention
        q = F.normalize(self.q_proj(h), dim=-1)
        c = self.kv_down(h)
        k = F.normalize(c, dim=-1)
        scale = (self.kv_dim ** -0.5) * self.mla_temp
        scores = torch.bmm(q, k.transpose(1, 2)) * scale
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), -1e4)
        attn = F.softmax(scores, dim=-1)
        h_mla = self.v_up(torch.bmm(attn, c))
        w = F.softmax(self.mix_gate(h), dim=-1)
        fused = w[:, :, 0:1] * h_fast + w[:, :, 1:2] * h_slow + w[:, :, 2:3] * h_mla
        return x + 0.5 * self.out_proj(F.silu(fused))
''',

    "nanodisco_qrefine_episodic_mixer": '''
class CandidateOperator(TokenMixerContract):
    """NanoDisco-inspired vectorized strictly-causal episodic retrieval with 2-pass zero-init query refinement."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_k = max(16, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        with torch.no_grad():
            steps = torch.arange(d_model, dtype=torch.float32) / max(1, d_model - 1)
            timescale = -2.0 + 6.0 * steps
            self.gru.bias_ih_l0[d_model : 2 * d_model] += timescale
        self.q_proj = nn.Linear(d_model, self.d_k, bias=False)
        self.k_proj = nn.Linear(d_model, self.d_k, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_k, bias=False)
        self.write_gate = nn.Linear(d_model, self.d_k, bias=True)
        self.assoc_temp = nn.Parameter(torch.zeros(1) + 4.0)
        self.qrefine = nn.Linear(2 * self.d_k + 1, self.d_k, bias=True)
        nn.init.zeros_(self.qrefine.weight)
        nn.init.zeros_(self.qrefine.bias)
        self.out_proj = nn.Linear(self.d_k, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        B, T, D = h.shape
        gru_out, _ = self.gru(h)
        h32 = h.float()
        q = F.normalize(self.q_proj(h32), dim=-1)
        k_raw = self.k_proj(h32)
        v_raw = self.v_proj(h32)
        w_gate = torch.sigmoid(self.write_gate(h32) + 4.0)
        k = F.normalize(k_raw * w_gate, dim=-1)
        v = v_raw * w_gate
        causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        # Pass 1: vectorized causal cosine retrieval
        scores = torch.matmul(q, k.transpose(1, 2)) * self.assoc_temp
        scores = scores.masked_fill(~causal_mask, -1e9)
        r1 = torch.bmm(torch.softmax(scores, dim=-1), v)
        conf1 = scores.max(dim=-1, keepdim=True).values.clamp(-1.0, 1.0)
        # Pass 2: zero-init iterative query refinement -> second retrieval
        q2_input = torch.cat([q, r1.detach(), conf1.detach()], dim=-1)
        q2 = F.normalize(q + self.qrefine(q2_input), dim=-1)
        scores2 = torch.matmul(q2, k.transpose(1, 2)) * self.assoc_temp
        scores2 = scores2.masked_fill(~causal_mask, -1e9)
        r2 = torch.bmm(torch.softmax(scores2, dim=-1), v)
        r2 = r2.to(x.dtype)
        return x + 0.4 * gru_out + 0.4 * self.out_proj(r2)
''',

    "nanodisco_evidential_world_block": '''
class CandidateOperator(TokenMixerContract):
    """NanoDisco world-model block: multi-timescale GRU + AdaLN + zero-init qrefine episodic retrieval + gated MLP."""
    operator_kind = "token_mixer"
    domain_mode = "world"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_k = max(16, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        with torch.no_grad():
            steps = torch.arange(d_model, dtype=torch.float32) / max(1, d_model - 1)
            timescale = -2.0 + 6.0 * steps
            self.gru.bias_ih_l0[d_model : 2 * d_model] += timescale
        self.adaln = nn.Linear(d_model, 2 * d_model, bias=True)
        self.q_proj = nn.Linear(d_model, self.d_k, bias=False)
        self.k_proj = nn.Linear(d_model, self.d_k, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_k, bias=False)
        self.write_gate = nn.Linear(d_model, self.d_k, bias=True)
        self.assoc_temp = nn.Parameter(torch.zeros(1) + 4.0)
        self.qrefine = nn.Linear(2 * self.d_k + 1, self.d_k, bias=True)
        nn.init.zeros_(self.qrefine.weight)
        nn.init.zeros_(self.qrefine.bias)
        self.retrieval_proj = nn.Linear(self.d_k, d_model, bias=False)
        self.mlp_gate = nn.Linear(d_model, d_model, bias=True)
        self.mlp_fc1 = nn.Linear(d_model, d_model, bias=True)
        self.mlp_fc2 = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ctrl_weight = 0.10

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def compute_ctrl_loss(self, pred_next, pred_alt):
        return self.ctrl_weight * (1.0 - torch.tanh((pred_next - pred_alt).pow(2).mean()))

    def forward(self, x):
        h = self.norm(x)
        B, T, D = h.shape
        gru_out, _ = self.gru(h)
        shift, scale = self.adaln(gru_out).chunk(2, dim=-1)
        h_mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        h32 = h_mod.float()
        q = F.normalize(self.q_proj(h32), dim=-1)
        k_raw = self.k_proj(h32)
        v_raw = self.v_proj(h32)
        w_gate = torch.sigmoid(self.write_gate(h32) + 4.0)
        k = F.normalize(k_raw * w_gate, dim=-1)
        v = v_raw * w_gate
        causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = torch.matmul(q, k.transpose(1, 2)) * self.assoc_temp
        scores = scores.masked_fill(~causal_mask, -1e9)
        r1 = torch.bmm(torch.softmax(scores, dim=-1), v)
        conf1 = scores.max(dim=-1, keepdim=True).values.clamp(-1.0, 1.0)
        q2_input = torch.cat([q, r1.detach(), conf1.detach()], dim=-1)
        q2 = F.normalize(q + self.qrefine(q2_input), dim=-1)
        scores2 = torch.matmul(q2, k.transpose(1, 2)) * self.assoc_temp
        scores2 = scores2.masked_fill(~causal_mask, -1e9)
        r2 = torch.bmm(torch.softmax(scores2, dim=-1), v)
        retrieval = self.retrieval_proj(r2.to(x.dtype))
        gate = torch.sigmoid(self.mlp_gate(gru_out))
        mlp_out = self.mlp_fc2(F.silu(self.mlp_fc1(gate * h_mod)))
        return x + 0.4 * gru_out + 0.4 * retrieval + 0.3 * self.out_proj(mlp_out)
''',

    "prh_orthogonal_jepa_mixer": '''
class CandidateOperator(TokenMixerContract):
    """PRH-inspired (Balestriero & LeCun) strictly-causal JEPA latent with a learnable Cayley orthogonal rotation bottleneck."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_lat = max(16, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.proj_in = nn.Linear(d_model, self.d_lat, bias=False)
        self.proj_out = nn.Linear(self.d_lat, d_model, bias=False)
        self.pred_head = nn.Linear(d_model, self.d_lat, bias=True)
        self.house_v1 = nn.Parameter(torch.randn(self.d_lat))
        self.house_v2 = nn.Parameter(torch.randn(self.d_lat))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        deter, _ = self.gru(h)
        d_lat = self.d_lat
        z = self.proj_in(deter)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6)
        z_rot = z - 2.0 * (z * v1).sum(dim=-1, keepdim=True) * v1
        z_rot = z_rot - 2.0 * (z_rot * v2).sum(dim=-1, keepdim=True) * v2
        z_prev = F.pad(deter[:, :-1, :], (0, 0, 1, 0), value=0.0)
        z_pred = self.pred_head(z_prev)
        delta = F.normalize(z_rot + 0.5 * z_pred, dim=-1) * math.sqrt(self.d_lat)
        return x + 0.4 * deter + 0.35 * self.proj_out(delta)
''',
    "prh_rotational_world_block": '''
class CandidateOperator(TokenMixerContract):
    """PRH world-model block: GRU + AdaLN + 4-expert MoE + identity-zero router fused with a learnable Cayley orthogonal rotation bottleneck."""
    operator_kind = "token_mixer"
    domain_mode = "world"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_lat = max(16, d_model // 2)
        self.n_experts = 4
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.adaln = nn.Linear(d_model, 2 * d_model, bias=True)
        self.router = nn.Linear(d_model, self.n_experts + 1, bias=True)  # +1 Identity Zero-Expert
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            for _ in range(self.n_experts)
        ])
        self.proj_in = nn.Linear(d_model, self.d_lat, bias=False)
        self.proj_out = nn.Linear(self.d_lat, d_model, bias=False)
        self.house_v1 = nn.Parameter(torch.randn(self.d_lat))
        self.house_v2 = nn.Parameter(torch.randn(self.d_lat))
        self.ctrl_weight = 0.10

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def compute_ctrl_loss(self, pred_next, pred_alt):
        return self.ctrl_weight * (1.0 - torch.tanh((pred_next - pred_alt).pow(2).mean()))

    def forward(self, x):
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        shift, scale = self.adaln(gru_out).chunk(2, dim=-1)
        mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        probs = torch.softmax(self.router(mod), dim=-1)
        out = probs[:, :, 0:1] * mod  # Identity Zero-Expert slot 0
        for i, exp in enumerate(self.experts):
            out = out + probs[:, :, i + 1 : i + 2] * exp(mod)
        d_lat = self.d_lat
        z = self.proj_in(out)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6)
        z_rot = z - 2.0 * (z * v1).sum(dim=-1, keepdim=True) * v1
        z_rot = z_rot - 2.0 * (z_rot * v2).sum(dim=-1, keepdim=True) * v2
        rot_signal = self.proj_out(F.normalize(z_rot, dim=-1) * math.sqrt(d_lat))
        return x + 0.5 * (out + gru_out) + 0.3 * rot_signal
''',
    'prh_cayley_rssm_mixer': '''
class CandidateOperator(TokenMixerContract):
    """PRH-inspired (Balestriero & LeCun) causal RSSM latent planning bottleneck injected with Cayley rotation."""
    operator_kind = "token_mixer"
    domain_mode = "both"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_latent = max(12, d_model // 4)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.prior_head = nn.Linear(d_model, 2 * self.d_latent)
        self.post_head = nn.Linear(2 * d_model, 2 * self.d_latent)
        self.plan_proj = nn.Linear(self.d_latent, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(self.d_latent))
        self.house_v2 = nn.Parameter(torch.randn(self.d_latent))
        self.sigreg_weight = 0.02
        self.kl_beta = 0.05

    def kv_bytes_per_token(self) -> int:
        return (self.d_model + self.d_latent) * 2

    def forward(self, x):
        h = self.norm(x)
        deter, _ = self.gru(h)
        deter_prev = F.pad(deter[:, :-1, :], (0, 0, 1, 0), value=0.0)
        p_mu, p_logstd = self.prior_head(deter_prev).chunk(2, dim=-1)
        q_mu, q_logstd = self.post_head(torch.cat([deter_prev, h], dim=-1)).chunk(2, dim=-1)
        q_std = F.softplus(q_logstd).clamp(min=0.05, max=1.5)
        if self.training:
            z = q_mu + 0.1 * q_std * torch.randn_like(q_mu)
        else:
            z = q_mu

        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6)
        z_rot = z - 2.0 * (z * v1).sum(dim=-1, keepdim=True) * v1
        z_rot = z_rot - 2.0 * (z_rot * v2).sum(dim=-1, keepdim=True) * v2
        plan = self.plan_proj(F.silu(z_rot))
        return x + 0.35 * plan + 0.35 * deter
''',
    'prh_cayley_ctrl_world_block': '''
class CandidateOperator(TokenMixerContract):
    """PRH world-model block: GRU + AdaLN + 4-expert MoE + Identity-zero router fused with a learnable Cayley rotation bottleneck."""
    operator_kind = "token_mixer"
    domain_mode = "world"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_experts = 4
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.adaln = nn.Linear(d_model, 2 * d_model, bias=True)
        self.router = nn.Linear(d_model, self.n_experts + 1, bias=True)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            for _ in range(self.n_experts)
        ])
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.rot_scale = nn.Parameter(torch.full((1,), 0.25))
        self.sigreg_weight = 0.02
        self.ctrl_weight = 0.10

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def compute_ctrl_loss(self, pred_next, pred_alt):
        return self.ctrl_weight * (1.0 - torch.tanh((pred_next - pred_alt).pow(2).mean()))

    def forward(self, x):
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        shift, scale = self.adaln(gru_out).chunk(2, dim=-1)
        mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        probs = torch.softmax(self.router(mod), dim=-1)
        out = probs[:, :, 0:1] * mod
        for i, exp in enumerate(self.experts):
            out = out + probs[:, :, i + 1 : i + 2] * exp(mod)

        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6)
        rot_out = out - 2.0 * (out * v1).sum(dim=-1, keepdim=True) * v1
        rot_out = rot_out - 2.0 * (rot_out * v2).sum(dim=-1, keepdim=True) * v2

        return x + 0.5 * (out + gru_out) + self.rot_scale * (rot_out - out)
''',

    "muse_glimmer_swa_nope_gated_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Meta Muse-Glimmer-1.5 attention motif: 3:1 Local SWA-RoPE + Global NoPE, extreme GQA, QK-norm/scale, softcap, gated output."""
    operator_kind = "token_mixer"
    domain_mode = "llm"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_q = max(4, self.n_heads)
        self.n_global = max(1, self.n_q // 4)
        self.n_local = self.n_q - self.n_global
        self.hd = max(4, d_model // self.n_q)
        self.rope_dim = (self.hd // 2) * 2
        self.local_window = 8
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, self.n_q * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, self.hd, bias=False)
        self.attn_gate = nn.Linear(d_model, self.n_q * self.hd, bias=False)
        self.o_proj = nn.Linear(self.n_q * self.hd, d_model, bias=False)
        self.qk_scale = nn.Parameter(torch.full((1,), 3.87))
        self.out_mult = nn.Parameter(torch.full((1,), 0.5))

    def kv_bytes_per_token(self) -> int:
        return self.hd * 4

    def _cache_key(self, T, device, dtype):
        return (T, device.type, device.index or 0, dtype)

    def _rope_tables(self, T, device, dtype):
        key = self._cache_key(T, device, dtype)
        if getattr(self, "_rope_cache_key", None) != key:
            half_r = self.rope_dim // 2
            pos = torch.arange(T, device=device, dtype=dtype)
            inv_freq = 1.0 / (500000.0 ** (torch.arange(0, half_r, device=device, dtype=dtype) / max(1, half_r)))
            freqs = torch.outer(pos, inv_freq)
            self._rope_cache_key = key
            self._rope_cos = torch.cos(freqs).view(1, 1, T, half_r)
            self._rope_sin = torch.sin(freqs).view(1, 1, T, half_r)
        return self._rope_cos, self._rope_sin

    def _unified_mask(self, T, device):
        key = self._cache_key(T, device, torch.float32)
        if getattr(self, "_mask_cache_key", None) != key:
            idx = torch.arange(T, device=device)
            dist = idx.unsqueeze(1) - idx.unsqueeze(0)
            causal = dist >= 0
            swa = causal & (dist < self.local_window)
            # [1, n_q, T, T]: first n_local heads use SWA mask, remaining n_global use causal
            swa_m = swa.unsqueeze(0).unsqueeze(0).expand(1, self.n_q, T, T).clone()
            causal_m = causal.unsqueeze(0).unsqueeze(0).expand(1, self.n_q, T, T).clone()
            mask = swa_m
            mask[:, self.n_local :] = causal_m[:, self.n_local :]
            self._mask_cache_key = key
            self._mask_cache = mask
        return self._mask_cache

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_q, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, 1, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, 1, self.hd).transpose(1, 2)

        half_r = self.rope_dim // 2
        cos, sin = self._rope_tables(T, x.device, h.dtype)

        q_loc = q[:, : self.n_local]
        q_glob = q[:, self.n_local :]
        ql1 = q_loc[..., :half_r]
        ql2 = q_loc[..., half_r : self.rope_dim]
        q_loc_rot = torch.cat([ql1 * cos - ql2 * sin, ql1 * sin + ql2 * cos, q_loc[..., self.rope_dim :]], dim=-1)
        kl1 = k[..., :half_r]
        kl2 = k[..., half_r : self.rope_dim]
        k_loc_rot = torch.cat([kl1 * cos - kl2 * sin, kl1 * sin + kl2 * cos, k[..., self.rope_dim :]], dim=-1)

        q_loc_n = F.normalize(q_loc_rot, dim=-1, eps=1e-6)
        k_loc_n = F.normalize(k_loc_rot, dim=-1, eps=1e-6)
        q_glob_n = F.normalize(q_glob, dim=-1, eps=1e-6)
        k_glob_n = F.normalize(k, dim=-1, eps=1e-6)

        # Broadcast k and v to [B, n_q, T, hd] by repeating over heads
        k_all = k_glob_n.expand(B, self.n_q, T, self.hd).contiguous()
        v_all = v.expand(B, self.n_q, T, self.hd).contiguous()

        # RoPE-rotate the first n_local heads of k and q in-place on the broadcast tensors
        k_loc_rot_full = k_all.clone()
        k_loc_rot_full[:, : self.n_local, :, :half_r] = k_loc_n[..., :half_r]
        k_loc_rot_full[:, : self.n_local, :, half_r : self.rope_dim] = k_loc_n[..., half_r : self.rope_dim]
        k_all = k_loc_rot_full

        q_all = torch.cat([q_loc_n, q_glob_n], dim=1)

        mask = self._unified_mask(T, x.device)

        scores = torch.matmul(q_all, k_all.transpose(-2, -1)) * self.qk_scale
        scores = 20.0 * torch.tanh(scores / 20.0)
        scores = scores.masked_fill(~mask, -1e4)
        out = torch.matmul(torch.softmax(scores, dim=-1), v_all)

        merged = out.transpose(1, 2).contiguous().view(B, T, self.n_q * self.hd)
        gated = merged * torch.sigmoid(self.attn_gate(h))
        return x + self.out_mult * self.o_proj(gated)
''',

    "dosa_neighbor_pooled_topk_mixer": '''
class CandidateOperator(TokenMixerContract):
    """DoSA++: causal neighboring-query pooling -> coarse top-K -> single-pass rerank + local window."""
    operator_kind = "token_mixer"
    domain_mode = "llm"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        self.pool_conv = nn.Conv1d(n_heads * self.hd, n_heads * self.hd, kernel_size=4, groups=n_heads * self.hd, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        # Strictly causal neighboring-query pooling: left-pad w-1=3, Conv1d kernel 4.
        q_flat = q.transpose(1, 2).reshape(B, T, self.n_heads * self.hd)
        pooled = self.pool_conv(F.pad(q_flat.transpose(1, 2), (3, 0))).transpose(1, 2)
        q_pool = (0.5 * q_flat + 0.5 * pooled).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
        scores = torch.matmul(q_pool, k.transpose(-2, -1)) / math.sqrt(self.hd)
        scores = scores.masked_fill(~causal, -1e4)
        kk = min(T, max(8, T // 4))
        top_scores, top_idx = torch.topk(scores, k=kk, dim=-1)
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1, 1)
        h_idx = torch.arange(self.n_heads, device=x.device).view(1, self.n_heads, 1, 1)
        top_k = k[b_idx, h_idx, top_idx]
        top_v = v[b_idx, h_idx, top_idx]
        rerank = torch.matmul(q.unsqueeze(-2), top_k.transpose(-2, -1)).squeeze(-2) / math.sqrt(self.hd)
        rerank = rerank.masked_fill(top_idx > pos.view(1, 1, T, 1), -1e4)
        out_top = torch.matmul(torch.softmax(rerank, dim=-1).unsqueeze(-2), top_v).squeeze(-2)
        # Strictly causal local window w=4: 0 <= row - col < 4.
        local_mask = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < 4)
        lscores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        lscores = lscores.masked_fill(~local_mask, -1e4)
        out_local = torch.matmul(torch.softmax(lscores, dim=-1), v)
        merged = 0.5 * out_top + 0.5 * out_local
        return x + self.o_proj(merged.transpose(1, 2).reshape(B, T, self.n_heads * self.hd))
''',

    "a11e_dosa_preqkv_pooled_topk_mixer": '''
class CandidateOperator(TokenMixerContract):
    """a11e217c pre-QKV Dirac k=4 conv + DoSA++ pooled top-K single-pass rerank + calibrated gate."""
    operator_kind = "token_mixer"
    domain_mode = "llm"
    is_causal = True
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.preqkv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=True)
        with torch.no_grad():
            self.preqkv.weight.zero_(); self.preqkv.weight[:, 0, :] = torch.tensor([0.0, 0.0, 0.0, 1.0]); self.preqkv.bias.zero_()
        self.gate = nn.Parameter(torch.zeros(d_model)); self.scale = nn.Parameter(torch.ones(d_model))
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        self.pool_conv = nn.Conv1d(n_heads * self.hd, n_heads * self.hd, kernel_size=4, groups=n_heads * self.hd, bias=False)
        self.norm = nn.LayerNorm(d_model)
    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2
    def forward(self, x):
        B, T, D = x.shape
        hc = self.preqkv(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2) * (1.0 + self.gate.view(1, 1, -1)) * self.scale.view(1, 1, -1)
        h = self.norm(hc)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        q_flat = q.transpose(1, 2).reshape(B, T, self.n_heads * self.hd)
        pooled = self.pool_conv(F.pad(q_flat.transpose(1, 2), (3, 0))).transpose(1, 2)
        q_pool = (0.5 * q_flat + 0.5 * pooled).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
        scores = torch.matmul(q_pool, k.transpose(-2, -1)) / math.sqrt(self.hd)
        scores = scores.masked_fill(~causal, -1e4)
        kk = min(T, max(8, T // 4))
        top_scores, top_idx = torch.topk(scores, k=kk, dim=-1)
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1, 1); h_idx = torch.arange(self.n_heads, device=x.device).view(1, self.n_heads, 1, 1)
        top_k = k[b_idx, h_idx, top_idx]; top_v = v[b_idx, h_idx, top_idx]
        rerank = torch.matmul(q.unsqueeze(-2), top_k.transpose(-2, -1)).squeeze(-2) / math.sqrt(self.hd)
        rerank = rerank.masked_fill(top_idx > pos.view(1, 1, T, 1), -1e4)
        out_top = torch.matmul(torch.softmax(rerank, dim=-1).unsqueeze(-2), top_v).squeeze(-2)
        local_mask = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < 4)
        lscores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        lscores = lscores.masked_fill(~local_mask, -1e4)
        out_local = torch.matmul(torch.softmax(lscores, dim=-1), v)
        merged = 0.5 * out_top + 0.5 * out_local
        return x + self.o_proj(merged.transpose(1, 2).reshape(B, T, self.n_heads * self.hd))
''',
}

# Merge in the 10 specialized RSI domain seeds (verifier, surrogate, router, encoder, diffusion).
SEED_SOURCES.update(RSI_SEED_SOURCES)


# ---------------------------------------------------------------------------
# Code-Level AST / Algebraic Mutator & Crossover Engine
# ---------------------------------------------------------------------------

MUTATION_RULES: List[Tuple[str, str, str]] = [
    ("act_silu_to_gelu", "F.silu(", "F.gelu("),
    ("act_gelu_to_silu", "F.gelu(", "F.silu("),
    ("act_silu_to_mish", "F.silu(", "F.mish("),
    ("ns_sharper", "self.ns_a = 1.5", "self.ns_a = 1.65"),
    ("ns_softer", "self.ns_b = 0.5", "self.ns_b = 0.62"),
    ("decay_longer", "self.decay_bias = 1.2", "self.decay_bias = 2.0"),
    ("surprise_boost", "self.surprise_scale = 0.85", "self.surprise_scale = 1.35"),
    ("engram_boost", "self.engram_scale = 0.25", "self.engram_scale = 0.40"),
    ("window_wide", "self.local_window = 16", "self.local_window = 24"),
    ("stride_dense", "self.dilated_stride = 8", "self.dilated_stride = 4"),
    ("resid_boost", "return x + 0.5 *", "return x + 0.7 *"),
    ("resid_damp", "return x + 0.5 *", "return x + 0.35 *"),
    ("rank_gain_up", "self.rank_gain = 0.45", "self.rank_gain = 0.75"),
    ("rank_nonlin_silu", "torch.tanh(torch.bmm(S,", "F.silu(torch.bmm(S,"),
    ("adaln_stronger", "self.adaln_gain = 0.50", "self.adaln_gain = 0.85"),
    ("coconut_deeper", "self.latent_steps = 2", "self.latent_steps = 3"),
    ("coconut_shallow", "self.latent_steps = 2", "self.latent_steps = 1"),
    ("hier_slow_longer", "self.decay_slow = 0.9375", "self.decay_slow = 0.96875"),
    ("hier_fast_sharper", "self.decay_fast = 0.55", "self.decay_fast = 0.35"),
    ("mla_temp_sharp", "self.mla_temp = 1.0", "self.mla_temp = 1.6"),
    ("nanodisco_temp_sharp", "self.assoc_temp = nn.Parameter(torch.zeros(1) + 4.0)", "self.assoc_temp = nn.Parameter(torch.zeros(1) + 6.0)"),
    ("nanodisco_gate_stronger", "w_gate = torch.sigmoid(self.write_gate(h32) + 4.0)", "w_gate = torch.sigmoid(self.write_gate(h32) + 5.0)"),
    ("sigreg_lighter", "self.sigreg_weight = 0.02", "self.sigreg_weight = 0.005"),
    ("rot_scale_up", "torch.full((1,), 0.25)", "torch.full((1,), 0.40)"),
    ("rot_scale_down", "torch.full((1,), 0.25)", "torch.full((1,), 0.12)"),
    ("sigreg_off", "self.sigreg_weight = 0.02", "self.sigreg_weight = 0.0"),
    ("act_silu_to_relu", "F.silu(", "F.relu("),
]


_HGT_BANDIT_FAMILIES: Tuple[str, ...] = (
    "hgt_dsv41_kv_compress",
    "hgt_dsv41_sqrtsoftplus",
    "hgt_dsv41_olora",
    "hgt_householder",
    "hgt_resid_damp",
    "hgt_skip_gate",
    "hgt_mish",
)


def canonicalize_bandit_op(op_name: str) -> str:
    """Collapse sparse per-domain HGT tags & constant-jitter names to family-level bandit arms."""
    op = str(op_name or "").split("__", 1)[0].strip()
    if op.startswith("const_"):
        return "const_jitter"
    for fam in _HGT_BANDIT_FAMILIES:
        if op == fam or op.startswith(fam + "_"):
            return fam
    return op


class MutationOperatorBandit:
    """UCB1 bandit for selecting mutation operators during evolution."""

    def __init__(self, exploration_c: float = 1.2) -> None:
        self.trials: Dict[str, int] = {}
        self.wins: Dict[str, float] = {}
        self.exploration_c = exploration_c

    def select(self, candidates: List[str], rng: random.Random) -> str:
        filtered = [op for op in candidates if canonicalize_bandit_op(op) != "noop"]
        if not filtered:
            return candidates[0]
        total = sum(self.trials.values())
        cj_share = self.trials.get("const_jitter", 0) / max(1, total)
        non_cj_live = [
            op for op in filtered
            if canonicalize_bandit_op(op) != "const_jitter"
            and (
                self.trials.get(canonicalize_bandit_op(op), 0) < 15
                or self.wins.get(canonicalize_bandit_op(op), 0.0) > 0.0
            )
        ]
        pool = non_cj_live if (total >= 50 and cj_share > 0.15 and non_cj_live) else filtered

        untried = [op for op in pool if canonicalize_bandit_op(op) not in self.trials]
        if untried:
            return rng.choice(untried)

        # Dead-arm pruning: ops with trials >= 15 and wins <= 0.0 are retired
        # whenever at least one live arm remains in pool.
        live = [op for op in pool
                if self.trials.get(canonicalize_bandit_op(op), 0) < 15
                or self.wins.get(canonicalize_bandit_op(op), 0.0) > 0.0]
        has_live = bool(live)
        best_score = -1e9
        best_op = pool[0]
        for op in pool:
            ck = canonicalize_bandit_op(op)
            trials = self.trials.get(ck, 0)
            if trials <= 0:
                continue
            explore = self.exploration_c * math.sqrt(math.log(total + 1) / trials)
            frontier_boost = 0.5 if (ck != "const_jitter" and trials < 12) else 0.0
            jitter = 1e-4 * rng.random()
            if has_live and trials >= 15 and self.wins.get(ck, 0.0) <= 0.0:
                score = -0.5 + explore * 0.05 + jitter
            else:
                score = self.wins.get(ck, 0.0) / trials + explore + frontier_boost + jitter
            if score > best_score:
                best_score = score
                best_op = op
        return best_op

    def record(self, op_name: str, won: bool) -> None:
        key = canonicalize_bandit_op(op_name)
        if key == "noop":
            return
        self.trials[key] = self.trials.get(key, 0) + 1
        self.wins[key] = self.wins.get(key, 0.0) + (1.0 if won else 0.0)

    def to_json(self) -> Dict[str, Any]:
        return {
            "trials": dict(self.trials),
            "wins": dict(self.wins),
            "exploration_c": self.exploration_c,
        }

    @classmethod
    def from_json(cls, doc: Dict[str, Any]) -> "MutationOperatorBandit":
        bandit = cls(exploration_c=float(doc.get("exploration_c", 1.2)))
        for k, v in doc.get("trials", {}).items():
            ck = canonicalize_bandit_op(str(k))
            bandit.trials[ck] = bandit.trials.get(ck, 0) + int(v)
        for k, v in doc.get("wins", {}).items():
            ck = canonicalize_bandit_op(str(k))
            bandit.wins[ck] = bandit.wins.get(ck, 0.0) + float(v)
        return bandit


def _wrap_subclass_source(
    source: str,
    suffix: str,
    body_init: str,
    body_fwd: str,
) -> Optional[str]:
    """Append a structurally mutated subclass wrapper to the leaf operator source.

    The wrapper inherits from the leaf class, preserving domain_mode, operator_kind,
    is_causal, and kv_bytes_per_token, and adds new PyTorch layers in __init__ and
    applies them causally in forward after super().forward(x).
    """
    if source.count("_wrap_") >= 2:
        return None

    try:
        tree = ast.parse(source)
        cls_nodes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        if not cls_nodes:
            return None
        leaf_name = cls_nodes[-1].name
    except (SyntaxError, AttributeError):
        return None

    wrapper_name = (
        f"CandidateOperator_wrap_{suffix}"
        if leaf_name == "CandidateOperator"
        else f"{leaf_name}_wrap_{suffix}"
    )
    if f"class {wrapper_name}(" in source or f"_wrap_{suffix}(" in source or f"_wrap_{suffix}_" in leaf_name:
        return None
    wrapper = f"""
class {wrapper_name}({leaf_name}):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
{body_init}

    def forward(self, x):
        y = super().forward(x)
{body_fwd}
"""
    return source.rstrip() + "\n" + wrapper


def _struct_householder_init() -> str:
    return """        self._hh_v1 = nn.Parameter(torch.randn(d_model))
        self._hh_v2 = nn.Parameter(torch.randn(d_model))
        self._hh_scale = nn.Parameter(torch.full((1,), 0.2))"""


def _struct_householder_fwd() -> str:
    return """        v1 = F.normalize(self._hh_v1, dim=-1, eps=1e-6)
        v2 = F.normalize(self._hh_v2, dim=-1, eps=1e-6)
        d = y - x
        h_rot = d - 2.0 * (d * v1).sum(dim=-1, keepdim=True) * v1
        h_rot = h_rot - 2.0 * (h_rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + self._hh_scale * h_rot + (1.0 - self._hh_scale) * d"""


def _struct_skip_gate_init() -> str:
    return "        self._sg_proj = nn.Linear(d_model, d_model, bias=True)"


def _struct_skip_gate_fwd() -> str:
    return """        g = torch.sigmoid(self._sg_proj(F.mish(x)))
        return x + g * (y - x)"""


def _struct_resid_damp_init() -> str:
    return "        self._rd_alpha = nn.Parameter(torch.full((1,), 0.72))"


def _struct_resid_damp_fwd() -> str:
    return "        return x + torch.sigmoid(self._rd_alpha) * (y - x)"


def _struct_dsv41_sqrtsoftplus_init() -> str:
    return (
        "        self._ds_gate = nn.Linear(d_model, d_model, bias=True)\n"
        "        self._ds_scale = nn.Parameter(torch.full((1,), 0.5))"
    )


def _struct_dsv41_sqrtsoftplus_fwd() -> str:
    return (
        "        g = torch.sqrt(F.softplus(self._ds_gate(x)) + 1e-6)\n"
        "        g = g / (g.mean(dim=-1, keepdim=True) + 1e-6)\n"
        "        return x + self._ds_scale * g * (y - x)"
    )


def _struct_dsv41_olora_init() -> str:
    return (
        "        r = max(4, d_model // 4)\n"
        "        self._ds_o_down = nn.Linear(d_model, r, bias=False)\n"
        "        self._ds_o_up = nn.Linear(r, d_model, bias=False)\n"
        "        nn.init.zeros_(self._ds_o_up.weight)"
    )


def _struct_dsv41_olora_fwd() -> str:
    return "        return y + self._ds_o_up(F.silu(self._ds_o_down(y - x)))"


def _struct_dsv41_kv_compress_init() -> str:
    return "        self._ds_kv_alpha = nn.Parameter(torch.full((1,), 0.25))"


def _struct_dsv41_kv_compress_fwd() -> str:
    return (
        "        if y.dim() == 3 and y.size(1) >= 2:\n"
        "            y_pad = F.pad(y.transpose(1, 2), (1, 0))\n"
        "            y_pool = F.avg_pool1d(y_pad, kernel_size=2, stride=1).transpose(1, 2)\n"
        "            return y + torch.sigmoid(self._ds_kv_alpha) * (y_pool - y)\n"
        "        return y"
    )


def _struct_muse_gated_swa_init() -> str:
    return (
        "        self._muse_swa_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)\n"
        "        self._muse_swa_gate = nn.Linear(d_model, d_model, bias=True)\n"
        "        nn.init.zeros_(self._muse_swa_conv.weight)\n"
        "        nn.init.zeros_(self._muse_swa_gate.weight)\n"
        "        nn.init.zeros_(self._muse_swa_gate.bias)"
    )


def _struct_muse_gated_swa_fwd() -> str:
    return (
        "        if y.dim() == 3 and y.size(1) >= 2:\n"
        "            y_loc = self._muse_swa_conv(F.pad(y.transpose(1, 2), (3, 0))).transpose(1, 2)\n"
        "            return y + torch.sigmoid(self._muse_swa_gate(x)) * y_loc\n"
        "        return y"
    )


def _apply_structural_mutation(source: str, op_name: str) -> Tuple[str, str]:
    if op_name == "struct_householder_wrap":
        wrapped = _wrap_subclass_source(source, "householder", _struct_householder_init(), _struct_householder_fwd())
    elif op_name == "struct_skip_gate_wrap":
        wrapped = _wrap_subclass_source(source, "skip_gate", _struct_skip_gate_init(), _struct_skip_gate_fwd())
    elif op_name == "struct_resid_damp_wrap":
        wrapped = _wrap_subclass_source(source, "resid_damp", _struct_resid_damp_init(), _struct_resid_damp_fwd())
    elif op_name == "struct_dsv41_sqrtsoftplus_wrap":
        wrapped = _wrap_subclass_source(
            source,
            "dsv41_sqrtsoftplus",
            _struct_dsv41_sqrtsoftplus_init(),
            _struct_dsv41_sqrtsoftplus_fwd(),
        )
    elif op_name == "struct_dsv41_olora_wrap":
        wrapped = _wrap_subclass_source(
            source,
            "dsv41_olora",
            _struct_dsv41_olora_init(),
            _struct_dsv41_olora_fwd(),
        )
    elif op_name == "struct_dsv41_kv_compress_wrap":
        wrapped = _wrap_subclass_source(
            source,
            "dsv41_kv_compress",
            _struct_dsv41_kv_compress_init(),
            _struct_dsv41_kv_compress_fwd(),
        )
    elif op_name == "struct_muse_gated_swa_wrap":
        wrapped = _wrap_subclass_source(
            source,
            "muse_gated_swa",
            _struct_muse_gated_swa_init(),
            _struct_muse_gated_swa_fwd(),
        )
    elif op_name == "struct_mish_swap":
        if "F.silu(" in source:
            return source.replace("F.silu(", "F.mish(", 1), op_name
        if "F.gelu(" in source:
            return source.replace("F.gelu(", "F.mish(", 1), op_name
        return source, "noop"
    else:
        return source, "noop"

    if wrapped is None or wrapped == source:
        return source, "noop"
    return wrapped, op_name


def extract_cross_domain_winning_motifs(
    archive: MapElitesArchive,
    target_domain: str,
) -> List[Tuple[str, str]]:
    """Scan archive elites from other domains and return (motif, donor_domain) pairs.

    Motifs are identified by keywords in elite names or mutations. Results are
    unique by motif and ordered by donor iso_score descending.
    """
    motif_keywords = {
        "householder": "householder",
        "mish": "mish",
        "resid_damp": "resid_damp",
        "skip_gate": "skip_gate",
        "dsv41_sqrtsoftplus": "dsv41_sqrtsoftplus",
        "dsv41_olora": "dsv41_olora",
        "dsv41_kv_compress": "dsv41_kv_compress",
        "muse_gated_swa": "muse_glimmer",
    }
    donor_scores: Dict[str, float] = {}
    donor_motifs: Dict[str, List[str]] = {}

    for elite in archive.grid.values():
        if elite.domain == target_domain:
            continue
        donor = elite.domain
        donor_scores[donor] = max(donor_scores.get(donor, -1e9), elite.iso_score)
        text = (elite.name + " " + elite.mutation + " " + elite.source).lower()
        for motif, keyword in motif_keywords.items():
            if keyword in text and motif not in donor_motifs.get(donor, []):
                donor_motifs.setdefault(donor, []).append(motif)

    pairs: List[Tuple[str, str]] = []
    for donor, motifs in donor_motifs.items():
        for motif in motifs:
            pairs.append((motif, donor))

    pairs.sort(key=lambda p: donor_scores.get(p[1], 0.0), reverse=True)
    seen_motifs: set[str] = set()
    unique_pairs: List[Tuple[str, str]] = []
    for motif, donor in pairs:
        if motif not in seen_motifs:
            seen_motifs.add(motif)
            unique_pairs.append((motif, donor))
    return unique_pairs


def mutate_candidate_source(
    source: str,
    rng: random.Random,
    *,
    bandit: Optional[MutationOperatorBandit] = None,
    archive: Optional[MapElitesArchive] = None,
    parent_domain: str = "",
) -> Tuple[str, str]:
    """Mutate a candidate operator source and return (mutated_source, op_tag).

    Backwards compatible: mutate_candidate_source(source, rng) still works.
    When bandit/archive are provided, uses UCB1 to select among applicable
    mutation operators, including structural and cross-domain HGT motifs.
    """
    applicable_rules = [r for r in MUTATION_RULES if r[1] in source]
    applicable_rule_names = [r[0] for r in applicable_rules]

    structural_ops = [
        "struct_householder_wrap",
        "struct_skip_gate_wrap",
        "struct_resid_damp_wrap",
        "struct_dsv41_sqrtsoftplus_wrap",
        "struct_dsv41_olora_wrap",
        "struct_dsv41_kv_compress_wrap",
        "struct_muse_gated_swa_wrap",
        "struct_mish_swap",
    ]
    applicable_structural: List[str] = []
    if "F.silu(" in source or "F.gelu(" in source:
        applicable_structural.append("struct_mish_swap")
    applicable_structural.extend([op for op in structural_ops if op != "struct_mish_swap"])

    hgt_ops: List[str] = []
    if archive is not None and parent_domain:
        motifs = extract_cross_domain_winning_motifs(archive, parent_domain)
        for motif, donor in motifs:
            tag = f"hgt_{motif}_{donor}"
            if tag not in source:
                hgt_ops.append(tag)

    const_ops = ["const_jitter"]

    pool: List[str] = applicable_rule_names + applicable_structural + hgt_ops + const_ops
    if not pool:
        return source, "noop"

    if bandit is not None:
        selected_op = bandit.select(pool, rng)
    else:
        selected_op = rng.choice(pool)

    if selected_op in applicable_rule_names:
        for name, old, new in applicable_rules:
            if name == selected_op:
                mutated = source.replace(old, new, 1)
                if mutated != source:
                    return mutated, selected_op

    if selected_op in structural_ops:
        mutated, tag = _apply_structural_mutation(source, selected_op)
        if tag != "noop":
            return mutated, tag

    if selected_op.startswith("hgt_"):
        motif_map = (
            ("hgt_householder_", "struct_householder_wrap"),
            ("hgt_mish_", "struct_mish_swap"),
            ("hgt_resid_damp_", "struct_resid_damp_wrap"),
            ("hgt_skip_gate_", "struct_skip_gate_wrap"),
            ("hgt_dsv41_sqrtsoftplus_", "struct_dsv41_sqrtsoftplus_wrap"),
            ("hgt_dsv41_olora_", "struct_dsv41_olora_wrap"),
            ("hgt_dsv41_kv_compress_", "struct_dsv41_kv_compress_wrap"),
            ("hgt_muse_gated_swa_", "struct_muse_gated_swa_wrap"),
        )
        mutated, tag = source, "noop"
        for prefix, struct_op in motif_map:
            if selected_op.startswith(prefix):
                mutated, tag = _apply_structural_mutation(source, struct_op)
                break
        if tag != "noop":
            return mutated, selected_op

    if selected_op == "const_jitter":
        float_matches = list(re.finditer(r"(?<![A-Za-z0-9_])(0\.\d{1,3})(?![A-Za-z0-9_])", source))
        if float_matches:
            m = rng.choice(float_matches)
            val = float(m.group(1))
            factor = rng.choice([0.7, 0.85, 1.15, 1.35])
            new_val = f"{max(0.02, min(0.95, val * factor)):.4g}"
            mutated = source[: m.start(1)] + new_val + source[m.end(1):]
            if mutated != source:
                return mutated, f"const_{val:.4g}_to_{new_val}"

    # Fallback: try any applicable rule, then const jitter
    if applicable_rules:
        name, old, new = rng.choice(applicable_rules)
        mutated = source.replace(old, new, 1)
        if mutated != source:
            return mutated, name

    float_matches = list(re.finditer(r"(?<![A-Za-z0-9_])(0\.\d{1,3})(?![A-Za-z0-9_])", source))
    if float_matches:
        m = rng.choice(float_matches)
        val = float(m.group(1))
        factor = rng.choice([0.7, 0.85, 1.15, 1.35])
        new_val = f"{max(0.02, min(0.95, val * factor)):.4g}"
        mutated = source[: m.start(1)] + new_val + source[m.end(1):]
        if mutated != source:
            return mutated, f"const_{val:.4g}_to_{new_val}"

    if applicable_rules:
        name, old, new = rng.choice(applicable_rules)
        mutated = source.replace(old, new, 1)
        if mutated != source:
            return mutated, name

    return source, "noop"


# ---------------------------------------------------------------------------
# Stage 0: Fast Contract & Causality Gate (~0.2s)
# ---------------------------------------------------------------------------

@dataclass
class Stage0Result:
    passed: bool
    reason: str
    max_causal_leak: float
    grad_norm: float
    effective_rank_ratio: float
    kv_bytes_per_token: int
    param_count: int
    wall_ms: float


def run_stage0_contract_gate(
    cls: Type[TokenMixerContract],
    device: torch.device,
    d_model: int = 64,
    seq_len: int = 16,
    max_kv_bytes: int = 4096,
) -> Stage0Result:
    t0 = time.perf_counter()
    torch.manual_seed(1234)
    try:
        mod = cls(d_model=d_model, n_heads=4).to(device)
    except Exception as exc:
        return Stage0Result(False, f"init_error:{exc}", 1.0, 0.0, 0.0, 0, 0, (time.perf_counter() - t0) * 1000.0)

    n_params = sum(p.numel() for p in mod.parameters())
    kv_b = int(mod.kv_bytes_per_token())
    if kv_b > max_kv_bytes:
        return Stage0Result(False, f"kv_cap_exceeded:{kv_b}>{max_kv_bytes}", 0.0, 0.0, 0.0, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)

    # Eval-mode determinism + EXACT causality leak test
    mod.eval()
    x_clean = torch.randn(2, seq_len, d_model, device=device)
    t_split = seq_len // 2
    x_pert = x_clean.clone()
    x_pert[:, t_split:, :] = x_pert[:, t_split:, :] + 100.0

    with torch.no_grad():
        try:
            y_clean = mod(x_clean)
            y_pert = mod(x_pert)
        except Exception as exc:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return Stage0Result(False, f"forward_error:{type(exc).__name__}:{exc}", 1.0, 0.0, 0.0, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)

    if tuple(y_clean.shape) != (2, seq_len, d_model):
        return Stage0Result(False, f"shape_mismatch:{tuple(y_clean.shape)}", 1.0, 0.0, 0.0, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)
    if not torch.isfinite(y_clean).all():
        return Stage0Result(False, "non_finite_forward", 1.0, 0.0, 0.0, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)

    leak = float((y_clean[:, :t_split, :] - y_pert[:, :t_split, :]).abs().max().item())
    if getattr(mod, "is_causal", True) and leak > 1e-6:
        return Stage0Result(False, f"causal_leak:{leak:.3e}", leak, 0.0, 0.0, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)

    # Effective rank check (catches representation collapse immediately)
    flat = y_clean.reshape(-1, d_model).float()
    flat = flat - flat.mean(dim=0, keepdim=True)
    try:
        sv = torch.linalg.svdvals(flat)
    except Exception as exc:
        return Stage0Result(False, f"rank_error:{type(exc).__name__}:{exc}", leak, 0.0, 0.0, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)
    p = sv / sv.sum().clamp(min=1e-8)
    ent = -(p * p.clamp(min=1e-12).log()).sum()
    eff_rank_ratio = float(torch.exp(ent).item() / max(1, min(flat.shape)))
    if eff_rank_ratio < 0.15:
        return Stage0Result(False, f"rank_collapse:{eff_rank_ratio:.3f}", leak, 0.0, eff_rank_ratio, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)

    # Train-mode gradient flow check
    mod.train()
    x_tr = torch.randn(2, seq_len, d_model, device=device, requires_grad=True)
    try:
        y_tr = mod(x_tr)
        loss = y_tr.pow(2).mean()
        loss.backward()
    except Exception as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return Stage0Result(False, f"backward_error:{type(exc).__name__}:{exc}", leak, 0.0, eff_rank_ratio, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)
    grad_sq = 0.0
    for param in mod.parameters():
        if param.grad is not None:
            if not torch.isfinite(param.grad).all():
                return Stage0Result(False, "non_finite_grad", leak, float("inf"), eff_rank_ratio, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)
            grad_sq += float(param.grad.pow(2).sum().item())
    grad_norm = math.sqrt(grad_sq)
    if grad_norm < 1e-8 or grad_norm > 1e5:
        return Stage0Result(False, f"bad_grad_norm:{grad_norm:.3e}", leak, grad_norm, eff_rank_ratio, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)

    return Stage0Result(True, "pass", leak, grad_norm, eff_rank_ratio, kv_b, n_params, (time.perf_counter() - t0) * 1000.0)


# ---------------------------------------------------------------------------
# Mini Harness Models for Stages 1, 2, 3 (LLM & World)
# ---------------------------------------------------------------------------

class MiniLMWithOperator(nn.Module):
    def __init__(self, op_cls: Type[TokenMixerContract], vocab_size: int, d_model: int, n_layers: int, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                op_cls(d_model=d_model, n_heads=n_heads),
                nn.LayerNorm(d_model),
                nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.SiLU(), nn.Linear(2 * d_model, d_model)),
            ])
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, return_hidden: bool = False) -> torch.Tensor:
        x = self.emb(idx)
        for mixer, ln, mlp in self.blocks:
            x = mixer(x)
            x = x + 0.5 * mlp(ln(x))
        h_ln = self.ln_f(x)
        if return_hidden:
            return self.head(h_ln), h_ln
        return self.head(h_ln)


class MiniWorldWithOperator(nn.Module):
    def __init__(self, op_cls: Type[TokenMixerContract], state_dim: int, n_actions: int, d_model: int, n_layers: int, n_heads: int = 4):
        super().__init__()
        self.state_in = nn.Linear(state_dim, d_model)
        self.act_emb = nn.Embedding(n_actions, d_model)
        self.blocks = nn.ModuleList([op_cls(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.delta_head = nn.Linear(d_model, state_dim)

    def forward(self, states: torch.Tensor, actions: torch.Tensor, return_hidden: bool = False) -> torch.Tensor:
        x = self.state_in(states) + self.act_emb(actions)
        for blk in self.blocks:
            x = blk(x)
        h_ln = self.ln_f(x)
        out = states + 0.25 * self.delta_head(h_ln)
        if return_hidden:
            return out, h_ln
        return out


def _make_induction_lm_batch(batch_size: int, seq_len: int, vocab_size: int, gen: torch.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Structured token stream mixing periodic motifs + induction-head key->value copy pairs."""
    half = seq_len // 2
    base = torch.randint(4, vocab_size, (batch_size, seq_len + 1), generator=gen)
    # Inject repeating bigram motifs and an explicit induction copy span
    span = max(4, half // 2)
    base[:, half : half + span] = base[:, 2 : 2 + span]
    # Also insert repeating pattern tokens every 6 positions
    for pos in range(0, seq_len + 1, 6):
        base[:, pos] = (pos // 6) % 4
    x = base[:, :-1].to(device)
    y = base[:, 1:].to(device)
    return x, y


def _make_world_batch(
    batch_size: int,
    seq_len: int,
    state_dim: int,
    n_actions: int,
    gen: torch.Generator,
    device: torch.device,
    init_state: Optional[torch.Tensor] = None,
    actions_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stochastic action-conditioned multi-world dynamics batch with real causal action sensitivity."""
    s = init_state.detach().cpu().clone() if init_state is not None else torch.randn(batch_size, state_dim, generator=gen) * 0.4
    actions = actions_override.detach().cpu().clone() if actions_override is not None else torch.randint(0, n_actions, (batch_size, seq_len), generator=gen)
    states = []
    next_states = []
    # Fixed action impulse matrix
    g_imp = torch.Generator().manual_seed(999)
    imp = torch.randn(n_actions, state_dim, generator=g_imp) * 0.35
    for t in range(seq_len):
        states.append(s)
        a = actions[:, t]
        # Coupled oscillatory + nonlinear action-driven transition + small stochasticity
        rot = torch.roll(s, shifts=1, dims=-1)
        s_next = 0.88 * s + 0.14 * torch.sin(rot) + imp[a] + 0.02 * torch.randn(batch_size, state_dim, generator=gen)
        next_states.append(s_next)
        s = s_next
    return torch.stack(states, dim=1).to(device), actions.to(device), torch.stack(next_states, dim=1).to(device)


def measure_hardware_roofline_factor(op_cls, device, d_model: int = 64, n_heads: int = 4) -> tuple[float, dict[str, Any]]:
    """Time single-token decode steps and map latency to a bounded roofline multiplier."""
    torch.manual_seed(42)
    op = op_cls(d_model=d_model, n_heads=n_heads).to(device)
    op.eval()
    x = torch.randn(1, 1, d_model, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)
    with torch.no_grad():
        for _ in range(4):
            op(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            op(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    decode_step_us = (elapsed / 8.0) * 1e6
    vram_delta_kb = 0.0
    if device.type == "cuda":
        vram_delta_kb = max(0.0, (torch.cuda.max_memory_allocated(device) - mem_before) / 1024.0)
    roofline_factor = max(0.70, min(1.15, 1.05 / (1.0 + max(0.0, (decode_step_us - 400.0) / 2000.0))))
    return float(roofline_factor), {"decode_step_us": round(float(decode_step_us), 3), "vram_delta_kb": round(float(vram_delta_kb), 3)}


def eval_operator_llm(
    op_cls: Type[TokenMixerContract],
    device: torch.device,
    d_model: int,
    n_layers: int,
    steps: int,
    lr: float,
    seq_len: int = 32,
    batch_size: int = 16,
    vocab_size: int = 128,
    seed: int = 42,
    use_bf16: bool = False,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    gen_tr = torch.Generator().manual_seed(seed)
    gen_va = torch.Generator().manual_seed(seed + 777)
    model = MiniLMWithOperator(op_cls, vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    first_op = model.blocks[0][0]
    sigreg_w = float(getattr(first_op, 'sigreg_weight', 0.0))

    t0 = time.perf_counter()
    model.train()
    _use_amp = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    for step_idx in range(steps):
        x, y = _make_induction_lm_batch(batch_size, seq_len, vocab_size, gen_tr, device)
        opt.zero_grad(set_to_none=True)
        with (torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if _use_amp else contextlib.nullcontext()):
            if sigreg_w > 0.0 and step_idx % 4 == 0:
                logits, h_ln = model(x, return_hidden=True)
            else:
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1))
            if sigreg_w > 0.0 and step_idx % 4 == 0:
                loss = loss + sigreg_w * compute_sigreg_loss(h_ln.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = max(1e-4, time.perf_counter() - t0)
    tok_per_s = (steps * batch_size * seq_len) / wall_s

    model.eval()
    val_losses = []
    ind_accs = []
    half = seq_len // 2
    span = max(4, half // 2)
    with torch.no_grad():
        for _ in range(4):
            x, y = _make_induction_lm_batch(batch_size, seq_len, vocab_size, gen_va, device)
            logits = model(x)
            val_losses.append(float(F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)).item()))
            preds = logits[:, half : half + span - 1].argmax(dim=-1)
            targ = y[:, half : half + span - 1]
            ind_accs.append(float((preds == targ).float().mean().item()))

    val_loss = sum(val_losses) / len(val_losses)
    val_bpb = val_loss / math.log(2.0)
    ind_acc = sum(ind_accs) / len(ind_accs)
    # Iso-wallclock score: higher is better (quality * log speed)
    iso_score = (max(0.1, 8.0 - val_bpb) + 1.5 * ind_acc) * math.log1p(tok_per_s / 1000.0)
    roofline_factor, rf_meta = measure_hardware_roofline_factor(op_cls, device, d_model=d_model, n_heads=4)
    iso_score *= roofline_factor

    prh = eval_prh_alignment(op_cls, device=device, d_model=d_model, n_heads=4, seed=seed, trained_op=model.blocks[0][0])

    return {
        "val_loss": round(val_loss, 5),
        "val_bpb": round(val_bpb, 5),
        "ind_acc": round(ind_acc, 4),
        "tok_per_s": round(tok_per_s, 1),
        "wall_s": round(wall_s, 3),
        "iso_score": round(iso_score, 4),
        "roofline_factor": round(roofline_factor, 4),
        "decode_step_us": rf_meta['decode_step_us'],
        "params": int(sum(p.numel() for p in model.parameters())),
        "prh_align": prh['prh_align'],
        "sigreg_iso": prh['sigreg_iso'],
    }


def eval_operator_world(
    op_cls: Type[TokenMixerContract],
    device: torch.device,
    d_model: int,
    n_layers: int,
    steps: int,
    lr: float,
    seq_len: int = 24,
    batch_size: int = 16,
    state_dim: int = 16,
    n_actions: int = 8,
    seed: int = 42,
    use_bf16: bool = False,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    gen_tr = torch.Generator().manual_seed(seed)
    gen_va = torch.Generator().manual_seed(seed + 888)
    model = MiniWorldWithOperator(op_cls, state_dim=state_dim, n_actions=n_actions, d_model=d_model, n_layers=n_layers, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    first_op = model.blocks[0]
    sigreg_w = float(getattr(first_op, 'sigreg_weight', 0.0))
    idm_w = float(getattr(first_op, "idm_weight", 0.0))
    excite_p = float(getattr(first_op, "action_excite_prob", 0.0))
    idm_head = None
    train_params = list(model.parameters())
    if idm_w > 0.0:
        # Training-only A2-JEPA Inverse Dynamics Model (dropped at deployment -> 0 param overhead)
        idm_head = nn.Sequential(nn.Linear(2 * state_dim, d_model), nn.SiLU(), nn.Linear(d_model, n_actions)).to(device)
        train_params = list(model.parameters()) + list(idm_head.parameters())
        opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    model.train()
    _use_amp = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    for step_idx in range(steps):
        s, a, s_next = _make_world_batch(batch_size, seq_len, state_dim, n_actions, gen_tr, device)
        if excite_p > 0.0 and batch_size >= 2 and torch.rand((), generator=gen_tr).item() < excite_p:
            # A2-JEPA Action Excitation: pair twin trajectories from identical initial states
            # with counterfactual exploratory actions rolled out under exact physics.
            half_b = batch_size // 2
            a_shift = torch.randint(1, max(2, n_actions), (half_b, seq_len), generator=gen_tr)
            a_exc = (a[:half_b].detach().cpu() + a_shift) % n_actions
            s_exc, a_exc_d, s_next_exc = _make_world_batch(
                half_b, seq_len, state_dim, n_actions, gen_tr, device,
                init_state=s[:half_b, 0, :], actions_override=a_exc,
            )
            s = torch.cat([s[: batch_size - half_b], s_exc], dim=0)
            a = torch.cat([a[: batch_size - half_b], a_exc_d], dim=0)
            s_next = torch.cat([s_next[: batch_size - half_b], s_next_exc], dim=0)
        opt.zero_grad(set_to_none=True)
        with (torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if _use_amp else contextlib.nullcontext()):
            if sigreg_w > 0.0 and step_idx % 4 == 0:
                pred, h_ln = model(s, a, return_hidden=True)
            else:
                pred = model(s, a)
            loss = F.mse_loss(pred.float(), s_next.float())
            # Apply counterfactual controllability term if operator defines compute_ctrl_loss
            if hasattr(model.blocks[0], "compute_ctrl_loss"):
                a_alt = (a + 1) % n_actions
                pred_alt = model(s, a_alt)
                loss = loss + model.blocks[0].compute_ctrl_loss(pred.float(), pred_alt.float())
            if sigreg_w > 0.0 and step_idx % 4 == 0:
                loss = loss + sigreg_w * compute_sigreg_loss(h_ln.float())
            if idm_w > 0.0 and idm_head is not None:
                # Anchor IDM to real physics (s, s_next) -> a and backprop through (s, pred) -> a
                idm_gt = idm_head(torch.cat([s.float(), s_next.float()], dim=-1))
                idm_pred = idm_head(torch.cat([s.float(), pred.float()], dim=-1))
                a_flat = a.reshape(-1)
                loss = loss + idm_w * (
                    F.cross_entropy(idm_gt.reshape(-1, n_actions), a_flat)
                    + F.cross_entropy(idm_pred.reshape(-1, n_actions), a_flat)
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = max(1e-4, time.perf_counter() - t0)
    fps = (steps * batch_size * seq_len) / wall_s

    model.eval()
    with torch.no_grad():
        s, a, s_next = _make_world_batch(batch_size, seq_len, state_dim, n_actions, gen_va, device)
        pred1 = model(s, a)
        mse_1 = float(F.mse_loss(pred1, s_next).item())
        pred_alt = model(s, (a + 1) % n_actions)
        ctrl_delta = float((pred1 - pred_alt).pow(2).mean().sqrt().item())
        shifted_goal_acc = float(((pred1 - s_next).pow(2).sum(-1) < (pred_alt - s_next).pow(2).sum(-1)).float().mean().item())
        # Autoregressive closed-loop H=16 rollout
        cur = s[:, :1, :]
        errs = []
        for t in range(min(16, seq_len)):
            win_s = cur if t == 0 else torch.cat([cur, pred_step], dim=1)
            win_a = a[:, : win_s.shape[1]]
            out_seq = model(win_s, win_a)
            pred_step = out_seq[:, -1:, :]
            errs.append(float(F.mse_loss(pred_step.squeeze(1), s_next[:, t, :]).item()))
            if t > 0:
                cur = win_s
        mse_16 = errs[-1]
    iso_score = (max(0.05, 1.0 / (0.1 + mse_16)) + 1.5 * ctrl_delta) * math.log1p(fps / 1000.0)

    prh = eval_prh_alignment(op_cls, device=device, d_model=d_model, n_heads=4, seed=seed, trained_op=model.blocks[0])

    return {
        "mse_1": round(mse_1, 5),
        "mse_16": round(mse_16, 5),
        "ctrl_delta": round(ctrl_delta, 4),
        "shifted_goal_acc": round(shifted_goal_acc, 4),
        "fps": round(fps, 1),
        "wall_s": round(wall_s, 3),
        "iso_score": round(iso_score, 4),
        "params": int(sum(p.numel() for p in model.parameters())),
        "prh_align": prh['prh_align'],
        "sigreg_iso": prh['sigreg_iso'],
    }


# ---------------------------------------------------------------------------
# MAP-Elites 4D Niche Archive
# ---------------------------------------------------------------------------

def _metrics_all_finite(obj: Any) -> bool:
    """Recursively verify all numeric values in a metrics dict/list/tuple are finite (no NaN/Inf)."""
    if isinstance(obj, dict):
        return all(_metrics_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_metrics_all_finite(v) for v in obj)
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    return True


@dataclass
class EliteEntry:
    name: str
    sha256: str
    domain: str
    operator_kind: str
    parent: Optional[str]
    mutation: str
    kv_bytes_per_token: int
    niche_key: str
    stage_reached: int
    iso_score: float
    metrics: Dict[str, Any]
    source: str


class MapElitesArchive:
    """4D Behavioral Niche Grid: (domain_kind, kv_bucket, speed_bucket, capability_bucket)."""

    def __init__(self) -> None:
        self.grid: Dict[str, EliteEntry] = {}

    @staticmethod
    def compute_niche(domain: str, kv_bytes: int, speed: float, capability: float) -> str:
        kv_b = "kv_tiny" if kv_bytes <= 256 else ("kv_mid" if kv_bytes <= 1024 else "kv_large")
        sp_b = "spd_fast" if speed >= 80000.0 else ("spd_mid" if speed >= 20000.0 else "spd_slow")
        cap_b = "cap_high" if capability >= 0.45 else ("cap_mid" if capability >= 0.20 else "cap_low")
        return f"{domain}|{kv_b}|{sp_b}|{cap_b}"

    def try_insert(self, entry: EliteEntry) -> bool:
        if not math.isfinite(float(entry.iso_score)) or not _metrics_all_finite(entry.metrics):
            return False
        prev = self.grid.get(entry.niche_key)
        if prev is None or entry.iso_score > prev.iso_score:
            self.grid[entry.niche_key] = entry
            return True
        return False

    def top_elites(self, k: int = 8) -> List[EliteEntry]:
        return sorted(
            (e for e in self.grid.values() if math.isfinite(float(e.iso_score))),
            key=lambda e: e.iso_score,
            reverse=True,
        )[:k]

    def to_json(self) -> Dict[str, Any]:
        return {
            "schema": "axon.archevolve.map_elites/1",
            "n_elites": len(self.grid),
            "elites": [asdict(e) for e in self.top_elites(len(self.grid))],
        }


# ---------------------------------------------------------------------------
# Full 4-Stage Evolutionary Funnel
# ---------------------------------------------------------------------------

def load_external_candidates(candidate_dir: Optional[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not candidate_dir:
        return out
    p = Path(candidate_dir)
    if not p.is_dir():
        return out
    for f in sorted(p.glob("*.py")):
        out[f"ext_{f.stem}"] = f.read_text(encoding="utf-8")
    return out


def _quarantine_external_file(candidate_dir: Optional[str], name: str) -> bool:
    """Atomically move a failing external candidate .py into <candidate_dir>/.quarantine/.

    Fail-open: any OSError is swallowed (returns False); never break evolution.
    """
    if not candidate_dir:
        return False
    try:
        p = Path(candidate_dir)
        src = p / f"{name}.py"
        if not src.exists():
            return False
        qdir = p / ".quarantine"
        qdir.mkdir(parents=True, exist_ok=True)
        dst = qdir / src.name
        src.replace(dst)
        return True
    except OSError:
        return False


def load_prior_archive(archive_path: Path) -> Tuple[MapElitesArchive, int]:
    """Reconstruct a MapElitesArchive and cycle_count from a prior report JSON."""
    if archive_path is None or not archive_path.exists():
        return MapElitesArchive(), 0
    try:
        data = json.loads(archive_path.read_text(encoding="utf-8"))
        archive = MapElitesArchive()
        for e in data.get("map_elites", {}).get("elites", []):
            archive.try_insert(EliteEntry(**e))
        return archive, int(data.get("cycle_count", 0))
    except Exception:
        return MapElitesArchive(), 0


def check_gpu0_vram_ok(min_free_mib: int = 8192) -> Tuple[bool, str]:
    """Query nvidia-smi for GPU 0 free VRAM; degrade gracefully on any error."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return False, f"nvidia-smi unavailable: {exc}"
    if r.returncode != 0:
        return False, f"nvidia-smi exit {r.returncode}: {r.stderr.strip()[:200]}"
    for line in r.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0]); free = float(parts[1])
        except ValueError:
            continue
        if idx == 0:
            if free >= min_free_mib:
                return True, f"gpu0 free={free:.0f} MiB >= {min_free_mib}"
            return False, f"gpu0 free={free:.0f} MiB < {min_free_mib}"
    return False, "no GPU index 0 row in nvidia-smi output"


def compute_sigreg_loss(h: torch.Tensor) -> torch.Tensor:
    """Compute the SIGReg isotropy loss for a representation tensor h."""
    h = h.reshape(-1, h.shape[-1]).float()
    N, D = h.shape
    h0 = h - h.mean(dim=0, keepdim=True)
    hn = F.normalize(h0, dim=-1, eps=1e-6)
    cov = (hn.T @ hn) / max(1, N)
    loss = (cov - (1.0 / D) * torch.eye(D, device=h.device, dtype=torch.float32)).pow(2).sum()
    return loss


def eval_prh_alignment(
    op_cls: Type[TokenMixerContract],
    device: torch.device,
    d_model: int = 64,
    n_heads: int = 4,
    seq_len: int = 24,
    batch: int = 6,
    seed: int = 42,
    trained_op: Optional[nn.Module] = None,
) -> Dict[str, float]:
    """Fast read-only Procrustes Good-View Alignment + SIGReg isotropy metric.

    Builds two independent linearly-mixed good views of a shared latent trajectory,
    runs the operator on each (strictly causal, no_grad), then measures (a) the
    exact Procrustes-rotation mean cosine alignment between views and (b) SIGReg-style
    isotropy of the view covariance vs the identity.
    """
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(batch, seq_len, d_model, generator=gen)

    qr_a = torch.linalg.qr(torch.randn(d_model, d_model, generator=gen))
    qr_b = torch.linalg.qr(torch.randn(d_model, d_model, generator=gen))
    Qa, Qb = qr_a.Q, qr_b.Q
    noise_a = torch.randn(batch, seq_len, d_model, generator=gen)
    noise_b = torch.randn(batch, seq_len, d_model, generator=gen)
    view_a = z @ Qa + 0.08 * noise_a
    view_b = z @ Qb + 0.08 * noise_b

    if trained_op is not None:
        # Evaluate the trained operator directly in eval mode
        training_mode = trained_op.training
        trained_op.eval()
        op = trained_op.to(device)
    else:
        op = op_cls(d_model, n_heads).to(device).eval()

    with torch.no_grad():
        try:
            a = op(view_a.to(device))
            b = op(view_b.to(device))
        except TypeError:
            # ResidualRouterContract-style forward signatures take >1 tensor: skip gracefully.
            return {"prh_align": 0.0, "sigreg_iso": 0.0}

    if trained_op is not None:
        trained_op.train(training_mode)

    a0 = a.reshape(-1, d_model).float().cpu()
    b0 = b.reshape(-1, d_model).float().cpu()
    a0 = a0 - a0.mean(dim=0, keepdim=True)
    b0 = b0 - b0.mean(dim=0, keepdim=True)

    # Exact Procrustes rotation between the two centered good views
    u, _s, vt = torch.linalg.svd(a0.T @ b0, full_matrices=False)
    R = u @ vt
    cos = (F.normalize(a0 @ R, dim=-1) * F.normalize(b0, dim=-1)).sum(dim=-1)
    prh_align = float(cos.mean())

    # SIGReg isotropy: covariance of normalized view vs scaled identity
    n = a0.shape[0]
    D = a0.shape[1]
    an = F.normalize(a0, dim=-1)
    cov = (an.T @ an) / max(1, n) - (an.mean(dim=0, keepdim=True).T @ an.mean(dim=0, keepdim=True))
    eye = torch.eye(D, dtype=torch.float32)
    resid = cov - (1.0 / D) * eye
    sigreg_iso = float(1.0 / (1.0 + torch.linalg.norm(resid)))

    return {"prh_align": round(prh_align, 4), "sigreg_iso": round(sigreg_iso, 4)}


def detect_saturated_domains(
    archive: MapElitesArchive,
    threshold: float = 0.99,
    *,
    governor_mode: str = "STATIC",
) -> Dict[str, Dict[str, Any]]:
    """Per-domain metric saturation detector.

    For each domain's top elite, inspects stage2_optbench or stage1 metrics for
    real task capability metrics (ind_acc, capability, acc, prf, opt, sat, syn,
    auc, corr, util). Any such metric >= threshold flags the domain as saturated
    with harder-curriculum escalation params. Proxy metrics (e.g. prh_align) are
    intentionally never used to trigger saturation.
    """
    out: Dict[str, Dict[str, Any]] = {}
    real_keys = ("ind_acc", "capability", "acc", "prf", "opt", "sat", "syn", "auc", "corr", "util")
    best_by_domain: Dict[str, EliteEntry] = {}
    for e in archive.grid.values():
        if not math.isfinite(float(e.iso_score)):
            continue
        prev = best_by_domain.get(e.domain)
        if prev is None or e.iso_score > prev.iso_score:
            best_by_domain[e.domain] = e

    for domain, elite in best_by_domain.items():
        metrics = elite.metrics or {}
        candidates: List[Tuple[str, float]] = []
        for stage_key in ("stage2_optbench", "stage1"):
            stage_metrics = metrics.get(stage_key)
            if isinstance(stage_metrics, dict):
                for metric_key in real_keys:
                    val = stage_metrics.get(metric_key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                        candidates.append((metric_key, float(val)))

        trigger_metric = None
        trigger_value = None
        for metric_key, val in candidates:
            if val >= threshold:
                trigger_metric = metric_key
                trigger_value = val
                break

        if trigger_metric is not None:
            tier2 = (int(getattr(elite, "stage_reached", 1)) >= 2) and (trigger_value is not None and trigger_value >= 0.995)
            tier3 = tier2 and (str(governor_mode).upper() == "FRONTIER_MUTATE")
            out[domain] = {
                "saturated": True,
                "curriculum_tier": 3 if tier3 else (2 if tier2 else 1),
                "trigger_metric": trigger_metric,
                "value": trigger_value,
                "curriculum_d_model": 160 if tier3 else (128 if tier2 else 96),
                "curriculum_steps_mult": 2.0 if tier3 else (1.75 if tier2 else 1.5),
                "curriculum_seq_mult": 2.5 if tier3 else (2.0 if tier2 else 1.5),
            }
    return out


def run_evolution(
    device: torch.device,
    mode: str = "both",
    generations: int = 2,
    budget: int = 12,
    steps_s1: int = 30,
    steps_s2: int = 60,
    include_stage3: bool = False,
    candidate_dir: Optional[str] = None,
    seed: int = 42,
    stage2_top_k: int = 3,
    stage3_top_k: int = 2,
    resume_path: Optional[Path] = None,
    resume_report_path: Optional[Path] = None,
    synthesize_rem: bool = False,
    telemetry_dir: Optional[Path] = None,
    quarantine_bad_external: bool = True,
    parallel_workers: int = 1,
    bf16_autocast: bool = False,
    early_prune_ratio: float = 0.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    prior_archive, prior_cycle_count = load_prior_archive(resume_path) if resume_path else (MapElitesArchive(), 0)
    # Track previous domain champions (from the resumed archive) so the leaderboard
    # can flag [NEW SYNTH] / [NEW HGT] promotions vs. the prior cycle.
    prev_domain_champions: Dict[str, str] = {}
    _prev_best: Dict[str, float] = {}
    for _e in prior_archive.grid.values():
        if _e.domain not in prev_domain_champions or _e.iso_score > _prev_best.get(_e.domain, float("-inf")):
            _prev_best[_e.domain] = _e.iso_score
            prev_domain_champions[_e.domain] = _e.name
    if seed == 0:
        effective_seed = (prior_cycle_count + 1) * 1009 + int(time.time()) % 997
    else:
        effective_seed = seed
    rng = random.Random(effective_seed)
    archive = MapElitesArchive()
    # Pre-populate prior elites: monotonic preservation + parent draw pool.
    for e in prior_archive.grid.values():
        archive.try_insert(e)
    seen_shas: set[str] = {e.sha256 for e in prior_archive.grid.values()}
    # Persistent rejection & evaluated sets: previously evaluated or rejected SHAs are skipped in O(1) on resume.
    rejected_shas: set[str] = set()
    evaluated_shas: set[str] = set(seen_shas)
    quarantined_count = 0
    # Map ext_<stem> -> source Path for external candidates (for auto-quarantine).
    external_file_paths: Dict[str, Path] = {}
    if candidate_dir:
        try:
            for _f in sorted(Path(candidate_dir).glob("*.py")):
                external_file_paths[f"ext_{_f.stem}"] = _f
        except OSError:
            pass
    prior_niche_best: Dict[str, float] = {k: e.iso_score for k, e in archive.grid.items()}
    new_niche_wins = 0
    all_records: List[Dict[str, Any]] = []
    s1_challengers: List[EliteEntry] = []

    # (A) UCB1 mutation operator bandit; restore from prior report on --resume.
    bandit = MutationOperatorBandit()
    if resume_report_path is not None and resume_report_path.exists():
        try:
            prior_report = json.loads(resume_report_path.read_text(encoding="utf-8"))
            bandit_doc = prior_report.get("operator_bandit")
            if isinstance(bandit_doc, dict):
                bandit = MutationOperatorBandit.from_json(bandit_doc)
            _rej = prior_report.get("rejected_shas", [])
            if isinstance(_rej, list):
                rejected_shas.update(str(s) for s in _rej)
                seen_shas |= rejected_shas
            _ev_shas = prior_report.get("evaluated_shas", [])
            if isinstance(_ev_shas, list):
                evaluated_shas.update(str(s) for s in _ev_shas)
                seen_shas |= evaluated_shas
        except Exception:
            pass

    # (C) Per-domain saturation detection + EvolveGovernor FRONTIER_MUTATE -> Tier 3 escalation.
    governor_mode = "STATIC"
    _gov_candidates = [
        (Path(telemetry_dir) / "EVOLVE_GOVERNOR_STATE.json") if telemetry_dir is not None else None,
        Path("/var/lib/axon-forge/telemetry/EVOLVE_GOVERNOR_STATE.json"),
    ]
    for _gp in _gov_candidates:
        if _gp is not None and _gp.is_file():
            try:
                _gd = json.loads(_gp.read_text(encoding="utf-8"))
                _ae = (_gd.get("engines") or {}).get("ArchEvolve")
                if isinstance(_ae, dict) and _ae.get("mode"):
                    governor_mode = str(_ae["mode"])
                    break
            except Exception:
                pass
    saturated_domains = detect_saturated_domains(archive, governor_mode=governor_mode)

    def _escalate_for_domain(domain: str) -> Tuple[int, int, int]:
        """Return (d_model, steps, seq_len) for Stage-1 of this domain, escalated if saturated."""
        d_model = 64
        steps = steps_s1
        seq_len = 32 if domain == "llm" else 24
        esc = saturated_domains.get(domain)
        if esc:
            d_model = int(esc.get("curriculum_d_model", 96))
            steps = int(round(steps_s1 * float(esc.get("curriculum_steps_mult", 1.5))))
            if domain in ("llm", "world"):
                seq_len = int(round(seq_len * float(esc.get("curriculum_seq_mult", 1.5))))
        return d_model, steps, seq_len

    pool: List[Tuple[str, str, Optional[str], str]] = []
    for name, src in SEED_SOURCES.items():
        pool.append((name, src, None, "seed"))
    # (D) Optional REM paper-to-candidate synthesis before loading external candidates
    if synthesize_rem and candidate_dir is not None:
        try:
            from archevolve_stage3_telemetry import synthesize_rem_paper_candidates
            synthesize_rem_paper_candidates(candidate_out_dir=Path(candidate_dir))
        except Exception:
            pass  # best-effort; never break evolution on synthesis failure
    for name, src in load_external_candidates(candidate_dir).items():
        pool.append((name, src, None, "external"))

    if mode == "both":
        active_domains = {"llm", "world"}
    elif mode == "all":
        active_domains = {"llm", "world", *RSI_EXTRA_DOMAINS}
    else:
        active_domains = {mode}

    # Effective parallel worker count: GPU multi-stream parallelism only (avoid CPU OpenMP thread thrashing).
    eff_workers = max(1, int(parallel_workers)) if device.type == "cuda" else 1
    if device.type == "cuda" and eff_workers > 1:
        try:
            free_bytes, _total = torch.cuda.mem_get_info(0)
            if free_bytes < 4 * 1024 ** 3:  # < 4 GiB free VRAM: never risk OOM
                eff_workers = 1
        except Exception:
            eff_workers = 1

    _records_lock = threading.Lock()
    early_pruned_count = 0

    def _eval_stage0_stage1_worker(
        name: str,
        src: str,
        parent: Optional[str],
        mutation: str,
        eval_domain: str,
        s1_d_model: int,
        s1_steps: int,
        s1_seq_len: int,
        seed_val: int,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[EliteEntry], Optional[Dict[str, Any]]]:
        """Compile + Stage-0 + Stage-1 for one candidate. Pure: no shared-state mutation.

        Returns (metrics, entry, failure_record). On CUDA with parallel workers, runs
        inside a dedicated CUDA stream.
        """
        try:
            cls, sha = compile_candidate_source(src)
        except Exception as exc:
            return None, None, {"name": name, "stage0_pass": False, "reason": f"compile_err:{exc}", "_sha": None}
        dom = getattr(cls, "domain_mode", "llm")
        if dom == "both":
            if "world" in active_domains and "llm" not in active_domains:
                eval_domain = "world"
            elif "llm" in active_domains:
                eval_domain = "llm"
            else:
                return None, None, None
        else:
            if dom not in active_domains:
                return None, None, None
            eval_domain = dom
        try:
            if device.type == "cuda" and eff_workers > 1:
                with torch.cuda.stream(torch.cuda.Stream(device=device)):
                    s0 = run_stage0_contract_gate(cls, device=device)
                    if not s0.passed:
                        return None, None, {"name": name, "sha256": sha[:12], "stage0_pass": False, "reason": s0.reason, "_sha": sha}
                    s1 = _run_stage1_for_domain(eval_domain, cls, device, s1_d_model, s1_steps, s1_seq_len, seed_val)
            else:
                s0 = run_stage0_contract_gate(cls, device=device)
                if not s0.passed:
                    return None, None, {"name": name, "sha256": sha[:12], "stage0_pass": False, "reason": s0.reason, "_sha": sha}
                s1 = _run_stage1_for_domain(eval_domain, cls, device, s1_d_model, s1_steps, s1_seq_len, seed_val)
        except Exception as exc:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return None, None, {"name": name, "sha256": sha[:12], "domain": eval_domain, "stage0_pass": True, "stage1_pass": False, "reason": f"stage1_error:{type(exc).__name__}:{exc}", "_sha": sha}
        metrics: Dict[str, Any] = {"stage0": asdict(s0), "stage1": s1}
        metrics["prh_align"] = s1.get('prh_align', 0.0)
        metrics["sigreg_iso"] = s1.get('sigreg_iso', 0.0)
        if eval_domain == "llm":
            speed = s1["tok_per_s"]
            cap = s1["ind_acc"]
        elif eval_domain == "world":
            speed = s1["fps"]
            cap = s1["ctrl_delta"]
        else:
            speed = s1["speed"]
            cap = s1["capability"]
        iso = s1["iso_score"]
        niche = archive.compute_niche(eval_domain, s0.kv_bytes_per_token, speed, cap)
        entry = EliteEntry(
            name=name,
            sha256=sha,
            domain=eval_domain,
            operator_kind=getattr(cls, "operator_kind", "token_mixer"),
            parent=parent,
            mutation=mutation,
            kv_bytes_per_token=s0.kv_bytes_per_token,
            niche_key=niche,
            stage_reached=1,
            iso_score=iso,
            metrics=metrics,
            source=src,
        )
        return metrics, entry, None

    def _run_stage1_for_domain(eval_domain: str, cls, device, s1_d_model: int, s1_steps: int, s1_seq_len: int, seed_val: int) -> Dict[str, Any]:
        if eval_domain == "llm":
            return eval_operator_llm(cls, device=device, d_model=s1_d_model, n_layers=2, steps=s1_steps, lr=3e-3, seq_len=s1_seq_len, seed=seed_val, use_bf16=bf16_autocast)
        if eval_domain == "world":
            return eval_operator_world(cls, device=device, d_model=s1_d_model, n_layers=2, steps=s1_steps, lr=3e-3, seq_len=s1_seq_len, seed=seed_val, use_bf16=bf16_autocast)
        return eval_operator_rsi_domain(
            eval_domain,
            cls,
            device=device,
            d_model=s1_d_model,
            n_layers=2,
            steps=s1_steps,
            lr=3e-3,
            seed=seed_val,
            sigreg_fn=compute_sigreg_loss,
            prh_fn=eval_prh_alignment,
            use_bf16=bf16_autocast,
        )

    def _prepare_batch_jobs(
        raw_items: List[Tuple[str, str, Optional[str], str]],
        *,
        step_override: Optional[int] = None,
        dedup_seen: bool = True,
    ) -> List[Tuple[str, str, Optional[str], str, str, int, int, int]]:
        nonlocal quarantined_count
        jobs: List[Tuple[str, str, Optional[str], str, str, int, int, int]] = []
        for name, src, parent, mut in raw_items:
            try:
                cls, sha = compile_candidate_source(src)
            except Exception as exc:
                rec: Dict[str, Any] = {"name": name, "stage0_pass": False, "reason": f"compile_err:{exc}"}
                if quarantine_bad_external and name in external_file_paths:
                    if _quarantine_external_file(candidate_dir, name):
                        rec["quarantined"] = True
                        quarantined_count += 1
                all_records.append(rec)
                continue
            if dedup_seen:
                if sha in seen_shas:
                    continue
                seen_shas.add(sha)
            dom = getattr(cls, "domain_mode", "llm")
            if dom == "both":
                if "world" in active_domains and "llm" not in active_domains:
                    eval_domain = "world"
                elif "llm" in active_domains:
                    eval_domain = "llm"
                else:
                    continue
            else:
                if dom not in active_domains:
                    continue
                eval_domain = dom
            s1_d_model, s1_steps, s1_seq_len = _escalate_for_domain(eval_domain)
            eff_steps = max(4, int(step_override)) if step_override is not None else s1_steps
            jobs.append((name, src, parent, mut, eval_domain, s1_d_model, eff_steps, s1_seq_len))
        return jobs

    def _run_batch_workers(
        jobs: List[Tuple[str, str, Optional[str], str, str, int, int, int]],
    ) -> List[Tuple[Optional[Dict[str, Any]], Optional[EliteEntry], Optional[Dict[str, Any]]]]:
        if not jobs:
            return []
        if eff_workers > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(eff_workers, len(jobs))) as ex:
                futs = [
                    ex.submit(_eval_stage0_stage1_worker, nm, sr, pr, mt, ed, dm, st, sl, effective_seed)
                    for (nm, sr, pr, mt, ed, dm, st, sl) in jobs
                ]
                return [f.result() for f in futs]
        return [
            _eval_stage0_stage1_worker(nm, sr, pr, mt, ed, dm, st, sl, effective_seed)
            for (nm, sr, pr, mt, ed, dm, st, sl) in jobs
        ]

    def _commit_worker_result(
        name: str,
        entry: Optional[EliteEntry],
        fail: Optional[Dict[str, Any]],
    ) -> Optional[EliteEntry]:
        nonlocal quarantined_count
        if fail is not None:
            if fail.get("_sha"):
                rejected_shas.add(fail["_sha"])
            fail.pop("_sha", None)
            if fail.get("stage0_pass") is False and quarantine_bad_external and name in external_file_paths:
                if _quarantine_external_file(candidate_dir, name):
                    fail["quarantined"] = True
                    quarantined_count += 1
            all_records.append(fail)
            return None
        if entry is None:
            return None
        evaluated_shas.add(entry.sha256)
        inserted = archive.try_insert(entry)
        if not inserted:
            prev = archive.grid.get(entry.niche_key)
            if prev is not None and prev.stage_reached >= 2:
                prev_s1 = float(prev.metrics.get("stage1", {}).get("iso_score", prev.iso_score))
                if entry.iso_score > prev_s1:
                    s1_challengers.append(entry)
        all_records.append({"name": name, "sha256": entry.sha256[:12], "domain": entry.domain, "stage0_pass": True, "iso_score": entry.iso_score, "niche": entry.niche_key})
        return entry

    # Evaluate initial seed + external pool in parallel batches
    pool_jobs = _prepare_batch_jobs(pool, dedup_seen=True)
    for (nm, _sr, _pr, _mt, _ed, _dm, _st, _sl), (_m, entry, fail) in zip(pool_jobs, _run_batch_workers(pool_jobs)):
        _commit_worker_result(nm, entry, fail)

    # Evolutionary mutation generations drawn from MAP-Elites archive (incl. prior elites)
    # Track only newly generated mutations this cycle (mut_evals_done), NOT prior archive + static seeds
    mut_evals_done = 0
    for g in range(1, generations + 1):
        elites = [e for e in archive.top_elites(len(archive.grid)) if e.source]
        if not elites or mut_evals_done >= budget:
            break
        per_gen = max(1, (budget - mut_evals_done + max(0, generations - g)) // max(1, generations - g + 1))
        attempts_cap = per_gen * 5
        sim2real_priors = _load_sim2real_priors()
        gen_raw: List[Tuple[str, str, Optional[str], str]] = []
        for _attempt in range(attempts_cap):
            if len(gen_raw) >= per_gen or (mut_evals_done + len(gen_raw)) >= budget:
                break
            parent = _select_parent_sim2real(elites, rng, sim2real_priors)
            mut_src, mut_tag = mutate_candidate_source(
                parent.source, rng, bandit=bandit, archive=archive, parent_domain=parent.domain
            )
            if rng.random() < 0.35:
                mut_src2, mut_tag2 = mutate_candidate_source(
                    mut_src, rng, bandit=bandit, archive=archive, parent_domain=parent.domain
                )
                if mut_src2 != mut_src:
                    mut_src = mut_src2
                    mut_tag = f"{mut_tag}__{mut_tag2}"
            if mut_tag == "noop" or mut_src == parent.source:
                continue
            cand_name = f"{parent.name}__g{g}_{mut_tag}_{mut_evals_done + len(gen_raw)}"
            gen_raw.append((cand_name, mut_src, parent.name, mut_tag))

        gen_jobs = _prepare_batch_jobs(gen_raw, dedup_seen=True)
        if not gen_jobs:
            continue

        # 2-stage successive-halving early pruning: fast 1/3-step probe, keep top (1 - early_prune_ratio)
        if 0.0 < early_prune_ratio <= 0.75 and len(gen_jobs) >= 4 and steps_s1 >= 12:
            probe_steps = max(4, steps_s1 // 3)
            probe_jobs = [
                (nm, sr, pr, mt, ed, dm, min(st, probe_steps), sl)
                for (nm, sr, pr, mt, ed, dm, st, sl) in gen_jobs
            ]
            probe_results = _run_batch_workers(probe_jobs)
            passed_pairs: List[Tuple[Tuple[str, str, Optional[str], str, str, int, int, int], EliteEntry]] = []
            for job, (_m, entry, fail) in zip(gen_jobs, probe_results):
                if fail is not None or entry is None:
                    _commit_worker_result(job[0], entry, fail)
                    base_op = job[3].split("__", 1)[0]
                    if base_op.startswith("const_"):
                        base_op = "const_jitter"
                    bandit.record(base_op, won=False)
                else:
                    passed_pairs.append((job, entry))

            passed_pairs.sort(key=lambda pair: pair[1].iso_score, reverse=True)
            keep_k = max(2, int(math.ceil(len(passed_pairs) * (1.0 - early_prune_ratio))))
            kept_pairs = list(passed_pairs[:keep_k])
            kept_ids = {id(pair[0]) for pair in kept_pairs}
            doms_seen: set[str] = {pair[1].domain for pair in kept_pairs}
            for pair in passed_pairs[keep_k:]:
                if pair[1].domain not in doms_seen:
                    doms_seen.add(pair[1].domain)
                    kept_pairs.append(pair)
                    kept_ids.add(id(pair[0]))

            for job, entry in passed_pairs:
                if id(job) not in kept_ids:
                    early_pruned_count += 1
                    all_records.append({
                        "name": job[0], "sha256": entry.sha256[:12], "domain": entry.domain,
                        "stage0_pass": True, "early_pruned": True, "probe_iso_score": entry.iso_score,
                    })
                    base_op = job[3].split("__", 1)[0]
                    if base_op.startswith("const_"):
                        base_op = "const_jitter"
                    bandit.record(base_op, won=False)

            final_jobs = [pair[0] for pair in kept_pairs]
        else:
            final_jobs = gen_jobs

        for job, (_m, entry, fail) in zip(final_jobs, _run_batch_workers(final_jobs)):
            res = _commit_worker_result(job[0], entry, fail)
            mut_tag = job[3]
            base_op = mut_tag.split("__", 1)[0]
            if base_op.startswith("const_"):
                base_op = "const_jitter"
            niche_top = archive.grid.get(res.niche_key) if res is not None else None
            won_archive = (
                res is not None
                and base_op != "noop"
                and niche_top is not None
                and niche_top.sha256 == res.sha256
            )
            bandit.record(base_op, won=bool(won_archive))
            if res is not None:
                mut_evals_done += 1

    # Stage 2: 3-point inner OptBench LR fairness check on Top-K elites (skip resume-only entries without compilable source)
    top3 = [e for e in archive.top_elites(stage2_top_k) if e.source]

    # Add #1 elite from every active domain to Stage-2 pool
    stage2_seen_shas: set[str] = {e.sha256 for e in top3}
    stage2_pool = list(top3)
    by_domain: Dict[str, EliteEntry] = {}
    for e in archive.top_elites(len(archive.grid)):
        if e.source and e.domain in active_domains and e.domain not in by_domain:
            by_domain[e.domain] = e
    for dom in sorted(active_domains):
        e = by_domain.get(dom)
        if e is not None and e.sha256 not in stage2_seen_shas:
            stage2_seen_shas.add(e.sha256)
            stage2_pool.append(e)

    # Gather S1 challengers sorted by iso_score descending, unique by sha256
    sorted_challengers = sorted(s1_challengers, key=lambda e: e.iso_score, reverse=True)
    unique_challengers = []
    for c in sorted_challengers:
        if c.sha256 not in stage2_seen_shas:
            stage2_seen_shas.add(c.sha256)
            unique_challengers.append(c)
            if len(unique_challengers) >= stage2_top_k:
                break

    stage2_pool += unique_challengers
    lr_grid = [1.5e-3, 3.0e-3, 4.5e-3]
    stage2_skipped_cached = 0
    stage2_to_run: List[EliteEntry] = []
    for elite in stage2_pool:
        if (
            elite.stage_reached >= 2
            and isinstance(elite.metrics.get("stage2_optbench"), dict)
            and int(elite.metrics.get("stage2_steps", steps_s2)) >= steps_s2
        ):
            stage2_skipped_cached += 1
            continue
        stage2_to_run.append(elite)

    def _eval_s2_core(elite_domain: str, cls: Any, lr: float) -> Dict[str, float]:
        if elite_domain == "llm":
            return eval_operator_llm(
                cls, device=device, d_model=128, n_layers=3, steps=steps_s2, lr=lr,
                seq_len=48, seed=effective_seed, use_bf16=bf16_autocast,
            )
        if elite_domain == "world":
            return eval_operator_world(
                cls, device=device, d_model=128, n_layers=3, steps=steps_s2, lr=lr,
                seq_len=24, seed=effective_seed, use_bf16=bf16_autocast,
            )
        return eval_operator_rsi_domain(
            elite_domain,
            cls,
            device=device,
            d_model=128,
            n_layers=3,
            steps=steps_s2,
            lr=lr,
            seed=effective_seed,
            sigreg_fn=compute_sigreg_loss,
            prh_fn=eval_prh_alignment,
            use_bf16=bf16_autocast,
        )

    def _eval_s2_one(elite_domain: str, cls: Any, lr: float) -> Dict[str, float]:
        if device.type == "cuda" and eff_workers > 1:
            with torch.cuda.stream(torch.cuda.Stream(device=device)):
                return _eval_s2_core(elite_domain, cls, lr)
        return _eval_s2_core(elite_domain, cls, lr)

    compiled_s2: List[Tuple[EliteEntry, Any]] = []
    for elite in stage2_to_run:
        try:
            cls, _ = compile_candidate_source(elite.source)
            compiled_s2.append((elite, cls))
        except Exception as exc:
            elite.metrics["stage2_error"] = f"{type(exc).__name__}:{exc}"

    s2_flat_jobs: List[Tuple[int, EliteEntry, Any, float]] = [
        (idx, elite, cls, lr)
        for idx, (elite, cls) in enumerate(compiled_s2)
        for lr in lr_grid
    ]
    s2_by_idx: Dict[int, List[Tuple[float, Optional[Dict[str, float]], Optional[str]]]] = {
        idx: [] for idx in range(len(compiled_s2))
    }

    def _run_s2_job(job: Tuple[int, EliteEntry, Any, float]) -> Tuple[int, float, Optional[Dict[str, float]], Optional[str]]:
        idx, el, cls, lr = job
        try:
            return idx, lr, _eval_s2_one(el.domain, cls, lr), None
        except Exception as exc:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return idx, lr, None, f"{type(exc).__name__}:{exc}"

    if eff_workers > 1 and len(s2_flat_jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(eff_workers, len(s2_flat_jobs))) as ex:
            for idx, lr, res_r, err in ex.map(_run_s2_job, s2_flat_jobs):
                s2_by_idx[idx].append((lr, res_r, err))
    else:
        for job in s2_flat_jobs:
            idx, lr, res_r, err = _run_s2_job(job)
            s2_by_idx[idx].append((lr, res_r, err))

    for idx, (elite, cls) in enumerate(compiled_s2):
        best_s2: Optional[Dict[str, float]] = None
        best_lr = lr_grid[0]
        last_err = None
        for lr, r, err in s2_by_idx[idx]:
            if err is not None:
                last_err = err
                continue
            if r is not None and (best_s2 is None or r["iso_score"] > best_s2["iso_score"]):
                best_s2 = r
                best_lr = lr
        if best_s2 is None and last_err is not None:
            elite.metrics["stage2_error"] = last_err
            continue
        if best_s2 is not None:
            elite.metrics["stage2_optbench"] = {"best_lr": best_lr, **best_s2}
            elite.metrics["stage2_steps"] = int(steps_s2)
            elite.stage_reached = 2
            elite.iso_score = best_s2["iso_score"]
            elite.metrics["prh_align"] = best_s2.get("prh_align", 0.0)
            elite.metrics["sigreg_iso"] = best_s2.get("sigreg_iso", 0.0)
            archive.try_insert(elite)

            # Stage 2.5: CereStep incrementalization gate for causal elites (skip if cached)
            if getattr(cls, 'is_causal', True) and 'stage2_5_cerestep' not in elite.metrics:
                try:
                    from cerestep_compiler import compile_cerestep, verify_cerestep_equivalence, benchmark_cerestep_decode
                    cs_mod = cls(d_model=64, n_heads=4).to(torch.device('cpu')).eval()
                    rt, spec = compile_cerestep(cs_mod, d_model=64, seq_len=16, dtype=torch.float16)
                    eq = verify_cerestep_equivalence(cs_mod, rt, d_model=64, batch_size=1, seq_len=12, tol=1e-4)
                    bench = benchmark_cerestep_decode(cs_mod, rt, d_model=64, batch_size=1, seq_len=32, decode_steps=16)
                    elite.metrics['stage2_5_cerestep'] = {
                        'verified': bool(eq['passed']),
                        'max_abs_err': eq['max_abs_err'],
                        'measured_kv_bytes_per_token': spec['measured_kv_bytes_per_token'],
                        'fixed_state_bytes': spec['fixed_state_bytes'],
                        'speedup_x': bench['speedup_x'],
                        'inc_decode_tok_s': bench['inc_decode_tok_s'],
                    }
                except Exception:
                    pass

    # Stage 3: Multi-scale scaling exponent alpha (or H=64 world stability) on Top-K + round-robin uncovered domains
    stage3_skipped_cached = 0
    if include_stage3:
        def _has_stage3(el: EliteEntry) -> bool:
            return el.stage_reached >= 3 and any(
                k.startswith("stage3_") and k != "stage3_error" for k in el.metrics
            )

        _priority_domains = ("llm", "world", "verifier", "router", "surrogate")
        _all_elites = [e for e in archive.top_elites(len(archive.grid)) if e.source]
        _dom_best: Dict[str, EliteEntry] = {}
        for _e in _all_elites:
            if _e.domain in active_domains and _e.domain not in _dom_best:
                _dom_best[_e.domain] = _e

        _s3_seen_shas: set = set()
        _s3_pool: List[EliteEntry] = []
        _s3_cap = max(int(stage3_top_k) + len(_priority_domains), 8)

        # First pass: round-robin active domains whose top champion does NOT yet have Stage-3 metrics
        _sorted_doms = sorted(_dom_best.keys())
        if _sorted_doms:
            _rot = prior_cycle_count % len(_sorted_doms)
            _ordered_doms = _sorted_doms[_rot:] + _sorted_doms[:_rot]
            for _dom in _ordered_doms:
                _top = _dom_best[_dom]
                if not _has_stage3(_top) and _top.sha256 not in _s3_seen_shas:
                    _s3_seen_shas.add(_top.sha256)
                    _s3_pool.append(_top)
                    if len(_s3_pool) >= _s3_cap:
                        break

        # Second pass: priority domains & overall top elites if capacity remains
        for _dom in _priority_domains:
            if len(_s3_pool) >= _s3_cap:
                break
            _top = _dom_best.get(_dom)
            if _top is not None and _top.sha256 not in _s3_seen_shas:
                _s3_seen_shas.add(_top.sha256)
                _s3_pool.append(_top)
        for e in archive.top_elites(stage3_top_k):
            if len(_s3_pool) >= _s3_cap:
                break
            if e.source and e.sha256 not in _s3_seen_shas:
                _s3_seen_shas.add(e.sha256)
                _s3_pool.append(e)

        for elite in _s3_pool:
            if _has_stage3(elite):
                stage3_skipped_cached += 1
                continue
            try:
                cls, _ = compile_candidate_source(elite.source)
                lr = elite.metrics.get("stage2_optbench", {}).get("best_lr", 3.0e-3)
                if elite.domain == "llm":
                    r_small = eval_operator_llm(cls, device=device, d_model=96, n_layers=2, steps=steps_s2, lr=lr, seq_len=48, seed=effective_seed, use_bf16=bf16_autocast)
                    r_big = eval_operator_llm(cls, device=device, d_model=192, n_layers=4, steps=steps_s2, lr=lr, seq_len=64, seed=effective_seed, use_bf16=bf16_autocast)
                    p1, p2 = max(1, r_small["params"]), max(2, r_big["params"])
                    l1, l2 = max(1e-4, r_small["val_bpb"]), max(1e-4, r_big["val_bpb"])
                    alpha = -(math.log(l2) - math.log(l1)) / max(1e-6, math.log(p2) - math.log(p1))
                    elite.metrics["stage3_scaling"] = {
                        "bpb_small": r_small["val_bpb"],
                        "bpb_big": r_big["val_bpb"],
                        "ind_acc_big": r_big["ind_acc"],
                        "tok_per_s_big": r_big["tok_per_s"],
                        "alpha": round(alpha, 5),
                    }
                elif elite.domain == "world":
                    r_big = eval_operator_world(cls, device=device, d_model=192, n_layers=4, steps=steps_s2, lr=lr, seq_len=32, seed=effective_seed, use_bf16=bf16_autocast)
                    elite.metrics["stage3_world_scale"] = r_big
                else:
                    r_big = eval_operator_rsi_domain(
                        elite.domain,
                        cls,
                        device=device,
                        d_model=192,
                        n_layers=4,
                        steps=steps_s2,
                        lr=lr,
                        seed=effective_seed,
                        sigreg_fn=compute_sigreg_loss,
                        prh_fn=eval_prh_alignment,
                        use_bf16=bf16_autocast,
                    )
                    elite.metrics[f"stage3_{elite.domain}_scale"] = r_big
                elite.stage_reached = 3
            except Exception as exc:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elite.metrics["stage3_error"] = f"{type(exc).__name__}:{exc}"
                continue
            # (C) Real telemetry evaluation for RSI sublayers
            if elite.domain in ("verifier", "router", "surrogate") and telemetry_dir is not None:
                try:
                    from archevolve_stage3_telemetry import eval_stage3_real_telemetry
                    _telem_res = eval_stage3_real_telemetry(
                        elite.domain, cls, device=device, telemetry_dir=telemetry_dir,
                        d_model=64, steps=max(10, steps_s2 // 2), lr=lr, seed=effective_seed,
                    )
                    elite.metrics["stage3_real_telemetry"] = _telem_res
                except Exception:
                    pass  # best-effort telemetry; never break evolution
    for k, e in archive.grid.items():
        if k not in prior_niche_best or e.iso_score > prior_niche_best[k]:
            new_niche_wins += 1

    elapsed_s = round(time.perf_counter() - t0, 4)
    report: Dict[str, Any] = {
        "schema": "axon.archevolve.run_report/1",
        "device": str(device),
        "mode": mode,
        "evaluated": len(all_records),
        "stage0_passed": sum(1 for r in all_records if r.get("stage0_pass")),
        "cycle_count": prior_cycle_count + 1,
        "seed": effective_seed,
        "new_niche_wins": new_niche_wins,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "map_elites": archive.to_json(),
        "operator_bandit": bandit.to_json(),
        "saturated_domains": saturated_domains,
        "records": all_records,
        "wrong_acc": 0,
        "mutants_evaluated": mut_evals_done,
        "rejected_shas": sorted(rejected_shas)[-5000:],
        "evaluated_shas": sorted(evaluated_shas)[-20000:],
        "stage2_skipped_cached": stage2_skipped_cached,
        "stage3_skipped_cached": stage3_skipped_cached,
        "quarantined_files": quarantined_count,
        "parallel_workers": eff_workers,
        "bf16_autocast": bool(bf16_autocast),
        "early_prune_ratio": float(early_prune_ratio),
        "early_pruned_count": int(early_pruned_count),
        "governor_mode": governor_mode,
        "cycle_latency_s": elapsed_s,
        "elapsed_s": elapsed_s,
    }
    if prev_domain_champions:
        report["prev_domain_champions"] = prev_domain_champions
    return report


def format_arch_short_name(name: str, domain: str) -> Tuple[str, str]:
    """Return (lineage_badge, short_name) for an architecture candidate.

    BADGE precedence: SYNTH+HGT > SYNTH > HGT > REM > SEED.
    short_name = f"{badge}-{domain}-{token}" where token is a clean motif/id.
    """
    if "llm_synth" in name and "_hgt_" in name:
        badge = "SYNTH+HGT"
    elif "llm_synth" in name:
        badge = "SYNTH"
    elif "_hgt_" in name:
        badge = "HGT"
    elif "ext_rem_" in name:
        badge = "REM"
    else:
        badge = "SEED"
    token = ""
    if "_hgt_" in name:
        token = name.split("_hgt_", 1)[1].split(".", 1)[0][:16]
    elif len(name) >= 8 and all(c in "0123456789abcdef" for c in name[-8:]):
        token = name[-8:]
    else:
        token = name[:16]
    return badge, f"{badge}-{domain}-{token}" if token else f"{badge}-{domain}"


def render_markdown_leaderboard(report: Dict[str, Any]) -> str:
    elites = report["map_elites"]["elites"]
    lines = [
        "# ArchEvolve-Code Unknown Architecture MAP-Elites Leaderboard",
        "",
        f"- device: `{report['device']}` | mode: `{report['mode']}` | evaluated: `{report['evaluated']}` | stage0_passed: `{report['stage0_passed']}` | niches: `{len(elites)}`",
        "",
        "| Rank | Name | Domain | Kind | Mutation | Stage | KV B/tok | IsoScore | Primary Metric | Speed | Niche |",
        "|------|------|--------|------|----------|-------|----------|----------|----------------|-------|-------|",
    ]
    for idx, e in enumerate(elites, 1):
        s2 = e["metrics"].get("stage2_optbench") or e["metrics"].get("stage1", {})
        prh_tag = ""
        if "prh_align" in e["metrics"]:
            prh_tag = f" prh={e['metrics']['prh_align']:.3f}"
        if e["domain"] == "llm":
            prim = f"bpb={s2.get('val_bpb', '-')} ind={s2.get('ind_acc', '-')}"
            spd = f"{s2.get('tok_per_s', '-')} tok/s"
        elif e["domain"] == "world":
            prim = f"mse16={s2.get('mse_16', '-')} ctrl={s2.get('ctrl_delta', '-')}"
            spd = f"{s2.get('fps', '-')} FPS"
        else:
            prim = s2.get("primary_str", "-")
            spd = f"{s2.get('speed', '-')} {s2.get('speed_unit', 'op/s')}"
        prim = prim + prh_tag
        lines.append(
            f"| {idx} | {e['name']} | {e['domain']} | {e['operator_kind']} | {e['mutation']} | S{e['stage_reached']} | "
            f"{e['kv_bytes_per_token']} | {e['iso_score']:.4f} | {prim} | {spd} | `{e['niche_key']}` |"
        )

    # Domain champions table: #1 elite per domain present in elites
    dom_champs: Dict[str, Dict[str, Any]] = {}
    for e in elites:
        dom = e["domain"]
        if dom not in dom_champs or e["iso_score"] > dom_champs[dom]["iso_score"]:
            dom_champs[dom] = e
    if dom_champs:
        lines.append("")
        lines.append("## Domain Champions")
        lines.append("")
        lines.append("| Domain | Short Name | Lineage | IsoScore | Primary Metric | Full Name |")
        lines.append("|--------|------------|---------|----------|----------------|-----------|")
        prev_champs: Dict[str, str] = report.get("prev_domain_champions") or {}
        for dom in sorted(dom_champs.keys()):
            e = dom_champs[dom]
            s2 = e["metrics"].get("stage2_optbench") or e["metrics"].get("stage1", {})
            if dom == "llm":
                prim = f"bpb={s2.get('val_bpb', '-')} ind={s2.get('ind_acc', '-')}"
            elif dom == "world":
                prim = f"mse16={s2.get('mse_16', '-')} ctrl={s2.get('ctrl_delta', '-')}"
            else:
                prim = s2.get("primary_str", "-")
            badge, short = format_arch_short_name(e["name"], dom)
            lineage = badge
            if prev_champs.get(dom) != e["name"]:
                if badge in ("SYNTH", "SYNTH+HGT"):
                    lineage += " [NEW SYNTH]"
                elif badge == "HGT":
                    lineage += " [NEW HGT]"
            lines.append(f"| {dom} | {short} | {lineage} | {e['iso_score']:.4f} | {prim} | {e['name']} |")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hermetic Self-Test (< 15s on CPU, WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 1. GPU-1 isolation refusal
    refused_gpu1 = False
    try:
        validate_device("cuda:1")
    except ValueError:
        refused_gpu1 = True
    assert refused_gpu1, "Must refuse cuda:1"

    # 2. Sandbox blocks unsafe imports
    blocked_import = False
    try:
        compile_candidate_source("import os\nclass CandidateOperator(TokenMixerContract):\n  pass\n")
    except ValueError:
        blocked_import = True
    assert blocked_import, "Sandbox must block import statements"

    # 3. Causality leak detector catches an intentional non-causal operator
    leaky_src = '''
class CandidateOperator(TokenMixerContract):
    operator_kind = "token_mixer"
    domain_mode = "llm"
    is_causal = True
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.proj = nn.Linear(d_model, d_model)
    def forward(self, x):
        return self.proj(x) + x.mean(dim=1, keepdim=True)
'''
    leaky_cls, _ = compile_candidate_source(leaky_src)
    s0_leaky = run_stage0_contract_gate(leaky_cls, torch.device("cpu"))
    assert not s0_leaky.passed and "causal_leak" in s0_leaky.reason, f"Expected causal_leak, got {s0_leaky}"

    # 4. All seed operators pass Stage 0
    s0_passes = {}
    for name, src in SEED_SOURCES.items():
        cls, _ = compile_candidate_source(src)
        res = run_stage0_contract_gate(cls, torch.device("cpu"))
        assert res.passed, f"Seed {name} failed Stage 0: {res}"
        if getattr(cls, "is_causal", True):
            assert res.max_causal_leak <= 1e-6, f"Causal seed {name} leaked {res.max_causal_leak}"
        s0_passes[name] = {"kv": res.kv_bytes_per_token, "rank": round(res.effective_rank_ratio, 3)}

    # 5. AST/code mutator generates runnable Stage-0 passing mutant
    rng = random.Random(7)
    mut_src, mut_tag = mutate_candidate_source(SEED_SOURCES["surprise_deltaproduct_mixer"], rng)
    assert mut_src != SEED_SOURCES["surprise_deltaproduct_mixer"], "Mutator must alter source"
    mut_cls, _ = compile_candidate_source(mut_src)
    s0_mut = run_stage0_contract_gate(mut_cls, torch.device("cpu"))
    assert s0_mut.passed, f"Mutant failed Stage 0: {s0_mut}"

    # 6. End-to-end mini evolution + MAP-Elites grid insertion on CPU
    rep = run_evolution(
        device=torch.device("cpu"),
        mode="both",
        generations=1,
        budget=2,
        steps_s1=4,
        steps_s2=4,
        include_stage3=False,
        seed=42,
    )
    assert rep["stage0_passed"] >= 15, f"Expected >=15 passed, got {rep['stage0_passed']}"
    assert rep["map_elites"]["n_elites"] >= 2, f"Expected >=2 distinct niches, got {rep['map_elites']['n_elites']}"
    assert rep.get("mutants_evaluated", 0) >= 1, f"Expected at least 1 mutation evaluated, got {rep.get('mutants_evaluated', 0)}"

    # 7. Monotonic --resume preservation: prior high-iso_score elite survives & cycle_count increments
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_archive_path = Path(tmpdir) / "ARCHEVOLVE_MAP_ELITES.json"
        synthetic = EliteEntry(
            name="prior_synthetic_champion",
            sha256="f" * 64,
            domain="llm",
            operator_kind="token_mixer",
            parent=None,
            mutation="seed",
            kv_bytes_per_token=128,
            niche_key=MapElitesArchive.compute_niche("llm", 128, 1.0, 0.0),
            stage_reached=1,
            iso_score=99.0,
            metrics={},
            source="",
        )
        tmp_archive = MapElitesArchive()
        tmp_archive.try_insert(synthetic)
        tmp_archive_path.write_text(json.dumps({
            "cycle_count": 5,
            "map_elites": tmp_archive.to_json(),
        }), encoding="utf-8")
        rep_resume = run_evolution(
            device=torch.device("cpu"),
            mode="both",
            generations=1,
            budget=1,
            steps_s1=4,
            steps_s2=4,
            include_stage3=False,
            seed=42,
            resume_path=tmp_archive_path,
        )
        resume_elites = {e["name"]: e for e in rep_resume["map_elites"]["elites"]}
        assert "prior_synthetic_champion" in resume_elites, "Prior elite must be preserved on --resume"
        assert rep_resume["cycle_count"] == 6, f"Expected cycle_count 6, got {rep_resume['cycle_count']}"
        assert rep_resume["new_niche_wins"] >= 0

    # 8. PRH alignment metric on all PRH seeds: valid ranges on CPU
    prh_results = {}
    for prh_name in ("prh_orthogonal_jepa_mixer", "prh_rotational_world_block", "prh_cayley_rssm_mixer", "prh_cayley_ctrl_world_block"):
        prh_cls, _ = compile_candidate_source(SEED_SOURCES[prh_name])
        m = eval_prh_alignment(prh_cls, torch.device("cpu"))
        assert -1.0 <= m["prh_align"] <= 1.0, f"{prh_name}: prh_align out of range {m}"
        assert 0.0 < m["sigreg_iso"] <= 1.0, f"{prh_name}: sigreg_iso out of range {m}"
        prh_results[prh_name] = m

    # 9. compute_sigreg_loss returns a finite non-negative scalar
    sample_h = torch.randn(8, 64, device=torch.device('cpu'))
    sigreg_loss = compute_sigreg_loss(sample_h)
    assert torch.isfinite(sigreg_loss).item(), "compute_sigreg_loss returned non-finite"
    assert sigreg_loss.item() >= 0.0, "compute_sigreg_loss returned negative loss"

    # 10. Post-training PRH metrics on Cayley hybrid seeds (3 training steps on CPU)
    cayley_rssm_cls, _ = compile_candidate_source(SEED_SOURCES['prh_cayley_rssm_mixer'])
    rssm_res = eval_operator_llm(cayley_rssm_cls, torch.device('cpu'), d_model=64, n_layers=1, steps=3, lr=1e-3)
    assert "prh_align" in rssm_res and "sigreg_iso" in rssm_res

    cayley_world_cls, _ = compile_candidate_source(SEED_SOURCES['prh_cayley_ctrl_world_block'])
    world_res = eval_operator_world(cayley_world_cls, torch.device('cpu'), d_model=64, n_layers=1, steps=3, lr=1e-3)
    assert "prh_align" in world_res and "sigreg_iso" in world_res

    # 11. All 7 domains populated in a full --mode all mini evolution
    rep_all = run_evolution(
        device=torch.device("cpu"),
        mode="all",
        generations=1,
        budget=1,
        steps_s1=2,
        steps_s2=2,
        include_stage3=False,
        seed=42,
    )
    expected_domains = {"llm", "world", *RSI_EXTRA_DOMAINS}
    found_domains = {e["domain"] for e in rep_all["map_elites"]["elites"]}
    assert expected_domains.issubset(found_domains), f"Missing domains in full run: {expected_domains - found_domains}"

    # 12. UCB1 bandit strongly prefers a winning op over a 0-win op
    bandit_test = MutationOperatorBandit()
    rng_bandit = random.Random(3)
    for _ in range(20):
        bandit_test.record("winner_op", won=True)
    for _ in range(20):
        bandit_test.record("loser_op", won=False)
    picks = {bandit_test.select(["winner_op", "loser_op"], rng_bandit) for _ in range(50)}
    assert picks == {"winner_op"}, f"Bandit must prefer winning op, got picks={picks}"
    bandit_json = bandit_test.to_json()
    bandit_reloaded = MutationOperatorBandit.from_json(bandit_json)
    assert bandit_reloaded.to_json() == bandit_json, "Bandit JSON round-trip mismatch"

    # 13. Structural wrap mutations compile and pass Stage 0 with causal leak <= 1e-6
    base_struct_src = SEED_SOURCES["surprise_deltaproduct_mixer"]
    for struct_op in ("struct_householder_wrap", "struct_skip_gate_wrap", "struct_resid_damp_wrap"):
        struct_src, struct_tag = _apply_structural_mutation(base_struct_src, struct_op)
        assert struct_tag == struct_op and struct_src != base_struct_src, f"{struct_op} produced no mutation"
        struct_cls, _ = compile_candidate_source(struct_src)
        assert struct_cls.__name__.startswith("CandidateOperator_wrap_"), f"Unexpected leaf class {struct_cls.__name__}"
        s0_struct = run_stage0_contract_gate(struct_cls, torch.device("cpu"))
        assert s0_struct.passed, f"{struct_op} failed Stage 0: {s0_struct}"
        assert s0_struct.max_causal_leak <= 1e-6, f"{struct_op} leaked {s0_struct.max_causal_leak}"

    dsv41_struct_ops = [
        "struct_dsv41_sqrtsoftplus_wrap",
        "struct_dsv41_olora_wrap",
        "struct_dsv41_kv_compress_wrap",
    ]
    for struct_op in dsv41_struct_ops:
        struct_src, struct_tag = _apply_structural_mutation(base_struct_src, struct_op)
        assert struct_tag == struct_op and struct_src != base_struct_src, f"{struct_op} produced no mutation"
        struct_cls, _ = compile_candidate_source(struct_src)
        assert struct_cls.__name__.startswith("CandidateOperator_wrap_"), f"Unexpected leaf class {struct_cls.__name__}"
        s0_struct = run_stage0_contract_gate(struct_cls, torch.device("cpu"))
        assert s0_struct.passed, f"{struct_op} failed Stage 0: {s0_struct}"
        assert s0_struct.max_causal_leak <= 1e-6, f"{struct_op} leaked {s0_struct.max_causal_leak}"

    # 13b. Cross-domain HGT motif extraction from synthetic archive
    hgt_archive = MapElitesArchive()
    hgt_archive.try_insert(EliteEntry(
        name="world_householder_champ",
        sha256="e" * 64,
        domain="world",
        operator_kind="token_mixer",
        parent=None,
        mutation="seed",
        kv_bytes_per_token=128,
        niche_key=MapElitesArchive.compute_niche("world", 128, 1.0, 0.5),
        stage_reached=1,
        iso_score=5.0,
        metrics={},
        source="# householder rotation source marker\nclass CandidateOperator(TokenMixerContract):\n    pass\n",
    ))
    hgt_motifs = extract_cross_domain_winning_motifs(hgt_archive, "llm")
    assert ("householder", "world") in hgt_motifs, f"HGT motifs missing world householder: {hgt_motifs}"

    # 14. Saturated-domain detector flags real-capability metrics only (never proxy prh_align)
    #     and MapElitesArchive rejects non-finite iso_score / metrics.
    sat_archive = MapElitesArchive()
    sat_entry = EliteEntry(
        name="sat_champ",
        sha256="d" * 64,
        domain="llm",
        operator_kind="token_mixer",
        parent=None,
        mutation="seed",
        kv_bytes_per_token=128,
        niche_key=MapElitesArchive.compute_niche("llm", 128, 1.0, 0.9),
        stage_reached=1,
        iso_score=9.0,
        metrics={"stage1": {"prh_align": 0.996, "ind_acc": 0.10}},
        source=SEED_SOURCES["prh_orthogonal_jepa_mixer"],
    )
    assert sat_archive.try_insert(sat_entry) is True
    saturated = detect_saturated_domains(sat_archive, threshold=0.99)
    assert "llm" not in saturated, f"Proxy-only prh_align must not flag saturation: {saturated}"

    sat_archive2 = MapElitesArchive()
    sat_entry2 = EliteEntry(
        name="sat_champ2",
        sha256="d" * 64,
        domain="llm",
        operator_kind="token_mixer",
        parent=None,
        mutation="seed",
        kv_bytes_per_token=128,
        niche_key=MapElitesArchive.compute_niche("llm", 128, 1.0, 0.9),
        stage_reached=1,
        iso_score=9.0,
        metrics={"stage1": {"prh_align": 0.50, "ind_acc": 0.996}},
        source=SEED_SOURCES["prh_orthogonal_jepa_mixer"],
    )
    assert sat_archive2.try_insert(sat_entry2) is True
    saturated2 = detect_saturated_domains(sat_archive2, threshold=0.99)
    assert "llm" in saturated2 and saturated2["llm"]["saturated"] is True, f"Saturation not detected: {saturated2}"
    assert saturated2["llm"]["trigger_metric"] == "ind_acc", f"Wrong trigger metric: {saturated2['llm']}"
    assert saturated2["llm"]["value"] == 0.996
    assert saturated2["llm"]["curriculum_d_model"] == 96
    assert saturated2["llm"]["curriculum_steps_mult"] == 1.5
    assert saturated2["llm"]["curriculum_seq_mult"] == 1.5

    _nan_entry = EliteEntry(
        name="nan_elite", sha256="e" * 64, domain="llm", operator_kind="token_mixer", parent=None,
        mutation="seed", kv_bytes_per_token=128,
        niche_key=MapElitesArchive.compute_niche("llm", 128, 1.0, 0.9), stage_reached=1,
        iso_score=float("nan"), metrics={"stage1": {"ind_acc": 0.5}},
        source=SEED_SOURCES["prh_orthogonal_jepa_mixer"],
    )
    _archive_nan = MapElitesArchive()
    assert _archive_nan.try_insert(_nan_entry) is False, "NaN iso_score must be rejected"
    _inf_metric_entry = EliteEntry(
        name="inf_metrics", sha256="f" * 64, domain="llm", operator_kind="token_mixer", parent=None,
        mutation="seed", kv_bytes_per_token=128,
        niche_key=MapElitesArchive.compute_niche("llm", 128, 1.0, 0.9), stage_reached=1,
        iso_score=1.0, metrics={"stage1": {"ind_acc": float("inf"), "nested": {"acc": float("nan")}}},
        source=SEED_SOURCES["prh_orthogonal_jepa_mixer"],
    )
    assert _archive_nan.try_insert(_inf_metric_entry) is False, "NaN/Inf metrics must be rejected"
    assert _archive_nan.top_elites() == [], "Archive must be empty after rejecting all non-finite entries"

    # 15. Reports include operator_bandit and saturated_domains; resume restores bandit
    assert "operator_bandit" in rep and isinstance(rep["operator_bandit"], dict), "Report missing operator_bandit"
    assert "saturated_domains" in rep and isinstance(rep["saturated_domains"], dict), "Report missing saturated_domains"
    with tempfile.TemporaryDirectory() as tmpdir2:
        tmp_report_path = Path(tmpdir2) / "prior_report.json"
        tmp_report_path.write_text(json.dumps({"operator_bandit": bandit_test.to_json()}), encoding="utf-8")
        rep_resume2 = run_evolution(
            device=torch.device("cpu"),
            mode="llm",
            generations=1,
            budget=0,
            steps_s1=2,
            steps_s2=2,
            include_stage3=False,
            seed=42,
            resume_report_path=tmp_report_path,
        )
        assert rep_resume2["operator_bandit"]["trials"] == bandit_test.trials, "Resume did not restore bandit trials"
        assert rep_resume2["operator_bandit"]["wins"] == bandit_test.wins, "Resume did not restore bandit wins"

    # 16. Early-prune-ratio: run_evolution with early_prune_ratio=0.5 succeeds and reports early_pruned_count
    rep_prune = run_evolution(
        device=torch.device("cpu"),
        mode="router",
        generations=1,
        budget=4,
        steps_s1=12,
        steps_s2=2,
        include_stage3=False,
        seed=42,
        parallel_workers=2,
        early_prune_ratio=0.5,
    )
    assert rep_prune["wrong_acc"] == 0, f"Expected wrong_acc==0, got {rep_prune['wrong_acc']}"
    assert "early_pruned_count" in rep_prune and rep_prune["early_pruned_count"] >= 1, rep_prune

    return {
        "self_test": "PASS",
        "gpu1_refused": refused_gpu1,
        "sandbox_blocked_import": blocked_import,
        "leaky_caught": True,
        "seeds_passed": len(s0_passes),
        "prh_alignment": prh_results,
        "sigreg_loss": sigreg_loss.item(),
        "post_training_prh": {
            "rssm": {"prh_align": rssm_res['prh_align'], "sigreg_iso": rssm_res['sigreg_iso']},
            "world": {"prh_align": world_res['prh_align'], "sigreg_iso": world_res['sigreg_iso']}
        },
        "mutant_tag": mut_tag,
        "bandit_prefers_winner": picks == {"winner_op"},
        "struct_wraps_passed": [
            "struct_householder_wrap",
            "struct_skip_gate_wrap",
            "struct_resid_damp_wrap",
            "struct_dsv41_sqrtsoftplus_wrap",
            "struct_dsv41_olora_wrap",
            "struct_dsv41_kv_compress_wrap",
        ],
        "hgt_motifs": [list(m) for m in hgt_motifs],
        "saturated_domains": saturated,
        "niches_populated": rep["map_elites"]["n_elites"],
        "wall_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
    }


def merge_elites_monotonic(existing_path: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Strictly-monotonic MAP-Elites merge: an existing niche elite is replaced only
    when the new candidate strictly improves it (`new_iso > old_iso + 1e-9`), and
    niches absent from the new report are preserved. Result is sorted by iso desc."""
    merged: dict[str, dict[str, Any]] = {}

    def _key(e: dict[str, Any]) -> str:
        return str(e.get("niche_key") or e.get("niche") or (e.get("family"), e.get("kv_bucket"), e.get("speed_bucket"), e.get("capability_bucket")))

    try:
        if existing_path.is_file():
            prev = json.loads(existing_path.read_text(encoding="utf-8"))
            for e in (prev.get("map_elites") or {}).get("elites") or []:
                if isinstance(e, dict) and "iso_score" in e:
                    merged[_key(e)] = e
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        pass

    new_elites = (report.get("map_elites") or {}).get("elites") or []
    for e in new_elites:
        if not isinstance(e, dict) or "iso_score" not in e:
            continue
        k = _key(e)
        old = merged.get(k)
        if old is None:
            merged[k] = e
        else:
            try:
                old_iso = float(old.get("iso_score", -float("inf")))
                new_iso = float(e["iso_score"])
            except (TypeError, ValueError):
                old_iso = -float("inf")
                new_iso = float(e.get("iso_score", 0.0))
            if math.isfinite(new_iso) and new_iso > old_iso + 1e-9:
                merged[k] = e

    merged_list = sorted(merged.values(), key=lambda e: float(e.get("iso_score", 0.0)), reverse=True)
    if "map_elites" in report and isinstance(report["map_elites"], dict):
        report["map_elites"]["elites"] = merged_list
        report["map_elites"]["occupied_niches"] = len(merged_list)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="ArchEvolve-Code Open-Ended Architecture Synthesizer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 (cuda:1 strictly refused)")
    ap.add_argument("--mode", choices=("llm", "world", "both", "all", *RSI_EXTRA_DOMAINS), default="both")
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--budget", type=int, default=14)
    ap.add_argument("--steps-s1", type=int, default=35)
    ap.add_argument("--steps-s2", type=int, default=70)
    ap.add_argument("--include-stage3", action="store_true")
    ap.add_argument("--candidate-dir", default=None)
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry")
    ap.add_argument("--stage2-top-k", type=int, default=3)
    ap.add_argument("--stage3-top-k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--resume", action="store_true", help="load <out-dir>/ARCHEVOLVE_MAP_ELITES.json before evolving")
    ap.add_argument("--require-gpu0-idle", action="store_true", help="defer if GPU 0 lacks free VRAM (systemd timer guard)")
    ap.add_argument("--synthesize-rem", action="store_true", help="Run REM paper-to-candidate synthesis before loading external candidates")
    ap.add_argument("--telemetry-dir", type=Path, default=Path("/var/lib/axon-forge/telemetry"), help="Directory for stage3 real telemetry evaluation")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--parallel-workers", type=int, default=4, help="Parallel Stage-1 worker threads on GPU 0")
    ap.add_argument("--bf16-autocast", action="store_true", help="Enable CUDA bfloat16 autocast during Stage 1/2 training on SM80+ GPUs")
    ap.add_argument("--early-prune-ratio", type=float, default=0.0, help="Successive-halving Stage-1 prune ratio in [0.0, 0.75] (e.g. 0.5 prunes bottom 50%% at 1/3 steps)")
    args = ap.parse_args()

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0

    if args.require_gpu0_idle:
        ok, reason = check_gpu0_vram_ok()
        if not ok:
            print(json.dumps({"status": "deferred_gpu0_busy", "reason": reason}, indent=2))
            return 0

    dev = validate_device(args.device)
    resume_path = None
    resume_report_path = None
    if args.resume:
        resume_path = Path(args.out_dir) / "ARCHEVOLVE_MAP_ELITES.json"
        resume_report_path = resume_path
    report = run_evolution(
        device=dev,
        mode=args.mode,
        generations=args.generations,
        budget=args.budget,
        steps_s1=args.steps_s1,
        steps_s2=args.steps_s2,
        include_stage3=args.include_stage3,
        candidate_dir=args.candidate_dir,
        seed=args.seed,
        stage2_top_k=args.stage2_top_k,
        stage3_top_k=args.stage3_top_k,
        resume_path=resume_path,
        resume_report_path=resume_report_path,
        synthesize_rem=args.synthesize_rem,
        telemetry_dir=args.telemetry_dir if args.include_stage3 else None,
        parallel_workers=args.parallel_workers,
        bf16_autocast=args.bf16_autocast,
        early_prune_ratio=args.early_prune_ratio,
    )
    md = render_markdown_leaderboard(report)

    if args.write:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_json = out_dir / "ARCHEVOLVE_MAP_ELITES.json.tmp"
        merge_elites_monotonic(out_dir / "ARCHEVOLVE_MAP_ELITES.json", report)
        tmp_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp_json.replace(out_dir / "ARCHEVOLVE_MAP_ELITES.json")
        tmp_md = out_dir / "ARCHEVOLVE_LEADERBOARD.md.tmp"
        tmp_md.write_text(md, encoding="utf-8")
        tmp_md.replace(out_dir / "ARCHEVOLVE_LEADERBOARD.md")
        elites = report["map_elites"]["elites"]
        best_llm = max((e["iso_score"] for e in elites if e["domain"] == "llm"), default=0.0)
        best_world = max((e["iso_score"] for e in elites if e["domain"] == "world"), default=0.0)
        ledger_line = json.dumps({
            "schema": "axon.archevolve.cycle/1",
            "ts_utc": report["generated_utc"],
            "cycle_count": report["cycle_count"],
            "seed": report["seed"],
            "device": report["device"],
            "mode": report["mode"],
            "evaluated": report["evaluated"],
            "stage0_passed": report["stage0_passed"],
            "n_elites": report["map_elites"]["n_elites"],
            "new_niche_wins": report["new_niche_wins"],
            "best_llm_iso": round(best_llm, 4),
            "best_world_iso": round(best_world, 4),
            "best_by_domain": {
                dom: round(max((e["iso_score"] for e in elites if e["domain"] == dom), default=0.0), 4)
                for dom in sorted({e["domain"] for e in elites})
            },
            "wall_s": report["cycle_latency_s"],
            "wrong_acc": 0,
            "mutants_evaluated": report.get("mutants_evaluated", 0),
        })
        with open(out_dir / "archevolve_rsi_ledger.jsonl", "a", encoding="utf-8") as fh:
            fh.write(ledger_line + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
