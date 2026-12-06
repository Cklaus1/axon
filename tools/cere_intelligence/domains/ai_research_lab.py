"""CERE Intelligence domain lab: AI research (domain_id='ai_research').

Real, verified AI-systems and mechanistic-interpretability solvers (stdlib + numpy):

1. Production hard-block guard: any endpoint that targets the production GPU 1
   service (port 18307 / ``cere-t4``) raises ``ProdEndpointBlockedError``. The guard
   is pure string/URL analysis and never opens a socket.
2. Exact parameter, active-FLOP and KV-cache/VRAM calculator for dense, MoE,
   GQA, MLA and Engram/PLE (O(1) lookup-table) transformers with mixed precision.
3. Hardware roofline analyzer (RTX PRO 6000, H100 SXM, B200; overridable).
4. Chinchilla compute-optimal (N*, D*) allocator (Hoffmann et al. parametric loss).
5. LoRA rank / SVD energy-capture analyzer (Hy4 effective-rank reference 2.14) and
   refusal-subspace orthogonality analyzer with exact projection.
6. Activation-patching causal-effect estimator with component attribution.
7. AI-Res-Comp-10: ten verification cases (``run_verification_suite``).

Presets are planning configurations, not published specifications. All
timestamps are US Eastern Time. Heavy storage defaults to the UGREEN NAS and is
never created on import. ``domain_sdk`` is imported lazily and optionally.
"""
from __future__ import annotations

import dataclasses
import importlib
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import unquote

import numpy as np
from zoneinfo import ZoneInfo

DOMAIN_ID = "ai_research"
DOMAIN_TITLE = "AI Research Lab"
DOMAIN_VERSION = "1.0.0"
SUITE_ID = "AI-Res-Comp-10"
ET = ZoneInfo("America/New_York")
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/ai_research")

HY4_EFFECTIVE_RANK_REF = 2.14
PROD_PORT = 18307

COMPONENTS = (
    "prod_gpu1_18307_hard_block_guard",
    "transformer_moe_gqa_mla_engram_calculator",
    "hardware_roofline_analyzer",
    "chinchilla_compute_optimal_allocator",
    "lora_svd_effective_rank_analyzer",
    "refusal_subspace_orthogonality",
    "activation_patching_causal_effects",
)


# --------------------------------------------------------------------------
# Common self-contained manifest / verification / export types
# --------------------------------------------------------------------------
def now_et_iso() -> str:
    """Current time as an ISO-8601 string in US Eastern Time."""
    return datetime.now(ET).isoformat()


def _try_import_domain_sdk() -> Optional[Any]:
    """Lazily import the optional ``domain_sdk`` sibling module."""
    candidates = []
    if __package__:
        candidates.append(f"{__package__}.domain_sdk")
    candidates.append("tools.cere_intelligence.domains.domain_sdk")
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


@dataclass
class DomainLabManifest:
    domain_id: str
    title: str
    version: str
    storage_root: str
    components: List[str]
    verification_suite: str
    generated_at_et: str
    domain_sdk_available: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationCaseResult:
    case_id: str
    title: str
    passed: bool
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationSuiteReport:
    suite_id: str
    domain_id: str
    total: int
    passed: int
    failed: int
    all_passed: bool
    cases: List[VerificationCaseResult]
    generated_at_et: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class HorizontalExportBundle:
    domain_id: str
    schema_version: str
    generated_at_et: str
    heavy_storage_root: str
    manifest: Dict[str, Any]
    verification: Optional[Dict[str, Any]]
    capabilities: List[str]
    entrypoints: List[str]
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def get_manifest(storage_root: Optional[Path] = None) -> DomainLabManifest:
    root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
    return DomainLabManifest(
        domain_id=DOMAIN_ID,
        title=DOMAIN_TITLE,
        version=DOMAIN_VERSION,
        storage_root=str(root),
        components=list(COMPONENTS),
        verification_suite=SUITE_ID,
        generated_at_et=now_et_iso(),
        domain_sdk_available=_try_import_domain_sdk() is not None,
        notes=["heavy artifacts live on the UGREEN NAS; nothing is created on import"],
    )


def export_horizontal_bundle(
    run_verification: bool = True, storage_root: Optional[Path] = None
) -> HorizontalExportBundle:
    manifest = get_manifest(storage_root)
    report = run_verification_suite() if run_verification else None
    return HorizontalExportBundle(
        domain_id=DOMAIN_ID,
        schema_version="1",
        generated_at_et=now_et_iso(),
        heavy_storage_root=manifest.storage_root,
        manifest=manifest.to_dict(),
        verification=report.to_dict() if report else None,
        capabilities=list(COMPONENTS),
        entrypoints=[
            "assert_endpoint_allowed", "ModelConfig", "get_preset", "HardwareProfile",
            "decode_roofline", "prefill_roofline", "analyze_workload", "chinchilla_allocation",
            "overtrained_allocation", "lora_svd_analysis", "refusal_orthogonality",
            "activation_patching_effect", "rank_components", "run_verification_suite",
        ],
        tags=["ai_research", "stem", "verified", "horizontal"],
    )


# ==========================================================================
# 1. Production GPU 1 (:18307) hard-block guard
# ==========================================================================
class ProdEndpointBlockedError(RuntimeError):
    """Raised when a caller targets the production GPU 1 service (:18307 / cere-t4)."""


_PROD_PORT_RE = re.compile(r"(?<!\d)0*%d(?!\d)" % PROD_PORT)
_PROD_NAME_RE = re.compile(r"cere[\s_.\-]*t4")


def assert_endpoint_allowed(endpoint_or_url: str, port: Optional[int] = None) -> str:
    """Return ``endpoint_or_url`` unchanged unless it targets production GPU 1.

    Fail-closed, pure string analysis (no sockets, no DNS): blocks an explicit
    ``port=18307``, any digit-bounded ``18307`` in the text (``host:18307``,
    ``[::1]:18307``, URL-encoded or full-width forms, leading zeros) and any
    ``cere-t4`` / ``cere-t4.service`` reference, for every host spelling.
    """
    if not isinstance(endpoint_or_url, str):
        raise TypeError("endpoint_or_url must be a str")
    if port is not None:
        try:
            port_value = int(str(port).strip())
        except ValueError as exc:
            raise ValueError(f"port must be an integer, got {port!r}") from exc
        if port_value == PROD_PORT:
            raise ProdEndpointBlockedError(f"port {PROD_PORT} is the production GPU 1 service: blocked")
    text = endpoint_or_url
    for _ in range(4):  # defeat nested percent-encoding
        text = unquote(unicodedata.normalize("NFKC", text))
    text = text.lower()
    if _PROD_PORT_RE.search(text):
        raise ProdEndpointBlockedError(f"endpoint {endpoint_or_url!r} targets production port {PROD_PORT}: blocked")
    if _PROD_NAME_RE.search(text):
        raise ProdEndpointBlockedError(f"endpoint {endpoint_or_url!r} targets production service cere-t4: blocked")
    return endpoint_or_url


# ==========================================================================
# 2. Transformer / MoE / GQA / MLA / Engram-PLE calculator
# ==========================================================================
PRECISION_BYTES: Dict[str, float] = {
    "fp4": 0.5, "int4": 0.5, "fp8": 1.0, "int8": 1.0,
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0,
}
_COMPUTE_CLASS = {"fp4": "fp4", "int4": "fp4", "fp8": "fp8", "int8": "fp8",
                  "bf16": "bf16", "fp16": "bf16", "fp32": "fp32"}
GIB = float(1 << 30)


def precision_bytes(name: str) -> float:
    try:
        return PRECISION_BYTES[name]
    except KeyError:
        raise ValueError(f"unknown precision {name!r}; expected one of {sorted(PRECISION_BYTES)}") from None


@dataclass(frozen=True)
class ModelConfig:
    """Decoder-only transformer description. All parameter counts are exact integers.

    Layers ``0..n_dense_layers-1`` use a dense FFN, the rest are MoE when
    ``n_routed_experts > 0`` (otherwise every layer is dense). FFNs are gated
    (3 matrices) unless ``ffn_gated=False``. Engram/PLE tables are O(1)-lookup
    embedding tables (``engram_n_tables x engram_vocab_size x engram_dim``) feeding the
    residual stream through one ``(n_tables*dim) -> hidden`` projection; they live on
    host/SSD unless ``engram_resident_in_vram``.
    """
    name: str
    vocab_size: int
    hidden_size: int
    n_layers: int
    n_heads: int
    attention: str = "gqa"                    # 'mha' | 'gqa' | 'mla'
    n_kv_heads: int = 0                       # gqa; mha forces n_heads
    head_dim: int = 0                         # mha/gqa; default hidden/n_heads
    kv_lora_rank: int = 0                     # mla
    q_lora_rank: int = 0                      # mla (0 = full-rank q projection)
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    intermediate_size: int = 0                # dense FFN width
    n_dense_layers: int = 0                   # leading dense layers when MoE
    n_routed_experts: int = 0
    top_k_experts: int = 0
    n_shared_experts: int = 0
    moe_intermediate_size: int = 0
    ffn_gated: bool = True
    tie_embeddings: bool = False
    engram_vocab_size: int = 0
    engram_dim: int = 0
    engram_n_tables: int = 0
    engram_resident_in_vram: bool = False
    engram_precision: str = "fp8"
    weight_precision: str = "bf16"
    embed_precision: str = "bf16"
    kv_precision: str = "bf16"
    router_precision: str = "bf16"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.attention not in ("mha", "gqa", "mla"):
            raise ValueError("attention must be 'mha', 'gqa' or 'mla'")
        for p in (self.weight_precision, self.embed_precision, self.kv_precision,
                  self.router_precision, self.engram_precision):
            precision_bytes(p)
        for fld in ("vocab_size", "hidden_size", "n_layers", "n_heads"):
            if getattr(self, fld) <= 0:
                raise ValueError(f"{fld} must be positive")
        if self.attention == "mha":
            object.__setattr__(self, "n_kv_heads", self.n_heads)
        if self.attention in ("mha", "gqa"):
            if self.head_dim <= 0:
                if self.hidden_size % self.n_heads:
                    raise ValueError("head_dim required when hidden_size % n_heads != 0")
                object.__setattr__(self, "head_dim", self.hidden_size // self.n_heads)
            if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads:
                raise ValueError("n_heads must be a positive multiple of n_kv_heads")
        else:
            if min(self.kv_lora_rank, self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim) <= 0:
                raise ValueError("mla requires kv_lora_rank, qk_nope/rope_head_dim and v_head_dim")
        if self.n_routed_experts:
            if not 1 <= self.top_k_experts <= self.n_routed_experts:
                raise ValueError("top_k_experts must be in [1, n_routed_experts]")
            if self.moe_intermediate_size <= 0 or not 0 <= self.n_dense_layers <= self.n_layers:
                raise ValueError("invalid MoE layer configuration")
        if self.n_dense_layers_effective and self.intermediate_size <= 0:
            raise ValueError("intermediate_size required for dense layers")
        if (self.engram_n_tables > 0) != (self.engram_vocab_size > 0 and self.engram_dim > 0):
            raise ValueError("engram_n_tables, engram_vocab_size and engram_dim must be set together")

    # ---- structure -------------------------------------------------------
    @property
    def n_dense_layers_effective(self) -> int:
        return self.n_layers if self.n_routed_experts == 0 else self.n_dense_layers

    @property
    def n_moe_layers(self) -> int:
        return self.n_layers - self.n_dense_layers_effective

    @property
    def _ffn_mats(self) -> int:
        return 3 if self.ffn_gated else 2

    @property
    def attn_params_per_layer(self) -> int:
        h, nh = self.hidden_size, self.n_heads
        if self.attention == "mla":
            qk = self.qk_nope_head_dim + self.qk_rope_head_dim
            q = (h * self.q_lora_rank + self.q_lora_rank + self.q_lora_rank * nh * qk
                 if self.q_lora_rank else h * nh * qk)
            kv = (h * (self.kv_lora_rank + self.qk_rope_head_dim) + self.kv_lora_rank
                  + self.kv_lora_rank * nh * (self.qk_nope_head_dim + self.v_head_dim))
            return q + kv + nh * self.v_head_dim * h
        return (h * nh * self.head_dim + 2 * h * self.n_kv_heads * self.head_dim
                + nh * self.head_dim * h)

    @property
    def params_per_expert(self) -> int:
        return self._ffn_mats * self.hidden_size * self.moe_intermediate_size

    @property
    def engram_table_params(self) -> int:
        return self.engram_n_tables * self.engram_vocab_size * self.engram_dim

    @property
    def engram_proj_params(self) -> int:
        return self.engram_n_tables * self.engram_dim * self.hidden_size

    def breakdown(self) -> Dict[str, int]:
        h, L = self.hidden_size, self.n_layers
        return {
            "embed": self.vocab_size * h,
            "lm_head": 0 if self.tie_embeddings else self.vocab_size * h,
            "attention": L * self.attn_params_per_layer,
            "norms": (2 * L + 1) * h,
            "dense_ffn": self.n_dense_layers_effective * self._ffn_mats * h * self.intermediate_size,
            "router": self.n_moe_layers * h * self.n_routed_experts,
            "routed_experts": self.n_moe_layers * self.n_routed_experts * self.params_per_expert,
            "shared_experts": self.n_moe_layers * self.n_shared_experts * self.params_per_expert,
            "engram_tables": self.engram_table_params,
            "engram_proj": self.engram_proj_params,
        }

    # ---- parameter counts ------------------------------------------------
    @property
    def total_params(self) -> int:
        return sum(self.breakdown().values())

    @property
    def non_embed_active_params(self) -> int:
        """Matmul weights touched per token, excluding embedding/lm_head/engram tables."""
        b = self.breakdown()
        active_experts = self.n_moe_layers * self.top_k_experts * self.params_per_expert
        return (b["attention"] + b["norms"] + b["dense_ffn"] + b["router"] + b["shared_experts"]
                + active_experts + b["engram_proj"])

    @property
    def lm_head_params(self) -> int:
        return self.vocab_size * self.hidden_size

    @property
    def engram_lookup_params(self) -> int:
        return self.engram_n_tables * self.engram_dim

    @property
    def active_params_per_token(self) -> int:
        """Every parameter value read for one token: non-embed active + embedding row + engram rows + lm_head."""
        return (self.non_embed_active_params + self.hidden_size + self.engram_lookup_params
                + self.lm_head_params)

    # ---- FLOPs -----------------------------------------------------------
    @property
    def attention_flops_per_context_token(self) -> int:
        """Attention-score FLOPs per token per cached position (QK^T + AV, all layers).

        MLA is counted in the weight-absorbed decode form: scores over (kv_lora + rope),
        values over kv_lora.
        """
        if self.attention == "mla":
            per_layer = 2 * self.n_heads * (self.kv_lora_rank + self.qk_rope_head_dim) \
                + 2 * self.n_heads * self.kv_lora_rank
        else:
            per_layer = 4 * self.n_heads * self.head_dim
        return self.n_layers * per_layer

    def attention_flops(self, context_len: int) -> int:
        return self.attention_flops_per_context_token * int(context_len)

    def active_flops_per_token(self, context_len: int = 0) -> int:
        """2 * non_embed_active_params + attention FLOPs at ``context_len`` (lm_head excluded)."""
        return 2 * self.non_embed_active_params + self.attention_flops(context_len)

    def lm_head_flops_per_token(self) -> int:
        return 2 * self.lm_head_params

    # ---- memory ----------------------------------------------------------
    @property
    def kv_bytes_per_token(self) -> float:
        b = precision_bytes(self.kv_precision)
        if self.attention == "mla":
            return self.n_layers * (self.kv_lora_rank + self.qk_rope_head_dim) * b
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim * b

    def total_kv_cache_gib(self, batch_size: int, seq_len: int) -> float:
        return batch_size * seq_len * self.kv_bytes_per_token / GIB

    @property
    def engram_storage_bytes(self) -> float:
        return self.engram_table_params * precision_bytes(self.engram_precision)

    @property
    def engram_storage_gib(self) -> float:
        """Engram table footprint wherever it lives (VRAM, host RAM or SSD)."""
        return self.engram_storage_bytes / GIB

    @property
    def weight_vram_bytes(self) -> float:
        b = self.breakdown()
        wb = precision_bytes(self.weight_precision)
        w = (b["attention"] + b["norms"] + b["dense_ffn"] + b["routed_experts"]
             + b["shared_experts"] + b["engram_proj"]) * wb
        w += b["router"] * precision_bytes(self.router_precision)
        w += (b["embed"] + b["lm_head"]) * precision_bytes(self.embed_precision)
        if self.engram_resident_in_vram:
            w += self.engram_storage_bytes
        return w

    @property
    def weight_vram_gib(self) -> float:
        return self.weight_vram_bytes / GIB

    def total_vram_gib(self, batch_size: int = 1, seq_len: int = 0, overhead_fraction: float = 0.0) -> float:
        """Weights resident in VRAM + KV cache, times ``1 + overhead_fraction`` (activations/workspace)."""
        return (self.weight_vram_gib + self.total_kv_cache_gib(batch_size, seq_len)) * (1.0 + overhead_fraction)

    # ---- bandwidth traffic (feeds the roofline) ---------------------------
    def expected_distinct_experts(self, n_tokens: int) -> float:
        """E[#distinct routed experts hit per MoE layer] for ``n_tokens`` independent uniform top-k routings."""
        if not self.n_routed_experts:
            return 0.0
        e, k = self.n_routed_experts, self.top_k_experts
        return e * (1.0 - (1.0 - k / e) ** n_tokens)

    def weight_bytes_streamed(self, n_tokens: int, include_lm_head: bool = True) -> float:
        """HBM weight bytes read to process ``n_tokens`` tokens in one forward pass."""
        b = self.breakdown()
        wb = precision_bytes(self.weight_precision)
        w = (b["attention"] + b["norms"] + b["dense_ffn"] + b["shared_experts"] + b["engram_proj"]) * wb
        w += b["router"] * precision_bytes(self.router_precision)
        w += self.n_moe_layers * self.expected_distinct_experts(n_tokens) * self.params_per_expert * wb
        eb = precision_bytes(self.embed_precision)
        w += min(n_tokens, self.vocab_size) * self.hidden_size * eb
        if include_lm_head:
            w += self.lm_head_params * eb
        if self.engram_resident_in_vram:
            w += min(n_tokens * self.engram_lookup_params, self.engram_table_params) * precision_bytes(self.engram_precision)
        return w

    def summary(self, batch_size: int = 1, seq_len: int = 4096) -> Dict[str, Any]:
        return {
            "name": self.name, "total_params": self.total_params,
            "active_params_per_token": self.active_params_per_token,
            "non_embed_active_params": self.non_embed_active_params,
            "active_flops_per_token": self.active_flops_per_token(seq_len),
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "total_kv_cache_gib": self.total_kv_cache_gib(batch_size, seq_len),
            "weight_vram_gib": self.weight_vram_gib, "engram_storage_gib": self.engram_storage_gib,
            "total_vram_gib": self.total_vram_gib(batch_size, seq_len),
        }


PRESETS: Dict[str, ModelConfig] = {
    # Planning configuration (Qwen3-30B-A3B-style backbone + 4.3B-parameter Engram tables); not a published spec.
    "qwen4_35b_a3b_engram": ModelConfig(
        name="qwen4_35b_a3b_engram", vocab_size=151936, hidden_size=2048, n_layers=48, n_heads=32,
        attention="gqa", n_kv_heads=4, head_dim=128, intermediate_size=6144, n_dense_layers=0,
        n_routed_experts=128, top_k_experts=8, n_shared_experts=0, moe_intermediate_size=768,
        engram_vocab_size=1 << 20, engram_dim=512, engram_n_tables=8, engram_resident_in_vram=False,
        engram_precision="fp8", weight_precision="fp8", embed_precision="bf16", kv_precision="fp8",
        router_precision="bf16", notes="planning config; Engram tables host/SSD-offloaded by default"),
    # Llama-3-8B geometry: 8,030,261,248 parameters.
    "dense_8b_gqa": ModelConfig(
        name="dense_8b_gqa", vocab_size=128256, hidden_size=4096, n_layers=32, n_heads=32,
        attention="gqa", n_kv_heads=8, head_dim=128, intermediate_size=14336),
    # DeepSeek-V3 geometry (main model, no MTP head): ~671B total, ~37B active, 70,272 KV bytes/token in bf16.
    "deepseek_mla_moe": ModelConfig(
        name="deepseek_mla_moe", vocab_size=129280, hidden_size=7168, n_layers=61, n_heads=128,
        attention="mla", kv_lora_rank=512, q_lora_rank=1536, qk_nope_head_dim=128, qk_rope_head_dim=64,
        v_head_dim=128, intermediate_size=18432, n_dense_layers=3, n_routed_experts=256, top_k_experts=8,
        n_shared_experts=1, moe_intermediate_size=2048),
}


def get_preset(name: str, **overrides: Any) -> ModelConfig:
    try:
        base = PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; available: {sorted(PRESETS)}") from None
    return dataclasses.replace(base, **overrides) if overrides else base


# ==========================================================================
# 3. Hardware roofline analyzer
# ==========================================================================
@dataclass(frozen=True)
class HardwareProfile:
    name: str
    memory_gb: float                      # decimal GB
    bandwidth_gb_s: float                 # decimal GB/s
    peak_tflops: Mapping[str, float]      # dense tensor-core peaks by compute class

    @property
    def bandwidth_bytes_s(self) -> float:
        return self.bandwidth_gb_s * 1e9

    def peak_flops(self, precision: str) -> float:
        """Peak FLOP/s for a precision name; falls back to the next-wider format the chip has."""
        cls = _COMPUTE_CLASS.get(precision, precision)
        for cand in {"fp4": ("fp4", "fp8", "bf16"), "fp8": ("fp8", "bf16"),
                     "bf16": ("bf16",), "fp32": ("fp32", "bf16")}[cls]:
            if cand in self.peak_tflops:
                return float(self.peak_tflops[cand]) * 1e12
        raise ValueError(f"{self.name} has no peak for {precision!r}")

    def ridge_point(self, precision: str) -> float:
        return self.peak_flops(precision) / self.bandwidth_bytes_s


HARDWARE: Dict[str, HardwareProfile] = {
    # RTX PRO 6000 Blackwell: dense peaks (half of the sparse marketing figures); override if measured otherwise.
    "RTX_PRO_6000": HardwareProfile("RTX_PRO_6000", 96.0, 1792.0, {"fp4": 2000.0, "fp8": 1000.0, "bf16": 500.0, "fp32": 125.0}),
    "H100_SXM": HardwareProfile("H100_SXM", 80.0, 3350.0, {"fp8": 1979.0, "bf16": 989.0, "fp32": 67.0}),
    "B200": HardwareProfile("B200", 192.0, 8000.0, {"fp4": 9000.0, "fp8": 4500.0, "bf16": 2250.0, "fp32": 80.0}),
}


def get_hardware(name: str, **overrides: Any) -> HardwareProfile:
    try:
        base = HARDWARE[name]
    except KeyError:
        raise KeyError(f"unknown hardware {name!r}; available: {sorted(HARDWARE)}") from None
    return dataclasses.replace(base, **overrides) if overrides else base


@dataclass
class RooflineResult:
    hardware: str
    precision: str
    flops: float
    bytes_moved: float
    arithmetic_intensity: float
    ridge_point: float
    regime: str                      # 'memory_bandwidth_bound' | 'compute_bound'
    achievable_tflops: float
    time_s: float
    tokens_per_s: float
    n_tokens: int
    fits_in_memory: Optional[bool] = None
    notes: List[str] = field(default_factory=list)


def analyze_workload(flops: float, bytes_moved: float, hw: HardwareProfile, precision: str,
                     n_tokens: int = 1, mfu: float = 1.0, bandwidth_efficiency: float = 1.0) -> RooflineResult:
    """Classic roofline: attainable FLOP/s = min(peak, AI * bandwidth)."""
    if flops <= 0 or bytes_moved <= 0:
        raise ValueError("flops and bytes_moved must be positive")
    peak = hw.peak_flops(precision) * mfu
    bw = hw.bandwidth_bytes_s * bandwidth_efficiency
    ai = flops / bytes_moved
    ridge = peak / bw
    attainable = min(peak, ai * bw)
    t = flops / attainable
    return RooflineResult(hw.name, precision, flops, bytes_moved, ai, ridge,
                          "compute_bound" if ai >= ridge else "memory_bandwidth_bound",
                          attainable / 1e12, t, n_tokens / t, n_tokens)


def decode_roofline(model: ModelConfig, hw: HardwareProfile, batch_size: int = 1, seq_len: int = 4096,
                    precision: Optional[str] = None, **eff: float) -> RooflineResult:
    """One decode step for ``batch_size`` sequences, each with ``seq_len`` cached tokens."""
    prec = precision or model.weight_precision
    flops = batch_size * (model.active_flops_per_token(seq_len) + model.lm_head_flops_per_token())
    bytes_moved = (model.weight_bytes_streamed(batch_size)
                   + batch_size * seq_len * model.kv_bytes_per_token
                   + batch_size * model.kv_bytes_per_token)  # new K/V write
    res = analyze_workload(flops, bytes_moved, hw, prec, n_tokens=batch_size, **eff)
    res.fits_in_memory = model.total_vram_gib(batch_size, seq_len) * GIB <= hw.memory_gb * 1e9
    if not res.fits_in_memory:
        res.notes.append("weights + KV cache exceed device memory")
    return res


def prefill_roofline(model: ModelConfig, hw: HardwareProfile, seq_len: int, batch_size: int = 1,
                     precision: Optional[str] = None, **eff: float) -> RooflineResult:
    """Prefill of ``seq_len`` tokens (causal attention averaged exactly; lm_head on the last token only)."""
    prec = precision or model.weight_precision
    s = seq_len
    attn = model.attention_flops_per_context_token * s * (s + 1) / 2
    per_seq = 2 * model.non_embed_active_params * s + attn + model.lm_head_flops_per_token()
    flops = batch_size * per_seq
    bytes_moved = model.weight_bytes_streamed(batch_size * s) + batch_size * s * model.kv_bytes_per_token
    res = analyze_workload(flops, bytes_moved, hw, prec, n_tokens=batch_size * s, **eff)
    res.fits_in_memory = model.total_vram_gib(batch_size, s) * GIB <= hw.memory_gb * 1e9
    return res


# ==========================================================================
# 4. Chinchilla compute-optimal allocator
# ==========================================================================
@dataclass(frozen=True)
class ScalingLawParams:
    """Hoffmann et al. (2022) parametric fit L = E + A/N^alpha + B/D^beta."""
    E: float = 1.69
    A: float = 406.4
    B: float = 410.7
    alpha: float = 0.34
    beta: float = 0.28


def scaling_loss(n_params: float, n_tokens: float, p: ScalingLawParams = ScalingLawParams()) -> float:
    return p.E + p.A / n_params ** p.alpha + p.B / n_tokens ** p.beta


@dataclass
class ChinchillaAllocation:
    compute_flops: float
    n_opt: float
    d_opt: float
    d_to_n_ratio: float
    predicted_loss: float
    compute_budget_residual: float
    rule20_n: float
    rule20_d: float
    rule20_loss: float
    loss_gap_vs_rule20: float            # rule20_loss - predicted_loss (>= 0)
    ratio_vs_rule20: float               # d_opt/n_opt divided by 20
    overtraining_multiplier: float = 1.0 # M = (D/N) / 20 of the evaluated run


def chinchilla_allocation(c_flops: float, params: ScalingLawParams = ScalingLawParams(),
                          tokens_per_param_rule: float = 20.0) -> ChinchillaAllocation:
    """Closed-form Lagrangian optimum of L(N, D) subject to 6 N D = C.

    dL/dN = 0 with D = C/(6N)  =>  N* = (alpha A / (beta B))^(1/(alpha+beta)) (C/6)^(beta/(alpha+beta)).
    """
    if c_flops <= 0:
        raise ValueError("compute budget must be positive")
    a, b = params.alpha, params.beta
    n = (a * params.A / (b * params.B)) ** (1.0 / (a + b)) * (c_flops / 6.0) ** (b / (a + b))
    d = c_flops / (6.0 * n)
    loss = scaling_loss(n, d, params)
    n20 = math.sqrt(c_flops / (6.0 * tokens_per_param_rule))
    d20 = tokens_per_param_rule * n20
    l20 = scaling_loss(n20, d20, params)
    return ChinchillaAllocation(c_flops, n, d, d / n, loss, abs(6.0 * n * d - c_flops) / c_flops,
                                n20, d20, l20, l20 - loss, d / n / tokens_per_param_rule,
                                d / n / tokens_per_param_rule)


def overtrained_allocation(c_flops: float, overtraining_multiplier: float,
                           params: ScalingLawParams = ScalingLawParams(),
                           tokens_per_param_rule: float = 20.0) -> ChinchillaAllocation:
    """Fixed-budget run trained at D/N = M * 20 (M > 1: smaller model, more tokens, cheaper inference)."""
    if overtraining_multiplier <= 0:
        raise ValueError("overtraining_multiplier must be positive")
    base = chinchilla_allocation(c_flops, params, tokens_per_param_rule)
    ratio = tokens_per_param_rule * overtraining_multiplier
    n = math.sqrt(c_flops / (6.0 * ratio))
    d = ratio * n
    loss = scaling_loss(n, d, params)
    return dataclasses.replace(
        base, n_opt=n, d_opt=d, d_to_n_ratio=ratio, predicted_loss=loss,
        compute_budget_residual=abs(6.0 * n * d - c_flops) / c_flops,
        loss_gap_vs_rule20=base.rule20_loss - loss, ratio_vs_rule20=overtraining_multiplier,
        overtraining_multiplier=overtraining_multiplier)


# ==========================================================================
# 5. LoRA / SVD energy capture and refusal-subspace orthogonality
# ==========================================================================
@dataclass
class SVDEnergyReport:
    singular_values: np.ndarray
    cumulative_energy: np.ndarray        # cumulative_energy[r-1] = energy fraction captured by rank r
    entropy_effective_rank: float        # Roy-Vetterli exp(-sum p ln p), p = s / sum(s)
    participation_ratio: float           # (sum s^2)^2 / sum s^4
    min_rank_90: int
    min_rank_95: int
    min_rank_99: int
    numerical_rank: int
    hy4_effective_rank_ref: float
    effective_rank_ratio_vs_hy4: float
    participation_ratio_vs_hy4: float

    def energy_at_rank(self, r: int) -> float:
        return float(self.cumulative_energy[min(max(r, 1), self.cumulative_energy.size) - 1])


def lora_svd_analysis(dW: Any, hy4_ref: float = HY4_EFFECTIVE_RANK_REF) -> SVDEnergyReport:
    dW = np.asarray(dW, dtype=float)
    if dW.ndim != 2:
        raise ValueError("dW must be a 2-D matrix")
    s = np.linalg.svd(dW, compute_uv=False)
    if s.size == 0 or s[0] == 0.0:
        raise ValueError("dW is the zero matrix: spectrum undefined")
    rank_tol = s[0] * max(dW.shape) * np.finfo(float).eps
    energy = s ** 2
    cum = np.cumsum(energy) / np.sum(energy)
    p = s / np.sum(s)
    nz = p[p > 0]
    erank = float(np.exp(-np.sum(nz * np.log(nz))))
    pr = float(np.sum(energy) ** 2 / np.sum(energy ** 2))

    def min_rank(frac: float) -> int:
        return int(np.searchsorted(cum, frac - 1e-12) + 1)
    return SVDEnergyReport(s, cum, erank, pr, min_rank(0.90), min_rank(0.95), min_rank(0.99),
                           int(np.sum(s > rank_tol)), hy4_ref, erank / hy4_ref, pr / hy4_ref)


def orthonormal_basis(M: Any, tol: Optional[float] = None) -> np.ndarray:
    """Orthonormal basis (columns) of the column space of M via rank-revealing SVD."""
    M = np.asarray(M, dtype=float)
    if M.ndim == 1:
        M = M[:, None]
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return np.zeros((M.shape[0], 0))
    t = tol if tol is not None else s[0] * max(M.shape) * np.finfo(float).eps
    return U[:, s > t]


def principal_angle_cosines(Qa: np.ndarray, Qb: np.ndarray) -> np.ndarray:
    """cos(theta_i) between two orthonormal bases: singular values of Qa^T Qb, descending."""
    if Qa.shape[1] == 0 or Qb.shape[1] == 0:
        return np.zeros(0)
    return np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0.0, 1.0)


@dataclass
class RefusalOrthogonalityReport:
    side: str
    capability_rank: int
    refusal_rank: int
    principal_cosines: np.ndarray
    principal_angles_deg: np.ndarray
    max_cosine_similarity: float
    subspace_overlap_fraction: float     # ||Qref^T Qcap||_F^2 / min(dim_cap, dim_ref)
    dW_clean: Optional[np.ndarray]
    leakage_abs: float                   # ||Qref^T dW_clean||_F  (left) / ||dW_clean Qref||_F (right)
    leakage_rel: float                   # leakage_abs / ||dW||_F
    leakage_verified: bool               # leakage_rel < 1e-12
    retained_energy_fraction: float      # ||dW_clean||_F^2 / ||dW||_F^2
    post_max_cosine_similarity: float


def refusal_orthogonality(dW: Any, U_ref: Any, side: str = "left", U_ref_right: Optional[Any] = None,
                          leakage_tol: float = 1e-12) -> RefusalOrthogonalityReport:
    """Measure and remove the refusal subspace from a weight update.

    ``left``:  dW_clean = (I - Qr Qr^T) dW  (output side, Qr in R^m).
    ``right``: dW_clean = dW (I - Qr Qr^T)  (input side, Qr in R^n).
    ``both``:  both projections (``U_ref`` left, ``U_ref_right`` right; right defaults to
    ``U_ref`` when dW is square).
    """
    dW = np.asarray(dW, dtype=float)
    if dW.ndim != 2:
        raise ValueError("dW must be 2-D")
    if side not in ("left", "right", "both"):
        raise ValueError("side must be 'left', 'right' or 'both'")
    m, n = dW.shape
    norm = float(np.linalg.norm(dW, "fro"))
    if norm == 0.0:
        raise ValueError("dW is the zero matrix")

    def basis(U: Any, dim: int, label: str) -> np.ndarray:
        Q = orthonormal_basis(U)
        if Q.shape[0] != dim:
            raise ValueError(f"{label} basis has dimension {Q.shape[0]}, expected {dim}")
        return Q

    Ql = basis(U_ref, m, "left refusal") if side in ("left", "both") else None
    if side == "right":
        Qr = basis(U_ref, n, "right refusal")
    elif side == "both":
        Qr = basis(U_ref if U_ref_right is None else U_ref_right, n, "right refusal")
    else:
        Qr = None
    clean = dW
    if Ql is not None:
        clean = clean - Ql @ (Ql.T @ clean)
    if Qr is not None:
        clean = clean - (clean @ Qr) @ Qr.T
    U_cap = orthonormal_basis(dW)                       # column space (output side)
    V_cap = orthonormal_basis(dW.T)                     # row space (input side)
    pairs = []
    if Ql is not None:
        pairs.append((U_cap, Ql, clean))
    if Qr is not None:
        pairs.append((V_cap, Qr, clean.T))
    cos_list, overlap_num, overlap_den = [], 0.0, 0.0
    leak = 0.0
    post_cos = 0.0
    for cap, ref, cl in pairs:
        cos = principal_angle_cosines(cap, ref)
        cos_list.append(cos)
        overlap_num += float(np.sum(cos ** 2))
        overlap_den += min(cap.shape[1], ref.shape[1])
        leak = max(leak, float(np.linalg.norm(ref.T @ cl, "fro")))
        post = orthonormal_basis(cl)
        pc = principal_angle_cosines(post, ref)
        post_cos = max(post_cos, float(pc[0]) if pc.size else 0.0)
    cos_all = np.sort(np.concatenate(cos_list))[::-1] if cos_list else np.zeros(0)
    clean_norm = float(np.linalg.norm(clean, "fro"))
    return RefusalOrthogonalityReport(
        side=side, capability_rank=U_cap.shape[1],
        refusal_rank=max((q.shape[1] for q in (Ql, Qr) if q is not None), default=0),
        principal_cosines=cos_all, principal_angles_deg=np.degrees(np.arccos(np.clip(cos_all, -1.0, 1.0))),
        max_cosine_similarity=float(cos_all[0]) if cos_all.size else 0.0,
        subspace_overlap_fraction=overlap_num / overlap_den if overlap_den else 0.0,
        dW_clean=clean, leakage_abs=leak, leakage_rel=leak / norm, leakage_verified=leak / norm < leakage_tol,
        retained_energy_fraction=clean_norm ** 2 / norm ** 2, post_max_cosine_similarity=post_cos)


# ==========================================================================
# 6. Activation-patching causal effects
# ==========================================================================
def logit_difference(logits: Any, correct: Any, incorrect: Any) -> np.ndarray:
    """logit[correct] - logit[incorrect] along the last axis (broadcast over leading axes)."""
    L = np.asarray(logits, dtype=float)
    c, w = np.asarray(correct), np.asarray(incorrect)
    return np.take_along_axis(L, c[..., None], -1)[..., 0] - np.take_along_axis(L, w[..., None], -1)[..., 0]


@dataclass
class PatchingEffect:
    clean_logit_diff: float
    corrupt_logit_diff: float
    patched_logit_diff: float
    total_effect: float                  # TE  = clean - corrupt
    indirect_effect: float               # NIE = patched - corrupt  (mediator set to clean, input corrupt)
    direct_effect: float                 # NDE = clean_frozen - corrupt (input clean, mediator frozen at corrupt)
    interaction: float                   # TE - NDE - NIE (0 when effects are additive)
    logit_diff_recovery: float           # (patched - corrupt) / (clean - corrupt)
    direct_effect_inferred: bool         # True when NDE was inferred as TE - NIE (additivity assumed)


def activation_patching_effect(clean: Any, corrupt: Any, patched: Any,
                               clean_frozen: Optional[Any] = None) -> PatchingEffect:
    """Pearl-style mediation decomposition from logit differences.

    Inputs may be scalars or per-example arrays (means are used; recovery is the ratio of means).
    ``clean_frozen`` is the logit difference of the clean run with the component held at its
    corrupted activation; omitted -> NDE = TE - NIE.
    """
    c, k, p = (float(np.mean(np.asarray(v, dtype=float))) for v in (clean, corrupt, patched))
    te = c - k
    if abs(te) < 1e-12:
        raise ValueError("clean and corrupt logit differences coincide: recovery undefined")
    nie = p - k
    if clean_frozen is None:
        nde, inferred = te - nie, True
    else:
        nde, inferred = float(np.mean(np.asarray(clean_frozen, dtype=float))) - k, False
    return PatchingEffect(c, k, p, te, nie, nde, te - nde - nie, nie / te, inferred)


@dataclass
class ComponentAttribution:
    name: str
    indirect_effect: float
    direct_effect: float
    recovery: float
    share_of_total_effect: float         # |NIE| / sum |NIE| across components
    rank: int = 0


def rank_components(clean: Any, corrupt: Any, patched_by_component: Mapping[str, Any],
                    frozen_by_component: Optional[Mapping[str, Any]] = None) -> List[ComponentAttribution]:
    """Rank components (layers/heads/MLPs) by |indirect effect| of patching them alone."""
    rows = []
    for name, patched in patched_by_component.items():
        frozen = None if frozen_by_component is None else frozen_by_component.get(name)
        e = activation_patching_effect(clean, corrupt, patched, frozen)
        rows.append(ComponentAttribution(name, e.indirect_effect, e.direct_effect, e.logit_diff_recovery, 0.0))
    total = sum(abs(r.indirect_effect) for r in rows)
    for r in rows:
        r.share_of_total_effect = abs(r.indirect_effect) / total if total else 0.0
    rows.sort(key=lambda r: (-abs(r.indirect_effect), r.name))
    for i, r in enumerate(rows, 1):
        r.rank = i
    return rows


# ==========================================================================
# AI-Res-Comp-10 verification suite
# ==========================================================================
CaseFn = Callable[[], Tuple[bool, str, Dict[str, Any]]]


def _case_prod_guard():
    import socket
    blocked = ["http://localhost:18307/v1/chat", "127.0.0.1:18307", "http://[::1]:18307/health", "0.0.0.0:18307",
               "http://gpu-box.internal:18307", "https://example.com:018307/x", "http://cere-t4:8000",
               "cere-t4.service", "systemctl restart CERE-T4.service", "http://host%3A18307/v1", "http://host:１８３０７/v1",
               "http://host/%2531%2538307", "ssh://a:18307", "tcp://cere_t4"]
    allowed = ["http://localhost:8080/v1", "127.0.0.1:18306", "http://[::1]:18308", "http://gpu0.internal:8000/v1",
               "cere-t3.service", "http://host:183070", "http://host:118307", "https://api.example.com/v1"]
    real_socket = socket.socket

    def forbid(*_a, **_k):
        raise AssertionError("guard opened a socket")
    socket.socket = forbid
    try:
        n_blocked = 0
        for e in blocked:
            try:
                assert_endpoint_allowed(e)
            except ProdEndpointBlockedError:
                n_blocked += 1
        n_allowed = sum(assert_endpoint_allowed(e) == e for e in allowed)
        port_blocked = 0
        for pt in (18307, "18307", " 18307 "):
            try:
                assert_endpoint_allowed("http://anywhere.example", port=pt)
            except ProdEndpointBlockedError:
                port_blocked += 1
        port_ok = assert_endpoint_allowed("http://anywhere.example", port=8000) == "http://anywhere.example"
    finally:
        socket.socket = real_socket
    et = now_et_iso()
    ts_ok = not et.endswith("Z") and et[-6:] in ("-04:00", "-05:00") and DEFAULT_STORAGE_ROOT.as_posix().startswith("/mnt/nas/Models/")
    ok = n_blocked == len(blocked) and n_allowed == len(allowed) and port_blocked == 3 and port_ok and ts_ok \
        and issubclass(ProdEndpointBlockedError, RuntimeError)
    return ok, f"blocked {n_blocked}/{len(blocked)}, allowed {n_allowed}/{len(allowed)}, no sockets opened", {}


def _case_dense_params():
    m = get_preset("dense_8b_gqa")
    h, I, L, V = 4096, 14336, 32, 128256
    expected = V * h * 2 + L * (2 * h * h + 2 * h * 1024 + 3 * h * I + 2 * h) + h
    ok = m.total_params == expected == 8_030_261_248
    ok &= m.kv_bytes_per_token == 2 * 8 * 128 * 32 * 2 == 131072
    ok &= abs(m.total_kv_cache_gib(4, 8192) - 4.0) < 1e-12
    ok &= m.engram_storage_gib == 0.0 and m.n_moe_layers == 0 and m.non_embed_active_params == m.total_params - 2 * V * h
    ok &= abs(m.weight_vram_gib - m.total_params * 2 / GIB) < 1e-9
    mha = ModelConfig("t", 100, 64, 2, 4, attention="mha", intermediate_size=128)
    ok &= mha.n_kv_heads == 4 and mha.head_dim == 16 and mha.kv_bytes_per_token == 2 * 4 * 16 * 2 * 2
    tied = dataclasses.replace(mha, tie_embeddings=True)
    ok &= mha.total_params - tied.total_params == 100 * 64
    fl = m.active_flops_per_token(8192)
    ok &= fl == 2 * m.non_embed_active_params + 4 * 32 * 128 * 32 * 8192
    q4 = dataclasses.replace(m, weight_precision="fp4", embed_precision="int8")
    ok &= abs(q4.weight_vram_gib - ((m.total_params - 2 * V * h) * 0.5 + 2 * V * h) / GIB) < 1e-9
    return bool(ok), f"Llama-3-8B geometry = {m.total_params:,} params exactly; KV 131072 B/token; FLOPs/token@8k={fl:.4e}", {}


def _case_mla_moe():
    m = get_preset("deepseek_mla_moe")
    b = m.breakdown()
    ok = m.kv_bytes_per_token == (512 + 64) * 61 * 2 == 70272
    ok &= 660e9 < m.total_params < 680e9 and 34e9 < m.active_params_per_token < 40e9
    ok &= b["routed_experts"] == 58 * 256 * 3 * 7168 * 2048 and b["router"] == 58 * 7168 * 256
    dense_gqa_equiv = dataclasses.replace(m, attention="gqa", n_kv_heads=128, head_dim=128)
    ok &= dense_gqa_equiv.kv_bytes_per_token / m.kv_bytes_per_token > 50
    ok &= abs(m.expected_distinct_experts(1) - 8.0) < 1e-12 and m.expected_distinct_experts(10 ** 6) > 255.999
    fp8 = dataclasses.replace(m, weight_precision="fp8", kv_precision="fp8")
    ok &= fp8.kv_bytes_per_token * 2 == m.kv_bytes_per_token and fp8.weight_vram_gib < m.weight_vram_gib * 0.55
    mla_nolora = dataclasses.replace(m, q_lora_rank=0)
    ok &= mla_nolora.attn_params_per_layer - m.attn_params_per_layer == \
        7168 * 128 * 192 - (7168 * 1536 + 1536 + 1536 * 128 * 192)
    return bool(ok), (f"DeepSeek-V3 geometry: total={m.total_params / 1e9:.1f}B active={m.active_params_per_token / 1e9:.1f}B "
                      f"KV={m.kv_bytes_per_token:.0f} B/token"), {}


def _case_engram_qwen4():
    m = get_preset("qwen4_35b_a3b_engram")
    res = dataclasses.replace(m, engram_resident_in_vram=True)
    ok = 34.0e9 < m.total_params < 36.0e9 and 2.8e9 < m.active_params_per_token < 3.4e9
    ok &= m.engram_table_params == 8 * (1 << 20) * 512 and abs(m.engram_storage_gib - 4.0) < 1e-12
    ok &= m.kv_bytes_per_token == 2 * 4 * 128 * 48 * 1 == 49152
    ok &= abs((res.weight_vram_gib - m.weight_vram_gib) - m.engram_storage_gib) < 1e-9
    ok &= abs(m.total_vram_gib(8, 32768) - (m.weight_vram_gib + 8 * 32768 * 49152 / GIB)) < 1e-9
    ok &= m.engram_lookup_params == 4096 and m.engram_proj_params == 8 * 512 * 2048
    no_engram = dataclasses.replace(m, engram_n_tables=0, engram_vocab_size=0, engram_dim=0)
    ok &= m.total_params - no_engram.total_params == m.engram_table_params + m.engram_proj_params
    ok &= m.non_embed_active_params - no_engram.non_embed_active_params == m.engram_proj_params
    hw = HARDWARE["RTX_PRO_6000"]
    fit = m.total_vram_gib(16, 32768) * GIB <= hw.memory_gb * 1e9
    ok &= fit and m.weight_vram_gib < res.weight_vram_gib
    return bool(ok), (f"total={m.total_params / 1e9:.2f}B active={m.active_params_per_token / 1e9:.2f}B "
                      f"engram={m.engram_storage_gib:.1f} GiB off-VRAM, weights VRAM={m.weight_vram_gib:.2f} GiB"), m.summary(16, 32768)


def _case_roofline_hw():
    r = HARDWARE
    ok = abs(r["B200"].ridge_point("fp8") - 4500e12 / 8000e9) < 1e-9 and abs(r["B200"].ridge_point("fp8") - 562.5) < 1e-9
    ok &= abs(r["H100_SXM"].ridge_point("bf16") - 989e12 / 3350e9) < 1e-9
    ok &= abs(r["RTX_PRO_6000"].ridge_point("bf16") - 500e12 / 1792e9) < 1e-9
    ok &= r["H100_SXM"].peak_flops("fp4") == 1979e12 and r["B200"].peak_flops("int4") == 9000e12  # fallback / alias
    w = analyze_workload(1e12, 1e9, r["H100_SXM"], "bf16")  # AI = 1000 > ridge 295
    ok &= w.regime == "compute_bound" and abs(w.achievable_tflops - 989.0) < 1e-9 and abs(w.time_s - 1e12 / 989e12) < 1e-15
    w = analyze_workload(1e9, 1e9, r["H100_SXM"], "bf16")  # AI = 1
    ok &= w.regime == "memory_bandwidth_bound" and abs(w.achievable_tflops - 3.35) < 1e-9
    edge = analyze_workload(r["B200"].ridge_point("fp8") * 1e9, 1e9, r["B200"], "fp8")
    ok &= edge.regime == "compute_bound" and abs(edge.achievable_tflops - 4500.0) < 1e-6
    ov = get_hardware("H100_SXM", bandwidth_gb_s=1675.0)
    ok &= abs(ov.ridge_point("bf16") - 2 * r["H100_SXM"].ridge_point("bf16")) < 1e-9 and r["H100_SXM"].bandwidth_gb_s == 3350.0
    d8 = get_preset("dense_8b_gqa")
    dec = decode_roofline(d8, r["H100_SXM"], batch_size=1, seq_len=0)
    bytes_exact = (d8.total_params - d8.vocab_size * d8.hidden_size) * 2 + d8.hidden_size * 2 + d8.kv_bytes_per_token  # one embedding row, full lm_head
    ok &= dec.regime == "memory_bandwidth_bound" and abs(dec.bytes_moved - bytes_exact) < 1
    ok &= abs(dec.tokens_per_s - 3350e9 / bytes_exact) / dec.tokens_per_s < 1e-12
    big = decode_roofline(d8, r["H100_SXM"], batch_size=2048, seq_len=0)
    ok &= big.regime == "compute_bound" and big.tokens_per_s > 50 * dec.tokens_per_s
    prev = [decode_roofline(d8, r["B200"], batch_size=b, seq_len=2048).tokens_per_s for b in (1, 2, 4, 8, 16, 32)]
    ok &= all(a < b for a, b in zip(prev, prev[1:]))
    return bool(ok), f"ridge B200/fp8={r['B200'].ridge_point('fp8'):.1f}; 8B decode B=1 {dec.tokens_per_s:.0f} tok/s ceiling on H100", {}


def _case_roofline_qwen4():
    m = get_preset("qwen4_35b_a3b_engram")
    hw = HARDWARE["RTX_PRO_6000"]
    d1 = decode_roofline(m, hw, batch_size=1, seq_len=8192)
    d64 = decode_roofline(m, hw, batch_size=64, seq_len=8192)
    d4096 = decode_roofline(m, hw, batch_size=4096, seq_len=0)
    pre = prefill_roofline(m, hw, seq_len=8192)
    short = prefill_roofline(m, hw, seq_len=16)
    ok = d1.regime == "memory_bandwidth_bound" and pre.regime == "compute_bound" and d4096.regime == "compute_bound"
    # B=1: every active expert streamed once -> bytes ~ active weights (fp8) + head (bf16) + KV
    expect_w = (m.non_embed_active_params - m.engram_proj_params) * 1.0 + m.engram_proj_params + m.lm_head_params * 2.0
    ok &= 0.97 < (d1.bytes_moved - 8192 * m.kv_bytes_per_token) / expect_w < 1.05
    ok &= abs(d1.arithmetic_intensity - d1.flops / d1.bytes_moved) < 1e-9 and d1.tokens_per_s < 1792e9 / expect_w * 1.001
    ok &= d64.tokens_per_s > 3 * d1.tokens_per_s and d1.fits_in_memory and d64.fits_in_memory
    ok &= pre.arithmetic_intensity > 100 * d1.arithmetic_intensity and short.arithmetic_intensity < pre.arithmetic_intensity
    res = dataclasses.replace(m, engram_resident_in_vram=True)
    ok &= decode_roofline(res, hw, 1, 8192).bytes_moved > d1.bytes_moved
    p = prefill_roofline(m, hw, seq_len=2048)
    flops_exact = 2 * m.non_embed_active_params * 2048 + m.attention_flops_per_context_token * 2048 * 2049 / 2 + m.lm_head_flops_per_token()
    ok &= abs(p.flops - flops_exact) / flops_exact < 1e-12
    return bool(ok), (f"decode B=1 {d1.tokens_per_s:.0f} tok/s (mem-bound), B=64 {d64.tokens_per_s:.0f}; "
                      f"prefill 8k {pre.tokens_per_s:.0f} tok/s ({pre.regime})"), {}


def _case_chinchilla():
    p = ScalingLawParams()
    ok = True
    worst_grad = 0.0
    worst_grid = 0.0
    for c in (1e18, 5.76e23, 1e25, 1e27):
        a = chinchilla_allocation(c)
        ok &= a.compute_budget_residual < 1e-12 and a.predicted_loss <= a.rule20_loss
        ok &= a.loss_gap_vs_rule20 >= 0 and abs(a.ratio_vs_rule20 - a.d_to_n_ratio / 20) < 1e-12

        def L(logn: float) -> float:
            n = math.exp(logn)
            return scaling_loss(n, c / (6 * n), p)
        x, h = math.log(a.n_opt), 1e-5
        grad = (L(x + h) - L(x - h)) / (2 * h)
        worst_grad = max(worst_grad, abs(grad))
        grid = min(L(x + dx / 100.0) for dx in range(-300, 301))
        worst_grid = max(worst_grid, a.predicted_loss - grid)
        ok &= a.predicted_loss <= grid + 1e-12 and 1.0 < a.d_to_n_ratio < 200.0
    ok &= worst_grad < 1e-6
    sym = chinchilla_allocation(1e24, ScalingLawParams(E=1.0, A=100.0, B=100.0, alpha=0.3, beta=0.3))
    ok &= abs(sym.d_to_n_ratio - 1.0) < 1e-12 and abs(sym.n_opt - math.sqrt(1e24 / 6)) / sym.n_opt < 1e-12
    base = chinchilla_allocation(1e24)
    ok &= abs(base.n_opt - (0.34 * 406.4 / (0.28 * 410.7)) ** (1 / 0.62) * (1e24 / 6) ** (0.28 / 0.62)) / base.n_opt < 1e-12
    ot = [overtrained_allocation(1e24, M) for M in (1, 2, 5, 20)]
    ok &= abs(ot[0].predicted_loss - ot[0].rule20_loss) < 1e-12 and all(o.compute_budget_residual < 1e-12 for o in ot)
    ok &= all(o.predicted_loss >= base.predicted_loss - 1e-12 for o in ot)
    ok &= all(a.n_opt > b.n_opt for a, b in zip(ot, ot[1:])) and all(o.overtraining_multiplier == M for o, M in zip(ot, (1, 2, 5, 20)))
    return bool(ok), (f"C=5.76e23: N*={chinchilla_allocation(5.76e23).n_opt:.3e} D*={chinchilla_allocation(5.76e23).d_opt:.3e} "
                      f"D/N={chinchilla_allocation(5.76e23).d_to_n_ratio:.1f}; |dL/dlnN|<{worst_grad:.1e}"), {}


def _case_lora_svd():
    rng = np.random.default_rng(14)
    m, n = 64, 48
    U, _ = np.linalg.qr(rng.standard_normal((m, 8)))
    V, _ = np.linalg.qr(rng.standard_normal((n, 8)))

    def make(s: Sequence[float]) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        return (U[:, :s.size] * s) @ V[:, :s.size].T
    flat = lora_svd_analysis(make([3.0] * 4))
    ok = abs(flat.entropy_effective_rank - 4.0) < 1e-10 and abs(flat.participation_ratio - 4.0) < 1e-10
    ok &= flat.min_rank_90 == 4 and flat.numerical_rank == 4 and abs(flat.energy_at_rank(2) - 0.5) < 1e-12
    one = lora_svd_analysis(make([5.0]))
    ok &= abs(one.entropy_effective_rank - 1.0) < 1e-12 and one.min_rank_99 == 1
    s = [4.0, 2.0, 1.0, 0.5]
    sp = lora_svd_analysis(make(s))
    p = np.array(s) / sum(s)
    en = np.array(s) ** 2 / np.sum(np.array(s) ** 2)
    ok &= abs(sp.entropy_effective_rank - math.exp(-np.sum(p * np.log(p)))) < 1e-12
    ok &= abs(sp.participation_ratio - 1.0 / np.sum(en ** 2)) < 1e-12
    ok &= np.all(np.diff(sp.cumulative_energy) >= -1e-15) and abs(sp.cumulative_energy[-1] - 1.0) < 1e-12
    ok &= sp.min_rank_90 == 2 and sp.min_rank_95 == 3 and sp.min_rank_99 == 4
    ok &= abs(sp.effective_rank_ratio_vs_hy4 - sp.entropy_effective_rank / HY4_EFFECTIVE_RANK_REF) < 1e-15
    # spectrum tuned to land near the live Hy4 rank-2.14 law
    lam = next(l for l in np.linspace(0.05, 1.0, 20000) if lora_svd_analysis(make([1.0, l, l * l, l ** 3])).entropy_effective_rank >= 2.14)
    hy = lora_svd_analysis(make([1.0, lam, lam ** 2, lam ** 3]))
    ok &= abs(hy.entropy_effective_rank - 2.14) < 2e-3 and abs(hy.effective_rank_ratio_vs_hy4 - 1.0) < 1e-3
    noisy = make([4.0, 2.0]) + 1e-3 * rng.standard_normal((m, n))
    nr = lora_svd_analysis(noisy)
    ok &= nr.min_rank_95 == 2 and nr.numerical_rank == n and nr.entropy_effective_rank > lora_svd_analysis(make([4.0, 2.0])).entropy_effective_rank
    try:
        lora_svd_analysis(np.zeros((3, 3)))
        ok = False
    except ValueError:
        pass
    return bool(ok), f"effective rank(flat4)=4, PR=4; tuned spectrum erank={hy.entropy_effective_rank:.4f} vs Hy4 {HY4_EFFECTIVE_RANK_REF}", {}


def _case_refusal_orthogonality():
    rng = np.random.default_rng(31)
    m, n, k = 40, 30, 3
    # two planes in R^4 at known principal angles
    th, ph = 0.6, 1.1
    Qa = np.eye(4)[:, :2]
    Qb = np.stack([math.cos(th) * np.eye(4)[:, 0] + math.sin(th) * np.eye(4)[:, 2],
                   math.cos(ph) * np.eye(4)[:, 1] + math.sin(ph) * np.eye(4)[:, 3]], axis=1)
    cs = principal_angle_cosines(Qa, Qb)
    ok = np.allclose(cs, sorted([math.cos(th), math.cos(ph)], reverse=True), atol=1e-14)
    Uref = rng.standard_normal((m, k))
    cap = rng.standard_normal((m, 5)) @ rng.standard_normal((5, n))
    Qref = orthonormal_basis(Uref)
    refusal_part = Qref @ rng.standard_normal((k, n))
    dW = cap + 3.0 * refusal_part
    rep = refusal_orthogonality(dW, Uref, side="left")
    expect = cap - Qref @ (Qref.T @ cap)
    ok &= rep.leakage_verified and rep.leakage_rel < 1e-12 and np.allclose(rep.dW_clean, expect, atol=1e-11)
    ok &= rep.max_cosine_similarity > 0.5 and rep.post_max_cosine_similarity < 1e-10 and rep.retained_energy_fraction < 1.0
    ok &= 0.0 < rep.subspace_overlap_fraction <= 1.0 + 1e-12 and rep.refusal_rank == k and rep.capability_rank == 5 + k
    idem = refusal_orthogonality(rep.dW_clean, Uref, side="left")
    ok &= np.allclose(idem.dW_clean, rep.dW_clean, atol=1e-12) and idem.max_cosine_similarity < 1e-10
    # already-orthogonal update: nothing removed
    perp = rep.dW_clean
    p2 = refusal_orthogonality(perp, Uref)
    ok &= abs(p2.retained_energy_fraction - 1.0) < 1e-12 and p2.subspace_overlap_fraction < 1e-20 + 1e-18
    # right-sided and both-sided projection
    Vref = rng.standard_normal((n, 2))
    Qv = orthonormal_basis(Vref)
    right = refusal_orthogonality(dW, Vref, side="right")
    ok &= right.leakage_verified and np.allclose(right.dW_clean, dW - (dW @ Qv) @ Qv.T, atol=1e-11) and np.linalg.norm(right.dW_clean @ Qv) < 1e-11
    both = refusal_orthogonality(dW, Uref, side="both", U_ref_right=Vref)
    ok &= both.leakage_verified and np.linalg.norm(Qref.T @ both.dW_clean) < 1e-11 and np.linalg.norm(both.dW_clean @ Qv) < 1e-11
    # basis given as dependent columns -> rank-revealing orthonormalization
    dep = np.hstack([Uref, Uref[:, :1] + Uref[:, 1:2]])
    ok &= orthonormal_basis(dep).shape[1] == k
    # batch of random trials
    worst = 0.0
    for _ in range(40):
        d = rng.standard_normal((m, n)) * 10 ** rng.uniform(-3, 3)
        r = refusal_orthogonality(d, rng.standard_normal((m, int(rng.integers(1, 6)))))
        worst = max(worst, r.leakage_rel)
    ok &= worst < 1e-12
    try:
        refusal_orthogonality(dW, rng.standard_normal((m + 1, 2)))
        ok = False
    except ValueError:
        pass
    return bool(ok), f"principal angles exact; leakage_rel={rep.leakage_rel:.1e} (worst over 40 trials {worst:.1e})", {}


def _case_activation_patching():
    rng = np.random.default_rng(77)
    d_in, d_h, n_vocab, n_ex = 6, 8, 5, 32
    W1 = rng.standard_normal((d_h, d_in))
    W2 = rng.standard_normal((n_vocab, d_h))
    X1 = rng.standard_normal((n_ex, d_in))
    X0 = rng.standard_normal((n_ex, d_in))
    corr = np.zeros(n_ex, dtype=int)
    wrong = np.ones(n_ex, dtype=int)

    def run(x: np.ndarray, patch: Optional[Mapping[int, np.ndarray]] = None) -> np.ndarray:
        h = np.tanh(x @ W1.T)
        if patch:
            h = h.copy()
            for j, v in patch.items():
                h[:, j] = v
        return h @ W2.T
    ld = lambda lg: logit_difference(lg, corr, wrong)
    clean, corrupt = ld(run(X1)), ld(run(X0))
    h1, h0 = np.tanh(X1 @ W1.T), np.tanh(X0 @ W1.T)
    patched_all = ld(run(X0, {j: h1[:, j] for j in range(d_h)}))
    frozen_all = ld(run(X1, {j: h0[:, j] for j in range(d_h)}))
    full = activation_patching_effect(clean, corrupt, patched_all, frozen_all)
    ok = abs(full.logit_diff_recovery - 1.0) < 1e-12 and abs(full.indirect_effect - full.total_effect) < 1e-12
    ok &= abs(full.direct_effect) < 1e-12 and abs(full.interaction) < 1e-12
    # additive readout: logit-diff is linear in h, so NIE_j are additive and recoveries sum to 1
    patched = {f"h{j}": ld(run(X0, {j: h1[:, j]})) for j in range(d_h)}
    frozen = {f"h{j}": ld(run(X1, {j: h0[:, j]})) for j in range(d_h)}
    ranking = rank_components(clean, corrupt, patched, frozen)
    ok &= abs(sum(r.recovery for r in ranking) - 1.0) < 1e-12 and [r.rank for r in ranking] == list(range(1, d_h + 1))
    ok &= all(abs(a.indirect_effect) >= abs(b.indirect_effect) for a, b in zip(ranking, ranking[1:]))
    wd = W2[0] - W2[1]
    analytic = {f"h{j}": float(np.mean(wd[j] * (h1[:, j] - h0[:, j]))) for j in range(d_h)}
    ok &= all(abs(r.indirect_effect - analytic[r.name]) < 1e-12 for r in ranking)
    ok &= abs(sum(r.share_of_total_effect for r in ranking) - 1.0) < 1e-12 and ranking[0].name == max(analytic, key=lambda k: abs(analytic[k]))
    ok &= all(abs(r.direct_effect - (full.total_effect - r.indirect_effect)) < 1e-12 for r in ranking)
    # inferred NDE when no frozen runs are supplied
    inf = activation_patching_effect(clean, corrupt, patched["h0"])
    ok &= inf.direct_effect_inferred and abs(inf.interaction) < 1e-15
    # non-additive mediator pair: y = m1*m2 -> TE = NDE + NIE + interaction exactly
    y = lambda m1, m2: m1 * m2
    c, k = y(2.0, 3.0), y(1.0, 1.0)
    nie = y(1.0, 3.0) - k
    nde = y(2.0, 1.0) - k
    e = activation_patching_effect(c, k, y(1.0, 3.0), y(2.0, 1.0))
    ok &= abs(e.total_effect - 5.0) < 1e-15 and abs(e.indirect_effect - nie) < 1e-15 and abs(e.direct_effect - nde) < 1e-15
    ok &= abs(e.interaction - (5.0 - nie - nde)) < 1e-15 and abs(e.interaction - 2.0) < 1e-15 and abs(e.logit_diff_recovery - 0.4) < 1e-15
    # logit_difference helper and degenerate input
    lg = np.array([[1.0, 4.0, 2.0], [0.0, -1.0, 3.0]])
    ok &= np.allclose(logit_difference(lg, np.array([1, 2]), np.array([0, 0])), [3.0, 3.0])
    try:
        activation_patching_effect(1.0, 1.0, 1.0)
        ok = False
    except ValueError:
        pass
    return bool(ok), (f"full patch recovery=1; additive recoveries sum to 1; top component {ranking[0].name} "
                      f"(recovery {ranking[0].recovery:.3f}); interaction identity exact"), {}


_CASES: List[Tuple[str, str, CaseFn]] = [
    ("AIRES-01", "Prod :18307 / cere-t4 hard-block guard (no sockets, evasion forms)", _case_prod_guard),
    ("AIRES-02", "Exact dense GQA parameter, KV and FLOP accounting (Llama-3-8B geometry)", _case_dense_params),
    ("AIRES-03", "DeepSeek MLA + MoE: latent KV bytes, total/active params, expert coverage", _case_mla_moe),
    ("AIRES-04", "Qwen4-35B-A3B Engram: params, KV, VRAM vs host/SSD-offloaded tables", _case_engram_qwen4),
    ("AIRES-05", "Roofline ridge points, regimes and decode ceiling (RTX PRO 6000/H100/B200)", _case_roofline_hw),
    ("AIRES-06", "Qwen4-35B-A3B Engram decode/prefill roofline on RTX PRO 6000", _case_roofline_qwen4),
    ("AIRES-07", "Chinchilla (N*, D*) closed form vs gradient/grid optimum and overtraining", _case_chinchilla),
    ("AIRES-08", "LoRA SVD energy capture, entropy effective rank, participation ratio vs Hy4 2.14", _case_lora_svd),
    ("AIRES-09", "Refusal-subspace principal angles and exact projection (leakage < 1e-12)", _case_refusal_orthogonality),
    ("AIRES-10", "Activation patching: mediation decomposition, recovery and component ranking", _case_activation_patching),
]


def run_verification_suite() -> VerificationSuiteReport:
    results: List[VerificationCaseResult] = []
    for case_id, title, fn in _CASES:
        t0 = time.perf_counter()
        try:
            passed, detail, metrics = fn()
        except Exception as exc:  # a crashing case is a failing case
            passed, detail, metrics = False, f"exception: {type(exc).__name__}: {exc}", {}
        results.append(VerificationCaseResult(case_id, title, bool(passed), detail, metrics,
                                              time.perf_counter() - t0))
    n_pass = sum(r.passed for r in results)
    return VerificationSuiteReport(
        suite_id=SUITE_ID, domain_id=DOMAIN_ID, total=len(results), passed=n_pass,
        failed=len(results) - n_pass, all_passed=n_pass == len(results),
        cases=results, generated_at_et=now_et_iso(),
    )


if __name__ == "__main__":
    rep = run_verification_suite()
    for c in rep.cases:
        print(f"{'PASS' if c.passed else 'FAIL'} {c.case_id} {c.title} :: {c.detail}")
    print(f"{rep.suite_id}: {rep.passed}/{rep.total}")
