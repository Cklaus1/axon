#!/usr/bin/env python3
"""Wave 41: GPU-trainable H9 / H10 / H11 blocks on top of ``CereArchV3Model``.

Clean-room PyTorch implementations (with graceful ``TORCH_AVAILABLE`` fallback):

  * ``PleNgramMemoryLayer`` (H10, Qwen4-inspired Layer-1 PLE N-gram conditional memory):
    strictly causal rolling polynomial bigram/trigram token-id hash -> embedding memory,
    Q/K-RMSNorm scalar gate, strictly causal 4-tap depthwise Conv1d, residual add.
  * ``DflyConfidenceHead`` (H11, Hy4-inspired): post-backbone ``hidden_correction``
    residual MLP plus a calibrated scalar ``confidence_head`` with an auxiliary
    BCE calibration loss against detached next-token-correctness targets.
  * ``CereArchV4Model`` / ``CereArchV4Config``: variant toggle
    ``h9`` (V3 + fused LatentMoE) < ``h10`` (+ PLE n-gram memory at Layer 1)
    < ``h11`` (+ Dfly confidence head before ``lm_head``).

All timestamps strictly use Eastern Time (``America/New_York``, ET) - never UTC.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from tools.cere_intelligence.arch_coevolution_v3_frontier import (  # type: ignore[no-redef]
        TORCH_AVAILABLE,
        CereArchV3Config,
        build_cere_arch_0009_micro_config,
        format_et,
        format_et_iso,
        require_torch,
    )
else:
    from .arch_coevolution_v3_frontier import (
        TORCH_AVAILABLE,
        CereArchV3Config,
        build_cere_arch_0009_micro_config,
        format_et,
        format_et_iso,
        require_torch,
    )

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if __package__ in (None, ""):
        from tools.cere_intelligence.arch_coevolution_v3_frontier import (  # type: ignore[no-redef]
            CereArchV3Model,
            RMSNorm,
        )
    else:
        from .arch_coevolution_v3_frontier import CereArchV3Model, RMSNorm
else:  # pragma: no cover - graceful fallback when torch absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

SCHEMA_ARCH_V4_CONFIG = "cere.wave41.arch_v4_config/v1"
SUPPORTED_V4_VARIANTS: tuple[str, ...] = ("h9", "h10", "h11")

# Rolling polynomial n-gram hash primes (token_t * m0 + token_{t-1} * m1 + token_{t-2} * m2).
PLE_HASH_M0 = 1000003
PLE_HASH_M1 = 1000033
PLE_HASH_M2 = 1000037
PLE_CONV_KERNEL = 4


# ---------------------------------------------------------------------------
# Config (stdlib only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CereArchV4Config:
    """H9 / H10 / H11 variant configuration layered over :class:`CereArchV3Config`."""

    base: CereArchV3Config = dataclasses.field(default_factory=CereArchV3Config)
    variant: str = "h11"
    use_fused_moe: bool = True
    # H10: PLE n-gram memory
    ple_layer_idx: int = 1
    ple_num_buckets: int = 4096
    ple_mem_dim: int = 64
    # H11: Dfly confidence head
    dfly_corr_hidden_dim: int = 128
    dfly_conf_hidden_dim: int = 64
    dfly_residual_scale_init: float = 0.1
    dfly_aux_loss_weight: float = 0.05
    schema_version: str = SCHEMA_ARCH_V4_CONFIG

    def __post_init__(self) -> None:
        if self.variant not in SUPPORTED_V4_VARIANTS:
            raise ValueError(
                f"variant must be one of {SUPPORTED_V4_VARIANTS}, got {self.variant!r}"
            )
        if self.ple_num_buckets < 1 or self.ple_mem_dim < 1:
            raise ValueError("ple_num_buckets and ple_mem_dim must be >= 1")
        if not (0 <= self.ple_layer_idx < max(self.base.num_layers, 1)):
            raise ValueError(
                f"ple_layer_idx ({self.ple_layer_idx}) must be in [0, {self.base.num_layers})"
            )
        if self.dfly_corr_hidden_dim < 1 or self.dfly_conf_hidden_dim < 1:
            raise ValueError("dfly hidden dims must be >= 1")
        if self.dfly_aux_loss_weight < 0.0:
            raise ValueError("dfly_aux_loss_weight must be >= 0")

    @property
    def uses_ple(self) -> bool:
        return self.variant in ("h10", "h11")

    @property
    def uses_dfly(self) -> bool:
        return self.variant == "h11"

    def v3_config(self) -> CereArchV3Config:
        """Base V3 config with the fused-MoE toggle applied."""
        return dataclasses.replace(self.base, use_fused_moe=bool(self.use_fused_moe))

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["base"] = self.v3_config().to_dict()
        out["generated_at_et"] = format_et()
        out["generated_at_et_iso"] = format_et_iso()
        return out


def build_cere_arch_v4_micro_config(
    variant: str = "h11",
    *,
    kda_ratio: str = "4:1",
    vocab_size: int = 256,
    d_model: int = 32,
    num_layers: int = 5,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    d_latent: int = 16,
    num_experts: int = 8,
    top_k_experts: int = 2,
    max_seq_len: int = 512,
    use_fused_moe: bool = True,
    ple_num_buckets: int = 128,
    ple_mem_dim: int = 16,
    dfly_corr_hidden_dim: int = 32,
    dfly_conf_hidden_dim: int = 16,
    dfly_aux_loss_weight: float = 0.05,
) -> CereArchV4Config:
    """Compact V4 config for fast CPU/GPU forward+backward verification."""
    base = build_cere_arch_0009_micro_config(
        kda_ratio=kda_ratio,
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        d_latent=d_latent,
        num_experts=num_experts,
        top_k_experts=top_k_experts,
        max_seq_len=max_seq_len,
    )
    return CereArchV4Config(
        base=base,
        variant=variant,
        use_fused_moe=use_fused_moe,
        ple_layer_idx=min(1, max(num_layers - 1, 0)),
        ple_num_buckets=ple_num_buckets,
        ple_mem_dim=ple_mem_dim,
        dfly_corr_hidden_dim=dfly_corr_hidden_dim,
        dfly_conf_hidden_dim=dfly_conf_hidden_dim,
        dfly_aux_loss_weight=dfly_aux_loss_weight,
    )


# ---------------------------------------------------------------------------
# PyTorch modules
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    def ple_ngram_hashes(
        input_ids: torch.Tensor, num_buckets: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal bigram / trigram bucket ids for ``input_ids`` of shape ``(B, T)``.

        Position ``t`` only reads ``x_t``, ``x_{t-1}``, ``x_{t-2}`` (zero-padded on the left),
        so there is zero future leakage.
        """
        ids = input_ids.to(torch.long)
        prev1 = F.pad(ids, (1, 0))[:, : ids.size(1)]
        prev2 = F.pad(ids, (2, 0))[:, : ids.size(1)]
        bigram = torch.remainder(ids * PLE_HASH_M0 + prev1 * PLE_HASH_M1, num_buckets)
        trigram = torch.remainder(
            ids * PLE_HASH_M0 + prev1 * PLE_HASH_M1 + prev2 * PLE_HASH_M2, num_buckets
        )
        return bigram, trigram


    class PleNgramMemoryLayer(nn.Module):
        """H10 Layer-1 PLE N-gram conditional memory (strictly causal)."""

        def __init__(self, d_model: int, num_buckets: int = 4096, mem_dim: int = 64) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.num_buckets = int(num_buckets)
            self.mem_dim = int(mem_dim)
            self.bigram_table = nn.Embedding(self.num_buckets, self.mem_dim)
            self.trigram_table = nn.Embedding(self.num_buckets, self.mem_dim)
            nn.init.normal_(self.bigram_table.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.trigram_table.weight, mean=0.0, std=0.02)

            self.hidden_norm = RMSNorm(self.d_model)
            self.q_proj = nn.Linear(self.d_model, self.mem_dim, bias=False)
            self.q_norm = RMSNorm(self.mem_dim)
            self.k_proj = nn.Linear(self.mem_dim, self.mem_dim, bias=False)
            self.k_norm = RMSNorm(self.mem_dim)
            self.v_proj = nn.Linear(self.mem_dim, self.mem_dim, bias=False)
            self.conv = nn.Conv1d(
                self.mem_dim,
                self.mem_dim,
                kernel_size=PLE_CONV_KERNEL,
                groups=self.mem_dim,
                bias=True,
            )
            self.out_proj = nn.Linear(self.mem_dim, self.d_model, bias=False)

        def delta(self, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
            """Memory residual for 3D ``hidden`` (B, T, D) given ``input_ids`` (B, T)."""
            bigram, trigram = ple_ngram_hashes(input_ids, self.num_buckets)
            mem = self.bigram_table(bigram) + self.trigram_table(trigram)  # (B, T, M)
            q = self.q_norm(self.q_proj(self.hidden_norm(hidden)))
            k = self.k_norm(self.k_proj(mem))
            gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.mem_dim))
            v_proj_out = self.v_proj(mem)
            v = v_proj_out * gate.to(dtype=v_proj_out.dtype)  # (B, T, M)
            # Strictly causal depthwise conv: explicit left pad of kernel_size - 1.
            conv_in = F.pad(v.transpose(1, 2), (PLE_CONV_KERNEL - 1, 0))
            conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
            return self.out_proj(conv_out)

        def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
            """Add the memory residual to ``hidden`` (3D, or 4D hyper-connection streams)."""
            if hidden.dim() == 4:
                collapsed = hidden.mean(dim=2)
                d = self.delta(collapsed, input_ids)
                return hidden + d.to(dtype=hidden.dtype).unsqueeze(2)
            if hidden.dim() != 3:
                raise ValueError(f"hidden must be 3D or 4D, got {hidden.dim()}D")
            d = self.delta(hidden, input_ids)
            return hidden + d.to(dtype=hidden.dtype)


    class DflyConfidenceHead(nn.Module):
        """H11 post-backbone hidden-correction MLP + calibrated scalar confidence head."""

        def __init__(
            self,
            d_model: int,
            corr_hidden_dim: int = 128,
            conf_hidden_dim: int = 64,
            residual_scale_init: float = 0.1,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.corr_norm = RMSNorm(self.d_model)
            self.corr_fc1 = nn.Linear(self.d_model, int(corr_hidden_dim), bias=True)
            self.corr_fc2 = nn.Linear(int(corr_hidden_dim), self.d_model, bias=True)
            self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))
            self.conf_norm = RMSNorm(self.d_model)
            self.conf_fc1 = nn.Linear(self.d_model, int(conf_hidden_dim), bias=True)
            self.conf_fc2 = nn.Linear(int(conf_hidden_dim), 1, bias=True)

        def hidden_correction(self, hidden: torch.Tensor) -> torch.Tensor:
            delta = self.corr_fc2(F.silu(self.corr_fc1(self.corr_norm(hidden))))
            return hidden + (self.residual_scale * delta).to(hidden.dtype)

        def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
            corrected = self.hidden_correction(hidden)
            conf_logits = self.conf_fc2(F.silu(self.conf_fc1(self.conf_norm(corrected))))
            conf_logits = conf_logits.squeeze(-1).float()  # (B, T)
            token_conf = torch.sigmoid(conf_logits)
            return {
                "corrected_hidden": corrected,
                "confidence_logits": conf_logits,
                "token_confidence": token_conf,
                "sequence_confidence": token_conf.mean(dim=-1),
            }

        @staticmethod
        def compute_calibration_loss(
            confidence_logits: torch.Tensor,
            lm_logits: torch.Tensor,
            labels: torch.Tensor,
            ignore_index: int = -100,
        ) -> torch.Tensor:
            """BCE between confidence at ``t`` and correctness of argmax next-token ``t+1``.

            Targets are detached; the loss is computed in FP32 (autocast-safe). If every
            target is ignored, a finite zero that stays connected to the graph is returned.
            """
            conf = confidence_logits[:, :-1].float()
            shift_labels = labels[:, 1:]
            valid = shift_labels != ignore_index
            if not bool(valid.any()):
                return confidence_logits.float().sum() * 0.0
            with torch.no_grad():
                pred = lm_logits[:, :-1].detach().argmax(dim=-1)
                target = (pred == shift_labels).float()
            with torch.autocast(device_type=conf.device.type, enabled=False):
                per_tok = F.binary_cross_entropy_with_logits(conf, target, reduction="none")
                mask = valid.float()
                return (per_tok * mask).sum() / mask.sum().clamp_min(1.0)


    class CereArchV4Model(nn.Module):
        """H9 / H10 / H11 model built on :class:`CereArchV3Model` (``self.backbone``)."""

        def __init__(self, cfg: CereArchV4Config) -> None:
            super().__init__()
            self.cfg = cfg
            self.variant = cfg.variant
            self.backbone = CereArchV3Model(cfg.v3_config())
            d_model = cfg.base.d_model
            self.ple = (
                PleNgramMemoryLayer(d_model, cfg.ple_num_buckets, cfg.ple_mem_dim)
                if cfg.uses_ple
                else None
            )
            self.dfly = (
                DflyConfidenceHead(
                    d_model,
                    corr_hidden_dim=cfg.dfly_corr_hidden_dim,
                    conf_hidden_dim=cfg.dfly_conf_hidden_dim,
                    residual_scale_init=cfg.dfly_residual_scale_init,
                )
                if cfg.uses_dfly
                else None
            )

        def forward(
            self,
            input_ids: torch.Tensor,
            labels: torch.Tensor | None = None,
            update_moe_bias: bool = False,
            return_router_stats: bool = False,
        ) -> dict[str, Any]:
            bb = self.backbone
            v3 = bb.cfg
            x = bb.embed_tokens(input_ids)
            if v3.use_hyper_connections and len(bb.layers) > 0:
                hc0 = bb.layers[0].hc_head_attn
                state = hc0.expand_streams(x) if hc0 is not None else x
            else:
                state = x

            layer_router_stats: dict[int, dict[str, Any]] = {}
            router_probs_list: list[torch.Tensor] = []
            for idx, layer in enumerate(bb.layers):
                res = layer(
                    state,
                    input_ids,
                    update_moe_bias=update_moe_bias,
                    return_router_stats=return_router_stats,
                )
                if return_router_stats:
                    state, stats = res
                    if stats is not None:
                        router_probs_list.append(stats["router_probs"])
                        layer_router_stats[layer.layer_idx] = {
                            k: v for k, v in stats.items() if k != "router_probs"
                        }
                else:
                    state = res
                if self.ple is not None and idx == self.cfg.ple_layer_idx:
                    state = self.ple(state, input_ids)

            if v3.use_hyper_connections and len(bb.layers) > 0:
                hc_last = bb.layers[-1].hc_head_ffn
                hidden = hc_last.collapse_streams(state) if hc_last is not None else state
            else:
                hidden = state
            hidden = bb.final_norm(hidden)

            dfly_out: dict[str, torch.Tensor] | None = None
            if self.dfly is not None:
                dfly_out = self.dfly(hidden)
                hidden = dfly_out["corrected_hidden"]

            logits = bb.lm_head(hidden)

            lm_loss = None
            dfly_aux_loss = None
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                lm_loss = F.cross_entropy(
                    shift_logits.view(-1, v3.vocab_size), shift_labels.view(-1)
                )
                loss = lm_loss
                if dfly_out is not None:
                    dfly_aux_loss = DflyConfidenceHead.compute_calibration_loss(
                        dfly_out["confidence_logits"], logits, labels
                    )
                    loss = lm_loss + self.cfg.dfly_aux_loss_weight * dfly_aux_loss

            out: dict[str, Any] = {
                "logits": logits,
                "loss": loss,
                "lm_loss": lm_loss,
                "dfly_aux_loss": dfly_aux_loss,
                "variant": self.variant,
                "attention_schedule": list(bb.schedule),
            }
            if dfly_out is not None:
                out["token_confidence"] = dfly_out["token_confidence"]
                out["sequence_confidence"] = dfly_out["sequence_confidence"]
                out["confidence_logits"] = dfly_out["confidence_logits"]
            if return_router_stats:
                out["router_stats"] = layer_router_stats
                out["router_probs_per_layer"] = router_probs_list
            return out

else:  # pragma: no cover

    class PleNgramMemoryLayer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class DflyConfidenceHead:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class CereArchV4Model:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()
