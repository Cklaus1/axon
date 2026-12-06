#!/usr/bin/env python3
"""Optional Mode-Gated NanoGPT Speedrun Architecture Primitives (For From-Scratch Small Models Only).

Implements modded-nanogpt speedrun #6 architecture primitives as opt-in, mode-gated PyTorch modules:
  - ReLU^2 MLP activation (`use_relu_squared`)
  - QK-Norm (RMSNorm on Q & K before attention) (`use_qk_norm`)
  - RoPE rotary positional embeddings (`use_rope`)
  - U-Net Encoder->Decoder mirrored skip connections (`use_unet_skips`)
  - Auxiliary Value Embeddings mixed into early/late attention V (`use_value_embeds`)
  - Logit Soft-Capping (`cap * tanh(logits / cap)`) (`logit_softcap`)
  - Zero-initialized residual output projections & lm_head (`use_zero_init_out`)

STRICT MODE GATE (`validate_training_mode`):
  - `training_mode == "frozen_lora"` (e.g. Qwen3.8-Flash-Next LoRA on CERE cered -v50):
      UNCONDITIONALLY REFUSES any active speedrun architecture overrides, because frozen base
      weights & `cered -v50` have a fixed topology.
  - `training_mode in ("scratch_draft", "scratch_verifier", "scratch_lm")`:
      Enables `--arch-preset nanogpt-speedrun` or any individual toggle for pretraining custom
      small speculative draft models, local code verifiers, or reward scorers from scratch!
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import unittest
from typing import Any

SCRATCH_TRAINING_MODES = ("scratch_draft", "scratch_verifier", "scratch_lm")
FROZEN_LORA_MODES = ("frozen_lora",)


@dataclasses.dataclass(frozen=True)
class NanoGPTSpeedrunConfig:
    vocab_size: int = 1024
    n_layer: int = 6
    n_head: int = 4
    n_embd: int = 128
    max_seq_len: int = 512
    # Optional #6 modded-nanogpt architecture toggles (all default False for vanilla baseline)
    use_relu_squared: bool = False
    use_qk_norm: bool = False
    use_rope: bool = False
    use_unet_skips: bool = False
    use_value_embeds: bool = False
    logit_softcap: float | None = None
    use_zero_init_out: bool = False
    # Optional 2025/2026 sliding-window attention (modded-nanogpt speedrun); None = full causal
    sliding_window: int | None = None
    # Optional Liger-style chunked FusedLinearCrossEntropy (zero materialized [T, V] logits) & TorchAO FP8 linear
    use_fused_ce: bool = False
    use_fp8_linear: bool = False

    @classmethod
    def from_preset(cls, preset: str, **kwargs: Any) -> "NanoGPTSpeedrunConfig":
        if preset == "vanilla":
            return cls(**kwargs)
        if preset == "nanogpt-speedrun":
            return cls(
                use_relu_squared=True,
                use_qk_norm=True,
                use_rope=True,
                use_unet_skips=True,
                use_value_embeds=True,
                logit_softcap=30.0,
                use_zero_init_out=True,
                sliding_window=64,
                use_fused_ce=True,
                **kwargs,
            )
        raise ValueError(f"Unknown arch preset: {preset!r} (expected 'vanilla' or 'nanogpt-speedrun')")

    def active_speedrun_features(self) -> list[str]:
        feats: list[str] = []
        if self.use_relu_squared:
            feats.append("relu_squared")
        if self.use_qk_norm:
            feats.append("qk_norm")
        if self.use_rope:
            feats.append("rope")
        if self.use_unet_skips:
            feats.append("unet_skips")
        if self.use_value_embeds:
            feats.append("value_embeds")
        if self.logit_softcap is not None:
            feats.append(f"logit_softcap={self.logit_softcap}")
        if self.use_zero_init_out:
            feats.append("zero_init_out")
        if self.sliding_window is not None:
            feats.append(f"sliding_window={self.sliding_window}")
        if self.use_fused_ce:
            feats.append("fused_linear_ce")
        if self.use_fp8_linear:
            feats.append("fp8_linear")
        return feats


def validate_training_mode(training_mode: str, cfg: NanoGPTSpeedrunConfig) -> dict[str, Any]:
    """Fail-closed mode gate: allows #6 architecture primitives ONLY for from-scratch models."""
    feats = cfg.active_speedrun_features()
    if training_mode in FROZEN_LORA_MODES:
        if feats:
            raise ValueError(
                f"NanoGPT speedrun architecture toggles ({', '.join(feats)}) are forbidden in "
                f"training_mode='{training_mode}' (frozen base Qwen3.8 / cered -v50 has fixed topology). "
                f"Use training_mode in {SCRATCH_TRAINING_MODES} for from-scratch draft/verifier models."
            )
        return {"allowed": True, "training_mode": training_mode, "active_features": []}
    if training_mode in SCRATCH_TRAINING_MODES:
        return {"allowed": True, "training_mode": training_mode, "active_features": feats}
    raise ValueError(
        f"Unknown training_mode={training_mode!r}; expected one of {FROZEN_LORA_MODES + SCRATCH_TRAINING_MODES}"
    )


def build_speedrun_model(cfg: NanoGPTSpeedrunConfig, training_mode: str = "scratch_draft"):
    """Instantiate an optional NanoGPT Speedrun Transformer for from-scratch draft/verifier pretraining."""
    validate_training_mode(training_mode, cfg)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if cfg.n_embd % cfg.n_head != 0:
        raise ValueError(f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})")
    head_dim = cfg.n_embd // cfg.n_head

    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    def _apply_rope(x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D]
        T, D = x.shape[2], x.shape[3]
        half = D // 2
        freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / max(half, 1)))
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        ang = torch.outer(pos, freqs)  # [T, half]
        cos = ang.cos().to(x.dtype)[None, None, :, :]
        sin = ang.sin().to(x.dtype)[None, None, :, :]
        x1, x2 = x[..., :half], x[..., half:2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    class CausalAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
            self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            if cfg.use_zero_init_out:
                nn.init.zeros_(self.o_proj.weight)
            self.ve_lambda = nn.Parameter(torch.tensor(0.5)) if cfg.use_value_embeds else None

        def forward(
            self,
            x: torch.Tensor,
            ve: torch.Tensor | None = None,
            window_size: int | None = None,
        ) -> torch.Tensor:
            B, T, C = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(B, T, cfg.n_head, head_dim).transpose(1, 2)
            k = k.view(B, T, cfg.n_head, head_dim).transpose(1, 2)
            v = v.view(B, T, cfg.n_head, head_dim).transpose(1, 2)
            if ve is not None and self.ve_lambda is not None:
                ve_h = ve.view(B, T, cfg.n_head, head_dim).transpose(1, 2)
                v = (1.0 - self.ve_lambda) * v + self.ve_lambda * ve_h
            if cfg.use_qk_norm:
                q, k = _rms_norm(q), _rms_norm(k)
            if cfg.use_rope:
                q, k = _apply_rope(q), _apply_rope(k)
            if window_size is not None and window_size < T:
                pos = torch.arange(T, device=x.device)
                mask = (pos[:, None] >= pos[None, :]) & ((pos[:, None] - pos[None, :]) < window_size)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.o_proj(y)

    class MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
            self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
            if cfg.use_zero_init_out:
                nn.init.zeros_(self.proj.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc(x)
            h = F.relu(h).square() if cfg.use_relu_squared else F.gelu(h)
            return self.proj(h)

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = CausalAttn()
            self.mlp = MLP()

        def forward(
            self,
            x: torch.Tensor,
            ve: torch.Tensor | None = None,
            window_size: int | None = None,
        ) -> torch.Tensor:
            x = x + self.attn(_rms_norm(x), ve=ve, window_size=window_size)
            x = x + self.mlp(_rms_norm(x))
            return x

    class NanoGPTSpeedrunLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.training_mode = training_mode
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            self.wpe = None if cfg.use_rope else nn.Embedding(cfg.max_seq_len, cfg.n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(cfg.n_layer)])
            self.half = cfg.n_layer // 2
            self.skip_weights = (
                nn.Parameter(torch.ones(self.half)) if (cfg.use_unet_skips and self.half > 0) else None
            )
            # Value embeddings shared across early & late layers (modded-nanogpt pattern)
            n_ve = min(3, max(1, self.half))
            self.value_embeds = (
                nn.ModuleList([nn.Embedding(cfg.vocab_size, cfg.n_embd) for _ in range(n_ve)])
                if cfg.use_value_embeds
                else None
            )
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            if cfg.use_zero_init_out:
                nn.init.zeros_(self.lm_head.weight)

        def _ve_for_layer(self, layer_idx: int, ids: torch.Tensor) -> torch.Tensor | None:
            if self.value_embeds is None:
                return None
            n_ve = len(self.value_embeds)
            if layer_idx < n_ve:
                return self.value_embeds[layer_idx](ids)
            mirror = self.cfg.n_layer - 1 - layer_idx
            if mirror < n_ve:
                return self.value_embeds[mirror](ids)
            return None

        def forward(self, ids: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
            B, T = ids.shape
            x = self.wte(ids)
            if self.wpe is not None:
                x = x + self.wpe(torch.arange(T, device=ids.device))[None, :, :]
            x = _rms_norm(x)
            skips: list[torch.Tensor] = []
            for idx, blk in enumerate(self.blocks):
                if self.skip_weights is not None and idx >= self.half and skips:
                    w = self.skip_weights[idx - self.half]
                    x = x + w * skips.pop()
                # Long-short alternating windows: sliding_window on even layers, full causal on odd
                # layers and the final layer
                window_size = (
                    self.cfg.sliding_window
                    if self.cfg.sliding_window is not None and idx % 2 == 0 and idx < len(self.blocks) - 1
                    else None
                )
                x = blk(x, ve=self._ve_for_layer(idx, ids), window_size=window_size)
                if self.skip_weights is not None and idx < self.half:
                    skips.append(x)
            x_norm = _rms_norm(x)
            if targets is not None and self.cfg.use_fused_ce:
                # Liger-style chunked FusedLinearCrossEntropy (uses liger_kernel if installed, else zero-[T,V] chunked CE)
                try:
                    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore
                    if self.cfg.logit_softcap is None:
                        ce = LigerFusedLinearCrossEntropyLoss()
                        loss = ce(self.lm_head.weight, x_norm.reshape(-1, x_norm.shape[-1]), targets.reshape(-1))
                        logits = self.lm_head(x_norm[:, -1:, :])
                        return logits, loss
                except Exception:
                    pass
                flat_x = x_norm.reshape(-1, x_norm.shape[-1])
                flat_y = targets.reshape(-1)
                n_tok = flat_x.shape[0]
                chunk = 256
                total_loss = flat_x.new_zeros((), dtype=torch.float32)
                logits_chunks: list[torch.Tensor] = []
                for c0 in range(0, n_tok, chunk):
                    c_logits = F.linear(flat_x[c0 : c0 + chunk], self.lm_head.weight)
                    if self.cfg.logit_softcap is not None:
                        cap = float(self.cfg.logit_softcap)
                        c_logits = cap * torch.tanh(c_logits / cap)
                    total_loss = total_loss + F.cross_entropy(c_logits.float(), flat_y[c0 : c0 + chunk], reduction="sum")
                    if n_tok <= 512:
                        logits_chunks.append(c_logits)
                loss = total_loss / max(n_tok, 1)
                logits = torch.cat(logits_chunks, dim=0).view(B, T, -1) if logits_chunks else self.lm_head(x_norm)
                return logits, loss

            logits = self.lm_head(x_norm)
            if self.cfg.logit_softcap is not None:
                cap = float(self.cfg.logit_softcap)
                logits = cap * torch.tanh(logits / cap)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            return logits, loss

    model = NanoGPTSpeedrunLM()
    if cfg.use_fp8_linear:
        try:
            from torchao.float8 import convert_to_float8_training  # type: ignore
            convert_to_float8_training(model)
        except Exception:
            pass
    return model


class _SelfTest(unittest.TestCase):
    def test_mode_gate_and_optional_speedrun_forward_backward(self) -> None:
        speed_cfg = NanoGPTSpeedrunConfig.from_preset("nanogpt-speedrun", vocab_size=128, n_layer=4, n_head=4, n_embd=64)
        vanilla_cfg = NanoGPTSpeedrunConfig.from_preset("vanilla", vocab_size=128, n_layer=4, n_head=4, n_embd=64)

        # 1. Frozen LoRA MUST refuse speedrun arch primitives, but allows vanilla/off check
        with self.assertRaises(ValueError):
            validate_training_mode("frozen_lora", speed_cfg)
        ok_frozen = validate_training_mode("frozen_lora", vanilla_cfg)
        self.assertTrue(ok_frozen["allowed"])
        self.assertEqual(ok_frozen["active_features"], [])

        # 2. Scratch draft / verifier modes allow full nanogpt-speedrun preset
        ok_scratch = validate_training_mode("scratch_draft", speed_cfg)
        self.assertTrue(ok_scratch["allowed"])
        self.assertEqual(len(ok_scratch["active_features"]), 9)
        self.assertIn("sliding_window=64", ok_scratch["active_features"])
        self.assertIn("fused_linear_ce", ok_scratch["active_features"])

        # 3. Real forward/backward check if torch is installed (runs in system/venv python)
        try:
            import torch
        except ImportError:
            return
        model = build_speedrun_model(speed_cfg, training_mode="scratch_draft")
        ids = torch.randint(0, 128, (2, 16))
        logits, loss = model(ids[:, :-1], ids[:, 1:])
        self.assertEqual(tuple(logits.shape), (2, 15, 128))
        self.assertIsNotNone(loss)
        self.assertLessEqual(float(logits.detach().abs().max()), 30.001)  # logit softcap active!
        loss.backward()
        self.assertIsNotNone(model.wte.weight.grad)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--training-mode", default="scratch_draft", choices=FROZEN_LORA_MODES + SCRATCH_TRAINING_MODES)
    ap.add_argument("--arch-preset", default="nanogpt-speedrun", choices=("vanilla", "nanogpt-speedrun"))
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    cfg = NanoGPTSpeedrunConfig.from_preset(args.arch_preset)
    res = validate_training_mode(args.training_mode, cfg)
    print(json.dumps({"config": dataclasses.asdict(cfg), "validation": res}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
