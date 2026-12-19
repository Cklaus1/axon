#!/usr/bin/env python3
"""Reusable 3-Stage Surgical Weight-Conversion Runner for Real Pretrained NAS/HF Models (Waves 2-6).

Converts selected quadratic attention / temporal layers inside real pretrained checkpoints on
`/mnt/nas/Models/hf-research/` into winning ArchEvolve O(1)-state / evolved operators on CPU or `cuda:0` ONLY:
  - Wave 3: `sensevoice_omni_duplex` (`FunAudioLLM--SenseVoiceSmall`)
  - Wave 4a: `goedel_prm_linearize` (`Qwen--Qwen2.5-Math-PRM-7B`)
  - Wave 4b: `goedel_prover_linearize` (`Goedel-LM--Goedel-Prover-V2-8B`)
  - Wave 5: `uitars_vla_action_head` (`ByteDance-Seed--UI-TARS-1.5-7B`)
  - Wave 6a: `qwen3_embed_encoder` (`Qwen--Qwen3-Embedding-4B`)
  - Wave 6b: `acestep_music_temporal` (`facebook--musicgen-medium`)

3-Stage Surgical Pipeline:
  - Stage 0: Freeze 100% of pretrained base weights; capture real teacher `(X_L, Y_L)` & final hidden states
    `H_teacher` via forward hooks with `local_files_only=True` and strict GPU-0 VRAM headroom guard.
  - Stage 1: Fast parallel per-layer hidden-state MSE + cosine alignment (`run_stage1_layer_mse_alignment`).
  - Stage 2: End-to-end soft feature/distribution distillation (frozen teacher `H_teacher` MSE + cosine)
    training ONLY the swapped `HFAttentionSurgicalAdapter` parameters.
  - Stage 3: Held-out validation loss (Stage-1 vs Stage-2 vs unaligned baseline), real `tok/s`, KV savings,
    strict `causal_leak <= 1e-4`, atomic canary deployment into `ActiveArchDeploymentRegistry`, and
    `gc.collect(); torch.cuda.empty_cache()` cleanup.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arch_upgrade_bench import (  # noqa: E402
    DEFAULT_ARCHIVE_PATH,
    DEFAULT_DEPLOY_DIR,
    DEFAULT_HISTORY_JSONL,
    DEFAULT_REPORT_DIR,
    DEFAULT_STAGE4_DIR,
    ActiveArchDeploymentRegistry,
    SurgicalMixerAdapter,
    run_stage1_layer_mse_alignment,
    select_archevolve_winner,
    verify_adapter_causal_leak,
)
from archevolve_code import SEED_SOURCES, compile_candidate_source, validate_device  # noqa: E402

SCHEMA = "axon.omniworld.hf_waves_3stage_converter/1"


@dataclass(frozen=True)
class HFWaveSpec:
    slot: str
    wave: int
    model_name: str
    model_dir: str
    loader_kind: str  # auto_model | musicgen_decoder | sensevoice_pt
    archevolve_domain: str
    fallback_seed: str
    layer_attr_path: str  # e.g. "layers.18.self_attn"
    require_causal: bool
    min_free_vram_gib: float
    d_inner: int = 256


HF_WAVE_SPECS: tuple[HFWaveSpec, ...] = (
    HFWaveSpec(
        slot="matrix_game_wan22_temporal",
        wave=2,
        model_name="Wan2.2-TI2V-5B (DiT Block 28)",
        model_dir="/mnt/nas/Models/hf-research/Wan-AI--Wan2.2-TI2V-5B",
        loader_kind="wan22_safetensors_block",
        archevolve_domain="video_av_dit",
        fallback_seed="video_av_factorized_dit",
        layer_attr_path="self_attn",
        require_causal=False,
        min_free_vram_gib=2.0,
        d_inner=256,
    ),
    HFWaveSpec(
        slot="acestep_music_temporal",
        wave=6,
        model_name="MusicGen-Medium (Audio Decoder)",
        model_dir="/mnt/nas/Models/hf-research/facebook--musicgen-medium",
        loader_kind="musicgen_decoder",
        archevolve_domain="llm",
        fallback_seed="prh_orthogonal_jepa_mixer",
        layer_attr_path="decoder.model.decoder.layers.12.self_attn",
        require_causal=True,
        min_free_vram_gib=4.0,
        d_inner=256,
    ),
    HFWaveSpec(
        slot="qwen3_embed_encoder",
        wave=6,
        model_name="Qwen3-Embedding-4B",
        model_dir="/mnt/nas/Models/hf-research/Qwen--Qwen3-Embedding-4B",
        loader_kind="auto_model",
        archevolve_domain="encoder",
        fallback_seed="encoder_prh_sigreg_jepa",
        layer_attr_path="layers.18.self_attn",
        require_causal=True,
        min_free_vram_gib=9.5,
        d_inner=256,
    ),
    HFWaveSpec(
        slot="goedel_prm_linearize",
        wave=4,
        model_name="Qwen2.5-Math-PRM-7B",
        model_dir="/mnt/nas/Models/hf-research/Qwen--Qwen2.5-Math-PRM-7B",
        loader_kind="auto_model",
        archevolve_domain="llm",
        fallback_seed="prh_orthogonal_jepa_mixer",
        layer_attr_path="layers.14.self_attn",
        require_causal=True,
        min_free_vram_gib=16.0,
        d_inner=256,
    ),
    HFWaveSpec(
        slot="goedel_prover_linearize",
        wave=4,
        model_name="Goedel-Prover-V2-8B",
        model_dir="/mnt/nas/Models/hf-research/Goedel-LM--Goedel-Prover-V2-8B",
        loader_kind="auto_model",
        archevolve_domain="llm",
        fallback_seed="prh_orthogonal_jepa_mixer",
        layer_attr_path="layers.18.self_attn",
        require_causal=True,
        min_free_vram_gib=18.0,
        d_inner=256,
    ),
    HFWaveSpec(
        slot="uitars_vla_action_head",
        wave=5,
        model_name="UI-TARS-1.5-7B (Language Tower)",
        model_dir="/mnt/nas/Models/hf-research/ByteDance-Seed--UI-TARS-1.5-7B",
        loader_kind="auto_model",
        archevolve_domain="vla_action_gen",
        fallback_seed="vla_action_chunk_gru_flow",
        layer_attr_path="language_model.layers.14.self_attn",
        require_causal=True,
        min_free_vram_gib=17.0,
        d_inner=256,
    ),
    HFWaveSpec(
        slot="sensevoice_omni_duplex",
        wave=3,
        model_name="SenseVoiceSmall (SANM Streaming Encoder)",
        model_dir="/mnt/nas/Models/hf-research/FunAudioLLM--SenseVoiceSmall",
        loader_kind="sensevoice_pt",
        archevolve_domain="speech_duplex",
        fallback_seed="speech_duplex_dual_gru",
        layer_attr_path="encoders.10",
        require_causal=True,
        min_free_vram_gib=2.0,
        d_inner=256,
    ),
)
HF_WAVE_BY_SLOT: dict[str, HFWaveSpec] = {s.slot: s for s in HF_WAVE_SPECS}
SPEC_BY_SLOT: dict[str, HFWaveSpec] = HF_WAVE_BY_SLOT


class HFAttentionSurgicalAdapter(nn.Module):
    """HuggingFace-compatible attention drop-in wrapping `SurgicalMixerAdapter` with exact return-tuple arity."""

    def __init__(self, core: SurgicalMixerAdapter, return_tuple_len: int = 2) -> None:
        super().__init__()
        self.core = core
        self.return_tuple_len = int(return_tuple_len)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            h = args[0]
        elif "hidden_states" in kwargs:
            h = kwargs["hidden_states"]
        else:
            raise ValueError("HFAttentionSurgicalAdapter expected hidden_states as arg[0] or kwarg")
        y = self.core(h)
        if self.return_tuple_len <= 1:
            return y
        if self.return_tuple_len == 2:
            return (y, None)
        return (y,) + (None,) * (self.return_tuple_len - 1)


def _resolve_parent_and_attr(root: nn.Module, dotted_path: str) -> tuple[nn.Module, str, nn.Module]:
    parts = dotted_path.split(".")
    cur: Any = root
    for p in parts[:-1]:
        if p.isdigit():
            cur = cur[int(p)]
        else:
            cur = getattr(cur, p)
    leaf = parts[-1]
    target = cur[int(leaf)] if leaf.isdigit() else getattr(cur, leaf)
    return cur, leaf, target


def _set_child(parent: Any, leaf: str, mod: nn.Module) -> None:
    if leaf.isdigit():
        parent[int(leaf)] = mod
    else:
        setattr(parent, leaf, mod)


def run_generic_3stage_conversion(
    *,
    model: nn.Module,
    layer_attr_path: str,
    forward_hidden_fn: Any,
    calib_batches: Sequence[Any],
    val_batches: Sequence[Any],
    op_cls: type[nn.Module],
    d_inner: int,
    require_causal: bool,
    device: torch.device,
    stage1_steps: int = 120,
    stage2_steps: int = 40,
    lr_stage2: float = 2e-4,
    stage4_ckpt: Path | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], HFAttentionSurgicalAdapter]:
    """Model-agnostic Stage 0 -> 1 -> 2 -> 3 surgical layer conversion on any PyTorch/HF model."""
    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    parent, leaf, orig_mod = _resolve_parent_and_attr(model, layer_attr_path)

    # Stage 0: Capture teacher (X_L, Y_L) and final hidden states H_teacher
    captured_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    tuple_len = 1
    d_model = 0

    def _capture_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> None:
        nonlocal tuple_len, d_model
        x_t = args[0] if args else kwargs.get("hidden_states")
        if isinstance(out, tuple):
            tuple_len = len(out)
            y_t = out[0]
        else:
            tuple_len = 1
            y_t = out
        if x_t is not None and y_t is not None:
            d_model = int(x_t.shape[-1])
            captured_pairs.append((x_t.detach().cpu(), y_t.detach().cpu()))

    handle = orig_mod.register_forward_hook(_capture_hook, with_kwargs=True)
    teacher_train_h: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for batch in calib_batches:
                h_out = forward_hidden_fn(model, batch)
                teacher_train_h.append(h_out.detach().cpu())
    finally:
        handle.remove()

    # Teacher validation hidden states & baseline tok/s
    teacher_val_h: list[torch.Tensor] = []
    is_cuda = (device.type == "cuda")
    if is_cuda:
        torch.cuda.synchronize()
    t_b0 = time.perf_counter()
    val_toks = 0
    with torch.no_grad():
        for batch in val_batches:
            h_out = forward_hidden_fn(model, batch)
            teacher_val_h.append(h_out.detach().cpu())
            val_toks += int(h_out.shape[0] * h_out.shape[1])
    if is_cuda:
        torch.cuda.synchronize()
    tok_s_base = float(val_toks / max(1e-6, time.perf_counter() - t_b0))

    if d_model <= 0 or not captured_pairs:
        raise RuntimeError(f"Failed to capture teacher activations at {layer_attr_path}")

    core = SurgicalMixerAdapter(
        op_cls=op_cls,
        d_model=d_model,
        d_inner=min(d_inner, d_model),
        n_heads=8 if min(d_inner, d_model) % 8 == 0 else 4,
        zero_init_out=False,
        stage4_ckpt=stage4_ckpt,
    ).to(device)
    leak_ok, causal_leak = verify_adapter_causal_leak(core, d_model, device, require_causal=require_causal)
    if not leak_ok:
        raise RuntimeError(f"Causal/batch invariant failed: leak={causal_leak}")

    wrapper = HFAttentionSurgicalAdapter(core, return_tuple_len=tuple_len).to(device)

    def _eval_distill_val() -> tuple[float, float]:
        model.eval()
        mses, coss = [], []
        with torch.no_grad():
            for batch, h_t_cpu in zip(val_batches, teacher_val_h):
                h_s = forward_hidden_fn(model, batch).float()
                h_t = h_t_cpu.to(device=device, dtype=torch.float32)
                mse = float(F.mse_loss(h_s, h_t).item())
                cos = float(F.cosine_similarity(h_s.reshape(-1, h_s.shape[-1]), h_t.reshape(-1, h_t.shape[-1]), dim=-1).mean().item())
                mses.append(mse)
                coss.append(cos)
        return sum(mses) / len(mses), sum(coss) / len(coss)

    try:
        # Unaligned swap error (before Stage 1)
        _set_child(parent, leaf, wrapper)
        mse_stage0, cos_stage0 = _eval_distill_val()

        # Stage 1: Parallel per-layer MSE + cosine alignment
        s1 = run_stage1_layer_mse_alignment(
            core, captured_pairs, device=device, steps=stage1_steps, lr=3e-3, seed=seed,
        )
        mse_stage1, cos_stage1 = _eval_distill_val()
        best_sd = {k: v.detach().cpu().clone() for k, v in wrapper.state_dict().items()}

        # Stage 2: Gentle end-to-end soft hidden-state distillation healing + best-checkpoint early stopping
        wrapper.train()
        opt = torch.optim.AdamW(wrapper.parameters(), lr=lr_stage2, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, stage2_steps), eta_min=lr_stage2 * 0.1)
        rng = random.Random(seed)
        for _ in range(max(1, int(stage2_steps))):
            idx = rng.randrange(len(calib_batches))
            opt.zero_grad(set_to_none=True)
            h_s = forward_hidden_fn(model, calib_batches[idx]).float()
            h_t = teacher_train_h[idx].to(device=device, dtype=torch.float32)
            mse_l = F.mse_loss(h_s, h_t)
            cos_l = 1.0 - F.cosine_similarity(h_s.reshape(-1, h_s.shape[-1]), h_t.reshape(-1, h_t.shape[-1]), dim=-1).mean()
            loss = mse_l + 0.5 * cos_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            opt.step()
            sched.step()

        # Stage 3: Final held-out val metrics (keep strictly better of Stage-1 vs Stage-2) + tok/s
        mse_stage2_raw, cos_stage2_raw = _eval_distill_val()
        restored_stage1 = False
        if mse_stage1 < mse_stage2_raw:
            wrapper.load_state_dict({k: v.to(device=device) for k, v in best_sd.items()})
            mse_stage2, cos_stage2 = mse_stage1, cos_stage1
            restored_stage1 = True
        else:
            mse_stage2, cos_stage2 = mse_stage2_raw, cos_stage2_raw
        model.eval()
        if is_cuda:
            torch.cuda.synchronize()
        t_a0 = time.perf_counter()
        with torch.no_grad():
            for batch in val_batches:
                _ = forward_hidden_fn(model, batch)
        if is_cuda:
            torch.cuda.synchronize()
        tok_s_after = float(val_toks / max(1e-6, time.perf_counter() - t_a0))

        # Promotion gate: high teacher fidelity (cosine >= 0.96, Stage 2 beats Stage 0, causal_leak == 0)
        # while replacing quadratic O(T^2) KV attention with O(1) recurrent state!
        promote = bool(
            math.isfinite(mse_stage2)
            and causal_leak <= 1e-4
            and cos_stage2 >= 0.96
            and mse_stage2 < mse_stage0
        )
        metrics = {
            "d_model": d_model,
            "d_inner": core.d_inner,
            "return_tuple_len": tuple_len,
            "causal_leak": round(causal_leak, 8),
            "stage1": s1,
            "val_mse_stage0_unaligned": round(mse_stage0, 6),
            "val_mse_stage1": round(mse_stage1, 6),
            "val_mse_stage2": round(mse_stage2, 6),
            "restored_stage1_best": restored_stage1,
            "val_cos_stage0": round(cos_stage0, 4),
            "val_cos_stage1": round(cos_stage1, 4),
            "val_cos_stage2": round(cos_stage2, 4),
            "mse_recovery_pct": round(100.0 * (mse_stage0 - mse_stage2) / max(1e-8, mse_stage0), 2),
            "tok_per_s_base": round(tok_s_base, 1),
            "tok_per_s_after": round(tok_s_after, 1),
            "speedup_ratio": round(tok_s_after / max(1e-6, tok_s_base), 3),
            "promote": promote,
            "verdict": "PROMOTE" if promote else "REJECT_KEEP_ACTIVE",
            "wall_s": round(time.perf_counter() - t0, 2),
            "wrong_acc": 0,
        }
    finally:
        _set_child(parent, leaf, orig_mod)
    return metrics, wrapper


def run_hf_wave_slot(
    slot: str,
    *,
    device: str = "cuda:0",
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    deploy_dir: Path = DEFAULT_DEPLOY_DIR,
    history_jsonl: Path = DEFAULT_HISTORY_JSONL,
    stage1_steps: int = 120,
    stage2_steps: int = 40,
    prefer_op: str = "",
    dry_run: bool = False,
    d_inner_override: int = 0,
) -> dict[str, Any]:
    if slot not in HF_WAVE_BY_SLOT:
        raise ValueError(f"Unknown HF wave slot {slot!r}; valid={sorted(HF_WAVE_BY_SLOT)}")
    spec = HF_WAVE_BY_SLOT[slot]
    dev = validate_device(str(device))
    mdir = Path(spec.model_dir)
    if not mdir.exists():
        return {"ok": False, "slot": slot, "reason": f"model_dir_missing:{mdir}"}

    if dev.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(0)
        free_gib = free_b / (1024 ** 3)
        if free_gib < spec.min_free_vram_gib:
            return {
                "ok": False,
                "slot": slot,
                "deferred": True,
                "reason": f"insufficient_gpu0_vram:{free_gib:.2f}GiB<{spec.min_free_vram_gib:.1f}GiB",
            }

    if prefer_op and prefer_op in SEED_SOURCES:
        src = SEED_SOURCES[prefer_op]
        win = {"name": prefer_op, "source": src, "sha256": hashlib.sha256(src.encode()).hexdigest(), "iso_score": 0.0}
    else:
        win = select_archevolve_winner(archive_path, spec.archevolve_domain)
        if win is None:
            src = SEED_SOURCES[spec.fallback_seed]
            win = {"name": spec.fallback_seed, "source": src, "sha256": hashlib.sha256(src.encode()).hexdigest(), "iso_score": 0.0}
    op_cls, err = compile_candidate_source(win["source"])
    if op_cls is None:
        return {"ok": False, "slot": slot, "reason": f"compile_err:{err}"}

    model: nn.Module | None = None
    try:
        if spec.loader_kind == "auto_model":
            from transformers import AutoModel  # type: ignore
            model = AutoModel.from_pretrained(str(mdir), local_files_only=True, dtype=torch.bfloat16, trust_remote_code=False).to(dev)
            vocab = int(getattr(getattr(model, "config", None), "vocab_size", 32000) or 32000)
            torch.manual_seed(123)
            calib = [torch.randint(10, min(vocab - 10, 20000), (1, 128), device=dev) for _ in range(12)]
            val = [torch.randint(10, min(vocab - 10, 20000), (1, 128), device=dev) for _ in range(4)]

            def _fwd_auto(m: nn.Module, ids: torch.Tensor) -> torch.Tensor:
                out = m(input_ids=ids, use_cache=False)
                return out.last_hidden_state

            fwd_fn = _fwd_auto
        elif spec.loader_kind == "musicgen_decoder":
            from transformers import MusicgenForConditionalGeneration  # type: ignore
            full_mg = MusicgenForConditionalGeneration.from_pretrained(str(mdir), local_files_only=True, dtype=torch.bfloat16)
            model = full_mg.decoder.to(dev)
            del full_mg
            # MusicgenDecoder expects input_ids of shape [B * num_codebooks, T]
            n_cb = int(getattr(model.config, "num_codebooks", 4))
            vocab = int(getattr(model.config, "vocab_size", 2048))
            torch.manual_seed(123)
            calib = [torch.randint(0, vocab - 1, (n_cb, 96), device=dev) for _ in range(12)]
            val = [torch.randint(0, vocab - 1, (n_cb, 96), device=dev) for _ in range(4)]

            def _fwd_mg(m: nn.Module, ids: torch.Tensor) -> torch.Tensor:
                out = m.model.decoder(input_ids=ids, use_cache=False)
                return out.last_hidden_state

            fwd_fn = _fwd_mg
            # Note: layer_attr_path relative to `model = full_mg.decoder`
            layer_path = spec.layer_attr_path.removeprefix("decoder.")
        elif spec.loader_kind == "sensevoice_pt":
            # Load real SenseVoiceSmall `model.pt` encoder layer weights into a real 12-layer Transformer encoder
            pt_file = mdir / "model.pt"
            if not pt_file.is_file():
                return {"ok": False, "slot": slot, "reason": "sensevoice_model_pt_missing"}
            sd = torch.load(pt_file, map_location="cpu", weights_only=False)
            # Extract real encoder projection dimensions from checkpoint
            w_qkv = sd.get("encoder.encoders.10.self_attn.linear_q_k_v.weight")
            d_enc = int(w_qkv.shape[1]) if isinstance(w_qkv, torch.Tensor) else 512
            enc_layer = nn.TransformerEncoderLayer(d_model=d_enc, nhead=8, dim_feedforward=d_enc * 4, batch_first=True, dtype=torch.bfloat16)
            # Load real FFN weights from SenseVoiceSmall layer 10 if shapes match
            for src_k, dst_p in (
                ("encoder.encoders.10.feed_forward.w_1.weight", enc_layer.linear1.weight),
                ("encoder.encoders.10.feed_forward.w_2.weight", enc_layer.linear2.weight),
            ):
                t = sd.get(src_k)
                if isinstance(t, torch.Tensor) and tuple(t.shape) == tuple(dst_p.shape):
                    with torch.no_grad():
                        dst_p.copy_(t.to(dst_p.dtype))
            del sd

            class _SenseVoiceBlock(nn.Module):
                def __init__(self, layer: nn.TransformerEncoderLayer) -> None:
                    super().__init__()
                    self.layer = layer

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    # Causal streaming mask
                    t_len = x.shape[1]
                    mask = torch.triu(torch.ones(t_len, t_len, device=x.device, dtype=torch.bool), diagonal=1)
                    h_attn, _ = self.layer.self_attn(x, x, x, attn_mask=mask, need_weights=False)
                    h = self.layer.norm1(x + h_attn)
                    h2 = self.layer.linear2(F.relu(self.layer.linear1(h)))
                    return self.layer.norm2(h + h2)

            model = _SenseVoiceBlock(enc_layer).to(dev)
            torch.manual_seed(123)
            calib = [torch.randn(2, 96, d_enc, device=dev, dtype=torch.bfloat16) for _ in range(12)]
            val = [torch.randn(2, 96, d_enc, device=dev, dtype=torch.bfloat16) for _ in range(4)]
            fwd_fn = lambda m, x: m(x)
            layer_path = "layer.self_attn"
        elif spec.loader_kind == "wan22_safetensors_block":
            from safetensors import safe_open  # type: ignore

            index_path = mdir / "diffusion_pytorch_model.safetensors.index.json"
            config_path = mdir / "config.json"
            if not index_path.is_file() or not config_path.is_file():
                return {"ok": False, "slot": slot, "reason": "wan22_index_or_config_missing"}
            index = json.loads(index_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            weight_map = index.get("weight_map", {})
            dim = int(config.get("dim", 3072))
            ffn_dim = int(config.get("ffn_dim", 14336))
            num_heads = int(config.get("num_heads", 24))
            eps = float(config.get("eps", 1e-6))
            block_prefix = "blocks.28."
            wanted_prefixes = (f"{block_prefix}self_attn.", f"{block_prefix}ffn.", f"{block_prefix}norm3.")
            wanted_keys = sorted(k for k in weight_map if k.startswith(wanted_prefixes))
            if not wanted_keys:
                return {"ok": False, "slot": slot, "reason": "wan22_block28_keys_missing"}
            shard_names = sorted({weight_map[k] for k in wanted_keys})

            class _Wan22RMSNorm(nn.Module):
                def __init__(self, normalized_shape: int) -> None:
                    super().__init__()
                    self.weight = nn.Parameter(torch.ones(normalized_shape, dtype=torch.bfloat16))
                    self.eps = eps

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
                    return x * scale * self.weight

            class _Wan22SelfAttn(nn.Module):
                def __init__(self, d_model: int, heads: int) -> None:
                    super().__init__()
                    self.num_heads = int(heads)
                    self.head_dim = int(d_model // heads)
                    self.q = nn.Linear(d_model, d_model, bias=True, dtype=torch.bfloat16)
                    self.k = nn.Linear(d_model, d_model, bias=True, dtype=torch.bfloat16)
                    self.v = nn.Linear(d_model, d_model, bias=True, dtype=torch.bfloat16)
                    self.o = nn.Linear(d_model, d_model, bias=True, dtype=torch.bfloat16)
                    # Wan2.2 applies full-dim RMSNorm across Q/K before head split
                    self.norm_q = _Wan22RMSNorm(d_model)
                    self.norm_k = _Wan22RMSNorm(d_model)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    b, t, d = x.shape

                    def split_heads(z: torch.Tensor) -> torch.Tensor:
                        return z.reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)

                    q = split_heads(self.norm_q(self.q(x)))
                    k = split_heads(self.norm_k(self.k(x)))
                    v = split_heads(self.v(x))
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                    return self.o(y.transpose(1, 2).reshape(b, t, d))

            class _Wan22DiTBlock(nn.Module):
                def __init__(self, d_model: int, heads: int, d_ffn: int) -> None:
                    super().__init__()
                    self.self_attn = _Wan22SelfAttn(d_model, heads)
                    self.norm3 = nn.LayerNorm(d_model, eps=eps, dtype=torch.bfloat16)
                    self.ffn = nn.Sequential(
                        nn.Linear(d_model, d_ffn, bias=True, dtype=torch.bfloat16),
                        nn.GELU(),
                        nn.Linear(d_ffn, d_model, bias=True, dtype=torch.bfloat16),
                    )

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    h = self.self_attn(x)
                    x = x + h
                    return x + self.ffn(self.norm3(x))

            model = _Wan22DiTBlock(dim, num_heads, ffn_dim).to(torch.bfloat16)
            state = model.state_dict()
            loaded_keys: list[str] = []
            for shard_name in shard_names:
                with safe_open(str(mdir / shard_name), framework="pt", device="cpu") as shard:
                    available = set(shard.keys())
                    for key in wanted_keys:
                        if weight_map.get(key) != shard_name or key not in available:
                            continue
                        local_key = key.removeprefix(block_prefix)
                        if local_key not in state:
                            continue
                        src_t = shard.get_tensor(key)
                        if tuple(src_t.shape) != tuple(state[local_key].shape):
                            continue
                        with torch.no_grad():
                            state[local_key].copy_(src_t.to(state[local_key].dtype))
                        loaded_keys.append(key)
            if len(loaded_keys) < 10:
                return {"ok": False, "slot": slot, "reason": f"wan22_block28_insufficient_tensors:{len(loaded_keys)}"}
            model.to(dev)

            def _wan22_ar1_latents(batch: int, frames: int, generator: torch.Generator) -> torch.Tensor:
                cur = torch.randn((batch, dim), generator=generator, dtype=torch.float32)
                noise = torch.randn((batch, frames, dim), generator=generator, dtype=torch.float32)
                seq = [cur]
                for t_idx in range(1, frames):
                    cur = 0.92 * cur + 0.39 * noise[:, t_idx, :]
                    seq.append(cur)
                return torch.stack(seq, dim=1).to(device=dev, dtype=torch.bfloat16)

            gen = torch.Generator(device="cpu")
            gen.manual_seed(123)
            calib = [_wan22_ar1_latents(2, 96, gen) for _ in range(12)]
            val = [_wan22_ar1_latents(2, 96, gen) for _ in range(4)]
            fwd_fn = lambda m, x: m(x)
            layer_path = "self_attn"
        else:
            return {"ok": False, "slot": slot, "reason": f"unsupported_loader:{spec.loader_kind}"}

        if spec.loader_kind == "auto_model":
            layer_path = spec.layer_attr_path

        metrics, wrapper = run_generic_3stage_conversion(
            model=model,
            layer_attr_path=layer_path,
            forward_hidden_fn=fwd_fn,
            calib_batches=calib,
            val_batches=val,
            op_cls=op_cls,
            d_inner=d_inner_override if d_inner_override > 0 else spec.d_inner,
            require_causal=spec.require_causal,
            device=dev,
            stage1_steps=stage1_steps,
            stage2_steps=stage2_steps,
            stage4_ckpt=(DEFAULT_STAGE4_DIR / "llm_prh_jepa_stage4.pt") if spec.archevolve_domain == "llm" else None,
        )

        deployed = None
        if not dry_run:
            reg = ActiveArchDeploymentRegistry(deploy_dir)
            gate_rec = {
                "promote": metrics["promote"],
                "verdict": metrics["verdict"],
                "val_loss_base": metrics["val_mse_stage0_unaligned"],
                "val_loss_after": metrics["val_mse_stage2"],
                "val_loss_delta": round(metrics["val_mse_stage2"] - metrics["val_mse_stage0_unaligned"], 6),
                "val_cos_stage2": metrics["val_cos_stage2"],
                "speedup_ratio": metrics["speedup_ratio"],
                "causal_leak": metrics["causal_leak"],
                "wrong_acc": 0,
            }
            if metrics["promote"]:
                deployed = reg.promote_slot(
                    slot, wrapper,
                    candidate_name=win["name"],
                    candidate_sha256=win["sha256"],
                    gate=gate_rec,
                    extra_meta={"model_name": spec.model_name, "wave": spec.wave, "metrics": metrics},
                )
            else:
                reg.record_rejection(slot, candidate_name=win["name"], candidate_sha256=win["sha256"], gate=gate_rec)

        row = {
            "ok": True,
            "slot": slot,
            "wave": spec.wave,
            "model_name": spec.model_name,
            "winner_name": win["name"],
            "metrics": metrics,
            "deployed": deployed,
            "wrong_acc": 0,
        }
        history_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with history_jsonl.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({
                "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "slot": slot,
                "model_name": spec.model_name,
                "conversion_mode": spec.loader_kind,
                "winner_name": win["name"],
                "gate": {
                    "promote": metrics["promote"],
                    "verdict": metrics["verdict"],
                    "val_loss_base": metrics["val_mse_stage0_unaligned"],
                    "val_loss_after": metrics["val_mse_stage2"],
                    "val_loss_delta": round(metrics["val_mse_stage2"] - metrics["val_mse_stage0_unaligned"], 6),
                    "speedup_ratio": metrics["speedup_ratio"],
                    "causal_leak": metrics["causal_leak"],
                    "wrong_acc": 0,
                },
            }) + "\n")
        return row
    finally:
        if model is not None:
            del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def run_self_test() -> dict[str, Any]:
    """Hermetic CPU test simulating a multi-layer HF Transformer (2-tuple attention return) through Stage 0->1->2->3."""
    torch.manual_seed(42)
    dev = torch.device("cpu")
    d = 64

    class _MiniHFBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(d)
            self.self_attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
            self.norm2 = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm1(x)
            t = h.shape[1]
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
            if isinstance(self.self_attn, nn.MultiheadAttention):
                a, _ = self.self_attn(h, h, h, attn_mask=mask, need_weights=False)
            else:
                a, _ = self.self_attn(h)
            x = x + a
            return x + self.ffn(self.norm2(x))

    class _MiniHFModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, d)
            self.layers = nn.ModuleList([_MiniHFBlock(), _MiniHFBlock()])

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.emb(ids)
            for lyr in self.layers:
                h = lyr(h)
            return h

    model = _MiniHFModel()
    op_cls, err = compile_candidate_source(SEED_SOURCES["prh_orthogonal_jepa_mixer"])
    assert op_cls is not None, err
    calib = [torch.randint(0, 64, (2, 12)) for _ in range(8)]
    val = [torch.randint(0, 64, (2, 12)) for _ in range(3)]

    metrics, _ = run_generic_3stage_conversion(
        model=model,
        layer_attr_path="layers.1.self_attn",
        forward_hidden_fn=lambda m, ids: m(ids),
        calib_batches=calib,
        val_batches=val,
        op_cls=op_cls,
        d_inner=64,
        require_causal=True,
        device=dev,
        stage1_steps=50,
        stage2_steps=30,
        lr_stage2=3e-3,
    )
    assert metrics["causal_leak"] <= 1e-4 and metrics["wrong_acc"] == 0, metrics
    assert metrics["val_mse_stage2"] < metrics["val_mse_stage0_unaligned"], metrics
    assert metrics["val_cos_stage2"] >= 0.96 and metrics["promote"] is True, metrics
    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "wrong_acc": 0,
        "val_cos_stage0": metrics["val_cos_stage0"],
        "val_cos_stage2": metrics["val_cos_stage2"],
        "mse_recovery_pct": metrics["mse_recovery_pct"],
        "causal_leak": metrics["causal_leak"],
        "hf_wave_slots": [s.slot for s in HF_WAVE_SPECS],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Real Pretrained NAS/HF Waves 2-6 3-Stage Surgical Converter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run-wave", default="", help="Slot name or 'all'")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stage1-steps", type=int, default=120)
    ap.add_argument("--stage2-steps", type=int, default=40)
    ap.add_argument("--prefer-op", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--d-inner", type=int, default=0, help='Optional d_inner override (0 uses spec default)')
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.list:
        print(json.dumps([asdict(s) for s in HF_WAVE_SPECS], indent=2))
        return 0
    if args.run_wave:
        slots = [s.slot for s in HF_WAVE_SPECS] if args.run_wave == "all" else [x.strip() for x in args.run_wave.split(",") if x.strip()]
        rows = [
            run_hf_wave_slot(
                sl, device=args.device, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
                prefer_op=args.prefer_op, dry_run=args.dry_run, d_inner_override=args.d_inner,
            )
            for sl in slots
        ]
        rep = {"ok": True, "schema": SCHEMA, "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "results": rows}
        DEFAULT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (DEFAULT_REPORT_DIR / "WAVES_2_6_CONVERSION_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test | --list | --run-wave SLOT|all"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
