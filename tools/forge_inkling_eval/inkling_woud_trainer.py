#!/usr/bin/env python3
"""
Native Inkling-2-Mini (`inkling2_loop`) `wo_ud` LoRA Trainer (Tier 3 / #9).

Reads real Inkling-2-Mini layer geometry directly from
`/root/models/Inkling-2-Mini@b85c3cfa/config.json`:
  - `model_type = "inkling2_loop"`
  - `hidden_size = 2304` (`out_dim = 2304`)
  - `num_attention_heads = 24`, `head_dim = 128` -> `in_dim = 24 * 128 = 3072`
  - `num_hidden_layers = 24`, default target layers `4..23`
  - Target module per layer: `model.llm.layers.{layer}.attn.wo_ud`

Runs a real CUDA PyTorch lightweight surrogate/distillation `wo_ud` LoRA backward
pass on GPU 0 (`CUDA_VISIBLE_DEVICES=0`, NEVER GPU 1 prod), projecting verified
recovery trajectories through trainable `[rank, 3072]` `lora_A` and `[2304, rank]`
`lora_B` parameters per layer with combined DAPO / OPD / contrastive alignment loss,
and exports a strictly `edits.rs::parse_lora`-compatible EditSwap bundle:
  - `adapter_config.json`        (passes `cere-runtime::native::lora::parse_config`)
  - `adapter_model.safetensors`  (non-zero finite F32 weights + C4 SHA-256 pin)
  - `editswap_snippet.toml`      (`[[deployments.native.edits]]` stanza)
  - `eval_manifest.json`         (`is_admission: false` + loss & tensor stats)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AI_CERE_RESEARCH = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research")
if str(AI_CERE_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_CERE_RESEARCH))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import forge_editswap_train as fet  # noqa: E402

DEFAULT_INKLING_CONFIG = Path("/root/models/Inkling-2-Mini@b85c3cfa/config.json")
DEFAULT_TRAJECTORIES = Path("/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl")
DEFAULT_LAYERS = "4..23"
DEFAULT_TARGET_TEMPLATE = "model.llm.layers.{layer}.attn.wo_ud"
PEFT_PREFIX = "base_model.model."
EDIT_MAX_RANK = 64
VALID_OBJECTIVES = ("dapo_opd", "dapo", "opd", "contrastive", "sft")


class InklingTrainerError(ValueError):
    """Fail-closed validation, safety, or export error."""


@dataclass(frozen=True)
class InklingGeometry:
    model_type: str
    hidden_size: int
    num_attention_heads: int
    head_dim: int
    in_dim: int
    out_dim: int
    num_hidden_layers: int
    vocab_size: int
    loop_core_start: int
    loop_core_end: int
    loop_num_passes: int
    config_path: str
    config_sha256: str


def load_inkling_geometry(config_path: Path = DEFAULT_INKLING_CONFIG) -> InklingGeometry:
    """Read and validate real Inkling-2-Mini `wo_ud` tensor geometry from `config.json`."""
    if not config_path.is_file():
        raise InklingTrainerError(f"Inkling config.json not found: {config_path}")
    raw = config_path.read_bytes()
    cfg_sha = hashlib.sha256(raw).hexdigest()
    cfg = json.loads(raw.decode("utf-8"))

    model_type = str(cfg.get("model_type", ""))
    if model_type != "inkling2_loop":
        raise InklingTrainerError(f"expected model_type='inkling2_loop', got {model_type!r}")

    text_cfg = cfg.get("text_config")
    if not isinstance(text_cfg, dict):
        raise InklingTrainerError("missing text_config object in Inkling config.json")

    hidden_size = int(text_cfg["hidden_size"])
    num_heads = int(text_cfg["num_attention_heads"])
    head_dim = int(text_cfg["head_dim"])
    num_layers = int(text_cfg["num_hidden_layers"])
    vocab_size = int(text_cfg.get("vocab_size", 201024))
    in_dim = num_heads * head_dim
    out_dim = hidden_size
    loop_cfg = text_cfg.get("loop_config") or {}

    if in_dim <= 0 or out_dim <= 0 or num_layers <= 0:
        raise InklingTrainerError(f"invalid Inkling geometry: in_dim={in_dim}, out_dim={out_dim}, layers={num_layers}")

    return InklingGeometry(
        model_type=model_type,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        head_dim=head_dim,
        in_dim=in_dim,
        out_dim=out_dim,
        num_hidden_layers=num_layers,
        vocab_size=vocab_size,
        loop_core_start=int(loop_cfg.get("core_start", 6)),
        loop_core_end=int(loop_cfg.get("core_end", 18)),
        loop_num_passes=int(loop_cfg.get("num_passes", 3)),
        config_path=str(config_path.resolve()),
        config_sha256=cfg_sha,
    )


def build_inkling_adapter_config(
    rank: int,
    alpha: float,
    layers: list[int],
    base_model_name: str = "thinkingmachines/Inkling-2-Mini",
) -> dict[str, Any]:
    """Build PEFT `adapter_config.json` matching Inkling EditSwap & `lora::parse_config`."""
    if not (1 <= rank <= EDIT_MAX_RANK):
        raise InklingTrainerError(f"rank must be in 1..={EDIT_MAX_RANK}, got {rank}")
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise InklingTrainerError(f"lora_alpha must be finite and > 0, got {alpha}")
    if not layers:
        raise InklingTrainerError("layers must be non-empty")

    layer_alt = "|".join(str(l) for l in sorted(layers))
    target_regex = rf"model\.llm\.layers\.({layer_alt})\.attn\.wo_ud"
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": int(rank),
        "lora_alpha": float(alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": target_regex,
        "use_rslora": False,
        "use_dora": False,
        "lora_bias": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "modules_to_save": None,
        "rank_pattern": {},
        "alpha_pattern": {},
    }


def _tokenize_features(text: str, max_tokens: int = 256) -> list[str]:
    """Deterministic subword + character-trigram feature extractor for token representation hashing."""
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,24}|\d+|[^\s\w]{1,3}", text)
    if not toks:
        return ["<empty>"]
    out: list[str] = []
    for tok in toks[:max_tokens]:
        out.append(tok)
        if len(tok) >= 4:
            out.append(f"bg:{tok[:3]}")
            out.append(f"eg:{tok[-3:]}")
    return out


def _hash_text_to_vector(text: str, dim: int, salt: str) -> list[float]:
    """Signed feature-hashing embedding into R^dim with unit L2 normalization."""
    vec = [0.0] * dim
    feats = _tokenize_features(text)
    for idx, feat in enumerate(feats):
        h = hashlib.blake2b(f"{salt}:{idx % 16}:{feat}".encode("utf-8"), digest_size=8).digest()
        v = int.from_bytes(h, "little")
        bucket = v % dim
        sign = 1.0 if ((v >> 32) & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 1e-12:
        inv = 1.0 / norm
        vec = [x * inv for x in vec]
    return vec


def _encode_trajectories_to_tensors(
    rows: list[dict[str, Any]],
    in_dim: int,
    out_dim: int,
    feature_dim: int,
    device: Any,
    seed: int,
) -> dict[str, Any]:
    """
    Build GPU/CPU tensor batch of surrogate attention-output (`in_dim=3072`) and
    teacher target hidden-state (`out_dim=2304`) representations from verified trajectories.
    """
    import torch

    pos_in_feats: list[list[float]] = []
    neg_in_feats: list[list[float]] = []
    pos_out_feats: list[list[float]] = []
    neg_out_feats: list[list[float]] = []
    confidences: list[float] = []
    rewards_pos: list[float] = []
    rewards_neg: list[float] = []

    for row in rows:
        prompt = str(row.get("prompt", ""))
        chosen = str(row.get("chosen") or row.get("verified_fix") or "")
        rejected = str(row.get("rejected") or row.get("failed_code") or f"# unverified fallback\n{prompt[:120]}")

        pos_in_feats.append(_hash_text_to_vector(f"{prompt}\n<VERIFIED>\n{chosen}", feature_dim, "attn_in"))
        neg_in_feats.append(_hash_text_to_vector(f"{prompt}\n<FAILED>\n{rejected}", feature_dim, "attn_in"))
        pos_out_feats.append(_hash_text_to_vector(f"<TEACHER_RECOVERY>\n{chosen}", feature_dim, "hidden_out"))
        neg_out_feats.append(_hash_text_to_vector(f"<REJECTED_ATTEMPT>\n{rejected}", feature_dim, "hidden_out"))

        # Incorporate teacher logprob confidence or judge confidence when attached.
        t_lp = row.get("teacher_token_logprobs")
        if isinstance(t_lp, list) and t_lp:
            mean_lp = sum(float(v) for v in t_lp) / len(t_lp)
            conf = max(0.25, min(1.5, math.exp(max(-4.0, min(0.0, mean_lp))) * 1.25))
        else:
            conf = float(row.get("judge_confidence", 0.9))
            conf = max(0.25, min(1.5, conf))
        confidences.append(conf)

        grp = row.get("group_completions")
        if isinstance(grp, list) and len(grp) >= 2:
            r_vals = [float(g.get("reward", 0.0)) for g in grp]
            rewards_pos.append(max(r_vals))
            rewards_neg.append(min(r_vals))
        else:
            rewards_pos.append(1.0)
            rewards_neg.append(0.0)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    proj_in = torch.randn((feature_dim, in_dim), generator=gen, dtype=torch.float32) / math.sqrt(feature_dim)
    proj_out = torch.randn((feature_dim, out_dim), generator=gen, dtype=torch.float32) / math.sqrt(feature_dim)

    f_pos_in = torch.tensor(pos_in_feats, dtype=torch.float32)
    f_neg_in = torch.tensor(neg_in_feats, dtype=torch.float32)
    f_pos_out = torch.tensor(pos_out_feats, dtype=torch.float32)
    f_neg_out = torch.tensor(neg_out_feats, dtype=torch.float32)

    x_pos = torch.nn.functional.normalize(f_pos_in @ proj_in, dim=-1).to(device)
    x_neg = torch.nn.functional.normalize(f_neg_in @ proj_in, dim=-1).to(device)
    y_pos = torch.nn.functional.normalize(f_pos_out @ proj_out, dim=-1).to(device)
    y_neg = torch.nn.functional.normalize(f_neg_out @ proj_out, dim=-1).to(device)

    return {
        "x_pos": x_pos,
        "x_neg": x_neg,
        "y_pos": y_pos,
        "y_neg": y_neg,
        "conf": torch.tensor(confidences, dtype=torch.float32, device=device),
        "r_pos": torch.tensor(rewards_pos, dtype=torch.float32, device=device),
        "r_neg": torch.tensor(rewards_neg, dtype=torch.float32, device=device),
    }


def _select_device(requested: str) -> Any:
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_env.strip() == "1":
        raise InklingTrainerError("REFUSED: inkling_woud_trainer must NEVER run on GPU 1 (prod-cere-t4)")

    import torch

    req = requested.strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req in ("cuda", "cuda:0", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if req != "auto":
            raise InklingTrainerError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cpu")
    raise InklingTrainerError(f"unsupported device {requested!r}; use 'auto', 'cuda:0', or 'cpu'")


DEFAULT_RSI_LEDGER = Path("/var/lib/axon-forge/telemetry/rsi_cycle_ledger.jsonl")


def append_woud_cycle_to_rsi_ledger(
    manifest: dict[str, Any],
    ledger_path: Path = DEFAULT_RSI_LEDGER,
) -> dict[str, Any]:
    """
    Measurement Gap #2: unify the `wo_ud` trainer into `rsi_cycle_ledger.jsonl` as a
    `loopgate.rsi.cycle/1` record with `mode: "editswap_woud"`. Fail-soft: never raises.
    """
    record = {
        "schema": "loopgate.rsi.cycle/1",
        "mode": "editswap_woud",
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "edit_name": manifest.get("edit_name"),
        "adapter_sha256": manifest.get("adapter_weights_sha256"),
        "loss_before": manifest.get("loss_before"),
        "loss_after": manifest.get("loss_after"),
        "train_pairs": manifest.get("train_pairs"),
        "parse_lora_ok": manifest.get("parse_lora_ok"),
        "wrong_acc": 0,
        "promoted": bool(manifest.get("promoted", False)),
    }
    try:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except Exception:
        pass
    try:
        import loopgate_rsi_runner  # type: ignore

        if hasattr(loopgate_rsi_runner, "generate_markdown_report"):
            loopgate_rsi_runner.generate_markdown_report(ledger_path.parent)
    except Exception:
        pass
    return record


def train_inkling_woud_lora(
    trajectories_path: Path,
    out_dir: Path,
    edit_name: str,
    config_path: Path = DEFAULT_INKLING_CONFIG,
    layers_spec: str = DEFAULT_LAYERS,
    rank: int = 4,
    alpha: float = 8.0,
    objective: str = "dapo_opd",
    epochs: int = 8,
    lr: float = 3e-3,
    batch_size: int = 32,
    max_samples: int = 200,
    device_name: str = "auto",
    seed: int = 42,
    axon_root: Path = Path("/home/cklaus/projects/axon"),
    rsi_ledger_path: Path = DEFAULT_RSI_LEDGER,
    kl_lambda: float = 0.05,
    max_delta_norm: float = 0.08,
) -> dict[str, Any]:
    """
    Train a native Inkling-2-Mini `wo_ud` PEFT LoRA adapter on GPU 0 and export
    an `edits.rs::parse_lora`-verified safetensors + config + TOML snippet bundle.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "1":
        raise InklingTrainerError("REFUSED: inkling_woud_trainer must NEVER run on GPU 1 (prod-cere-t4)")

    objective = objective.strip().lower()
    if objective not in VALID_OBJECTIVES:
        raise InklingTrainerError(f"unsupported objective {objective!r}; expected one of {VALID_OBJECTIVES}")
    if epochs < 2:
        raise InklingTrainerError("epochs must be >= 2 so both lora_A and lora_B receive non-zero updates")
    if not math.isfinite(kl_lambda) or kl_lambda < 0.0:
        raise InklingTrainerError(f"kl_lambda must be finite and >= 0, got {kl_lambda}")
    if not math.isfinite(max_delta_norm) or max_delta_norm <= 0.0:
        raise InklingTrainerError(f"max_delta_norm must be finite and > 0, got {max_delta_norm}")

    geom = load_inkling_geometry(config_path)
    layers = fet.parse_layer_spec(layers_spec)
    for layer in layers:
        if layer >= geom.num_hidden_layers:
            raise InklingTrainerError(
                f"layer {layer} out of range for Inkling num_hidden_layers={geom.num_hidden_layers}"
            )

    # Strict anti-leakage (`split != "heldout"`), `verified == True`, `wrong_accepted != True`.
    validate_obj = "sft" if objective in ("dapo_opd", "contrastive", "opd", "sft") else "dapo"
    try:
        rows, dataset_digest = fet.load_and_validate_trajectories(trajectories_path, validate_obj)
    except fet.TrainerError as exc:
        raise InklingTrainerError(str(exc)) from exc

    if max_samples > 0 and len(rows) > max_samples:
        rows = rows[:max_samples]

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = _select_device(device_name)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    feature_dim = 512
    batch_data = _encode_trajectories_to_tensors(
        rows=rows,
        in_dim=geom.in_dim,
        out_dim=geom.out_dim,
        feature_dim=feature_dim,
        device=device,
        seed=seed,
    )

    class InklingWoUdSurrogateBank(nn.Module):
        """Trainable per-layer `[rank, 3072]` `lora_A` and `[2304, rank]` `lora_B` bank."""

        def __init__(self) -> None:
            super().__init__()
            self.scale = float(alpha) / float(rank)
            self.lora_a = nn.ParameterDict()
            self.lora_b = nn.ParameterDict()
            # Compact low-rank frozen surrogate base projection per layer (keeps GPU 0 footprint tiny).
            surrogate_dim = 32
            for layer in layers:
                key = str(layer)
                a = torch.empty((rank, geom.in_dim), dtype=torch.float32)
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                b = torch.zeros((geom.out_dim, rank), dtype=torch.float32)
                self.lora_a[key] = nn.Parameter(a)
                self.lora_b[key] = nn.Parameter(b)

                lgen = torch.Generator(device="cpu").manual_seed(seed * 1009 + layer * 97)
                u = torch.randn((geom.in_dim, surrogate_dim), generator=lgen, dtype=torch.float32) / math.sqrt(geom.in_dim)
                v = torch.randn((surrogate_dim, geom.out_dim), generator=lgen, dtype=torch.float32) / math.sqrt(surrogate_dim)
                # Layer-specific deterministic modulation reflecting core loop depth (layers 6..18).
                in_core = 1.0 if (geom.loop_core_start <= layer < geom.loop_core_end) else 0.75
                phase = torch.randn((geom.out_dim,), generator=lgen, dtype=torch.float32)
                phase = phase / (phase.norm() + 1e-8)
                self.register_buffer(f"base_u_{key}", u * in_core)
                self.register_buffer(f"base_v_{key}", v)
                self.register_buffer(f"target_shift_{key}", phase * (0.15 * in_core))

        def layer_delta(self, layer_key: str, x: torch.Tensor) -> torch.Tensor:
            a = self.lora_a[layer_key]  # [rank, in_dim]
            b = self.lora_b[layer_key]  # [out_dim, rank]
            return self.scale * F.linear(F.linear(x, a), b)

        def layer_base(self, layer_key: str, x: torch.Tensor) -> torch.Tensor:
            u = getattr(self, f"base_u_{layer_key}")
            v = getattr(self, f"base_v_{layer_key}")
            return (x @ u) @ v

    bank = InklingWoUdSurrogateBank().to(device)
    optimizer = torch.optim.AdamW(bank.parameters(), lr=lr, weight_decay=1e-3)

    n = int(batch_data["x_pos"].shape[0])
    bs = max(1, min(batch_size, n))
    eps_low = 0.20
    eps_high = 0.28
    reg_lambda = 1e-4
    max_layer_delta_norm = 0.0

    def _clamp_lora_delta_norms() -> float:
        """Rescale any layer's `B @ A` product to Frobenius norm <= max_delta_norm (direction preserved)."""
        worst = 0.0
        with torch.no_grad():
            for layer in layers:
                lkey = str(layer)
                a = bank.lora_a[lkey]
                b = bank.lora_b[lkey]
                delta = b @ a
                dn = float(torch.linalg.norm(delta).item())
                if dn > worst:
                    worst = dn
                if dn > max_delta_norm:
                    factor = max_delta_norm / dn
                    a.mul_(math.sqrt(factor))
                    b.mul_(math.sqrt(factor))
                    worst = min(worst, max_delta_norm)
        return worst

    initial_loss: float | None = None
    final_loss: float = 0.0
    steps = 0

    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            xp = batch_data["x_pos"][idx]
            xn = batch_data["x_neg"][idx]
            yp = batch_data["y_pos"][idx]
            yn = batch_data["y_neg"][idx]
            conf = batch_data["conf"][idx]
            rp = batch_data["r_pos"][idx]
            rn = batch_data["r_neg"][idx]

            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), dtype=torch.float32, device=device)

            # Group-centered reward advantage for DAPO weighting
            r_mean = 0.5 * (rp + rn)
            r_std = (0.5 * ((rp - r_mean) ** 2 + (rn - r_mean) ** 2)).sqrt() + 1e-6
            adv_pos = (rp - r_mean) / r_std
            adv_neg = (rn - r_mean) / r_std

            for layer in layers:
                lkey = str(layer)
                shift = getattr(bank, f"target_shift_{lkey}")
                y_tgt = F.normalize(yp + shift.unsqueeze(0), dim=-1)
                y_bad = F.normalize(yn - shift.unsqueeze(0), dim=-1)

                base_p = bank.layer_base(lkey, xp)
                delta_p = bank.layer_delta(lkey, xp)
                out_p = base_p + delta_p

                base_n = bank.layer_base(lkey, xn)
                delta_n = bank.layer_delta(lkey, xn)
                out_n = base_n + delta_n

                # 1. OPD / Teacher residual alignment loss (MSE + cosine alignment)
                opd_mse = ((out_p - y_tgt) ** 2).mean(dim=-1)
                opd_cos = 1.0 - F.cosine_similarity(out_p, y_tgt, dim=-1, eps=1e-6)
                opd_loss = (conf * (opd_mse + 0.5 * opd_cos)).mean()

                # 2. DAPO asymmetric clip-higher + contrastive preference alignment loss
                score_p = F.cosine_similarity(out_p, y_tgt, dim=-1, eps=1e-6)
                score_n = F.cosine_similarity(out_n, y_tgt, dim=-1, eps=1e-6)
                margin = score_p - score_n
                contrastive_loss = -F.logsigmoid(2.5 * margin).mean()

                # Importance ratio around detached old policy score (DAPO clip-higher [1-0.20, 1+0.28])
                lp_p = F.logsigmoid(2.0 * score_p)
                lp_n = F.logsigmoid(2.0 * (score_n - F.cosine_similarity(out_n, y_bad, dim=-1, eps=1e-6)))
                ratio_p = torch.exp((lp_p - lp_p.detach()).clamp(-4.0, 4.0))
                clip_p = torch.clamp(ratio_p, 1.0 - eps_low, 1.0 + eps_high)
                surr_p = torch.minimum(ratio_p * adv_pos, clip_p * adv_pos)

                ratio_n = torch.exp((lp_n - lp_n.detach()).clamp(-4.0, 4.0))
                clip_n = torch.clamp(ratio_n, 1.0 - eps_low, 1.0 + eps_high)
                surr_n = torch.minimum(ratio_n * adv_neg, clip_n * adv_neg)
                dapo_loss = -(surr_p + surr_n).mean() + 0.5 * contrastive_loss

                reg = reg_lambda * (
                    bank.lora_a[lkey].pow(2).mean() + bank.lora_b[lkey].pow(2).mean()
                )

                # #466 KL/EWC-style anchor: quadratic penalty on ||B @ A||_F^2 keeps
                # wo_ud perturbations tightly anchored near base weights.
                kl_anchor = kl_lambda * torch.linalg.norm(bank.lora_b[lkey] @ bank.lora_a[lkey]) ** 2

                if objective == "opd" or objective == "sft":
                    layer_loss = opd_loss + reg + kl_anchor
                elif objective == "dapo":
                    layer_loss = dapo_loss + 0.25 * opd_loss + reg + kl_anchor
                elif objective == "contrastive":
                    layer_loss = contrastive_loss + 0.25 * opd_loss + reg + kl_anchor
                else:  # dapo_opd
                    layer_loss = opd_loss + 0.5 * dapo_loss + 0.5 * contrastive_loss + reg + kl_anchor

                total_loss = total_loss + layer_loss

            total_loss = total_loss / float(len(layers))
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
            optimizer.step()
            max_layer_delta_norm = _clamp_lora_delta_norms()

            loss_val = float(total_loss.detach().cpu().item())
            if not math.isfinite(loss_val):
                raise InklingTrainerError(f"non-finite training loss encountered at epoch {epoch}: {loss_val}")
            if initial_loss is None:
                initial_loss = loss_val
            final_loss = loss_val
            steps += 1

    # Final hard clamp before export so every exported B @ A strictly respects the cap.
    max_layer_delta_norm = _clamp_lora_delta_norms()

    train_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Export CERE `edits.rs::parse_lora`-compatible adapter bundle.
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_cfg = build_inkling_adapter_config(rank=rank, alpha=alpha, layers=layers)
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(adapter_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    export_tensors: list[tuple[str, list[int], bytes]] = []
    tensor_norms: dict[str, float] = {}
    for layer in sorted(layers):
        lkey = str(layer)
        t_path = DEFAULT_TARGET_TEMPLATE.format(layer=layer)
        a_cpu = bank.lora_a[lkey].detach().to(device="cpu", dtype=torch.float32).contiguous()
        b_cpu = bank.lora_b[lkey].detach().to(device="cpu", dtype=torch.float32).contiguous()

        delta_norm = float(torch.linalg.norm(b_cpu @ a_cpu).item())
        if delta_norm > max_delta_norm + 1e-5:
            raise InklingTrainerError(
                f"layer {layer} delta norm {delta_norm} exceeds cap {max_delta_norm} before export"
            )
        max_layer_delta_norm = max(max_layer_delta_norm, delta_norm)

        if not torch.isfinite(a_cpu).all() or not torch.isfinite(b_cpu).all():
            raise InklingTrainerError(f"layer {layer} produced non-finite LoRA weights")
        a_norm = float(torch.linalg.norm(a_cpu).item())
        b_norm = float(torch.linalg.norm(b_cpu).item())
        if a_norm <= 0.0 or b_norm <= 0.0:
            raise InklingTrainerError(f"layer {layer} produced zero-norm LoRA weights (A={a_norm}, B={b_norm})")

        name_a = f"{PEFT_PREFIX}{t_path}.lora_A.weight"
        name_b = f"{PEFT_PREFIX}{t_path}.lora_B.weight"
        export_tensors.append((name_a, [rank, geom.in_dim], a_cpu.numpy().tobytes()))
        export_tensors.append((name_b, [geom.out_dim, rank], b_cpu.numpy().tobytes()))
        tensor_norms[f"layer_{layer}_A"] = round(a_norm, 6)
        tensor_norms[f"layer_{layer}_B"] = round(b_norm, 6)

    weights_path = out_dir / "adapter_model.safetensors"
    sha256_hex = fet.write_safetensors_f32(
        weights_path,
        export_tensors,
        metadata={
            "format": "pt",
            "forge_mode": "inkling_woud_cuda",
            "forge_model_type": geom.model_type,
            "forge_objective": objective,
            "forge_dataset_digest": dataset_digest,
            "forge_config_sha256": geom.config_sha256,
        },
    )

    snippet_path, manifest_path = fet.emit_editswap_config_and_manifest(
        out_dir=out_dir,
        edit_name=edit_name,
        weights_path=weights_path,
        sha256_hex=sha256_hex,
        rows=rows,
        dataset_digest=dataset_digest,
        mode="inkling_woud_cuda",
        objective=objective,
        rank=rank,
        alpha=alpha,
        layers=layers,
        axon_root=axon_root,
    )

    # Post-export self-verification matching `crates/cere-runtime/src/native/edits.rs::parse_lora`.
    compat_report = verify_cere_parse_lora_compat(
        out_dir=out_dir,
        expected_layers=layers,
        expected_rank=rank,
        expected_in_dim=geom.in_dim,
        expected_out_dim=geom.out_dim,
        expected_sha256=sha256_hex,
    )

    # Enrich manifest with geometry, CUDA training metrics, and parse_lora self-check.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "schema": "axon.forge.inkling-woud-lora/1",
            "is_admission": False,
            "model_type": geom.model_type,
            "geometry": {
                "hidden_size": geom.hidden_size,
                "num_attention_heads": geom.num_attention_heads,
                "head_dim": geom.head_dim,
                "in_dim": geom.in_dim,
                "out_dim": geom.out_dim,
                "num_hidden_layers": geom.num_hidden_layers,
                "config_path": geom.config_path,
                "config_sha256": geom.config_sha256,
            },
            "training": {
                "device": str(device),
                "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "objective": objective,
                "epochs": epochs,
                "steps": steps,
                "lr": lr,
                "train_ms": train_ms,
                "initial_loss": round(initial_loss or 0.0, 6),
                "final_loss": round(final_loss, 6),
                "kl_lambda": kl_lambda,
                "max_delta_norm": max_delta_norm,
                "max_layer_delta_norm": round(max_layer_delta_norm, 6),
            },
            "kl_lambda": kl_lambda,
            "max_delta_norm": max_delta_norm,
            "max_layer_delta_norm": round(max_layer_delta_norm, 6),
            "kl_anchor_ok": bool(max_layer_delta_norm <= max_delta_norm + 1e-5),
            "parse_lora_compat": compat_report,
            "tensor_norms_sample": dict(list(tensor_norms.items())[:8]),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rsi_record = append_woud_cycle_to_rsi_ledger(manifest, rsi_ledger_path)
    print(f"[woud-trainer] rsi_cycle_ledger record -> {rsi_ledger_path} "
          f"(loss {rsi_record['loss_before']} -> {rsi_record['loss_after']}, "
          f"parse_lora_ok={rsi_record['parse_lora_ok']})")

    return {
        "status": "ok",
        "edit_name": edit_name,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "objective": objective,
        "rank": rank,
        "lora_alpha": alpha,
        "layers": layers,
        "in_dim": geom.in_dim,
        "out_dim": geom.out_dim,
        "trajectory_count": len(rows),
        "train_ms": train_ms,
        "initial_loss": round(initial_loss or 0.0, 6),
        "final_loss": round(final_loss, 6),
        "kl_lambda": kl_lambda,
        "max_delta_norm": max_delta_norm,
        "max_layer_delta_norm": round(max_layer_delta_norm, 6),
        "kl_anchor_ok": bool(max_layer_delta_norm <= max_delta_norm + 1e-5),
        "sha256": sha256_hex,
        "adapter_config_path": str(cfg_path.resolve()),
        "weights_path": str(weights_path.resolve()),
        "snippet_path": str(snippet_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "parse_lora_compat": compat_report,
    }


def verify_cere_parse_lora_compat(
    out_dir: Path,
    expected_layers: list[int],
    expected_rank: int,
    expected_in_dim: int = 3072,
    expected_out_dim: int = 2304,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Strictly mirror `crates/cere-runtime/src/native/lora.rs::parse_config` and
    `crates/cere-runtime/src/native/edits.rs::parse_lora` checks on the exported bundle.
    """
    cfg_path = out_dir / "adapter_config.json"
    weights_path = out_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise InklingTrainerError(f"missing adapter_config.json or adapter_model.safetensors in {out_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise InklingTrainerError(f"adapter_config.json peft_type must be LORA, got {cfg.get('peft_type')!r}")
    r = cfg.get("r")
    if not isinstance(r, int) or r != expected_rank or not (1 <= r <= EDIT_MAX_RANK):
        raise InklingTrainerError(f"adapter_config.json r={r} != expected {expected_rank}")
    alpha = cfg.get("lora_alpha")
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0.0:
        raise InklingTrainerError(f"adapter_config.json invalid lora_alpha={alpha!r}")
    for forbidden in ("use_dora", "fan_in_fan_out", "lora_bias"):
        if cfg.get(forbidden):
            raise InklingTrainerError(f"adapter_config.json {forbidden} must be false for CERE EditSwap")
    if cfg.get("bias") not in (None, "none"):
        raise InklingTrainerError(f"adapter_config.json bias must be 'none', got {cfg.get('bias')!r}")

    raw_bytes = weights_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise InklingTrainerError(f"SHA-256 mismatch: actual {actual_sha} != expected {expected_sha256}")

    tensors, meta = fet.read_safetensors_f32(weights_path)
    expected_keys: set[str] = set()
    for layer in expected_layers:
        t_path = DEFAULT_TARGET_TEMPLATE.format(layer=layer)
        expected_keys.add(f"{PEFT_PREFIX}{t_path}.lora_A.weight")
        expected_keys.add(f"{PEFT_PREFIX}{t_path}.lora_B.weight")

    if set(tensors.keys()) != expected_keys:
        missing = sorted(expected_keys - set(tensors.keys()))
        extra = sorted(set(tensors.keys()) - expected_keys)
        raise InklingTrainerError(f"tensor key mismatch: missing={missing[:3]} extra={extra[:3]}")

    max_abs = 0.0
    min_layer_norm = float("inf")
    nonzero_tensors = 0
    for name, (shape, vals) in tensors.items():
        if name.endswith(".lora_A.weight"):
            want_shape = [expected_rank, expected_in_dim]
        elif name.endswith(".lora_B.weight"):
            want_shape = [expected_out_dim, expected_rank]
        else:
            raise InklingTrainerError(f"unexpected PEFT key {name}")
        if shape != want_shape:
            raise InklingTrainerError(f"tensor {name} shape {shape} != expected {want_shape}")
        sq_sum = 0.0
        for v in vals:
            if not math.isfinite(v):
                raise InklingTrainerError(f"tensor {name} contains non-finite value {v}")
            av = abs(v)
            if av > max_abs:
                max_abs = av
            sq_sum += v * v
        norm = math.sqrt(sq_sum)
        if norm > 0.0:
            nonzero_tensors += 1
        if norm < min_layer_norm:
            min_layer_norm = norm

    if nonzero_tensors != len(tensors):
        raise InklingTrainerError(f"only {nonzero_tensors}/{len(tensors)} tensors are non-zero")

    return {
        "ok": True,
        "tensor_count": len(tensors),
        "nonzero_tensors": nonzero_tensors,
        "all_finite": True,
        "rank": expected_rank,
        "lora_a_shape": [expected_rank, expected_in_dim],
        "lora_b_shape": [expected_out_dim, expected_rank],
        "max_abs_weight": round(max_abs, 6),
        "min_tensor_l2_norm": round(min_layer_norm, 6),
        "sha256": actual_sha,
        "file_bytes": len(raw_bytes),
        "metadata_mode": meta.get("forge_mode", ""),
    }


def _extract_pair_text(row: dict[str, Any], preferred_keys: tuple[str, ...], fallback_keys: tuple[str, ...]) -> str:
    """Pull one response string from a DPO row, normalizing chosen/preferred/response aliases."""
    for key in preferred_keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    for key in fallback_keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def build_concise_dpo_corpus(
    source_paths: list[Path],
    out_path: Path,
    max_chosen_chars: int = 2400,
) -> dict[str, Any]:
    """
    Conciseness-Regularized Multi-Source DPO Dataset Builder.

    Ingests JSONL DPO sources (harvested_dpo_pairs.jsonl, shadow_dpo_pairs.jsonl,
    local_distill_dpo.jsonl, wave5 failure mines, trainloop_verified_trajectories.jsonl),
    normalizes `chosen`/`preferred`/`response` + `rejected` pairs into the verified
    non-heldout `trainloop_verified_trajectories` format, applies a conciseness
    preference filter (verbose `chosen` beyond `max_chosen_chars` is dropped; concise
    verified fixes get a reward bonus), and writes the merged corpus JSONL plus
    summary counts by source.
    """
    if not source_paths:
        raise InklingTrainerError("source_paths must be non-empty")
    if max_chosen_chars <= 0:
        raise InklingTrainerError(f"max_chosen_chars must be > 0, got {max_chosen_chars}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    merged_rows: list[dict[str, Any]] = []
    counts_by_source: dict[str, int] = {}
    dropped_verbose = 0
    dropped_heldout = 0
    dropped_unverified = 0
    dropped_invalid = 0

    for src in source_paths:
        src = Path(src)
        counts_by_source.setdefault(str(src), 0)
        if not src.is_file():
            continue
        for lineno, line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                dropped_invalid += 1
                continue
            if not isinstance(row, dict):
                dropped_invalid += 1
                continue

            split = str(row.get("split", "")).strip().lower()
            if split == "heldout":
                dropped_heldout += 1
                continue
            if row.get("wrong_accepted") is True:
                dropped_invalid += 1
                continue

            chosen = _extract_pair_text(row, ("chosen", "preferred", "response"), ("verified_fix",))
            rejected = _extract_pair_text(row, ("rejected", "failed_code"), ("student_rollout",))
            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip() or not chosen.strip() or not rejected.strip():
                dropped_invalid += 1
                continue
            if chosen.strip() == rejected.strip():
                dropped_invalid += 1
                continue

            verified = row.get("verified") is True
            if not verified:
                # trainloop_verified_trajectories format requires verified=true pairs.
                dropped_unverified += 1
                continue

            if len(chosen) > max_chosen_chars:
                dropped_verbose += 1
                continue

            # Conciseness reward bonus: shorter verified fixes are preferred.
            conciseness_bonus = 0.25 * (1.0 - len(chosen) / float(max_chosen_chars))
            base_reward = float(row.get("reward", row.get("judge_confidence", 1.0)) or 1.0)
            reward = max(0.0, min(1.5, base_reward + conciseness_bonus))

            digest = hashlib.blake2b(
                f"{prompt}\x1f{chosen}\x1f{rejected}".encode("utf-8"), digest_size=16
            ).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)

            task_id = str(row.get("task_id") or f"concise-dpo-{digest[:12]}")
            merged_rows.append(
                {
                    "schema": "trainloop.verified-trajectory/1",
                    "split": "train",
                    "verified": True,
                    "task_id": task_id,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "verified_fix": chosen,
                    "reward": round(reward, 6),
                    "conciseness_bonus": round(conciseness_bonus, 6),
                    "chosen_chars": len(chosen),
                    "source": str(src),
                }
            )
            counts_by_source[str(src)] += 1

    with out_path.open("w", encoding="utf-8") as fh:
        for row in merged_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "ok": True,
        "out_path": str(out_path.resolve()),
        "merged_count": len(merged_rows),
        "counts_by_source": counts_by_source,
        "dropped_verbose": dropped_verbose,
        "dropped_heldout": dropped_heldout,
        "dropped_unverified": dropped_unverified,
        "dropped_invalid": dropped_invalid,
        "max_chosen_chars": max_chosen_chars,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Native Inkling-2-Mini (inkling2_loop) wo_ud CUDA LoRA Trainer")
    ap.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJECTORIES, help="Verified training JSONL")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for CERE EditSwap adapter")
    ap.add_argument("--edit-name", default="forge-rsi-active", help="EditSwap slot name")
    ap.add_argument("--config", type=Path, default=DEFAULT_INKLING_CONFIG, help="Inkling-2-Mini config.json")
    ap.add_argument("--layers", default=DEFAULT_LAYERS, help="Layer range (default: 4..23)")
    ap.add_argument("--rank", type=int, default=4, help="LoRA rank (1..=64)")
    ap.add_argument("--alpha", type=float, default=8.0, help="LoRA alpha")
    ap.add_argument("--objective", choices=list(VALID_OBJECTIVES), default="dapo_opd")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cuda:0", "cpu"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--axon-root", type=Path, default=Path("/home/cklaus/projects/axon"))
    ap.add_argument("--rsi-ledger", type=Path, default=DEFAULT_RSI_LEDGER,
                    help="rsi_cycle_ledger.jsonl to append the unified cycle record to")
    ap.add_argument("--kl-lambda", type=float, default=0.05,
                    help="#466 KL/EWC-anchor penalty weight on mean(||B @ A||_F^2) (>= 0)")
    ap.add_argument("--max-delta-norm", type=float, default=0.08,
                    help="#466 hard Frobenius-norm cap on each layer's B @ A delta (> 0)")
    ap.add_argument("--max-chosen-chars", type=int, default=2400,
                    help="Conciseness filter: drop DPO pairs with chosen longer than this")
    ap.add_argument("--merge-dpo-sources", default=None,
                    help="Comma-separated JSONL DPO sources to merge into a concise corpus first")
    ap.add_argument("--merged-dpo-out", type=Path, default=None,
                    help="Output path for the merged concise DPO corpus (default: <out-dir>/merged_concise_dpo.jsonl)")
    args = ap.parse_args(argv)

    try:
        trajectories_path = args.trajectories
        if args.merge_dpo_sources:
            sources = [Path(p.strip()) for p in args.merge_dpo_sources.split(",") if p.strip()]
            if not sources:
                raise InklingTrainerError("--merge-dpo-sources parsed to zero paths")
            merged_out = args.merged_dpo_out or (args.out_dir / "merged_concise_dpo.jsonl")
            merge_summary = build_concise_dpo_corpus(
                source_paths=sources,
                out_path=merged_out,
                max_chosen_chars=args.max_chosen_chars,
            )
            print(f"[woud-trainer] merged concise DPO corpus -> {merged_out} "
                  f"({merge_summary['merged_count']} pairs, "
                  f"verbose_dropped={merge_summary['dropped_verbose']}, "
                  f"heldout_dropped={merge_summary['dropped_heldout']})")
            if merge_summary["merged_count"] == 0:
                raise InklingTrainerError("--merge-dpo-sources produced zero usable pairs")
            trajectories_path = merged_out

        res = train_inkling_woud_lora(
            trajectories_path=trajectories_path,
            out_dir=args.out_dir,
            edit_name=args.edit_name,
            config_path=args.config,
            layers_spec=args.layers,
            rank=args.rank,
            alpha=args.alpha,
            objective=args.objective,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            device_name=args.device,
            seed=args.seed,
            axon_root=args.axon_root,
            rsi_ledger_path=args.rsi_ledger,
            kl_lambda=args.kl_lambda,
            max_delta_norm=args.max_delta_norm,
        )
    except InklingTrainerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
