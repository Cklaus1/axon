#!/usr/bin/env python3
"""Pillar 1 — Train Looped-Qwen3.8-Flash-Next-Coder-v3 (Multi-Point Cross-Pass Adapter).

Upgrades `train_looped_coder_v2.py` to train multi-point cross-pass modules warm-started
from `ckpt_coder_v2.safetensors` (or `ckpt_final.safetensors`):
  1. `attnres_depth.pass_1.{norm.weight, query, gate}` — pass-1 cross-depth attention
  2. `attnres_depth.pass_2.{norm.weight, query, gate}` — pass-2 cross-depth attention
  3. `attnres_depth.final.{norm.weight, query, gate}`  — final cross-depth attention
     trained with reward-weighted GRPO/DAPO + verified concise-think SFT + Direct-Identity KL anchor
  4. `halting_gate.{w1, b1, w2, b2}` — calibrated 3-gear ordinal router predicting
     Gear 1 (Direct T=1) vs Gear 2 (Standard Think T=2) vs Gear 3 (Hard Escalation T=3 + LoopCD)
  5. Optional `coda` & `HCWorkspaceEntry`/`HCCrossPassMixer` gate-delta fine-tuning
     (`g_state_pass_delta`, `g_mix_pass_delta`) when full pass activations are provided.

Exports drop-in `/root/models/edits/looped-qwen38-coder-v3/ckpt_coder_v3.safetensors` + `.json`.
Supports pure CPU execution (`--device cpu`) as well as CUDA when explicitly requested.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_MODEL_DIR = Path("/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-NVFP4")
V2_CKPT_PATH = Path("/root/models/edits/looped-qwen38-coder-v2/ckpt_coder_v2.safetensors")
V2_META_PATH = Path("/root/models/edits/looped-qwen38-coder-v2/ckpt_coder_v2.json")
V1_CKPT_PATH = Path("/root/models/edits/looped-qwen38-v0/ckpt_final.safetensors")
V1_META_PATH = Path("/root/models/edits/looped-qwen38-v0/ckpt_final.json")
DEFAULT_OUT_DIR = Path("/root/models/edits/looped-qwen38-coder-v3")

HC = 4
HIDDEN = 2560
HC_DIM = HC * HIDDEN
RMS_EPS = 1e-6
PASS_SLOTS = 7


class FrozenFinalHead(nn.Module):
    """Exact bit-faithful PyTorch mirror of CERE `k3::hc_mix` (final_mixer) + `lm_head`.

    Supports both real model shard loading (`from_model_dir`) and lightweight synthetic
    initialization (`from_synthetic`) for pure-CPU unit testing.
    """

    def __init__(
        self,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        lm_head: torch.Tensor,
        hc: int = HC,
        hidden: int = HIDDEN,
    ) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.register_buffer("w_norm", w_norm.float())
        self.register_buffer("w_down", w_down.float())
        self.register_buffer("w_up", w_up.float())
        self.register_buffer("lm_head", lm_head)

    @classmethod
    def from_model_dir(cls, model_dir: Path, device: torch.device) -> "FrozenFinalHead":
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        f_hc = model_dir / idx["model.language_model.hyper_connection_mixer.hc_norm.weight"]
        f_lm = model_dir / idx["lm_head.weight"]
        with safe_open(str(f_hc), framework="pt", device="cpu") as f:
            w_norm = f.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")
            w_down = f.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
            w_up = f.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
        with safe_open(str(f_lm), framework="pt", device="cpu") as f:
            lm_head = f.get_tensor("lm_head.weight")
        head = cls(w_norm, w_down, w_up, lm_head.to(torch.bfloat16), hc=HC, hidden=HIDDEN)
        return head.to(device)

    @classmethod
    def from_synthetic(
        cls,
        *,
        vocab_size: int = 256,
        hc: int = HC,
        hidden: int = 64,
        bottleneck: int = 16,
        seed: int = 0,
        device: torch.device | None = None,
    ) -> "FrozenFinalHead":
        gen = torch.Generator().manual_seed(seed)
        hc_dim = hc * hidden
        w_norm = torch.zeros(hc_dim, dtype=torch.float32)
        w_down = torch.randn(bottleneck, hc_dim, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(hc_dim))
        w_up = torch.randn(hc_dim, bottleneck, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(bottleneck))
        lm_head = torch.randn(vocab_size, hidden, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(hidden))
        head = cls(w_norm, w_down, w_up, lm_head, hc=hc, hidden=hidden)
        return head.to(device or torch.device("cpu"))

    def final_mix(self, hyper: torch.Tensor) -> torch.Tensor:
        x = hyper.float().view(-1, self.hc, self.hidden)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        normed = x * inv_rms * (1.0 + self.w_norm.view(1, self.hc, self.hidden))
        normed_flat = normed.view(-1, self.hc_dim)
        t = F.silu(F.linear(normed_flat, self.w_down) / float(self.hc))
        gate = torch.sigmoid(F.linear(t, self.w_up)).view(-1, self.hc, self.hidden)
        return (gate * normed).mean(dim=1)

    def logits_chunk(self, mixed_slice: torch.Tensor) -> torch.Tensor:
        return F.linear(mixed_slice.to(self.lm_head.dtype), self.lm_head).float()

    def token_logprobs(self, hyper: torch.Tensor, targets: torch.Tensor, chunk: int = 64) -> torch.Tensor:
        """Exact per-token log P(targets[i] | hyper[i]) without materializing full [N, V]."""
        mixed = self.final_mix(hyper)
        out = []
        n = mixed.shape[0]
        for s in range(0, n, chunk):
            logits = self.logits_chunk(mixed[s : s + chunk])
            log_z = torch.logsumexp(logits, dim=-1)
            tgt = targets[s : s + chunk].long()
            tgt_logit = logits.gather(1, tgt.unsqueeze(1)).squeeze(1)
            out.append(tgt_logit - log_z)
        return torch.cat(out, dim=0)

    def kl_divergence(self, hyper_ref: torch.Tensor, hyper_cur: torch.Tensor, chunk: int = 32) -> torch.Tensor:
        """Exact mean token-level KL(P_ref || P_cur) for Direct-Identity KL anchor."""
        mixed_ref = self.final_mix(hyper_ref.detach())
        mixed_cur = self.final_mix(hyper_cur)
        kls = []
        n = mixed_cur.shape[0]
        for s in range(0, n, chunk):
            with torch.no_grad():
                logits_ref = self.logits_chunk(mixed_ref[s : s + chunk])
                log_p_ref = F.log_softmax(logits_ref, dim=-1)
                p_ref = log_p_ref.exp()
            logits_cur = self.logits_chunk(mixed_cur[s : s + chunk])
            log_p_cur = F.log_softmax(logits_cur, dim=-1)
            kl = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1)
            kls.append(kl)
        return torch.cat(kls, dim=0).mean()


class AttnResDepthStage(nn.Module):
    """Exact PyTorch mirror of CERE `loop_adapter.cu::attnres_depth_kernel` for any depth stage.

    Works identically for `pass_1`, `pass_2`, and `final` cross-depth attention stages.
    At `gate == 0`, output equals `states[:, -1, :]` bit-for-bit (lossless identity start).
    """

    def __init__(self, hc: int = HC, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.norm = nn.Parameter(torch.ones(self.hc_dim, dtype=torch.float32))
        self.query = nn.Parameter(torch.randn(self.hc_dim, dtype=torch.float32) * 0.02)
        self.gate = nn.Parameter(torch.zeros(self.hc_dim, dtype=torch.float32))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: [N, n_hist, hc_dim]
        n, nh, _ = states.shape
        h = states.float().view(n, nh, self.hc, self.hidden)
        inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        h_norm = h * inv_rms * self.norm.view(1, 1, self.hc, self.hidden)
        q = self.query.view(1, 1, self.hc, self.hidden)
        scores = (h_norm * q).sum(dim=-1) / math.sqrt(self.hidden)  # [N, nh, hc]
        alpha = F.softmax(scores, dim=1)
        mix = (alpha.unsqueeze(-1) * h).sum(dim=1).view(n, self.hc_dim)
        tail = states[:, -1, :].float()
        return tail + self.gate.view(1, self.hc_dim) * mix

    def load_from_flat_dict(self, tensors: dict[str, torch.Tensor], prefix: str) -> bool:
        k_norm = f"{prefix}.norm.weight"
        k_query = f"{prefix}.query"
        k_gate = f"{prefix}.gate"
        if k_norm in tensors and k_query in tensors and k_gate in tensors:
            if tensors[k_norm].numel() == self.hc_dim:
                with torch.no_grad():
                    self.norm.copy_(tensors[k_norm].float().view(self.hc_dim))
                    self.query.copy_(tensors[k_query].float().view(self.hc_dim))
                    self.gate.copy_(tensors[k_gate].float().view(self.hc_dim))
                return True
        return False

    def export_flat_dict(self, prefix: str) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.norm.weight": self.norm.detach().cpu().contiguous().to(torch.float32),
            f"{prefix}.query": self.query.detach().cpu().contiguous().to(torch.float32),
            f"{prefix}.gate": self.gate.detach().cpu().contiguous().to(torch.float32),
        }


class WorkspaceAndMixerGateDelta(nn.Module):
    """Optional `HCWorkspaceEntry` / `HCCrossPassMixer` + `coda` gate-delta fine-tuning module.

    Learns small zero-initialized residual deltas:
      - `g_state_pass_delta`: `[n_pass_slots, hc_dim]` folded into `workspace_entry.g_state_pass`
      - `g_mix_pass_delta`:   `[n_pass_slots, hc_dim]` folded into `workspace_entry.g_mix_pass`
      - `coda_gate_delta`:    `[hc_dim]` residual coda scaling delta (zero at init)
    """

    def __init__(self, hc_dim: int = HC_DIM, n_pass_slots: int = PASS_SLOTS) -> None:
        super().__init__()
        self.hc_dim = int(hc_dim)
        self.n_pass_slots = int(n_pass_slots)
        self.g_state_pass_delta = nn.Parameter(torch.zeros(self.n_pass_slots, self.hc_dim, dtype=torch.float32))
        self.g_mix_pass_delta = nn.Parameter(torch.zeros(self.n_pass_slots, self.hc_dim, dtype=torch.float32))
        self.coda_gate_delta = nn.Parameter(torch.zeros(self.hc_dim, dtype=torch.float32))

    def modulate_pass(
        self,
        anchor: torch.Tensor,
        prev_pass: torch.Tensor,
        cur_pass: torch.Tensor,
        pass_idx: int,
    ) -> torch.Tensor:
        """Apply bounded workspace-entry & cross-pass mixer gate deltas for pass `pass_idx`."""
        slot = min(max(0, int(pass_idx)), self.n_pass_slots - 1)
        d_state = self.g_state_pass_delta[slot].view(1, self.hc_dim)
        d_mix = self.g_mix_pass_delta[slot].view(1, self.hc_dim)
        return cur_pass + d_state * (prev_pass - anchor) + d_mix * (cur_pass - prev_pass)

    def modulate_coda(self, coda: torch.Tensor, last_pass: torch.Tensor) -> torch.Tensor:
        return coda + self.coda_gate_delta.view(1, self.hc_dim) * (coda - last_pass)


class MultiPointLoopAdapter(nn.Module):
    """Multi-point Coder-v3 adapter combining `pass_1`, `pass_2`, `final` AttnRes + optional gate deltas."""

    def __init__(
        self,
        hc: int = HC,
        hidden: int = HIDDEN,
        enable_gate_deltas: bool = False,
        n_pass_slots: int = PASS_SLOTS,
    ) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.pass_1 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
        self.pass_2 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
        self.final = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
        self.enable_gate_deltas = bool(enable_gate_deltas)
        self.gate_deltas = (
            WorkspaceAndMixerGateDelta(hc_dim=self.hc_dim, n_pass_slots=n_pass_slots)
            if self.enable_gate_deltas
            else None
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Forward through multi-point cross-pass AttnRes depth stages.

        Accepts either:
          - 4-state captures `[N, 4, hc_dim]` = `[anchor, pass0, pass1, coda]` (T=2 capture)
          - 5-state captures `[N, 5, hc_dim]` = `[anchor, pass0, pass1, pass2, coda]` (T=3 capture)
        At zero gate initialization across all stages, returns `states[:, -1, :]` identically.
        """
        n_states = states.shape[1]
        if n_states < 4:
            return self.final(states)

        anchor = states[:, 0, :].float()
        p0 = states[:, 1, :].float()
        p1_raw = states[:, 2, :].float()
        coda_raw = states[:, -1, :].float()

        # Pass 1 cross-depth refinement over [anchor, pass0, pass1]
        if self.gate_deltas is not None:
            p1_in = self.gate_deltas.modulate_pass(anchor, p0, p1_raw, pass_idx=0)
        else:
            p1_in = p1_raw
        p1_ref = self.pass_1(torch.stack([anchor, p0, p1_in], dim=1))

        if n_states >= 5:
            p2_raw = states[:, 3, :].float()
            if self.gate_deltas is not None:
                p2_in = self.gate_deltas.modulate_pass(anchor, p1_ref, p2_raw, pass_idx=1)
            else:
                p2_in = p2_raw
            p2_ref = self.pass_2(torch.stack([anchor, p0, p1_ref, p2_in], dim=1))
            if self.gate_deltas is not None:
                coda_in = self.gate_deltas.modulate_coda(coda_raw, p2_ref)
            else:
                coda_in = coda_raw
            final_stack = torch.stack([anchor, p0, p1_ref, p2_ref, coda_in], dim=1)
        else:
            # 4-state T=2 capture: pass_2 refines the coda-entry representation over [anchor, p0, p1_ref, coda]
            p2_ref = self.pass_2(torch.stack([anchor, p0, p1_ref, coda_raw], dim=1))
            if self.gate_deltas is not None:
                coda_in = self.gate_deltas.modulate_coda(p2_ref, p1_ref)
            else:
                coda_in = p2_ref
            final_stack = torch.stack([anchor, p0, p1_ref, coda_in], dim=1)

        return self.final(final_stack)

    def gate_l2_penalty(self) -> torch.Tensor:
        reg = (
            self.pass_1.gate.pow(2).mean()
            + self.pass_2.gate.pow(2).mean()
            + self.final.gate.pow(2).mean()
        )
        if self.gate_deltas is not None:
            reg = reg + 2.0 * (
                self.gate_deltas.g_state_pass_delta.pow(2).mean()
                + self.gate_deltas.g_mix_pass_delta.pow(2).mean()
                + self.gate_deltas.coda_gate_delta.pow(2).mean()
            )
        return reg

    @torch.no_grad()
    def clamp_gates(self, gate_clip: float = 0.30, gate_delta_clip: float = 0.15) -> None:
        self.pass_1.gate.clamp_(-gate_clip, gate_clip)
        self.pass_2.gate.clamp_(-gate_clip, gate_clip)
        self.final.gate.clamp_(-gate_clip, gate_clip)
        if self.gate_deltas is not None:
            self.gate_deltas.g_state_pass_delta.clamp_(-gate_delta_clip, gate_delta_clip)
            self.gate_deltas.g_mix_pass_delta.clamp_(-gate_delta_clip, gate_delta_clip)
            self.gate_deltas.coda_gate_delta.clamp_(-gate_delta_clip, gate_delta_clip)

    def gate_stats(self) -> dict[str, float]:
        out = {
            "pass1_gate_rms": float(self.pass_1.gate.pow(2).mean().sqrt().item()),
            "pass2_gate_rms": float(self.pass_2.gate.pow(2).mean().sqrt().item()),
            "final_gate_rms": float(self.final.gate.pow(2).mean().sqrt().item()),
            "final_gate_max": float(self.final.gate.abs().max().item()),
        }
        if self.gate_deltas is not None:
            out["g_state_pass_delta_rms"] = float(
                self.gate_deltas.g_state_pass_delta.pow(2).mean().sqrt().item()
            )
            out["g_mix_pass_delta_rms"] = float(
                self.gate_deltas.g_mix_pass_delta.pow(2).mean().sqrt().item()
            )
            out["coda_gate_delta_rms"] = float(
                self.gate_deltas.coda_gate_delta.pow(2).mean().sqrt().item()
            )
        return out

    def warm_start_from_dict(self, tensors: dict[str, torch.Tensor]) -> dict[str, bool]:
        return {
            "pass_1": self.pass_1.load_from_flat_dict(tensors, "attnres_depth.pass_1"),
            "pass_2": self.pass_2.load_from_flat_dict(tensors, "attnres_depth.pass_2"),
            "final": self.final.load_from_flat_dict(tensors, "attnres_depth.final"),
        }


class HaltingGate3Gear(nn.Module):
    """Calibrated 3-gear ordinal router compatible with CERE `halting_probe_kernel`.

    Retains exact CERE tensor shapes:
      - `halting_gate.w1`: `[128, hidden]`
      - `halting_gate.b1`: `[128]`
      - `halting_gate.w2`: `[128]`
      - `halting_gate.b2`: `[1]`
    Outputs a calibrated scalar loop-value score `s` plus monotonic ordinal thresholds
    `tau_12 < tau_23` predicting:
      - Gear 1 (class 0): `s < tau_12`  -> Direct / T=1
      - Gear 2 (class 1): `tau_12 <= s < tau_23` -> Standard Think / T=2
      - Gear 3 (class 2): `s >= tau_23` -> Hard Escalation / T=3 + LoopCD
    """

    def __init__(self, hc: int = HC, hidden: int = HIDDEN, mlp_hidden: int = 128) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.mlp_hidden = int(mlp_hidden)
        self.w1 = nn.Parameter(
            torch.randn(self.mlp_hidden, self.hidden, dtype=torch.float32) * (1.0 / math.sqrt(self.hidden))
        )
        self.b1 = nn.Parameter(torch.zeros(self.mlp_hidden, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.zeros(self.mlp_hidden, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        # Ordinal cutpoints: tau_12 and positive gap log_gap so tau_23 = tau_12 + softplus(log_gap)
        self.tau_12 = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.log_gap = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def score(self, hyper: torch.Tensor) -> torch.Tensor:
        x_mean = hyper.float().view(-1, self.hc, self.hidden).mean(dim=1)
        h = F.silu(F.linear(x_mean, self.w1, self.b1))
        return F.linear(h, self.w2.unsqueeze(0), self.b2).squeeze(-1)

    def thresholds(self) -> tuple[torch.Tensor, torch.Tensor]:
        t12 = self.tau_12
        t23 = t12 + F.softplus(self.log_gap) + 0.1
        return t12, t23

    def ordinal_logits(self, hyper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logit_ge_gear2, logit_ge_gear3)` for cumulative-link ordinal BCE."""
        s = self.score(hyper)
        t12, t23 = self.thresholds()
        return s - t12, s - t23

    def predict_gear(self, hyper: torch.Tensor) -> torch.Tensor:
        """Predict integer gear in `{1, 2, 3}`."""
        s = self.score(hyper)
        t12, t23 = self.thresholds()
        ge2 = (s >= t12).long()
        ge3 = (s >= t23).long()
        return 1 + ge2 + ge3

    def warm_start_from_dict(self, tensors: dict[str, torch.Tensor]) -> bool:
        keys = ("halting_gate.w1", "halting_gate.b1", "halting_gate.w2", "halting_gate.b2")
        if all(k in tensors for k in keys) and tensors["halting_gate.w1"].shape == self.w1.shape:
            with torch.no_grad():
                self.w1.copy_(tensors["halting_gate.w1"].float())
                self.b1.copy_(tensors["halting_gate.b1"].float())
                self.w2.copy_(tensors["halting_gate.w2"].float())
                self.b2.copy_(tensors["halting_gate.b2"].float())
            return True
        return False

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        return {
            "halting_gate.w1": self.w1.detach().cpu().contiguous().to(torch.float32),
            "halting_gate.b1": self.b1.detach().cpu().contiguous().to(torch.float32),
            "halting_gate.w2": self.w2.detach().cpu().contiguous().to(torch.float32),
            "halting_gate.b2": self.b2.detach().cpu().contiguous().to(torch.float32),
        }


def resolve_base_checkpoint(
    base_ckpt: Path | None = None,
    base_meta: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve warm-start checkpoint (preferring Coder-v2, falling back to v1 `ckpt_final`)."""
    if base_ckpt is not None:
        meta = base_meta or base_ckpt.with_suffix(".json")
        return base_ckpt, meta
    if V2_CKPT_PATH.is_file():
        return V2_CKPT_PATH, V2_META_PATH
    return V1_CKPT_PATH, V1_META_PATH


def merge_and_export_v3_checkpoint(
    *,
    base_tensors: dict[str, torch.Tensor],
    base_meta: dict[str, Any],
    adapter: MultiPointLoopAdapter,
    hgate: HaltingGate3Gear,
    out_dir: Path,
    metrics: dict[str, Any],
    ckpt_name: str = "ckpt_coder_v3.safetensors",
) -> tuple[Path, Path]:
    """Merge trained Coder-v3 tensors onto base loop adapter and export safetensors + JSON."""
    merged = {k: v.detach().cpu().contiguous() for k, v in base_tensors.items()}
    merged.update(adapter.pass_1.export_flat_dict("attnres_depth.pass_1"))
    merged.update(adapter.pass_2.export_flat_dict("attnres_depth.pass_2"))
    merged.update(adapter.final.export_flat_dict("attnres_depth.final"))
    merged.update(hgate.export_flat_dict())

    gate_delta_folded = False
    if adapter.gate_deltas is not None:
        gd_s = adapter.gate_deltas.g_state_pass_delta.detach().cpu().to(torch.float32)
        gd_m = adapter.gate_deltas.g_mix_pass_delta.detach().cpu().to(torch.float32)
        if "workspace_entry.g_state_pass" in merged and merged["workspace_entry.g_state_pass"].shape == gd_s.shape:
            merged["workspace_entry.g_state_pass"] = (
                merged["workspace_entry.g_state_pass"].float() + gd_s
            ).contiguous().to(torch.float32)
            gate_delta_folded = True
        else:
            merged["workspace_entry.g_state_pass_delta"] = gd_s.contiguous()
        if "workspace_entry.g_mix_pass" in merged and merged["workspace_entry.g_mix_pass"].shape == gd_m.shape:
            merged["workspace_entry.g_mix_pass"] = (
                merged["workspace_entry.g_mix_pass"].float() + gd_m
            ).contiguous().to(torch.float32)
            gate_delta_folded = True
        else:
            merged["workspace_entry.g_mix_pass_delta"] = gd_m.contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / ckpt_name
    tmp_st = out_dir / f".{ckpt_name}.tmp"
    save_file(merged, str(tmp_st))
    tmp_st.replace(out_st)

    t12, t23 = hgate.thresholds()
    meta = dict(base_meta)
    meta["coder_v3"] = {
        **metrics,
        "gate_delta_folded": gate_delta_folded,
        "halting_gate_3gear": {
            "tau_gear1_to_2": round(float(t12.item()), 5),
            "tau_gear2_to_3": round(float(t23.item()), 5),
            "val_acc_3gear": metrics.get("halting_3gear_val_acc"),
            "gear_dist_val": metrics.get("halting_3gear_val_dist"),
        },
    }
    out_json = out_st.with_suffix(".json")
    tmp_json = out_dir / f".{out_json.name}.tmp"
    tmp_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_json.replace(out_json)
    return out_st, out_json


def train_v3_from_activations(
    *,
    head: FrozenFinalHead,
    t2_recs: list[dict[str, Any]],
    t1_recs: list[dict[str, Any]],
    base_tensors: dict[str, torch.Tensor],
    base_meta: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    epochs: int = 8,
    halt_epochs: int = 40,
    lr: float = 3e-3,
    dpo_beta: float = 0.25,
    sft_weight: float = 0.25,
    direct_kl_weight: float = 0.50,
    gate_l2: float = 0.05,
    gate_clip: float = 0.30,
    gate_delta_clip: float = 0.15,
    enable_gate_deltas: bool = False,
    seed: int = 42,
    ckpt_name: str = "ckpt_coder_v3.safetensors",
) -> dict[str, Any]:
    """Core Coder-v3 training loop (pure PyTorch; works identically on CPU or CUDA)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    dapo_pairs = [r for r in t2_recs if r.get("kind") == "dapo_pair"]
    direct_recs = [r for r in t2_recs if r.get("kind") == "direct_sft"]
    t1_by_id = {r["pair_id"]: r["chosen"] for r in t1_recs if "pair_id" in r and "chosen" in r}

    if not dapo_pairs:
        raise ValueError("No dapo_pair records supplied to train_v3_from_activations")

    # ---- Step 1: Precompute reference log-probs & exact T=1 vs T=2 oracle deltas ----
    with torch.no_grad():
        for p in dapo_pairs:
            for side in ("chosen", "rejected"):
                item = p[side]
                coda = item["resp_acts"][:, -1, :].to(device)
                tgt = item["targets"].to(device)
                lp = head.token_logprobs(coda, tgt)
                item["ref_logp_sum"] = float(lp.sum().item())
                item["ref_nll_mean"] = float(-lp.mean().item())

        halt_X: list[torch.Tensor] = []
        halt_delta: list[float] = []
        halt_gear_label: list[int] = []  # 0=Gear1, 1=Gear2, 2=Gear3

        all_for_halt = [(p["pair_id"], p["chosen"], 0, p) for p in dapo_pairs] + [
            (d["pair_id"], d["chosen"], 1, d) for d in direct_recs
        ]
        for pid, item_t2, is_dir, rec in all_for_halt:
            if pid not in t1_by_id:
                continue
            item_t1 = t1_by_id[pid]
            n_min = min(item_t2["targets"].shape[0], item_t1["targets"].shape[0])
            if n_min < 2:
                continue
            coda2 = item_t2["resp_acts"][:n_min, -1, :].to(device)
            coda1 = item_t1["resp_acts"][:n_min, -1, :].to(device)
            tgt = item_t2["targets"][:n_min].to(device)
            nll2 = float((-head.token_logprobs(coda2, tgt)).mean().item())
            nll1 = float((-head.token_logprobs(coda1, tgt)).mean().item())
            delta = nll1 - nll2  # >0 means T=2 beat T=1
            halt_X.append(item_t2["prompt_end_act"][1].float())
            halt_delta.append(delta)
            # Explicit gear label if present, otherwise derive 3-gear label from direct/oracle delta
            explicit_gear = rec.get("gear_label")
            if explicit_gear in (1, 2, 3):
                halt_gear_label.append(int(explicit_gear) - 1)
            elif is_dir:
                halt_gear_label.append(0)  # Gear 1 (Direct)
            elif delta >= 0.08 or bool(rec.get("hard_escalation")):
                halt_gear_label.append(2)  # Gear 3 (Hard T=3 + LoopCD)
            elif delta <= 0.005:
                halt_gear_label.append(0)  # Gear 1
            else:
                halt_gear_label.append(1)  # Gear 2

    # ---- Step 2: Train Multi-Point Cross-Pass Adapter (pass_1, pass_2, final + optional gate deltas) ----
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(dapo_pairs))
    n_val = max(1, min(len(dapo_pairs) // 2, max(2, int(len(dapo_pairs) * 0.15))))
    val_pairs = [dapo_pairs[i] for i in perm[:n_val]]
    trn_pairs = [dapo_pairs[i] for i in perm[n_val:]] or val_pairs

    adapter = MultiPointLoopAdapter(
        hc=head.hc,
        hidden=head.hidden,
        enable_gate_deltas=enable_gate_deltas,
    ).to(device)
    warm_flags = adapter.warm_start_from_dict(base_tensors)

    @torch.no_grad()
    def eval_pairs(pairs: list[dict[str, Any]]) -> dict[str, float]:
        wins = 0
        margins = []
        nlls = []
        for p in pairs:
            c, r = p["chosen"], p["rejected"]
            hc_out = adapter(c["resp_acts"].to(device))
            hr_out = adapter(r["resp_acts"].to(device))
            lpc = head.token_logprobs(hc_out, c["targets"].to(device))
            lpr = head.token_logprobs(hr_out, r["targets"].to(device))
            mc = float(lpc.mean().item())
            mr = float(lpr.mean().item())
            if mc > mr:
                wins += 1
            margins.append(mc - mr)
            nlls.append(-mc)
        direct_kl_val = 0.0
        if direct_recs:
            kls = []
            for d in direct_recs[:16]:
                item = d["chosen"]
                acts = item["resp_acts"].to(device)
                h_ref = acts[:, -1, :]
                h_cur = adapter(acts)
                kls.append(float(head.kl_divergence(h_ref, h_cur).item()))
            direct_kl_val = float(np.mean(kls))
        return {
            "pref_acc": wins / max(1, len(pairs)),
            "mean_margin": float(np.mean(margins)),
            "chosen_nll": float(np.mean(nlls)),
            "direct_kl": direct_kl_val,
            **adapter.gate_stats(),
        }

    base_val = eval_pairs(val_pairs)
    gate_params = [adapter.pass_1.gate, adapter.pass_2.gate, adapter.final.gate]
    other_params = [
        adapter.pass_1.query,
        adapter.pass_1.norm,
        adapter.pass_2.query,
        adapter.pass_2.norm,
        adapter.final.query,
        adapter.final.norm,
    ]
    param_groups: list[dict[str, Any]] = [
        {"params": gate_params, "lr": lr, "weight_decay": 0.0},
        {"params": other_params, "lr": lr * 1.5, "weight_decay": 1e-4},
    ]
    if adapter.gate_deltas is not None:
        param_groups.append(
            {"params": list(adapter.gate_deltas.parameters()), "lr": lr * 0.5, "weight_decay": 0.0}
        )
    opt = torch.optim.AdamW(param_groups)
    accum = min(4, max(1, len(trn_pairs)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * max(1, (len(trn_pairs) + accum - 1) // accum))
    )

    best_score = base_val["mean_margin"] - 0.15 * base_val["chosen_nll"] - 0.5 * base_val["direct_kl"]
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    best_val = dict(base_val)

    for ep in range(1, epochs + 1):
        adapter.train()
        order = rng.permutation(len(trn_pairs))
        opt.zero_grad()
        for step_idx, idx in enumerate(order):
            p = trn_pairs[idx]
            c, r = p["chosen"], p["rejected"]
            rw = float(p.get("reward_weight", 1.0))
            rw = max(0.25, min(2.0, rw))

            hc_out = adapter(c["resp_acts"].to(device))
            hr_out = adapter(r["resp_acts"].to(device))
            lpc = head.token_logprobs(hc_out, c["targets"].to(device))
            lpr = head.token_logprobs(hr_out, r["targets"].to(device))

            # Reward-weighted GRPO/DAPO length-normalized preference loss
            delta_c = lpc.mean() - (-c["ref_nll_mean"])
            delta_r = lpr.mean() - (-r["ref_nll_mean"])
            loss_dpo = rw * (-F.logsigmoid(dpo_beta * 25.0 * (delta_c - delta_r)))
            loss_sft = -lpc.mean()
            loss_reg = gate_l2 * adapter.gate_l2_penalty()

            # Direct-Identity KL anchor on paired direct turn (zero Direct regression!)
            loss_direct_kl = torch.tensor(0.0, device=device)
            if direct_recs and direct_kl_weight > 0.0:
                d_rec = direct_recs[int(rng.randint(0, len(direct_recs)))]
                d_acts = d_rec["chosen"]["resp_acts"].to(device)
                loss_direct_kl = head.kl_divergence(d_acts[:, -1, :], adapter(d_acts))

            loss = (loss_dpo + sft_weight * loss_sft + direct_kl_weight * loss_direct_kl + loss_reg) / accum
            loss.backward()

            if (step_idx + 1) % accum == 0 or (step_idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
                sched.step()
                adapter.clamp_gates(gate_clip=gate_clip, gate_delta_clip=gate_delta_clip)
                opt.zero_grad()

        adapter.eval()
        vm = eval_pairs(val_pairs)
        score = vm["mean_margin"] - 0.15 * vm["chosen_nll"] - 0.5 * vm["direct_kl"]
        if score > best_score and vm["chosen_nll"] <= base_val["chosen_nll"] + 0.08:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_val = dict(vm)

    adapter.load_state_dict(best_state)
    final_trn = eval_pairs(trn_pairs)

    # ---- Step 3: Train Calibrated 3-Gear Ordinal HaltingGate ----
    hgate = HaltingGate3Gear(hc=head.hc, hidden=head.hidden, mlp_hidden=128).to(device)
    hgate_warm = hgate.warm_start_from_dict(base_tensors)
    best_h_acc = 0.0
    gear_dist_val: dict[str, int] = {"gear_1": 0, "gear_2": 0, "gear_3": 0}

    if len(halt_X) >= 3:
        X_all = torch.stack(halt_X, dim=0)
        y_gear = torch.tensor(halt_gear_label, dtype=torch.long)  # 0, 1, 2
        h_perm = rng.permutation(len(X_all))
        h_val = max(1, min(len(X_all) // 2, max(2, int(len(X_all) * 0.2))))
        Xh_val, yh_val = X_all[h_perm[:h_val]].to(device), y_gear[h_perm[:h_val]].to(device)
        Xh_trn, yh_trn = X_all[h_perm[h_val:]].to(device), y_gear[h_perm[h_val:]].to(device)
        if len(Xh_trn) == 0:
            Xh_trn, yh_trn = Xh_val, yh_val

        hopt = torch.optim.AdamW(hgate.parameters(), lr=1e-3, weight_decay=2e-2)
        best_h_state = {k: v.detach().cpu().clone() for k, v in hgate.state_dict().items()}

        for _ in range(1, halt_epochs + 1):
            hgate.train()
            idx_p = torch.randperm(len(Xh_trn), device=device)
            for s in range(0, len(Xh_trn), 32):
                b = idx_p[s : s + 32]
                l_ge2, l_ge3 = hgate.ordinal_logits(Xh_trn[b])
                t_ge2 = (yh_trn[b] >= 1).float()
                t_ge3 = (yh_trn[b] >= 2).float()
                loss_h = F.binary_cross_entropy_with_logits(l_ge2, t_ge2) + F.binary_cross_entropy_with_logits(
                    l_ge3, t_ge3
                )
                hopt.zero_grad()
                loss_h.backward()
                hopt.step()
            hgate.eval()
            with torch.no_grad():
                preds = hgate.predict_gear(Xh_val) - 1
                acc = float((preds == yh_val).float().mean().item())
                if acc >= best_h_acc:
                    best_h_acc = acc
                    best_h_state = {k: v.detach().cpu().clone() for k, v in hgate.state_dict().items()}

        hgate.load_state_dict(best_h_state)
        with torch.no_grad():
            vp = hgate.predict_gear(Xh_val).cpu().tolist()
            gear_dist_val = {
                "gear_1": sum(1 for g in vp if g == 1),
                "gear_2": sum(1 for g in vp if g == 2),
                "gear_3": sum(1 for g in vp if g == 3),
            }

    metrics = {
        "n_dapo_pairs": len(dapo_pairs),
        "n_direct_sft": len(direct_recs),
        "n_oracle_seqs": len(halt_X),
        "warm_start_attnres": warm_flags,
        "warm_start_halting": hgate_warm,
        "enable_gate_deltas": enable_gate_deltas,
        "direct_kl_weight": direct_kl_weight,
        "base_val": base_val,
        "best_val": best_val,
        "final_trn": final_trn,
        "halting_3gear_val_acc": round(best_h_acc, 4),
        "halting_3gear_val_dist": gear_dist_val,
        "train_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_st, out_json = merge_and_export_v3_checkpoint(
        base_tensors=base_tensors,
        base_meta=base_meta,
        adapter=adapter,
        hgate=hgate,
        out_dir=out_dir,
        metrics=metrics,
        ckpt_name=ckpt_name,
    )
    return {
        "out_safetensors": str(out_st),
        "out_json": str(out_json),
        "metrics": metrics,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Looped-Qwen3.8-Flash-Next-Coder-v3 multi-point adapter")
    ap.add_argument("--t2-acts", type=Path, required=True)
    ap.add_argument("--t1-acts", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, default=None, help="Warm-start ckpt (default: v2 else v1)")
    ap.add_argument("--base-meta", type=Path, default=None)
    ap.add_argument("--base-model-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", default="auto", help="cpu | cuda:0 | auto")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--halt-epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dpo-beta", type=float, default=0.25)
    ap.add_argument("--sft-weight", type=float, default=0.25)
    ap.add_argument("--direct-kl-weight", type=float, default=0.50)
    ap.add_argument("--gate-l2", type=float, default=0.05)
    ap.add_argument("--gate-clip", type=float, default=0.30)
    ap.add_argument("--gate-delta-clip", type=float, default=0.15)
    ap.add_argument("--enable-gate-deltas", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    base_ckpt, base_meta_path = resolve_base_checkpoint(args.base_ckpt, args.base_meta)
    base_tensors = load_file(str(base_ckpt))
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8")) if base_meta_path.is_file() else {}

    head = FrozenFinalHead.from_model_dir(args.base_model_dir, dev).eval()
    for p in head.parameters():
        p.requires_grad_(False)

    t2_recs: list[dict[str, Any]] = torch.load(args.t2_acts, map_location="cpu", weights_only=False)
    t1_recs: list[dict[str, Any]] = torch.load(args.t1_acts, map_location="cpu", weights_only=False)

    res = train_v3_from_activations(
        head=head,
        t2_recs=t2_recs,
        t1_recs=t1_recs,
        base_tensors=base_tensors,
        base_meta=base_meta,
        out_dir=args.out_dir,
        device=dev,
        epochs=args.epochs,
        halt_epochs=args.halt_epochs,
        lr=args.lr,
        dpo_beta=args.dpo_beta,
        sft_weight=args.sft_weight,
        direct_kl_weight=args.direct_kl_weight,
        gate_l2=args.gate_l2,
        gate_clip=args.gate_clip,
        gate_delta_clip=args.gate_delta_clip,
        enable_gate_deltas=args.enable_gate_deltas,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
