#!/usr/bin/env python3
"""SensoryBench — 8-Modality Multi-Sensory Perception Shootout (33 algorithms).

Benchmarks 4 biological senses + 4 superhuman senses on deterministic synthetic
sensor streams with realistic physical confounders (silence, MOX drift/humidity,
micro-slip, 40-500ms micro-expressions + vocal ambiguity, gyro bias drift,
ambient thermal shifts + dead pixels, static RF wall clutter, system drift):

  Biological senses:
    1. hearing                  (5 algorithms)
    2. smell_enose              (4 algorithms)
    3. touch_haptics            (4 algorithms)
    4. facial_vocal_biomarkers  (4 algorithms — calibrated uncertainty + abstention)
  Superhuman senses:
    5. proprioception_imu       (4 algorithms)
    6. thermal_ir               (4 algorithms)
    7. rf_mmwave_radar          (4 algorithms)
    8. interoception_system     (4 algorithms)

Safety invariants:
  * assert_primary_device() allows only 'cpu', 'cuda', or 'cuda:0'.
  * atomic_write_text() refuses symlinks and any *_baseline.json filename.
  * Deterministic local torch.Generator datasets — zero external downloads.
  * Explicit BIOMARKER_DISCLAIMER emitted in every JSON & Markdown report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.forge.sensory_bench/1"
FEATURE_DIM = 48
NUM_CLASSES = 4
ABSTAIN_CONF_THRESHOLD = 0.60

BIOMARKER_DISCLAIMER = (
    "NON_DIAGNOSTIC_SCREENING_ONLY: Calibrated uncertainty/abstention triage only; "
    "never standalone clinical diagnosis."
)


# ── Safety guards ─────────────────────────────────────────────────────────────
def assert_primary_device(device: str) -> torch.device:
    """Allow only 'cpu', 'cuda', or 'cuda:0'. Raise ValueError otherwise."""
    dev = str(device).strip().lower()
    if dev == "cpu":
        return torch.device("cpu")
    if dev in ("cuda", "cuda:0"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda:0")
    raise ValueError(
        f"Refusing device '{device}': only 'cpu', 'cuda', or 'cuda:0' allowed"
    )


def resolve_device(device_arg: str) -> torch.device:
    if str(device_arg).strip().lower() == "auto":
        return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    return assert_primary_device(device_arg)


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via tempfile + os.replace.

    Refuses symlinks and any filename ending with '_baseline.json'.
    """
    path = Path(path)
    if path.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing to write baseline file: {path.name!r}")
    if path.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {path!r}")
    path = Path(os.path.abspath(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(text.encode("utf-8"))
        os.replace(tmp_path, str(path))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ── Shared Householder Orthogonal Mixer & Common Interface ────────────────────
def householder_reflect(z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact O(d) Householder reflection: H(v)z = z - 2 (<z,v> / ||v||^2) v."""
    denom = (v * v).sum() + 1e-8
    dot = (z * v).sum(dim=-1, keepdim=True)
    return z - (2.0 * dot / denom) * v


def two_reflection_ortho(
    z: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor
) -> torch.Tensor:
    return householder_reflect(householder_reflect(z, v1), v2)


class HouseholderResidualBlock(nn.Module):
    """2-reflection Householder orthogonal mixer + Mish + damped residual (0.72)."""

    def __init__(self, d: int, resid_damp: float = 0.72):
        super().__init__()
        self.v1 = nn.Parameter(torch.randn(d) * 0.2)
        self.v2 = nn.Parameter(torch.randn(d) * 0.2)
        self.norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.Mish(), nn.Linear(2 * d, d))
        self.resid_damp = resid_damp

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        mixed = two_reflection_ortho(self.norm(z), self.v1, self.v2)
        return z + self.resid_damp * self.ffn(mixed)


class SensoryEncoder(nn.Module):
    """Base interface for all 33 competing sensory encoders.

    encode(x) -> (features [B, D=48], active_compute_ratio in (0, 1])
    """

    name: str = "base"
    modality: str = "base"
    family: str = "base"
    use_temp_calibration: bool = False

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__()
        self.d_model = d_model

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        raise NotImplementedError


class _SurrogateSpike(torch.autograd.Function):
    """Fast-sigmoid surrogate gradient for Leaky Integrate-and-Fire SNN spikes."""

    @staticmethod
    def forward(ctx: Any, mem_diff: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(mem_diff)
        return (mem_diff > 0.0).to(mem_diff.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        (mem_diff,) = ctx.saved_tensors
        denom = (1.0 + 4.0 * mem_diff.abs()).pow(2)
        return grad_output / denom


# ═══════════════════════════════════════════════════════════════════════════════
# 1. HEARING — [B, 128] waveform (silence, harmonic, transient, speech_formant)
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_hearing_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, 128)
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    for i in range(n):
        c = i % NUM_CLASSES
        if c == 0:  # near-silence background floor
            x = torch.randn(128, generator=g) * 0.008
        elif c == 1:  # harmonic chord with random fundamental & phase
            f0 = 4.0 + float(torch.rand(1, generator=g).item()) * 4.0
            ph = float(torch.rand(1, generator=g).item()) * 2.0 * math.pi
            x = (
                0.60 * torch.sin(2.0 * math.pi * f0 * t + ph)
                + 0.35 * torch.sin(2.0 * math.pi * 2.0 * f0 * t + 0.5 * ph)
                + 0.20 * torch.sin(2.0 * math.pi * 3.0 * f0 * t)
                + torch.randn(128, generator=g) * 0.06
            )
        elif c == 2:  # sharp impulsive transient (click / snap)
            x = torch.randn(128, generator=g) * 0.04
            onset = int(torch.randint(16, 108, (1,), generator=g).item())
            sign = 1.0 if float(torch.rand(1, generator=g).item()) > 0.5 else -1.0
            decay = torch.exp(-torch.arange(10, dtype=torch.float32) * 0.45)
            x[onset : onset + 10] = x[onset : onset + 10] + sign * 1.4 * decay
        else:  # modulated speech-like formant chirp
            f1 = 6.0 + float(torch.rand(1, generator=g).item()) * 3.0
            f2 = 16.0 + float(torch.rand(1, generator=g).item()) * 6.0
            env = torch.exp(-((t - 0.52) ** 2) / 0.08)
            x = env * (
                0.55 * torch.sin(2.0 * math.pi * (f1 * t + 2.0 * t * t))
                + 0.40 * torch.sin(2.0 * math.pi * f2 * t)
            ) + torch.randn(128, generator=g) * 0.05
        xs.append(x)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


class LogMel2DCNN(SensoryEncoder):
    name = "logmel_2d_cnn"
    modality = "hearing"
    family = "spectrogram_cnn"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(24, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Frame into 8 overlapping 16-sample windows -> log-magnitude spectrum [B, 1, 8, 9]
        frames = x.unfold(1, 16, 16)  # [B, 8, 16]
        spec = torch.log1p(torch.fft.rfft(frames, dim=-1).abs())  # [B, 8, 9]
        h = self.conv(spec.unsqueeze(1)).flatten(1)
        return self.proj(h), 1.0


class CochlearGammatone(SensoryEncoder):
    name = "cochlear_gammatone"
    modality = "hearing"
    family = "biophysical_cochlea"

    def __init__(self, d_model: int = FEATURE_DIM, n_bands: int = 16, klen: int = 25):
        super().__init__(d_model)
        # ERB-spaced quadrature gammatone impulse responses (cos + sin for envelope + phase)
        t = torch.linspace(0.0, 1.0, klen)
        freqs = torch.logspace(math.log10(2.0), math.log10(28.0), n_bands)
        env = (t.unsqueeze(0) ** 1.5) * torch.exp(-5.0 * t.unsqueeze(0))
        cos_k = env * torch.cos(2.0 * math.pi * freqs.unsqueeze(1) * t.unsqueeze(0))
        sin_k = env * torch.sin(2.0 * math.pi * freqs.unsqueeze(1) * t.unsqueeze(0))
        cos_k = cos_k / (cos_k.norm(dim=-1, keepdim=True) + 1e-6)
        sin_k = sin_k / (sin_k.norm(dim=-1, keepdim=True) + 1e-6)
        self.register_buffer("cos_bank", cos_k.unsqueeze(1))
        self.register_buffer("sin_bank", sin_k.unsqueeze(1))
        self.mix = nn.Sequential(
            nn.Linear(n_bands * 3, 64), nn.Mish(), nn.Linear(64, d_model)
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        sig = x.unsqueeze(1)  # [B, 1, 128]
        pad = self.cos_bank.shape[-1] // 2
        re = F.conv1d(sig, self.cos_bank, padding=pad)
        im = F.conv1d(sig, self.sin_bank, padding=pad)
        amp = torch.sqrt(re * re + im * im + 1e-6)
        feats = torch.cat([amp.mean(dim=-1), amp.amax(dim=-1), re.std(dim=-1)], dim=1)
        return self.mix(feats), 0.85


class RawSincMultiscale(SensoryEncoder):
    name = "raw_sinc_multiscale"
    modality = "hearing"
    family = "raw_waveform_sinc"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.b5 = nn.Conv1d(1, 12, kernel_size=5, padding=2)
        self.b11 = nn.Conv1d(1, 12, kernel_size=11, padding=5)
        self.b23 = nn.Conv1d(1, 12, kernel_size=23, padding=11)
        self.head = nn.Sequential(
            nn.Linear(36 * 2, 64), nn.Mish(), nn.Linear(64, d_model)
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        sig = x.unsqueeze(1)
        h = torch.cat(
            [F.mish(self.b5(sig)), F.mish(self.b11(sig)), F.mish(self.b23(sig))], dim=1
        )
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(pooled), 0.90


class EventOnsetSparseAudio(SensoryEncoder):
    name = "event_onset_sparse_audio"
    modality = "hearing"
    family = "event_sparse_vad"

    def __init__(self, d_model: int = FEATURE_DIM, threshold: float = 0.08):
        super().__init__(d_model)
        self.threshold = threshold
        self.frame_enc = nn.Conv1d(1, 24, kernel_size=8, stride=8)  # 16 frames
        self.temporal = nn.Conv1d(24, 24, kernel_size=3, padding=1)
        self.stat_proj = nn.Linear(4, 24)
        self.head = nn.Linear(48, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        B = x.shape[0]
        frames = x.view(B, 16, 8)  # 16 non-overlapping frames
        frame_rms = torch.sqrt((frames * frames).mean(dim=-1) + 1e-8)  # [B, 16]
        active = (frame_rms > self.threshold).float()  # [B, 16]
        active_ratio = float(active.mean().item())
        # Enforce strictly positive compute ratio in (0, 1] (anchor overhead = 0.0625)
        effective_ratio = max(0.0625, min(1.0, active_ratio))

        stats = torch.stack(
            [
                frame_rms.mean(dim=1),
                frame_rms.amax(dim=1),
                active.mean(dim=1),
                (frame_rms[:, 1:] - frame_rms[:, :-1]).abs().amax(dim=1),
            ],
            dim=1,
        )
        stat_emb = F.mish(self.stat_proj(stats))

        if active.sum() == 0:
            # Pure silence fast-path: skip convolutional encoder completely!
            zeros_feat = torch.zeros(B, 24, device=x.device, dtype=x.dtype)
            return self.head(torch.cat([zeros_feat, stat_emb], dim=1)), effective_ratio

        masked_x = x * active.repeat_interleave(8, dim=1)
        h = F.mish(self.frame_enc(masked_x.unsqueeze(1))) * active.unsqueeze(1)
        h = F.mish(self.temporal(h)) * active.unsqueeze(1)
        denom = active.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = h.sum(dim=-1) / denom
        return self.head(torch.cat([pooled, stat_emb], dim=1)), effective_ratio


class HouseholderDilatedConformer(SensoryEncoder):
    name = "householder_dilated_conformer"
    modality = "hearing"
    family = "householder_orthogonal"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.stem = nn.Conv1d(1, 32, kernel_size=7, stride=4, padding=3)  # [B, 32, 32]
        self.dil1 = nn.Conv1d(32, 32, kernel_size=3, dilation=2, padding=2)
        self.dil2 = nn.Conv1d(32, 32, kernel_size=3, dilation=4, padding=4)
        self.hh = HouseholderResidualBlock(32)
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        h = F.mish(self.stem(x.unsqueeze(1)))
        h = h + 0.72 * F.mish(self.dil1(h))
        h = h + 0.72 * F.mish(self.dil2(h))
        h = self.hh(h.transpose(1, 2)).transpose(1, 2)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(pooled), 0.75


# ═══════════════════════════════════════════════════════════════════════════════
# 2. SMELL / e-NOSE — [B, 24, 6] BME688/MOX multi-temp + humidity & drift
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_smell_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, 24)
    heater = torch.sin(2.0 * math.pi * 2.0 * t)  # 2 heater sweep cycles
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    # VOC chemical signatures across 4 MOX channels (ratio over baseline)
    voc_profiles = [
        (0.05, 0.05, 0.04, 0.05),   # fresh air
        (0.65, 0.25, -0.15, 0.45),  # food spoilage (amines/sulfides)
        (-0.30, 0.75, 0.55, 0.15),  # smoke / ethanol
        (0.20, -0.25, 0.70, 0.60),  # acetone / chemical leak
    ]
    for i in range(n):
        c = i % NUM_CLASSES
        # Large random sensor baseline offset + humidity & slow aging drift confounders!
        base_r = 2.0 + torch.rand(4, generator=g) * 6.0  # [2..8] huge baseline shift
        hum = 0.2 + float(torch.rand(1, generator=g).item()) * 0.7
        drift_slope = float(torch.randn(1, generator=g).item()) * 0.35
        x = torch.zeros(24, 6)
        prof = voc_profiles[c]
        for ch in range(4):
            # Resistance trajectory: baseline * (1 + voc_response * temp_mod) + hum/drift
            response = prof[ch] * (0.6 + 0.4 * heater) * (1.0 - torch.exp(-4.0 * t))
            x[:, ch] = (
                base_r[ch] * (1.0 + response)
                + 0.4 * hum
                + drift_slope * t
                + torch.randn(24, generator=g) * 0.05
            )
        x[:, 4] = heater
        x[:, 5] = hum + torch.randn(24, generator=g) * 0.02
        xs.append(x)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


class RawMoxMLP(SensoryEncoder):
    name = "raw_mox_mlp"
    modality = "smell_enose"
    family = "raw_mlp"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(24 * 6, 64), nn.GELU(), nn.Linear(64, d_model)
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        return self.net(x), 1.0


class TempModulatedCNN(SensoryEncoder):
    name = "temp_modulated_cnn"
    modality = "smell_enose"
    family = "temp_conv"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.Mish(),
        )
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.90


class DriftNormHouseholderGRU(SensoryEncoder):
    name = "drift_norm_householder_gru"
    modality = "smell_enose"
    family = "householder_orthogonal"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.gru = nn.GRU(10, 32, batch_first=True)
        self.hh = HouseholderResidualBlock(32)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Per-sample t=0 baseline ratio normalization removes MOX aging/offset drift
        mox = x[:, :, :4]
        base = mox[:, :1, :].clamp_min(0.25)
        rel_ratio = (mox - base) / base
        inp = torch.cat([rel_ratio, x[:, :, 4:], mox - mox.mean(dim=1, keepdim=True)], dim=-1)
        out, _ = self.gru(inp)
        h = self.hh(out[:, -1, :])
        return self.head(h), 0.80


class BaselineRatioODE(SensoryEncoder):
    name = "baseline_ratio_ode"
    modality = "smell_enose"
    family = "neural_ode"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.in_proj = nn.Linear(6, 32)
        self.f_ode = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 32))
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        mox = x[:, :, :4]
        log_ratio = torch.log(mox.clamp_min(0.1)) - torch.log(mox[:, :1, :].clamp_min(0.1))
        feat = torch.cat([log_ratio, x[:, :, 4:]], dim=-1)  # [B, 24, 6]
        u = self.in_proj(feat)  # [B, 24, 32]
        h = torch.zeros_like(u[:, 0, :])
        dt = 1.0 / 8.0
        for step in range(0, 24, 3):  # 8-step semi-implicit Euler integration
            dh = self.f_ode(torch.cat([h, u[:, step, :]], dim=-1))
            h = h + dt * (dh - 0.15 * h)
        return self.head(h), 0.70


# ═══════════════════════════════════════════════════════════════════════════════
# 3. TOUCH / HAPTICS — [B, 32, 8] piezo vibration + normal/shear force
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_touch_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, 32)
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    for i in range(n):
        c = i % NUM_CLASSES
        x = torch.randn(32, 8, generator=g) * 0.04
        base_f = 0.6 + float(torch.rand(1, generator=g).item()) * 0.5
        if c == 0:  # static firm hold
            x[:, 6] = base_f + torch.randn(32, generator=g) * 0.02
            x[:, 7] = 0.08 * base_f + torch.randn(32, generator=g) * 0.02
        elif c == 1:  # incipient micro-slip onset (high-freq burst + shear/normal spike)
            onset = int(torch.randint(10, 22, (1,), generator=g).item())
            x[:, 6] = base_f - 0.15 * (t > t[onset]).float()
            x[:, 7] = 0.15 * base_f + 0.65 * torch.relu(t - t[onset])
            burst = torch.sin(2.0 * math.pi * 11.0 * t) * (t >= t[onset]).float()
            for ch in range(6):
                x[:, ch] = x[:, ch] + 0.55 * burst * (0.8 + 0.05 * ch)
        elif c == 2:  # rough surface texture sweep (steady medium-freq piezo)
            x[:, 6] = base_f
            x[:, 7] = 0.25 * base_f
            freq = 5.0 + float(torch.rand(1, generator=g).item()) * 2.5
            for ch in range(6):
                x[:, ch] = x[:, ch] + 0.45 * torch.sin(2.0 * math.pi * freq * t + 0.4 * ch)
        else:  # soft compliant deformation (smooth rising normal force, damped piezo)
            x[:, 6] = base_f * (0.3 + 0.9 * torch.sigmoid(6.0 * (t - 0.5)))
            x[:, 7] = 0.10 * x[:, 6]
            for ch in range(6):
                x[:, ch] = x[:, ch] + 0.12 * torch.cos(2.0 * math.pi * 1.5 * t)
        xs.append(x)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


class StaticForceMLP(SensoryEncoder):
    name = "static_force_mlp"
    modality = "touch_haptics"
    family = "static_mlp"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.net = nn.Sequential(nn.Linear(16, 48), nn.GELU(), nn.Linear(48, d_model))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Static mean + std ignores micro-slip timing
        feats = torch.cat([x.mean(dim=1), x.std(dim=1)], dim=1)
        return self.net(feats), 1.0


class ShearSlipConv(SensoryEncoder):
    name = "shear_slip_conv"
    modality = "touch_haptics"
    family = "spatiotemporal_conv"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(9, 24, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.Mish(),
        )
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        ratio = (x[:, :, 7:8] / x[:, :, 6:7].clamp_min(0.1)).clamp(-5.0, 5.0)
        inp = torch.cat([x, ratio], dim=-1).transpose(1, 2)
        h = self.conv(inp)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.90


class SpikingMechanoreceptorSNN(SensoryEncoder):
    name = "spiking_mechanoreceptor_snn"
    modality = "touch_haptics"
    family = "spiking_snn"

    def __init__(self, d_model: int = FEATURE_DIM, hidden: int = 32):
        super().__init__(d_model)
        self.in_syn = nn.Linear(16, hidden)
        self.rec_syn = nn.Linear(hidden, hidden, bias=False)
        self.beta = 0.78
        self.v_th = 0.65
        self.head = nn.Linear(hidden * 2, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Fast-adapting mechanoreceptors respond to both force & temporal derivative
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        inp = torch.cat([x, dx], dim=-1)  # [B, 32, 16]
        B, T, _ = inp.shape
        mem = torch.zeros(B, self.in_syn.out_features, device=x.device, dtype=x.dtype)
        spk_prev = torch.zeros_like(mem)
        spike_sum = torch.zeros_like(mem)
        spike_late = torch.zeros_like(mem)
        for t_idx in range(T):
            cur = self.in_syn(inp[:, t_idx, :]) + 0.25 * self.rec_syn(spk_prev)
            mem = self.beta * mem + cur
            spk = _SurrogateSpike.apply(mem - self.v_th)
            mem = mem - spk * self.v_th
            spk_prev = spk
            spike_sum = spike_sum + spk
            if t_idx >= T // 2:
                spike_late = spike_late + spk
        spike_rate = float((spike_sum / float(T)).mean().clamp(0.05, 1.0).item())
        feats = torch.cat([spike_sum / float(T), spike_late / float(T // 2)], dim=1)
        return self.head(feats), spike_rate


class TactileHouseholderGRU(SensoryEncoder):
    name = "tactile_householder_gru"
    modality = "touch_haptics"
    family = "householder_orthogonal"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.gru = nn.GRU(17, 32, batch_first=True)
        self.hh = HouseholderResidualBlock(32)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        ratio = (x[:, :, 7:8] / x[:, :, 6:7].clamp_min(0.1)).clamp(-5.0, 5.0)
        out, _ = self.gru(torch.cat([x, dx, ratio], dim=-1))
        h = self.hh(out[:, -1, :])
        return self.head(h), 0.80


# ═══════════════════════════════════════════════════════════════════════════════
# 4. FACIAL MICRO-EXPRESSIONS & VOCAL BIOMARKERS — [B, 24, 10]
#    (calibrated uncertainty + abstention; NON-DIAGNOSTIC SCREENING ONLY)
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_biomarker_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    # Channels 0..4: high-FPS FACS AU optical flow; 5..9: vocal jitter/shimmer/HNR/cough/pause
    for i in range(n):
        c = i % NUM_CLASSES
        x = torch.randn(24, 10, generator=g) * 0.18
        if c == 0:  # neutral baseline
            x[:, 7] = x[:, 7] + 0.65  # clean HNR
        elif c == 1:  # brief 40-500ms micro-expression AU flash (2-3 frames mid-clip!)
            flash_t = int(torch.randint(6, 18, (1,), generator=g).item())
            x[flash_t : flash_t + 3, 0:3] = x[flash_t : flash_t + 3, 0:3] + 1.15
            x[flash_t : flash_t + 3, 3] = x[flash_t : flash_t + 3, 3] - 0.85
            x[:, 7] = x[:, 7] + 0.50
        elif c == 2:  # vocal micro-acoustic respiratory/jitter-shimmer triage flag
            x[:, 5] = x[:, 5] + 0.85  # elevated jitter
            x[:, 6] = x[:, 6] + 0.80  # elevated shimmer
            x[:, 7] = x[:, 7] - 0.55  # reduced HNR
            x[:, 8] = x[:, 8] + 0.70  # respiratory transient energy
        else:  # vocal prosody pause + subtle asymmetric micro-AU (higher ambiguity/noise)
            x = x * 1.45  # realistic microphone/fatigue noise floor
            x[:, 9] = x[:, 9] + 0.85  # elevated micro-pause ratio
            flash_t = int(torch.randint(5, 19, (1,), generator=g).item())
            x[flash_t : flash_t + 2, 4] = x[flash_t : flash_t + 2, 4] + 0.90
        xs.append(x)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


class StaticFrameMLP(SensoryEncoder):
    name = "static_frame_mlp"
    modality = "facial_vocal_biomarkers"
    family = "keyframe_baseline"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.net = nn.Sequential(nn.Linear(20, 48), nn.GELU(), nn.Linear(48, d_model))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Only looks at frame 0 & frame -1 (misses mid-clip 40-500ms micro-AU flashes!)
        feats = torch.cat([x[:, 0, :], x[:, -1, :]], dim=1)
        return self.net(feats), 0.50


class HighFPSOpticalFlowAU(SensoryEncoder):
    name = "high_fps_optical_flow_au"
    modality = "facial_vocal_biomarkers"
    family = "optical_flow_conv"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(10, 24, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.Mish(),
        )
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Focuses on AU channels + temporal differences
        au = x[:, :, :5]
        dau = torch.zeros_like(au)
        dau[:, 1:, :] = au[:, 1:, :] - au[:, :-1, :]
        h = self.conv(torch.cat([au, dau], dim=-1).transpose(1, 2))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.85


class AcousticJitterShimmerMLP(SensoryEncoder):
    name = "acoustic_jitter_shimmer_mlp"
    modality = "facial_vocal_biomarkers"
    family = "acoustic_biomarker"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.net = nn.Sequential(nn.Linear(15, 48), nn.Mish(), nn.Linear(48, d_model))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        voc = x[:, :, 5:]  # [B, 24, 5]
        feats = torch.cat([voc.mean(dim=1), voc.std(dim=1), voc.amax(dim=1)], dim=1)
        return self.net(feats), 0.70


class CalibratedDampedMishMultimodal(SensoryEncoder):
    name = "calibrated_damped_mish_multimodal"
    modality = "facial_vocal_biomarkers"
    family = "householder_calibrated"
    use_temp_calibration = True

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.au_conv = nn.Conv1d(10, 24, kernel_size=3, padding=1)
        self.voc_proj = nn.Linear(15, 24)
        self.fuse = nn.Linear(72, 32)
        self.hh = HouseholderResidualBlock(32, resid_damp=0.72)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        au = x[:, :, :5]
        dau = torch.zeros_like(au)
        dau[:, 1:, :] = au[:, 1:, :] - au[:, :-1, :]
        au_h = F.mish(self.au_conv(torch.cat([au, dau], dim=-1).transpose(1, 2)))
        au_pool = torch.cat([au_h.mean(dim=-1), au_h.amax(dim=-1)], dim=1)  # 48

        voc = x[:, :, 5:]
        voc_stats = torch.cat([voc.mean(dim=1), voc.std(dim=1), voc.amax(dim=1)], dim=1)
        voc_h = F.mish(self.voc_proj(voc_stats))  # 24

        fused = F.mish(self.fuse(torch.cat([au_pool, voc_h], dim=1)))
        h = self.hh(fused)
        return self.head(h), 0.80


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PROPRIOCEPTION & VESTIBULAR (IMU) — [B, 32, 6] accel + gyro with bias drift
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_imu_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, 32)
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    for i in range(n):
        c = i % NUM_CLASSES
        x = torch.randn(32, 6, generator=g) * 0.05
        # Realistic random gyro DC bias confounder across all classes
        gyro_bias = torch.randn(3, generator=g) * 0.65
        # Gravity vector on random tilt axis
        grav = torch.tensor([0.0, 0.0, 1.0]) + torch.randn(3, generator=g) * 0.15
        x[:, :3] = x[:, :3] + grav.unsqueeze(0)
        x[:, 3:] = x[:, 3:] + gyro_bias.unsqueeze(0)
        if c == 0:  # stationary tilt (zero dynamic motion)
            pass
        elif c == 1:  # linear forward surge
            x[:, 0] = x[:, 0] + 0.9 * torch.sin(math.pi * t)
        elif c == 2:  # smooth yaw rotation turn
            x[:, 5] = x[:, 5] + 1.1 * torch.sin(math.pi * t)
            x[:, 1] = x[:, 1] + 0.35 * torch.sin(math.pi * t)
        else:  # sharp impact / fall jolt
            hit = int(torch.randint(10, 24, (1,), generator=g).item())
            x[hit : hit + 3, :3] = x[hit : hit + 3, :3] + 2.2
            x[hit : hit + 3, 3:] = x[hit : hit + 3, 3:] + 1.4
        xs.append(x)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


class RawImuMLP(SensoryEncoder):
    name = "raw_imu_mlp"
    modality = "proprioception_imu"
    family = "raw_mlp"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 6, 64), nn.GELU(), nn.Linear(64, d_model)
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        return self.net(x), 1.0


class ComplementaryConv(SensoryEncoder):
    name = "complementary_conv"
    modality = "proprioception_imu"
    family = "complementary_filter"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.Mish(),
        )
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # High-pass gyro (subtract initial bias), low-pass accel
        accel = x[:, :, :3]
        gyro_hp = x[:, :, 3:] - x[:, :3, 3:].mean(dim=1, keepdim=True)
        h = self.conv(torch.cat([accel, gyro_hp], dim=-1).transpose(1, 2))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.88


class BiasCompensatedGRU(SensoryEncoder):
    name = "bias_compensated_gru"
    modality = "proprioception_imu"
    family = "recurrent_bias_comp"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.gru = nn.GRU(6, 32, batch_first=True)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        centered = x - x[:, :2, :].mean(dim=1, keepdim=True)
        out, _ = self.gru(centered)
        return self.head(out[:, -1, :]), 0.85


class SO3HouseholderIMU(SensoryEncoder):
    name = "so3_householder_imu"
    modality = "proprioception_imu"
    family = "householder_orthogonal"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Conv1d(11, 32, kernel_size=3, padding=1)
        self.hh = HouseholderResidualBlock(32)
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        acc = x[:, :, :3] - x[:, :2, :3].mean(dim=1, keepdim=True)
        gyr = x[:, :, 3:] - x[:, :2, 3:].mean(dim=1, keepdim=True)
        acc_n = torch.linalg.norm(acc, dim=-1, keepdim=True)
        gyr_n = torch.linalg.norm(gyr, dim=-1, keepdim=True)
        cross = torch.linalg.cross(acc, gyr, dim=-1)
        inp = torch.cat([acc, gyr, acc_n, gyr_n, cross], dim=-1).transpose(1, 2)  # 11
        h = F.mish(self.conv(inp))
        h = self.hh(h.transpose(1, 2)).transpose(1, 2)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.78


# ═══════════════════════════════════════════════════════════════════════════════
# 6. THERMAL / IR (MLX90640 12x16) — ambient shift + dead-pixel noise
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_thermal_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    for i in range(n):
        c = i % NUM_CLASSES
        # Ambient room temp varies wildly (15..30 C normalized -> 1.5..3.0)
        ambient = 1.5 + float(torch.rand(1, generator=g).item()) * 1.5
        img = torch.full((1, 12, 16), ambient) + torch.randn(1, 12, 16, generator=g) * 0.04
        if c == 1:  # normal human occupancy blob (+0.6 over ambient, 4x4)
            r = int(torch.randint(1, 7, (1,), generator=g).item())
            col = int(torch.randint(1, 11, (1,), generator=g).item())
            img[0, r : r + 4, col : col + 4] += 0.60
        elif c == 2:  # fever hotspot (+1.05 over ambient, 4x4)
            r = int(torch.randint(1, 7, (1,), generator=g).item())
            col = int(torch.randint(1, 11, (1,), generator=g).item())
            img[0, r : r + 4, col : col + 4] += 1.05
        elif c == 3:  # sharp electrical hotspot (+2.2 over ambient, 2x2)
            r = int(torch.randint(1, 9, (1,), generator=g).item())
            col = int(torch.randint(1, 13, (1,), generator=g).item())
            img[0, r : r + 2, col : col + 2] += 2.20
        # Inject 2 random dead-pixel spikes on every frame!
        for _ in range(2):
            dr = int(torch.randint(0, 12, (1,), generator=g).item())
            dc = int(torch.randint(0, 16, (1,), generator=g).item())
            img[0, dr, dc] += 2.6 if float(torch.rand(1, generator=g).item()) > 0.5 else -1.5
        xs.append(img)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def _median_filter_3x3(img: torch.Tensor) -> torch.Tensor:
    """Exact 3x3 spatial median filter rejecting single-pixel thermal dead pixels."""
    padded = F.pad(img, (1, 1, 1, 1), mode="replicate")
    patches = padded.unfold(2, 3, 1).unfold(3, 3, 1)  # [B, C, H, W, 3, 3]
    return patches.reshape(*img.shape, 9).median(dim=-1).values


class RawThermalCNN(SensoryEncoder):
    name = "raw_thermal_cnn"
    modality = "thermal_ir"
    family = "raw_cnn"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(24, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        return self.head(self.conv(x).flatten(1)), 1.0


class AmbientDeltaCNN(SensoryEncoder):
    name = "ambient_delta_cnn"
    modality = "thermal_ir"
    family = "ambient_norm_cnn"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.Mish(),
        )
        self.head = nn.Linear(48, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        amb = x.flatten(2).median(dim=-1).values.view(-1, 1, 1, 1)
        h = self.conv(x - amb)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(pooled), 0.90


class MedianDenoiseSpatialAttn(SensoryEncoder):
    name = "median_denoise_spatial_attn"
    modality = "thermal_ir"
    family = "denoise_attention"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1), nn.Mish()
        )
        self.attn_score = nn.Conv2d(24, 1, kernel_size=1)
        self.head = nn.Linear(48, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        clean = _median_filter_3x3(x)
        amb = clean.flatten(2).median(dim=-1).values.view(-1, 1, 1, 1)
        delta = clean - amb
        h = self.conv(delta)  # [B, 24, 12, 16]
        w = F.softmax(self.attn_score(h).flatten(2), dim=-1)  # [B, 1, 192]
        attn_pool = torch.bmm(w, h.flatten(2).transpose(1, 2)).squeeze(1)
        return self.head(torch.cat([attn_pool, h.amax(dim=(2, 3))], dim=1)), 0.82


class ThermalHouseholderPyramid(SensoryEncoder):
    name = "thermal_householder_pyramid"
    modality = "thermal_ir"
    family = "householder_orthogonal"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.c_fine = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.c_coarse = nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1)
        self.hh = HouseholderResidualBlock(32)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        clean = _median_filter_3x3(x)
        amb = clean.flatten(2).median(dim=-1).values.view(-1, 1, 1, 1)
        delta = clean - amb
        f1 = F.mish(self.c_fine(delta)).amax(dim=(2, 3))
        f2 = F.mish(self.c_coarse(delta)).amax(dim=(2, 3))
        h = self.hh(torch.cat([f1, f2], dim=1))
        return self.head(h), 0.78


# ═══════════════════════════════════════════════════════════════════════════════
# 7. RF / Wi-Fi CSI & 60 GHz mmWave RADAR — [B, 48, 4] complex I/Q + wall clutter
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_radar_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, 48)
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    for i in range(n):
        c = i % NUM_CLASSES
        # Dominant static wall clutter (2 pairs of I/Q rx antennas)
        clutter = torch.randn(4, generator=g) * 3.5
        sig = torch.zeros(48, 4)
        for rx in range(2):
            ph0 = float(torch.rand(1, generator=g).item()) * 2.0 * math.pi
            if c == 0:  # empty room (static clutter + thermal noise only)
                phase = torch.zeros(48)
                amp = 0.0
            elif c == 1:  # calm breathing (~2.5 cycles) + subtle HR (~8 cycles)
                phase = 0.7 * torch.sin(2.0 * math.pi * 2.5 * t + ph0) + 0.15 * torch.sin(
                    2.0 * math.pi * 8.0 * t
                )
                amp = 0.45
            elif c == 2:  # elevated HR / active torso motion (~12 cycles)
                phase = 0.9 * torch.sin(2.0 * math.pi * 11.5 * t + ph0)
                amp = 0.55
            else:  # sudden fall micro-Doppler chirp spike
                t0 = 0.3 + float(torch.rand(1, generator=g).item()) * 0.4
                env = torch.exp(-((t - t0) ** 2) / 0.008)
                phase = 2.8 * (t - t0) * env
                amp = 0.95 * env
            sig[:, 2 * rx] = clutter[2 * rx] + amp * torch.cos(phase)
            sig[:, 2 * rx + 1] = clutter[2 * rx + 1] + amp * torch.sin(phase)
        sig = sig + torch.randn(48, 4, generator=g) * 0.04
        xs.append(sig)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


class RawIQMLP(SensoryEncoder):
    name = "raw_iq_mlp"
    modality = "rf_mmwave_radar"
    family = "raw_mlp"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(48 * 4, 64), nn.GELU(), nn.Linear(64, d_model)
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        return self.net(x), 1.0


class ClutterSubFFTCNN(SensoryEncoder):
    name = "clutter_sub_fft_cnn"
    modality = "rf_mmwave_radar"
    family = "clutter_fft_cnn"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(4, 24, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.Mish(),
        )
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Remove DC static wall clutter, take micro-Doppler rFFT spectrum
        dyn = x - x.mean(dim=1, keepdim=True)
        spec = torch.log1p(torch.fft.rfft(dyn, dim=1).abs()).transpose(1, 2)  # [B, 4, 25]
        h = self.conv(spec)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.85


class PhaseUnwrapGRU(SensoryEncoder):
    name = "phase_unwrap_gru"
    modality = "rf_mmwave_radar"
    family = "phase_recurrent"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.gru = nn.GRU(6, 32, batch_first=True)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        dyn = x - x.mean(dim=1, keepdim=True)
        # Complex envelope + unwrapped phase velocity for both RX channels
        ph0 = torch.atan2(dyn[:, :, 1], dyn[:, :, 0] + 1e-6)
        ph1 = torch.atan2(dyn[:, :, 3], dyn[:, :, 2] + 1e-6)
        dph0 = torch.sin(torch.diff(ph0, dim=1, prepend=ph0[:, :1]))
        dph1 = torch.sin(torch.diff(ph1, dim=1, prepend=ph1[:, :1]))
        env0 = torch.sqrt(dyn[:, :, 0] ** 2 + dyn[:, :, 1] ** 2 + 1e-6)
        env1 = torch.sqrt(dyn[:, :, 2] ** 2 + dyn[:, :, 3] ** 2 + 1e-6)
        inp = torch.stack([env0, env1, dph0, dph1, ph0.sin(), ph1.sin()], dim=-1)
        out, _ = self.gru(inp)
        return self.head(out[:, -1, :]), 0.82


class DopplerHouseholderConformer(SensoryEncoder):
    name = "doppler_householder_conformer"
    modality = "rf_mmwave_radar"
    family = "householder_orthogonal"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.t_conv = nn.Conv1d(4, 24, kernel_size=5, padding=2)
        self.f_conv = nn.Conv1d(4, 24, kernel_size=3, padding=1)
        self.fuse = nn.Linear(96, 32)
        self.hh = HouseholderResidualBlock(32)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        dyn = x - x.mean(dim=1, keepdim=True)
        ht = F.mish(self.t_conv(dyn.transpose(1, 2)))
        spec = torch.log1p(torch.fft.rfft(dyn, dim=1).abs()).transpose(1, 2)
        hf = F.mish(self.f_conv(spec))
        cat = torch.cat(
            [ht.mean(dim=-1), ht.amax(dim=-1), hf.mean(dim=-1), hf.amax(dim=-1)], dim=1
        )
        h = self.hh(F.mish(self.fuse(cat)))
        return self.head(h), 0.78


# ═══════════════════════════════════════════════════════════════════════════════
# 8. INTEROCEPTION (SYSTEM SELF-SENSING) — [B, 24, 6] host telemetry trajectories
# ═══════════════════════════════════════════════════════════════════════════════
def _gen_intero_dataset(n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, 24)
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    # Channels: [vram_pct, gpu_temp, p95_latency, model_conf, swap_pct, queue_depth]
    for i in range(n):
        c = i % NUM_CLASSES
        x = torch.randn(24, 6, generator=g) * 0.04
        # Base steady operating point
        x[:, 0] += 0.45
        x[:, 1] += 0.50
        x[:, 2] += 0.30
        x[:, 3] += 0.82
        x[:, 4] += 0.10
        x[:, 5] += 0.20
        if c == 0:  # nominal steady state
            pass
        elif c == 1:  # thermal ramp (rising GPU temp + creeping latency)
            x[:, 1] += 0.42 * t
            x[:, 2] += 0.25 * (t ** 2)
        elif c == 2:  # slow memory leak / OOM trajectory (monotonic VRAM + swap acceleration)
            x[:, 0] += 0.48 * t
            x[:, 4] += 0.55 * (t ** 2)
        else:  # thrash overload (oscillating queue spike + latency surge + confidence drop)
            x[:, 5] += 0.65 * (0.5 + 0.5 * torch.sin(2.0 * math.pi * 3.0 * t))
            x[:, 2] += 0.55 * t
            x[:, 3] -= 0.35 * t
        xs.append(x)
        ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


class ThresholdMLP(SensoryEncoder):
    name = "threshold_mlp"
    modality = "interoception_system"
    family = "instantaneous_mlp"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.net = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, d_model))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # Only inspects current instantaneous snapshot (misses ramp/acceleration!)
        return self.net(x[:, -1, :]), 0.40


class MultiscaleTrendConv(SensoryEncoder):
    name = "multiscale_trend_conv"
    modality = "interoception_system"
    family = "trend_conv"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.c3 = nn.Conv1d(12, 16, kernel_size=3, padding=1)
        self.c7 = nn.Conv1d(12, 16, kernel_size=7, padding=3)
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        inp = torch.cat([x, dx], dim=-1).transpose(1, 2)
        h = torch.cat([F.mish(self.c3(inp)), F.mish(self.c7(inp))], dim=1)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.85


class HomeostaticODEGRU(SensoryEncoder):
    name = "homeostatic_ode_gru"
    modality = "interoception_system"
    family = "homeostatic_gru"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.setpoint = nn.Parameter(torch.tensor([0.45, 0.50, 0.30, 0.82, 0.10, 0.20]))
        self.gru = nn.GRU(12, 32, batch_first=True)
        self.head = nn.Linear(32, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        dev = x - self.setpoint.view(1, 1, 6)
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        out, _ = self.gru(torch.cat([dev, dx], dim=-1))
        return self.head(out[:, -1, :]), 0.80


class CalibratedInteroHouseholder(SensoryEncoder):
    name = "calibrated_intero_householder"
    modality = "interoception_system"
    family = "householder_calibrated"
    use_temp_calibration = True

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        self.conv = nn.Conv1d(18, 32, kernel_size=3, padding=1)
        self.hh = HouseholderResidualBlock(32, resid_damp=0.72)
        self.head = nn.Linear(64, d_model)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        ddx = torch.zeros_like(x)
        ddx[:, 1:, :] = dx[:, 1:, :] - dx[:, :-1, :]
        inp = torch.cat([x, dx, ddx], dim=-1).transpose(1, 2)  # 18
        h = F.mish(self.conv(inp))
        h = self.hh(h.transpose(1, 2)).transpose(1, 2)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)), 0.78


# ── Modality registry (8 senses, 33 algorithms) ───────────────────────────────
MODALITY_SPECS: List[Tuple[str, str, Callable[[int, int], Tuple[torch.Tensor, torch.Tensor]], Callable[[], List[SensoryEncoder]]]] = [
    (
        "hearing",
        "biological",
        _gen_hearing_dataset,
        lambda: [
            LogMel2DCNN(),
            CochlearGammatone(),
            RawSincMultiscale(),
            EventOnsetSparseAudio(),
            HouseholderDilatedConformer(),
        ],
    ),
    (
        "smell_enose",
        "biological",
        _gen_smell_dataset,
        lambda: [
            RawMoxMLP(),
            TempModulatedCNN(),
            DriftNormHouseholderGRU(),
            BaselineRatioODE(),
        ],
    ),
    (
        "touch_haptics",
        "biological",
        _gen_touch_dataset,
        lambda: [
            StaticForceMLP(),
            ShearSlipConv(),
            SpikingMechanoreceptorSNN(),
            TactileHouseholderGRU(),
        ],
    ),
    (
        "facial_vocal_biomarkers",
        "biological",
        _gen_biomarker_dataset,
        lambda: [
            StaticFrameMLP(),
            HighFPSOpticalFlowAU(),
            AcousticJitterShimmerMLP(),
            CalibratedDampedMishMultimodal(),
        ],
    ),
    (
        "proprioception_imu",
        "superhuman",
        _gen_imu_dataset,
        lambda: [
            RawImuMLP(),
            ComplementaryConv(),
            BiasCompensatedGRU(),
            SO3HouseholderIMU(),
        ],
    ),
    (
        "thermal_ir",
        "superhuman",
        _gen_thermal_dataset,
        lambda: [
            RawThermalCNN(),
            AmbientDeltaCNN(),
            MedianDenoiseSpatialAttn(),
            ThermalHouseholderPyramid(),
        ],
    ),
    (
        "rf_mmwave_radar",
        "superhuman",
        _gen_radar_dataset,
        lambda: [
            RawIQMLP(),
            ClutterSubFFTCNN(),
            PhaseUnwrapGRU(),
            DopplerHouseholderConformer(),
        ],
    ),
    (
        "interoception_system",
        "superhuman",
        _gen_intero_dataset,
        lambda: [
            ThresholdMLP(),
            MultiscaleTrendConv(),
            HomeostaticODEGRU(),
            CalibratedInteroHouseholder(),
        ],
    ),
]


# ── Calibration, evaluation, and ranking ──────────────────────────────────────
def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    conf, preds = probs.max(dim=1)
    acc = preds.eq(labels).float()
    n = conf.shape[0]
    if n == 0:
        return 0.0
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=conf.device)
    ece = torch.tensor(0.0, device=conf.device)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = mask.sum()
        if cnt > 0:
            ece = ece + (cnt.float() / float(n)) * (conf[mask].mean() - acc[mask].mean()).abs()
    return float(ece.clamp(0.0, 1.0).item())


def compute_selective_metrics(
    probs: torch.Tensor, labels: torch.Tensor, threshold: float = ABSTAIN_CONF_THRESHOLD
) -> Tuple[float, float]:
    conf = probs.max(dim=1).values
    keep = conf >= threshold
    n = probs.shape[0]
    abstain_rate = float(1.0 - keep.float().mean().item()) if n > 0 else 0.0
    if keep.sum() == 0:
        return 0.0, abstain_rate
    preds = probs.argmax(dim=1)
    sel_acc = float((preds[keep] == labels[keep]).float().mean().item())
    return sel_acc, abstain_rate


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Grid-search scalar temperature minimizing NLL on held-out calibration split."""
    best_t = 1.0
    best_nll = float("inf")
    for t_val in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.8, 4.0):
        nll = float(F.cross_entropy(logits / t_val, labels).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t_val
    return best_t


def train_and_evaluate(
    encoder: SensoryEncoder,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    calib_x: torch.Tensor,
    calib_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    steps: int,
    batch_size: int,
    seed: int,
) -> Dict[str, Any]:
    _set_deterministic_seed(seed)
    encoder = encoder.to(device)
    classifier = nn.Linear(FEATURE_DIM, NUM_CLASSES).to(device)
    params = list(encoder.parameters()) + list(classifier.parameters())
    opt = torch.optim.AdamW(params, lr=4e-3, weight_decay=1e-4)

    n_train = train_x.shape[0]
    bs = min(batch_size, n_train)
    gen = torch.Generator().manual_seed(seed + 101)

    encoder.train()
    classifier.train()
    for _ in range(steps):
        idx = torch.randint(0, n_train, (bs,), generator=gen)
        xb = train_x[idx].to(device)
        yb = train_y[idx].to(device)
        feat, _ = encoder.encode(xb)
        loss = F.cross_entropy(classifier(feat), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

    encoder.eval()
    classifier.eval()
    wrong_acc = 0

    with torch.no_grad():
        # Optional post-hoc temperature calibration on held-out calib split (no val leakage)
        temp = 1.0
        if encoder.use_temp_calibration and calib_x.shape[0] > 0:
            c_feat, _ = encoder.encode(calib_x.to(device))
            c_logits = classifier(c_feat)
            temp = fit_temperature(c_logits, calib_y.to(device))

        warm = val_x[: min(batch_size, val_x.shape[0])].to(device)
        _ = encoder.encode(warm)
        _sync_device(device)
        n_timing = 4
        t0 = time.perf_counter()
        for _ in range(n_timing):
            feat_sample, _ = encoder.encode(warm)
        _sync_device(device)
        encode_ms = ((time.perf_counter() - t0) * 1000.0) / n_timing

        vx = val_x.to(device)
        vy = val_y.to(device)
        feat, acr = encoder.encode(vx)
        if not torch.isfinite(feat).all() or not torch.isfinite(feat_sample).all():
            wrong_acc += 1
        if tuple(feat.shape) != (val_x.shape[0], FEATURE_DIM):
            wrong_acc += 1
        if not math.isfinite(acr) or acr <= 0.0 or acr > 1.0:
            wrong_acc += 1

        logits = classifier(feat) / temp
        probs = F.softmax(logits, dim=1)
        if not torch.isfinite(probs).all():
            wrong_acc += 1

        accuracy = float((probs.argmax(dim=1) == vy).float().mean().item())
        sel_acc, abstain_rate = compute_selective_metrics(probs, vy)
        ece = compute_ece(probs, vy)

        # Silent-frame active compute check for hearing encoders
        silent_acr: float | None = None
        if encoder.modality == "hearing":
            silent_mask = vy == 0
            if silent_mask.any():
                _, s_acr = encoder.encode(vx[silent_mask])
                silent_acr = float(s_acr)
                if not math.isfinite(silent_acr) or silent_acr <= 0.0 or silent_acr > 1.0:
                    wrong_acc += 1

    for m in (accuracy, sel_acc, abstain_rate, ece):
        if not math.isfinite(m) or m < 0.0 or m > 1.0:
            wrong_acc += 1

    out: Dict[str, Any] = {
        "algorithm": encoder.name,
        "modality": encoder.modality,
        "family": encoder.family,
        "params": int(sum(p.numel() for p in encoder.parameters())),
        "accuracy": round(accuracy, 4),
        "selective_accuracy": round(sel_acc, 4),
        "abstention_rate": round(abstain_rate, 4),
        "ece": round(ece, 4),
        "temperature": round(temp, 3),
        "active_compute_ratio": round(float(acr), 4),
        "encode_ms": round(encode_ms, 3),
        "wrong_acc": int(wrong_acc),
    }
    if silent_acr is not None:
        out["silent_active_compute_ratio"] = round(silent_acr, 4)
    return out


def score_and_rank(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Composite (0..100): 55% accuracy + 25% (1-ECE) + 10% compute sparsity + 10% latency."""
    min_ms = min(max(r["encode_ms"], 1e-3) for r in results)
    scored: List[Dict[str, Any]] = []
    for r in results:
        compute_sparsity = 1.0 - 0.5 * r["active_compute_ratio"]
        latency_eff = min(1.0, min_ms / max(r["encode_ms"], 1e-3))
        composite = 100.0 * (
            0.55 * r["accuracy"]
            + 0.25 * (1.0 - r["ece"])
            + 0.10 * compute_sparsity
            + 0.10 * latency_eff
        )
        row = dict(r)
        row["compute_sparsity"] = round(compute_sparsity, 4)
        row["latency_efficiency"] = round(latency_eff, 4)
        row["composite_score"] = round(max(0.0, min(100.0, composite)), 2)
        scored.append(row)
    scored.sort(key=lambda x: (-x["composite_score"], -x["accuracy"], x["ece"], x["encode_ms"]))
    for rank, row in enumerate(scored, start=1):
        row["rank"] = rank
    return scored


def run_benchmark(
    device: torch.device,
    steps: int = 35,
    batch_size: int = 32,
    seed: int = 42,
    n_train: int = 240,
    n_calib: int = 64,
    n_val: int = 128,
) -> Dict[str, Any]:
    modalities_report: Dict[str, Any] = {}
    winner_summary: List[Dict[str, Any]] = []
    total_algos = 0
    total_wrong = 0

    for m_idx, (m_name, m_group, gen_fn, build_fn) in enumerate(MODALITY_SPECS):
        base_seed = seed + m_idx * 1009
        train_x, train_y = gen_fn(n_train, base_seed)
        calib_x, calib_y = gen_fn(n_calib, base_seed + 300)
        val_x, val_y = gen_fn(n_val, base_seed + 600)

        raw_rows: List[Dict[str, Any]] = []
        for a_idx, enc in enumerate(build_fn()):
            res = train_and_evaluate(
                encoder=enc,
                train_x=train_x,
                train_y=train_y,
                calib_x=calib_x,
                calib_y=calib_y,
                val_x=val_x,
                val_y=val_y,
                device=device,
                steps=steps,
                batch_size=batch_size,
                seed=base_seed + a_idx * 31,
            )
            raw_rows.append(res)

        ranked = score_and_rank(raw_rows)
        m_wrong = sum(int(r["wrong_acc"]) for r in ranked)
        total_wrong += m_wrong
        total_algos += len(ranked)
        top = ranked[0]
        modalities_report[m_name] = {
            "group": m_group,
            "winner": top["algorithm"],
            "winner_family": top["family"],
            "winner_composite": top["composite_score"],
            "wrong_acc": m_wrong,
            "leaderboard": ranked,
        }
        winner_summary.append(
            {
                "modality": m_name,
                "group": m_group,
                "winner": top["algorithm"],
                "family": top["family"],
                "composite_score": top["composite_score"],
                "accuracy": top["accuracy"],
                "ece": top["ece"],
                "active_compute_ratio": top["active_compute_ratio"],
                "encode_ms": top["encode_ms"],
            }
        )

    return {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "biomarker_disclaimer": BIOMARKER_DISCLAIMER,
        "modalities_count": len(MODALITY_SPECS),
        "algorithms_count": int(total_algos),
        "wrong_acc": int(total_wrong),
        "winner_by_modality": winner_summary,
        "modalities": modalities_report,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# SensoryBench — 8-Modality Multi-Sensory Perception Shootout",
        "",
        f"> **Notice:** {report['biomarker_disclaimer']}",
        "",
        f"- **Generated (UTC):** `{report['ts_utc']}` | **Device:** `{report['device']}` | **Steps:** `{report['steps']}`",
        f"- **Coverage:** `{report['modalities_count']}` modalities (`4` biological + `4` superhuman), `{report['algorithms_count']}` algorithms | **WrongAcc:** `{report['wrong_acc']}`",
        "",
        "## Winners by Modality",
        "",
        "| Modality | Group | Winner | Family | Composite | Acc | ECE | Active Compute | Encode ms |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for w in report["winner_by_modality"]:
        lines.append(
            f"| `{w['modality']}` | `{w['group']}` | **`{w['winner']}`** | `{w['family']}` "
            f"| **{w['composite_score']:.2f}** | {w['accuracy']:.3f} | {w['ece']:.3f} "
            f"| {w['active_compute_ratio']:.3f} | {w['encode_ms']:.2f} |"
        )
    lines.append("")
    for m_name, m_data in report["modalities"].items():
        lines.extend(
            [
                f"## {m_name} (`{m_data['group']}`)",
                "",
                "| Rank | Algorithm | Family | Composite | Acc | Sel Acc | Abstain | ECE | Active Compute | Encode ms |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in m_data["leaderboard"]:
            lines.append(
                f"| {r['rank']} | `{r['algorithm']}` | `{r['family']}` | **{r['composite_score']:.2f}** "
                f"| {r['accuracy']:.3f} | {r['selective_accuracy']:.3f} | {r['abstention_rate']:.3f} "
                f"| {r['ece']:.3f} | {r['active_compute_ratio']:.3f} | {r['encode_ms']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_self_test() -> Dict[str, Any]:
    """Fast hermetic CPU self-test (< 12s). Never writes to /var/lib/axon-forge."""
    t0 = time.perf_counter()
    try:
        assert_primary_device("cuda:99")
        raise AssertionError("assert_primary_device failed to reject non-zero GPU")
    except ValueError:
        pass

    report = run_benchmark(
        device=torch.device("cpu"),
        steps=5,
        batch_size=16,
        seed=42,
        n_train=48,
        n_calib=24,
        n_val=32,
    )
    assert report["wrong_acc"] == 0, f"wrong_acc={report['wrong_acc']}"
    assert report["modalities_count"] == 8
    assert report["algorithms_count"] == 33
    assert report["biomarker_disclaimer"] == BIOMARKER_DISCLAIMER

    hearing_rows = {
        r["algorithm"]: r for r in report["modalities"]["hearing"]["leaderboard"]
    }
    sparse_silent_acr = hearing_rows["event_onset_sparse_audio"][
        "silent_active_compute_ratio"
    ]
    assert (
        sparse_silent_acr < 0.75
    ), f"Expected event_onset_sparse_audio silent ACR < 0.75, got {sparse_silent_acr}"

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        json_path = out_dir / "SENSORY_BENCH_REPORT.json"
        md_path = out_dir / "SENSORY_BENCH_REPORT.md"
        atomic_write_text(json_path, json.dumps(report, indent=2) + "\n")
        atomic_write_text(md_path, render_markdown(report))
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        assert parsed["biomarker_disclaimer"] == BIOMARKER_DISCLAIMER
        assert BIOMARKER_DISCLAIMER in md_path.read_text(encoding="utf-8")

        try:
            atomic_write_text(out_dir / "foo_baseline.json", "{}")
            raise AssertionError("atomic_write_text failed to refuse *_baseline.json")
        except ValueError:
            pass

    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "self_test": "pass",
        "wrong_acc": report["wrong_acc"],
        "modalities": report["modalities_count"],
        "algorithms": report["algorithms_count"],
        "event_sparse_silent_acr": sparse_silent_acr,
        "elapsed_s": elapsed_s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="SensoryBench 8-modality 33-algorithm multi-sensory shootout"
    )
    parser.add_argument("--device", default="auto", help="cpu | cuda:0 | auto")
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=240)
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--n-val", type=int, default=128)
    parser.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test()))
        return 0

    device = resolve_device(args.device)
    report = run_benchmark(
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        n_train=args.n_train,
        n_calib=args.n_calib,
        n_val=args.n_val,
    )
    if args.write:
        out_dir = Path(args.out_dir)
        atomic_write_text(
            out_dir / "SENSORY_BENCH_REPORT.json",
            json.dumps(report, indent=2) + "\n",
        )
        atomic_write_text(
            out_dir / "SENSORY_BENCH_REPORT.md",
            render_markdown(report),
        )
    print(json.dumps(report, indent=2))
    return 0 if report["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
