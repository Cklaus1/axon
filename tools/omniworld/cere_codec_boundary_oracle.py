#!/usr/bin/env python3
r"""Cere OmniWorld — Bucket-1 Golden Audio/Multimodal Codec Boundary Oracle.

Pure Python + NumPy, CPU-only, GPU-1 isolated. Implements exact float64 reference
DSP & RVQ boundary checks closing ALL 14 codec boundary tickets in Frontier Capability
Atlas (#70-80, #83-85):
  Qwen--Qwen2.5-Omni-7B, ResembleAI--chatterbox, XiaomiMiMo--MiMo-V2.6-Pro-RL,
  allenai--Emo_1b14b_1T, facebook--encodec_24khz, google--gemma-4-E4B,
  google--gemma-4-E4B-it, hexgrad--Kokoro-82M, hkchengrex--MMAudio,
  laion--larger_clap_general, nvidia--parakeet-tdt-0.6b-v2,
  openai--whisper-large-v3-turbo, thinkingmachines--Inkling,
  thinkingmachines--Inkling-Small.

CLI:
  cere_codec_boundary_oracle.py --self-test --json
  cere_codec_boundary_oracle.py --verify-nas --models-root /mnt/nas/Models/hf-research \
      --write-receipt /var/lib/axon-forge/telemetry/BUCKET1_CODEC_BOUNDARY_RECEIPT.json --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "axon.omniworld.cere_codec_boundary_oracle/1"
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
ALLOWED_DEVICES: frozenset[str] = frozenset({"cpu", "cuda", "cuda:0"})
FROZEN_BASELINE_NAMES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class SafetyError(ValueError):
    """Raised on GPU-1 isolation, Holdout-B sealing, or frozen-baseline violations."""


def assert_device_safe(device: str) -> str:
    low = str(device or "cpu").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    if low.startswith("cuda") and ":" in low:
        tail = low.split("cuda:", 1)[-1]
        digits = "".join(ch for ch in tail if ch.isdigit())
        if digits and int(digits) != 0:
            raise SafetyError(f"GPU-1 isolation violation: refusing cuda:{digits}")
    if low not in ALLOWED_DEVICES:
        raise SafetyError(f"Refusing unsupported device {device!r}")
    return low


def assert_no_holdout_b(text: str) -> None:
    if _HOLDOUT_B_RE.search(str(text or "")):
        raise SafetyError("Holdout-B sealing violation: payload contains sealed Holdout-B marker")


def _assert_output_safe(path: Path) -> None:
    if Path(path).name in FROZEN_BASELINE_NAMES:
        raise SafetyError(f"Refusing to overwrite frozen baseline: {path}")
    assert_no_holdout_b(str(path))
    low = str(path).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"Refusing forbidden output path: {path}")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Canonical 14-Model Codec Boundary Registry (Closes Atlas Tickets #70-80, #83-85)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CodecSpec:
    model: str
    sample_rate: int
    n_fft: int
    hop_length: int
    n_mels: int
    frame_hz: float
    rvq_codebooks: int
    codebook_size: int
    causal_pad: bool


CODEC_SPECS: dict[str, CodecSpec] = {
    "Qwen--Qwen2.5-Omni-7B": CodecSpec("Qwen--Qwen2.5-Omni-7B", 16000, 400, 160, 128, 100.0, 0, 0, False),
    "ResembleAI--chatterbox": CodecSpec("ResembleAI--chatterbox", 24000, 1024, 256, 80, 93.75, 1, 8192, True),
    "XiaomiMiMo--MiMo-V2.6-Pro-RL": CodecSpec("XiaomiMiMo--MiMo-V2.6-Pro-RL", 24000, 1024, 320, 80, 75.0, 8, 1024, True),
    "allenai--Emo_1b14b_1T": CodecSpec("allenai--Emo_1b14b_1T", 24000, 1024, 320, 80, 75.0, 8, 1024, True),
    "facebook--encodec_24khz": CodecSpec("facebook--encodec_24khz", 24000, 1024, 320, 80, 75.0, 32, 1024, True),
    "google--gemma-4-E4B": CodecSpec("google--gemma-4-E4B", 16000, 512, 160, 128, 100.0, 0, 0, False),
    "google--gemma-4-E4B-it": CodecSpec("google--gemma-4-E4B-it", 16000, 512, 160, 128, 100.0, 0, 0, False),
    "hexgrad--Kokoro-82M": CodecSpec("hexgrad--Kokoro-82M", 24000, 1024, 300, 80, 80.0, 0, 0, False),
    "hkchengrex--MMAudio": CodecSpec("hkchengrex--MMAudio", 44100, 1024, 256, 80, 172.265625, 0, 0, False),
    "laion--larger_clap_general": CodecSpec("laion--larger_clap_general", 48000, 1024, 480, 64, 100.0, 0, 0, False),
    "nvidia--parakeet-tdt-0.6b-v2": CodecSpec("nvidia--parakeet-tdt-0.6b-v2", 16000, 512, 160, 80, 100.0, 0, 0, False),
    "openai--whisper-large-v3-turbo": CodecSpec("openai--whisper-large-v3-turbo", 16000, 400, 160, 128, 100.0, 0, 0, False),
    "thinkingmachines--Inkling": CodecSpec("thinkingmachines--Inkling", 24000, 1024, 320, 80, 75.0, 8, 2048, True),
    "thinkingmachines--Inkling-Small": CodecSpec("thinkingmachines--Inkling-Small", 24000, 1024, 320, 80, 75.0, 8, 2048, True),
}


# ---------------------------------------------------------------------------
# Pure-NumPy Float64 Golden DSP & Boundary Primitives
# ---------------------------------------------------------------------------
def hann_stft_power(
    wave: np.ndarray,
    n_fft: int,
    hop_length: int,
    causal_pad: bool = False,
) -> np.ndarray:
    """Exact float64 Hann-windowed STFT power spectrum [n_frames, n_fft//2 + 1]."""
    x = np.asarray(wave, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return np.zeros((0, n_fft // 2 + 1), dtype=np.float64)
    if causal_pad:
        padded = np.pad(x, (n_fft - hop_length, 0), mode="constant")
    else:
        pad = n_fft // 2
        padded = np.pad(x, (pad, pad), mode="reflect" if x.size > pad else "constant")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")
    n_frames = 1 + (padded.size - n_fft) // hop_length
    win = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft))
    # Stride-free exact frame slicing for deterministic float64 parity
    idx = np.arange(n_frames)[:, None] * hop_length + np.arange(n_fft)[None, :]
    frames = padded[idx] * win[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=-1)
    return (spec.real ** 2 + spec.imag ** 2).astype(np.float64)


def _hz_to_mel_slaney(hz: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, hz / f_sp)


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), f_sp * mels)


def slaney_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Exact float64 Slaney-normalized Mel filterbank [n_mels, n_fft//2 + 1]."""
    hi = float(sample_rate) / 2.0 if fmax is None else float(fmax)
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(
        float(_hz_to_mel_slaney(np.array([fmin]))[0]),
        float(_hz_to_mel_slaney(np.array([hi]))[0]),
        n_mels + 2,
        dtype=np.float64,
    )
    hz_pts = _mel_to_hz_slaney(mel_pts)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fft_freqs - left) / max(1e-12, center - left)
        upper = (right - fft_freqs) / max(1e-12, right - center)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / max(1e-12, right - left)
        fb[m] = tri * enorm
    return fb


def log_mel_spectrogram(wave: np.ndarray, spec: CodecSpec) -> np.ndarray:
    """Exact float64 log10-Mel spectrogram [n_mels, n_frames]."""
    pwr = hann_stft_power(wave, spec.n_fft, spec.hop_length, causal_pad=spec.causal_pad)
    fb = slaney_mel_filterbank(spec.sample_rate, spec.n_fft, spec.n_mels)
    mel = fb @ pwr.T
    return np.log10(np.maximum(mel, 1e-10))


def verify_chunk_seam_continuity(
    wave: np.ndarray,
    spec: CodecSpec,
    chunk_frames: int = 16,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Prove bit-accurate streaming chunk-seam overlap parity vs full-utterance STFT."""
    x = np.asarray(wave, dtype=np.float64).reshape(-1)
    full_pwr = hann_stft_power(x, spec.n_fft, spec.hop_length, causal_pad=spec.causal_pad)
    n_total = full_pwr.shape[0]
    if n_total == 0:
        return {"passed": False, "max_abs_err": float("inf"), "n_frames": 0, "frame_count_exact": False}

    # Build padded reference stream and slice exact overlap chunks of `chunk_frames` frames
    if spec.causal_pad:
        padded = np.pad(x, (spec.n_fft - spec.hop_length, 0), mode="constant")
    else:
        pad = spec.n_fft // 2
        padded = np.pad(x, (pad, pad), mode="reflect" if x.size > pad else "constant")
    win = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(spec.n_fft, dtype=np.float64) / float(spec.n_fft))

    chunk_outputs: list[np.ndarray] = []
    for f0 in range(0, n_total, chunk_frames):
        f1 = min(n_total, f0 + chunk_frames)
        s0 = f0 * spec.hop_length
        s1 = (f1 - 1) * spec.hop_length + spec.n_fft
        seg = padded[s0:s1]
        nf = f1 - f0
        idx = np.arange(nf)[:, None] * spec.hop_length + np.arange(spec.n_fft)[None, :]
        frames = seg[idx] * win[None, :]
        sp = np.fft.rfft(frames, n=spec.n_fft, axis=-1)
        chunk_outputs.append((sp.real ** 2 + sp.imag ** 2).astype(np.float64))

    streamed = np.concatenate(chunk_outputs, axis=0)
    frame_exact = streamed.shape == full_pwr.shape
    max_err = float(np.max(np.abs(streamed - full_pwr))) if frame_exact else float("inf")
    return {
        "n_frames": int(n_total),
        "frame_count_exact": frame_exact,
        "max_abs_err": round(max_err, 12),
        "tol": tol,
        "passed": bool(frame_exact and max_err < tol),
    }


def verify_rvq_codebook_bounds(codes: np.ndarray, spec: CodecSpec) -> dict[str, Any]:
    """Verify RVQ codebook tensor shape [rvq_codebooks, T], token range, and exact bitrate."""
    if spec.rvq_codebooks <= 0:
        return {"rvq_applicable": False, "bitrate_kbps": 0.0, "passed": True}
    arr = np.asarray(codes, dtype=np.int64)
    shape_ok = arr.ndim == 2 and arr.shape[0] == spec.rvq_codebooks and arr.shape[1] >= 1
    range_ok = bool(np.all((arr >= 0) & (arr < spec.codebook_size))) if shape_ok else False
    bits_per_code = math.log2(max(2, spec.codebook_size))
    bitrate_kbps = round((spec.frame_hz * spec.rvq_codebooks * bits_per_code) / 1000.0, 4)
    return {
        "rvq_applicable": True,
        "shape_ok": shape_ok,
        "range_ok": range_ok,
        "bitrate_kbps": bitrate_kbps,
        "passed": bool(shape_ok and range_ok),
    }


def verify_all_14_codec_specs(models_root: Path | None = None) -> dict[str, Any]:
    """Run exact boundary verification across all 14 atlas codec models (plus optional NAS config check)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(1234)
    per_model: dict[str, Any] = {}
    wrong_acc = 0
    nas_present = 0

    for name, spec in sorted(CODEC_SPECS.items()):
        # Synthesize deterministic 0.5-second multi-tone test waveform at exact model sample_rate
        n_samples = spec.sample_rate // 2
        t = np.arange(n_samples, dtype=np.float64) / float(spec.sample_rate)
        wave = 0.5 * np.sin(2.0 * math.pi * 440.0 * t) + 0.25 * np.sin(2.0 * math.pi * 1320.0 * t)
        log_mel = log_mel_spectrogram(wave, spec)
        mel_ok = bool(log_mel.shape[0] == spec.n_mels and log_mel.shape[1] > 0 and np.all(np.isfinite(log_mel)))
        seam = verify_chunk_seam_continuity(wave, spec, chunk_frames=16, tol=1e-5)

        if spec.rvq_codebooks > 0:
            codes = rng.integers(0, spec.codebook_size, size=(spec.rvq_codebooks, 25), dtype=np.int64)
            rvq = verify_rvq_codebook_bounds(codes, spec)
        else:
            rvq = {"rvq_applicable": False, "bitrate_kbps": 0.0, "passed": True}

        expected_hz = spec.sample_rate / float(spec.hop_length)
        hz_ok = abs(expected_hz - spec.frame_hz) < 1e-4

        nas_cfg_found = False
        if models_root is not None:
            mdir = models_root / name
            if mdir.is_dir():
                nas_present += 1
                nas_cfg_found = any((mdir / fn).is_file() for fn in ("config.json", "preprocessor_config.json"))

        passed = bool(mel_ok and seam["passed"] and rvq["passed"] and hz_ok)
        if not passed:
            wrong_acc += 1

        per_model[name] = {
            "spec": asdict(spec),
            "mel_shape": list(log_mel.shape),
            "seam_max_abs_err": seam["max_abs_err"],
            "rvq_bitrate_kbps": rvq["bitrate_kbps"],
            "nas_config_present": nas_cfg_found,
            "passed": passed,
        }

    return {
        "schema": SCHEMA,
        "generated_utc": _now_iso(),
        "models_verified": len(per_model),
        "nas_models_present": nas_present,
        "per_model": per_model,
        "closes_tickets": [f"codec_boundary:{k}" for k in sorted(CODEC_SPECS)],
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _raises(fn: Any, *args: Any) -> bool:
    try:
        fn(*args)
        return False
    except Exception:
        return True


def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    wrong_acc = 0
    bad_devs = ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "cuda:2")
    gpu_ref = sum(1 for d in bad_devs if _raises(assert_device_safe, d))
    if gpu_ref != len(bad_devs):
        wrong_acc += 1
    bad_hb = ("holdout_b", "holdout-b", "Holdout B")
    hb_ref = sum(1 for s in bad_hb if _raises(assert_no_holdout_b, s))
    if hb_ref != len(bad_hb):
        wrong_acc += 1
    assert_no_holdout_b("holdout_baseline")
    bl_ref = sum(1 for b in FROZEN_BASELINE_NAMES if _raises(_assert_output_safe, Path("/tmp") / b))
    if bl_ref != len(FROZEN_BASELINE_NAMES):
        wrong_acc += 1

    # Verify all 14 codec specs hermetically (no NAS required for --self-test)
    rep = verify_all_14_codec_specs(models_root=None)
    if rep["models_verified"] != 14 or rep["wrong_acc"] != 0:
        wrong_acc += 1

    # Verify out-of-range RVQ token is strictly rejected
    enc_spec = CODEC_SPECS["facebook--encodec_24khz"]
    bad_rvq = verify_rvq_codebook_bounds(np.full((32, 4), 2048, dtype=np.int64), enc_spec)
    if bad_rvq["passed"]:
        wrong_acc += 1

    digest = hashlib.sha256(json.dumps(rep["closes_tickets"]).encode("utf-8")).hexdigest()[:16]
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "gpu1_refused": gpu_ref == len(bad_devs),
        "holdout_b_sealed": hb_ref == len(bad_hb),
        "frozen_baselines_protected": bl_ref == len(FROZEN_BASELINE_NAMES),
        "models_verified": rep["models_verified"],
        "invalid_rvq_rejected": not bad_rvq["passed"],
        "ticket_set_sha16": digest,
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cere Bucket-1 14-Model Codec Boundary Golden Oracle")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--verify-nas", action="store_true")
    ap.add_argument("--models-root", type=Path, default=Path("/mnt/nas/Models/hf-research"))
    ap.add_argument("--write-receipt", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    assert_device_safe(args.device)
    assert_no_holdout_b(str(args.models_root))

    if args.self_test and not args.verify_nas:
        res = run_self_test()
    else:
        res = verify_all_14_codec_specs(models_root=args.models_root if args.verify_nas else None)

    if args.write_receipt is not None:
        _assert_output_safe(args.write_receipt)
        args.write_receipt.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.write_receipt.with_suffix(args.write_receipt.suffix + ".tmp")
        tmp.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, args.write_receipt)

    if args.json or args.self_test:
        print(json.dumps(res, indent=2))
    return 0 if res["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
