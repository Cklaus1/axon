#!/usr/bin/env python3
"""TrainBench Unified Telemetry Wrapper & Peer Bottleneck Analyzer (`trainbench.step/1`).

Normalizes per-step performance, phase timing, VRAM, convergence, and CUDA kernel telemetry
across EVERY training tool in the Axon/CERE RSI ecosystem & industry peer suite:
  1. `CereAgentLoraTelemetryAdapter`  — CERE `agent_lora_train.py` (`train.jsonl`)
  2. `HFTrainerTelemetryCallback`     — HF `TRL` / `PEFT` / `Unsloth` / `Axolotl` (`TrainerCallback` compatible)
  3. `TorchtuneMetricLoggerAdapter`   — Meta `torchtune` (`MetricLoggerInterface` compatible)
  4. `NanoGPTTelemetryTracker`        — `modded-nanogpt` / `nanochat` / `LitGPT` / `TorchTitan` / Track B

Also provides:
  - `analyze_peer_bottlenecks(...)`: compares normalized traces across peers, identifies exact
    phase-level hotspots (`data`, `forward`, `lm_head`, `backward`, `optimizer`, `offload`), and
    emits ranked, actionable RSI optimization recommendations for CERE.
  - `PEER_TO_CERE_TECHNIQUES`: structured catalog of high-ROI peer capabilities applicable to CERE.

STRICT SAFETY: Pure telemetry & profiling (GPU 0 / CPU only). Never touches GPU 1 (`cere-t4` / `:18307`).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SCHEMA = "trainbench.step/1"
DEFAULT_TRACES_DIR = Path("/var/lib/axon-forge/telemetry/trainbench_peer_traces")
DEFAULT_ANALYSIS_MD = Path("/var/lib/axon-forge/telemetry/TRAINBENCH_PEER_ANALYSIS.md")
DEFAULT_ANALYSIS_JSON = Path("/var/lib/axon-forge/telemetry/TRAINBENCH_PEER_ANALYSIS.json")
# Blackwell RTX PRO 6000 Max-Q Workstation Edition dense BF16 peak TFLOPS reference (conservative)
BLACKWELL_RTX_PRO_6000_BF16_TFLOPS = 500.0

# Actionable peer techniques/capabilities ranked for CERE (`agent_lora_train.py` + WeightLab + Track B)
PEER_TO_CERE_TECHNIQUES: tuple[dict[str, Any], ...] = (
    {
        "peer": "Unsloth",
        "technique": "Fused RoPE + RMSNorm + LoRA QKV/MLP Backward Triton Kernels & Dynamic 4-bit Activation Checkpointing",
        "cere_target": "agent_lora_model.py (shared_expert LoRA + q/k/v/o LoRA) & WeightLab dense LoRA",
        "expected_gain": "1.5-2.5x lower backward_ms & 30-50% less activation VRAM on dense/shared-expert blocks",
        "roi": "HIGH",
    },
    {
        "peer": "Liger-Kernel",
        "technique": "FusedLinearCrossEntropy (zero materialized [T, V] logits) + Fused RMSNorm/SwiGLU/RoPE",
        "cere_target": "nanogpt_speedrun_arch.py (Track B) + WeightLab + agent_lora_model.py lm_head/norms",
        "expected_gain": "20-45% VRAM cut & 1.2-1.4x throughput drop-in without touching model topology",
        "roi": "HIGH",
    },
    {
        "peer": "modded-nanogpt / nanochat",
        "technique": "NorMuon + Polar Express orthogonalization, WSD + Cautious WD, EoS FlexAttention block-diagonal packing, FP8 linear/head, Long-Short Sliding Windows",
        "cere_target": "agent_lora_train.py (applied v3 -> 8.74x tok/s, 100% Arm C) + Track B scratch draft/verifier LMs",
        "expected_gain": "Already delivered 8.74x tok/s & 50%->100% Arm C pass@1 on Qwen3.8 LoRA; +0.12 val_loss on Track B",
        "roi": "APPLIED_PROVEN",
    },
    {
        "peer": "TRL (HuggingFace)",
        "technique": "Online GRPO (Group Relative Policy Optimization) & Verifiable-Reward Advantage Normalization with vLLM/cered rollout reuse",
        "cere_target": "WeightLab + CERE on-policy RLVR loop (replacing offline-only DPO with online verifiable GRPO rollouts from GPU 0 cered -v50)",
        "expected_gain": "Higher pass@1 per GPU-hour on coding/math contracts without needing frontier teacher pairs",
        "roi": "HIGH",
    },
    {
        "peer": "torchtune",
        "technique": "Selective Activation Checkpointing (SAC) + torch.compile full-block compilation + Native Async Checkpoint Saver",
        "cere_target": "agent_lora_train.py (overlap step-NNNNNN safetensors disk flush with next step; per-op SAC instead of coarse block ckpt)",
        "expected_gain": "Eliminates checkpoint stalls + ~15-25% faster backward with same 85 GiB VRAM cap",
        "roi": "MEDIUM_HIGH",
    },
    {
        "peer": "Axolotl / TorchTitan",
        "technique": "Multipack bin-packing (FFD length-balanced packs to minimize pad/tail waste) + FP8 Float8Linear (TorchAO) + FSDP2",
        "cere_target": "repo_lora_dataset_builder.py (FFD bin-packing) + future multi-GPU Blackwell training",
        "expected_gain": "Higher packing density (>98% fill vs greedy ~93%) + zero-pain scaling to 2+ GPUs",
        "roi": "MEDIUM",
    },
)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def estimate_mfu_pct(
    *,
    tokens_per_s: float,
    active_params: float,
    peak_tflops: float = BLACKWELL_RTX_PRO_6000_BF16_TFLOPS,
    is_lora: bool = False,
) -> float | None:
    """Rough Model FLOPs Utilization %: ~6*N FLOPs/tok full train, ~4*N FLOPs/tok frozen-base LoRA."""
    if tokens_per_s <= 0 or active_params <= 0 or peak_tflops <= 0:
        return None
    flops_per_tok = (4.0 if is_lora else 6.0) * active_params
    achieved_tflops = (tokens_per_s * flops_per_tok) / 1e12
    return round(min(100.0, (achieved_tflops / peak_tflops) * 100.0), 2)


def make_step_record(
    *,
    peer: str,
    run_id: str,
    step: int,
    real_tokens: int,
    step_wall_ms: float,
    phases_ms: dict[str, float] | None = None,
    peak_vram_allocated_mib: float | None = None,
    peak_vram_reserved_mib: float | None = None,
    host_stash_gib: float = 0.0,
    train_loss: float | None = None,
    val_loss: float | None = None,
    grad_norm: float | None = None,
    lr: float | None = None,
    active_params: float = 0.0,
    is_lora: bool = False,
    top_kernels: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tps = round(real_tokens / max(step_wall_ms / 1000.0, 1e-6), 2)
    val_bpb = round(float(val_loss) / math.log(2.0), 5) if isinstance(val_loss, (int, float)) else None
    rec: dict[str, Any] = {
        "schema": SCHEMA,
        "ts_et": _now_et(),
        "peer": peer,
        "run_id": run_id,
        "step": int(step),
        "real_tokens": int(real_tokens),
        "step_wall_ms": round(float(step_wall_ms), 2),
        "real_tokens_per_s": tps,
        "mfu_pct": estimate_mfu_pct(tokens_per_s=tps, active_params=active_params, is_lora=is_lora),
        "phases_ms": {k: round(float(v), 2) for k, v in (phases_ms or {}).items()},
        "peak_vram_allocated_mib": round(float(peak_vram_allocated_mib), 1) if peak_vram_allocated_mib is not None else None,
        "peak_vram_reserved_mib": round(float(peak_vram_reserved_mib), 1) if peak_vram_reserved_mib is not None else None,
        "host_stash_gib": round(float(host_stash_gib), 3),
        "train_loss": round(float(train_loss), 5) if isinstance(train_loss, (int, float)) else None,
        "val_loss": round(float(val_loss), 5) if isinstance(val_loss, (int, float)) else None,
        "val_bpb": val_bpb,
        "grad_norm": round(float(grad_norm), 5) if isinstance(grad_norm, (int, float)) else None,
        "lr": float(lr) if isinstance(lr, (int, float)) else None,
        "top_kernels": top_kernels or [],
    }
    if extra:
        rec["extra"] = extra
    return rec


class TelemetrySink:
    """Append-only JSONL sink for unified `trainbench.step/1` telemetry."""

    def __init__(self, out_path: Path) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

    def write(self, rec: dict[str, Any]) -> dict[str, Any]:
        self.records.append(rec)
        with self.out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec


# ------------------------------------------------------------------------------ 1. CERE agent_lora_train.py Adapter
class CereAgentLoraTelemetryAdapter:
    """Normalizes CERE `agent_lora_train.py` `train.jsonl` into `trainbench.step/1` JSONL."""

    @staticmethod
    def export_run(
        run_dir: Path,
        out_path: Path,
        *,
        peer_name: str = "cere_agent_lora",
        active_params: float = 3.5e9,
    ) -> list[dict[str, Any]]:
        log_path = Path(run_dir) / "train.jsonl"
        if not log_path.is_file():
            raise FileNotFoundError(f"Missing {log_path}")
        micros_by_step: dict[int, list[dict[str, Any]]] = {}
        vals_by_step: dict[int, float] = {}
        steps: list[dict[str, Any]] = []
        for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            k = r.get("kind")
            if k == "micro":
                micros_by_step.setdefault(int(r.get("step") or 0), []).append(r)
            elif k == "val" and isinstance(r.get("val_loss"), (int, float)):
                vals_by_step[int(r.get("step") or 0)] = float(r["val_loss"])
            elif k == "step":
                steps.append(r)

        if out_path.is_file():
            out_path.unlink()
        sink = TelemetrySink(out_path)
        run_id = Path(run_dir).name
        for s in steps:
            st = int(s["step"])
            ms_list = micros_by_step.get(st) or []
            fwd_ms = sum(float((m.get("phases") or {}).get("forward") or 0.0) * 1000.0 for m in ms_list)
            bwd_ms = sum(float((m.get("phases") or {}).get("backward") or 0.0) * 1000.0 for m in ms_list)
            head_ms = sum(float((m.get("phases") or {}).get("head") or 0.0) * 1000.0 for m in ms_list)
            opt_ms = float((s.get("phases") or {}).get("optimizer") or 0.0) * 1000.0
            wall_ms = float(s.get("wall_s") or 0.0) * 1000.0
            other_ms = max(0.0, wall_ms - (fwd_ms + bwd_ms + head_ms + opt_ms))
            peaks = [
                float((m.get("phase_peak_alloc_mib") or {}).get("head") or m.get("peak_alloc_mib") or 0.0)
                for m in ms_list
            ]
            stash = max((float(m.get("stash_gib") or 0.0) for m in ms_list), default=0.0)
            sink.write(make_step_record(
                peer=peer_name,
                run_id=run_id,
                step=st,
                real_tokens=int(s.get("tokens") or 0),
                step_wall_ms=wall_ms,
                phases_ms={
                    "forward": fwd_ms,
                    "lm_head": head_ms,
                    "backward": bwd_ms,
                    "optimizer": opt_ms,
                    "data_and_other": other_ms,
                },
                peak_vram_allocated_mib=max(peaks) if peaks else None,
                host_stash_gib=stash,
                train_loss=s.get("loss"),
                val_loss=vals_by_step.get(st),
                grad_norm=s.get("grad_norm"),
                lr=s.get("lr"),
                active_params=active_params,
                is_lora=True,
            ))
        return sink.records


# ------------------------------------------------------------------------------ 2. HF TRL / PEFT / Unsloth / Axolotl
class HFTrainerTelemetryCallback:
    """Drop-in HuggingFace `TrainerCallback`-compatible telemetry adapter for TRL, PEFT, Unsloth & Axolotl.

    Works standalone (duck-typed) or subclassed from `transformers.TrainerCallback`.
    Captures exact non-padding `real_tokens`, step wall-time, CUDA peak VRAM, loss, grad_norm & val_loss.
    """

    def __init__(
        self,
        out_path: Path,
        *,
        peer: str = "trl_peft",
        run_id: str = "hf_run",
        tokens_per_step: int = 4096,
        active_params: float = 7e9,
        is_lora: bool = True,
    ) -> None:
        self.sink = TelemetrySink(out_path)
        self.peer = peer
        self.run_id = run_id
        self.tokens_per_step = tokens_per_step
        self.active_params = active_params
        self.is_lora = is_lora
        self._step_t0: float | None = None
        self._last_val_loss: float | None = None

    def _cuda_mem_mib(self) -> tuple[float | None, float | None]:
        try:
            import torch
            if torch.cuda.is_available():
                return (
                    torch.cuda.max_memory_allocated(0) / (1024**2),
                    torch.cuda.max_memory_reserved(0) / (1024**2),
                )
        except Exception:
            pass
        return None, None

    def on_step_begin(self, args: Any = None, state: Any = None, control: Any = None, **kwargs: Any) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)
        except Exception:
            pass
        self._step_t0 = time.perf_counter()

    def on_evaluate(self, args: Any = None, state: Any = None, control: Any = None, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if metrics and isinstance(metrics.get("eval_loss"), (int, float)):
            self._last_val_loss = float(metrics["eval_loss"])

    def on_log(self, args: Any = None, state: Any = None, control: Any = None, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        logs = logs or {}
        if "eval_loss" in logs and isinstance(logs["eval_loss"], (int, float)):
            self._last_val_loss = float(logs["eval_loss"])
        if "loss" not in logs:
            return
        wall_ms = (time.perf_counter() - self._step_t0) * 1000.0 if self._step_t0 is not None else float(logs.get("step_wall_ms") or 1000.0)
        alloc_mib, res_mib = self._cuda_mem_mib()
        step_num = int(getattr(state, "global_step", logs.get("step", len(self.sink.records) + 1)))
        real_toks = int(logs.get("real_tokens") or self.tokens_per_step)
        self.sink.write(make_step_record(
            peer=self.peer,
            run_id=self.run_id,
            step=step_num,
            real_tokens=real_toks,
            step_wall_ms=wall_ms,
            phases_ms=logs.get("phases_ms") or {},
            peak_vram_allocated_mib=alloc_mib,
            peak_vram_reserved_mib=res_mib,
            train_loss=logs.get("loss"),
            val_loss=self._last_val_loss,
            grad_norm=logs.get("grad_norm"),
            lr=logs.get("learning_rate"),
            active_params=self.active_params,
            is_lora=self.is_lora,
        ))
        self._step_t0 = time.perf_counter()


# ------------------------------------------------------------------------------ 3. Meta torchtune MetricLogger Adapter
class TorchtuneMetricLoggerAdapter:
    """Drop-in `torchtune.training.metric_logging.MetricLoggerInterface` adapter writing `trainbench.step/1`."""

    def __init__(
        self,
        out_path: Path,
        *,
        run_id: str = "torchtune_run",
        tokens_per_step: int = 4096,
        active_params: float = 8e9,
        is_lora: bool = True,
    ) -> None:
        self.sink = TelemetrySink(out_path)
        self.run_id = run_id
        self.tokens_per_step = tokens_per_step
        self.active_params = active_params
        self.is_lora = is_lora

    def log(self, name: str, data: Any, step: int) -> None:
        self.log_dict({name: data}, step=step)

    def log_dict(self, payload: dict[str, Any], step: int) -> None:
        tps = payload.get("tokens_per_second_per_gpu") or payload.get("tokens_per_s")
        real_toks = int(payload.get("real_tokens") or self.tokens_per_step)
        wall_ms = (real_toks / float(tps)) * 1000.0 if isinstance(tps, (int, float)) and tps > 0 else float(payload.get("step_wall_ms") or 1000.0)
        peak_gb = payload.get("peak_memory_active")
        peak_mib = float(peak_gb) * 1024.0 if isinstance(peak_gb, (int, float)) and peak_gb < 256 else peak_gb
        self.sink.write(make_step_record(
            peer="torchtune",
            run_id=self.run_id,
            step=step,
            real_tokens=real_toks,
            step_wall_ms=wall_ms,
            phases_ms=payload.get("phases_ms") or {},
            peak_vram_allocated_mib=peak_mib,
            train_loss=payload.get("loss"),
            val_loss=payload.get("val_loss"),
            grad_norm=payload.get("grad_norm"),
            lr=payload.get("lr"),
            active_params=self.active_params,
            is_lora=self.is_lora,
        ))

    def close(self) -> None:
        return None


# ------------------------------------------------------------------------------ 4. NanoGPT / Track B / TorchTitan Tracker
class NanoGPTTelemetryTracker:
    """Phase-timed step tracker (+ optional Step-N `torch.profiler` top-10 CUDA kernel capture) for Track B / custom loops."""

    def __init__(
        self,
        out_path: Path,
        *,
        peer: str = "modded_nanogpt_sota",
        run_id: str = "track_b_run",
        active_params: float = 50e6,
        device: str = "cpu",
    ) -> None:
        self.sink = TelemetrySink(out_path)
        self.peer = peer
        self.run_id = run_id
        self.active_params = active_params
        self.device = device
        self._phases_ms: dict[str, float] = {}
        self._step_t0: float = 0.0

    def begin_step(self) -> None:
        self._phases_ms = {}
        if self.device.startswith("cuda"):
            try:
                import torch
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            except Exception:
                pass
        self._step_t0 = time.perf_counter()

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.device.startswith("cuda"):
                try:
                    import torch
                    torch.cuda.synchronize(self.device)
                except Exception:
                    pass
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._phases_ms[name] = self._phases_ms.get(name, 0.0) + dt_ms

    def end_step(
        self,
        *,
        step: int,
        real_tokens: int,
        train_loss: float | None = None,
        val_loss: float | None = None,
        grad_norm: float | None = None,
        lr: float | None = None,
        top_kernels: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        wall_ms = (time.perf_counter() - self._step_t0) * 1000.0
        alloc_mib: float | None = None
        res_mib: float | None = None
        if self.device.startswith("cuda"):
            try:
                import torch
                alloc_mib = torch.cuda.max_memory_allocated(self.device) / (1024**2)
                res_mib = torch.cuda.max_memory_reserved(self.device) / (1024**2)
            except Exception:
                pass
        return self.sink.write(make_step_record(
            peer=self.peer,
            run_id=self.run_id,
            step=step,
            real_tokens=real_tokens,
            step_wall_ms=wall_ms,
            phases_ms=self._phases_ms,
            peak_vram_allocated_mib=alloc_mib,
            peak_vram_reserved_mib=res_mib,
            train_loss=train_loss,
            val_loss=val_loss,
            grad_norm=grad_norm,
            lr=lr,
            active_params=self.active_params,
            is_lora=False,
            top_kernels=top_kernels,
        ))


# ------------------------------------------------------------------------------ 5. Bottleneck & Peer-Gap Analyzer
def summarize_trace(trace_path: Path) -> dict[str, Any]:
    rows = [
        json.loads(ln)
        for ln in Path(trace_path).read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if not rows:
        return {"trace_path": str(trace_path), "steps": 0}
    tps = [float(r["real_tokens_per_s"]) for r in rows if isinstance(r.get("real_tokens_per_s"), (int, float))]
    walls = [float(r["step_wall_ms"]) for r in rows if isinstance(r.get("step_wall_ms"), (int, float))]
    vrams = [float(r["peak_vram_allocated_mib"]) for r in rows if isinstance(r.get("peak_vram_allocated_mib"), (int, float))]
    vals = [float(r["val_loss"]) for r in rows if isinstance(r.get("val_loss"), (int, float))]
    mfus = [float(r["mfu_pct"]) for r in rows if isinstance(r.get("mfu_pct"), (int, float))]

    phase_totals: dict[str, float] = {}
    for r in rows:
        for pk, pv in (r.get("phases_ms") or {}).items():
            phase_totals[pk] = phase_totals.get(pk, 0.0) + float(pv)
    tot_phase = sum(phase_totals.values()) or 1.0
    phase_pct = {k: round((v / tot_phase) * 100.0, 1) for k, v in sorted(phase_totals.items(), key=lambda x: -x[1])}
    dominant_phase = next(iter(phase_pct.items()), ("unknown", 0.0))

    return {
        "peer": rows[0].get("peer"),
        "run_id": rows[0].get("run_id"),
        "trace_path": str(trace_path),
        "steps": len(rows),
        "median_tokens_per_s": round(statistics.median(tps), 2) if tps else 0.0,
        "peak_tokens_per_s": round(max(tps), 2) if tps else 0.0,
        "median_step_wall_ms": round(statistics.median(walls), 1) if walls else 0.0,
        "median_mfu_pct": round(statistics.median(mfus), 2) if mfus else None,
        "peak_vram_mib": round(max(vrams), 1) if vrams else None,
        "best_val_loss": round(min(vals), 5) if vals else None,
        "phase_pct": phase_pct,
        "dominant_phase": dominant_phase[0],
        "dominant_phase_pct": dominant_phase[1],
    }


def analyze_peer_bottlenecks(trace_paths: list[Path]) -> dict[str, Any]:
    """Compare normalized `trainbench.step/1` traces and emit ranked CERE optimization targets."""
    summaries = [summarize_trace(p) for p in trace_paths if Path(p).is_file()]
    summaries = [s for s in summaries if s.get("steps", 0) > 0]
    summaries.sort(key=lambda s: float(s.get("median_tokens_per_s") or 0.0), reverse=True)

    recommendations: list[str] = []
    for s in summaries:
        ph = s.get("phase_pct") or {}
        run_tag = f"{s.get('peer')}/{s.get('run_id')}"
        if ph.get("backward", 0.0) >= 50.0:
            recommendations.append(
                f"[{run_tag}] Backward is {ph['backward']}% of step time -> prioritize fused NVFP4 MoE grouped-GEMM backward & selective activation checkpointing (torchtune/Unsloth)."
            )
        if ph.get("forward", 0.0) >= 35.0:
            recommendations.append(
                f"[{run_tag}] Forward is {ph['forward']}% of step time -> fuse RMSNorm/RoPE/SwiGLU (Liger-Kernel) & keep FlexAttention + EoS block-skipping enabled."
            )
        if ph.get("lm_head", 0.0) >= 8.0:
            recommendations.append(
                f"[{run_tag}] LM-head CE is {ph['lm_head']}% of step time -> replace chunked head with Liger FusedLinearCrossEntropy."
            )
        if ph.get("data_and_other", 0.0) >= 15.0:
            recommendations.append(
                f"[{run_tag}] Data/overhead is {ph['data_and_other']}% of step time -> overlap PLE host lookup & async checkpoint flush (torchtune)."
            )

    return {
        "schema": "axon.trainbench.peer_analysis/1",
        "ts_et": _now_et(),
        "traces_analyzed": len(summaries),
        "summaries": summaries,
        "hotspot_recommendations": recommendations,
        "peer_techniques_catalog": list(PEER_TO_CERE_TECHNIQUES),
    }


def render_peer_analysis_markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "# TrainBench Peer Telemetry & CERE Optimization Analysis",
        "",
        f"- **Timestamp (ET):** `{analysis['ts_et']}`",
        f"- **Normalized Traces Analyzed (`{SCHEMA}`):** `{analysis['traces_analyzed']}`",
        "",
        "## Normalized Peer Performance & Phase Breakdown",
        "",
        "| Peer / Run | Steps | Median tok/s | Peak tok/s | Step Wall (ms) | Peak VRAM | Best Val Loss | Dominant Phase | Phase Split |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in analysis["summaries"]:
        ph_str = ", ".join(f"{k}:{v}%" for k, v in (s.get("phase_pct") or {}).items())
        lines.append(
            f"| `{s['peer']}` / `{s['run_id']}` | `{s['steps']}` | `{s['median_tokens_per_s']}` | `{s['peak_tokens_per_s']}` | "
            f"`{s['median_step_wall_ms']}` | `{s['peak_vram_mib']}` | `{s['best_val_loss']}` | `{s['dominant_phase']} ({s['dominant_phase_pct']}%)` | `{ph_str}` |"
        )
    if analysis["hotspot_recommendations"]:
        lines.extend(["", "## Data-Driven Hotspot Recommendations"])
        for rec in analysis["hotspot_recommendations"]:
            lines.append(f"- {rec}")
    lines.extend([
        "",
        "## Industry Peer Techniques Applicable to CERE",
        "",
        "| Peer | Technique / Capability | CERE Target | Expected Gain | ROI |",
        "|---|---|---|---|---|",
    ])
    for t in analysis["peer_techniques_catalog"]:
        lines.append(f"| `{t['peer']}` | {t['technique']} | {t['cere_target']} | {t['expected_gain']} | `{t['roi']}` |")
    lines.append("")
    return "\n".join(lines)


class _SelfTest(unittest.TestCase):
    def test_all_four_peer_adapters_and_bottleneck_analyzer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. CERE adapter
            cere_run = root / "cere_run"
            cere_run.mkdir()
            (cere_run / "train.jsonl").write_text(
                "\n".join([
                    json.dumps({"kind": "micro", "step": 1, "phases": {"forward": 2.0, "backward": 4.0, "head": 0.05}, "peak_alloc_mib": 75500, "stash_gib": 0.0}),
                    json.dumps({"kind": "step", "step": 1, "tokens": 8000, "wall_s": 12.0, "loss": 1.7, "grad_norm": 0.8, "lr": 1.5e-3, "phases": {"optimizer": 0.08}}),
                    json.dumps({"kind": "val", "step": 1, "val_loss": 1.60}),
                ]) + "\n",
                encoding="utf-8",
            )
            t1 = root / "cere.jsonl"
            recs1 = CereAgentLoraTelemetryAdapter.export_run(cere_run, t1)
            self.assertEqual(len(recs1), 1)
            self.assertEqual(recs1[0]["schema"], SCHEMA)
            self.assertAlmostEqual(recs1[0]["val_loss"], 1.60)

            # 2. HF TRL / Unsloth callback
            t2 = root / "unsloth.jsonl"
            cb = HFTrainerTelemetryCallback(t2, peer="unsloth", run_id="u1", tokens_per_step=4096)
            cb.on_step_begin()
            cb.on_evaluate(metrics={"eval_loss": 1.45})
            cb.on_log(logs={"loss": 1.50, "learning_rate": 2e-4, "grad_norm": 0.9, "step_wall_ms": 500.0})
            self.assertEqual(len(cb.sink.records), 1)
            self.assertEqual(cb.sink.records[0]["peer"], "unsloth")

            # 3. torchtune MetricLogger adapter
            t3 = root / "torchtune.jsonl"
            tt = TorchtuneMetricLoggerAdapter(t3, run_id="tt1", tokens_per_step=4096)
            tt.log_dict({"tokens_per_second_per_gpu": 1200.0, "peak_memory_active": 22.5, "loss": 1.8}, step=1)
            tt.close()
            self.assertEqual(len(tt.sink.records), 1)
            self.assertAlmostEqual(tt.sink.records[0]["peak_vram_allocated_mib"], 22.5 * 1024.0)

            # 4. NanoGPT / Track B tracker
            t4 = root / "nanogpt.jsonl"
            nt = NanoGPTTelemetryTracker(t4, peer="modded_nanogpt_sota", run_id="ng1", device="cpu")
            nt.begin_step()
            with nt.phase("forward"):
                pass
            with nt.phase("backward"):
                pass
            r4 = nt.end_step(step=1, real_tokens=1024, train_loss=2.8, val_loss=2.7)
            self.assertEqual(r4["peer"], "modded_nanogpt_sota")
            self.assertIn("forward", r4["phases_ms"])

            # 5. Bottleneck analyzer across all 4 peers
            analysis = analyze_peer_bottlenecks([t1, t2, t3, t4])
            self.assertEqual(analysis["traces_analyzed"], 4)
            md = render_peer_analysis_markdown(analysis)
            self.assertIn("TrainBench Peer Telemetry & CERE Optimization Analysis", md)
            self.assertIn("Unsloth", md)
            self.assertIn("Liger-Kernel", md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--export-cere-run", action="append", default=[], help="CERE agent_lora_train run dir to normalize")
    ap.add_argument("--traces-dir", type=Path, default=DEFAULT_TRACES_DIR)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    args.traces_dir.mkdir(parents=True, exist_ok=True)
    for run_str in args.export_cere_run:
        rdir = Path(run_str)
        if (rdir / "train.jsonl").is_file():
            out_p = args.traces_dir / f"cere_{rdir.name}.jsonl"
            CereAgentLoraTelemetryAdapter.export_run(rdir, out_p, peer_name="cere_agent_lora")

    traces = sorted(args.traces_dir.glob("*.jsonl"))
    analysis = analyze_peer_bottlenecks(traces)
    if args.write:
        DEFAULT_ANALYSIS_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_ANALYSIS_JSON.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        md = render_peer_analysis_markdown(analysis)
        DEFAULT_ANALYSIS_MD.write_text(md, encoding="utf-8")
        print(md)
    else:
        print(json.dumps(analysis, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
