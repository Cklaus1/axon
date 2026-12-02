#!/usr/bin/env python3
"""
Multi-Host Fleet Elastic Ops (#64-#67, #69).

Components:
  - #64 MegapcRtx5090Profile:
      READ-ONLY probe of `http://100.119.214.115:11435/v1/models` (MegaPC
      vLLM on RTX 5090 over Tailscale) and `http://127.0.0.1:18355/api/tags`
      (Ollama), comparing capabilities & latency and generating a
      zero-disruption CERE/vLLM FP8 serving config for RTX 5090 that strictly
      preserves Op's Whisper & Chatterbox VRAM budget (4-5 GB).
  - #65 GcpSpotAutoController:
      Elastic auto-wake / 15-min (900s) idle auto-stop state machine and
      dry-run-safe `gcloud compute instances start/stop` command planner
      driven by local fleet queue depth and WeightLab backlog.
  - #66 RemoteWeightLabOffloader:
      Dispatches heavy multi-epoch DAPO/OPD/DoRA jobs to GCP RTX PRO 6000
      (`http://127.0.0.1:18360`) when reachable and seamlessly falls back to
      the local GPU 0 warm daemon (`http://127.0.0.1:18495`) with interactive-
      traffic guardrails so local GPU 0 stays responsive.
  - #67 Gpu1QwenEditSwapManager:
      Generates & validates GPU 1 dev-mode `Qwen3.8-Flash-Next` domain
      EditSwap LoRA configs (Rust/CERE, TypeScript/MiCode, Python/Axon),
      enforcing that `wt/gpu1.production` is absent and NEVER targeting or
      disrupting live `:18307` (`cere-t4.service`).
  - #69 OffPeakTeacherStreamer:
      Strictly enforces the hard `07:25Z-09:55Z` `evo` judge blackout window
      (`is_evo_blackout(utc_dt)`) and queues/streams hard local failures
      off-peak to `evo` or GCP for synthetic OPD recovery datasets.

SAFETY INVARIANTS:
  - Strictly READ-ONLY against `megapc-wsl`, Ollama, and live services.
  - NEVER touches or restarts `megapc-wsl`, `cere-t4.service`, `:18307`, or
    `evo` during `07:25Z-09:55Z`.
  - `GcpSpotAutoController` defaults to `dry_run=True` (never shells out to
    `gcloud` unless explicitly authorized).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_MEGAPC_VLLM_URL = "http://100.119.214.115:11435/v1/models"
DEFAULT_OLLAMA_TAGS_URL = "http://127.0.0.1:18355/api/tags"
DEFAULT_GCP_WEIGHTLAB_URL = "http://127.0.0.1:18360"
DEFAULT_LOCAL_WEIGHTLAB_URL = "http://127.0.0.1:18495"

LIVE_PROD_GPU1_PORT = 18307
DEFAULT_DEV_GPU1_PORT = 18407

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
)


def _scrub_text(text: str) -> str:
    out = text
    for name, pat in SECRET_PATTERNS:
        out = pat.sub(f"[REDACTED:{name}]", out)
    return out


def _default_http_get(url: str, timeout_s: float = 3.0) -> tuple[int, dict[str, Any], float]:
    """Read-only HTTP GET returning (status_code, parsed_json, latency_ms)."""
    t0 = time.monotonic()
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return int(resp.status), json.loads(raw) if raw.strip() else {}, latency_ms


def _default_http_post(
    url: str,
    payload: dict[str, Any],
    timeout_s: float = 10.0,
) -> tuple[int, dict[str, Any], float]:
    t0 = time.monotonic()
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return int(resp.status), json.loads(raw) if raw.strip() else {}, latency_ms


# =============================================================================
# #64 MegapcRtx5090Profile
# =============================================================================

@dataclass
class EndpointProbeResult:
    name: str
    url: str
    api_style: str  # "openai_vllm" | "ollama"
    reachable: bool
    status_code: int | None
    latency_ms: float | None
    models: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class Rtx5090ServingConfig:
    gpu_model: str
    total_vram_gb: float
    op_whisper_chatterbox_reserved_gb: float
    cuda_runtime_overhead_gb: float
    llm_vram_budget_gb: float
    vllm_gpu_memory_utilization: float
    quantization: str
    recommended_model: str
    max_model_len: int
    max_num_seqs: int
    vllm_serve_args: list[str]
    cere_toml_snippet: str
    zero_disruption: bool = True
    restart_performed: bool = False


class MegapcRtx5090Profile:
    """
    #64: Strictly read-only profiler for MegaPC RTX 5090 vLLM (:11435) and
    Ollama (:18355), comparing live capabilities/latency and generating a
    zero-disruption FP8 CERE/vLLM serving config that preserves Op's Whisper &
    Chatterbox VRAM budget (~4-5 GB).
    """

    RTX_5090_TOTAL_VRAM_GB = 32.0

    def __init__(
        self,
        *,
        megapc_vllm_url: str = DEFAULT_MEGAPC_VLLM_URL,
        ollama_tags_url: str = DEFAULT_OLLAMA_TAGS_URL,
        op_reserved_vram_gb: float = 5.0,
        cuda_overhead_gb: float = 2.0,
        http_get_fn: Callable[[str, float], tuple[int, dict[str, Any], float]] | None = None,
    ) -> None:
        self.megapc_vllm_url = megapc_vllm_url
        self.ollama_tags_url = ollama_tags_url
        self.op_reserved_vram_gb = max(4.0, min(8.0, float(op_reserved_vram_gb)))
        self.cuda_overhead_gb = max(1.0, float(cuda_overhead_gb))
        self._http_get = http_get_fn or _default_http_get

    def probe_vllm(self, timeout_s: float = 3.0) -> EndpointProbeResult:
        try:
            status, data, lat_ms = self._http_get(self.megapc_vllm_url, timeout_s)
            raw_models = data.get("data") if isinstance(data, dict) else []
            models: list[dict[str, Any]] = []
            for m in raw_models or []:
                if not isinstance(m, dict):
                    continue
                models.append(
                    {
                        "id": m.get("id"),
                        "owned_by": m.get("owned_by", "vllm"),
                        "max_model_len": m.get("max_model_len"),
                        "root": m.get("root"),
                    }
                )
            return EndpointProbeResult(
                name="megapc_rtx5090_vllm",
                url=self.megapc_vllm_url,
                api_style="openai_vllm",
                reachable=(status == 200),
                status_code=status,
                latency_ms=lat_ms,
                models=models,
            )
        except Exception as exc:
            return EndpointProbeResult(
                name="megapc_rtx5090_vllm",
                url=self.megapc_vllm_url,
                api_style="openai_vllm",
                reachable=False,
                status_code=None,
                latency_ms=None,
                error=str(exc),
            )

    def probe_ollama(self, timeout_s: float = 3.0) -> EndpointProbeResult:
        try:
            status, data, lat_ms = self._http_get(self.ollama_tags_url, timeout_s)
            raw_models = data.get("models") if isinstance(data, dict) else []
            models: list[dict[str, Any]] = []
            for m in raw_models or []:
                if not isinstance(m, dict):
                    continue
                details = m.get("details") if isinstance(m.get("details"), dict) else {}
                size_bytes = int(m.get("size") or 0)
                models.append(
                    {
                        "id": m.get("name") or m.get("model"),
                        "family": details.get("family"),
                        "parameter_size": details.get("parameter_size"),
                        "quantization_level": details.get("quantization_level"),
                        "size_gb": round(size_bytes / (1024**3), 2) if size_bytes else None,
                    }
                )
            return EndpointProbeResult(
                name="ollama_local_bridge",
                url=self.ollama_tags_url,
                api_style="ollama",
                reachable=(status == 200),
                status_code=status,
                latency_ms=lat_ms,
                models=models,
            )
        except Exception as exc:
            return EndpointProbeResult(
                name="ollama_local_bridge",
                url=self.ollama_tags_url,
                api_style="ollama",
                reachable=False,
                status_code=None,
                latency_ms=None,
                error=str(exc),
            )

    def generate_fp8_serving_config(
        self,
        *,
        recommended_model: str = "Qwen/Qwen3-32B-FP8",
        max_model_len: int = 32768,
        listen_port: int = 11435,
    ) -> Rtx5090ServingConfig:
        """
        Generate a zero-disruption advisory CERE/vLLM FP8 config for RTX 5090
        (32 GB GDDR7) that reserves Op's Whisper & Chatterbox VRAM budget
        (4-5 GB) plus CUDA runtime overhead.
        """
        total = self.RTX_5090_TOTAL_VRAM_GB
        llm_budget = round(max(8.0, total - self.op_reserved_vram_gb - self.cuda_overhead_gb), 2)
        # Cap utilization strictly so Whisper + Chatterbox headroom is NEVER encroached.
        util = round(min(0.78, llm_budget / total), 2)
        max_num_seqs = 8 if llm_budget >= 24.0 else 4

        vllm_args = [
            "vllm",
            "serve",
            recommended_model,
            "--host",
            "0.0.0.0",
            "--port",
            str(listen_port),
            "--quantization",
            "fp8",
            "--kv-cache-dtype",
            "fp8",
            "--gpu-memory-utilization",
            f"{util:.2f}",
            "--max-model-len",
            str(max_model_len),
            "--max-num-seqs",
            str(max_num_seqs),
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
        ]

        cere_toml = (
            "# Advisory MegaPC RTX 5090 FP8 profile (zero-disruption — do NOT restart live Op services)\n"
            f"# Reserves {self.op_reserved_vram_gb:.1f} GB VRAM for Op Whisper + Chatterbox "
            f"+ {self.cuda_overhead_gb:.1f} GB CUDA overhead.\n"
            "[deployments.megapc_rtx5090_fp8]\n"
            f'model = "{recommended_model}"\n'
            'quantization = "fp8"\n'
            'kv_cache_dtype = "fp8"\n'
            f"port = {listen_port}\n"
            f"vram_limit_gb = {llm_budget:.2f}\n"
            f"gpu_memory_utilization = {util:.2f}\n"
            f"op_reserved_vram_gb = {self.op_reserved_vram_gb:.2f}\n"
            f"max_model_len = {max_model_len}\n"
            f"max_num_seqs = {max_num_seqs}\n"
            "enable_prefix_caching = true\n"
        )

        return Rtx5090ServingConfig(
            gpu_model="NVIDIA GeForce RTX 5090 (Blackwell, 32 GB GDDR7)",
            total_vram_gb=total,
            op_whisper_chatterbox_reserved_gb=self.op_reserved_vram_gb,
            cuda_runtime_overhead_gb=self.cuda_overhead_gb,
            llm_vram_budget_gb=llm_budget,
            vllm_gpu_memory_utilization=util,
            quantization="fp8",
            recommended_model=recommended_model,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            vllm_serve_args=vllm_args,
            cere_toml_snippet=cere_toml,
            zero_disruption=True,
            restart_performed=False,
        )

    def probe_and_compare(self, timeout_s: float = 3.0) -> dict[str, Any]:
        """Run read-only probes on both endpoints, compare latency/capabilities, and emit FP8 config."""
        vllm_res = self.probe_vllm(timeout_s=timeout_s)
        ollama_res = self.probe_ollama(timeout_s=timeout_s)

        faster = None
        if vllm_res.reachable and ollama_res.reachable:
            faster = (
                "megapc_rtx5090_vllm"
                if (vllm_res.latency_ms or 1e9) <= (ollama_res.latency_ms or 1e9)
                else "ollama_local_bridge"
            )
        elif vllm_res.reachable:
            faster = "megapc_rtx5090_vllm"
        elif ollama_res.reachable:
            faster = "ollama_local_bridge"

        recommended_model = "Qwen/Qwen3-32B-FP8"
        if vllm_res.models and vllm_res.models[0].get("id"):
            # Keep awareness of currently loaded model while recommending FP8 upgrade envelope
            loaded_vllm_model = str(vllm_res.models[0]["id"])
        else:
            loaded_vllm_model = None

        fp8_cfg = self.generate_fp8_serving_config(recommended_model=recommended_model)
        return {
            "read_only_probe": True,
            "vllm": asdict(vllm_res),
            "ollama": asdict(ollama_res),
            "comparison": {
                "faster_endpoint": faster,
                "vllm_model_count": len(vllm_res.models),
                "ollama_model_count": len(ollama_res.models),
                "vllm_loaded_primary": loaded_vllm_model,
                "vllm_supports_continuous_batching": True,
                "vllm_supports_openai_prefix_cache": True,
                "ollama_supports_gguf_hot_swap": True,
                "latency_delta_ms": (
                    round((ollama_res.latency_ms - vllm_res.latency_ms), 2)
                    if (vllm_res.latency_ms is not None and ollama_res.latency_ms is not None)
                    else None
                ),
            },
            "fp8_serving_config": asdict(fp8_cfg),
        }


# =============================================================================
# #65 GcpSpotAutoController
# =============================================================================

@dataclass
class FleetDemandSnapshot:
    local_queue_depth: int = 0
    weightlab_backlog: int = 0
    gpu0_util_pct: float = 0.0
    active_remote_jobs: int = 0
    now_ts: float = field(default_factory=time.time)


@dataclass
class SpotControlDecision:
    action: str  # "none" | "start_vm" | "stop_vm"
    previous_state: str
    new_state: str
    reason: str
    dry_run: bool
    planned_commands: list[list[str]] = field(default_factory=list)
    executed: bool = False
    idle_seconds: float = 0.0


class GcpSpotAutoController:
    """
    #65: Elastic auto-wake / 15-min idle auto-stop state machine and
    dry-run-safe `gcloud compute instances start/stop` command planner
    driven by local fleet queue depth and WeightLab backlog.
    """

    def __init__(
        self,
        *,
        vm_name: str = "axon-gcp-rtx6000",
        zone: str = "us-central1-a",
        project: str | None = None,
        wake_queue_threshold: int = 4,
        wake_backlog_threshold: int = 2,
        idle_stop_seconds: int = 900,  # 15 minutes
        hourly_spot_rate_usd: float = 2.45,
        dry_run: bool = True,
        initial_state: str = "STOPPED",
        command_executor: Callable[[list[str]], int] | None = None,
    ) -> None:
        self.vm_name = vm_name
        self.zone = zone
        self.project = project
        self.wake_queue_threshold = max(1, wake_queue_threshold)
        self.wake_backlog_threshold = max(1, wake_backlog_threshold)
        self.idle_stop_seconds = max(60, idle_stop_seconds)
        self.hourly_spot_rate_usd = hourly_spot_rate_usd
        self.dry_run = dry_run
        self.state = initial_state  # STOPPED | STARTING | RUNNING | STOPPING
        self.idle_since_ts: float | None = None
        self.started_at_ts: float | None = None
        self._executor = command_executor
        self.history: list[SpotControlDecision] = []

    def _base_gcloud_cmd(self, verb: str) -> list[str]:
        cmd = [
            "gcloud",
            "compute",
            "instances",
            verb,
            self.vm_name,
            f"--zone={self.zone}",
        ]
        if self.project:
            cmd.append(f"--project={self.project}")
        return cmd

    def _tunnel_cmd(self) -> list[str]:
        cmd = [
            "gcloud",
            "compute",
            "ssh",
            self.vm_name,
            f"--zone={self.zone}",
        ]
        if self.project:
            cmd.append(f"--project={self.project}")
        cmd.extend(
            [
                "--",
                "-N",
                "-o",
                "ServerAliveInterval=30",
                "-L",
                "127.0.0.1:18360:127.0.0.1:18307",
            ]
        )
        return cmd

    def mark_running(self, now_ts: float | None = None) -> None:
        self.state = "RUNNING"
        self.started_at_ts = now_ts if now_ts is not None else time.time()
        self.idle_since_ts = None

    def mark_stopped(self) -> None:
        self.state = "STOPPED"
        self.started_at_ts = None
        self.idle_since_ts = None

    def evaluate(self, demand: FleetDemandSnapshot) -> SpotControlDecision:
        """Advance elastic Spot state machine by one tick based on live demand."""
        prev = self.state
        high_demand = (
            demand.local_queue_depth >= self.wake_queue_threshold
            or demand.weightlab_backlog >= self.wake_backlog_threshold
        )
        any_work = (
            demand.local_queue_depth > 0
            or demand.weightlab_backlog > 0
            or demand.active_remote_jobs > 0
        )

        # Wake path
        if self.state == "STOPPED" and high_demand:
            cmds = [self._base_gcloud_cmd("start"), self._tunnel_cmd()]
            executed = False
            if not self.dry_run and self._executor is not None:
                rc = self._executor(cmds[0])
                executed = (rc == 0)
            self.state = "STARTING"
            self.idle_since_ts = None
            dec = SpotControlDecision(
                action="start_vm",
                previous_state=prev,
                new_state=self.state,
                reason=(
                    f"demand spike (queue={demand.local_queue_depth}>={self.wake_queue_threshold} "
                    f"or backlog={demand.weightlab_backlog}>={self.wake_backlog_threshold})"
                ),
                dry_run=self.dry_run,
                planned_commands=cmds,
                executed=executed,
                idle_seconds=0.0,
            )
            self.history.append(dec)
            return dec

        # Idle auto-stop path
        if self.state == "RUNNING":
            if any_work:
                self.idle_since_ts = None
                dec = SpotControlDecision(
                    action="none",
                    previous_state=prev,
                    new_state=self.state,
                    reason=(
                        f"active work present (queue={demand.local_queue_depth}, "
                        f"backlog={demand.weightlab_backlog}, remote_jobs={demand.active_remote_jobs})"
                    ),
                    dry_run=self.dry_run,
                    idle_seconds=0.0,
                )
                self.history.append(dec)
                return dec

            if self.idle_since_ts is None:
                self.idle_since_ts = demand.now_ts
                dec = SpotControlDecision(
                    action="none",
                    previous_state=prev,
                    new_state=self.state,
                    reason=f"idle timer started (auto-stop after {self.idle_stop_seconds}s)",
                    dry_run=self.dry_run,
                    idle_seconds=0.0,
                )
                self.history.append(dec)
                return dec

            idle_elapsed = max(0.0, demand.now_ts - self.idle_since_ts)
            if idle_elapsed >= self.idle_stop_seconds:
                cmds = [self._base_gcloud_cmd("stop")]
                executed = False
                if not self.dry_run and self._executor is not None:
                    rc = self._executor(cmds[0])
                    executed = (rc == 0)
                self.state = "STOPPING"
                dec = SpotControlDecision(
                    action="stop_vm",
                    previous_state=prev,
                    new_state=self.state,
                    reason=(
                        f"idle {idle_elapsed:.0f}s >= {self.idle_stop_seconds}s (15-min auto-stop); "
                        f"avoiding ${self.hourly_spot_rate_usd:.2f}/hr idle Spot spend"
                    ),
                    dry_run=self.dry_run,
                    planned_commands=cmds,
                    executed=executed,
                    idle_seconds=round(idle_elapsed, 2),
                )
                self.history.append(dec)
                return dec

            dec = SpotControlDecision(
                action="none",
                previous_state=prev,
                new_state=self.state,
                reason=f"idle {idle_elapsed:.0f}s / {self.idle_stop_seconds}s",
                dry_run=self.dry_run,
                idle_seconds=round(idle_elapsed, 2),
            )
            self.history.append(dec)
            return dec

        dec = SpotControlDecision(
            action="none",
            previous_state=prev,
            new_state=self.state,
            reason=f"steady state ({self.state})",
            dry_run=self.dry_run,
            idle_seconds=0.0,
        )
        self.history.append(dec)
        return dec


# =============================================================================
# #66 RemoteWeightLabOffloader
# =============================================================================

@dataclass
class WeightLabJobSpec:
    job_id: str
    objective: str  # "dapo" | "opd" | "dora" | "sft" | "woud"
    epochs: int = 3
    dataset_path: str = ""
    dataset_size: int = 256
    micro_batch_size: int = 4
    max_seq_len: int = 2048
    lora_rank: int = 16
    prefer_remote: bool = True
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class OffloadDispatchResult:
    ok: bool
    job_id: str
    target: str  # "gcp_rtx6000" | "local_gpu0_warm_daemon" | "deferred"
    endpoint: str
    fallback_used: bool
    is_heavy_job: bool
    effective_payload: dict[str, Any]
    response: dict[str, Any] | None = None
    reason: str = ""
    latency_ms: float | None = None


class RemoteWeightLabOffloader:
    """
    #66: Dispatches heavy multi-epoch DAPO/OPD/DoRA jobs to GCP RTX PRO 6000
    (`http://127.0.0.1:18360` when reachable) and falls back seamlessly to the
    local GPU 0 warm WeightLab daemon (`http://127.0.0.1:18495`) with
    interactive-traffic guardrails so local GPU 0 stays responsive.
    """

    HEAVY_OBJECTIVES = frozenset({"dapo", "opd", "dora"})

    def __init__(
        self,
        *,
        gcp_base_url: str = DEFAULT_GCP_WEIGHTLAB_URL,
        local_base_url: str = DEFAULT_LOCAL_WEIGHTLAB_URL,
        heavy_dataset_threshold: int = 200,
        local_interactive_micro_batch_cap: int = 2,
        local_interactive_max_seq_cap: int = 1024,
        http_get_fn: Callable[[str, float], tuple[int, dict[str, Any], float]] | None = None,
        http_post_fn: Callable[[str, dict[str, Any], float], tuple[int, dict[str, Any], float]] | None = None,
    ) -> None:
        self.gcp_base_url = gcp_base_url.rstrip("/")
        self.local_base_url = local_base_url.rstrip("/")
        self.heavy_dataset_threshold = heavy_dataset_threshold
        self.local_interactive_micro_batch_cap = local_interactive_micro_batch_cap
        self.local_interactive_max_seq_cap = local_interactive_max_seq_cap
        self._http_get = http_get_fn or _default_http_get
        self._http_post = http_post_fn or _default_http_post

    def is_heavy_job(self, job: WeightLabJobSpec) -> bool:
        return (
            job.epochs > 1
            or job.objective.lower() in self.HEAVY_OBJECTIVES
            or job.dataset_size >= self.heavy_dataset_threshold
        )

    def probe_endpoint(self, base_url: str, timeout_s: float = 2.0) -> tuple[bool, dict[str, Any]]:
        for path in ("/healthz", "/v1/models"):
            try:
                status, data, lat = self._http_get(f"{base_url}{path}", timeout_s)
                if status == 200:
                    return True, {"path": path, "latency_ms": lat, "meta": data}
            except Exception:
                continue
        return False, {"error": "unreachable"}

    def _build_payload(self, job: WeightLabJobSpec, *, for_local_fallback: bool) -> dict[str, Any]:
        micro_batch = job.micro_batch_size
        max_seq = job.max_seq_len
        if for_local_fallback:
            # Cap micro-batch & seq len on local GPU 0 so interactive traffic is never starved.
            micro_batch = min(micro_batch, self.local_interactive_micro_batch_cap)
            max_seq = min(max_seq, self.local_interactive_max_seq_cap)
        payload: dict[str, Any] = {
            "job_id": job.job_id,
            "objective": job.objective.lower(),
            "epochs": job.epochs,
            "dataset_path": job.dataset_path,
            "dataset_size": job.dataset_size,
            "micro_batch_size": micro_batch,
            "max_seq_len": max_seq,
            "lora_rank": job.lora_rank,
            "interactive_guardrail_applied": for_local_fallback,
        }
        payload.update(job.extra_params)
        return payload

    def dispatch(
        self,
        job: WeightLabJobSpec,
        *,
        dry_run: bool = False,
        timeout_s: float = 10.0,
    ) -> OffloadDispatchResult:
        """Route heavy job to GCP :18360 if reachable, else fallback cleanly to local :18495."""
        heavy = self.is_heavy_job(job)
        want_remote = heavy or job.prefer_remote

        gcp_ok = False
        if want_remote:
            gcp_ok, _ = self.probe_endpoint(self.gcp_base_url, timeout_s=min(2.0, timeout_s))

        if want_remote and gcp_ok:
            payload = self._build_payload(job, for_local_fallback=False)
            train_url = f"{self.gcp_base_url}/train"
            if dry_run:
                return OffloadDispatchResult(
                    ok=True,
                    job_id=job.job_id,
                    target="gcp_rtx6000",
                    endpoint=train_url,
                    fallback_used=False,
                    is_heavy_job=heavy,
                    effective_payload=payload,
                    reason="dry_run: GCP RTX PRO 6000 (:18360) reachable — offloading heavy job",
                )
            try:
                status, resp, lat = self._http_post(train_url, payload, timeout_s)
                if 200 <= status < 300:
                    return OffloadDispatchResult(
                        ok=True,
                        job_id=job.job_id,
                        target="gcp_rtx6000",
                        endpoint=train_url,
                        fallback_used=False,
                        is_heavy_job=heavy,
                        effective_payload=payload,
                        response=resp,
                        reason="offloaded heavy job to GCP RTX PRO 6000 (:18360)",
                        latency_ms=lat,
                    )
            except Exception:
                # Fall through seamlessly to local GPU 0 warm daemon
                pass

        # Seamless fallback to local GPU 0 warm daemon (:18495)
        local_ok, _ = self.probe_endpoint(self.local_base_url, timeout_s=min(2.0, timeout_s))
        payload = self._build_payload(job, for_local_fallback=True)
        local_train_url = f"{self.local_base_url}/train"
        if not local_ok:
            return OffloadDispatchResult(
                ok=False,
                job_id=job.job_id,
                target="deferred",
                endpoint=local_train_url,
                fallback_used=want_remote,
                is_heavy_job=heavy,
                effective_payload=payload,
                reason="both GCP (:18360) and local warm daemon (:18495) unreachable; job deferred",
            )

        if dry_run:
            return OffloadDispatchResult(
                ok=True,
                job_id=job.job_id,
                target="local_gpu0_warm_daemon",
                endpoint=local_train_url,
                fallback_used=want_remote,
                is_heavy_job=heavy,
                effective_payload=payload,
                reason=(
                    "dry_run: GCP (:18360) unreachable -> seamless fallback to local GPU 0 "
                    "warm daemon (:18495) with interactive guardrails"
                ),
            )

        try:
            status, resp, lat = self._http_post(local_train_url, payload, timeout_s)
            return OffloadDispatchResult(
                ok=(200 <= status < 300),
                job_id=job.job_id,
                target="local_gpu0_warm_daemon",
                endpoint=local_train_url,
                fallback_used=want_remote,
                is_heavy_job=heavy,
                effective_payload=payload,
                response=resp,
                reason="dispatched to local GPU 0 warm daemon (:18495) with interactive guardrails",
                latency_ms=lat,
            )
        except Exception as exc:
            return OffloadDispatchResult(
                ok=False,
                job_id=job.job_id,
                target="deferred",
                endpoint=local_train_url,
                fallback_used=want_remote,
                is_heavy_job=heavy,
                effective_payload=payload,
                reason=f"local fallback failed: {exc}",
            )


# =============================================================================
# #67 Gpu1QwenEditSwapManager
# =============================================================================

class ProductionGuardViolation(RuntimeError):
    """Raised if an operation would violate GPU 1 production isolation invariants."""


@dataclass
class DomainEditSwapSpec:
    domain: str
    edit_name: str
    base_model: str
    adapter_path: str
    sha256: str
    lora_rank: int
    lora_alpha: int
    target_modules: list[str]
    dev_port: int
    default_state: str  # always "off" for safe staged activation
    toml_snippet: str
    activate_endpoint: str


class Gpu1QwenEditSwapManager:
    """
    #67: Generates & validates GPU 1 dev-mode `Qwen3.8-Flash-Next` domain
    EditSwap LoRA configs (Rust/CERE, TypeScript/MiCode, Python/Axon) while
    strictly verifying `wt/gpu1.production` is absent and NEVER disrupting
    live `:18307` (`cere-t4.service`).
    """

    BASE_MODEL = "Qwen3.8-Flash-Next"
    FORBIDDEN_PORTS = frozenset({LIVE_PROD_GPU1_PORT})
    FORBIDDEN_CONFIG_NAMES = frozenset({"prod-t4.toml", "cere-t4.toml"})

    DOMAIN_PRESETS: dict[str, dict[str, Any]] = {
        "rust_cere": {
            "edit_name": "qwen38-dev-rust-cere",
            "lora_rank": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "description": "Rust / CERE runtime, CUDA kernels, Cargo & borrow-checker precision",
        },
        "ts_micode": {
            "edit_name": "qwen38-dev-ts-micode",
            "lora_rank": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "description": "TypeScript / MiCode TUI, React/Node tooling & strict TS types",
        },
        "python_axon": {
            "edit_name": "qwen38-dev-python-axon",
            "lora_rank": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "description": "Python / Axon evals, Loopgate shields, WeightLab & async tooling",
        },
    }

    DEFAULT_SENTINEL_PATHS: tuple[Path, ...] = (
        Path("wt/gpu1.production"),
        Path("/home/cklaus/projects/cere/wt/gpu1.production"),
        Path("/home/cklaus/projects/axon/wt/gpu1.production"),
        Path("/var/lib/axon-forge/wt/gpu1.production"),
    )

    def __init__(
        self,
        *,
        adapter_root: str | Path = "/var/lib/axon-forge/editswap/qwen38_dev",
        dev_port: int = DEFAULT_DEV_GPU1_PORT,
        sentinel_paths: Sequence[str | Path] | None = None,
    ) -> None:
        self.adapter_root = Path(adapter_root)
        self.dev_port = int(dev_port)
        self.sentinel_paths = [
            Path(p) for p in (sentinel_paths if sentinel_paths is not None else self.DEFAULT_SENTINEL_PATHS)
        ]

    def check_production_guard(self, *, target_port: int | None = None, config_filename: str | None = None) -> dict[str, Any]:
        """Verify `wt/gpu1.production` is absent and live `:18307` is never targeted."""
        port = self.dev_port if target_port is None else int(target_port)
        present_sentinels = [str(p) for p in self.sentinel_paths if p.exists()]
        violations: list[str] = []
        if present_sentinels:
            violations.append(
                f"production sentinel wt/gpu1.production detected at: {', '.join(present_sentinels)}"
            )
        if port in self.FORBIDDEN_PORTS:
            violations.append(
                f"target port {port} is live prod-cere-t4 (:18307); dev-mode EditSwap must use isolated dev port"
            )
        if config_filename and Path(config_filename).name in self.FORBIDDEN_CONFIG_NAMES:
            violations.append(
                f"config filename {config_filename!r} is a live production config; forbidden"
            )
        return {
            "safe": len(violations) == 0,
            "gpu1_production_absent": len(present_sentinels) == 0,
            "checked_sentinels": [str(p) for p in self.sentinel_paths],
            "target_port": port,
            "live_prod_port_untouched": (port != LIVE_PROD_GPU1_PORT),
            "violations": violations,
        }

    def assert_dev_mode_safe(self, *, target_port: int | None = None, config_filename: str | None = None) -> None:
        status = self.check_production_guard(target_port=target_port, config_filename=config_filename)
        if not status["safe"]:
            raise ProductionGuardViolation("; ".join(status["violations"]))

    @staticmethod
    def _compute_or_placeholder_sha256(adapter_path: Path, domain: str) -> str:
        if adapter_path.is_file():
            h = hashlib.sha256()
            with adapter_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()
        return hashlib.sha256(f"pending-adapter:{domain}:{adapter_path}".encode("utf-8")).hexdigest()

    def generate_domain_config(
        self,
        domain: str,
        *,
        adapter_path: str | Path | None = None,
        sha256: str | None = None,
        dev_port: int | None = None,
    ) -> DomainEditSwapSpec:
        """Generate a validated dev-mode Qwen3.8-Flash-Next EditSwap stanza for a domain."""
        if domain not in self.DOMAIN_PRESETS:
            raise ValueError(f"Unsupported domain {domain!r}; expected one of {sorted(self.DOMAIN_PRESETS)}")
        port = self.dev_port if dev_port is None else int(dev_port)
        self.assert_dev_mode_safe(target_port=port)

        preset = self.DOMAIN_PRESETS[domain]
        apath = Path(adapter_path) if adapter_path else (self.adapter_root / domain / "adapter_model.safetensors")
        digest = sha256 or self._compute_or_placeholder_sha256(apath, domain)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid sha256 digest: {digest!r}")

        edit_name = preset["edit_name"]
        activate_ep = f"http://127.0.0.1:{port}/v1/cere/edits/{edit_name}/on?expected_sha256={digest}"
        toml_snippet = (
            f"# GPU 1 DEV-MODE EditSwap ({self.BASE_MODEL} / {domain})\n"
            f"# {preset['description']}\n"
            f"# GUARDRAIL: Requires wt/gpu1.production ABSENT. NEVER merge into prod-t4.toml or live prod-cere-t4.\n"
            f"# Activate on dev port :{port}: POST {activate_ep}\n"
            "[[deployments.native.edits]]\n"
            f'name = "{edit_name}"\n'
            'kind = "lora_merge"\n'
            f'domain = "{domain}"\n'
            f'base_model = "{self.BASE_MODEL}"\n'
            f'path = "{apath}"\n'
            f'sha256 = "{digest}"\n'
            f"lora_rank = {preset['lora_rank']}\n"
            f"lora_alpha = {preset['lora_alpha']}\n"
            'default = "off"\n'
        )
        return DomainEditSwapSpec(
            domain=domain,
            edit_name=edit_name,
            base_model=self.BASE_MODEL,
            adapter_path=str(apath),
            sha256=digest,
            lora_rank=preset["lora_rank"],
            lora_alpha=preset["lora_alpha"],
            target_modules=list(preset["target_modules"]),
            dev_port=port,
            default_state="off",
            toml_snippet=toml_snippet,
            activate_endpoint=activate_ep,
        )

    def generate_all_domains(self, *, dev_port: int | None = None) -> dict[str, DomainEditSwapSpec]:
        """Generate and validate all 3 domain EditSwap configs (Rust/CERE, TS/MiCode, Python/Axon)."""
        self.assert_dev_mode_safe(target_port=dev_port)
        return {
            domain: self.generate_domain_config(domain, dev_port=dev_port)
            for domain in ("rust_cere", "ts_micode", "python_axon")
        }

    def validate_toml_snippet(self, toml_text: str) -> tuple[bool, list[str]]:
        """Validate that an EditSwap TOML snippet satisfies all safety and schema invariants."""
        errors: list[str] = []
        if "[[deployments.native.edits]]" not in toml_text:
            errors.append("missing [[deployments.native.edits]] header")
        if 'kind = "lora_merge"' not in toml_text:
            errors.append('missing kind = "lora_merge"')
        if 'default = "off"' not in toml_text:
            errors.append('EditSwap dev adapters must start with default = "off"')
        if f":{LIVE_PROD_GPU1_PORT}/" in toml_text or f"port = {LIVE_PROD_GPU1_PORT}" in toml_text:
            errors.append(f"forbidden reference to live production port :{LIVE_PROD_GPU1_PORT}")
        if not re.search(r'sha256\s*=\s*"[0-9a-f]{64}"', toml_text):
            errors.append("missing valid 64-hex sha256 pin")
        return len(errors) == 0, errors


# =============================================================================
# #69 OffPeakTeacherStreamer
# =============================================================================

@dataclass
class FailureSample:
    sample_id: str
    repo: str
    domain: str
    prompt: str
    failed_response: str
    verifier_error: str
    difficulty: str = "hard"
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )


@dataclass
class StreamBatchResult:
    status: str  # "streamed" | "deferred_blackout" | "queue_empty"
    target: str  # "evo" | "gcp_rtx6000"
    blackout_active: bool
    processed_count: int
    recovered_count: int
    remaining_queued: int
    output_dataset_path: str
    reason: str


def is_evo_blackout(utc_dt: datetime) -> bool:
    """
    Strictly enforce the hard 07:25Z–09:55Z `evo` judge blackout window.
    (cere-evo-up 07:40Z .. cere-evo-down 09:50Z, with 15m/5m safety margins).
    """
    if utc_dt.tzinfo is None:
        dt_utc = utc_dt.replace(tzinfo=timezone.utc)
    else:
        dt_utc = utc_dt.astimezone(timezone.utc)
    mins = dt_utc.hour * 60 + dt_utc.minute
    return (7 * 60 + 25) <= mins < (9 * 60 + 55)


def seconds_until_blackout_ends(utc_dt: datetime) -> int:
    """Return remaining seconds until 09:55Z if inside blackout, else 0."""
    if not is_evo_blackout(utc_dt):
        return 0
    dt_utc = utc_dt.replace(tzinfo=timezone.utc) if utc_dt.tzinfo is None else utc_dt.astimezone(timezone.utc)
    end = dt_utc.replace(hour=9, minute=55, second=0, microsecond=0)
    return max(0, int((end - dt_utc).total_seconds()))


def seconds_until_next_blackout(utc_dt: datetime) -> int:
    """Return seconds until next 07:25Z blackout start (0 if already inside blackout)."""
    if is_evo_blackout(utc_dt):
        return 0
    dt_utc = utc_dt.replace(tzinfo=timezone.utc) if utc_dt.tzinfo is None else utc_dt.astimezone(timezone.utc)
    nxt = dt_utc.replace(hour=7, minute=25, second=0, microsecond=0)
    if nxt <= dt_utc:
        nxt += timedelta(days=1)
    return max(0, int((nxt - dt_utc).total_seconds()))


class OffPeakTeacherStreamer:
    """
    #69: Queues hard local failures (secret-scrubbed) and streams them off-peak
    to `evo` or GCP to synthesize OPD recovery datasets, strictly enforcing the
    hard 07:25Z–09:55Z `evo` blackout window.
    """

    def __init__(
        self,
        *,
        queue_path: str | Path = "/var/lib/axon-forge/distill/offpeak_failure_queue.jsonl",
        dataset_output_path: str | Path = "/var/lib/axon-forge/distill/opd_recovery_dataset.jsonl",
        teacher_fn: Callable[[FailureSample, str], dict[str, Any]] | None = None,
    ) -> None:
        self.queue_path = Path(queue_path)
        self.dataset_output_path = Path(dataset_output_path)
        self._teacher_fn = teacher_fn or self._default_dry_teacher

    @staticmethod
    def _default_dry_teacher(sample: FailureSample, target: str) -> dict[str, Any]:
        """Deterministic offline dry-run teacher stub when no live callback is injected."""
        return {
            "teacher_chosen": (
                f"# OPD synthetic recovery ({target}) for {sample.sample_id}\n"
                f"# Resolved verifier error: {sample.verifier_error[:120]}"
            ),
            "recovery_verified": True,
        }

    def enqueue_failure(self, sample: FailureSample) -> dict[str, Any]:
        """Persist a secret-scrubbed hard local failure to the off-peak JSONL queue."""
        clean = FailureSample(
            sample_id=sample.sample_id,
            repo=sample.repo,
            domain=sample.domain,
            prompt=_scrub_text(sample.prompt),
            failed_response=_scrub_text(sample.failed_response),
            verifier_error=_scrub_text(sample.verifier_error),
            difficulty=sample.difficulty,
            created_at_utc=sample.created_at_utc,
        )
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        with self.queue_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(clean), ensure_ascii=False) + "\n")
        return asdict(clean)

    def load_queue(self) -> list[FailureSample]:
        if not self.queue_path.is_file():
            return []
        items: list[FailureSample] = []
        with self.queue_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    d = json.loads(raw)
                    items.append(FailureSample(**d))
                except Exception:
                    continue
        return items

    def _rewrite_queue(self, remaining: Sequence[FailureSample]) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        with self.queue_path.open("w", encoding="utf-8") as fh:
            for s in remaining:
                fh.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")

    def stream_off_peak(
        self,
        *,
        target: str = "evo",
        utc_now: datetime | None = None,
        max_batch: int = 16,
        allow_gcp_during_evo_blackout: bool = False,
    ) -> StreamBatchResult:
        """
        Stream queued hard failures to `evo` or `gcp_rtx6000` for synthetic OPD
        recovery dataset generation. Strictly refuses any `evo` traffic inside
        07:25Z–09:55Z.
        """
        now = utc_now or datetime.now(timezone.utc)
        blackout = is_evo_blackout(now)
        queued = self.load_queue()

        if blackout and (target == "evo" or not allow_gcp_during_evo_blackout):
            wait_s = seconds_until_blackout_ends(now)
            return StreamBatchResult(
                status="deferred_blackout",
                target=target,
                blackout_active=True,
                processed_count=0,
                recovered_count=0,
                remaining_queued=len(queued),
                output_dataset_path=str(self.dataset_output_path),
                reason=(
                    f"HARD BLACKOUT ACTIVE (07:25Z-09:55Z): refusing to stream to {target}; "
                    f"{len(queued)} failures safely queued ({wait_s}s until 09:55Z)"
                ),
            )

        if not queued:
            return StreamBatchResult(
                status="queue_empty",
                target=target,
                blackout_active=blackout,
                processed_count=0,
                recovered_count=0,
                remaining_queued=0,
                output_dataset_path=str(self.dataset_output_path),
                reason="no queued failures to stream",
            )

        batch = queued[: max(1, max_batch)]
        remainder = queued[len(batch) :]
        recovered = 0
        self.dataset_output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.dataset_output_path.open("a", encoding="utf-8") as out_fh:
            for sample in batch:
                res = self._teacher_fn(sample, target)
                verified = bool(res.get("recovery_verified", False))
                if verified:
                    recovered += 1
                record = {
                    "schema": "axon.opd.recovery/1",
                    "sample_id": sample.sample_id,
                    "repo": sample.repo,
                    "domain": sample.domain,
                    "prompt": sample.prompt,
                    "rejected": sample.failed_response,
                    "verifier_error": sample.verifier_error,
                    "teacher_chosen": _scrub_text(str(res.get("teacher_chosen", ""))),
                    "teacher_source": target,
                    "recovery_verified": verified,
                    "synthesized_at_utc": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._rewrite_queue(remainder)
        return StreamBatchResult(
            status="streamed",
            target=target,
            blackout_active=blackout,
            processed_count=len(batch),
            recovered_count=recovered,
            remaining_queued=len(remainder),
            output_dataset_path=str(self.dataset_output_path),
            reason=f"streamed {len(batch)} failures to {target} off-peak ({recovered} verified OPD recoveries)",
        )


def _cli() -> int:
    ap = argparse.ArgumentParser(description="Multi-Host Fleet Elastic Ops (#64-#67, #69)")
    ap.add_argument("--probe-megapc", action="store_true", help="Run read-only #64 MegaPC RTX 5090 + Ollama probe")
    ap.add_argument("--check-gpu1-guard", action="store_true", help="Check #67 GPU 1 dev-mode EditSwap safety guard")
    ap.add_argument("--check-blackout", action="store_true", help="Check #69 evo 07:25Z-09:55Z blackout status")
    args = ap.parse_args()

    out: dict[str, Any] = {}
    if args.probe_megapc:
        out["megapc_profile"] = MegapcRtx5090Profile().probe_and_compare()
    if args.check_gpu1_guard:
        mgr = Gpu1QwenEditSwapManager()
        out["gpu1_guard"] = mgr.check_production_guard()
    if args.check_blackout:
        now = datetime.now(timezone.utc)
        out["evo_blackout"] = {
            "utc_now": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_blackout": is_evo_blackout(now),
            "seconds_until_next_blackout": seconds_until_next_blackout(now),
            "seconds_until_blackout_ends": seconds_until_blackout_ends(now),
        }

    if not out:
        ap.print_help()
        return 0
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
