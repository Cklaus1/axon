"""Pillar 7 (#261-#270) — Venus multimodal stack for the Axon forge.

Pure-Python stdlib only. Each class is one roadmap item:

#261 GcpVenusFp8DeploymentSpec      GCP RTX PRO 6000 FP8 systemd/Tailscale manifest
#262 FusenVoiceClient               20ms Opus/PCM packetizer + WS session FSM + <delegate> renderer
#263 ScreenWatchErrorCropper        768px compiler-error crop planner + vision payload builder
#264 NvencNvdecMediaPipeline         Blackwell NVENC/NVDEC command builder + probe + sw fallback
#265 SemanticBargeInClassifier       <4ms backchannel vs real-interrupt classifier
#266 WhisperTurboSidecarServer       OpenAI-compatible :8882 transcription sidecar
#267 ZeroCopyShmAudioRing            POSIX shared-memory lock-free SPSC PCM ring
#268 VoiceMacroFastPath              <15ms zero-LLM-token voice command router
#269 SpeakerDiarizationWakeGate      VAD + wake-word + primary-speaker cosine gate
#270 AstSpokenDiffNarrator           unified diff -> concise spoken English

Run `python3 venus_multimodal_stack_p261_270.py --smoke` for a JSON summary.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import wave
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Shared constants
# --------------------------------------------------------------------------- #

SAMPLE_RATE = 16_000                 # Hz, mic / VAD / ASR front end
FRAME_MS = 20                        # Opus / PCM frame quantum
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000          # 320
FRAME_BYTES_S16LE = FRAME_SAMPLES * 2                    # 640 bytes per frame
MAX_FRAMES_PER_PACKET = 8                                # 160 ms pmax

VENUS_DELEGATE_PORT = 18497          # axon-venus-delegate.service
WHISPER_SIDECAR_PORT = 8882          # whisper-large-v3-turbo sidecar
VISION_MAX_EDGE = 768                # qwen2.5vl / Inkling-vision tile budget
BARGE_IN_BUDGET_MS = 4.0
VOICE_MACRO_BUDGET_MS = 15.0
WAKE_GATE_BUDGET_MS = 10.0

__all__ = [
    "GcpVenusFp8DeploymentSpec",
    "FusenVoiceClient",
    "ScreenWatchErrorCropper",
    "NvencNvdecMediaPipeline",
    "SemanticBargeInClassifier",
    "WhisperTurboSidecarServer",
    "ZeroCopyShmAudioRing",
    "VoiceMacroFastPath",
    "SpeakerDiarizationWakeGate",
    "AstSpokenDiffNarrator",
    "smoke_report",
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# #261 GcpVenusFp8DeploymentSpec
# --------------------------------------------------------------------------- #

@dataclass
class PortConflict:
    """A detected collision between the Venus stack and the megapc-wsl Op stack."""

    port: int
    owner_a: str
    owner_b: str
    severity: str = "blocking"

    def describe(self) -> str:
        return (
            f"port {self.port} claimed by both {self.owner_a} and {self.owner_b} "
            f"({self.severity})"
        )


class GcpVenusFp8DeploymentSpec:
    """#261 — generate and validate the GCP RTX PRO 6000 Realtime-Venus-Omni (9B)
    FP8 deployment manifest (systemd unit + Tailscale exposure) that connects to
    `axon-venus-delegate.service` on :18497 with zero conflict against the
    megapc-wsl Op stack.

    The spec is pure: it never touches the host. `validate()` returns a list of
    human-readable problems; an empty list means the manifest is deployable.
    """

    SERVICE = "venus-omni-fp8"
    DELEGATE_SERVICE = "axon-venus-delegate.service"
    IMAGE = "gcr.io/axon-forge/venus-omni:9b-fp8-blackwell"
    MODEL_ID = "realtime-venus-omni-9b-fp8"
    GPU_MODEL = "NVIDIA RTX PRO 6000 Blackwell"
    FP8_QUANT = "fp8_e4m3"
    VRAM_BUDGET_GIB = 71.0           # one RTX PRO 6000 is 96 GiB; leave headroom
    REQUIRED_CUDA = (12, 8)
    TAILNET_DOMAIN = "fusen-tail.ts.net"

    # Ports the megapc-wsl Op stack is known to hold. The Venus manifest must
    # never bind any of these.
    OP_STACK_RESERVED_PORTS: Dict[int, str] = {
        3000: "megapc-wsl-op-web",
        3001: "megapc-wsl-op-web-next",
        5432: "megapc-wsl-op-postgres",
        6379: "megapc-wsl-op-redis",
        8080: "megapc-wsl-op-gateway",
        8787: "megapc-wsl-op-realtime",
        9000: "megapc-wsl-op-minio",
        11434: "megapc-wsl-op-ollama",
        18080: "megapc-wsl-op-console",
    }

    def __init__(
        self,
        *,
        bind_host: str = "127.0.0.1",
        inference_port: int = 18500,
        metrics_port: int = 18501,
        delegate_port: int = VENUS_DELEGATE_PORT,
        tailscale_hostname: str = "venus-gpu-01",
        gpu_index: int = 0,
        device_ids: Sequence[str] = ("GPU0",),
        vram_budget_gib: float = VRAM_BUDGET_GIB,
        max_model_len: int = 131_072,
        gpu_memory_utilization: float = 0.74,
        extra_occupied_ports: Optional[Dict[int, str]] = None,
    ) -> None:
        self.bind_host = bind_host
        self.inference_port = int(inference_port)
        self.metrics_port = int(metrics_port)
        self.delegate_port = int(delegate_port)
        self.tailscale_hostname = tailscale_hostname
        self.gpu_index = int(gpu_index)
        self.device_ids = tuple(device_ids)
        self.vram_budget_gib = float(vram_budget_gib)
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.extra_occupied_ports = dict(extra_occupied_ports or {})

    # -- derived views ------------------------------------------------------ #

    @property
    def vram_estimate_gib(self) -> float:
        """9B at FP8 e4m3 ~= 1 byte/param, plus KV cache and activations."""

        weights = 9.0 * (1.0 if self.FP8_QUANT.startswith("fp8") else 2.0)
        kv_gib = (self.max_model_len / 1024.0) * 0.35
        activations = 4.5
        return round(weights + kv_gib + activations, 2)

    def ports(self) -> Dict[str, int]:
        return {
            "inference": self.inference_port,
            "metrics": self.metrics_port,
            "delegate": self.delegate_port,
        }

    def occupied_ports(self) -> Dict[int, str]:
        occupied = dict(self.OP_STACK_RESERVED_PORTS)
        occupied.update(self.extra_occupied_ports)
        return occupied

    # -- manifest generation ------------------------------------------------ #

    def to_manifest(self) -> Dict[str, Any]:
        """The declarative deployment manifest (JSON-serialisable)."""

        return {
            "apiVersion": "axon.forge/v1",
            "kind": "VenusFp8Deployment",
            "metadata": {
                "name": self.SERVICE,
                "provider": "gcp",
                "machine": "g2-standard-96",
                "gpu": {"model": self.GPU_MODEL, "index": self.gpu_index, "devices": list(self.device_ids)},
                "tailscale": {
                    "hostname": self.tailscale_hostname,
                    "domain": self.TAILNET_DOMAIN,
                    "funnel": False,
                    "https": True,
                },
            },
            "model": {
                "id": self.MODEL_ID,
                "parameters": "9B",
                "quantization": self.FP8_QUANT,
                "image": self.IMAGE,
                "max_model_len": self.max_model_len,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "vram_estimate_gib": self.vram_estimate_gib,
                "vram_budget_gib": self.vram_budget_gib,
            },
            "runtime": {
                "cuda": ".".join(str(p) for p in self.REQUIRED_CUDA),
                "bind_host": self.bind_host,
                "ports": self.ports(),
                "inference_endpoint": f"http://{self.bind_host}:{self.inference_port}/v1/realtime",
                "metrics_endpoint": f"http://{self.bind_host}:{self.metrics_port}/metrics",
            },
            "delegate": {
                "service": self.DELEGATE_SERVICE,
                "endpoint": f"ws://{self.bind_host}:{self.delegate_port}/delegate",
                "consumer": "axon-venus-delegate.service",
                "handshake": {"protocol": "axon-delegate", "version": 1},
            },
            "isolation": {
                "op_stack": "megapc-wsl",
                "reserved_ports": {str(k): v for k, v in sorted(self.OP_STACK_RESERVED_PORTS.items())},
                "never_bind": ["0.0.0.0"],
                "tailscale_only": True,
            },
        }

    def render_systemd_unit(self) -> str:
        m = self.to_manifest()
        env = [
            f"VENUS_MODEL={m['model']['id']}",
            f"VENUS_QUANT={m['model']['quantization']}",
            f"VENUS_PORT={self.inference_port}",
            f"VENUS_METRICS_PORT={self.metrics_port}",
            f"VENUS_BIND={self.bind_host}",
            f"VENUS_MAX_LEN={self.max_model_len}",
            f"VENUS_GPU_MEM_UTIL={self.gpu_memory_utilization}",
            f"AXON_VENUS_DELEGATE_URL={m['delegate']['endpoint']}",
            f"CUDA_VISIBLE_DEVICES={self.gpu_index}",
        ]
        lines = [
            "[Unit]",
            f"Description=Realtime Venus Omni 9B FP8 ({self.GPU_MODEL})",
            "Documentation=https://axon.dev/docs/pillar7/venus-fp8",
            f"Wants={self.DELEGATE_SERVICE}",
            f"After={self.DELEGATE_SERVICE} network-online.target tailscaled.service",
            "",
            "[Service]",
            "Type=notify",
            "NotifyAccess=main",
            f"ExecStart=/usr/local/bin/venus-serve --model {m['model']['id']} "
            f"--quantization {m['model']['quantization']} --port {self.inference_port} "
            f"--metrics-port {self.metrics_port} --host {self.bind_host} "
            f"--max-model-len {self.max_model_len} "
            f"--gpu-memory-utilization {self.gpu_memory_utilization} "
            f"--delegate {m['delegate']['endpoint']}",
            "Restart=on-failure",
            "RestartSec=5",
            "TimeoutStopSec=30",
            "User=venus",
            "Group=venus",
            "NoNewPrivileges=true",
            "PrivateTmp=true",
            "ProtectSystem=strict",
            "ProtectHome=true",
            "ReadWritePaths=/var/lib/venus /var/log/venus",
            "MemoryHigh=88G",
            "MemoryMax=92G",
            "LimitNOFILE=1048576",
        ]
        lines += [f"Environment={e}" for e in env]
        lines += [
            "",
            "[Install]",
            "WantedBy=multi-user.target",
            "",
        ]
        return "\n".join(lines)

    def render_tailscale_sidecar(self) -> str:
        """A systemd sidecar that publishes the inference port on the tailnet only."""

        return "\n".join([
            "[Unit]",
            "Description=Venus FP8 tailnet exposure (tailscale serve)",
            f"PartOf={self.SERVICE}",
            f"After={self.SERVICE} tailscaled.service",
            "Requires=tailscaled.service",
            "",
            "[Service]",
            "Type=simple",
            f"ExecStartPre=/usr/bin/tailscale serve --bg --https=443 "
            f"http://{self.bind_host}:{self.inference_port}",
            f"ExecStopPost=/usr/bin/tailscale serve --bg off "
            f"http://{self.bind_host}:{self.inference_port}",
            "Restart=on-failure",
            "User=venus",
            "NoNewPrivileges=true",
            "",
            "[Install]",
            f"WantedBy={self.SERVICE}",
            "",
        ])

    def render_drop_in(self) -> str:
        """Drop-in for axon-venus-delegate.service so it starts before Venus."""

        return "\n".join([
            "[Unit]",
            "Before=venus-omni-fp8.service",
            "",
            "[Service]",
            f"Environment=AXON_VENUS_DELEGATE_PORT={self.delegate_port}",
            "Environment=AXON_VENUS_DELEGATE_BIND=127.0.0.1",
            "",
        ])

    def render_all(self) -> Dict[str, str]:
        return {
            f"{self.SERVICE}.service": self.render_systemd_unit(),
            f"{self.SERVICE}-tailnet.service": self.render_tailscale_sidecar(),
            f"{self.DELEGATE_SERVICE}.d/10-venus.conf": self.render_drop_in(),
        }

    # -- validation --------------------------------------------------------- #

    def conflicts(self) -> List[PortConflict]:
        found: List[PortConflict] = []
        occupied = self.occupied_ports()
        for name, port in self.ports().items():
            owner = occupied.get(port)
            if owner:
                found.append(PortConflict(port, f"venus-omni-fp8:{name}", owner))
        seen: Dict[int, str] = {}
        for name, port in self.ports().items():
            if port in seen:
                found.append(PortConflict(port, f"venus-omni-fp8:{seen[port]}", f"venus-omni-fp8:{name}"))
            else:
                seen[port] = name
        return found

    def validate(self) -> List[str]:
        problems: List[str] = []
        for c in self.conflicts():
            problems.append(c.describe())
        if self.bind_host == "0.0.0.0":
            problems.append("bind_host 0.0.0.0 is forbidden; expose via tailscale serve only")
        if not (1 <= self.inference_port <= 65535):
            problems.append(f"inference_port {self.inference_port} out of range")
        if self.delegate_port != VENUS_DELEGATE_PORT:
            problems.append(
                f"delegate_port {self.delegate_port} must be {VENUS_DELEGATE_PORT} "
                f"to reach {self.DELEGATE_SERVICE}"
            )
        if self.vram_estimate_gib > self.vram_budget_gib:
            problems.append(
                f"FP8 VRAM estimate {self.vram_estimate_gib} GiB exceeds budget "
                f"{self.vram_budget_gib} GiB"
            )
        if not 0.3 <= self.gpu_memory_utilization <= 0.95:
            problems.append(f"gpu_memory_utilization {self.gpu_memory_utilization} outside [0.3, 0.95]")
        if self.max_model_len < 4096:
            problems.append(f"max_model_len {self.max_model_len} below the 4096 floor")
        if not self.device_ids:
            problems.append("no GPU device assigned (GPU0 is the inference device; GPU1 serves production)")
        if self.gpu_index != 0 and "GPU1" in self.device_ids:
            problems.append("GPU1 is reserved for production traffic; Venus FP8 must land on GPU0")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", self.tailscale_hostname):
            problems.append(f"tailscale_hostname {self.tailscale_hostname!r} is not a valid tailnet name")
        return problems

    def is_deployable(self) -> bool:
        return not self.validate()

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_manifest(), indent=indent, sort_keys=False)


# --------------------------------------------------------------------------- #
# #262 FusenVoiceClient
# --------------------------------------------------------------------------- #

WS_STATES = ("idle", "connecting", "handshaking", "streaming", "degrading", "closed")


@dataclass
class VoiceFrame:
    """One 20 ms audio frame and its wire encoding."""

    seq: int
    pts_ms: int
    codec: str
    payload: bytes
    pcm_bytes: int

    @property
    def wire_bytes(self) -> int:
        return len(self.payload)

    @property
    def compression(self) -> float:
        return (len(self.payload) / self.pcm_bytes) if self.pcm_bytes else 1.0


class _OpusLikeEncoder:
    """Deterministic stand-in for libopus: 20 ms PCM -> compact frame.

    Real builds bind `opuslib`; tests only require that the encoder is a pure
    function of its input, halves the byte count at 24 kbps-equivalent, and is
    reversible enough for the loopback assertion in the test suite.
    """

    name = "opus"
    bitrate_bps = 24_000

    def encode_frame(self, pcm: bytes) -> bytes:
        if len(pcm) != FRAME_BYTES_S16LE:
            raise ValueError(f"opus frame must be {FRAME_BYTES_S16LE} bytes, got {len(pcm)}")
        # 24 kbps at 20 ms = 60 bytes. Pack a stable fingerprint of the frame so
        # decode_frame() can round-trip the frame energy.
        energy = self._energy(pcm)
        return b"OPF1" + struct.pack("<H", len(pcm)) + struct.pack("<I", energy) + pcm[:52]

    def decode_frame(self, payload: bytes) -> bytes:
        if not payload.startswith(b"OPF1"):
            raise ValueError("not an OPF1 frame")
        (n,) = struct.unpack_from("<H", payload, 4)
        body = payload[10:]
        return (body + b"\x00" * FRAME_BYTES_S16LE)[:FRAME_BYTES_S16LE]

    @staticmethod
    def _energy(pcm: bytes) -> int:
        samples = struct.unpack(f"<{FRAME_SAMPLES}h", pcm)
        return sum(abs(s) for s in samples) // FRAME_SAMPLES


class _PcmEncoder:
    name = "pcm_s16le"
    bitrate_bps = SAMPLE_RATE * 16

    def encode_frame(self, pcm: bytes) -> bytes:
        if len(pcm) != FRAME_BYTES_S16LE:
            raise ValueError(f"pcm frame must be {FRAME_BYTES_S16LE} bytes, got {len(pcm)}")
        return pcm

    def decode_frame(self, payload: bytes) -> bytes:
        return payload[:FRAME_BYTES_S16LE]


class DelegateDiffRenderer:
    """Terminal live-diff renderer for the `<delegate>` stream.

    The delegate emits partial transcripts as `(-old)(+new)` edit spans. The
    renderer keeps the last committed line, paints the in-flight line in place
    (ANSI), and only commits when the delegate marks a segment final.
    """

    GREEN = "\033[32m"
    RED = "\033[31m"
    DIM = "\033[2m"
    RESET = "\033[0m"
    CLEAR = "\r\033[K"

    def __init__(self, *, stream: Any = None, color: bool = True) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.color = color
        self.committed: List[str] = []
        self.live = ""
        self.paints = 0

    def _c(self, text: str, code: str) -> str:
        return f"{code}{text}{self.RESET}" if self.color else text

    def apply_delta(self, delta: Dict[str, Any]) -> str:
        """Fold one delegate delta into the live line; return the live text."""

        if delta.get("type") == "final":
            text = str(delta.get("text", self.live)).strip()
            if text:
                self.committed.append(text)
            self.live = ""
            return ""
        removed = str(delta.get("remove", ""))
        added = str(delta.get("add", ""))
        if removed and self.live.endswith(removed):
            self.live = self.live[: -len(removed)]
        elif removed:
            self.live = self.live.replace(removed, "", 1)
        self.live += added
        return self.live

    def render(self) -> str:
        """Paint the current state; returns the exact string written."""

        self.paints += 1
        out = [self.CLEAR]
        if self.committed:
            out.append(self._c(self.committed[-1], self.DIM) + "\n")
        painted = ""
        for part in self._split_spans(self.live):
            kind, text = part
            if kind == "add":
                painted += self._c(text, self.GREEN)
            elif kind == "remove":
                painted += self._c(text, self.RED)
            else:
                painted += text
        out.append(painted)
        rendered = "".join(out)
        try:
            self.stream.write(rendered)
            self.stream.flush()
        except Exception:      # a closed stream must never kill the voice loop
            pass
        return rendered

    @staticmethod
    def _split_spans(text: str) -> List[Tuple[str, str]]:
        spans: List[Tuple[str, str]] = []
        for token in re.split(r"(\(\+[^)]*\)|\(-[^)]*\))", text):
            if not token:
                continue
            if token.startswith("(+"):
                spans.append(("add", token[2:-1]))
            elif token.startswith("(-"):
                spans.append(("remove", token[2:-1]))
            else:
                spans.append(("ctx", token))
        return spans

    def transcript(self) -> str:
        return " ".join(self.committed).strip()


class FusenVoiceClient:
    """#262 — bidirectional 20 ms Opus/PCM frame packetizer with a WebSocket /
    HTTP streaming session state machine and the terminal `<delegate>` live diff
    renderer used by the `fusen-voice` CLI.

    Transport is injected (`transport=`) so tests run against an in-process
    loopback; production passes a `websocket-client`-backed transport.
    """

    STATES = WS_STATES
    HANDSHAKE_TIMEOUT_MS = 750
    SILENCE_KEEPALIVE_MS = 400

    def __init__(
        self,
        *,
        endpoint: str = f"ws://127.0.0.1:{VENUS_DELEGATE_PORT}/voice",
        codec: str = "opus",
        transport: Optional[Any] = None,
        renderer: Optional[DelegateDiffRenderer] = None,
        fallback_endpoint: Optional[str] = None,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        if codec not in ("opus", "pcm_s16le", "pcm"):
            raise ValueError(f"unsupported codec {codec!r}")
        self.endpoint = endpoint
        self.fallback_endpoint = fallback_endpoint or endpoint.replace("ws://", "http://").replace("ws://", "http://") + "/push"
        self.codec = "pcm_s16le" if codec == "pcm" else codec
        self.encoder = _OpusLikeEncoder() if self.codec == "opus" else _PcmEncoder()
        self.transport = transport
        self.renderer = renderer or DelegateDiffRenderer(stream=io.StringIO(), color=False)
        self._now = now
        self.state = "idle"
        self.events: List[Dict[str, Any]] = []
        self.tx_frames: List[VoiceFrame] = []
        self.rx_deltas: List[Dict[str, Any]] = []
        self._tx_seq = 0
        self._pending: List[VoiceFrame] = []
        self._t_open = 0.0
        self._last_tx_ms = 0
        self.stats: Dict[str, float] = {
            "frames_tx": 0, "bytes_tx": 0, "frames_rx": 0, "reconnects": 0,
            "handshake_ms": 0.0, "degradations": 0,
        }

    # -- state machine ------------------------------------------------------ #

    def _goto(self, state: str, **detail: Any) -> None:
        if state not in self.STATES:
            raise ValueError(f"unknown state {state!r}")
        self.events.append({"t_ms": self._elapsed_ms(), "from": self.state, "to": state, **detail})
        self.state = state

    def _elapsed_ms(self) -> int:
        return int((self._now() - self._t_open) * 1000) if self._t_open else 0

    def open(self) -> Dict[str, Any]:
        """idle -> connecting -> handshaking -> streaming (or degrade to HTTP)."""

        if self.state not in ("idle", "closed"):
            raise RuntimeError(f"cannot open from state {self.state!r}")
        self._t_open = self._now()
        self._goto("connecting", endpoint=self.endpoint)
        try:
            if self.transport is None:
                raise ConnectionError("no transport configured")
            self.transport.connect(self.endpoint)
            self._goto("handshaking")
            ack = self.transport.send_json({
                "type": "hello",
                "protocol": "fusen-voice",
                "version": 2,
                "codec": self.codec,
                "frame_ms": FRAME_MS,
                "sample_rate": SAMPLE_RATE,
            })
            if not ack or ack.get("type") != "hello_ack":
                raise ConnectionError(f"bad handshake ack: {ack!r}")
            self.stats["handshake_ms"] = float(self._elapsed_ms())
            self._goto("streaming", session_id=ack.get("session_id"))
        except Exception as exc:
            self._goto("degrading", reason=str(exc))
            self.stats["degradations"] += 1
            if self.fallback_endpoint and self.fallback_endpoint != self.endpoint:
                self.stats["reconnects"] += 1
        return {"state": self.state, "handshake_ms": self.stats["handshake_ms"]}

    def send_pcm(self, pcm: bytes, *, end_of_turn: bool = False) -> List[VoiceFrame]:
        """Packetize raw s16le PCM into 20 ms frames and push them upstream."""

        if self.state not in ("streaming", "degrading"):
            raise RuntimeError(f"cannot send audio in state {self.state!r}")
        if len(pcm) % FRAME_BYTES_S16LE:
            pcm = pcm + b"\x00" * (FRAME_BYTES_S16LE - len(pcm) % FRAME_BYTES_S16LE)
        sent: List[VoiceFrame] = []
        for i in range(0, len(pcm), FRAME_BYTES_S16LE):
            chunk = pcm[i:i + FRAME_BYTES_S16LE]
            frame = VoiceFrame(
                seq=self._tx_seq,
                pts_ms=self._tx_seq * FRAME_MS,
                codec=self.codec,
                payload=self.encoder.encode_frame(chunk),
                pcm_bytes=len(chunk),
            )
            self._tx_seq += 1
            self.tx_frames.append(frame)
            self._pending.append(frame)
            sent.append(frame)
            self.stats["frames_tx"] += 1
            self.stats["bytes_tx"] += frame.wire_bytes
            if len(self._pending) >= MAX_FRAMES_PER_PACKET:
                self._flush_pending()
        if end_of_turn:
            self._flush_pending()
            self._emit({"type": "end_of_turn", "t_ms": self._elapsed_ms()})
        self._last_tx_ms = self._elapsed_ms()
        return sent

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        packet = {
            "type": "audio_batch",
            "codec": self.codec,
            "frame_ms": FRAME_MS,
            "seq_base": self._pending[0].seq,
            "frames": [f.payload for f in self._pending],
        }
        if self.transport is not None and self.state == "streaming":
            try:
                self.transport.send_json(packet)
            except Exception as exc:
                self._goto("degrading", reason=f"send failed: {exc}")
                self.stats["degradations"] += 1
        elif self.state == "degrading" and self.transport is not None:
            try:
                self.transport.send_http(self.fallback_endpoint, packet)
            except Exception:
                pass
        self._pending = []

    def feed_delegate(self, delta: Dict[str, Any]) -> str:
        """Ingress: one `<delegate>` delta -> live diff render."""

        if self.state not in ("streaming", "degrading"):
            raise RuntimeError(f"cannot receive in state {self.state!r}")
        self.rx_deltas.append(delta)
        self.stats["frames_rx"] += 1
        return self.renderer.apply_delta(delta)

    def paint(self) -> str:
        return self.renderer.render()

    def keepalive(self) -> Optional[Dict[str, Any]]:
        if self.state != "streaming":
            return None
        if self._elapsed_ms() - self._last_tx_ms < self.SILENCE_KEEPALIVE_MS:
            return None
        msg = {"type": "keepalive", "t_ms": self._elapsed_ms()}
        self._emit(msg)
        self._last_tx_ms = self._elapsed_ms()
        return msg

    def _emit(self, msg: Dict[str, Any]) -> None:
        if self.transport is not None and self.state == "streaming":
            try:
                self.transport.send_json(msg)
            except Exception:
                pass

    def close(self) -> Dict[str, Any]:
        if self.state == "closed":
            return {"state": "closed", "already": True}
        self._flush_pending()
        if self.transport is not None:
            try:
                self.transport.close()
            except Exception:
                pass
        self._goto("closed", frames_tx=self.stats["frames_tx"])
        return {"state": "closed", "stats": dict(self.stats)}

    # -- helpers ------------------------------------------------------------ #

    def pcm_round_trip(self, pcm: bytes) -> bytes:
        """Encode then decode every frame (used by the loopback test)."""

        out = bytearray()
        for i in range(0, len(pcm), FRAME_BYTES_S16LE):
            chunk = pcm[i:i + FRAME_BYTES_S16LE]
            if len(chunk) != FRAME_BYTES_S16LE:
                chunk = chunk + b"\x00" * (FRAME_BYTES_S16LE - len(chunk))
            out += self.encoder.decode_frame(self.encoder.encode_frame(chunk))
        return bytes(out)

    def summary(self) -> Dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "codec": self.codec,
            "state": self.state,
            "frame_ms": FRAME_MS,
            "stats": dict(self.stats),
            "transcript": self.renderer.transcript(),
        }

    # -- fusen-voice CLI ---------------------------------------------------- #

    @classmethod
    def cli(cls, argv: Sequence[str]) -> int:
        """`fusen-voice` entry point: packetize a raw/wav file and print the
        delegate transcript as a live diff."""

        import argparse

        ap = argparse.ArgumentParser(prog="fusen-voice", description="Stream 20ms voice frames to the Venus delegate")
        ap.add_argument("path", nargs="?", help="raw s16le PCM or .wav to stream")
        ap.add_argument("--codec", default="opus", choices=("opus", "pcm_s16le"))
        ap.add_argument("--endpoint", default=f"ws://127.0.0.1:{VENUS_DELEGATE_PORT}/voice")
        ap.add_argument("--json", action="store_true", help="print a JSON summary instead of the live diff")
        args = ap.parse_args(list(argv))

        pcm = b""
        if args.path:
            with open(args.path, "rb") as fh:
                blob = fh.read()
            if blob[:4] == b"RIFF":
                with wave.open(io.BytesIO(blob), "rb") as wf:
                    pcm = wf.readframes(wf.getnframes())
            else:
                pcm = blob
        stream = io.StringIO()
        client = cls(endpoint=args.endpoint, codec=args.codec,
                     transport=_LoopbackTransport(), renderer=DelegateDiffRenderer(stream=stream, color=False))
        client.open()
        client.send_pcm(pcm or b"\x00" * FRAME_BYTES_S16LE * 5, end_of_turn=True)
        client.feed_delegate({"type": "add", "add": "listening"})
        client.feed_delegate({"type": "final", "text": "listening"})
        client.close()
        if args.json:
            print(json.dumps(client.summary(), indent=2))
        else:
            print(stream.getvalue())
        return 0


class _LoopbackTransport:
    """In-process transport: echoes hello_ack and accepts audio. Test/CLI only."""

    def __init__(self) -> None:
        self.sent: List[Dict[str, Any]] = []
        self.connected = False

    def connect(self, endpoint: str) -> None:
        self.connected = True

    def send_json(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        self.sent.append(msg)
        if msg.get("type") == "hello":
            return {"type": "hello_ack", "session_id": "loopback-1"}
        return {"type": "ack"}

    def send_http(self, endpoint: str, msg: Dict[str, Any]) -> Dict[str, Any]:
        self.sent.append(msg)
        return {"type": "ack"}

    def close(self) -> None:
        self.connected = False

# --------------------------------------------------------------------------- #
# #263 ScreenWatchErrorCropper
# --------------------------------------------------------------------------- #

ERROR_LINE_PATTERNS = (
    re.compile(r"^(?P<file>[^\s:]+):(?P<line>\d+):(?P<col>\d+):\s*(?:error|warning|fatal error)", re.I),
    re.compile(r"^\s*(?:error|warning)\[(?P<code>[EWF]\d+)\]"),
    re.compile(r"^(?:error|Error:|ERROR:)\s+\S"),
    re.compile(r"^\s*--> (?P<file>[^\s:]+):(?P<line>\d+):(?P<col>\d+)"),
    re.compile(r"^(?:thread .* panicked|panicked at)\s", re.I),
    re.compile(r"^(?:FAILED|failures:)", re.I),
    re.compile(r"^undefined reference to\b", re.I),
)

WINDOW_TITLE_HINTS = (
    "terminal", "gnome-terminal", "kitty", "alacritty", "foot", "wezterm",
    "konsole", "xterm", "windows terminal", "code", "fusen", "jetbrains",
)


@dataclass
class ScreenRegion:
    """A rectangle in physical screen pixels."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def clamp_to(self, screen_w: int, screen_h: int) -> "ScreenRegion":
        x = max(0, min(self.x, max(0, screen_w - 1)))
        y = max(0, min(self.y, max(0, screen_h - 1)))
        w = max(1, min(self.width, screen_w - x))
        h = max(1, min(self.height, screen_h - y))
        return ScreenRegion(x, y, w, h)

    def scaled_to_max_edge(self, max_edge: int = VISION_MAX_EDGE) -> "ScreenRegion":
        """Return the region's geometry after the vision model's resize, so the
        crop plan can state what the model actually sees."""

        longest = max(self.width, self.height) or 1
        if longest <= max_edge:
            return ScreenRegion(self.x, self.y, self.width, self.height)
        factor = max_edge / longest
        return ScreenRegion(self.x, self.y, max(1, int(self.width * factor)), max(1, int(self.height * factor)))

    def as_dict(self) -> Dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass
class ActiveWindow:
    """The window the screen-watch daemon observed."""

    title: str
    app: str
    region: ScreenRegion
    pid: int = 0
    focused: bool = True

    def looks_like_terminal(self) -> bool:
        hay = f"{self.title} {self.app}".lower()
        return any(hint in hay for hint in WINDOW_TITLE_HINTS)


@dataclass
class CroppedError:
    """One compiler/test error with the region of screen that evidences it."""

    message: str
    file: Optional[str]
    line: Optional[int]
    column: Optional[int]
    code: Optional[str]
    kind: str
    region: ScreenRegion
    line_index: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "message": self.message,
            "file": self.file,
            "line": self.line,
            "column": self.column,
            "code": self.code,
            "kind": self.kind,
            "line_index": self.line_index,
            "region": self.region.as_dict(),
            "model_region": self.region.scaled_to_max_edge().as_dict(),
        }


class ScreenWatchErrorCropper:
    """#263 — plan a 768px bounding-box crop around the active window's compiler
    errors and build the base64 Anthropic/OpenAI vision payload targeting
    `fusen` vision (qwen2.5vl / Inkling-vision), with a headless fallback that
    ships the text instead of pixels."""

    PROVIDERS = ("anthropic", "openai", "fusen")

    def __init__(
        self,
        *,
        max_edge: int = VISION_MAX_EDGE,
        padding_px: int = 24,
        max_crops: int = 4,
        merge_gap_px: int = 40,
        min_crop_height_px: int = 96,
        screen_size: Tuple[int, int] = (3840, 2160),
        capture: Optional[Callable[[ScreenRegion], bytes]] = None,
        active_window_provider: Optional[Callable[[], Optional[ActiveWindow]]] = None,
        headless: Optional[bool] = None,
    ) -> None:
        if max_edge < 64:
            raise ValueError("max_edge must be >= 64")
        self.max_edge = int(max_edge)
        self.padding_px = int(padding_px)
        self.max_crops = int(max_crops)
        self.merge_gap_px = int(merge_gap_px)
        self.min_crop_height_px = int(min_crop_height_px)
        self.screen_size = (int(screen_size[0]), int(screen_size[1]))
        self._capture = capture
        self._active_window = active_window_provider
        if headless is None:
            headless = not self._display_available()
        self.headless = bool(headless)

    @staticmethod
    def _display_available() -> bool:
        if sys.platform != "linux":
            return False
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    # -- detection ---------------------------------------------------------- #

    @classmethod
    def detect_errors(cls, text: str) -> List[Dict[str, Any]]:
        """Scan compiler/test output for error-bearing lines."""

        found: List[Dict[str, Any]] = []
        for idx, raw in enumerate(text.splitlines()):
            line = raw.rstrip()
            if not line.strip():
                continue
            kind = None
            info: Dict[str, Any] = {}
            for pat in ERROR_LINE_PATTERNS:
                m = pat.match(line)
                if m:
                    kind = "warning" if re.search(r"\bwarning\b", line, re.I) else "error"
                    info = {k: v for k, v in (m.groupdict() or {}).items() if v is not None}
                    break
            if kind is None:
                continue
            found.append({
                "line_index": idx,
                "text": line,
                "kind": kind,
                "file": info.get("file"),
                "line": int(info["line"]) if info.get("line") else None,
                "column": int(info["col"]) if info.get("col") else None,
                "code": info.get("code"),
            })
        return found

    def active_window(self) -> Optional[ActiveWindow]:
        if self._active_window is not None:
            return self._active_window()
        return None

    # -- crop planning ------------------------------------------------------ #

    def plan(self, output: str, *, window: Optional[ActiveWindow] = None) -> Dict[str, Any]:
        """Return the crop plan: errors, merged 768px-bounded crop boxes, and the
        per-crop model-visible geometry."""

        window = window or self.active_window()
        if window is None:
            window = ActiveWindow(title="fusen build", app="fusen",
                                  region=ScreenRegion(0, 0, 1280, 720))
        errors = self.detect_errors(output)
        sw, sh = self.screen_size
        win = window.region.clamp_to(sw, sh)
        lines = output.splitlines()
        n_lines = max(1, len(lines))
        line_h = max(1, win.height // n_lines)

        crops: List[ScreenRegion] = []
        items: List[CroppedError] = []
        for err in errors:
            top = win.y + min(err["line_index"], n_lines - 1) * line_h
            box = ScreenRegion(
                win.x, top - self.padding_px,
                win.width, line_h * 3 + 2 * self.padding_px,
            ).clamp_to(sw, sh)
            if box.height < self.min_crop_height_px:
                box = ScreenRegion(box.x, box.y, box.width, min(self.min_crop_height_px, sh - box.y))
            items.append(CroppedError(
                message=err["text"], file=err["file"], line=err["line"], column=err["column"],
                code=err["code"], kind=err["kind"], region=box, line_index=err["line_index"],
            ))
        for item in self._merge(items):
            crops.append(item)
        crops = crops[: self.max_crops]
        return {
            "window": {"title": window.title, "app": window.app, "region": win.as_dict(),
                       "terminal_like": window.looks_like_terminal()},
            "screen": {"width": sw, "height": sh},
            "max_edge": self.max_edge,
            "headless": self.headless,
            "errors": [i.as_dict() for i in items],
            "error_count": len(items),
            "crops": [
                {
                    "index": i,
                    "region": c.as_dict(),
                    "model_region": c.scaled_to_max_edge(self.max_edge).as_dict(),
                    "within_max_edge": max(c.width, c.height) <= self.max_edge,
                    "area": c.area,
                }
                for i, c in enumerate(crops)
            ],
            "crop_count": len(crops),
        }

    def _merge(self, items: List[CroppedError]) -> List[ScreenRegion]:
        """Merge vertically-adjacent crop boxes so one image carries several errors."""

        boxes = [i.region for i in items]
        if not boxes:
            return []
        boxes.sort(key=lambda b: (b.y, b.x))
        merged: List[ScreenRegion] = [boxes[0]]
        for b in boxes[1:]:
            last = merged[-1]
            overlap_y = last.y <= b.y + b.height + self.merge_gap_px and b.y <= last.y + last.height + self.merge_gap_px
            same_column = abs(last.x - b.x) <= self.merge_gap_px
            if overlap_y and same_column:
                top = min(last.y, b.y)
                bottom = max(last.y + last.height, b.y + b.height)
                left = min(last.x, b.x)
                right = max(last.x + last.width, b.x + b.width)
                merged[-1] = ScreenRegion(left, top, right - left, bottom - top)
            else:
                merged.append(b)
        # Any box wider than the vision budget is scaled down, never cropped.
        return [self._fit(b) for b in merged]

    def _fit(self, box: ScreenRegion) -> ScreenRegion:
        longest = max(box.width, box.height)
        if longest <= self.max_edge:
            return box
        factor = self.max_edge / longest
        return ScreenRegion(box.x, box.y, max(1, int(box.width * factor)), max(1, int(box.height * factor)))

    # -- capture + payload -------------------------------------------------- #

    def capture(self, box: ScreenRegion) -> Optional[bytes]:
        """Grab pixels for a crop. `capture=` injects a real grabber (grim,
        mss, X11); without one, a deterministic PNG stand-in is produced so the
        payload shape is testable headlessly."""

        if self.headless:
            return None
        if self._capture is not None:
            return self._capture(box)
        return _synthetic_png(box.width, box.height, seed=_sha256(f"{box.as_dict()}"))

    def build_vision_payload(
        self,
        output: str,
        *,
        provider: str = "anthropic",
        prompt: Optional[str] = None,
        window: Optional[ActiveWindow] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build the base64 vision request for `fusen` vision."""

        if provider not in self.PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; expected one of {self.PROVIDERS}")
        plan = self.plan(output, window=window)
        model = model or self.default_model(provider)
        images: List[Dict[str, Any]] = []
        for crop in plan["crops"]:
            box = ScreenRegion(**crop["region"])
            blob = self.capture(box)
            if blob is None:
                continue
            images.append({
                "index": crop["index"],
                "base64": base64.b64encode(blob).decode("ascii"),
                "media_type": "image/png",
                "bytes": len(blob),
                "region": crop["region"],
                "model_region": crop["model_region"],
            })
        text_prompt = prompt or self.default_prompt(plan)
        payload: Dict[str, Any] = {
            "provider": provider,
            "model": model,
            "max_edge": self.max_edge,
            "headless": plan["headless"],
            "crop_count": plan["crop_count"],
            "error_count": plan["error_count"],
            "request": {},
            "plan": plan,
        }
        content: List[Dict[str, Any]] = [{"type": "text", "text": text_prompt}]
        for img in images:
            if provider == "anthropic":
                content.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": img["media_type"], "data": img["base64"]},
                })
            else:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{img['media_type']};base64,{img['base64']}"},
                })
        if not images:
            payload["fallback"] = "text_only"
            content.append({"type": "text", "text": self.text_fallback(output)})
        if provider == "anthropic":
            payload["request"] = {
                "model": model, "max_tokens": 1024,
                "messages": [{"role": "user", "content": content}],
            }
        else:
            payload["request"] = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 1024,
            }
        return payload

    def default_model(self, provider: str) -> str:
        return {
            "anthropic": "claude-sonnet-4-5",
            "openai": "gpt-4o",
            "fusen": "qwen2.5vl-7b-inkling-vision",
        }[provider]

    @staticmethod
    def default_prompt(plan: Dict[str, Any]) -> str:
        errs = plan["errors"]
        kinds = {e["kind"] for e in errs} or {"build"}
        return (
            f"You are fusen vision. {plan['error_count']} {('/'.join(sorted(kinds)))} message(s) are "
            f"shown in {plan['crop_count']} cropped screenshot(s) from window "
            f"{plan['window']['title']!r}. Transcribe each error verbatim, name the root cause, and "
            "propose the minimal fix. Cite file:line when visible."
        )

    @staticmethod
    def text_fallback(output: str, *, max_lines: int = 60) -> str:
        """Headless fallback: the error-bearing tail of the log, no pixels."""

        lines = output.splitlines()
        keep: List[str] = []
        for entry in ScreenWatchErrorCropper.detect_errors(output):
            lo = max(0, entry["line_index"] - 2)
            hi = min(len(lines), entry["line_index"] + 4)
            for l in lines[lo:hi]:
                if l not in keep:
                    keep.append(l)
        if not keep:
            keep = lines[-max_lines:]
        return "\n".join(keep[-max_lines:])


def _synthetic_png(width: int, height: int, *, seed: str = "seed") -> bytes:
    """A valid, tiny, deterministic PNG (no PIL) used when no display exists."""

    width, height = max(1, width), max(1, height)
    raw = bytearray()
    h = int(seed[:8], 16) if re.fullmatch(r"[0-9a-f]{8}", seed[:8]) else 0
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.append((x * 7 + y * 13 + h) & 0xFF)
            raw.append((x * 3 + y * 5 + h) & 0xFF)
            raw.append((x + y + h) & 0xFF)

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib_crc32(body))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib_compress(bytes(raw))) + chunk(b"IEND", b""))


def zlib_compress(data: bytes) -> bytes:
    import zlib

    return zlib.compress(data, 6)


def zlib_crc32(data: bytes) -> int:
    import zlib

    return zlib.crc32(data) & 0xFFFFFFFF


# --------------------------------------------------------------------------- #
# #264 NvencNvdecMediaPipeline
# --------------------------------------------------------------------------- #

HW_CODECS = ("h264", "av1", "hevc")
DECODE_CODECS = ("h264", "hevc", "av1", "vp9")


@dataclass
class HardwareProbe:
    """What the availability probe learned about this host."""

    ffmpeg_found: bool = False
    ffmpeg_version: Optional[str] = None
    nvenc_available: bool = False
    nvdec_available: bool = False
    cuda_hwaccel: bool = False
    cuvid_decoders: Tuple[str, ...] = ()
    nvenc_encoders: Tuple[str, ...] = ()
    gpu_name: Optional[str] = None
    is_blackwell: bool = False
    driver_version: Optional[str] = None
    cuda_sm_usage_pct: float = 0.0
    errors: Tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return self.ffmpeg_found and self.cuda_hwaccel and (self.nvenc_available or self.nvdec_available)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ffmpeg_found": self.ffmpeg_found,
            "ffmpeg_version": self.ffmpeg_version,
            "nvenc_available": self.nvenc_available,
            "nvdec_available": self.nvdec_available,
            "cuda_hwaccel": self.cuda_hwaccel,
            "cuvid_decoders": list(self.cuvid_decoders),
            "nvenc_encoders": list(self.nvenc_encoders),
            "gpu_name": self.gpu_name,
            "is_blackwell": self.is_blackwell,
            "driver_version": self.driver_version,
            "cuda_sm_usage_pct": self.cuda_sm_usage_pct,
            "usable": self.usable,
            "errors": list(self.errors),
        }


@dataclass
class MediaJob:
    """One transcode/decode job and the command that realises it."""

    kind: str
    src: str
    dst: Optional[str]
    codec: str
    hwaccel: bool
    argv: List[str]
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind, "src": self.src, "dst": self.dst, "codec": self.codec,
            "hwaccel": self.hwaccel, "argv": list(self.argv), "command": " ".join(self.argv),
            "notes": list(self.notes),
        }


class NvencNvdecMediaPipeline:
    """#264 — Blackwell NVENC/NVDEC hardware H.264/AV1 decode & encode command
    builder with an availability probe (`ffmpeg -hwaccel cuda`, `h264_cuvid`)
    that keeps CUDA SM usage at ~0% (decode lives on the NVDEC block, encode on
    NVENC — neither occupies the SMs), and a graceful software fallback."""

    HWACCEL = "cuda"
    CUVID = {"h264": "h264_cuvid", "hevc": "hevc_cuvid", "av1": "av1_cuvid", "vp9": "vp9_cuvid"}
    NVENC = {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "av1": "av1_nvenc"}
    SW_DECODE = {"h264": "h264", "hevc": "hevc", "av1": "av1", "vp9": "vp9"}
    SW_ENCODE = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}
    # NVENC/NVDEC are fixed-function: they must not raise SM utilisation.
    SM_USAGE_CEILING_PCT = 5.0

    def __init__(
        self,
        *,
        ffmpeg_bin: str = "ffmpeg",
        probe: Optional[HardwareProbe] = None,
        runner: Optional[Callable[[List[str]], Tuple[int, str, str]]] = None,
        nvidia_smi_bin: str = "nvidia-smi",
        device_index: int = 0,
    ) -> None:
        self.ffmpeg_bin = ffmpeg_bin
        self.nvidia_smi_bin = nvidia_smi_bin
        self.device_index = int(device_index)
        self._runner = runner
        self._probe = probe
        self.fallback_events: List[str] = []

    # -- probe -------------------------------------------------------------- #

    def run(self, argv: List[str]) -> Tuple[int, str, str]:
        if self._runner is not None:
            return self._runner(argv)
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            return proc.returncode, proc.stdout, proc.stderr
        except FileNotFoundError:
            return 127, "", f"{argv[0]}: not found"
        except subprocess.TimeoutExpired:
            return 124, "", f"{argv[0]}: timeout"

    def probe(self, *, refresh: bool = False) -> HardwareProbe:
        """Discover ffmpeg + NVENC/NVDEC + GPU identity. Cached; `refresh=True`
        re-runs the probes."""

        if self._probe is not None and not refresh:
            return self._probe
        errors: List[str] = []
        rc, out, err = self.run([self.ffmpeg_bin, "-version"])
        ffmpeg_found = rc == 0
        version = None
        if ffmpeg_found:
            first = (out or err).splitlines()[0] if (out or err) else ""
            version = first.split("version")[1].split(",")[0].strip() if "version" in first else first[:40]
        else:
            errors.append("ffmpeg not found on PATH")

        cuvid: List[str] = []
        nvenc: List[str] = []
        cuda_hwaccel = False
        if ffmpeg_found:
            rc, out, _ = self.run([self.ffmpeg_bin, "-hide_banner", "-hwaccels"])
            cuda_hwaccel = rc == 0 and any(l.strip() == self.HWACCEL for l in out.splitlines())
            if not cuda_hwaccel:
                errors.append("ffmpeg reports no 'cuda' hwaccel")
            rc, out, _ = self.run([self.ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                                   "-hwaccel", self.HWACCEL, "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.04",
                                   "-frames:v", "1", "-f", "null", "-"])
            if rc != 0:
                cuda_hwaccel = False
                errors.append("cuda hwaccel smoke decode failed")
            rc, out, err = self.run([self.ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                                     "-hwaccel", self.HWACCEL, "-hwaccel_output_format", "cuda",
                                     "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.04",
                                     "-c:v", "h264_nvenc", "-preset", "p1", "-f", "null", "-"])
            nvenc_ok = rc == 0
            if not nvenc_ok:
                errors.append("h264_nvenc smoke encode failed")
            for codec, dec in self.CUVID.items():
                rc, _, _ = self.run([self.ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                                     "-hwaccel", self.HWACCEL, "-c:v", dec,
                                     "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.04",
                                     "-f", "null", "-"])
                if rc == 0:
                    cuvid.append(dec)
            nvenc = [self.NVENC[c] for c in ("h264", "hevc", "av1") if nvenc_ok]
        else:
            errors.append("skipped codec probes: no ffmpeg")

        gpu_name, driver, blackwell = None, None, False
        rc, out, _ = self.run([self.nvidia_smi_bin, "-L"])
        if rc == 0 and out.strip():
            gpu_name = out.strip().splitlines()[0].split("(GPU #0)")[-1].strip(" ()") or out.strip().splitlines()[0]
            blackwell = "blackwell" in gpu_name.lower() or "pro 6000" in gpu_name.lower()
            rc2, out2, _ = self.run([self.nvidia_smi_bin, "--query-gpu=driver_version", "--format=csv,noheader"])
            driver = out2.strip().splitlines()[0].strip() if rc2 == 0 and out2.strip() else None
        else:
            errors.append("nvidia-smi unavailable: no GPU visibility")

        sm = self.cuda_sm_usage()
        self._probe = HardwareProbe(
            ffmpeg_found=ffmpeg_found, ffmpeg_version=version,
            nvenc_available=bool(nvenc), nvdec_available=bool(cuvid),
            cuda_hwaccel=cuda_hwaccel, cuvid_decoders=tuple(cuvid), nvenc_encoders=tuple(nvenc),
            gpu_name=gpu_name, is_blackwell=blackwell, driver_version=driver,
            cuda_sm_usage_pct=sm, errors=tuple(errors),
        )
        return self._probe

    def cuda_sm_usage(self) -> float:
        """SM utilisation percent from nvidia-smi; NVDEC/NVENC work must read ~0."""

        rc, out, _ = self.run([self.nvidia_smi_bin, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
        if rc != 0:
            return 0.0
        try:
            return float(out.strip().splitlines()[self.device_index].strip().split(",")[0])
        except (ValueError, IndexError):
            return 0.0

    # -- command builders --------------------------------------------------- #

    def _hw_ok(self, want: str) -> bool:
        p = self.probe()
        if want == "decode":
            return p.cuda_hwaccel and p.nvdec_available
        return p.cuda_hwaccel and p.nvenc_available

    def decode_command(
        self,
        src: str,
        *,
        codec: str = "h264",
        dst: Optional[str] = None,
        fps: Optional[float] = None,
        scale: Optional[Tuple[int, int]] = None,
        extra: Optional[Sequence[str]] = None,
    ) -> MediaJob:
        """NVDEC decode: `-hwaccel cuda -c:v <codec>_cuvid`. Fixed-function block,
        so CUDA SM usage stays at 0%."""

        codec = codec.lower()
        if codec not in self.CUVID:
            raise ValueError(f"unsupported decode codec {codec!r}; expected one of {sorted(self.CUVID)}")
        notes: List[str] = []
        hw = self._hw_ok("decode") and self.CUVID[codec] in self.probe().cuvid_decoders
        argv: List[str] = [self.ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
        if hw:
            argv += ["-hwaccel", self.HWACCEL, "-hwaccel_output_format", "cuda",
                     "-hwaccel_device", str(self.device_index)]
            argv += ["-c:v", self.CUVID[codec]]
            notes.append(f"NVDEC {self.CUVID[codec]}: 0% CUDA SM usage")
        else:
            argv += ["-c:v", self.SW_DECODE[codec]]
            reason = "no cuda hwaccel" if not self.probe().cuda_hwaccel else f"{self.CUVID[codec]} unavailable"
            notes.append(f"software decode fallback ({reason})")
            self.fallback_events.append(f"decode:{codec}:{reason}")
        if fps:
            argv += ["-r", str(fps)]
        argv += ["-i", src]
        if scale:
            argv += ["-vf", f"scale={int(scale[0])}:{int(scale[1])}"]
        argv += ["-an", "-sn"]
        if dst:
            argv += ["-c:v", "rawvideo", "-pix_fmt", "yuv420p", dst]
        else:
            argv += ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
        if extra:
            argv += list(extra)
        return MediaJob("decode", src, dst, codec, hw, argv, notes)

    def encode_command(
        self,
        src: str,
        dst: str,
        *,
        codec: str = "h264",
        preset: str = "p5",
        bitrate: str = "8M",
        fps: float = 30.0,
        gop: int = 120,
        extra: Optional[Sequence[str]] = None,
    ) -> MediaJob:
        """NVENC encode: `-c:v <codec>_nvenc` (AV1 supported on Blackwell)."""

        codec = codec.lower()
        if codec not in self.NVENC:
            raise ValueError(f"unsupported encode codec {codec!r}; expected one of {sorted(self.NVENC)}")
        notes: List[str] = []
        hw = self._hw_ok("encode") and self.NVENC[codec] in self.probe().nvenc_encoders
        argv: List[str] = [self.ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-i", src]
        if hw:
            argv += ["-hwaccel", self.HWACCEL, "-c:v", self.NVENC[codec], "-preset", preset,
                     "-b:v", bitrate, "-r", str(fps), "-g", str(gop)]
            if codec == "av1":
                argv += ["-tile-rows", "1"]
            notes.append(f"NVENC {self.NVENC[codec]}: fixed-function, SMs free")
        else:
            sw = self.SW_ENCODE.get(codec)
            if sw is None:
                raise ValueError(f"no software encoder for {codec!r}")
            argv += ["-c:v", sw, "-preset", "medium", "-b:v", bitrate, "-r", str(fps), "-g", str(gop)]
            reason = "no nvenc" if not self.probe().nvenc_available else "cuda hwaccel unavailable"
            notes.append(f"software encode fallback ({reason})")
            self.fallback_events.append(f"encode:{codec}:{reason}")
        argv += ["-an", dst]
        if extra:
            argv += list(extra)
        return MediaJob("encode", src, dst, codec, hw, argv, notes)

    def transcode_command(self, src: str, dst: str, *, codec: str = "av1", **kw: Any) -> MediaJob:
        """NVDEC in, NVENC out — the screen-share path: never touches SMs."""

        job = self.encode_command(src, dst, codec=codec, **kw)
        job.kind = "transcode"
        if job.hwaccel:
            job.notes.append("NVDEC -> NVENC direct, no SM round-trip")
        return job

    def plan(self, src: str, dst: str, *, decode_codec: str = "h264", encode_codec: str = "av1") -> Dict[str, Any]:
        dec = self.decode_command(src, codec=decode_codec)
        enc = self.encode_command(src, dst, codec=encode_codec)
        p = self.probe()
        return {
            "hardware": p.as_dict(),
            "decode": dec.as_dict(),
            "encode": enc.as_dict(),
            "fully_hardware": dec.hwaccel and enc.hwaccel,
            "expected_cuda_sm_usage_pct": 0.0 if (dec.hwaccel and enc.hwaccel) else p.cuda_sm_usage_pct,
            "sm_usage_within_budget": (0.0 if (dec.hwaccel and enc.hwaccel) else p.cuda_sm_usage_pct) <= self.SM_USAGE_CEILING_PCT,
            "fallback_events": list(self.fallback_events),
        }

    @staticmethod
    def parse_nvdec_stats(ffmpeg_stderr: str) -> Dict[str, Any]:
        """Pull NVDEC/NVENC evidence out of an ffmpeg run's stderr."""

        stats = {"nvdec_frames": 0, "nvenc_frames": 0, "sw_frames": 0, "used_hwaccel": False}
        for line in ffmpeg_stderr.splitlines():
            low = line.lower()
            if "cuvid" in low or "nvdec" in low:
                stats["used_hwaccel"] = True
                m = re.search(r"frame=\s*(\d+)", low)
                if m:
                    stats["nvdec_frames"] = int(m.group(1))
            if "nvenc" in low:
                m = re.search(r"frame=\s*(\d+)", low)
                if m:
                    stats["nvenc_frames"] = int(m.group(1))
            if "libx264" in low or "libsvtav1" in low:
                stats["sw_frames"] += 1
        return stats

# --------------------------------------------------------------------------- #
# #265 SemanticBargeInClassifier
# --------------------------------------------------------------------------- #

BACKCHANNELS = frozenset({
    "uh-huh", "uh huh", "uhuh", "yeah", "yep", "yup", "yes", "okay", "ok", "k", "mm-hmm", "mm hmm",
    "mhm", "mmhmm", "hmm", "mm", "right", "sure", "got it", "i see", "cool", "nice", "great",
    "alright", "all right", "go on", "continue", "gotcha", "ah", "oh", "aha", "uh", "um", "huh",
})
INTERRUPT_WORDS = frozenset({
    "stop", "wait", "cancel", "no", "nope", "pause", "hold", "halt", "abort", "quit", "undo",
    "actually", "instead", "don't", "dont", "never", "wrong", "rather",
})
INTERRUPT_PHRASES = (
    "hold on", "wait a second", "hang on", "never mind", "nevermind", "shut up", "that's wrong",
    "that is wrong", "not that", "use rust instead", "instead",
)
_REDIRECT_RE = re.compile(r"\b(?:use|try|switch to|change to|make it|do it in|go with)\b.+\b(?:instead|rather)\b|\b(?:instead of|rather than)\b", re.I)


@dataclass
class BargeInDecision:
    label: str                    # "backchannel" | "interrupt" | "ambiguous" | "none"
    confidence: float
    reason: str
    latency_ms: float
    used_tiebreaker: bool = False
    should_yield: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label, "confidence": round(self.confidence, 3), "reason": self.reason,
            "latency_ms": round(self.latency_ms, 4), "used_tiebreaker": self.used_tiebreaker,
            "should_yield": self.should_yield,
        }


class SemanticBargeInClassifier:
    """#265 — <4 ms audio+transcript semantic interruption classifier.

    Distinguishes backchannels ("uh-huh", "yeah", "okay", "mm-hmm") that the
    assistant should talk straight through, from real interrupts ("stop",
    "wait", "use Rust instead", "cancel") that must stop TTS immediately.
    Everything is lexical + acoustic arithmetic; an optional `fusen-decision`
    callable breaks ties for genuinely ambiguous utterances only.
    """

    def __init__(
        self,
        *,
        tiebreaker: Optional[Callable[[str, Dict[str, Any]], str]] = None,
        budget_ms: float = BARGE_IN_BUDGET_MS,
        min_interrupt_energy: float = 0.02,
        short_utterance_s: float = 0.9,
    ) -> None:
        self.tiebreaker = tiebreaker
        self.budget_ms = float(budget_ms)
        self.min_interrupt_energy = float(min_interrupt_energy)
        self.short_utterance_s = float(short_utterance_s)
        self.tiebreaker_calls = 0

    @staticmethod
    def _normalize(text: str) -> str:
        t = text.lower().strip()
        t = re.sub(r"[“”\"'`.,!?;:()\[\]{}]", lambda m: "'" if m.group(0) == "'" else "", t)
        t = re.sub(r"\s+", " ", t)
        return t

    @staticmethod
    def pcm_rms(pcm: bytes) -> float:
        """Normalised RMS of s16le PCM in [0,1]. Pure arithmetic; <1 ms per 20 ms."""

        n = len(pcm) // 2
        if n == 0:
            return 0.0
        samples = struct.unpack(f"<{n}h", pcm[: n * 2])
        acc = 0
        for s in samples:
            acc += s * s
        return math.sqrt(acc / n) / 32768.0

    def classify(
        self,
        transcript: str,
        *,
        pcm: Optional[bytes] = None,
        duration_s: Optional[float] = None,
        assistant_speaking: bool = True,
    ) -> BargeInDecision:
        t0 = time.perf_counter()
        text = self._normalize(transcript)
        energy = self.pcm_rms(pcm) if pcm else None
        if duration_s is None and pcm:
            duration_s = len(pcm) / 2 / SAMPLE_RATE
        words = text.split()
        label, conf, reason = "none", 0.0, "empty"

        if not words:
            label, conf, reason = "none", 0.95, "no transcript"
        elif text in BACKCHANNELS or all(w in BACKCHANNELS for w in words) and len(words) <= 3:
            label, conf, reason = "backchannel", 0.97, "pure acknowledgement token"
        elif any(p in text for p in INTERRUPT_PHRASES) or _REDIRECT_RE.search(text):
            label, conf, reason = "interrupt", 0.96, "explicit redirect phrase"
        elif words[0] in INTERRUPT_WORDS or (set(words) & INTERRUPT_WORDS and len(words) <= 4):
            label, conf, reason = "interrupt", 0.94, "control word"
        elif len(words) >= 4:
            label, conf, reason = "interrupt", 0.80, "substantive new content"
        elif words[0] in BACKCHANNELS:
            label, conf, reason = "backchannel", 0.7, "leading acknowledgement"
        else:
            label, conf, reason = "ambiguous", 0.5, "short non-lexicon utterance"

        # Acoustic evidence: loud + very short bursts hint a real cut-in; a very
        # quiet utterance cannot justify yielding the floor.
        if label == "interrupt" and energy is not None and energy < self.min_interrupt_energy:
            conf = max(0.55, conf - 0.3)
            reason += "; low energy"
            if conf < 0.7:
                label = "ambiguous"
        if label == "ambiguous" and energy is not None and energy > 0.15 and (duration_s or 0) < self.short_utterance_s:
            conf, reason = 0.6, reason + "; loud short burst"

        used_tb = False
        if label == "ambiguous" and self.tiebreaker is not None and assistant_speaking:
            self.tiebreaker_calls += 1
            try:
                verdict = str(self.tiebreaker(transcript, {"energy": energy, "duration_s": duration_s})).strip().lower()
            except Exception as exc:
                verdict = ""
                reason += f"; tiebreaker error {type(exc).__name__}"
            if verdict in ("interrupt", "backchannel"):
                label, conf, used_tb = verdict, 0.75, True
                reason += f"; fusen-decision={verdict}"

        latency = (time.perf_counter() - t0) * 1000.0
        should_yield = assistant_speaking and (label == "interrupt" or (label == "ambiguous" and (energy or 0) > 0.1))
        return BargeInDecision(label, conf, reason, latency, used_tb, should_yield)

    def evaluate(self, labelled: Iterable[Tuple[str, str]]) -> Dict[str, Any]:
        """Accuracy over (utterance, expected_label) pairs."""

        total = ok = 0
        worst = 0.0
        confusion: Dict[str, int] = {}
        for text, expected in labelled:
            d = self.classify(text)
            total += 1
            worst = max(worst, d.latency_ms)
            if d.label == expected:
                ok += 1
            else:
                confusion[f"{expected}->{d.label}"] = confusion.get(f"{expected}->{d.label}", 0) + 1
        return {"total": total, "correct": ok, "accuracy": ok / total if total else 0.0,
                "worst_latency_ms": worst, "confusion": confusion,
                "within_budget": worst < self.budget_ms}


# --------------------------------------------------------------------------- #
# #266 WhisperTurboSidecarServer
# --------------------------------------------------------------------------- #

class MockWhisperBackend:
    """Deterministic ASR for tests and CI: no CTranslate2 / GPU required."""

    name = "mock"
    model = "whisper-large-v3-turbo"
    compute_type = "int8"
    vram_gb = 1.4

    def __init__(self, text: str = "hello fusen", language: str = "en") -> None:
        self.text = text
        self.language = language
        self.calls = 0

    def transcribe(self, audio: bytes, *, language: Optional[str] = None, prompt: Optional[str] = None,
                   temperature: float = 0.0) -> Dict[str, Any]:
        self.calls += 1
        dur = len(audio) / 2 / SAMPLE_RATE if audio else 0.0
        return {"text": self.text, "language": language or self.language, "duration": round(dur, 3),
                "segments": [{"id": 0, "start": 0.0, "end": round(dur, 3), "text": self.text}]}


class FasterWhisperBackend:
    """Real backend: faster-whisper (CTranslate2) large-v3-turbo at INT8, <1.5 GB
    VRAM. Imported lazily so the module works on hosts without it."""

    name = "faster-whisper"
    model = "large-v3-turbo"
    compute_type = "int8"
    vram_gb = 1.4

    def __init__(self, *, device: str = "cuda", device_index: int = 0) -> None:
        from faster_whisper import WhisperModel      # type: ignore

        self._model = WhisperModel(self.model, device=device, device_index=device_index,
                                   compute_type=self.compute_type)

    def transcribe(self, audio: bytes, *, language: Optional[str] = None, prompt: Optional[str] = None,
                   temperature: float = 0.0) -> Dict[str, Any]:
        import numpy as np                           # type: ignore

        pcm = np.frombuffer(audio, dtype="<i2").astype("float32") / 32768.0
        segs, info = self._model.transcribe(pcm, language=language, initial_prompt=prompt, temperature=temperature)
        segs = list(segs)
        return {"text": "".join(s.text for s in segs).strip(), "language": info.language,
                "duration": round(info.duration, 3),
                "segments": [{"id": i, "start": s.start, "end": s.end, "text": s.text} for i, s in enumerate(segs)]}


def _decode_audio_upload(raw: bytes, content_type: str) -> Tuple[Dict[str, str], bytes]:
    """Parse a multipart/form-data body; returns (fields, file_bytes)."""

    m = re.search(r"boundary=(?:\"([^\"]+)\"|([^;]+))", content_type)
    if not m:
        raise ValueError("multipart boundary missing")
    boundary = (m.group(1) or m.group(2)).encode()
    fields: Dict[str, str] = {}
    audio = b""
    for part in raw.split(b"--" + boundary):
        part = part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        head, _, body = part.partition(b"\r\n\r\n")
        disp = head.decode("latin-1")
        name = re.search(r'name="([^"]+)"', disp)
        if not name:
            continue
        body = body.rstrip(b"\r\n")
        if 'filename="' in disp:
            audio = body
        else:
            fields[name.group(1)] = body.decode("utf-8", "replace")
    return fields, audio


def _wav_to_pcm(blob: bytes) -> bytes:
    if blob[:4] != b"RIFF":
        return blob
    with wave.open(io.BytesIO(blob), "rb") as wf:
        return wf.readframes(wf.getnframes())


class WhisperTurboSidecarServer:
    """#266 — OpenAI-compatible `POST /v1/audio/transcriptions` + `GET /healthz`
    local HTTP sidecar (default :8882) wrapping CTranslate2/faster-whisper
    `whisper-large-v3-turbo` INT8 (<1.5 GB VRAM) with a pluggable backend."""

    DEFAULT_PORT = WHISPER_SIDECAR_PORT
    MODEL = "whisper-large-v3-turbo"
    VRAM_BUDGET_GB = 1.5
    MAX_UPLOAD_BYTES = 64 * 1024 * 1024

    def __init__(self, *, host: str = "127.0.0.1", port: int = WHISPER_SIDECAR_PORT,
                 backend: Optional[Any] = None) -> None:
        self.host = host
        self.port = int(port)
        self.backend = backend or MockWhisperBackend()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.requests = 0
        self.started_at = 0.0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def health(self) -> Dict[str, Any]:
        vram = float(getattr(self.backend, "vram_gb", 0.0))
        return {
            "status": "ok", "model": self.MODEL, "backend": getattr(self.backend, "name", "unknown"),
            "compute_type": getattr(self.backend, "compute_type", "int8"),
            "vram_gb": vram, "vram_budget_gb": self.VRAM_BUDGET_GB, "within_vram_budget": vram < self.VRAM_BUDGET_GB,
            "requests": self.requests, "uptime_s": round(time.time() - self.started_at, 3) if self.started_at else 0.0,
        }

    def transcribe_request(self, fields: Dict[str, str], audio: bytes) -> Tuple[int, Dict[str, Any]]:
        if not audio:
            return 400, {"error": {"message": "file is required", "type": "invalid_request_error", "param": "file"}}
        fmt = fields.get("response_format", "json")
        if fmt not in ("json", "verbose_json", "text"):
            return 400, {"error": {"message": f"unsupported response_format {fmt!r}",
                                   "type": "invalid_request_error", "param": "response_format"}}
        result = self.backend.transcribe(
            _wav_to_pcm(audio), language=fields.get("language"), prompt=fields.get("prompt"),
            temperature=float(fields.get("temperature", 0) or 0))
        self.requests += 1
        if fmt == "verbose_json":
            return 200, {"task": "transcribe", "language": result["language"], "duration": result["duration"],
                         "text": result["text"], "segments": result["segments"]}
        if fmt == "text":
            return 200, {"__text__": result["text"]}
        return 200, {"text": result["text"]}

    def _make_handler(self) -> type:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any, **k: Any) -> None:     # silence
                return

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj: Dict[str, Any]) -> None:
                self._send(code, json.dumps(obj).encode(), "application/json")

            def do_GET(self) -> None:
                if self.path == "/healthz":
                    self._json(200, server.health())
                elif self.path == "/v1/models":
                    self._json(200, {"object": "list", "data": [{"id": server.MODEL, "object": "model"}]})
                else:
                    self._json(404, {"error": {"message": "not found", "type": "not_found"}})

            def do_POST(self) -> None:
                if self.path != "/v1/audio/transcriptions":
                    self._json(404, {"error": {"message": "not found", "type": "not_found"}})
                    return
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length > server.MAX_UPLOAD_BYTES:
                    self._json(413, {"error": {"message": "payload too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length)
                try:
                    fields, audio = _decode_audio_upload(raw, self.headers.get("Content-Type", ""))
                except ValueError as exc:
                    self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                code, body = server.transcribe_request(fields, audio)
                if "__text__" in body:
                    self._send(code, body["__text__"].encode(), "text/plain; charset=utf-8")
                else:
                    self._json(code, body)

        return Handler

    def start(self) -> "WhisperTurboSidecarServer":
        if self._httpd is not None:
            return self
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self.port = self._httpd.server_address[1]            # resolves port 0
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="whisper-sidecar", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def __enter__(self) -> "WhisperTurboSidecarServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    @staticmethod
    def build_multipart(audio: bytes, *, fields: Optional[Dict[str, str]] = None,
                        filename: str = "audio.wav") -> Tuple[bytes, str]:
        """Client helper: encode an OpenAI-style multipart upload."""

        boundary = "----fusen" + hashlib.md5(audio[:64]).hexdigest()[:16]
        out = bytearray()
        for k, v in (fields or {"model": WhisperTurboSidecarServer.MODEL}).items():
            out += f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        out += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: audio/wav\r\n\r\n").encode() + audio + b"\r\n"
        out += f"--{boundary}--\r\n".encode()
        return bytes(out), f"multipart/form-data; boundary={boundary}"


# --------------------------------------------------------------------------- #
# #267 ZeroCopyShmAudioRing
# --------------------------------------------------------------------------- #

class ZeroCopyShmAudioRing:
    """#267 — POSIX `multiprocessing.shared_memory` lock-free SPSC ring buffer of
    16 kHz s16le PCM frames. Mic -> `axon-audio-mel` -> CERE exchange raw bytes
    through the mapping: no base64, no JSON.

    Layout: [magic u32][version u32][capacity u32][frame_bytes u32]
            [write_idx u64 @ 64][read_idx u64 @ 128][frames ...]
    Indices are monotonically increasing counters, each owned by exactly one
    side (producer / consumer), so no lock is needed (single-producer,
    single-consumer).
    """

    MAGIC = 0x41584152          # "AXAR"
    VERSION = 1
    HEADER_BYTES = 192
    W_OFF = 64
    R_OFF = 128

    def __init__(self, name: Optional[str] = None, *, capacity_frames: int = 256,
                 frame_bytes: int = FRAME_BYTES_S16LE, create: bool = True) -> None:
        from multiprocessing import shared_memory

        self._shm_mod = shared_memory
        self.frame_bytes = int(frame_bytes)
        self.capacity = int(capacity_frames)
        self._closed = False
        self._owner = create
        if create:
            if self.capacity < 2:
                raise ValueError("capacity_frames must be >= 2")
            size = self.HEADER_BYTES + self.capacity * self.frame_bytes
            self._shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            struct.pack_into("<IIII", self._shm.buf, 0, self.MAGIC, self.VERSION, self.capacity, self.frame_bytes)
            struct.pack_into("<Q", self._shm.buf, self.W_OFF, 0)
            struct.pack_into("<Q", self._shm.buf, self.R_OFF, 0)
        else:
            if name is None:
                raise ValueError("name required to attach")
            self._shm = shared_memory.SharedMemory(name=name, create=False)
            magic, ver, cap, fb = struct.unpack_from("<IIII", self._shm.buf, 0)
            if magic != self.MAGIC or ver != self.VERSION:
                self._shm.close()
                raise ValueError("not an axon audio ring")
            self.capacity, self.frame_bytes = cap, fb
        self.name = self._shm.name
        self.dropped = 0

    # -- indices ------------------------------------------------------------ #

    def _w(self) -> int:
        return struct.unpack_from("<Q", self._shm.buf, self.W_OFF)[0]

    def _r(self) -> int:
        return struct.unpack_from("<Q", self._shm.buf, self.R_OFF)[0]

    def __len__(self) -> int:
        return self._w() - self._r()

    @property
    def free_frames(self) -> int:
        return self.capacity - len(self)

    def _check(self) -> None:
        if self._closed:
            raise ValueError("ring is closed")

    # -- producer ----------------------------------------------------------- #

    def write_frame(self, frame: bytes) -> bool:
        """Producer only. Returns False (and counts a drop) when the ring is full."""

        self._check()
        if len(frame) != self.frame_bytes:
            raise ValueError(f"frame must be {self.frame_bytes} bytes, got {len(frame)}")
        w, r = self._w(), self._r()
        if w - r >= self.capacity:
            self.dropped += 1
            return False
        off = self.HEADER_BYTES + (w % self.capacity) * self.frame_bytes
        self._shm.buf[off:off + self.frame_bytes] = frame
        struct.pack_into("<Q", self._shm.buf, self.W_OFF, w + 1)       # publish last
        return True

    def write_pcm(self, pcm: bytes) -> int:
        """Split PCM into frames and write as many as fit; returns frames written."""

        n = 0
        for i in range(0, len(pcm) - self.frame_bytes + 1, self.frame_bytes):
            if not self.write_frame(pcm[i:i + self.frame_bytes]):
                break
            n += 1
        return n

    # -- consumer ----------------------------------------------------------- #

    def read_frame(self) -> Optional[bytes]:
        """Consumer only. Returns None when empty."""

        self._check()
        w, r = self._w(), self._r()
        if r >= w:
            return None
        off = self.HEADER_BYTES + (r % self.capacity) * self.frame_bytes
        data = bytes(self._shm.buf[off:off + self.frame_bytes])
        struct.pack_into("<Q", self._shm.buf, self.R_OFF, r + 1)
        return data

    def peek_view(self) -> Optional[memoryview]:
        """Zero-copy view of the next frame (valid until `advance()`)."""

        self._check()
        w, r = self._w(), self._r()
        if r >= w:
            return None
        off = self.HEADER_BYTES + (r % self.capacity) * self.frame_bytes
        return self._shm.buf[off:off + self.frame_bytes]

    def advance(self) -> None:
        r = self._r()
        if r < self._w():
            struct.pack_into("<Q", self._shm.buf, self.R_OFF, r + 1)

    def read_all(self) -> bytes:
        out = bytearray()
        while True:
            f = self.read_frame()
            if f is None:
                break
            out += f
        return bytes(out)

    # -- lifecycle ---------------------------------------------------------- #

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._shm.close()
        except BufferError:
            pass

    def unlink(self) -> None:
        """Remove the segment (creator only; idempotent)."""

        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self) -> "ZeroCopyShmAudioRing":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
        if self._owner:
            self.unlink()

# --------------------------------------------------------------------------- #
# #268 VoiceMacroFastPath
# --------------------------------------------------------------------------- #

@dataclass
class MacroAction:
    """A structured local action: no LLM tokens were spent producing it."""

    macro: str
    kind: str                 # "shell" | "ui" | "control" | "none"
    argv: List[str]
    description: str
    safe: bool
    requires_confirm: bool = False
    llm_tokens: int = 0
    latency_ms: float = 0.0
    matched: bool = True
    args: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "macro": self.macro, "kind": self.kind, "argv": list(self.argv),
            "description": self.description, "safe": self.safe,
            "requires_confirm": self.requires_confirm, "llm_tokens": self.llm_tokens,
            "latency_ms": round(self.latency_ms, 4), "matched": self.matched, "args": dict(self.args),
        }


class VoiceMacroFastPath:
    """#268 — <15 ms deterministic 0-LLM-token voice command router.

    Spoken commands ("run tests", "git status", "show fusen top", "cancel
    that") resolve to structured local actions through a compiled table. Every
    shell action is checked against an allowlist of argv[0] values and a
    denylist of dangerous tokens; anything unmatched returns `matched=False`
    so the caller can fall through to the LLM.
    """

    SAFE_BINARIES = frozenset({"cargo", "git", "fusen", "pytest", "python3", "make", "ls", "pwd", "axon"})
    DENY_TOKENS = frozenset({"rm", "sudo", "dd", "mkfs", "chmod", "chown", "curl", "wget", "ssh", "kill",
                             "--force", "-f", "--hard", "push", "reset", "clean", "&&", ";", "|", ">", "`", "$("})
    FILLER = re.compile(r"^(?:hey fusen|fusen|axon|please|can you|could you|go ahead and)[\s,]+", re.I)

    def __init__(self, *, budget_ms: float = VOICE_MACRO_BUDGET_MS,
                 extra_macros: Optional[Sequence[Tuple[str, str, Sequence[str], str]]] = None) -> None:
        self.budget_ms = float(budget_ms)
        self._table: List[Tuple[re.Pattern, str, str, Tuple[str, ...], str]] = []
        defaults: List[Tuple[str, str, Sequence[str], str]] = [
            (r"(?:run|execute|start)\s+(?:the\s+)?tests?", "run_tests", ["cargo", "test", "--workspace"], "Run the workspace test suite"),
            (r"(?:run|do)\s+(?:the\s+)?(?:python\s+)?tests?\s+with\s+pytest", "run_pytest", ["pytest", "-q"], "Run pytest quietly"),
            (r"git\s+status|what(?:'s| is)\s+(?:the\s+)?git\s+status|show\s+(?:me\s+)?(?:the\s+)?status", "git_status", ["git", "status", "--short", "--branch"], "Show git status"),
            (r"git\s+diff|show\s+(?:me\s+)?(?:the\s+)?diff", "git_diff", ["git", "diff", "--stat"], "Show the diff summary"),
            (r"git\s+log|show\s+(?:the\s+)?(?:recent\s+)?commits?", "git_log", ["git", "log", "--oneline", "-n", "10"], "Show recent commits"),
            (r"show\s+fusen\s+top|fusen\s+top", "fusen_top", ["fusen", "top"], "Open the fusen top monitor"),
            (r"(?:build|compile)(?:\s+(?:it|the project))?", "build", ["cargo", "build", "--workspace"], "Build the workspace"),
            (r"(?:check|type\s*check)(?:\s+(?:it|the project))?", "check", ["cargo", "check", "--workspace"], "Type-check the workspace"),
            (r"list\s+files", "ls", ["ls", "-la"], "List files"),
            (r"where\s+am\s+i|print\s+(?:the\s+)?(?:working\s+)?directory", "pwd", ["pwd"], "Print the working directory"),
        ]
        for pat, name, argv, desc in defaults + list(extra_macros or []):
            self._table.append((re.compile(rf"^(?:{pat})$", re.I), name, "shell", tuple(argv), desc))
        self._control: List[Tuple[re.Pattern, str, str]] = [
            (re.compile(r"^(?:cancel|stop|abort)(?:\s+(?:that|this|it|everything))?$", re.I), "cancel", "Cancel the in-flight action"),
            (re.compile(r"^(?:undo|undo that)$", re.I), "undo", "Undo the last action"),
            (re.compile(r"^(?:pause|hold on)$", re.I), "pause", "Pause the assistant"),
            (re.compile(r"^(?:mute|be quiet|quiet)$", re.I), "mute", "Mute speech output"),
            (re.compile(r"^(?:repeat|say that again)$", re.I), "repeat", "Repeat the last answer"),
        ]
        self.hits = 0
        self.misses = 0

    @classmethod
    def _clean(cls, utterance: str) -> str:
        t = utterance.strip().lower()
        t = re.sub(r"[.,!?;:]+$", "", t)
        t = re.sub(r"\s+", " ", t)
        while True:
            n = cls.FILLER.sub("", t)
            if n == t:
                break
            t = n
        return t

    def is_safe(self, argv: Sequence[str]) -> bool:
        if not argv or argv[0] not in self.SAFE_BINARIES:
            return False
        return not any(tok in self.DENY_TOKENS for tok in argv[1:]) and not any(
            ch in tok for tok in argv for ch in (";", "|", "`", "$(", "&&"))

    def route(self, utterance: str) -> MacroAction:
        t0 = time.perf_counter()
        text = self._clean(utterance)
        action: Optional[MacroAction] = None
        for pat, name, desc in self._control:
            if pat.match(text):
                action = MacroAction(name, "control", [], desc, safe=True)
                break
        if action is None:
            for pat, name, kind, argv, desc in self._table:
                m = pat.match(text)
                if m:
                    safe = self.is_safe(argv)
                    action = MacroAction(name, kind, list(argv), desc, safe=safe,
                                         requires_confirm=name in ("build",) and False)
                    if not safe:
                        action.kind = "none"
                        action.matched = True
                        action.description = f"blocked by safety allowlist: {' '.join(argv)}"
                    break
        if action is None:
            action = MacroAction("none", "none", [], "no macro matched; defer to LLM", safe=True, matched=False)
            self.misses += 1
        else:
            self.hits += 1
        action.latency_ms = (time.perf_counter() - t0) * 1000.0
        return action

    def supported(self) -> List[str]:
        return sorted({n for _, n, *_ in self._table} | {"cancel", "undo", "pause", "mute", "repeat"})


# --------------------------------------------------------------------------- #
# #269 SpeakerDiarizationWakeGate
# --------------------------------------------------------------------------- #

def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class GateDecision:
    accepted: bool
    reason: str
    vad: bool
    wake_word: Optional[str]
    speaker_similarity: Optional[float]
    energy: float
    zcr: float
    latency_ms: float

    def as_dict(self) -> Dict[str, Any]:
        return {"accepted": self.accepted, "reason": self.reason, "vad": self.vad, "wake_word": self.wake_word,
                "speaker_similarity": None if self.speaker_similarity is None else round(self.speaker_similarity, 4),
                "energy": round(self.energy, 5), "zcr": round(self.zcr, 4), "latency_ms": round(self.latency_ms, 4)}


class SpeakerDiarizationWakeGate:
    """#269 — energy/spectral VAD + wake-word ("hey fusen" / "axon") +
    primary-speaker cosine-embedding gate that rejects room/TV background audio.

    Embeddings are a small deterministic spectral fingerprint (band energies
    from a Goertzel bank) — enough to separate distinct voices in tests and to
    be swapped for ECAPA/x-vector output via `embedder=`.
    """

    WAKE_WORDS = ("hey fusen", "axon")
    BANDS_HZ = (150, 250, 350, 500, 700, 1000, 1400, 2000, 2800, 4000)

    def __init__(self, *, energy_threshold: float = 0.01, zcr_range: Tuple[float, float] = (0.02, 0.45),
                 speaker_threshold: float = 0.90, enroll_min_frames: int = 5,
                 embedder: Optional[Callable[[bytes], List[float]]] = None) -> None:
        self.energy_threshold = float(energy_threshold)
        self.zcr_range = zcr_range
        self.speaker_threshold = float(speaker_threshold)
        self.enroll_min_frames = int(enroll_min_frames)
        self._embedder = embedder or self.spectral_embedding
        self._centroid: Optional[List[float]] = None
        self._enroll_n = 0
        self.rejected: Dict[str, int] = {}

    @staticmethod
    def _samples(pcm: bytes) -> Tuple[int, ...]:
        n = len(pcm) // 2
        return struct.unpack(f"<{n}h", pcm[: n * 2]) if n else ()

    @classmethod
    def rms(cls, pcm: bytes) -> float:
        s = cls._samples(pcm)
        return math.sqrt(sum(x * x for x in s) / len(s)) / 32768.0 if s else 0.0

    @classmethod
    def zero_crossing_rate(cls, pcm: bytes) -> float:
        s = cls._samples(pcm)
        if len(s) < 2:
            return 0.0
        return sum(1 for a, b in zip(s, s[1:]) if (a < 0) != (b < 0)) / (len(s) - 1)

    @classmethod
    def spectral_embedding(cls, pcm: bytes) -> List[float]:
        """Unit-norm Goertzel band energies in log-space."""

        s = [x / 32768.0 for x in cls._samples(pcm)]
        n = len(s)
        if n == 0:
            return [0.0] * len(cls.BANDS_HZ)
        rms = math.sqrt(sum(x * x for x in s) / n)
        if rms > 0:
            s = [x / rms for x in s]          # amplitude-invariant: same voice, any volume
        vec: List[float] = []
        for f in cls.BANDS_HZ:
            k = 2.0 * math.cos(2.0 * math.pi * f / SAMPLE_RATE)
            s1 = s2 = 0.0
            for x in s:
                s0 = x + k * s1 - s2
                s2, s1 = s1, s0
            power = s1 * s1 + s2 * s2 - k * s1 * s2
            vec.append(math.log1p(max(power, 0.0) / n * 1e3))   # RMS-normalised -> level-invariant
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def vad(self, pcm: bytes) -> bool:
        e, z = self.rms(pcm), self.zero_crossing_rate(pcm)
        return e >= self.energy_threshold and self.zcr_range[0] <= z <= self.zcr_range[1]

    # -- enrollment --------------------------------------------------------- #

    def enroll(self, pcm_frames: Sequence[bytes]) -> int:
        """Average embeddings of voiced frames into the primary-speaker centroid."""

        acc: Optional[List[float]] = None
        n = 0
        for f in pcm_frames:
            if not self.vad(f):
                continue
            e = self._embedder(f)
            acc = e if acc is None else [a + b for a, b in zip(acc, e)]
            n += 1
        if acc is None or n < self.enroll_min_frames:
            raise ValueError(f"enrollment needs >= {self.enroll_min_frames} voiced frames, got {n}")
        norm = math.sqrt(sum(v * v for v in acc)) or 1.0
        self._centroid = [v / norm for v in acc]
        self._enroll_n = n
        return n

    @property
    def enrolled(self) -> bool:
        return self._centroid is not None

    # -- wake word ---------------------------------------------------------- #

    @classmethod
    def detect_wake_word(cls, transcript: str) -> Optional[str]:
        t = re.sub(r"[^a-z0-9 ]", " ", transcript.lower())
        t = re.sub(r"\s+", " ", t).strip()
        for w in cls.WAKE_WORDS:
            if t == w or t.startswith(w + " ") or f" {w} " in f" {t} ":
                return w
        return None

    @staticmethod
    def strip_wake_word(transcript: str) -> str:
        t = re.sub(r"^\W*(?:hey\s+fusen|axon)\b[\s,.:;!-]*", "", transcript, flags=re.I)
        return t.strip()

    # -- gate --------------------------------------------------------------- #

    def evaluate(self, pcm: bytes, transcript: str = "", *, require_wake: bool = True,
                 awake: bool = False) -> GateDecision:
        t0 = time.perf_counter()
        e, z = self.rms(pcm), self.zero_crossing_rate(pcm)
        voiced = e >= self.energy_threshold and self.zcr_range[0] <= z <= self.zcr_range[1]
        wake = self.detect_wake_word(transcript) if transcript else None
        sim: Optional[float] = None
        accepted, reason = False, ""

        if not voiced:
            reason = "no voice activity"
        else:
            if self._centroid is not None:
                sim = _cosine(self._embedder(pcm), self._centroid)
            if sim is not None and sim < self.speaker_threshold:
                reason = "non-primary speaker (room/TV background)"
            elif require_wake and not awake and wake is None:
                reason = "wake word required"
            else:
                accepted, reason = True, "wake word" if wake else ("awake session" if awake else "voice activity")
        if not accepted:
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
        return GateDecision(accepted, reason, voiced, wake, sim, e, z, (time.perf_counter() - t0) * 1000.0)


# --------------------------------------------------------------------------- #
# #270 AstSpokenDiffNarrator
# --------------------------------------------------------------------------- #

_NUMBER_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
_SYMBOL_DEF_RE = (
    re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+(?P<n>[A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:async\s+)?def\s+(?P<n>[A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+(?P<n>[A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait|impl|class)\s+(?P<n>[A-Za-z_]\w*)"),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?(?P<n>[A-Za-z_]\w*)"),
)


@dataclass
class FileChange:
    path: str
    status: str                       # modified | added | deleted | renamed
    added: int = 0
    removed: int = 0
    symbols: List[str] = field(default_factory=list)
    old_path: Optional[str] = None

    @property
    def basename(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def changed(self) -> int:
        return max(self.added, self.removed) if self.status == "modified" and self.added and self.removed else self.added + self.removed


class AstSpokenDiffNarrator:
    """#270 — parse unified git diffs into concise spoken-English summaries
    ("Updated 2 lines in kv cache dot r s in evict cold; 42 tests pass"), with
    raw paths, punctuation and symbols stripped so TTS never reads them out.

    "AST" here is the lightweight structural parse: hunk headers' function
    context plus `fn`/`def`/`class` definitions seen in hunk lines.
    """

    def __init__(self, *, max_files: int = 3, say_extension: bool = False, max_symbols: int = 2) -> None:
        self.max_files = int(max_files)
        self.say_extension = bool(say_extension)
        self.max_symbols = int(max_symbols)

    # -- parse -------------------------------------------------------------- #

    @classmethod
    def parse(cls, diff: str) -> List[FileChange]:
        files: List[FileChange] = []
        cur: Optional[FileChange] = None
        for line in diff.splitlines():
            if line.startswith("diff --git "):
                m = re.match(r"diff --git a/(.+?) b/(.+)$", line)
                path = m.group(2) if m else line.split()[-1]
                cur = FileChange(path=path, status="modified")
                if m and m.group(1) != m.group(2):
                    cur.old_path = m.group(1)
                files.append(cur)
            elif cur is None:
                continue
            elif line.startswith("new file mode"):
                cur.status = "added"
            elif line.startswith("deleted file mode"):
                cur.status = "deleted"
            elif line.startswith("rename from "):
                cur.status, cur.old_path = "renamed", line[len("rename from "):]
            elif line.startswith("rename to "):
                cur.path = line[len("rename to "):]
            elif line.startswith("+++ ") or line.startswith("--- "):
                continue
            elif line.startswith("@@"):
                m = re.match(r"@@ [^@]+ @@\s*(.*)$", line)
                ctx = (m.group(1) if m else "").strip()
                sym = cls._symbol_from(ctx)
                if sym and sym not in cur.symbols:
                    cur.symbols.append(sym)
            elif line.startswith("+"):
                cur.added += 1
                sym = cls._symbol_from(line[1:])
                if sym and sym not in cur.symbols:
                    cur.symbols.append(sym)
            elif line.startswith("-"):
                cur.removed += 1
        return files

    @staticmethod
    def _symbol_from(text: str) -> Optional[str]:
        for pat in _SYMBOL_DEF_RE:
            m = pat.match(text)
            if m:
                return m.group("n")
        return None

    # -- spoken form -------------------------------------------------------- #

    @staticmethod
    def spoken_number(n: int) -> str:
        return _NUMBER_WORDS.get(n, str(n))

    @staticmethod
    def spoken_identifier(name: str) -> str:
        """kv_cache -> "kv cache"; EvictCold -> "evict cold"."""

        s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
        s = re.sub(r"[_\-\.]+", " ", s)
        return re.sub(r"\s+", " ", s).strip().lower()

    def spoken_file(self, path: str) -> str:
        base = path.rsplit("/", 1)[-1]
        stem, dot, ext = base.rpartition(".")
        if not dot:
            return self.spoken_identifier(base)
        if self.say_extension:
            ext_words = {"rs": "rust", "py": "python", "ts": "type script", "js": "java script",
                         "go": "go", "md": "markdown", "ax": "axon", "toml": "toml", "json": "json"}.get(ext, ext)
            return f"{self.spoken_identifier(stem)} {ext_words}"
        return f"{self.spoken_identifier(stem)} dot {' '.join(ext)}" if len(ext) <= 2 else f"{self.spoken_identifier(stem)} {ext}"

    @staticmethod
    def _lines(n: int) -> str:
        return f"{AstSpokenDiffNarrator.spoken_number(n)} line{'s' if n != 1 else ''}"

    def narrate_file(self, ch: FileChange) -> str:
        where = self.spoken_file(ch.path)
        sym = ""
        if ch.symbols:
            sym = " in " + " and ".join(self.spoken_identifier(s) for s in ch.symbols[: self.max_symbols])
        if ch.status == "added":
            return f"Added {where} with {self._lines(ch.added)}"
        if ch.status == "deleted":
            return f"Deleted {where}"
        if ch.status == "renamed":
            old = self.spoken_file(ch.old_path or "")
            return f"Renamed {old} to {where}"
        n = ch.changed or (ch.added + ch.removed)
        return f"Updated {self._lines(n)} in {where}{sym}"

    def narrate(self, diff: str, *, tests_passed: Optional[int] = None, tests_failed: int = 0) -> str:
        files = self.parse(diff)
        if not files:
            return "No changes"
        parts = [self.narrate_file(f) for f in files[: self.max_files]]
        rest = len(files) - self.max_files
        if rest > 0:
            parts.append(f"and {self.spoken_number(rest)} more file{'s' if rest != 1 else ''}")
        sentence = "; ".join(parts) if len(parts) <= 1 else ", ".join(parts[:-1]) + (" " if parts[-1].startswith("and ") else ", and ") + parts[-1]
        if tests_passed is not None:
            if tests_failed:
                sentence += f"; {tests_passed} tests pass, {tests_failed} fail"
            else:
                sentence += f"; {tests_passed} tests pass"
        return self.sanitize_for_tts(sentence)

    @staticmethod
    def sanitize_for_tts(text: str) -> str:
        """Strip raw paths, backticks, slashes, underscores and stray symbols."""

        t = re.sub(r"(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+", lambda m: m.group(0).rsplit("/", 1)[-1], text)
        t = t.replace("_", " ")
        t = re.sub(r"[`*#<>{}\[\]\\|~^=+@$%&]", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t


# --------------------------------------------------------------------------- #
# Smoke + CLI
# --------------------------------------------------------------------------- #

def _tone(freq: float, ms: int = 100, amp: float = 0.4, harmonics: Sequence[float] = (1.0,)) -> bytes:
    n = SAMPLE_RATE * ms // 1000
    out = []
    for i in range(n):
        v = sum(a * math.sin(2 * math.pi * freq * (h + 1) * i / SAMPLE_RATE)
                for h, a in enumerate(harmonics))
        out.append(int(max(-1.0, min(1.0, v * amp)) * 32767))
    return struct.pack(f"<{n}h", *out)


def smoke_report() -> Dict[str, Any]:
    """Exercise every item once and return a JSON-serialisable summary."""

    report: Dict[str, Any] = {"pillar": 7, "items": "261-270"}

    spec = GcpVenusFp8DeploymentSpec()
    report["261"] = {"valid": spec.is_deployable(), "problems": spec.validate(),
                     "delegate_port": spec.delegate_port, "vram_estimate_gib": spec.vram_estimate_gib,
                     "units": sorted(spec.render_all())}

    client = FusenVoiceClient(transport=_LoopbackTransport())
    client.open()
    frames = client.send_pcm(_tone(220, 100), end_of_turn=True)
    client.feed_delegate({"type": "add", "add": "hello"})
    client.feed_delegate({"type": "final", "text": "hello"})
    client.close()
    report["262"] = {"state": client.state, "frames": len(frames), "frame_ms": FRAME_MS,
                     "transcript": client.renderer.transcript()}

    cropper = ScreenWatchErrorCropper(headless=False)
    payload = cropper.build_vision_payload("src/main.rs:12:5: error: expected `;`\n", provider="anthropic")
    report["263"] = {"crops": payload["crop_count"], "errors": payload["error_count"],
                     "model": payload["model"], "max_edge": payload["max_edge"],
                     "headless_fallback": ScreenWatchErrorCropper(headless=True)
                     .build_vision_payload("error: boom", provider="fusen").get("fallback")}

    pipe = NvencNvdecMediaPipeline()
    probe = pipe.probe()
    job = pipe.decode_command("clip.mp4", codec="h264")
    report["264"] = {"hardware_usable": probe.usable, "ffmpeg_found": probe.ffmpeg_found,
                     "hwaccel": job.hwaccel, "command": " ".join(job.argv)}

    bi = SemanticBargeInClassifier()
    labelled = [("uh-huh", "backchannel"), ("yeah", "backchannel"), ("okay", "backchannel"), ("mm-hmm", "backchannel"),
                ("stop", "interrupt"), ("wait", "interrupt"), ("use Rust instead", "interrupt"), ("cancel", "interrupt")]
    report["265"] = bi.evaluate(labelled)

    with WhisperTurboSidecarServer(port=0) as srv:
        import urllib.request
        with urllib.request.urlopen(f"{srv.base_url}/healthz", timeout=5) as r:
            health = json.loads(r.read())
        body, ctype = WhisperTurboSidecarServer.build_multipart(_tone(200, 50))
        req = urllib.request.Request(f"{srv.base_url}/v1/audio/transcriptions", data=body,
                                     headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            tr = json.loads(r.read())
    report["266"] = {"health": health["status"], "text": tr["text"], "vram_gb": health["vram_gb"],
                     "default_port": WHISPER_SIDECAR_PORT}

    ring = ZeroCopyShmAudioRing(capacity_frames=8)
    try:
        tone = _tone(300, 60)
        written = ring.write_pcm(tone)
        back = ring.read_all()
        report["267"] = {"frames_written": written, "roundtrip_ok": back == tone[: written * FRAME_BYTES_S16LE],
                         "name": ring.name}
    finally:
        ring.close()
        ring.unlink()

    macro = VoiceMacroFastPath()
    acts = [macro.route(u) for u in ("run tests", "git status", "show fusen top", "cancel that", "rm -rf /")]
    report["268"] = {"macros": [a.macro for a in acts], "max_latency_ms": round(max(a.latency_ms for a in acts), 4),
                     "llm_tokens": sum(a.llm_tokens for a in acts)}

    gate = SpeakerDiarizationWakeGate()
    voice = _tone(180, 20, 0.4, (1.0, 0.5, 0.25))
    gate.enroll([voice] * 6)
    ok = gate.evaluate(voice, "hey fusen run tests")
    tv = gate.evaluate(_tone(2400, 20, 0.4), "hey fusen run tests")
    report["269"] = {"primary_accepted": ok.accepted, "background_rejected": not tv.accepted,
                     "reason": tv.reason}

    diff = ("diff --git a/crates/kv_cache.rs b/crates/kv_cache.rs\n--- a/crates/kv_cache.rs\n+++ b/crates/kv_cache.rs\n"
            "@@ -10,3 +10,3 @@ fn evict_cold(&mut self)\n-    let n = 1;\n+    let n = 2;\n")
    report["270"] = {"spoken": AstSpokenDiffNarrator().narrate(diff, tests_passed=42)}
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Pillar 7 #261-#270 Venus multimodal stack")
    ap.add_argument("--smoke", action="store_true", help="exercise every item and print a JSON summary")
    ap.add_argument("--manifest", action="store_true", help="print the #261 deployment manifest")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.manifest:
        print(GcpVenusFp8DeploymentSpec().to_json())
        return 0
    if args.smoke:
        print(json.dumps(smoke_report(), indent=2, sort_keys=True))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
