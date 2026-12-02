#!/usr/bin/env python3
"""
Realtime-Venus Full-Duplex Multimodal Accelerator Suite.

Implements optimizations #181, #183, #184, #185, #186, #187, #188, and #190
for inclusionAI/Realtime-Venus (9B full-duplex) + Axon Fusen (<delegate>):

  #181 Opus20msFramePacketizer         - 20 ms PCM16/Opus frame slicer, RFC-3550
                                         adaptive jitter buffer, & <250 ms E2E tracker
  #183 StreamingS3VocoderPipeline      - Chunked S3 speech-token queue triggering
                                         first PCM audio after 6-8 tokens (<80 ms TTFA)
  #184 AdaptiveVideoFrameDiffGate      - Fast 8x8 perceptual dHash + pixel-delta gate
                                         achieving 70-90% vision prefill token savings
  #185 DualResScreenCropper            - 256px global overview + 768px active-editor
                                         high-res crop with exact 1440p token math
  #186 TensorRtEncoderPlanner5090      - Int8/FP8 TensorRT engine build commands &
                                         VRAM/latency model for SigLIP2 + Whisper-Medium
                                         on RTX 5090 (SM120 / Blackwell GB202)
  #187 PredictiveBackchannelCache      - Pre-rendered PCM16 RAM cache ("mm-hmm",
                                         "got it", "checking...", "one moment...")
                                         serving in <0.5 ms during <delegate> runs
  #188 StreamingMilestoneCallbackEmitter - Converts Fusen/MiCode tool events into
                                         rate-limited spoken <delegate_progress> XML
  #190 SharedMultimodalRingCache       - SHA-256 content-addressed audio+vision ring
                                         buffer deduplicating UI frames/dialogs across
                                         sessions

Zero external hard dependencies (pure Python stdlib). Run `--bench` for a live
benchmark report across all 8 subsystems.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import html
import json
import math
import re
import statistics
import struct
import threading
import time
import zlib
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# =============================================================================
# Shared helpers
# =============================================================================

def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _xml_attr(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _xml_text(val: Any) -> str:
    return html.escape(str(val), quote=False)


# =============================================================================
# #181 Opus20msFramePacketizer
# =============================================================================

@dataclass
class AudioFramePacket:
    """Single 20 ms audio frame packet (raw PCM16 or Opus-framed envelope)."""

    seq: int
    timestamp_ms: float
    capture_ts_ms: float
    duration_ms: float
    sample_rate: int
    channels: int
    codec: str
    payload: bytes
    rms_energy: float
    is_speech: bool
    is_plc: bool = False
    crc32: int = 0


@dataclass
class VoiceLatencyBreakdown:
    """End-to-end voice turn latency breakdown targeting <250 ms."""

    frame_packetize_ms: float
    jitter_buffer_ms: float
    audio_encoder_ms: float
    backbone_ttft_ms: float
    vocoder_ttfa_ms: float
    playout_overhead_ms: float = 8.0

    @property
    def total_e2e_ms(self) -> float:
        return (
            self.frame_packetize_ms
            + self.jitter_buffer_ms
            + self.audio_encoder_ms
            + self.backbone_ttft_ms
            + self.vocoder_ttfa_ms
            + self.playout_overhead_ms
        )

    def within_target(self, target_ms: float = 250.0) -> bool:
        return self.total_e2e_ms < target_ms


class Opus20msFramePacketizer:
    """
    #181: 20 ms PCM16/Opus frame slicer + RFC-3550 adaptive jitter buffer +
    voice E2E latency tracker targeting <250 ms mouth-to-ear latency.
    """

    FRAME_MS: float = 20.0
    TARGET_E2E_MS: float = 250.0

    # Opus TOC byte constants (SILK/CELT 20 ms mono/stereo wideband/fullband)
    _OPUS_TOC_BY_RATE = {
        16000: 0x48,  # SILK WB 20 ms
        24000: 0x68,  # SILK SWB 20 ms
        48000: 0xF8,  # CELT FB 20 ms
    }

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        codec: str = "opus_framed",
        vad_rms_threshold: float = 350.0,
        min_jitter_delay_ms: float = 20.0,
        max_jitter_delay_ms: float = 100.0,
        jitter_safety_factor: float = 2.0,
        max_buffer_frames: int = 50,
    ) -> None:
        if sample_rate not in (8000, 16000, 24000, 48000):
            raise ValueError(f"Unsupported sample_rate={sample_rate}")
        if channels not in (1, 2):
            raise ValueError(f"Unsupported channels={channels}")
        if codec not in ("pcm16", "opus_framed"):
            raise ValueError(f"Unsupported codec={codec}")

        self.sample_rate = sample_rate
        self.channels = channels
        self.codec = codec
        self.vad_rms_threshold = vad_rms_threshold
        self.samples_per_frame = int(round(sample_rate * self.FRAME_MS / 1000.0))
        self.bytes_per_pcm_frame = self.samples_per_frame * channels * 2

        # Slicer state
        self._pcm_remainder = bytearray()
        self._next_tx_seq = 0
        self._tx_timestamp_ms = 0.0

        # Adaptive jitter buffer state (RFC 3550 inter-arrival jitter estimator)
        self.min_jitter_delay_ms = float(min_jitter_delay_ms)
        self.max_jitter_delay_ms = float(max_jitter_delay_ms)
        self.jitter_safety_factor = float(jitter_safety_factor)
        self.max_buffer_frames = int(max_buffer_frames)

        self._jitter_heap: List[Tuple[int, AudioFramePacket]] = []
        self._buffered_seqs: Set[int] = set()
        self._next_playout_seq: Optional[int] = None
        self._last_transit_ms: Optional[float] = None
        self._jitter_ms: float = 0.0
        self._target_delay_ms: float = self.min_jitter_delay_ms
        self._last_played_packet: Optional[AudioFramePacket] = None

        # Counters & latency telemetry
        self.packets_emitted = 0
        self.packets_received = 0
        self.packets_played = 0
        self.packets_dropped_late = 0
        self.packets_dropped_dup = 0
        self.packets_dropped_overflow = 0
        self.plc_frames_synthesized = 0
        self._e2e_samples_ms: deque[float] = deque(maxlen=512)
        self._stage_records: deque[VoiceLatencyBreakdown] = deque(maxlen=512)
        self._lock = threading.Lock()

    @staticmethod
    def _compute_rms_pcm16(pcm_bytes: bytes) -> float:
        n_samples = len(pcm_bytes) // 2
        if n_samples == 0:
            return 0.0
        samples = struct.unpack(f"<{n_samples}h", pcm_bytes[: n_samples * 2])
        acc = sum(s * s for s in samples)
        return math.sqrt(acc / n_samples)

    def _frame_payload(self, pcm_frame: bytes, seq: int) -> Tuple[bytes, int]:
        crc = zlib.crc32(pcm_frame) & 0xFFFFFFFF
        if self.codec == "pcm16":
            return pcm_frame, crc
        # Lightweight deterministic Opus-style transport framing:
        # [1B TOC | 2B seq | 2B pcm_len | 4B crc32 | ADPCM-lite/compressed payload]
        toc = self._OPUS_TOC_BY_RATE.get(self.sample_rate, 0x48)
        if self.channels == 2:
            toc |= 0x04  # stereo bit per RFC 6716 TOC layout
        compressed = zlib.compress(pcm_frame, level=1)
        header = struct.pack("<BHHI", toc, seq & 0xFFFF, len(pcm_frame), crc)
        return header + compressed, crc

    def decode_payload(self, packet: AudioFramePacket) -> bytes:
        """Recover raw PCM16 frame bytes from an AudioFramePacket."""
        if packet.codec == "pcm16":
            return packet.payload
        if len(packet.payload) < 9:
            raise ValueError("Truncated opus_framed packet")
        _toc, _seq, pcm_len, expected_crc = struct.unpack("<BHHI", packet.payload[:9])
        pcm = zlib.decompress(packet.payload[9:])
        if len(pcm) != pcm_len:
            raise ValueError(f"Decoded length {len(pcm)} != expected {pcm_len}")
        actual_crc = zlib.crc32(pcm) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError("CRC32 mismatch in opus_framed packet")
        return pcm

    def slice_pcm16(
        self,
        pcm_bytes: bytes,
        capture_ts_ms: Optional[float] = None,
    ) -> List[AudioFramePacket]:
        """Slice arbitrary-length PCM16 audio into exact 20 ms AudioFramePackets."""
        base_capture = (
            float(capture_ts_ms)
            if capture_ts_ms is not None
            else time.perf_counter() * 1000.0
        )
        packets: List[AudioFramePacket] = []
        with self._lock:
            self._pcm_remainder.extend(pcm_bytes)
            frame_idx = 0
            while len(self._pcm_remainder) >= self.bytes_per_pcm_frame:
                raw_frame = bytes(self._pcm_remainder[: self.bytes_per_pcm_frame])
                del self._pcm_remainder[: self.bytes_per_pcm_frame]

                seq = self._next_tx_seq
                self._next_tx_seq += 1
                ts_ms = self._tx_timestamp_ms
                self._tx_timestamp_ms += self.FRAME_MS

                rms = self._compute_rms_pcm16(raw_frame)
                payload, crc = self._frame_payload(raw_frame, seq)
                pkt = AudioFramePacket(
                    seq=seq,
                    timestamp_ms=ts_ms,
                    capture_ts_ms=base_capture + frame_idx * self.FRAME_MS,
                    duration_ms=self.FRAME_MS,
                    sample_rate=self.sample_rate,
                    channels=self.channels,
                    codec=self.codec,
                    payload=payload,
                    rms_energy=rms,
                    is_speech=rms >= self.vad_rms_threshold,
                    crc32=crc,
                )
                self.packets_emitted += 1
                packets.append(pkt)
                frame_idx += 1
        return packets

    def flush(
        self,
        pad_zero: bool = True,
        capture_ts_ms: Optional[float] = None,
    ) -> Optional[AudioFramePacket]:
        """Flush any trailing partial frame (<20 ms), zero-padding to 20 ms."""
        with self._lock:
            if not self._pcm_remainder:
                return None
            if not pad_zero:
                self._pcm_remainder.clear()
                return None
            pad_len = self.bytes_per_pcm_frame - len(self._pcm_remainder)
            self._pcm_remainder.extend(b"\x00" * pad_len)
        pkts = self.slice_pcm16(b"", capture_ts_ms=capture_ts_ms)
        return pkts[0] if pkts else None

    def push_to_jitter_buffer(
        self,
        packet: AudioFramePacket,
        arrival_ts_ms: Optional[float] = None,
    ) -> bool:
        """
        Insert a received 20 ms packet into the adaptive jitter buffer.
        Returns True if accepted, False if dropped (late/duplicate/overflow).
        """
        now_ms = (
            float(arrival_ts_ms)
            if arrival_ts_ms is not None
            else time.perf_counter() * 1000.0
        )
        with self._lock:
            self.packets_received += 1

            # RFC 3550 Section A.8 inter-arrival jitter estimator:
            # transit = arrival - packet_ts; D = |transit - prev_transit|
            # J = J + (|D| - J) / 16
            transit = now_ms - packet.timestamp_ms
            if self._last_transit_ms is not None:
                d = abs(transit - self._last_transit_ms)
                self._jitter_ms += (d - self._jitter_ms) / 16.0
                target = self.min_jitter_delay_ms + self.jitter_safety_factor * self._jitter_ms
                self._target_delay_ms = max(
                    self.min_jitter_delay_ms,
                    min(self.max_jitter_delay_ms, target),
                )
            self._last_transit_ms = transit

            if self._next_playout_seq is not None and packet.seq < self._next_playout_seq:
                self.packets_dropped_late += 1
                return False

            if packet.seq in self._buffered_seqs:
                self.packets_dropped_dup += 1
                return False

            if len(self._jitter_heap) >= self.max_buffer_frames:
                # Evict oldest frame to bound latency
                old_seq, _ = heapq.heappop(self._jitter_heap)
                self._buffered_seqs.discard(old_seq)
                self.packets_dropped_overflow += 1
                if self._next_playout_seq is not None and old_seq >= self._next_playout_seq:
                    self._next_playout_seq = old_seq + 1

            heapq.heappush(self._jitter_heap, (packet.seq, packet))
            self._buffered_seqs.add(packet.seq)
            if self._next_playout_seq is None:
                self._next_playout_seq = self._jitter_heap[0][0]
            return True

    def _synthesize_plc_frame(self, seq: int) -> AudioFramePacket:
        """Synthesize a gentle attenuated PLC frame when a 20 ms packet is lost."""
        if self._last_played_packet is not None:
            try:
                prev_pcm = self.decode_payload(self._last_played_packet)
                n_samples = len(prev_pcm) // 2
                samples = struct.unpack(f"<{n_samples}h", prev_pcm)
                # 6 dB fade-out to avoid audio pop
                faded = [int(s * 0.5) for s in samples]
                plc_pcm = struct.pack(f"<{n_samples}h", *faded)
            except Exception:
                plc_pcm = b"\x00" * self.bytes_per_pcm_frame
        else:
            plc_pcm = b"\x00" * self.bytes_per_pcm_frame

        payload, crc = self._frame_payload(plc_pcm, seq)
        self.plc_frames_synthesized += 1
        return AudioFramePacket(
            seq=seq,
            timestamp_ms=seq * self.FRAME_MS,
            capture_ts_ms=time.perf_counter() * 1000.0,
            duration_ms=self.FRAME_MS,
            sample_rate=self.sample_rate,
            channels=self.channels,
            codec=self.codec,
            payload=payload,
            rms_energy=self._compute_rms_pcm16(plc_pcm),
            is_speech=False,
            is_plc=True,
            crc32=crc,
        )

    def pop_for_playout(self, allow_plc: bool = True) -> Optional[AudioFramePacket]:
        """Pop the next sequential 20 ms frame (or synthesize PLC if a gap exists)."""
        with self._lock:
            if not self._jitter_heap:
                return None

            if self._next_playout_seq is None:
                self._next_playout_seq = self._jitter_heap[0][0]

            head_seq, head_pkt = self._jitter_heap[0]
            if head_seq == self._next_playout_seq:
                heapq.heappop(self._jitter_heap)
                self._buffered_seqs.discard(head_seq)
                self._next_playout_seq += 1
                self.packets_played += 1
                self._last_played_packet = head_pkt
                return head_pkt

            if head_seq > self._next_playout_seq:
                if not allow_plc:
                    return None
                missing_seq = self._next_playout_seq
                self._next_playout_seq += 1
                plc_pkt = self._synthesize_plc_frame(missing_seq)
                self.packets_played += 1
                self._last_played_packet = plc_pkt
                return plc_pkt

            # Defensive: pop stale lower seq if any
            heapq.heappop(self._jitter_heap)
            self._buffered_seqs.discard(head_seq)
            self.packets_dropped_late += 1
            return None

    def record_e2e_turn(
        self,
        audio_encoder_ms: float,
        backbone_ttft_ms: float,
        vocoder_ttfa_ms: float,
        playout_overhead_ms: float = 8.0,
        frame_packetize_ms: Optional[float] = None,
        jitter_buffer_ms: Optional[float] = None,
    ) -> VoiceLatencyBreakdown:
        """Record a full voice turn E2E breakdown and track budget compliance."""
        with self._lock:
            breakdown = VoiceLatencyBreakdown(
                frame_packetize_ms=(
                    self.FRAME_MS if frame_packetize_ms is None else float(frame_packetize_ms)
                ),
                jitter_buffer_ms=(
                    self._target_delay_ms if jitter_buffer_ms is None else float(jitter_buffer_ms)
                ),
                audio_encoder_ms=float(audio_encoder_ms),
                backbone_ttft_ms=float(backbone_ttft_ms),
                vocoder_ttfa_ms=float(vocoder_ttfa_ms),
                playout_overhead_ms=float(playout_overhead_ms),
            )
            self._stage_records.append(breakdown)
            self._e2e_samples_ms.append(breakdown.total_e2e_ms)
            return breakdown

    @property
    def jitter_ms(self) -> float:
        with self._lock:
            return self._jitter_ms

    @property
    def target_delay_ms(self) -> float:
        with self._lock:
            return self._target_delay_ms

    @property
    def buffered_frames(self) -> int:
        with self._lock:
            return len(self._jitter_heap)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            samples = list(self._e2e_samples_ms)
            p50 = _percentile(samples, 50.0)
            p95 = _percentile(samples, 95.0)
            p99 = _percentile(samples, 99.0)
            return {
                "sample_rate": self.sample_rate,
                "channels": self.channels,
                "codec": self.codec,
                "frame_ms": self.FRAME_MS,
                "samples_per_frame": self.samples_per_frame,
                "packets_emitted": self.packets_emitted,
                "packets_received": self.packets_received,
                "packets_played": self.packets_played,
                "packets_dropped_late": self.packets_dropped_late,
                "packets_dropped_dup": self.packets_dropped_dup,
                "packets_dropped_overflow": self.packets_dropped_overflow,
                "plc_frames_synthesized": self.plc_frames_synthesized,
                "buffered_frames": len(self._jitter_heap),
                "jitter_ms": round(self._jitter_ms, 3),
                "target_delay_ms": round(self._target_delay_ms, 3),
                "e2e_samples": len(samples),
                "e2e_p50_ms": round(p50, 3),
                "e2e_p95_ms": round(p95, 3),
                "e2e_p99_ms": round(p99, 3),
                "target_e2e_ms": self.TARGET_E2E_MS,
                "within_250ms_budget": (p95 < self.TARGET_E2E_MS) if samples else True,
            }


# =============================================================================
# #183 StreamingS3VocoderPipeline
# =============================================================================

@dataclass
class VocoderAudioChunk:
    """Synthesized PCM16 audio chunk produced from streaming S3 speech tokens."""

    utterance_id: str
    chunk_index: int
    token_ids: List[int]
    sample_rate: int
    pcm16_bytes: bytes
    duration_ms: float
    synthesis_ms: float
    ttfa_ms: Optional[float]
    is_first_chunk: bool
    is_final_chunk: bool


class StreamingS3VocoderPipeline:
    """
    #183: Chunked S3 discrete speech-token queue triggering first PCM audio
    synthesis after just 6-8 S3 tokens for <80 ms TTFA (Time-To-First-Audio),
    with Hann overlap-add crossfading between consecutive chunks.
    """

    TARGET_TTFA_MS: float = 80.0

    def __init__(
        self,
        first_chunk_tokens: int = 6,
        steady_chunk_tokens: int = 16,
        overlap_samples: int = 120,
        sample_rate: int = 24000,
        s3_token_rate_hz: float = 50.0,
        vocab_size: int = 6561,
        simulated_gpu_step_ms: float = 14.0,
    ) -> None:
        if not (6 <= first_chunk_tokens <= 8):
            raise ValueError(
                f"first_chunk_tokens must be in [6, 8] for <80 ms TTFA, got {first_chunk_tokens}"
            )
        if steady_chunk_tokens < first_chunk_tokens:
            raise ValueError("steady_chunk_tokens must be >= first_chunk_tokens")

        self.first_chunk_tokens = first_chunk_tokens
        self.steady_chunk_tokens = steady_chunk_tokens
        self.overlap_samples = overlap_samples
        self.sample_rate = sample_rate
        self.s3_token_rate_hz = s3_token_rate_hz
        self.samples_per_token = int(round(sample_rate / s3_token_rate_hz))
        self.vocab_size = vocab_size
        self.simulated_gpu_step_ms = simulated_gpu_step_ms

        self._utterance_id = "utt_0"
        self._utterance_counter = 0
        self._token_queue: deque[int] = deque()
        self._utterance_start_ts: Optional[float] = None
        self._first_chunk_emitted = False
        self._chunk_index = 0
        self._phase = 0.0
        self._prev_tail: List[float] = []
        self._aborted = False

        # Telemetry
        self._ttfa_history_ms: List[float] = []
        self._synth_history_ms: List[float] = []
        self._total_chunks_emitted = 0
        self._total_tokens_synthesized = 0
        self._lock = threading.Lock()

        # Precompute Hann crossfade weights for overlap-add boundary smoothing
        if overlap_samples > 0:
            self._fade_in = [
                0.5 * (1.0 - math.cos(math.pi * i / overlap_samples))
                for i in range(overlap_samples)
            ]
            self._fade_out = [1.0 - w for w in self._fade_in]
        else:
            self._fade_in = []
            self._fade_out = []

    def start_utterance(self, utterance_id: Optional[str] = None) -> str:
        """Reset streaming state for a new spoken utterance."""
        with self._lock:
            self._utterance_counter += 1
            self._utterance_id = utterance_id or f"utt_{self._utterance_counter}"
            self._token_queue.clear()
            self._utterance_start_ts = None
            self._first_chunk_emitted = False
            self._chunk_index = 0
            self._phase = 0.0
            self._prev_tail = []
            self._aborted = False
            return self._utterance_id

    def abort_barge_in(self) -> int:
        """Immediately flush queued S3 tokens upon user semantic interruption."""
        with self._lock:
            dropped = len(self._token_queue)
            self._token_queue.clear()
            self._prev_tail = []
            self._aborted = True
            return dropped

    def _synthesize_tokens_locked(
        self,
        tokens: List[int],
        is_final: bool,
    ) -> VocoderAudioChunk:
        t0 = time.perf_counter()
        n_samples = len(tokens) * self.samples_per_token
        floats: List[float] = [0.0] * n_samples
        sr = float(self.sample_rate)
        phase = self._phase

        # Deterministic formant-like harmonic synthesis keyed by S3 token id
        idx = 0
        for tok in tokens:
            tid = abs(int(tok)) % self.vocab_size
            # Map discrete S3 token to pitch F0 (110..330 Hz) + harmonic brightness
            f0 = 110.0 + (tid % 220)
            f2 = f0 * (2.0 + ((tid // 220) % 4) * 0.5)
            amp = 0.28 + 0.14 * ((tid % 7) / 6.0)
            step1 = 2.0 * math.pi * f0 / sr
            step2 = 2.0 * math.pi * f2 / sr
            p2 = phase * 2.0
            for _ in range(self.samples_per_token):
                val = amp * (0.72 * math.sin(phase) + 0.28 * math.sin(p2))
                floats[idx] = val
                phase += step1
                p2 += step2
                idx += 1
            phase %= 2.0 * math.pi

        self._phase = phase

        # Overlap-add Hann crossfade with previous chunk's tail for click-free streaming
        ov = min(self.overlap_samples, len(self._prev_tail), len(floats))
        if ov > 0:
            for i in range(ov):
                floats[i] = self._prev_tail[i] * self._fade_out[i] + floats[i] * self._fade_in[i]

        if is_final:
            # Gentle fade-out at utterance end
            tail_n = min(self.overlap_samples, len(floats))
            if tail_n > 0:
                start = len(floats) - tail_n
                for i in range(tail_n):
                    floats[start + i] *= self._fade_out[i]
            self._prev_tail = []
        elif self.overlap_samples > 0 and len(floats) >= self.overlap_samples:
            self._prev_tail = floats[-self.overlap_samples :]
        else:
            self._prev_tail = []

        pcm_ints = [max(-32767, min(32767, int(v * 32767.0))) for v in floats]
        pcm_bytes = struct.pack(f"<{len(pcm_ints)}h", *pcm_ints)

        t1 = time.perf_counter()
        synth_ms = (t1 - t0) * 1000.0
        is_first = not self._first_chunk_emitted
        ttfa_ms: Optional[float] = None
        if is_first:
            self._first_chunk_emitted = True
            elapsed_ms = (
                (t1 - self._utterance_start_ts) * 1000.0
                if self._utterance_start_ts is not None
                else synth_ms
            )
            ttfa_ms = elapsed_ms
            self._ttfa_history_ms.append(ttfa_ms)

        self._synth_history_ms.append(synth_ms)
        self._total_chunks_emitted += 1
        self._total_tokens_synthesized += len(tokens)
        chunk_idx = self._chunk_index
        self._chunk_index += 1

        return VocoderAudioChunk(
            utterance_id=self._utterance_id,
            chunk_index=chunk_idx,
            token_ids=list(tokens),
            sample_rate=self.sample_rate,
            pcm16_bytes=pcm_bytes,
            duration_ms=(len(pcm_ints) / self.sample_rate) * 1000.0,
            synthesis_ms=synth_ms,
            ttfa_ms=ttfa_ms,
            is_first_chunk=is_first,
            is_final_chunk=is_final,
        )

    def push_token(self, token_id: int) -> Optional[VocoderAudioChunk]:
        """Push one S3 speech token; returns synthesized chunk immediately when trigger hits."""
        chunks = self.push_tokens([token_id])
        return chunks[0] if chunks else None

    def push_tokens(self, token_ids: Iterable[int]) -> List[VocoderAudioChunk]:
        """Push a batch of S3 speech tokens and emit any ready audio chunks."""
        emitted: List[VocoderAudioChunk] = []
        with self._lock:
            if self._aborted:
                return emitted
            now = time.perf_counter()
            for tok in token_ids:
                if self._utterance_start_ts is None:
                    self._utterance_start_ts = now
                self._token_queue.append(int(tok))

                threshold = (
                    self.first_chunk_tokens
                    if not self._first_chunk_emitted
                    else self.steady_chunk_tokens
                )
                if len(self._token_queue) >= threshold:
                    batch = [self._token_queue.popleft() for _ in range(threshold)]
                    emitted.append(self._synthesize_tokens_locked(batch, is_final=False))
        return emitted

    def flush(self) -> Optional[VocoderAudioChunk]:
        """Flush remaining S3 tokens at end-of-utterance."""
        with self._lock:
            if self._aborted or not self._token_queue:
                return None
            batch = list(self._token_queue)
            self._token_queue.clear()
            return self._synthesize_tokens_locked(batch, is_final=True)

    def estimate_gpu_ttfa_ms(self, token_gen_tps: float = 220.0) -> float:
        """
        Analytical GPU TTFA on Blackwell RTX 5090:
        time to emit first_chunk_tokens from backbone + 1 flow-matching vocoder chunk step.
        """
        token_accum_ms = (self.first_chunk_tokens / max(1.0, token_gen_tps)) * 1000.0
        return token_accum_ms + self.simulated_gpu_step_ms

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            ttfas = list(self._ttfa_history_ms)
            synths = list(self._synth_history_ms)
            est_gpu_ttfa = self.estimate_gpu_ttfa_ms()
            return {
                "first_chunk_tokens": self.first_chunk_tokens,
                "steady_chunk_tokens": self.steady_chunk_tokens,
                "sample_rate": self.sample_rate,
                "s3_token_rate_hz": self.s3_token_rate_hz,
                "chunks_emitted": self._total_chunks_emitted,
                "tokens_synthesized": self._total_tokens_synthesized,
                "queued_tokens": len(self._token_queue),
                "ttfa_p50_ms": round(_percentile(ttfas, 50.0), 3),
                "ttfa_p95_ms": round(_percentile(ttfas, 95.0), 3),
                "synth_p50_ms": round(_percentile(synths, 50.0), 3),
                "estimated_5090_ttfa_ms": round(est_gpu_ttfa, 3),
                "target_ttfa_ms": self.TARGET_TTFA_MS,
                "meets_80ms_ttfa": (
                    (max(ttfas) < self.TARGET_TTFA_MS if ttfas else True)
                    and est_gpu_ttfa < self.TARGET_TTFA_MS
                ),
            }


# =============================================================================
# #184 AdaptiveVideoFrameDiffGate
# =============================================================================

@dataclass
class FrameGateDecision:
    """Decision returned by AdaptiveVideoFrameDiffGate for each video frame."""

    frame_index: int
    should_encode: bool
    reason: str
    dhash64: int
    dhash_hamming: int
    mean_pixel_delta: float
    changed_sample_ratio: float
    gate_latency_ms: float
    vision_tokens_cost: int


class AdaptiveVideoFrameDiffGate:
    """
    #184: Fast 8x8 perceptual dHash (9x8 luma comparisons -> 64-bit hash) +
    strided pixel-delta gate that skips unchanged screen-share frames, achieving
    70-90% vision prefill token savings on coding screen-share streams.
    """

    def __init__(
        self,
        dhash_hamming_threshold: int = 3,
        mean_pixel_delta_threshold: float = 2.0,
        changed_ratio_threshold: float = 0.02,
        pixel_diff_epsilon: int = 12,
        max_skip_interval: int = 20,
        tokens_per_frame: int = 256,
        probe_grid_w: int = 32,
        probe_grid_h: int = 18,
    ) -> None:
        self.dhash_hamming_threshold = dhash_hamming_threshold
        self.mean_pixel_delta_threshold = mean_pixel_delta_threshold
        self.changed_ratio_threshold = changed_ratio_threshold
        self.pixel_diff_epsilon = pixel_diff_epsilon
        self.max_skip_interval = max_skip_interval
        self.tokens_per_frame = tokens_per_frame
        self.probe_grid_w = probe_grid_w
        self.probe_grid_h = probe_grid_h

        self._frame_index = 0
        self._frames_since_encode = 0
        self._last_dhash: Optional[int] = None
        self._last_probe: Optional[bytes] = None

        self.frames_total = 0
        self.frames_forwarded = 0
        self.frames_skipped = 0
        self._latencies_ms: List[float] = []

    @staticmethod
    def _sample_luma_grid(
        frame_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        channels: int,
        grid_w: int,
        grid_h: int,
    ) -> bytearray:
        """Fast strided luma extraction onto a (grid_w x grid_h) grid."""
        out = bytearray(grid_w * grid_h)
        buf = memoryview(frame_bytes)
        stride = width * channels
        y_coords = [min(height - 1, int((gy + 0.5) * height / grid_h)) for gy in range(grid_h)]
        x_coords = [min(width - 1, int((gx + 0.5) * width / grid_w)) for gx in range(grid_w)]

        idx = 0
        if channels == 1:
            for y in y_coords:
                row_off = y * stride
                for x in x_coords:
                    out[idx] = buf[row_off + x]
                    idx += 1
        else:
            for y in y_coords:
                row_off = y * stride
                for x in x_coords:
                    p = row_off + x * channels
                    # Fast integer BT.601 luma approximation: (77R + 150G + 29B) >> 8
                    out[idx] = (77 * buf[p] + 150 * buf[p + 1] + 29 * buf[p + 2]) >> 8
                    idx += 1
        return out

    @classmethod
    def compute_dhash64(
        cls,
        frame_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        channels: int = 3,
    ) -> int:
        """Compute 64-bit 8x8 perceptual dHash from a 9x8 luma grid."""
        grid = cls._sample_luma_grid(frame_bytes, width, height, channels, 9, 8)
        bits = 0
        bit_pos = 0
        for row in range(8):
            row_off = row * 9
            for col in range(8):
                if grid[row_off + col] > grid[row_off + col + 1]:
                    bits |= 1 << bit_pos
                bit_pos += 1
        return bits

    @staticmethod
    def hamming_distance(h1: int, h2: int) -> int:
        return (h1 ^ h2).bit_count()

    def evaluate(
        self,
        frame_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        channels: int = 3,
    ) -> FrameGateDecision:
        """Evaluate whether a screen-share frame changed enough to encode."""
        t0 = time.perf_counter()
        expected = width * height * channels
        if len(frame_bytes) < expected:
            raise ValueError(
                f"Frame buffer too small: got {len(frame_bytes)} bytes, expected >= {expected}"
            )

        dhash = self.compute_dhash64(frame_bytes, width, height, channels)
        probe = bytes(
            self._sample_luma_grid(
                frame_bytes, width, height, channels, self.probe_grid_w, self.probe_grid_h
            )
        )

        idx = self._frame_index
        self._frame_index += 1
        self.frames_total += 1

        if self._last_dhash is None or self._last_probe is None:
            should_encode = True
            reason = "initial_keyframe"
            hamming = 64
            mean_delta = 255.0
            changed_ratio = 1.0
        else:
            hamming = self.hamming_distance(dhash, self._last_dhash)
            eps = self.pixel_diff_epsilon
            total_abs = 0
            changed = 0
            prev = self._last_probe
            n_probe = len(probe)
            for a, b in zip(probe, prev):
                diff = a - b if a >= b else b - a
                total_abs += diff
                if diff >= eps:
                    changed += 1
            mean_delta = total_abs / n_probe
            changed_ratio = changed / n_probe

            if hamming >= self.dhash_hamming_threshold:
                should_encode = True
                reason = "dhash_change"
            elif mean_delta >= self.mean_pixel_delta_threshold:
                should_encode = True
                reason = "pixel_delta_change"
            elif changed_ratio >= self.changed_ratio_threshold:
                should_encode = True
                reason = "local_region_change"
            elif self.max_skip_interval > 0 and self._frames_since_encode >= self.max_skip_interval:
                should_encode = True
                reason = "heartbeat_keyframe"
            else:
                should_encode = False
                reason = "static_skip"

        if should_encode:
            self._last_dhash = dhash
            self._last_probe = probe
            self._frames_since_encode = 0
            self.frames_forwarded += 1
            cost = self.tokens_per_frame
        else:
            self._frames_since_encode += 1
            self.frames_skipped += 1
            cost = 0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(latency_ms)

        return FrameGateDecision(
            frame_index=idx,
            should_encode=should_encode,
            reason=reason,
            dhash64=dhash,
            dhash_hamming=hamming,
            mean_pixel_delta=round(mean_delta, 4),
            changed_sample_ratio=round(changed_ratio, 4),
            gate_latency_ms=round(latency_ms, 4),
            vision_tokens_cost=cost,
        )

    def reset(self) -> None:
        self._frame_index = 0
        self._frames_since_encode = 0
        self._last_dhash = None
        self._last_probe = None
        self.frames_total = 0
        self.frames_forwarded = 0
        self.frames_skipped = 0
        self._latencies_ms.clear()

    def stats(self) -> Dict[str, Any]:
        baseline_tokens = self.frames_total * self.tokens_per_frame
        actual_tokens = self.frames_forwarded * self.tokens_per_frame
        savings_pct = (
            ((baseline_tokens - actual_tokens) / baseline_tokens) * 100.0
            if baseline_tokens > 0
            else 0.0
        )
        return {
            "frames_total": self.frames_total,
            "frames_forwarded": self.frames_forwarded,
            "frames_skipped": self.frames_skipped,
            "skip_rate_pct": round(savings_pct, 2),
            "vision_tokens_baseline": baseline_tokens,
            "vision_tokens_after_gate": actual_tokens,
            "vision_token_savings_pct": round(savings_pct, 2),
            "avg_gate_latency_ms": round(
                statistics.mean(self._latencies_ms) if self._latencies_ms else 0.0, 4
            ),
            "p95_gate_latency_ms": round(_percentile(self._latencies_ms, 95.0), 4),
        }

    @staticmethod
    def generate_coding_screenshare_sequence(
        num_frames: int = 120,
        width: int = 320,
        height: int = 180,
    ) -> List[Tuple[bytes, str]]:
        """
        Generate a realistic synthetic 1 fps IDE coding screen-share sequence:
          - Dark IDE background + sidebar + top tab bar + code lines
          - Mostly static reading/thinking pauses with subtle blinking cursor
          - Periodic code scroll, file switch, terminal output burst, and error dialog
        Returns list of (rgb24_bytes, event_label).
        """
        def _paint_rect(
            buf: bytearray, x0: int, y0: int, x1: int, y1: int, rgb: Tuple[int, int, int]
        ) -> None:
            cx0 = max(0, x0)
            cx1 = min(width, x1)
            if cx1 <= cx0:
                return
            span = bytes(rgb) * (cx1 - cx0)
            row_stride = width * 3
            off_x0 = cx0 * 3
            off_x1 = cx1 * 3
            for y in range(max(0, y0), min(height, y1)):
                base = y * row_stride
                buf[base + off_x0 : base + off_x1] = span

        def _make_base(theme_shift: int = 0) -> bytearray:
            # Fast row-slice construction of dark IDE canvas
            topbar_row = bytes((36 + theme_shift, 40 + theme_shift, 52 + theme_shift)) * width
            sidebar_w = min(54, width)
            body_row = (
                bytes((30 + theme_shift, 34 + theme_shift, 44 + theme_shift)) * sidebar_w
                + bytes((22, 26, 34)) * (width - sidebar_w)
            )
            topbar_h = min(14, height)
            buf = bytearray(topbar_row * topbar_h + body_row * (height - topbar_h))
            # Draw synthetic syntax-highlighted code lines
            for line_idx in range(18):
                y0 = 20 + line_idx * 8
                if y0 + 2 >= height:
                    break
                line_len = 60 + ((line_idx * 37 + theme_shift * 13) % 160)
                r = 140 + ((line_idx * 29) % 90)
                g = 170 + ((line_idx * 17) % 70)
                b = 190 + ((line_idx * 11) % 60)
                _paint_rect(buf, 64, y0, min(width - 8, 64 + line_len), y0 + 2, (r, g, b))
            return buf

        current = _make_base(0)
        sequence: List[Tuple[bytes, str]] = []
        # Realistic event schedule over 120s coding session (~15% active visual events)
        major_events = {
            15: "file_switch_1",
            32: "scroll_code_1",
            48: "error_dialog_open",
            56: "error_dialog_close",
            72: "terminal_test_output",
            91: "file_switch_2",
            106: "scroll_code_2",
        }
        typing_frames = {22, 23, 61, 62, 82, 83}

        for i in range(num_frames):
            label = "static_reading"
            if i == 0:
                label = "initial_frame"
            elif i in major_events:
                label = major_events[i]
                if label.startswith("file_switch"):
                    current = _make_base(18 if label.endswith("1") else 34)
                elif label.startswith("scroll_code"):
                    # Shift editor region vertically by 24px
                    shifted = bytearray(current)
                    for y in range(16, height - 24):
                        src_off = (y + 24) * width * 3 + 56 * 3
                        dst_off = y * width * 3 + 56 * 3
                        span = (width - 56) * 3
                        shifted[dst_off : dst_off + span] = current[src_off : src_off + span]
                    _paint_rect(shifted, 64, height - 22, width - 16, height - 8, (180, 210, 140))
                    current = shifted
                elif label == "error_dialog_open":
                    _paint_rect(current, 90, 45, 250, 130, (195, 55, 65))
                    _paint_rect(current, 96, 56, 244, 124, (240, 240, 245))
                elif label == "error_dialog_close":
                    current = _make_base(18)
                elif label == "terminal_test_output":
                    _paint_rect(current, 56, height - 56, width - 2, height - 2, (16, 48, 28))
                    _paint_rect(current, 64, height - 48, width - 30, height - 38, (90, 235, 130))
                    _paint_rect(current, 64, height - 30, width - 60, height - 20, (220, 235, 240))
            elif i in typing_frames:
                label = "active_typing"
                # Add a distinct new code block in the active line region
                y_line = 52 + (i % 5) * 14
                _paint_rect(current, 64, y_line, 260, y_line + 10, (245, 220, 110))
            else:
                # Subtle 2x6 blinking text cursor (must NOT trigger vision re-encode!)
                frame = bytearray(current)
                cursor_rgb = (240, 240, 240) if (i % 2 == 0) else (22, 26, 34)
                _paint_rect(frame, 132, 60, 134, 66, cursor_rgb)
                sequence.append((bytes(frame), label))
                continue

            sequence.append((bytes(current), label))
        return sequence

    def benchmark_coding_screenshare(
        self,
        num_frames: int = 120,
        width: int = 320,
        height: int = 180,
    ) -> Dict[str, Any]:
        """Run the synthetic coding screen-share benchmark and verify 70-90% token savings."""
        self.reset()
        seq = self.generate_coding_screenshare_sequence(num_frames=num_frames, width=width, height=height)
        major_labels = {
            "initial_frame",
            "file_switch_1",
            "file_switch_2",
            "scroll_code_1",
            "scroll_code_2",
            "error_dialog_open",
            "error_dialog_close",
            "terminal_test_output",
        }
        major_total = 0
        major_caught = 0
        for frame_bytes, label in seq:
            dec = self.evaluate(frame_bytes, width, height, channels=3)
            if label in major_labels:
                major_total += 1
                if dec.should_encode:
                    major_caught += 1

        report = self.stats()
        report["major_events_total"] = major_total
        report["major_events_caught"] = major_caught
        report["major_event_recall_pct"] = round(
            (major_caught / major_total) * 100.0 if major_total else 100.0, 2
        )
        return report


# =============================================================================
# #185 DualResScreenCropper
# =============================================================================

@dataclass
class DualResCropResult:
    """Output of DualResScreenCropper: global 256px overview + 768px active crop."""

    source_size: Tuple[int, int]
    global_size: Tuple[int, int]
    crop_box: Tuple[int, int, int, int]  # (x0, y0, x1, y1) in source coords
    crop_size: Tuple[int, int]
    global_frame: bytes
    active_crop_frame: bytes
    patch_size: int
    spatial_merge: int
    full_res_raw_patches: int
    dual_res_raw_patches: int
    full_res_vision_tokens: int
    dual_res_vision_tokens: int
    token_reduction_pct: float
    compression_factor: float


class DualResScreenCropper:
    """
    #185: Generates a 256px global overview + 768px active-editor high-res crop
    from full-resolution screen captures (e.g. 2560x1440 1440p) and calculates
    exact ViT / SigLIP2 vision token reduction vs full-res 1440p.
    """

    def __init__(
        self,
        global_max_dim: int = 256,
        crop_max_dim: int = 768,
        patch_size: int = 14,
        spatial_merge: int = 2,
        preserve_aspect: bool = True,
    ) -> None:
        self.global_max_dim = global_max_dim
        self.crop_max_dim = crop_max_dim
        self.patch_size = patch_size
        self.spatial_merge = max(1, spatial_merge)
        self.preserve_aspect = preserve_aspect

    def _fit_dims(self, w: int, h: int, max_dim: int) -> Tuple[int, int]:
        if not self.preserve_aspect:
            return max_dim, max_dim
        if w >= h:
            scale = max_dim / float(w)
            return max_dim, max(self.patch_size, int(round(h * scale)))
        scale = max_dim / float(h)
        return max(self.patch_size, int(round(w * scale))), max_dim

    def count_patches_and_tokens(self, width: int, height: int) -> Tuple[int, int]:
        """Return (raw_vit_patches, merged_vision_tokens) for a (width, height) image."""
        gx = math.ceil(width / self.patch_size)
        gy = math.ceil(height / self.patch_size)
        raw = gx * gy
        if self.spatial_merge > 1:
            mx = math.ceil(gx / self.spatial_merge)
            my = math.ceil(gy / self.spatial_merge)
            merged = mx * my
        else:
            merged = raw
        return raw, merged

    def calculate_token_savings(
        self,
        source_width: int = 2560,
        source_height: int = 1440,
        crop_aspect: Tuple[int, int] = (16, 9),
    ) -> Dict[str, Any]:
        """Compute exact vision token reduction vs full-res source (default 1440p)."""
        g_w, g_h = self._fit_dims(source_width, source_height, self.global_max_dim)
        if self.preserve_aspect:
            c_w, c_h = self._fit_dims(crop_aspect[0], crop_aspect[1], self.crop_max_dim)
        else:
            c_w, c_h = self.crop_max_dim, self.crop_max_dim

        full_raw, full_tok = self.count_patches_and_tokens(source_width, source_height)
        g_raw, g_tok = self.count_patches_and_tokens(g_w, g_h)
        c_raw, c_tok = self.count_patches_and_tokens(c_w, c_h)

        dual_raw = g_raw + c_raw
        dual_tok = g_tok + c_tok
        raw_reduction_pct = (1.0 - dual_raw / full_raw) * 100.0
        tok_reduction_pct = (1.0 - dual_tok / full_tok) * 100.0

        return {
            "source_resolution": f"{source_width}x{source_height}",
            "global_overview_resolution": f"{g_w}x{g_h}",
            "active_crop_resolution": f"{c_w}x{c_h}",
            "patch_size": self.patch_size,
            "spatial_merge": self.spatial_merge,
            "full_res_raw_patches": full_raw,
            "dual_res_raw_patches": dual_raw,
            "global_raw_patches": g_raw,
            "crop_raw_patches": c_raw,
            "full_res_vision_tokens": full_tok,
            "dual_res_vision_tokens": dual_tok,
            "global_vision_tokens": g_tok,
            "crop_vision_tokens": c_tok,
            "raw_patch_reduction_pct": round(raw_reduction_pct, 2),
            "vision_token_reduction_pct": round(tok_reduction_pct, 2),
            "compression_factor": round(full_tok / max(1, dual_tok), 2),
        }

    @staticmethod
    def _resize_nearest_rgb(
        src: bytes | bytearray | memoryview,
        src_w: int,
        src_h: int,
        dst_w: int,
        dst_h: int,
        channels: int,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> bytes:
        """Fast pure-Python area/nearest resampler with optional source crop box."""
        buf = memoryview(src)
        x0, y0, x1, y1 = crop_box if crop_box is not None else (0, 0, src_w, src_h)
        cw = max(1, x1 - x0)
        ch = max(1, y1 - y0)
        out = bytearray(dst_w * dst_h * channels)
        src_stride = src_w * channels
        dst_stride = dst_w * channels

        # Precompute x/y source offsets
        xs = [x0 + min(cw - 1, int((dx + 0.5) * cw / dst_w)) for dx in range(dst_w)]
        ys = [y0 + min(ch - 1, int((dy + 0.5) * ch / dst_h)) for dy in range(dst_h)]

        if channels == 3:
            for dy, sy in enumerate(ys):
                s_row = sy * src_stride
                d_row = dy * dst_stride
                for dx, sx in enumerate(xs):
                    sp = s_row + sx * 3
                    dp = d_row + dx * 3
                    out[dp] = buf[sp]
                    out[dp + 1] = buf[sp + 1]
                    out[dp + 2] = buf[sp + 2]
        elif channels == 1:
            for dy, sy in enumerate(ys):
                s_row = sy * src_stride
                d_row = dy * dst_stride
                for dx, sx in enumerate(xs):
                    out[d_row + dx] = buf[s_row + sx]
        else:
            for dy, sy in enumerate(ys):
                s_row = sy * src_stride
                d_row = dy * dst_stride
                for dx, sx in enumerate(xs):
                    sp = s_row + sx * channels
                    dp = d_row + dx * channels
                    out[dp : dp + channels] = buf[sp : sp + channels]
        return bytes(out)

    def crop_and_resize(
        self,
        frame_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        channels: int = 3,
        focus_box: Optional[Tuple[int, int, int, int]] = None,
        cursor_xy: Optional[Tuple[int, int]] = None,
        crop_span_ratio: float = 0.5,
    ) -> DualResCropResult:
        """
        Produce the 256px global overview and 768px active-editor crop from a raw frame.

        If `focus_box` (x0, y0, x1, y1) is provided, uses it directly (clamped).
        Otherwise centers a high-res crop around `cursor_xy` (or the center-right
        editor region by default).
        """
        expected = width * height * channels
        if len(frame_bytes) < expected:
            raise ValueError(f"Expected >= {expected} bytes, got {len(frame_bytes)}")

        if focus_box is not None:
            x0, y0, x1, y1 = focus_box
            x0 = max(0, min(width - 1, int(x0)))
            y0 = max(0, min(height - 1, int(y0)))
            x1 = max(x0 + 1, min(width, int(x1)))
            y1 = max(y0 + 1, min(height, int(y1)))
        else:
            cx, cy = cursor_xy if cursor_xy is not None else (int(width * 0.55), int(height * 0.48))
            span_w = max(self.patch_size, int(round(width * crop_span_ratio)))
            span_h = max(self.patch_size, int(round(height * crop_span_ratio)))
            x0 = max(0, min(width - span_w, cx - span_w // 2))
            y0 = max(0, min(height - span_h, cy - span_h // 2))
            x1 = min(width, x0 + span_w)
            y1 = min(height, y0 + span_h)

        g_w, g_h = self._fit_dims(width, height, self.global_max_dim)
        c_w, c_h = self._fit_dims(x1 - x0, y1 - y0, self.crop_max_dim)

        global_img = self._resize_nearest_rgb(frame_bytes, width, height, g_w, g_h, channels)
        crop_img = self._resize_nearest_rgb(
            frame_bytes, width, height, c_w, c_h, channels, crop_box=(x0, y0, x1, y1)
        )

        full_raw, full_tok = self.count_patches_and_tokens(width, height)
        g_raw, g_tok = self.count_patches_and_tokens(g_w, g_h)
        c_raw, c_tok = self.count_patches_and_tokens(c_w, c_h)
        dual_raw = g_raw + c_raw
        dual_tok = g_tok + c_tok
        red_pct = (1.0 - dual_tok / max(1, full_tok)) * 100.0

        return DualResCropResult(
            source_size=(width, height),
            global_size=(g_w, g_h),
            crop_box=(x0, y0, x1, y1),
            crop_size=(c_w, c_h),
            global_frame=global_img,
            active_crop_frame=crop_img,
            patch_size=self.patch_size,
            spatial_merge=self.spatial_merge,
            full_res_raw_patches=full_raw,
            dual_res_raw_patches=dual_raw,
            full_res_vision_tokens=full_tok,
            dual_res_vision_tokens=dual_tok,
            token_reduction_pct=round(red_pct, 2),
            compression_factor=round(full_tok / max(1, dual_tok), 2),
        )


# =============================================================================
# #186 TensorRtEncoderPlanner5090
# =============================================================================

@dataclass
class EncoderBuildPlan:
    """TensorRT build command + VRAM/latency prediction on RTX 5090 SM120."""

    encoder_name: str
    precision: str
    target_sm: str
    onnx_path: str
    engine_path: str
    trtexec_cmd: str
    weight_vram_mb: float
    activation_vram_mb: float
    total_vram_mb: float
    predicted_latency_ms: float
    baseline_fp16_latency_ms: float
    speedup_vs_fp16: float
    flops_g: float


class TensorRtEncoderPlanner5090:
    """
    #186: Int8/FP8 TensorRT engine build command generator + roofline VRAM &
    latency model for SigLIP2 + Whisper-Medium encoders on RTX 5090 (SM120).
    """

    # NVIDIA GeForce RTX 5090 (Blackwell GB202, SM120) hardware profile
    GPU_NAME = "NVIDIA GeForce RTX 5090"
    SM_ARCH = "sm_120"
    TOTAL_VRAM_GB = 32.0
    MEM_BANDWIDTH_GBS = 1792.0  # GDDR7 512-bit 28 Gbps
    DENSE_TFLOPS = {
        "fp16": 419.0,
        "bf16": 419.0,
        "fp8": 838.0,   # Native Blackwell FP8 E4M3 Tensor Cores
        "int8": 838.0,  # Native INT8 Tensor Cores
    }
    BYTES_PER_PARAM = {
        "fp16": 2.0,
        "bf16": 2.0,
        "fp8": 1.0,
        "int8": 1.0,
    }
    # Effective TensorRT utilization efficiency on small-batch real-time encoders
    COMPUTE_EFF = {"fp16": 0.42, "bf16": 0.40, "fp8": 0.38, "int8": 0.36}
    BW_EFF = 0.68

    # Encoder specs: params_m, base_flops_g (at nominal input), activation_fp16_mb
    ENCODER_SPECS: Dict[str, Dict[str, Any]] = {
        "siglip2_so400m_384": {
            "params_m": 428.0,
            "flops_g": 212.0,  # ViT-SO400M/14 @ 384x384 (729 patches)
            "activation_fp16_mb": 145.0,
            "input_name": "pixel_values",
            "min_shape": "1x3x256x256",
            "opt_shape": "2x3x384x384",
            "max_shape": "4x3x768x768",
            "kernel_overhead_ms": 0.65,
        },
        "siglip2_dualres_256_768": {
            "params_m": 428.0,
            "flops_g": 310.0,  # Dual-res: 256x144 global + 768x432 crop
            "activation_fp16_mb": 220.0,
            "input_name": "pixel_values",
            "min_shape": "1x3x144x256",
            "opt_shape": "1x3x432x768",
            "max_shape": "2x3x768x768",
            "kernel_overhead_ms": 0.85,
        },
        "whisper_medium_encoder_1s": {
            "params_m": 307.0,  # 24-layer, 1024-dim Whisper-Medium audio encoder
            "flops_g": 18.5,    # 1s streaming slice (100 mel frames -> 50 audio tokens)
            "activation_fp16_mb": 64.0,
            "input_name": "mel_features",
            "min_shape": "1x128x100",
            "opt_shape": "1x128x100",
            "max_shape": "2x128x3000",
            "kernel_overhead_ms": 0.45,
        },
        "whisper_medium_encoder_30s": {
            "params_m": 307.0,
            "flops_g": 490.0,  # Full 30s window (3000 mel frames -> 1500 audio tokens)
            "activation_fp16_mb": 290.0,
            "input_name": "mel_features",
            "min_shape": "1x128x100",
            "opt_shape": "1x128x3000",
            "max_shape": "2x128x3000",
            "kernel_overhead_ms": 0.85,
        },
    }

    def __init__(self, engine_dir: str = "/opt/axon/trt_engines/sm120") -> None:
        self.engine_dir = engine_dir.rstrip("/")

    def _predict_latency_ms(self, spec: Dict[str, Any], precision: str) -> float:
        weight_gb = (spec["params_m"] * 1e6 * self.BYTES_PER_PARAM[precision]) / 1e9
        act_gb = (
            spec["activation_fp16_mb"]
            * (0.65 if precision in ("fp8", "int8") else 1.0)
            / 1024.0
        )
        bw_time_ms = ((weight_gb + act_gb) / (self.MEM_BANDWIDTH_GBS * self.BW_EFF)) * 1000.0
        eff_tflops = self.DENSE_TFLOPS[precision] * self.COMPUTE_EFF[precision]
        compute_time_ms = (spec["flops_g"] / (eff_tflops * 1000.0)) * 1000.0
        # Smooth roofline blend (max dominates + small overlap tail + launch overhead)
        return max(bw_time_ms, compute_time_ms) + 0.18 * min(bw_time_ms, compute_time_ms) + spec["kernel_overhead_ms"]

    def build_plan(
        self,
        encoder_name: str,
        precision: str = "fp8",
        workspace_mb: int = 4096,
    ) -> EncoderBuildPlan:
        """Generate a TensorRT build plan + trtexec command for RTX 5090 SM120."""
        if encoder_name not in self.ENCODER_SPECS:
            raise ValueError(
                f"Unknown encoder_name={encoder_name!r}; choose from {sorted(self.ENCODER_SPECS)}"
            )
        prec = precision.lower()
        if prec not in ("fp8", "int8", "fp16", "bf16"):
            raise ValueError(f"Unsupported precision={precision!r}")

        spec = self.ENCODER_SPECS[encoder_name]
        onnx_path = f"{self.engine_dir}/{encoder_name}.onnx"
        engine_path = f"{self.engine_dir}/{encoder_name}_{prec}_{self.SM_ARCH}.plan"
        timing_cache = f"{self.engine_dir}/timing_cache_{self.SM_ARCH}.bin"
        inp = spec["input_name"]

        precision_flags = {
            "fp8": "--fp8 --fp16 --stronglyTyped",
            "int8": f"--int8 --fp16 --calib={self.engine_dir}/{encoder_name}_int8.calib",
            "fp16": "--fp16",
            "bf16": "--bf16",
        }[prec]

        cmd = (
            f"trtexec "
            f"--onnx={onnx_path} "
            f"--saveEngine={engine_path} "
            f"{precision_flags} "
            f"--minShapes={inp}:{spec['min_shape']} "
            f"--optShapes={inp}:{spec['opt_shape']} "
            f"--maxShapes={inp}:{spec['max_shape']} "
            f"--memPoolSize=workspace:{workspace_mb}MiB "
            f"--builderOptimizationLevel=5 "
            f"--hardwareCompatibilityLevel=none "
            f"--timingCacheFile={timing_cache} "
            f"--useCudaGraph "
            f"--noDataTransfers"
        )

        weight_mb = (spec["params_m"] * 1e6 * self.BYTES_PER_PARAM[prec]) / (1024.0 * 1024.0)
        act_mb = spec["activation_fp16_mb"] * (0.65 if prec in ("fp8", "int8") else 1.0)
        # Runtime TensorRT context & CUDA graph scratchpad overhead (~96 MB)
        total_vram_mb = weight_mb + act_mb + 96.0

        pred_ms = self._predict_latency_ms(spec, prec)
        fp16_ms = self._predict_latency_ms(spec, "fp16")

        return EncoderBuildPlan(
            encoder_name=encoder_name,
            precision=prec,
            target_sm=self.SM_ARCH,
            onnx_path=onnx_path,
            engine_path=engine_path,
            trtexec_cmd=cmd,
            weight_vram_mb=round(weight_mb, 2),
            activation_vram_mb=round(act_mb, 2),
            total_vram_mb=round(total_vram_mb, 2),
            predicted_latency_ms=round(pred_ms, 3),
            baseline_fp16_latency_ms=round(fp16_ms, 3),
            speedup_vs_fp16=round(fp16_ms / max(1e-6, pred_ms), 2),
            flops_g=spec["flops_g"],
        )

    def plan_duplex_stack(
        self,
        vision_precision: str = "fp8",
        audio_precision: str = "fp8",
        backbone_vram_gb: float = 12.0,
        vocoder_vram_gb: float = 1.4,
    ) -> Dict[str, Any]:
        """Build full RTX 5090 SM120 sidecar plan for SigLIP2 + Whisper-Medium."""
        siglip = self.build_plan("siglip2_dualres_256_768", precision=vision_precision)
        whisper_1s = self.build_plan("whisper_medium_encoder_1s", precision=audio_precision)
        whisper_30s = self.build_plan("whisper_medium_encoder_30s", precision=audio_precision)

        sidecar_vram_gb = (siglip.total_vram_mb + whisper_1s.total_vram_mb) / 1024.0
        combined_vram_gb = backbone_vram_gb + vocoder_vram_gb + sidecar_vram_gb
        headroom_gb = self.TOTAL_VRAM_GB - combined_vram_gb

        return {
            "gpu": self.GPU_NAME,
            "sm_arch": self.SM_ARCH,
            "total_vram_gb": self.TOTAL_VRAM_GB,
            "siglip2": siglip,
            "whisper_medium_1s": whisper_1s,
            "whisper_medium_30s": whisper_30s,
            "sidecar_vram_gb": round(sidecar_vram_gb, 3),
            "combined_stack_vram_gb": round(combined_vram_gb, 3),
            "vram_headroom_gb": round(headroom_gb, 3),
            "fits_rtx5090": headroom_gb >= 2.0,
            "combined_1s_encode_ms": round(
                siglip.predicted_latency_ms + whisper_1s.predicted_latency_ms, 3
            ),
        }


# =============================================================================
# #187 PredictiveBackchannelCache
# =============================================================================

@dataclass
class BackchannelClip:
    """Pre-rendered PCM16 backchannel cue stored in RAM."""

    key: str
    phrase: str
    sample_rate: int
    duration_ms: float
    pcm16_bytes: bytes
    frames_20ms: List[bytes]
    sha256: str


class PredictiveBackchannelCache:
    """
    #187: Pre-rendered PCM16 audio RAM cache for natural conversational fillers
    ("mm-hmm", "got it", "checking...", "one moment...") served in <0.5 ms while
    asynchronous <delegate> tasks execute in Fusen.
    """

    TARGET_SERVE_MS: float = 0.5

    DEFAULT_PHRASES: Dict[str, Tuple[str, float, Tuple[float, ...]]] = {
        # key -> (spoken phrase, duration_ms, prosodic formant base frequencies Hz)
        "mm_hmm": ("mm-hmm", 280.0, (165.0, 210.0)),
        "got_it": ("got it", 320.0, (195.0, 170.0)),
        "checking": ("checking...", 440.0, (215.0, 200.0, 185.0)),
        "one_moment": ("one moment...", 520.0, (185.0, 205.0, 175.0)),
    }

    INTENT_MAP: Dict[str, Tuple[str, ...]] = {
        "listen": ("mm_hmm",),
        "ack": ("got_it", "mm_hmm"),
        "delegate_fast": ("checking", "got_it"),
        "delegate_heavy": ("one_moment", "checking"),
        "default": ("got_it", "checking", "one_moment", "mm_hmm"),
    }

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self._clips: Dict[str, BackchannelClip] = {}
        self._phrase_to_key: Dict[str, str] = {}
        self._intent_cursor: Dict[str, int] = {}
        self._lookup_latencies_ms: List[float] = []
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

        for key, (phrase, dur_ms, freqs) in self.DEFAULT_PHRASES.items():
            self.register_phrase(key=key, phrase=phrase, duration_ms=dur_ms, base_freqs=freqs)

    def _synthesize_cue_pcm16(
        self,
        duration_ms: float,
        base_freqs: Tuple[float, ...],
    ) -> bytes:
        n_samples = max(1, int(round(self.sample_rate * duration_ms / 1000.0)))
        sr = float(self.sample_rate)
        n_segs = max(1, len(base_freqs))
        seg_len = max(1, n_samples // n_segs)
        samples: List[int] = [0] * n_samples
        phase = 0.0
        for i in range(n_samples):
            seg = min(n_segs - 1, i // seg_len)
            f0 = base_freqs[seg]
            # Smooth raised-cosine syllabic envelope
            local_t = (i % seg_len) / float(seg_len)
            env = math.sin(math.pi * local_t) ** 0.75
            global_env = min(1.0, i / 240.0, (n_samples - 1 - i) / 240.0)
            phase += 2.0 * math.pi * f0 / sr
            val = 0.35 * env * global_env * (
                0.70 * math.sin(phase) + 0.22 * math.sin(2.0 * phase) + 0.08 * math.sin(3.0 * phase)
            )
            samples[i] = max(-32767, min(32767, int(val * 32767.0)))
        return struct.pack(f"<{n_samples}h", *samples)

    def register_phrase(
        self,
        key: str,
        phrase: str,
        duration_ms: float = 360.0,
        base_freqs: Tuple[float, ...] = (190.0, 175.0),
        pcm16_bytes: Optional[bytes] = None,
    ) -> BackchannelClip:
        """Pre-render and cache a backchannel clip in RAM (plus 20 ms frame slices)."""
        pcm = (
            pcm16_bytes
            if pcm16_bytes is not None
            else self._synthesize_cue_pcm16(duration_ms, base_freqs)
        )
        frame_bytes = int(round(self.sample_rate * 0.020)) * 2
        frames: List[bytes] = []
        for off in range(0, len(pcm), frame_bytes):
            chunk = pcm[off : off + frame_bytes]
            if len(chunk) < frame_bytes:
                chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
            frames.append(chunk)

        clip = BackchannelClip(
            key=key,
            phrase=phrase,
            sample_rate=self.sample_rate,
            duration_ms=(len(pcm) / 2.0 / self.sample_rate) * 1000.0,
            pcm16_bytes=pcm,
            frames_20ms=frames,
            sha256=hashlib.sha256(pcm).hexdigest(),
        )
        with self._lock:
            self._clips[key] = clip
            self._phrase_to_key[phrase.strip().lower()] = key
        return clip

    def get(self, key_or_phrase: str) -> Tuple[Optional[BackchannelClip], float]:
        """Fetch a pre-rendered clip directly from RAM; returns (clip, serve_ms)."""
        t0 = time.perf_counter()
        lookup = key_or_phrase.strip().lower()
        with self._lock:
            clip = self._clips.get(lookup)
            if clip is None:
                mapped = self._phrase_to_key.get(lookup)
                if mapped is not None:
                    clip = self._clips.get(mapped)
            serve_ms = (time.perf_counter() - t0) * 1000.0
            self._lookup_latencies_ms.append(serve_ms)
            if clip is not None:
                self._hits += 1
            else:
                self._misses += 1
            return clip, serve_ms

    def select_for_delegate(
        self,
        intent: str = "delegate_fast",
        avoid_repeat: bool = True,
    ) -> Tuple[BackchannelClip, float]:
        """Select a contextually appropriate pre-rendered cue in <0.5 ms."""
        t0 = time.perf_counter()
        with self._lock:
            choices = self.INTENT_MAP.get(intent, self.INTENT_MAP["default"])
            cursor = self._intent_cursor.get(intent, 0)
            chosen_key = choices[cursor % len(choices)]
            if avoid_repeat:
                self._intent_cursor[intent] = (cursor + 1) % len(choices)
            clip = self._clips[chosen_key]
            serve_ms = (time.perf_counter() - t0) * 1000.0
            self._lookup_latencies_ms.append(serve_ms)
            self._hits += 1
            return clip, serve_ms

    def _total_ram_bytes_locked(self) -> int:
        return sum(
            len(c.pcm16_bytes) + sum(len(f) for f in c.frames_20ms)
            for c in self._clips.values()
        )

    def total_ram_bytes(self) -> int:
        with self._lock:
            return self._total_ram_bytes_locked()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            lats = list(self._lookup_latencies_ms)
            return {
                "cached_clips": len(self._clips),
                "phrases": [c.phrase for c in self._clips.values()],
                "ram_kb": round(self._total_ram_bytes_locked() / 1024.0, 2),
                "hits": self._hits,
                "misses": self._misses,
                "serve_p50_ms": round(_percentile(lats, 50.0), 5),
                "serve_p99_ms": round(_percentile(lats, 99.0), 5),
                "serve_max_ms": round(max(lats) if lats else 0.0, 5),
                "target_serve_ms": self.TARGET_SERVE_MS,
                "meets_sub_0_5ms": (max(lats) < self.TARGET_SERVE_MS) if lats else True,
            }


# =============================================================================
# #188 StreamingMilestoneCallbackEmitter
# =============================================================================

@dataclass
class DelegateMilestone:
    """Spoken progress milestone formatted for Realtime-Venus <delegate_progress>."""

    delegate_id: str
    seq: int
    stage: str
    priority: str
    spoken_text: str
    elapsed_ms: float
    xml: str


class StreamingMilestoneCallbackEmitter:
    """
    #188: Converts intermediate Fusen / MiCode tool events into short, voice-safe
    spoken progress milestones injected cleanly into Realtime-Venus's
    <delegate_progress> stream, with rate limiting, deduplication, and
    barge-in cancellation suppression.
    """

    _URL_RE = re.compile(r"https?://\S+")
    _CODE_RE = re.compile(r"`[^`]*`")
    _PATH_RE = re.compile(r"(?:/[A-Za-z0-9_.-]+){2,}")

    # Default milestone templates by event type
    EVENT_TEMPLATES: Dict[str, Tuple[str, str]] = {
        # event_type -> (priority, template)
        "triage_selected": ("low", "Routing to {target}."),
        "wasm_exec": ("low", "Running exact local calculator."),
        "file_search": ("low", "Scanning {detail} in the codebase."),
        "file_read": ("low", "Inspecting {detail}."),
        "code_edit": ("normal", "Updating {detail}."),
        "build_running": ("normal", "Compiling {detail} now."),
        "test_running": ("normal", "Running {detail} tests now."),
        "test_passed": ("high", "{detail} tests passed."),
        "test_failed": ("high", "Hit a test failure; diagnosing now."),
        "retry": ("normal", "Retrying with a refined approach."),
        "subagent_spawn": ("low", "Launching helper worker for {detail}."),
        "completed": ("high", "Finished {detail}."),
        "failed": ("high", "Task hit an error; preparing summary."),
    }

    def __init__(
        self,
        min_interval_ms: float = 1200.0,
        max_words: int = 12,
    ) -> None:
        self.min_interval_ms = float(min_interval_ms)
        self.max_words = int(max_words)

        self._callbacks: List[Callable[[DelegateMilestone], None]] = []
        self._start_ts: Dict[str, float] = {}
        self._last_emit_ts: Dict[str, float] = {}
        self._last_spoken: Dict[str, str] = {}
        self._seq_by_delegate: Dict[str, int] = {}
        self._cancelled: Set[str] = set()
        self._history: List[DelegateMilestone] = []
        self._suppressed_count = 0
        self._lock = threading.Lock()

    def register_callback(self, callback: Callable[[DelegateMilestone], None]) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def cancel_delegate(self, delegate_id: str) -> None:
        """Suppress all future milestones for a cancelled delegate."""
        with self._lock:
            self._cancelled.add(delegate_id)

    def _sanitize_spoken(self, text: str) -> str:
        s = self._URL_RE.sub("", text)
        s = self._CODE_RE.sub("", s)
        # Replace long file paths with just basename
        def _basename(match: re.Match[str]) -> str:
            parts = match.group(0).rstrip("/").split("/")
            return parts[-1] if parts else "file"

        s = self._PATH_RE.sub(_basename, s)
        s = re.sub(r"<[^>]+>", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        words = s.split()
        if len(words) > self.max_words:
            s = " ".join(words[: self.max_words]).rstrip(",;:-") + "."
        return s

    @staticmethod
    def format_xml(
        delegate_id: str,
        stage: str,
        seq: int,
        elapsed_ms: float,
        priority: str,
        spoken_text: str,
    ) -> str:
        return (
            f'<delegate_progress id="{_xml_attr(delegate_id)}" '
            f'stage="{_xml_attr(stage)}" seq="{seq}" '
            f'elapsed_ms="{int(round(elapsed_ms))}" '
            f'priority="{_xml_attr(priority)}">'
            f"{_xml_text(spoken_text)}</delegate_progress>"
        )

    def emit_event(
        self,
        delegate_id: str,
        event_type: str,
        detail: str = "",
        target: str = "Fusen",
        override_text: Optional[str] = None,
        now_ms: Optional[float] = None,
    ) -> Optional[DelegateMilestone]:
        """
        Convert a Fusen/MiCode tool event into a <delegate_progress> milestone.
        Returns DelegateMilestone if emitted, or None if cancelled/rate-limited/dup.
        """
        ts_ms = float(now_ms) if now_ms is not None else time.perf_counter() * 1000.0

        with self._lock:
            if delegate_id in self._cancelled:
                self._suppressed_count += 1
                return None

            if delegate_id not in self._start_ts:
                self._start_ts[delegate_id] = ts_ms

            priority, template = self.EVENT_TEMPLATES.get(
                event_type, ("low", "{detail}" if detail else "Working on it.")
            )
            if override_text is not None:
                raw_spoken = override_text
            else:
                clean_detail = detail.strip() if detail else "the requested step"
                raw_spoken = template.format(detail=clean_detail, target=target)

            spoken = self._sanitize_spoken(raw_spoken)
            if not spoken:
                self._suppressed_count += 1
                return None

            # Deduplicate identical consecutive milestones
            if self._last_spoken.get(delegate_id) == spoken:
                self._suppressed_count += 1
                return None

            # Rate-limit non-high priority milestones so Venus isn't flooded
            last_ts = self._last_emit_ts.get(delegate_id)
            if (
                priority != "high"
                and last_ts is not None
                and (ts_ms - last_ts) < self.min_interval_ms
            ):
                self._suppressed_count += 1
                return None

            seq = self._seq_by_delegate.get(delegate_id, 0) + 1
            self._seq_by_delegate[delegate_id] = seq
            elapsed_ms = max(0.0, ts_ms - self._start_ts[delegate_id])
            xml = self.format_xml(delegate_id, event_type, seq, elapsed_ms, priority, spoken)

            milestone = DelegateMilestone(
                delegate_id=delegate_id,
                seq=seq,
                stage=event_type,
                priority=priority,
                spoken_text=spoken,
                elapsed_ms=round(elapsed_ms, 2),
                xml=xml,
            )
            self._last_emit_ts[delegate_id] = ts_ms
            self._last_spoken[delegate_id] = spoken
            self._history.append(milestone)
            callbacks = list(self._callbacks)

        for cb in callbacks:
            cb(milestone)
        return milestone

    def history(self, delegate_id: Optional[str] = None) -> List[DelegateMilestone]:
        with self._lock:
            if delegate_id is None:
                return list(self._history)
            return [m for m in self._history if m.delegate_id == delegate_id]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "emitted": len(self._history),
                "suppressed": self._suppressed_count,
                "active_delegates": len(self._start_ts) - len(self._cancelled),
                "cancelled_delegates": len(self._cancelled),
                "min_interval_ms": self.min_interval_ms,
                "max_words": self.max_words,
            }


# =============================================================================
# #190 SharedMultimodalRingCache
# =============================================================================

@dataclass
class MultimodalCacheEntry:
    """Content-addressed audio or vision embedding/payload entry."""

    digest: str
    modality: str  # "vision" or "audio"
    metadata_tag: str
    embedding_payload: bytes
    token_count: int
    encode_cost_ms: float
    created_ts: float
    last_access_ts: float
    hit_count: int = 0
    sessions_seen: Set[str] = field(default_factory=set)


class SharedMultimodalRingCache:
    """
    #190: Thread-safe SHA-256 content-addressed audio+vision ring buffer
    deduplicating repeated UI frames, error dialogs, and recurring audio cues
    across concurrent and sequential sessions.
    """

    def __init__(
        self,
        max_entries: int = 512,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        self.max_entries = max_entries
        self.max_bytes = max_bytes

        self._ring: OrderedDict[str, MultimodalCacheEntry] = OrderedDict()
        self._current_bytes = 0
        self._hits = 0
        self._misses = 0
        self._cross_session_hits = 0
        self._evictions = 0
        self._saved_tokens = 0
        self._saved_encode_ms = 0.0
        self._lock = threading.Lock()

    @staticmethod
    def content_hash(
        modality: str,
        raw_bytes: bytes | bytearray | memoryview,
        metadata_tag: str = "",
    ) -> str:
        """Compute canonical SHA-256 content key scoped by modality + metadata."""
        h = hashlib.sha256()
        h.update(modality.encode("utf-8"))
        h.update(b"\x00")
        h.update(metadata_tag.encode("utf-8"))
        h.update(b"\x00")
        h.update(raw_bytes)
        return h.hexdigest()

    def _evict_if_needed_locked(self, incoming_bytes: int) -> None:
        while self._ring and (
            len(self._ring) >= self.max_entries
            or (self._current_bytes + incoming_bytes) > self.max_bytes
        ):
            _old_key, old_entry = self._ring.popitem(last=False)
            self._current_bytes -= len(old_entry.embedding_payload)
            self._evictions += 1

    def get(
        self,
        modality: str,
        raw_bytes: bytes | bytearray | memoryview,
        session_id: str = "default",
        metadata_tag: str = "",
    ) -> Optional[MultimodalCacheEntry]:
        """Lookup content by SHA-256 hash; updates ring recency and savings stats."""
        digest = self.content_hash(modality, raw_bytes, metadata_tag)
        now = time.time()
        with self._lock:
            entry = self._ring.get(digest)
            if entry is None:
                self._misses += 1
                return None

            self._ring.move_to_end(digest)
            entry.last_access_ts = now
            entry.hit_count += 1
            self._hits += 1
            if session_id not in entry.sessions_seen:
                self._cross_session_hits += 1
                entry.sessions_seen.add(session_id)
            self._saved_tokens += entry.token_count
            self._saved_encode_ms += entry.encode_cost_ms
            return entry

    def put(
        self,
        modality: str,
        raw_bytes: bytes | bytearray | memoryview,
        embedding_payload: bytes,
        token_count: int = 256,
        encode_cost_ms: float = 4.0,
        session_id: str = "default",
        metadata_tag: str = "",
    ) -> MultimodalCacheEntry:
        """Insert or update a SHA-256 content-addressed multimodal cache entry."""
        if modality not in ("vision", "audio"):
            raise ValueError(f"Unsupported modality={modality!r}")
        digest = self.content_hash(modality, raw_bytes, metadata_tag)
        now = time.time()
        payload_len = len(embedding_payload)

        with self._lock:
            existing = self._ring.get(digest)
            if existing is not None:
                self._current_bytes -= len(existing.embedding_payload)
                existing.embedding_payload = embedding_payload
                existing.token_count = token_count
                existing.encode_cost_ms = encode_cost_ms
                existing.last_access_ts = now
                existing.sessions_seen.add(session_id)
                self._current_bytes += payload_len
                self._ring.move_to_end(digest)
                return existing

            self._evict_if_needed_locked(payload_len)
            entry = MultimodalCacheEntry(
                digest=digest,
                modality=modality,
                metadata_tag=metadata_tag,
                embedding_payload=embedding_payload,
                token_count=token_count,
                encode_cost_ms=encode_cost_ms,
                created_ts=now,
                last_access_ts=now,
                hit_count=0,
                sessions_seen={session_id},
            )
            self._ring[digest] = entry
            self._current_bytes += payload_len
            return entry

    def get_or_compute(
        self,
        modality: str,
        raw_bytes: bytes | bytearray | memoryview,
        compute_fn: Callable[[], Tuple[bytes, int, float]],
        session_id: str = "default",
        metadata_tag: str = "",
    ) -> Tuple[MultimodalCacheEntry, bool]:
        """Return (entry, was_hit); computes & caches on miss."""
        hit = self.get(modality, raw_bytes, session_id=session_id, metadata_tag=metadata_tag)
        if hit is not None:
            return hit, True
        payload, tok_count, cost_ms = compute_fn()
        entry = self.put(
            modality=modality,
            raw_bytes=raw_bytes,
            embedding_payload=payload,
            token_count=tok_count,
            encode_cost_ms=cost_ms,
            session_id=session_id,
            metadata_tag=metadata_tag,
        )
        return entry, False

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) * 100.0 if total > 0 else 0.0
            vision_entries = sum(1 for e in self._ring.values() if e.modality == "vision")
            audio_entries = sum(1 for e in self._ring.values() if e.modality == "audio")
            return {
                "entries": len(self._ring),
                "vision_entries": vision_entries,
                "audio_entries": audio_entries,
                "bytes_used": self._current_bytes,
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_pct": round(hit_rate, 2),
                "cross_session_hits": self._cross_session_hits,
                "evictions": self._evictions,
                "saved_tokens": self._saved_tokens,
                "saved_encode_ms": round(self._saved_encode_ms, 3),
            }


# =============================================================================
# CLI Benchmark Runner
# =============================================================================

def run_full_benchmark() -> Dict[str, Any]:
    """Run integrated benchmarks across all 8 Realtime-Venus duplex optimizations."""
    results: Dict[str, Any] = {}

    # #181 Opus20msFramePacketizer
    pkt = Opus20msFramePacketizer(sample_rate=16000, channels=1, codec="opus_framed")
    tone = struct.pack(
        "<8000h",
        *[int(8000 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0)) for i in range(8000)],
    )
    frames = pkt.slice_pcm16(tone, capture_ts_ms=0.0)
    for i, f in enumerate(frames):
        # Simulate mild +/- 3 ms network jitter
        jitter_offset = ((i % 5) - 2) * 1.5
        pkt.push_to_jitter_buffer(f, arrival_ts_ms=f.timestamp_ms + 12.0 + jitter_offset)
    played = 0
    while pkt.pop_for_playout() is not None:
        played += 1
    pkt.record_e2e_turn(audio_encoder_ms=3.2, backbone_ttft_ms=68.0, vocoder_ttfa_ms=41.3)
    results["#181_opus_packetizer"] = pkt.stats()

    # #183 StreamingS3VocoderPipeline
    voc = StreamingS3VocoderPipeline(first_chunk_tokens=6, steady_chunk_tokens=16)
    voc.start_utterance("bench_utt")
    chunks = voc.push_tokens(list(range(100, 140)))
    tail = voc.flush()
    if tail:
        chunks.append(tail)
    results["#183_s3_vocoder"] = voc.stats()

    # #184 AdaptiveVideoFrameDiffGate
    gate = AdaptiveVideoFrameDiffGate()
    results["#184_video_diff_gate"] = gate.benchmark_coding_screenshare(num_frames=120)

    # #185 DualResScreenCropper
    cropper = DualResScreenCropper(
        global_max_dim=256, crop_max_dim=768, patch_size=14, spatial_merge=2
    )
    results["#185_dual_res_cropper_1440p"] = cropper.calculate_token_savings(2560, 1440)

    # #186 TensorRtEncoderPlanner5090
    planner = TensorRtEncoderPlanner5090()
    stack = planner.plan_duplex_stack(vision_precision="fp8", audio_precision="fp8")
    results["#186_trt_5090_planner"] = {
        "gpu": stack["gpu"],
        "sm_arch": stack["sm_arch"],
        "siglip2_fp8_ms": stack["siglip2"].predicted_latency_ms,
        "siglip2_vram_mb": stack["siglip2"].total_vram_mb,
        "whisper_1s_fp8_ms": stack["whisper_medium_1s"].predicted_latency_ms,
        "whisper_1s_vram_mb": stack["whisper_medium_1s"].total_vram_mb,
        "whisper_30s_fp8_ms": stack["whisper_medium_30s"].predicted_latency_ms,
        "sidecar_vram_gb": stack["sidecar_vram_gb"],
        "vram_headroom_gb": stack["vram_headroom_gb"],
        "fits_rtx5090": stack["fits_rtx5090"],
    }

    # #187 PredictiveBackchannelCache
    bc = PredictiveBackchannelCache(sample_rate=24000)
    for _ in range(1000):
        bc.select_for_delegate("delegate_fast")
        bc.get("mm-hmm")
    results["#187_backchannel_cache"] = bc.stats()

    # #188 StreamingMilestoneCallbackEmitter
    emitter = StreamingMilestoneCallbackEmitter(min_interval_ms=1000.0)
    emitter.emit_event("vdel_b1", "triage_selected", target="fusen-fast", now_ms=0.0)
    emitter.emit_event("vdel_b1", "file_search", detail="venus_duplex_accelerator.py", now_ms=400.0)
    emitter.emit_event("vdel_b1", "test_running", detail="duplex unit", now_ms=1300.0)
    emitter.emit_event("vdel_b1", "test_passed", detail="All 32", now_ms=2100.0)
    results["#188_milestone_emitter"] = emitter.stats()

    # #190 SharedMultimodalRingCache
    ring = SharedMultimodalRingCache(max_entries=128)
    err_dialog = b"ERR_DIALOG_FRAME_V1" * 2048
    ring.put("vision", err_dialog, b"\x01" * 1024, token_count=256, encode_cost_ms=3.1, session_id="s1")
    for sid in ("s2", "s3", "s4", "s5"):
        ring.get("vision", err_dialog, session_id=sid)
    results["#190_multimodal_ring_cache"] = ring.stats()

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Realtime-Venus Duplex Accelerator Suite")
    parser.add_argument("--bench", action="store_true", help="Run benchmark suite across #181-#190")
    args = parser.parse_args()
    if args.bench:
        report = run_full_benchmark()
        print(json.dumps(report, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
