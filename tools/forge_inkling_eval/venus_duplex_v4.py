#!/usr/bin/env python3
"""
venus_duplex_v4.py - Wave 4 Pillar 8: Realtime-Venus multimodal & voice-to-code
duplex latency, items #371-#380 (pure stdlib, no mic / GPU / network needed).

Companion to `venus_multimodal_stack_p261_270.py` and `fusen_tier0_v4.py`. Every
class is deterministic and side-effect free unless handed a path; clocks are
injectable so tests never sleep.

  #371 ShmAudioMelRingBuffer           SPSC PCM ring + 20ms PCM->mel framing (<1.5ms/frame)
  #372 SpeculativePartialIntentPrewarmer  ASR partials -> repo lookup / fusen warm-up pre-EOU
  #373 StreamingTTSChunker             clause chunker, <60ms first byte, <30ms barge-in cancel
  #374 AV1DiffKeyframeSelector         tile-delta differential keyframes, >=80% token cut
  #375 DynamicVisionTilePruner         downsample static chrome, keep code/terminal full-res
  #376 VoiceDiffAndUndoController      1-sentence spoken diff + voice undo -> atomic undo
  #377 DuplexWaterfallTelemetry        VAD->ASR->LLM->Tool->TTS JSONL, <250ms p95 canary
  #378 EchoCancelVADJitterBuffer       <=10ms adaptive jitter buffer + echo-suppression gate
  #379 MultimodalSlidingKVWindow       expire vision tokens, pin text context
  #380 OfflineLocalVoiceFallback       deterministic local ASR + fusen-local + local TTS fallback

CLI:  python3 venus_duplex_v4.py --summary | --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import tempfile
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable, Iterable

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000      # 320
FRAME_BYTES = FRAME_SAMPLES * 2                     # s16le
N_MELS = 40

MEL_FRAME_BUDGET_MS = 1.5          # #371
PREWARM_LEAD_MS = 150.0            # #372 (informational lead target)
TTS_FIRST_BYTE_BUDGET_MS = 60.0    # #373
BARGE_IN_CANCEL_BUDGET_MS = 30.0   # #373
VISION_REDUCTION_TARGET = 0.80     # #374
DUPLEX_P95_SLA_MS = 250.0          # #377
JITTER_MAX_MS = 10.0               # #378

HOPS = ("vad", "asr", "llm", "tool", "tts")


def _percentile(values: Iterable[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for empty input."""
    data = sorted(values)
    if not data:
        return 0.0
    rank = max(1, math.ceil(pct / 100.0 * len(data)))
    return float(data[min(rank, len(data)) - 1])


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", (text or "").lower())).strip()


# ===========================================================================
# #371 - ShmAudioMelRingBuffer
# ===========================================================================

class ShmAudioMelRingBuffer:
    """#371: lock-free-style SPSC ring of fixed-size PCM frames plus a log-mel
    framing helper.

    Indices are monotonically increasing counters, each written by exactly one
    side (producer owns `_w`, consumer owns `_r`), so no lock is needed. The
    backing store is a preallocated `bytearray` (a drop-in for a POSIX shm
    mapping) so tests need no OS shared memory. Full ring -> overrun (new frame
    dropped, counted); empty ring -> underrun (counted).
    """

    def __init__(self, capacity_frames: int = 64, frame_bytes: int = FRAME_BYTES,
                 n_mels: int = N_MELS, sample_rate: int = SAMPLE_RATE,
                 budget_ms: float = MEL_FRAME_BUDGET_MS) -> None:
        if capacity_frames < 2:
            raise ValueError("capacity_frames must be >= 2")
        if frame_bytes <= 0 or frame_bytes % 2:
            raise ValueError("frame_bytes must be a positive even number")
        self.capacity = int(capacity_frames)
        self.frame_bytes = int(frame_bytes)
        self.n_mels = int(n_mels)
        self.sample_rate = int(sample_rate)
        self.budget_ms = float(budget_ms)
        self._buf = bytearray(self.capacity * self.frame_bytes)
        self._w = 0
        self._r = 0
        self.overruns = 0
        self.underruns = 0
        self.frames_written = 0
        self.frames_read = 0
        self.mel_ms: list[float] = []
        self._tail = b""

    def __len__(self) -> int:
        return self._w - self._r

    @property
    def free_frames(self) -> int:
        return self.capacity - len(self)

    def write_frame(self, frame: bytes) -> bool:
        if len(frame) != self.frame_bytes:
            raise ValueError(f"frame must be {self.frame_bytes} bytes, got {len(frame)}")
        if self._w - self._r >= self.capacity:
            self.overruns += 1
            return False
        off = (self._w % self.capacity) * self.frame_bytes
        self._buf[off:off + self.frame_bytes] = frame
        self._w += 1                                   # publish last
        self.frames_written += 1
        return True

    def write_pcm(self, pcm: bytes) -> int:
        """Frame arbitrary-length PCM (carrying a partial tail); returns frames accepted."""
        data = self._tail + pcm
        n = 0
        end = len(data) - len(data) % self.frame_bytes
        for i in range(0, end, self.frame_bytes):
            if self.write_frame(data[i:i + self.frame_bytes]):
                n += 1
        self._tail = data[end:]
        return n

    def read_frame(self) -> bytes | None:
        if self._r >= self._w:
            self.underruns += 1
            return None
        off = (self._r % self.capacity) * self.frame_bytes
        out = bytes(self._buf[off:off + self.frame_bytes])
        self._r += 1
        self.frames_read += 1
        return out

    def pcm_to_mel(self, frame: bytes) -> list[float]:
        """One PCM frame -> `n_mels` log-band energies (cheap band-split, O(samples))."""
        t0 = time.perf_counter()
        n = len(frame) // 2
        samples = struct.unpack(f"<{n}h", frame[:n * 2])
        mels: list[float] = []
        for b in range(self.n_mels):
            lo, hi = b * n // self.n_mels, max(b * n // self.n_mels + 1, (b + 1) * n // self.n_mels)
            seg = samples[lo:hi]
            e = sum(s * s for s in seg) / (len(seg) * 32768.0 * 32768.0)
            mels.append(math.log(e + 1e-10))
        self.mel_ms.append((time.perf_counter() - t0) * 1000.0)
        return mels

    def read_mel(self) -> list[float] | None:
        f = self.read_frame()
        return None if f is None else self.pcm_to_mel(f)

    def stats(self) -> dict[str, Any]:
        p95 = _percentile(self.mel_ms, 95)
        return {"depth": len(self), "capacity": self.capacity, "overruns": self.overruns,
                "underruns": self.underruns, "frames_written": self.frames_written,
                "frames_read": self.frames_read, "mel_p95_ms": round(p95, 5),
                "meets_budget": (not self.mel_ms) or p95 < self.budget_ms,
                "frame_ms": FRAME_MS}


# ===========================================================================
# #372 - SpeculativePartialIntentPrewarmer
# ===========================================================================

class SpeculativePartialIntentPrewarmer:
    """#372: classify streaming ASR partials and fire warm-up hooks before EOU.

    `on_partial(text)` returns the speculative intent; the first time an intent
    reaches `min_conf` the matching hooks (`repo_lookup`, `fusen_warm`) fire once
    per utterance. `on_final` reports whether the speculation was a hit.
    """

    INTENTS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
        # (intent, keywords, needs_repo_lookup)
        ("run_tests", ("run tests", "run the tests", "test suite", "pytest", "cargo test"), False),
        ("edit_code", ("fix", "refactor", "rename", "edit", "change", "implement", "add a"), True),
        ("explain", ("explain", "what does", "why does", "how does"), True),
        ("git", ("git ", "commit", "push", "branch", "rebase"), False),
        ("undo", ("undo", "revert", "roll back", "take that back"), False),
    )

    def __init__(self, repo_lookup: Callable[[str], Any] | None = None,
                 fusen_warm: Callable[[str], Any] | None = None, min_conf: float = 0.6,
                 min_words: int = 2) -> None:
        self.repo_lookup = repo_lookup
        self.fusen_warm = fusen_warm
        self.min_conf = float(min_conf)
        self.min_words = int(min_words)
        self.reset()
        self.utterances = 0
        self.hits = 0
        self.misses = 0
        self.warm_calls = 0
        self.lookup_calls = 0

    def reset(self) -> None:
        self._fired: str | None = None
        self._first_partial_ts: float | None = None
        self._fire_ts: float | None = None

    def classify(self, partial: str) -> tuple[str | None, float]:
        text = _norm(partial)
        if len(text.split()) < self.min_words:
            return None, 0.0
        best: tuple[str | None, float] = (None, 0.0)
        for intent, kws, _ in self.INTENTS:
            hits = sum(1 for k in kws if re.search(r"\b" + re.escape(k.strip()) + r"\b", text))
            if hits:
                conf = min(1.0, 0.6 + 0.2 * (hits - 1) + 0.05 * min(len(text.split()), 6))
                if conf > best[1]:
                    best = (intent, conf)
        return best

    def on_partial(self, partial: str, ts_ms: float = 0.0) -> dict[str, Any]:
        if self._first_partial_ts is None:
            self._first_partial_ts = ts_ms
        intent, conf = self.classify(partial)
        fired_now = False
        if intent and conf >= self.min_conf and self._fired is None:
            self._fired = intent
            self._fire_ts = ts_ms
            fired_now = True
            needs_repo = next(r for i, _, r in self.INTENTS if i == intent)
            if needs_repo and self.repo_lookup:
                self.lookup_calls += 1
                self.repo_lookup(partial)
            if self.fusen_warm:
                self.warm_calls += 1
                self.fusen_warm(intent)
        return {"intent": intent, "confidence": round(conf, 3), "fired": fired_now,
                "armed": self._fired}

    def on_final(self, final_text: str, ts_ms: float | None = None) -> dict[str, Any]:
        intent, _ = self.classify(final_text)
        self.utterances += 1
        spec = self._fired
        hit = spec is not None and spec == intent
        if spec is not None:
            self.hits += hit
            self.misses += (not hit)
        lead = (ts_ms - self._fire_ts) if (ts_ms is not None and self._fire_ts is not None) else None
        self.reset()
        return {"speculated": spec, "final_intent": intent, "hit": hit, "lead_ms": lead}

    def stats(self) -> dict[str, Any]:
        spec = self.hits + self.misses
        return {"utterances": self.utterances, "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / spec, 4) if spec else 0.0,
                "warm_calls": self.warm_calls, "lookup_calls": self.lookup_calls,
                "lead_target_ms": PREWARM_LEAD_MS}


# ===========================================================================
# #373 - StreamingTTSChunker
# ===========================================================================

class StreamingTTSChunker:
    """#373: split streaming LLM text on clause/punctuation boundaries so TTS can
    start on the first clause; supports instant barge-in cancellation.

    `feed(text)` returns newly released chunks. The first chunk is released
    early (at a comma / `first_min_chars`) to hit the first-audio-byte budget.
    `cancel()` drops all buffered text and flips a handle that `feed` honours.
    """

    _STRONG = ".!?;:\n"
    _WEAK = ","

    def __init__(self, first_min_chars: int = 12, min_chars: int = 24, max_chars: int = 120,
                 clock: Callable[[], float] | None = None,
                 synth_first_byte_ms: Callable[[str], float] | None = None) -> None:
        self.first_min_chars = int(first_min_chars)
        self.min_chars = int(min_chars)
        self.max_chars = int(max_chars)
        self._clock = clock or time.perf_counter
        self._synth = synth_first_byte_ms
        self.new_turn()
        self.cancel_ms: list[float] = []
        self.first_byte_ms: list[float] = []

    def new_turn(self) -> None:
        self._buf = ""
        self._emitted = 0
        self._cancelled = False
        self._t_start: float | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def _next_cut(self, final: bool) -> int:
        buf = self._buf
        need = self.first_min_chars if self._emitted == 0 else self.min_chars
        for i, ch in enumerate(buf):
            end = i + 1
            if ch in self._STRONG and end >= min(need, 4) and (end == len(buf) or buf[end].isspace()):
                return end
            if ch in self._WEAK and end >= need and (end == len(buf) or buf[end].isspace()):
                return end
        if len(buf) >= self.max_chars:
            sp = buf.rfind(" ", 0, self.max_chars)
            return sp + 1 if sp > 0 else self.max_chars
        return len(buf) if final and buf else 0

    def feed(self, text: str, final: bool = False) -> list[str]:
        if self._cancelled:
            return []
        if self._t_start is None:
            self._t_start = self._clock()
        self._buf += text
        out: list[str] = []
        while True:
            cut = self._next_cut(final)
            if cut <= 0:
                break
            chunk, self._buf = self._buf[:cut].strip(), self._buf[cut:].lstrip()
            if not chunk:
                continue
            if self._emitted == 0:
                ms = (self._clock() - self._t_start) * 1000.0
                if self._synth:
                    ms += float(self._synth(chunk))
                self.first_byte_ms.append(ms)
            self._emitted += 1
            out.append(chunk)
        return out

    def flush(self) -> list[str]:
        return self.feed("", final=True)

    def cancel(self) -> dict[str, Any]:
        """Barge-in: drop pending text immediately; returns cancel latency."""
        t0 = self._clock()
        dropped = len(self._buf)
        self._buf = ""
        self._cancelled = True
        ms = (self._clock() - t0) * 1000.0
        self.cancel_ms.append(ms)
        return {"cancelled": True, "dropped_chars": dropped, "cancel_ms": ms,
                "within_budget": ms < BARGE_IN_CANCEL_BUDGET_MS}

    def stats(self) -> dict[str, Any]:
        fb = _percentile(self.first_byte_ms, 95)
        cn = _percentile(self.cancel_ms, 95)
        return {"turns_with_audio": len(self.first_byte_ms), "first_byte_p95_ms": round(fb, 4),
                "first_byte_ok": fb < TTS_FIRST_BYTE_BUDGET_MS,
                "cancels": len(self.cancel_ms), "cancel_p95_ms": round(cn, 4),
                "cancel_ok": cn < BARGE_IN_CANCEL_BUDGET_MS}


# ===========================================================================
# #374 - AV1DiffKeyframeSelector
# ===========================================================================

TOKENS_PER_TILE = 64               # vision tokens for one full-res tile


def _tile_changed(a: Any, b: Any, threshold: float) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) > threshold
    return a != b


class AV1DiffKeyframeSelector:
    """#374: tile-level frame-delta detector.

    A frame is a mapping `(row, col) -> signature` (mean luma, or any hashable
    digest) over a `rows x cols` tile grid. The first frame (and every
    `gop` frames, or on a scene cut where > `scene_cut_ratio` of tiles change)
    is a full keyframe; other frames emit a differential keyframe holding only
    the changed tiles. Unchanged frames emit nothing (0 tokens).
    """

    def __init__(self, rows: int = 8, cols: int = 8, threshold: float = 4.0,
                 gop: int = 120, scene_cut_ratio: float = 0.6,
                 tokens_per_tile: int = TOKENS_PER_TILE) -> None:
        self.rows, self.cols = int(rows), int(cols)
        self.threshold = float(threshold)
        self.gop = int(gop)
        self.scene_cut_ratio = float(scene_cut_ratio)
        self.tokens_per_tile = int(tokens_per_tile)
        self._prev: dict[tuple[int, int], Any] | None = None
        self._since_key = 0
        self.frames = 0
        self.baseline_tokens = 0
        self.emitted_tokens = 0
        self.full_keyframes = 0
        self.diff_keyframes = 0
        self.skipped = 0

    @property
    def total_tiles(self) -> int:
        return self.rows * self.cols

    def changed_tiles(self, frame: dict[tuple[int, int], Any]) -> list[tuple[int, int]]:
        if self._prev is None:
            return sorted(frame)
        return sorted(k for k, v in frame.items()
                      if k not in self._prev or _tile_changed(self._prev[k], v, self.threshold))

    def push(self, frame: dict[tuple[int, int], Any]) -> dict[str, Any]:
        for (r, c) in frame:
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"tile {(r, c)} outside {self.rows}x{self.cols} grid")
        self.frames += 1
        self.baseline_tokens += self.total_tiles * self.tokens_per_tile
        changed = self.changed_tiles(frame)
        ratio = len(changed) / self.total_tiles
        full = (self._prev is None or self._since_key >= self.gop
                or ratio > self.scene_cut_ratio)
        if full:
            kind, tiles = "full", sorted(frame)
            self.full_keyframes += 1
            self._since_key = 0
        elif changed:
            kind, tiles = "diff", changed
            self.diff_keyframes += 1
            self._since_key += 1
        else:
            kind, tiles = "skip", []
            self.skipped += 1
            self._since_key += 1
        merged = dict(self._prev or {})
        merged.update(frame)
        self._prev = merged
        tokens = len(tiles) * self.tokens_per_tile
        self.emitted_tokens += tokens
        return {"kind": kind, "tiles": tiles, "tokens": tokens, "changed_ratio": round(ratio, 4)}

    def reduction(self) -> float:
        if not self.baseline_tokens:
            return 0.0
        return 1.0 - self.emitted_tokens / self.baseline_tokens

    def stats(self) -> dict[str, Any]:
        red = self.reduction()
        return {"frames": self.frames, "full_keyframes": self.full_keyframes,
                "diff_keyframes": self.diff_keyframes, "skipped": self.skipped,
                "baseline_tokens": self.baseline_tokens, "emitted_tokens": self.emitted_tokens,
                "token_reduction": round(red, 4),
                "meets_target": red >= VISION_REDUCTION_TARGET}


# ===========================================================================
# #375 - DynamicVisionTilePruner
# ===========================================================================

class DynamicVisionTilePruner:
    """#375: downsample static chrome/sidebar tiles, keep active code/terminal
    tiles at full resolution.

    `plan(roles, changed)` takes a role per tile (`code`, `terminal`, `editor`,
    `sidebar`, `chrome`, `statusbar`, ...) and the set of recently-changed
    tiles. A tile stays full-res if its role is in `keep_roles`, or it changed
    within the last `static_after` frames; otherwise it is downsampled by
    `factor` per axis (tokens / factor^2, floor `min_tokens`).
    """

    KEEP_ROLES = frozenset({"code", "terminal", "editor", "diagnostics", "error"})

    def __init__(self, factor: int = 2, static_after: int = 3,
                 tokens_per_tile: int = TOKENS_PER_TILE, min_tokens: int = 4,
                 keep_roles: Iterable[str] | None = None, prefill_ms_per_token: float = 0.05,
                 attn_quadratic: float = 0.0) -> None:
        if factor < 1:
            raise ValueError("factor must be >= 1")
        self.factor = int(factor)
        self.static_after = int(static_after)
        self.tokens_per_tile = int(tokens_per_tile)
        self.min_tokens = int(min_tokens)
        self.keep_roles = frozenset(keep_roles) if keep_roles is not None else self.KEEP_ROLES
        self.prefill_ms_per_token = float(prefill_ms_per_token)
        self.attn_quadratic = float(attn_quadratic)
        self._idle: dict[tuple[int, int], int] = {}
        self.frames = 0
        self.baseline_tokens = 0
        self.pruned_tokens = 0
        self.baseline_ms = 0.0
        self.pruned_ms = 0.0

    def _prefill_ms(self, tokens: int) -> float:
        return tokens * self.prefill_ms_per_token + self.attn_quadratic * tokens * tokens

    def plan(self, roles: dict[tuple[int, int], str],
             changed: Iterable[tuple[int, int]] = ()) -> dict[str, Any]:
        changed_set = set(changed)
        down_tokens = max(self.min_tokens, self.tokens_per_tile // (self.factor ** 2))
        full: list[tuple[int, int]] = []
        down: list[tuple[int, int]] = []
        for tile, role in sorted(roles.items()):
            self._idle[tile] = 0 if tile in changed_set else self._idle.get(tile, self.static_after) + 1
            active = role in self.keep_roles or self._idle[tile] < self.static_after
            (full if active else down).append(tile)
        base = len(roles) * self.tokens_per_tile
        kept = len(full) * self.tokens_per_tile + len(down) * down_tokens
        self.frames += 1
        self.baseline_tokens += base
        self.pruned_tokens += kept
        b_ms, p_ms = self._prefill_ms(base), self._prefill_ms(kept)
        self.baseline_ms += b_ms
        self.pruned_ms += p_ms
        return {"full": full, "downsampled": down, "baseline_tokens": base, "tokens": kept,
                "speedup": round(b_ms / p_ms, 4) if p_ms else 1.0}

    def prefill_speedup(self) -> float:
        return self.baseline_ms / self.pruned_ms if self.pruned_ms else 1.0

    def stats(self) -> dict[str, Any]:
        return {"frames": self.frames, "baseline_tokens": self.baseline_tokens,
                "pruned_tokens": self.pruned_tokens,
                "token_reduction": round(1 - self.pruned_tokens / self.baseline_tokens, 4)
                if self.baseline_tokens else 0.0,
                "prefill_speedup": round(self.prefill_speedup(), 4)}


# ===========================================================================
# #376 - VoiceDiffAndUndoController
# ===========================================================================

class TurnDiffSummary:
    """Minimal TurnDiffSummary-like record: files are dicts with
    `path`, `status` (modified|added|deleted|renamed), `added`, `removed`."""

    def __init__(self, turn_id: str, files: Iterable[dict[str, Any]] = (),
                 tests_passed: int | None = None, tests_failed: int = 0) -> None:
        self.turn_id = turn_id
        self.files = [dict(f) for f in files]
        self.tests_passed = tests_passed
        self.tests_failed = int(tests_failed)

    @classmethod
    def coerce(cls, obj: Any) -> "TurnDiffSummary":
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls(str(obj.get("turn_id", "")), obj.get("files", ()),
                       obj.get("tests_passed"), obj.get("tests_failed", 0))
        return cls(str(getattr(obj, "turn_id", "")), getattr(obj, "files", ()),
                   getattr(obj, "tests_passed", None), getattr(obj, "tests_failed", 0))


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1}
_SMALL = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
          7: "seven", 8: "eight", 9: "nine", 10: "ten"}


class VoiceDiffAndUndoController:
    """#376: spoken one-sentence diff summaries + voice undo -> atomic undo.

    `summarize` always returns exactly one sentence free of paths and symbols.
    `record_turn` pushes the turn on the undo stack; `handle_utterance` maps
    phrases like "undo that", "undo the last two changes" to a single atomic
    `undo_fn(turn_ids)` call (newest first). If `undo_fn` raises or returns
    False, nothing is popped. "undo everything" needs `confirm=True`.
    """

    _UNDO_RE = re.compile(
        r"^(?:please |hey fusen )?(?:undo|revert|roll back|take back|scrap)\b(?P<rest>.*)$")
    _NEVERMIND = {"never mind", "nevermind", "take that back", "scratch that", "that was wrong"}

    def __init__(self, undo_fn: Callable[[list[str]], Any] | None = None,
                 max_files_spoken: int = 2) -> None:
        self.undo_fn = undo_fn
        self.max_files_spoken = int(max_files_spoken)
        self._stack: list[TurnDiffSummary] = []
        self.undone: list[str] = []

    @staticmethod
    def _ident(path: str) -> str:
        base = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", base)
        return re.sub(r"[\s_\-.]+", " ", s).strip().lower() or "a file"

    @staticmethod
    def _n(n: int) -> str:
        return _SMALL.get(n, str(n))

    def summarize(self, summary: Any) -> str:
        s = TurnDiffSummary.coerce(summary)
        if not s.files:
            return "No files changed."
        parts = []
        for f in s.files[: self.max_files_spoken]:
            name, status = self._ident(str(f.get("path", ""))), f.get("status", "modified")
            lines = int(f.get("added", 0)) + int(f.get("removed", 0))
            if status == "added":
                parts.append(f"added {name}")
            elif status == "deleted":
                parts.append(f"deleted {name}")
            elif status == "renamed":
                parts.append(f"renamed {name}")
            else:
                parts.append(f"changed {self._n(lines)} line{'s' if lines != 1 else ''} in {name}")
        rest = len(s.files) - self.max_files_spoken
        if rest > 0:
            parts.append(f"{self._n(rest)} more file{'s' if rest != 1 else ''}")
        text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        if s.tests_passed is not None:
            text += (f", {s.tests_passed} tests pass" if not s.tests_failed
                     else f", {s.tests_failed} tests fail")
        return text[0].upper() + text[1:] + "."

    def record_turn(self, summary: Any) -> str:
        s = TurnDiffSummary.coerce(summary)
        self._stack.append(s)
        return self.summarize(s)

    @property
    def depth(self) -> int:
        return len(self._stack)

    def parse_undo(self, utterance: str) -> dict[str, Any] | None:
        text = _norm(utterance)
        if text in self._NEVERMIND:
            return {"action": "undo", "count": 1}
        m = self._UNDO_RE.match(text)
        if not m:
            return None
        rest = m.group("rest").strip()
        if re.search(r"\b(everything|all)\b", rest):
            return {"action": "undo_all", "count": None}
        num = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", rest)
        if num:
            tok = num.group(1)
            return {"action": "undo", "count": int(tok) if tok.isdigit() else _NUM_WORDS[tok]}
        if re.fullmatch(r"(?:that|it|this|the last (?:change|turn|edit)|last (?:change|turn|edit)|)", rest):
            return {"action": "undo", "count": 1}
        return None

    def handle_utterance(self, utterance: str, confirm: bool = False) -> dict[str, Any]:
        cmd = self.parse_undo(utterance)
        if cmd is None:
            return {"handled": False}
        if not self._stack:
            return {"handled": True, "ok": False, "reason": "nothing_to_undo", "spoken": "Nothing to undo."}
        count = len(self._stack) if cmd["action"] == "undo_all" else cmd["count"]
        if cmd["action"] == "undo_all" and not confirm and len(self._stack) > 1:
            return {"handled": True, "ok": False, "reason": "needs_confirmation",
                    "spoken": f"That would undo {self._n(len(self._stack))} changes. Say confirm."}
        count = min(count, len(self._stack))
        victims = list(reversed(self._stack[-count:]))
        ids = [v.turn_id for v in victims]
        try:
            res = self.undo_fn(ids) if self.undo_fn else True
        except Exception as exc:  # atomic: leave the stack untouched
            return {"handled": True, "ok": False, "reason": f"undo_failed: {exc}",
                    "spoken": "Undo failed, nothing changed."}
        if res is False:
            return {"handled": True, "ok": False, "reason": "undo_rejected",
                    "spoken": "Undo failed, nothing changed."}
        del self._stack[-count:]
        self.undone.extend(ids)
        return {"handled": True, "ok": True, "undone": ids,
                "spoken": f"Undid {self._n(count)} change{'s' if count != 1 else ''}."}


# ===========================================================================
# #377 - DuplexWaterfallTelemetry
# ===========================================================================

class DuplexWaterfallTelemetry:
    """#377: per-turn VAD -> ASR -> LLM -> Tool -> TTS latency waterfall, JSONL
    persisted, with a p95 SLA canary (`DUPLEX_P95_SLA_MS`)."""

    def __init__(self, path: str | Path | None = None, sla_ms: float = DUPLEX_P95_SLA_MS,
                 min_samples: int = 5, clock: Callable[[], float] | None = None) -> None:
        self.path = Path(path) if path else None
        self.sla_ms = float(sla_ms)
        self.min_samples = int(min_samples)
        self._clock = clock or time.time
        self.rows: list[dict[str, Any]] = []

    def record(self, turn_id: str, hops_ms: dict[str, float]) -> dict[str, Any]:
        unknown = sorted(set(hops_ms) - set(HOPS))
        if unknown:
            raise ValueError(f"unknown hops: {unknown}")
        hops = {h: round(max(0.0, float(hops_ms.get(h, 0.0))), 3) for h in HOPS}
        total = round(sum(hops.values()), 3)
        slowest = max(HOPS, key=lambda h: hops[h])
        row = {"ts": self._clock(), "turn_id": turn_id, "hops_ms": hops, "total_ms": total,
               "slowest_hop": slowest, "over_sla": total > self.sla_ms}
        self.rows.append(row)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")   # keep waterfall hop order
        return row

    @staticmethod
    def load(path: str | Path) -> list[dict[str, Any]]:
        out = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def canary(self) -> dict[str, Any]:
        totals = [r["total_ms"] for r in self.rows]
        p95 = _percentile(totals, 95)
        if len(totals) < self.min_samples:
            status = "insufficient_samples"
        else:
            status = "ok" if p95 < self.sla_ms else "breach"
        per_hop = {h: round(_percentile([r["hops_ms"][h] for r in self.rows], 95), 3) for h in HOPS}
        worst = max(HOPS, key=lambda h: per_hop[h]) if self.rows else None
        return {"status": status, "samples": len(totals), "p50_ms": round(_percentile(totals, 50), 3),
                "p95_ms": round(p95, 3), "sla_ms": self.sla_ms, "per_hop_p95_ms": per_hop,
                "bottleneck_hop": worst}


# ===========================================================================
# #378 - EchoCancelVADJitterBuffer
# ===========================================================================

def _pcm(frame: bytes) -> tuple[int, ...]:
    n = len(frame) // 2
    return struct.unpack(f"<{n}h", frame[:n * 2])


def _energy(samples: Iterable[int]) -> float:
    seq = list(samples)
    return sum(x * x for x in seq) / (len(seq) * 32768.0 * 32768.0) if seq else 0.0


def _ncorr(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    num = sum(a[i] * b[i] for i in range(n))
    den = math.sqrt(sum(a[i] * a[i] for i in range(n)) * sum(b[i] * b[i] for i in range(n)))
    return abs(num) / den if den else 0.0


class EchoCancelVADJitterBuffer:
    """#378: adaptive jitter buffer (hold <= `JITTER_MAX_MS`) + acoustic echo
    suppression gate so speakerphone playback never triggers self-barge-in.

    Jitter: `push(seq, frame, arrival_ms)` / `pop(now_ms)` reorder frames by
    sequence; the hold time adapts to 2x the EWMA of inter-arrival jitter,
    clamped to [0, max_hold_ms]. A gap is declared lost once the next frame has
    waited out the hold time.

    Echo: `play(frame, ts_ms)` registers far-end (TTS) frames; `vad(mic, ts_ms)`
    returns speech only if the mic frame is loud enough AND not an echo of a
    recent playback frame (normalized correlation >= `echo_corr`, within
    `echo_tail_ms`). Genuine double-talk (uncorrelated) passes.
    """

    def __init__(self, max_hold_ms: float = JITTER_MAX_MS, frame_ms: float = FRAME_MS,
                 vad_energy: float = 1e-4, echo_corr: float = 0.6,
                 echo_tail_ms: float = 400.0, ref_frames: int = 24) -> None:
        self.max_hold_ms = min(float(max_hold_ms), JITTER_MAX_MS)
        self.frame_ms = float(frame_ms)
        self.vad_energy = float(vad_energy)
        self.echo_corr = float(echo_corr)
        self.echo_tail_ms = float(echo_tail_ms)
        self._pending: dict[int, tuple[float, bytes]] = {}
        self._next_seq: int | None = None
        self._last_arrival: float | None = None
        self._jitter = 0.0
        self.hold_ms = 0.0
        self.lost = 0
        self.late = 0
        self.released = 0
        self._ref: deque[tuple[float, tuple[int, ...]]] = deque(maxlen=int(ref_frames))
        self.echo_suppressed = 0
        self.speech_frames = 0
        self.false_barge_ins = 0

    # -- jitter buffer ------------------------------------------------------ #

    def push(self, seq: int, frame: bytes, arrival_ms: float) -> None:
        if self._next_seq is None:
            self._next_seq = seq
        if seq < self._next_seq:
            self.late += 1
            return
        if self._last_arrival is not None:
            dev = abs((arrival_ms - self._last_arrival) - self.frame_ms)
            self._jitter += (dev - self._jitter) / 8.0
            self.hold_ms = min(self.max_hold_ms, 2.0 * self._jitter)
        self._last_arrival = arrival_ms
        self._pending[seq] = (arrival_ms, frame)

    def pop(self, now_ms: float) -> dict[str, Any] | None:
        """Next in-order frame ({'seq','frame','lost'}) or None if not yet due."""
        if self._next_seq is None or not self._pending:
            return None
        seq = self._next_seq
        if seq in self._pending:
            arr, frame = self._pending[seq]
            if now_ms - arr < self.hold_ms:
                return None
            del self._pending[seq]
            self._next_seq += 1
            self.released += 1
            return {"seq": seq, "frame": frame, "lost": False}
        nxt = min(self._pending)
        if now_ms - self._pending[nxt][0] >= self.hold_ms:
            self.lost += 1
            self._next_seq += 1
            return {"seq": seq, "frame": None, "lost": True}
        return None

    @property
    def depth(self) -> int:
        return len(self._pending)

    # -- echo suppression --------------------------------------------------- #

    def play(self, frame: bytes, ts_ms: float) -> None:
        self._ref.append((float(ts_ms), _pcm(frame)))

    def is_echo(self, mic: bytes, ts_ms: float) -> bool:
        m = _pcm(mic)
        for t, ref in reversed(self._ref):
            if 0.0 <= ts_ms - t <= self.echo_tail_ms and _ncorr(m, ref) >= self.echo_corr:
                return True
        return False

    def vad(self, mic: bytes, ts_ms: float, tts_playing: bool = True) -> dict[str, Any]:
        loud = _energy(_pcm(mic)) >= self.vad_energy
        echo = bool(loud and tts_playing and self.is_echo(mic, ts_ms))
        speech = loud and not echo
        if echo:
            self.echo_suppressed += 1
        if speech:
            self.speech_frames += 1
        return {"speech": speech, "echo": echo, "loud": loud,
                "barge_in": speech and tts_playing}

    def stats(self) -> dict[str, Any]:
        return {"hold_ms": round(self.hold_ms, 3), "max_hold_ms": self.max_hold_ms,
                "hold_ok": self.hold_ms <= JITTER_MAX_MS, "released": self.released,
                "lost": self.lost, "late": self.late, "depth": self.depth,
                "echo_suppressed": self.echo_suppressed, "speech_frames": self.speech_frames}


# ===========================================================================
# #379 - MultimodalSlidingKVWindow
# ===========================================================================

class MultimodalSlidingKVWindow:
    """#379: KV token budget where vision frames expire and text stays pinned.

    Entries: `add_text(tokens, pinned=True)` and `add_vision(frame_id, tokens,
    ts_ms)`. On every add, vision frames older than `vision_ttl_ms` are evicted;
    if the budget is still exceeded, the oldest vision frames go next, then
    unpinned text (oldest first). Pinned text is never evicted; if it alone
    exceeds the budget, `over_budget` is reported rather than dropping it.
    """

    def __init__(self, budget_tokens: int = 32_768, vision_ttl_ms: float = 5_000.0,
                 clock: Callable[[], float] | None = None) -> None:
        self.budget = int(budget_tokens)
        self.vision_ttl_ms = float(vision_ttl_ms)
        self._clock = clock or (lambda: time.monotonic() * 1000.0)
        self._entries: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._next_id = 0
        self.evicted_vision_tokens = 0
        self.evicted_vision_frames = 0
        self.evicted_text_tokens = 0

    def _add(self, kind: str, tokens: int, ts: float, pinned: bool, label: str) -> int:
        if tokens < 0:
            raise ValueError("tokens must be >= 0")
        eid = self._next_id
        self._next_id += 1
        self._entries[eid] = {"id": eid, "kind": kind, "tokens": int(tokens), "ts": ts,
                              "pinned": pinned, "label": label}
        return eid

    def add_text(self, tokens: int, pinned: bool = True, label: str = "") -> list[str]:
        self._add("text", tokens, self._clock(), pinned, label)
        return self.enforce()

    def add_vision(self, frame_id: str, tokens: int, ts_ms: float | None = None) -> list[str]:
        self._add("vision", tokens, self._clock() if ts_ms is None else float(ts_ms), False, frame_id)
        return self.enforce(now_ms=ts_ms)

    def _evict(self, eid: int) -> str:
        e = self._entries.pop(eid)
        if e["kind"] == "vision":
            self.evicted_vision_tokens += e["tokens"]
            self.evicted_vision_frames += 1
        else:
            self.evicted_text_tokens += e["tokens"]
        return e["label"] or f"{e['kind']}#{e['id']}"

    def used(self, kind: str | None = None) -> int:
        return sum(e["tokens"] for e in self._entries.values() if kind in (None, e["kind"]))

    def enforce(self, now_ms: float | None = None) -> list[str]:
        now = self._clock() if now_ms is None else now_ms
        out = [self._evict(i) for i, e in list(self._entries.items())
               if e["kind"] == "vision" and now - e["ts"] > self.vision_ttl_ms]
        for kind_pred in (lambda e: e["kind"] == "vision",
                          lambda e: e["kind"] == "text" and not e["pinned"]):
            for i, e in list(self._entries.items()):
                if self.used() <= self.budget:
                    break
                if kind_pred(e):
                    out.append(self._evict(i))
        return out

    def frames(self) -> list[str]:
        return [e["label"] for e in self._entries.values() if e["kind"] == "vision"]

    def stats(self) -> dict[str, Any]:
        pinned = sum(e["tokens"] for e in self._entries.values() if e["kind"] == "text" and e["pinned"])
        return {"budget": self.budget, "used": self.used(), "text_tokens": self.used("text"),
                "pinned_text_tokens": pinned, "vision_tokens": self.used("vision"),
                "vision_frames": len(self.frames()), "over_budget": self.used() > self.budget,
                "evicted_vision_frames": self.evicted_vision_frames,
                "evicted_vision_tokens": self.evicted_vision_tokens,
                "evicted_text_tokens": self.evicted_text_tokens}


# ===========================================================================
# #380 - OfflineLocalVoiceFallback
# ===========================================================================

def _local_asr(audio: Any) -> str:
    return audio.decode("utf-8", "ignore") if isinstance(audio, (bytes, bytearray)) else str(audio)


def _local_llm(text: str) -> str:
    return f"local: {_norm(text)}"


def _local_tts(text: str) -> bytes:
    return text.encode("utf-8")


class OfflineLocalVoiceFallback:
    """#380: deterministic controller that routes the whole voice loop to 100%
    local components (local ASR + `fusen-local` + local TTS) when the network is
    down or the spend budget is capped.

    Going local is immediate; returning online needs `recover_after`
    consecutive healthy probes and (if capped) a budget reset, so it never
    flaps. In local mode the remote callables are never invoked.
    """

    LOCAL_STACK = {"asr": "local-asr", "llm": "fusen-local", "tts": "local-tts"}
    REMOTE_STACK = {"asr": "remote-asr", "llm": "remote-llm", "tts": "remote-tts"}

    def __init__(self, probe: Callable[[], bool] | None = None, budget_cap_usd: float = 5.0,
                 recover_after: int = 3, remote: dict[str, Callable[[Any], Any]] | None = None,
                 local: dict[str, Callable[[Any], Any]] | None = None) -> None:
        self.probe = probe or (lambda: True)
        self.budget_cap = float(budget_cap_usd)
        self.recover_after = int(recover_after)
        self.remote = remote or {}
        self.local = {"asr": _local_asr, "llm": _local_llm, "tts": _local_tts, **(local or {})}
        self.spent = 0.0
        self.mode = "online"
        self.reason = "ok"
        self._healthy = 0
        self.switches = 0
        self.turns = {"online": 0, "local": 0}
        self.remote_calls = 0

    def add_spend(self, usd: float) -> None:
        self.spent += max(0.0, float(usd))

    def reset_budget(self) -> None:
        self.spent = 0.0

    @property
    def budget_capped(self) -> bool:
        return self.spent >= self.budget_cap

    def evaluate(self) -> dict[str, Any]:
        try:
            up = bool(self.probe())
        except Exception:
            up = False
        capped = self.budget_capped
        prev = self.mode
        if not up or capped:
            self._healthy = 0
            self.mode, self.reason = "local", ("offline" if not up else "budget_capped")
        elif self.mode == "local":
            self._healthy += 1
            if self._healthy >= self.recover_after:
                self.mode, self.reason, self._healthy = "online", "recovered", 0
        else:
            self.reason = "ok"
        if self.mode != prev:
            self.switches += 1
        return {"mode": self.mode, "reason": self.reason,
                "stack": dict(self.LOCAL_STACK if self.mode == "local" else self.REMOTE_STACK),
                "spent_usd": round(self.spent, 6), "budget_cap_usd": self.budget_cap}

    def run_turn(self, audio: Any) -> dict[str, Any]:
        state = self.evaluate()
        mode = state["mode"]
        fns = self.local if mode == "local" else {**self.local, **self.remote}
        if mode == "online":
            self.remote_calls += sum(1 for k in ("asr", "llm", "tts") if k in self.remote)
        text = fns["asr"](audio)
        reply = fns["llm"](text)
        speech = fns["tts"](reply)
        self.turns[mode] += 1
        return {"mode": mode, "reason": state["reason"], "transcript": text, "reply": reply,
                "audio": speech, "stack": state["stack"]}

    def stats(self) -> dict[str, Any]:
        return {"mode": self.mode, "reason": self.reason, "switches": self.switches,
                "turns": dict(self.turns), "spent_usd": round(self.spent, 6),
                "remote_calls": self.remote_calls}


# ===========================================================================
# Summary / self-test / CLI
# ===========================================================================

ITEMS = {
    "371": "ShmAudioMelRingBuffer", "372": "SpeculativePartialIntentPrewarmer",
    "373": "StreamingTTSChunker", "374": "AV1DiffKeyframeSelector",
    "375": "DynamicVisionTilePruner", "376": "VoiceDiffAndUndoController",
    "377": "DuplexWaterfallTelemetry", "378": "EchoCancelVADJitterBuffer",
    "379": "MultimodalSlidingKVWindow", "380": "OfflineLocalVoiceFallback",
}


def synth_pcm(freq: float, ms: int = FRAME_MS, amp: float = 0.4, phase: float = 0.0) -> bytes:
    """Deterministic sine PCM (s16le) used by the self-test and unit tests."""
    n = SAMPLE_RATE * ms // 1000
    return struct.pack(f"<{n}h", *(int(amp * 32767 * math.sin(phase + 2 * math.pi * freq * i / SAMPLE_RATE))
                                   for i in range(n)))


def run_self_test() -> dict[str, Any]:
    """Deterministic, offline exercise of every item; returns per-item pass/fail."""
    checks: dict[str, bool] = {}

    ring = ShmAudioMelRingBuffer(capacity_frames=4)
    ring.write_pcm(synth_pcm(300, 60))
    mel = ring.read_mel()
    ring.read_frame(), ring.read_frame(), ring.read_frame()
    checks["371"] = bool(mel) and len(mel) == N_MELS and ring.underruns == 1 and ring.stats()["meets_budget"]

    warmed: list[str] = []
    pre = SpeculativePartialIntentPrewarmer(repo_lookup=warmed.append, fusen_warm=warmed.append)
    pre.on_partial("fix", 0)
    pre.on_partial("fix the bug in router", 100)
    fin = pre.on_final("fix the bug in router now", 400)
    checks["372"] = fin["hit"] and len(warmed) == 2 and fin["lead_ms"] == 300.0

    clk = [0.0]
    tts = StreamingTTSChunker(clock=lambda: clk[0])
    first = tts.feed("Sure, I will fix that. Then run tests.")
    cancel = tts.cancel()
    checks["373"] = (first[:1] == ["Sure, I will fix that."] and cancel["within_budget"]
                     and tts.feed("more") == [] and tts.stats()["first_byte_ok"])

    sel = AV1DiffKeyframeSelector(rows=4, cols=4)
    base = {(r, c): 10 for r in range(4) for c in range(4)}
    sel.push(base)
    for i in range(30):
        f = dict(base)
        f[(0, 0)] = 10 + 20 * ((i % 2) + 1)
        sel.push(f)
    checks["374"] = sel.stats()["meets_target"]

    roles = {(0, 0): "sidebar", (0, 1): "code", (1, 0): "chrome", (1, 1): "terminal"}
    pr = DynamicVisionTilePruner(static_after=1)
    plan = pr.plan(roles, changed=[])
    checks["375"] = plan["full"] == [(0, 1), (1, 1)] and plan["speedup"] > 1.0

    vc = VoiceDiffAndUndoController(undo_fn=lambda ids: True)
    said = vc.record_turn({"turn_id": "t1", "files": [{"path": "src/kv_cache.rs", "added": 2, "removed": 1}],
                           "tests_passed": 3})
    res = vc.handle_utterance("undo that")
    checks["376"] = said.count(".") == 1 and res["ok"] and res["undone"] == ["t1"]

    with tempfile.TemporaryDirectory() as td:
        tel = DuplexWaterfallTelemetry(Path(td) / "w.jsonl", min_samples=3, clock=lambda: 0.0)
        for i in range(5):
            tel.record(f"t{i}", {"vad": 10, "asr": 60, "llm": 90, "tool": 20, "tts": 40})
        rows = DuplexWaterfallTelemetry.load(Path(td) / "w.jsonl")
        checks["377"] = len(rows) == 5 and tel.canary()["status"] == "ok"

    jb = EchoCancelVADJitterBuffer()
    tone = synth_pcm(440)
    jb.play(tone, 0.0)
    echo = jb.vad(tone, 20.0)
    own = jb.vad(synth_pcm(1700, amp=0.5, phase=1.3), 20.0)
    checks["378"] = echo["echo"] and not echo["barge_in"] and own["barge_in"] and jb.hold_ms <= JITTER_MAX_MS

    kv = MultimodalSlidingKVWindow(budget_tokens=1000, vision_ttl_ms=100, clock=lambda: 0.0)
    kv.add_text(300)
    kv.add_vision("f1", 400, ts_ms=0)
    kv.add_vision("f2", 400, ts_ms=500)
    checks["379"] = kv.frames() == ["f2"] and kv.stats()["pinned_text_tokens"] == 300

    online = [True]
    fb = OfflineLocalVoiceFallback(probe=lambda: online[0], remote={"llm": lambda t: "remote"})
    r1 = fb.run_turn("hello")
    online[0] = False
    r2 = fb.run_turn("hello")
    checks["380"] = r1["mode"] == "online" and r2["mode"] == "local" and r2["reply"].startswith("local:")

    return {"ok": all(checks.values()), "checks": checks,
            "items": {k: ITEMS[k] for k in sorted(ITEMS)}}


def build_summary() -> dict[str, Any]:
    st = run_self_test()
    return {
        "wave": 4, "pillar": 8, "items": "371-380",
        "title": "Realtime-Venus Multimodal & Voice-to-Code Duplex Latency",
        "targets": {
            "mel_frame_ms": MEL_FRAME_BUDGET_MS, "tts_first_byte_ms": TTS_FIRST_BYTE_BUDGET_MS,
            "barge_in_cancel_ms": BARGE_IN_CANCEL_BUDGET_MS,
            "vision_token_reduction": VISION_REDUCTION_TARGET,
            "duplex_p95_ms": DUPLEX_P95_SLA_MS, "jitter_max_ms": JITTER_MAX_MS,
        },
        "audio": {"sample_rate": SAMPLE_RATE, "frame_ms": FRAME_MS, "n_mels": N_MELS},
        "hops": list(HOPS),
        "self_test_ok": st["ok"],
        "components": st["items"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Venus duplex v4 (#371-#380)")
    ap.add_argument("--summary", action="store_true", help="print wave/pillar summary as JSON")
    ap.add_argument("--self-test", action="store_true", help="run offline self-test; JSON; rc 1 on failure")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    if args.summary:
        print(json.dumps(build_summary(), indent=1, sort_keys=True))
        return 0
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
