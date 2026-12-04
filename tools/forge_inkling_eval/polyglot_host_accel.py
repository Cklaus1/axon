#!/usr/bin/env python3
"""Native C/LLVM-LTO host CPU accelerator for CERE tokenizer/framing/radix-prefix
and RSI JSONL telemetry scanning via `axon-polyglot` + zero-copy CPython C-API.

Accelerates pure-CPU hot loops with bit-exact (`WrongAcc == 0`) Python equivalence:
  1. ASCII byte/piece tokenization against arbitrary `vocab: dict[str, int]`
     matching `re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\\s+|[^\\w\\s]")`.
  2. CERE sidecar v3 4-byte little-endian JSON frame encode + decode roundtrip.
  3. SSE `data: {...}\\n\\n` JSON chunk framing, extraction, and parsing.
  4. Flat-arena open-addressed Radix/Trie prefix-cache matching (`insert_and_match`)
     and FNV-1a common-prefix hashing.
  5. Fused CERE host batch pipeline (`run_cere_host_batch`) executing all 4 stages
     in a single zero-copy CPython C-API pass over ASCII prompt lists.
  6. Fast C JSONL line pre-filter and top-level dedup-key scanner for
     `rsi_telemetry_capture.py` hot paths.

Compilation & caching:
  - Pure-C ABI `.so` compiled via `/home/cklaus/projects/axon/target/release/axon-polyglot`
    (with `clang-21` / `clang` / `gcc -O3 -march=native -shared -fPIC` fallback).
  - Zero-copy CPython C-API `.so` wrapping the identical C kernel.
  - Artifacts are SHA-256 keyed and atomically cached in
    `/var/lib/axon-forge/cache/polyglot/`.
  - Opt-out via `AXON_DISABLE_POLYGLOT_ACCEL=1` (or automatic exact Python fallback
    for non-ASCII inputs or when no compiler is available).
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path
from typing import Any, Sequence

AXON_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_POLYGLOT_BIN = AXON_ROOT / "target" / "release" / "axon-polyglot"
DEFAULT_CACHE_DIR = Path("/var/lib/axon-forge/cache/polyglot")

_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\s+|[^\w\s]")


# ---------------------------------------------------------------------------
# Pure-Python reference implementations (exact oracle & safe fallback)
# ---------------------------------------------------------------------------


class RadixPrefixTreePy:
    """Exact pure-Python reference radix/token prefix tree."""

    __slots__ = ("root",)

    def __init__(self) -> None:
        self.root: dict[int, Any] = {}

    def insert_and_match(self, token_ids: Sequence[int]) -> int:
        node = self.root
        matched = 0
        for tid in token_ids:
            nxt = node.get(tid)
            if nxt is None:
                nxt = {}
                node[tid] = nxt
            else:
                matched += 1
            node = nxt
        return matched


def tokenize_prompt_py(text: str, vocab: dict[str, int]) -> tuple[list[int], str]:
    """Exact pure-Python tokenizer matching `bench_cere_host_tokenizer_and_json`."""
    pieces = _TOK_RE.findall(text)
    ids: list[int] = []
    for p in pieces:
        tid = vocab.get(p)
        if tid is not None:
            ids.append(tid)
        else:
            for b in p.encode("utf-8"):
                ids.append(vocab.get(chr(b), b))
    return ids, (pieces[-1] if pieces else "")


def count_tokens_py(text: str, vocab: dict[str, int]) -> int:
    """Exact pure-Python token count matching `tokenize_prompt_py`."""
    ids, _ = tokenize_prompt_py(text, vocab)
    return len(ids)


def encode_decode_cere_frame_py(
    req_id: int,
    ids_len: int,
    op: str = "encode_chat",
    enable_thinking: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Exact pure-Python CERE sidecar v3 4-byte LE JSON frame encode + decode."""
    req_frame_body = json.dumps({
        "op": op,
        "id": req_id,
        "ids_len": ids_len,
        "enable_thinking": enable_thinking,
    }).encode("utf-8")
    framed = struct.pack("<I", len(req_frame_body)) + req_frame_body
    (frame_len,) = struct.unpack("<I", framed[:4])
    decoded = json.loads(framed[4 : 4 + frame_len].decode("utf-8"))
    return frame_len, decoded


def sse_frame_and_parse_py(req_id: int, delta: str, n: int) -> tuple[str, dict[str, Any]]:
    """Exact pure-Python SSE JSON chunk framing & parse."""
    sse_line = f'data: {json.dumps({"id": req_id, "delta": delta, "n": n})}\n\n'
    sse_obj = json.loads(sse_line[6:].strip())
    return sse_line, sse_obj


def extract_sse_data_chunks_py(raw_sse: str | bytes) -> list[str]:
    """Extract non-[DONE] `data: ` payload strings from an SSE byte/text stream."""
    txt = raw_sse.decode("utf-8", errors="replace") if isinstance(raw_sse, (bytes, bytearray)) else raw_sse
    out: list[str] = []
    for line in txt.splitlines():
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload and payload != "[DONE]":
                out.append(payload)
    return out


def fnv1a_prefix_score_py(a: Sequence[int], b: Sequence[int]) -> tuple[int, int]:
    """Return `(common_prefix_len, fnv1a_64_hash_of_common_prefix)`."""
    h = 0xCBF29CE484222325
    common = 0
    lim = min(len(a), len(b))
    for i in range(lim):
        if a[i] != b[i]:
            break
        common += 1
        v = int(a[i]) & 0xFFFFFFFFFFFFFFFF
        h ^= v
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return common, h


def run_cere_host_batch_py(
    prompts: Sequence[str],
    vocab: dict[str, int],
) -> tuple[str, int, int]:
    """Exact pure-Python reference implementation of `bench_cere_host_tokenizer_and_json`."""
    radix = RadixPrefixTreePy()
    hasher = hashlib.sha256()
    total_tokens = 0
    total_prefix_hits = 0

    for idx, text in enumerate(prompts):
        ids, last_piece = tokenize_prompt_py(text, vocab)
        total_tokens += len(ids)

        frame_len, decoded = encode_decode_cere_frame_py(idx, len(ids))
        _, sse_obj = sse_frame_and_parse_py(decoded["id"], last_piece, frame_len)

        prefix_hit = radix.insert_and_match(ids)
        total_prefix_hits += prefix_hit
        hasher.update(struct.pack("<III", len(ids), prefix_hit, sse_obj["n"]))

    return hasher.hexdigest()[:16], total_tokens, total_prefix_hits


def scan_jsonl_prefilter_py(
    raw: bytes | str,
    needles: Sequence[bytes | str] | None = None,
) -> list[bytes]:
    """Return non-empty JSONL lines matching at least one needle (or all if needles empty)."""
    buf = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    b_needles = [n.encode("utf-8") if isinstance(n, str) else bytes(n) for n in (needles or ())]
    out: list[bytes] = []
    for line in buf.splitlines():
        s = line.strip()
        if not s:
            continue
        if not b_needles or any(nd in s for nd in b_needles):
            out.append(s)
    return out


def scan_jsonl_dedup_keys_py(
    path: Path | str,
    key_field: str = "dedup_key",
) -> tuple[set[str], int]:
    """Exact pure-Python equivalent of `rsi_telemetry_capture._load_existing_dedup_keys`."""
    p = Path(path)
    keys: set[str] = set()
    total = 0
    if not p.is_file():
        return keys, 0
    try:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    k = obj.get(key_field) or obj.get("ticket_id") or obj.get("task_id")
                    if k is not None:
                        keys.add(str(k))
    except OSError:
        pass
    return keys, total


# ---------------------------------------------------------------------------
# Native C99 Kernel Source (compiled via `axon-polyglot` & CPython C-API)
# ---------------------------------------------------------------------------

_KERNEL_C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ASCII class lookup table matching Python `re`:
 *   1 = [A-Za-z_]
 *   2 = [0-9]
 *   3 = \s (9..13, 28..32)
 *   4 = [^\w\s]
 */
static const uint8_t CERE_ASCII_CLASS[128] = {
    4,4,4,4,4,4,4,4, 4,3,3,3,3,3,4,4,  /* 0..15   (9..13 = \t \n \v \f \r) */
    4,4,4,4,4,4,4,4, 4,4,4,4,3,3,3,3,  /* 16..31  (28..31 = FS GS RS US)   */
    3,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,  /* 32..47  (32 = space)             */
    2,2,2,2,2,2,2,2, 2,2,4,4,4,4,4,4,  /* 48..63  ('0'..'9')               */
    4,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,  /* 64..79  ('A'..'O')               */
    1,1,1,1,1,1,1,1, 1,1,1,4,4,4,4,1,  /* 80..95  ('P'..'Z', '_')          */
    4,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,  /* 96..111 ('a'..'o')               */
    1,1,1,1,1,1,1,1, 1,1,1,4,4,4,4,4   /* 112..127 ('p'..'z')              */
};

static inline uint64_t cere_fnv1a_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

/* ------------------------------------------------------------------------
 * Compiled ASCII Vocab Hash Table
 * ------------------------------------------------------------------------ */

typedef struct {
    uint64_t hash;
    uint32_t offset;
    uint32_t len;
    int64_t  token_id;
    uint8_t  used;
} CereVocabSlot;

typedef struct {
    int64_t        byte_ids[128];
    CereVocabSlot *slots;
    size_t         cap;
    size_t         count;
    uint8_t       *key_arena;
    size_t         arena_len;
    size_t         arena_cap;
    uint32_t       max_key_len;
} CereVocab;

static void cere_vocab_init(CereVocab *v) {
    memset(v, 0, sizeof(*v));
    for (int i = 0; i < 128; ++i) {
        v->byte_ids[i] = (int64_t)i;
    }
}

static void cere_vocab_free(CereVocab *v) {
    if (!v) return;
    free(v->slots);
    free(v->key_arena);
    memset(v, 0, sizeof(*v));
}

static int cere_vocab_grow(CereVocab *v, size_t new_cap) {
    CereVocabSlot *ns = (CereVocabSlot *)calloc(new_cap, sizeof(CereVocabSlot));
    if (!ns) return -1;
    size_t mask = new_cap - 1;
    if (v->slots) {
        for (size_t i = 0; i < v->cap; ++i) {
            if (!v->slots[i].used) continue;
            size_t idx = (size_t)v->slots[i].hash & mask;
            while (ns[idx].used) {
                idx = (idx + 1) & mask;
            }
            ns[idx] = v->slots[i];
        }
        free(v->slots);
    }
    v->slots = ns;
    v->cap = new_cap;
    return 0;
}

static int cere_vocab_add(CereVocab *v, const uint8_t *key, size_t len, int64_t tid) {
    if (len == 1 && key[0] < 128) {
        v->byte_ids[key[0]] = tid;
        return 0;
    }
    if (len < 2) {
        return 0;
    }
    if (v->cap == 0) {
        if (cere_vocab_grow(v, 64) != 0) return -1;
    } else if ((v->count + 1) * 10 >= v->cap * 6) {
        if (cere_vocab_grow(v, v->cap * 2) != 0) return -1;
    }
    if (v->arena_len + len > v->arena_cap) {
        size_t ncap = v->arena_cap ? v->arena_cap * 2 : 1024;
        while (ncap < v->arena_len + len) ncap *= 2;
        uint8_t *na = (uint8_t *)realloc(v->key_arena, ncap);
        if (!na) return -1;
        v->key_arena = na;
        v->arena_cap = ncap;
    }
    uint64_t h = cere_fnv1a_bytes(key, len);
    size_t mask = v->cap - 1;
    size_t idx = (size_t)h & mask;
    while (v->slots[idx].used) {
        if (v->slots[idx].hash == h &&
            v->slots[idx].len == (uint32_t)len &&
            memcmp(v->key_arena + v->slots[idx].offset, key, len) == 0) {
            v->slots[idx].token_id = tid;
            return 0;
        }
        idx = (idx + 1) & mask;
    }
    uint32_t off = (uint32_t)v->arena_len;
    memcpy(v->key_arena + off, key, len);
    v->arena_len += len;
    v->slots[idx].hash = h;
    v->slots[idx].offset = off;
    v->slots[idx].len = (uint32_t)len;
    v->slots[idx].token_id = tid;
    v->slots[idx].used = 1;
    v->count++;
    if ((uint32_t)len > v->max_key_len) {
        v->max_key_len = (uint32_t)len;
    }
    return 0;
}

static inline int cere_vocab_lookup(const CereVocab *v, const uint8_t *key, size_t len, int64_t *out_tid) {
    if (len == 1) {
        *out_tid = v->byte_ids[key[0]];
        return 1;
    }
    if (v->count == 0 || len > (size_t)v->max_key_len) {
        return 0;
    }
    uint64_t h = cere_fnv1a_bytes(key, len);
    size_t mask = v->cap - 1;
    size_t idx = (size_t)h & mask;
    while (v->slots[idx].used) {
        if (v->slots[idx].hash == h &&
            v->slots[idx].len == (uint32_t)len &&
            memcmp(v->key_arena + v->slots[idx].offset, key, len) == 0) {
            *out_tid = v->slots[idx].token_id;
            return 1;
        }
        idx = (idx + 1) & mask;
    }
    return 0;
}

/* Tokenize ASCII prompt into `out_ids` buffer (capacity >= len).
 * Returns token count, and sets `last_piece_off` / `last_piece_len`. */
static size_t cere_tokenize_ascii_into(
    const CereVocab *v,
    const uint8_t *s,
    size_t len,
    int64_t *out_ids,
    size_t *last_piece_off,
    size_t *last_piece_len
) {
    size_t n_tok = 0;
    size_t lp_off = 0;
    size_t lp_len = 0;
    size_t i = 0;

    while (i < len) {
        size_t start = i;
        uint8_t cls = CERE_ASCII_CLASS[s[i]];
        if (cls == 1) {
            i++;
            while (i < len && (CERE_ASCII_CLASS[s[i]] <= 2)) {
                i++;
            }
        } else if (cls == 2) {
            i++;
            while (i < len && CERE_ASCII_CLASS[s[i]] == 2) {
                i++;
            }
        } else if (cls == 3) {
            i++;
            while (i < len && CERE_ASCII_CLASS[s[i]] == 3) {
                i++;
            }
        } else {
            i++;
        }

        size_t plen = i - start;
        lp_off = start;
        lp_len = plen;

        if (plen == 1) {
            out_ids[n_tok++] = v->byte_ids[s[start]];
        } else {
            int64_t tid = 0;
            if (cere_vocab_lookup(v, s + start, plen, &tid)) {
                out_ids[n_tok++] = tid;
            } else {
                const uint8_t *p = s + start;
                for (size_t j = 0; j < plen; ++j) {
                    out_ids[n_tok++] = v->byte_ids[p[j]];
                }
            }
        }
    }

    if (last_piece_off) *last_piece_off = lp_off;
    if (last_piece_len) *last_piece_len = lp_len;
    return n_tok;
}

/* Public pure-C exported token counter for ASCII (zero-vocab / byte-level default) */
size_t cere_count_ascii_tokens_c(const uint8_t *s, size_t len) {
    if (!s || len == 0) return 0;
    /* Without multi-char vocab merges, every ASCII byte produces 1 token. */
    return len;
}

/* Public pure-C exported FNV-1a common prefix length + hash */
uint64_t cere_fnv1a_prefix_score_c(
    const int64_t *a, size_t len_a,
    const int64_t *b, size_t len_b,
    size_t *out_common_len
) {
    size_t lim = (len_a < len_b) ? len_a : len_b;
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t common = 0;
    for (size_t i = 0; i < lim; ++i) {
        if (a[i] != b[i]) break;
        common++;
        h ^= (uint64_t)a[i];
        h *= 0x100000001b3ULL;
    }
    if (out_common_len) *out_common_len = common;
    return h;
}

/* ------------------------------------------------------------------------
 * Flat-Arena Open-Addressed Radix Prefix Tree
 * ------------------------------------------------------------------------ */

typedef struct {
    uint32_t parent;
    uint32_t child;   /* 0 = empty slot; root = 1; children >= 2 */
    int64_t  token;
} CereRadixSlot;

typedef struct {
    CereRadixSlot *slots;
    size_t         cap;
    size_t         count;
    uint32_t       next_node;
} CereRadixTree;

static inline uint64_t cere_radix_hash(uint32_t parent, int64_t token) {
    uint64_t x = ((uint64_t)parent * 0x9e3779b97f4a7c15ULL) ^
                 ((uint64_t)token * 0xbf58476d1ce4e5b9ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int cere_radix_init(CereRadixTree *t, size_t initial_cap) {
    size_t cap = 1024;
    while (cap < initial_cap) cap <<= 1;
    t->slots = (CereRadixSlot *)calloc(cap, sizeof(CereRadixSlot));
    if (!t->slots) return -1;
    t->cap = cap;
    t->count = 0;
    t->next_node = 2;
    return 0;
}

static void cere_radix_free(CereRadixTree *t) {
    if (!t) return;
    free(t->slots);
    t->slots = NULL;
    t->cap = 0;
    t->count = 0;
    t->next_node = 2;
}

static int cere_radix_grow(CereRadixTree *t) {
    size_t new_cap = t->cap ? t->cap * 2 : 1024;
    CereRadixSlot *ns = (CereRadixSlot *)calloc(new_cap, sizeof(CereRadixSlot));
    if (!ns) return -1;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < t->cap; ++i) {
        if (t->slots[i].child == 0) continue;
        size_t idx = (size_t)cere_radix_hash(t->slots[i].parent, t->slots[i].token) & mask;
        while (ns[idx].child != 0) {
            idx = (idx + 1) & mask;
        }
        ns[idx] = t->slots[i];
    }
    free(t->slots);
    t->slots = ns;
    t->cap = new_cap;
    return 0;
}

static int32_t cere_radix_insert_and_match(CereRadixTree *t, const int64_t *ids, size_t n) {
    uint32_t node = 1;
    uint32_t matched = 0;
    size_t i = 0;

    /* Phase 1: walk existing prefix while hits succeed */
    for (; i < n; ++i) {
        int64_t tok = ids[i];
        size_t mask = t->cap - 1;
        size_t idx = (size_t)cere_radix_hash(node, tok) & mask;
        uint32_t found = 0;
        while (t->slots[idx].child != 0) {
            if (t->slots[idx].parent == node && t->slots[idx].token == tok) {
                found = t->slots[idx].child;
                break;
            }
            idx = (idx + 1) & mask;
        }
        if (found) {
            node = found;
            matched++;
        } else {
            break;
        }
    }

    /* Phase 2: insert newly diverged suffix directly */
    for (; i < n; ++i) {
        if ((t->count + 1) * 10 >= t->cap * 6) {
            if (cere_radix_grow(t) != 0) return -1;
        }
        int64_t tok = ids[i];
        size_t mask = t->cap - 1;
        size_t idx = (size_t)cere_radix_hash(node, tok) & mask;
        while (t->slots[idx].child != 0) {
            idx = (idx + 1) & mask;
        }
        uint32_t child = t->next_node++;
        t->slots[idx].parent = node;
        t->slots[idx].child = child;
        t->slots[idx].token = tok;
        t->count++;
        node = child;
    }

    return (int32_t)matched;
}

/* ------------------------------------------------------------------------
 * CERE Sidecar v3 4-byte LE JSON Frame + SSE Chunk Framing & Parsing
 * ------------------------------------------------------------------------ */

static inline const uint8_t *json_skip_ws(const uint8_t *p, const uint8_t *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const uint8_t *json_skip_string(const uint8_t *p, const uint8_t *end) {
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        uint8_t c = *p++;
        if (c == '"') return p;
        if (c == '\\') {
            if (p >= end) return NULL;
            if (*p == 'u') {
                if (p + 5 > end) return NULL;
                p += 5;
            } else {
                p++;
            }
        }
    }
    return NULL;
}

static const uint8_t *json_parse_int64(const uint8_t *p, const uint8_t *end, int64_t *out) {
    if (p >= end) return NULL;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || *p < '0' || *p > '9') return NULL;
    uint64_t val = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        val = val * 10ULL + (uint64_t)(*p - '0');
        p++;
    }
    *out = neg ? -(int64_t)val : (int64_t)val;
    return p;
}

static size_t json_escape_ascii(const uint8_t *src, size_t len, uint8_t *dst, size_t dst_cap) {
    static const char HEX[16] = "0123456789abcdef";
    size_t w = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i];
        if (c == '"' || c == '\\') {
            if (w + 2 > dst_cap) return (size_t)-1;
            dst[w++] = '\\';
            dst[w++] = c;
        } else if (c == '\b') {
            if (w + 2 > dst_cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'b';
        } else if (c == '\f') {
            if (w + 2 > dst_cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'f';
        } else if (c == '\n') {
            if (w + 2 > dst_cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'n';
        } else if (c == '\r') {
            if (w + 2 > dst_cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'r';
        } else if (c == '\t') {
            if (w + 2 > dst_cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 't';
        } else if (c < 0x20) {
            if (w + 6 > dst_cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'u'; dst[w++] = '0'; dst[w++] = '0';
            dst[w++] = (uint8_t)HEX[(c >> 4) & 0xf];
            dst[w++] = (uint8_t)HEX[c & 0xf];
        } else {
            if (w + 1 > dst_cap) return (size_t)-1;
            dst[w++] = c;
        }
    }
    return w;
}

static inline size_t append_u64_dec(uint8_t *dst, uint64_t v) {
    uint8_t tmp[24];
    size_t n = 0;
    do {
        tmp[n++] = (uint8_t)('0' + (v % 10ULL));
        v /= 10ULL;
    } while (v != 0ULL);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = tmp[n - 1 - i];
    }
    return n;
}

static inline size_t append_i64_dec(uint8_t *dst, int64_t v) {
    if (v < 0) {
        dst[0] = '-';
        uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
        return 1 + append_u64_dec(dst + 1, mag);
    }
    return append_u64_dec(dst, (uint64_t)v);
}

/* Format + frame + unframe + parse CERE sidecar v3 JSON frame, then
 * format + strip + parse SSE `data: {...}\n\n` JSON chunk.
 * Returns 0 on success with `out_sse_n` populated, -1 on error. */
int32_t cere_frame_and_sse_roundtrip_c(
    int64_t req_id,
    size_t ids_len,
    const uint8_t *last_piece,
    size_t last_piece_len,
    uint32_t *out_frame_len,
    uint32_t *out_sse_n
) {
    uint8_t frame_buf[256];
    uint8_t *bp = frame_buf + 4;
    memcpy(bp, "{\"op\": \"encode_chat\", \"id\": ", 28); bp += 28;
    bp += append_i64_dec(bp, req_id);
    memcpy(bp, ", \"ids_len\": ", 13); bp += 13;
    bp += append_u64_dec(bp, (uint64_t)ids_len);
    memcpy(bp, ", \"enable_thinking\": false}", 27); bp += 27;
    size_t body_n = (size_t)(bp - (frame_buf + 4));
    uint32_t u_len = (uint32_t)body_n;
    frame_buf[0] = (uint8_t)(u_len & 0xffU);
    frame_buf[1] = (uint8_t)((u_len >> 8) & 0xffU);
    frame_buf[2] = (uint8_t)((u_len >> 16) & 0xffU);
    frame_buf[3] = (uint8_t)((u_len >> 24) & 0xffU);

    /* Unpack 4-byte LE header & parse framed JSON payload */
    uint32_t frame_len =
        ((uint32_t)frame_buf[0]) |
        ((uint32_t)frame_buf[1] << 8) |
        ((uint32_t)frame_buf[2] << 16) |
        ((uint32_t)frame_buf[3] << 24);
    const uint8_t *p = frame_buf + 4;
    const uint8_t *end = p + frame_len;
    p = json_skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;

    int64_t decoded_id = -1;
    int got_id = 0;
    for (;;) {
        p = json_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '}') { p++; break; }
        const uint8_t *ks = p;
        const uint8_t *ke = json_skip_string(p, end);
        if (!ke) return -1;
        size_t klen = (size_t)(ke - ks - 2);
        p = json_skip_ws(ke, end);
        if (p >= end || *p != ':') return -1;
        p = json_skip_ws(p + 1, end);
        if (p >= end) return -1;

        if (klen == 2 && ks[1] == 'i' && ks[2] == 'd') {
            p = json_parse_int64(p, end, &decoded_id);
            if (!p) return -1;
            got_id = 1;
        } else if (*p == '"') {
            p = json_skip_string(p, end);
            if (!p) return -1;
        } else if (*p == '-' || (*p >= '0' && *p <= '9')) {
            int64_t tmp = 0;
            p = json_parse_int64(p, end, &tmp);
            if (!p) return -1;
        } else if (p + 5 <= end && memcmp(p, "false", 5) == 0) {
            p += 5;
        } else if (p + 4 <= end && memcmp(p, "true", 4) == 0) {
            p += 4;
        } else if (p + 4 <= end && memcmp(p, "null", 4) == 0) {
            p += 4;
        } else {
            return -1;
        }
        p = json_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        return -1;
    }
    if (!got_id) return -1;

    /* Format SSE JSON line: data: {"id": ..., "delta": "...", "n": ...}\n\n */
    size_t esc_cap = last_piece_len * 6 + 16;
    uint8_t stack_sse[512];
    uint8_t *sse_buf = stack_sse;
    size_t sse_cap = sizeof(stack_sse);
    size_t needed = esc_cap + 96;
    if (needed > sse_cap) {
        sse_buf = (uint8_t *)malloc(needed);
        if (!sse_buf) return -1;
        sse_cap = needed;
    }

    size_t pos = 0;
    memcpy(sse_buf + pos, "data: {\"id\": ", 13); pos += 13;
    pos += append_i64_dec(sse_buf + pos, decoded_id);
    memcpy(sse_buf + pos, ", \"delta\": \"", 12); pos += 12;
    size_t esc_n = json_escape_ascii(last_piece, last_piece_len, sse_buf + pos, sse_cap - pos);
    if (esc_n == (size_t)-1) {
        if (sse_buf != stack_sse) free(sse_buf);
        return -1;
    }
    pos += esc_n;
    memcpy(sse_buf + pos, "\", \"n\": ", 8); pos += 8;
    pos += append_u64_dec(sse_buf + pos, (uint64_t)frame_len);
    memcpy(sse_buf + pos, "}\n\n", 3); pos += 3;
    size_t sse_total = pos;

    /* Parse SSE line (strip `data: ` prefix and trailing whitespace) */
    if (sse_total < 8 || memcmp(sse_buf, "data: ", 6) != 0) {
        if (sse_buf != stack_sse) free(sse_buf);
        return -1;
    }
    const uint8_t *sp = sse_buf + 6;
    const uint8_t *send = sse_buf + sse_total;
    while (send > sp && (send[-1] == '\n' || send[-1] == '\r' || send[-1] == ' ' || send[-1] == '\t')) {
        send--;
    }
    sp = json_skip_ws(sp, send);
    if (sp >= send || *sp != '{') {
        if (sse_buf != stack_sse) free(sse_buf);
        return -1;
    }
    sp++;

    int64_t sse_n_val = -1;
    int got_n = 0;
    for (;;) {
        sp = json_skip_ws(sp, send);
        if (sp >= send) { if (sse_buf != stack_sse) free(sse_buf); return -1; }
        if (*sp == '}') { sp++; break; }
        const uint8_t *ks = sp;
        const uint8_t *ke = json_skip_string(sp, send);
        if (!ke) { if (sse_buf != stack_sse) free(sse_buf); return -1; }
        size_t klen = (size_t)(ke - ks - 2);
        sp = json_skip_ws(ke, send);
        if (sp >= send || *sp != ':') { if (sse_buf != stack_sse) free(sse_buf); return -1; }
        sp = json_skip_ws(sp + 1, send);
        if (sp >= send) { if (sse_buf != stack_sse) free(sse_buf); return -1; }

        if (klen == 1 && ks[1] == 'n') {
            sp = json_parse_int64(sp, send, &sse_n_val);
            if (!sp) { if (sse_buf != stack_sse) free(sse_buf); return -1; }
            got_n = 1;
        } else if (*sp == '"') {
            sp = json_skip_string(sp, send);
            if (!sp) { if (sse_buf != stack_sse) free(sse_buf); return -1; }
        } else if (*sp == '-' || (*sp >= '0' && *sp <= '9')) {
            int64_t tmp = 0;
            sp = json_parse_int64(sp, send, &tmp);
            if (!sp) { if (sse_buf != stack_sse) free(sse_buf); return -1; }
        } else {
            if (sse_buf != stack_sse) free(sse_buf);
            return -1;
        }
        sp = json_skip_ws(sp, send);
        if (sp >= send) { if (sse_buf != stack_sse) free(sse_buf); return -1; }
        if (*sp == ',') { sp++; continue; }
        if (*sp == '}') { sp++; break; }
        if (sse_buf != stack_sse) free(sse_buf);
        return -1;
    }

    if (sse_buf != stack_sse) free(sse_buf);
    if (!got_n || sse_n_val < 0) return -1;
    if (out_frame_len) *out_frame_len = frame_len;
    if (out_sse_n) *out_sse_n = (uint32_t)sse_n_val;
    return 0;
}

/* ------------------------------------------------------------------------
 * Fast C JSONL Line Pre-Filter & Top-Level String Field Extractor
 * ------------------------------------------------------------------------ */

static const uint8_t *cere_memmem(
    const uint8_t *hay, size_t hlen,
    const uint8_t *needle, size_t nlen
) {
    if (nlen == 0) return hay;
    if (nlen > hlen) return NULL;
    uint8_t first = needle[0];
    const uint8_t *p = hay;
    const uint8_t *lim = hay + (hlen - nlen) + 1;
    while (p < lim) {
        const uint8_t *found = (const uint8_t *)memchr(p, first, (size_t)(lim - p));
        if (!found) return NULL;
        if (nlen == 1 || memcmp(found + 1, needle + 1, nlen - 1) == 0) {
            return found;
        }
        p = found + 1;
    }
    return NULL;
}

/* Skip any JSON value at top-level scanner (returns ptr after value or NULL). */
static const uint8_t *json_skip_any(const uint8_t *p, const uint8_t *end) {
    p = json_skip_ws(p, end);
    if (p >= end) return NULL;
    uint8_t c = *p;
    if (c == '"') return json_skip_string(p, end);
    if (c == '{' || c == '[') {
        int depth = 0;
        while (p < end) {
            uint8_t ch = *p;
            if (ch == '"') {
                p = json_skip_string(p, end);
                if (!p) return NULL;
                continue;
            }
            if (ch == '{' || ch == '[') depth++;
            else if (ch == '}' || ch == ']') {
                depth--;
                if (depth == 0) return p + 1;
            }
            p++;
        }
        return NULL;
    }
    const uint8_t *start = p;
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
        p++;
    }
    return (p > start) ? p : NULL;
}

/* Extract a top-level simple (no backslash-escape) string field from one JSONL line.
 * Returns:
 *   1 = found simple string (out_start/out_len set to inner bytes)
 *   0 = valid JSON object, key absent or null/empty
 *  -1 = needs Python fallback (escaped string, non-string value, or malformed JSON)
 */
int32_t cere_jsonl_extract_top_str_c(
    const uint8_t *line,
    size_t len,
    const uint8_t *key,
    size_t key_len,
    size_t *out_start,
    size_t *out_len
) {
    const uint8_t *p = line;
    const uint8_t *end = line + len;
    p = json_skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    p = json_skip_ws(p, end);
    if (p < end && *p == '}') return 0;

    for (;;) {
        p = json_skip_ws(p, end);
        if (p >= end || *p != '"') return -1;
        const uint8_t *ks = p + 1;
        const uint8_t *ke = json_skip_string(p, end);
        if (!ke) return -1;
        size_t klen = (size_t)((ke - 1) - ks);
        p = json_skip_ws(ke, end);
        if (p >= end || *p != ':') return -1;
        p = json_skip_ws(p + 1, end);
        if (p >= end) return -1;

        int is_match = (klen == key_len && memcmp(ks, key, key_len) == 0);
        if (is_match) {
            if (*p == '"') {
                const uint8_t *vs = p + 1;
                const uint8_t *ve = json_skip_string(p, end);
                if (!ve) return -1;
                size_t vlen = (size_t)((ve - 1) - vs);
                if (vlen == 0) {
                    p = ve;
                } else if (memchr(vs, '\\', vlen) != NULL) {
                    return -1; /* escaped string -> delegate to Python json.loads */
                } else {
                    *out_start = (size_t)(vs - line);
                    *out_len = vlen;
                    return 1;
                }
            } else if (p + 4 <= end && memcmp(p, "null", 4) == 0) {
                p += 4;
            } else {
                return -1; /* non-string truthy value -> delegate to Python */
            }
        } else {
            p = json_skip_any(p, end);
            if (!p) return -1;
        }
        p = json_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == ',') { p++; continue; }
        if (*p == '}') return 0;
        return -1;
    }
}
"""

_PYEXT_WRAPPER_C_TEMPLATE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>

__KERNEL_C_SOURCE__

/* Cached compiled vocab inside the extension module (keyed by dict id + len + fingerprint) */
static CereVocab g_cached_vocab;
static int       g_vocab_ready = 0;
static uint64_t  g_vocab_fingerprint = 0;

static uint64_t compute_vocab_fingerprint(PyObject *vocab_dict) {
    Py_ssize_t pos = 0;
    PyObject *k = NULL, *val = NULL;
    uint64_t fp = 0xcbf29ce484222325ULL ^ (uint64_t)PyDict_Size(vocab_dict);
    while (PyDict_Next(vocab_dict, &pos, &k, &val)) {
        if (!PyUnicode_Check(k) || !PyUnicode_IS_ASCII(k)) return 0;
        const uint8_t *kb = (const uint8_t *)PyUnicode_1BYTE_DATA(k);
        Py_ssize_t klen = PyUnicode_GET_LENGTH(k);
        int64_t tid = PyLong_AsLongLong(val);
        if (tid == -1 && PyErr_Occurred()) { PyErr_Clear(); return 0; }
        uint64_t kh = cere_fnv1a_bytes(kb, (size_t)klen);
        fp ^= (kh * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)tid * 0xbf58476d1ce4e5b9ULL);
        fp = (fp << 7) | (fp >> 57);
    }
    return fp ? fp : 1ULL;
}

static int ensure_vocab_compiled(PyObject *vocab_dict) {
    if (!PyDict_Check(vocab_dict)) return -1;
    uint64_t fp = compute_vocab_fingerprint(vocab_dict);
    if (fp == 0) return -1;
    if (g_vocab_ready && g_vocab_fingerprint == fp) {
        return 0;
    }
    if (g_vocab_ready) {
        cere_vocab_free(&g_cached_vocab);
    }
    cere_vocab_init(&g_cached_vocab);
    Py_ssize_t pos = 0;
    PyObject *k = NULL, *val = NULL;
    while (PyDict_Next(vocab_dict, &pos, &k, &val)) {
        const uint8_t *kb = (const uint8_t *)PyUnicode_1BYTE_DATA(k);
        Py_ssize_t klen = PyUnicode_GET_LENGTH(k);
        int64_t tid = PyLong_AsLongLong(val);
        if (tid == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            cere_vocab_free(&g_cached_vocab);
            g_vocab_ready = 0;
            return -1;
        }
        if (cere_vocab_add(&g_cached_vocab, kb, (size_t)klen, tid) != 0) {
            cere_vocab_free(&g_cached_vocab);
            g_vocab_ready = 0;
            return -1;
        }
    }
    g_vocab_ready = 1;
    g_vocab_fingerprint = fp;
    return 0;
}

static PyObject *py_tokenize_ascii_prompt(PyObject *self, PyObject *args) {
    PyObject *text_obj = NULL;
    PyObject *vocab_obj = NULL;
    if (!PyArg_ParseTuple(args, "OO", &text_obj, &vocab_obj)) return NULL;
    if (!PyUnicode_Check(text_obj) || !PyUnicode_IS_ASCII(text_obj)) {
        Py_RETURN_NONE; /* signal caller to use exact Python fallback */
    }
    if (ensure_vocab_compiled(vocab_obj) != 0) {
        Py_RETURN_NONE;
    }
    const uint8_t *data = (const uint8_t *)PyUnicode_1BYTE_DATA(text_obj);
    Py_ssize_t len = PyUnicode_GET_LENGTH(text_obj);
    int64_t stack_ids[1024];
    int64_t *ids = stack_ids;
    if ((size_t)len > 1024) {
        ids = (int64_t *)malloc((size_t)len * sizeof(int64_t));
        if (!ids) return PyErr_NoMemory();
    }
    size_t lp_off = 0, lp_len = 0;
    size_t n_tok = cere_tokenize_ascii_into(&g_cached_vocab, data, (size_t)len, ids, &lp_off, &lp_len);

    PyObject *py_ids = PyList_New((Py_ssize_t)n_tok);
    if (!py_ids) {
        if (ids != stack_ids) free(ids);
        return NULL;
    }
    for (size_t i = 0; i < n_tok; ++i) {
        PyObject *item = PyLong_FromLongLong(ids[i]);
        if (!item) {
            Py_DECREF(py_ids);
            if (ids != stack_ids) free(ids);
            return NULL;
        }
        PyList_SET_ITEM(py_ids, (Py_ssize_t)i, item);
    }
    if (ids != stack_ids) free(ids);

    PyObject *py_lp = PyUnicode_FromStringAndSize((const char *)(data + lp_off), (Py_ssize_t)lp_len);
    if (!py_lp) {
        Py_DECREF(py_ids);
        return NULL;
    }
    PyObject *res = PyTuple_New(2);
    if (!res) {
        Py_DECREF(py_ids);
        Py_DECREF(py_lp);
        return NULL;
    }
    PyTuple_SET_ITEM(res, 0, py_ids);
    PyTuple_SET_ITEM(res, 1, py_lp);
    return res;
}

static PyObject *py_count_ascii_tokens(PyObject *self, PyObject *args) {
    PyObject *text_obj = NULL;
    PyObject *vocab_obj = NULL;
    if (!PyArg_ParseTuple(args, "OO", &text_obj, &vocab_obj)) return NULL;
    if (!PyUnicode_Check(text_obj) || !PyUnicode_IS_ASCII(text_obj)) {
        Py_RETURN_NONE;
    }
    if (ensure_vocab_compiled(vocab_obj) != 0) {
        Py_RETURN_NONE;
    }
    const uint8_t *data = (const uint8_t *)PyUnicode_1BYTE_DATA(text_obj);
    Py_ssize_t len = PyUnicode_GET_LENGTH(text_obj);
    int64_t stack_ids[1024];
    int64_t *ids = stack_ids;
    if ((size_t)len > 1024) {
        ids = (int64_t *)malloc((size_t)len * sizeof(int64_t));
        if (!ids) return PyErr_NoMemory();
    }
    size_t n_tok = cere_tokenize_ascii_into(&g_cached_vocab, data, (size_t)len, ids, NULL, NULL);
    if (ids != stack_ids) free(ids);
    return PyLong_FromSize_t(n_tok);
}

/* Fused 4-stage CERE host batch pipeline over ASCII prompt sequence + vocab dict.
 * Returns `(packed_digest_bytes, total_tokens, total_prefix_hits)` or `None` if fallback needed.
 */
static PyObject *py_run_cere_host_batch(PyObject *self, PyObject *args) {
    PyObject *prompts_obj = NULL;
    PyObject *vocab_obj = NULL;
    if (!PyArg_ParseTuple(args, "OO", &prompts_obj, &vocab_obj)) return NULL;

    PyObject *seq = PySequence_Fast(prompts_obj, "prompts must be a sequence");
    if (!seq) return NULL;
    Py_ssize_t n_prompts = PySequence_Fast_GET_SIZE(seq);
    PyObject **items = PySequence_Fast_ITEMS(seq);

    if (ensure_vocab_compiled(vocab_obj) != 0) {
        Py_DECREF(seq);
        Py_RETURN_NONE;
    }

    /* Quick ASCII validation + max length check (zero-copy via PyUnicode_IS_ASCII) */
    size_t max_len = 0;
    for (Py_ssize_t i = 0; i < n_prompts; ++i) {
        PyObject *s = items[i];
        if (!PyUnicode_Check(s) || !PyUnicode_IS_ASCII(s)) {
            Py_DECREF(seq);
            Py_RETURN_NONE;
        }
        size_t sl = (size_t)PyUnicode_GET_LENGTH(s);
        if (sl > max_len) max_len = sl;
    }

    int64_t stack_ids[2048];
    int64_t *ids_buf = stack_ids;
    if (max_len > 2048) {
        ids_buf = (int64_t *)malloc(max_len * sizeof(int64_t));
        if (!ids_buf) {
            Py_DECREF(seq);
            return PyErr_NoMemory();
        }
    }

    CereRadixTree radix;
    size_t est_cap = (size_t)n_prompts * 64;
    if (est_cap < 1024) est_cap = 1024;
    if (est_cap > 65536) est_cap = 65536;
    if (cere_radix_init(&radix, est_cap) != 0) {
        if (ids_buf != stack_ids) free(ids_buf);
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }

    PyObject *packed = PyBytes_FromStringAndSize(NULL, n_prompts * 12);
    if (!packed) {
        cere_radix_free(&radix);
        if (ids_buf != stack_ids) free(ids_buf);
        Py_DECREF(seq);
        return NULL;
    }
    uint8_t *out_p = (uint8_t *)PyBytes_AS_STRING(packed);

    uint64_t total_tokens = 0;
    uint64_t total_prefix_hits = 0;
    int ok = 1;

    for (Py_ssize_t idx = 0; idx < n_prompts; ++idx) {
        PyObject *s = items[idx];
        const uint8_t *data = (const uint8_t *)PyUnicode_1BYTE_DATA(s);
        size_t slen = (size_t)PyUnicode_GET_LENGTH(s);

        /* 1. Tokenize */
        size_t lp_off = 0, lp_len = 0;
        size_t n_tok = cere_tokenize_ascii_into(
            &g_cached_vocab, data, slen, ids_buf, &lp_off, &lp_len
        );
        total_tokens += (uint64_t)n_tok;

        /* 2 & 3. CERE v3 4-byte LE JSON frame + SSE JSON chunk framing & parse */
        uint32_t frame_len = 0;
        uint32_t sse_n = 0;
        if (cere_frame_and_sse_roundtrip_c(
                (int64_t)idx, n_tok, data + lp_off, lp_len, &frame_len, &sse_n) != 0) {
            ok = 0;
            break;
        }

        /* 4. Radix prefix insert & match */
        int32_t hit = cere_radix_insert_and_match(&radix, ids_buf, n_tok);
        if (hit < 0) {
            ok = 0;
            break;
        }
        total_prefix_hits += (uint64_t)hit;

        /* Pack <III (len(ids), prefix_hit, sse_obj["n"]) little-endian */
        uint32_t v0 = (uint32_t)n_tok;
        uint32_t v1 = (uint32_t)hit;
        uint32_t v2 = sse_n;
        memcpy(out_p, &v0, 4);
        memcpy(out_p + 4, &v1, 4);
        memcpy(out_p + 8, &v2, 4);
        out_p += 12;
    }

    cere_radix_free(&radix);
    if (ids_buf != stack_ids) free(ids_buf);
    Py_DECREF(seq);

    if (!ok) {
        Py_DECREF(packed);
        Py_RETURN_NONE;
    }

    PyObject *res = PyTuple_New(3);
    if (!res) {
        Py_DECREF(packed);
        return NULL;
    }
    PyTuple_SET_ITEM(res, 0, packed);
    PyTuple_SET_ITEM(res, 1, PyLong_FromUnsignedLongLong(total_tokens));
    PyTuple_SET_ITEM(res, 2, PyLong_FromUnsignedLongLong(total_prefix_hits));
    return res;
}

/* Extract SSE `data: ` payloads from bytes or ASCII str */
static PyObject *py_extract_sse_chunks(PyObject *self, PyObject *arg) {
    const uint8_t *buf = NULL;
    Py_ssize_t len = 0;
    Py_buffer view;
    int has_view = 0;

    if (PyUnicode_Check(arg)) {
        if (!PyUnicode_IS_ASCII(arg)) Py_RETURN_NONE;
        buf = (const uint8_t *)PyUnicode_1BYTE_DATA(arg);
        len = PyUnicode_GET_LENGTH(arg);
    } else if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) == 0) {
        buf = (const uint8_t *)view.buf;
        len = view.len;
        has_view = 1;
    } else {
        PyErr_Clear();
        Py_RETURN_NONE;
    }

    PyObject *out = PyList_New(0);
    if (!out) {
        if (has_view) PyBuffer_Release(&view);
        return NULL;
    }

    size_t pos = 0;
    size_t ulen = (size_t)len;
    while (pos < ulen) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', ulen - pos);
        size_t lend = nl ? (size_t)(nl - buf) : ulen;
        size_t lstart = pos;
        pos = nl ? (lend + 1) : ulen;
        if (lend > lstart && buf[lend - 1] == '\r') lend--;
        size_t llen = lend - lstart;
        if (llen >= 6 && memcmp(buf + lstart, "data: ", 6) == 0) {
            size_t ps = lstart + 6;
            size_t pe = lend;
            while (ps < pe && (buf[ps] == ' ' || buf[ps] == '\t')) ps++;
            while (pe > ps && (buf[pe - 1] == ' ' || buf[pe - 1] == '\t')) pe--;
            size_t plen = pe - ps;
            if (plen > 0 && !(plen == 6 && memcmp(buf + ps, "[DONE]", 6) == 0)) {
                PyObject *item = PyUnicode_DecodeUTF8((const char *)(buf + ps), (Py_ssize_t)plen, "replace");
                if (!item) {
                    Py_DECREF(out);
                    if (has_view) PyBuffer_Release(&view);
                    return NULL;
                }
                if (PyList_Append(out, item) != 0) {
                    Py_DECREF(item);
                    Py_DECREF(out);
                    if (has_view) PyBuffer_Release(&view);
                    return NULL;
                }
                Py_DECREF(item);
            }
        }
    }

    if (has_view) PyBuffer_Release(&view);
    return out;
}

/* Native RadixPrefixTree handle type using PyCapsule */
static void radix_capsule_destructor(PyObject *cap) {
    CereRadixTree *t = (CereRadixTree *)PyCapsule_GetPointer(cap, "cere.radix_tree");
    if (t) {
        cere_radix_free(t);
        free(t);
    }
}

static PyObject *py_radix_new(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    CereRadixTree *t = (CereRadixTree *)malloc(sizeof(CereRadixTree));
    if (!t) return PyErr_NoMemory();
    if (cere_radix_init(t, 1024) != 0) {
        free(t);
        return PyErr_NoMemory();
    }
    return PyCapsule_New(t, "cere.radix_tree", radix_capsule_destructor);
}

static PyObject *py_radix_insert_and_match(PyObject *self, PyObject *args) {
    PyObject *cap = NULL;
    PyObject *ids_obj = NULL;
    if (!PyArg_ParseTuple(args, "OO", &cap, &ids_obj)) return NULL;
    CereRadixTree *t = (CereRadixTree *)PyCapsule_GetPointer(cap, "cere.radix_tree");
    if (!t) return NULL;
    PyObject *seq = PySequence_Fast(ids_obj, "token_ids must be a sequence");
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject **items = PySequence_Fast_ITEMS(seq);

    int64_t stack_ids[1024];
    int64_t *ids = stack_ids;
    if ((size_t)n > 1024) {
        ids = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        if (!ids) { Py_DECREF(seq); return PyErr_NoMemory(); }
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        int64_t v = PyLong_AsLongLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            if (ids != stack_ids) free(ids);
            Py_DECREF(seq);
            return NULL;
        }
        ids[i] = v;
    }
    int32_t matched = cere_radix_insert_and_match(t, ids, (size_t)n);
    if (ids != stack_ids) free(ids);
    Py_DECREF(seq);
    if (matched < 0) return PyErr_NoMemory();
    return PyLong_FromLong(matched);
}

static PyObject *py_fnv1a_prefix_score(PyObject *self, PyObject *args) {
    PyObject *a_obj = NULL;
    PyObject *b_obj = NULL;
    if (!PyArg_ParseTuple(args, "OO", &a_obj, &b_obj)) return NULL;
    PyObject *sa = PySequence_Fast(a_obj, "a must be a sequence");
    if (!sa) return NULL;
    PyObject *sb = PySequence_Fast(b_obj, "b must be a sequence");
    if (!sb) { Py_DECREF(sa); return NULL; }
    Py_ssize_t na = PySequence_Fast_GET_SIZE(sa);
    Py_ssize_t nb = PySequence_Fast_GET_SIZE(sb);
    Py_ssize_t lim = (na < nb) ? na : nb;
    PyObject **ia = PySequence_Fast_ITEMS(sa);
    PyObject **ib = PySequence_Fast_ITEMS(sb);

    uint64_t h = 0xcbf29ce484222325ULL;
    Py_ssize_t common = 0;
    for (Py_ssize_t i = 0; i < lim; ++i) {
        int64_t va = PyLong_AsLongLong(ia[i]);
        int64_t vb = PyLong_AsLongLong(ib[i]);
        if ((va == -1 || vb == -1) && PyErr_Occurred()) {
            Py_DECREF(sa);
            Py_DECREF(sb);
            return NULL;
        }
        if (va != vb) break;
        common++;
        h ^= (uint64_t)va;
        h *= 0x100000001b3ULL;
    }
    Py_DECREF(sa);
    Py_DECREF(sb);
    return Py_BuildValue("(nK)", common, (unsigned long long)h);
}

/* Fast C JSONL prefilter: returns list[bytes] of stripped non-empty lines matching any needle */
static PyObject *py_scan_jsonl_prefilter(PyObject *self, PyObject *args) {
    Py_buffer raw_view;
    PyObject *needles_obj = NULL;
    if (!PyArg_ParseTuple(args, "y*O", &raw_view, &needles_obj)) return NULL;

    PyObject *nseq = PySequence_Fast(needles_obj, "needles must be a sequence");
    if (!nseq) {
        PyBuffer_Release(&raw_view);
        return NULL;
    }
    Py_ssize_t n_needles = PySequence_Fast_GET_SIZE(nseq);
    PyObject **nitems = PySequence_Fast_ITEMS(nseq);

    const uint8_t *nptrs[64];
    size_t nlens[64];
    if (n_needles > 64) {
        Py_DECREF(nseq);
        PyBuffer_Release(&raw_view);
        Py_RETURN_NONE;
    }
    for (Py_ssize_t i = 0; i < n_needles; ++i) {
        if (!PyBytes_Check(nitems[i])) {
            Py_DECREF(nseq);
            PyBuffer_Release(&raw_view);
            Py_RETURN_NONE;
        }
        nptrs[i] = (const uint8_t *)PyBytes_AS_STRING(nitems[i]);
        nlens[i] = (size_t)PyBytes_GET_SIZE(nitems[i]);
    }

    PyObject *out = PyList_New(0);
    if (!out) {
        Py_DECREF(nseq);
        PyBuffer_Release(&raw_view);
        return NULL;
    }

    const uint8_t *buf = (const uint8_t *)raw_view.buf;
    size_t ulen = (size_t)raw_view.len;
    size_t pos = 0;
    while (pos < ulen) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', ulen - pos);
        size_t lend = nl ? (size_t)(nl - buf) : ulen;
        size_t ls = pos;
        pos = nl ? (lend + 1) : ulen;
        while (ls < lend && (buf[ls] == ' ' || buf[ls] == '\t' || buf[ls] == '\r')) ls++;
        while (lend > ls && (buf[lend - 1] == ' ' || buf[lend - 1] == '\t' || buf[lend - 1] == '\r')) lend--;
        size_t llen = lend - ls;
        if (llen == 0) continue;

        int matched = (n_needles == 0);
        for (Py_ssize_t k = 0; k < n_needles && !matched; ++k) {
            if (cere_memmem(buf + ls, llen, nptrs[k], nlens[k]) != NULL) {
                matched = 1;
            }
        }
        if (matched) {
            PyObject *b = PyBytes_FromStringAndSize((const char *)(buf + ls), (Py_ssize_t)llen);
            if (!b) {
                Py_DECREF(out);
                Py_DECREF(nseq);
                PyBuffer_Release(&raw_view);
                return NULL;
            }
            if (PyList_Append(out, b) != 0) {
                Py_DECREF(b);
                Py_DECREF(out);
                Py_DECREF(nseq);
                PyBuffer_Release(&raw_view);
                return NULL;
            }
            Py_DECREF(b);
        }
    }

    Py_DECREF(nseq);
    PyBuffer_Release(&raw_view);
    return out;
}

/* Fast C JSONL dedup key extractor over raw file bytes.
 * Extracts `key_field`, falling back to `ticket_id` then `task_id`, returning
 * `(keys_set, total_non_empty_lines, fallback_lines_list)`.
 */
static PyObject *py_scan_jsonl_dedup_keys_bytes(PyObject *self, PyObject *args) {
    Py_buffer raw_view;
    const char *key_field = NULL;
    Py_ssize_t key_len = 0;
    if (!PyArg_ParseTuple(args, "y*s#", &raw_view, &key_field, &key_len)) return NULL;

    PyObject *keys = PySet_New(NULL);
    PyObject *fallbacks = PyList_New(0);
    if (!keys || !fallbacks) {
        Py_XDECREF(keys);
        Py_XDECREF(fallbacks);
        PyBuffer_Release(&raw_view);
        return NULL;
    }

    const uint8_t *buf = (const uint8_t *)raw_view.buf;
    size_t ulen = (size_t)raw_view.len;
    size_t pos = 0;
    size_t total = 0;

    while (pos < ulen) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', ulen - pos);
        size_t lend = nl ? (size_t)(nl - buf) : ulen;
        size_t ls = pos;
        pos = nl ? (lend + 1) : ulen;
        while (ls < lend && (buf[ls] == ' ' || buf[ls] == '\t' || buf[ls] == '\r')) ls++;
        while (lend > ls && (buf[lend - 1] == ' ' || buf[lend - 1] == '\t' || buf[lend - 1] == '\r')) lend--;
        size_t llen = lend - ls;
        if (llen == 0) continue;
        total++;

        size_t vs = 0, vl = 0;
        int32_t rc = cere_jsonl_extract_top_str_c(
            buf + ls, llen, (const uint8_t *)key_field, (size_t)key_len, &vs, &vl
        );
        if (rc == 0) {
            rc = cere_jsonl_extract_top_str_c(
                buf + ls, llen, (const uint8_t *)"ticket_id", 9, &vs, &vl
            );
        }
        if (rc == 0) {
            rc = cere_jsonl_extract_top_str_c(
                buf + ls, llen, (const uint8_t *)"task_id", 7, &vs, &vl
            );
        }
        if (rc == 1) {
            PyObject *kstr = PyUnicode_DecodeUTF8((const char *)(buf + ls + vs), (Py_ssize_t)vl, "replace");
            if (!kstr) {
                Py_DECREF(keys); Py_DECREF(fallbacks); PyBuffer_Release(&raw_view);
                return NULL;
            }
            if (PySet_Add(keys, kstr) != 0) {
                Py_DECREF(kstr); Py_DECREF(keys); Py_DECREF(fallbacks); PyBuffer_Release(&raw_view);
                return NULL;
            }
            Py_DECREF(kstr);
        } else if (rc < 0) {
            PyObject *fb = PyBytes_FromStringAndSize((const char *)(buf + ls), (Py_ssize_t)llen);
            if (!fb) {
                Py_DECREF(keys); Py_DECREF(fallbacks); PyBuffer_Release(&raw_view);
                return NULL;
            }
            if (PyList_Append(fallbacks, fb) != 0) {
                Py_DECREF(fb); Py_DECREF(keys); Py_DECREF(fallbacks); PyBuffer_Release(&raw_view);
                return NULL;
            }
            Py_DECREF(fb);
        }
    }

    PyBuffer_Release(&raw_view);
    PyObject *res = PyTuple_New(3);
    if (!res) {
        Py_DECREF(keys); Py_DECREF(fallbacks);
        return NULL;
    }
    PyTuple_SET_ITEM(res, 0, keys);
    PyTuple_SET_ITEM(res, 1, PyLong_FromSize_t(total));
    PyTuple_SET_ITEM(res, 2, fallbacks);
    return res;
}

static PyMethodDef CereHostAccelMethods[] = {
    {"tokenize_ascii_prompt", py_tokenize_ascii_prompt, METH_VARARGS, "Fast native ASCII tokenizer."},
    {"count_ascii_tokens", py_count_ascii_tokens, METH_VARARGS, "Fast native ASCII token counter."},
    {"run_cere_host_batch", py_run_cere_host_batch, METH_VARARGS, "Fused native CERE host tokenizer+frame+SSE+radix batch."},
    {"extract_sse_chunks", py_extract_sse_chunks, METH_O, "Fast native SSE data chunk extractor."},
    {"radix_new", py_radix_new, METH_NOARGS, "Create native flat-arena radix prefix tree."},
    {"radix_insert_and_match", py_radix_insert_and_match, METH_VARARGS, "Insert token IDs into native radix tree and return prefix match count."},
    {"fnv1a_prefix_score", py_fnv1a_prefix_score, METH_VARARGS, "Compute common prefix length and FNV-1a 64-bit hash."},
    {"scan_jsonl_prefilter", py_scan_jsonl_prefilter, METH_VARARGS, "Fast native JSONL line prefilter."},
    {"scan_jsonl_dedup_keys_bytes", py_scan_jsonl_dedup_keys_bytes, METH_VARARGS, "Fast native JSONL dedup-key extractor."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef cere_host_accel_module = {
    PyModuleDef_HEAD_INIT,
    "__MOD_NAME__",
    "Axon Polyglot / LLVM-LTO native host accelerator for CERE & RSI telemetry",
    -1,
    CereHostAccelMethods
};

PyMODINIT_FUNC PyInit___MOD_NAME__(void) {
    return PyModule_Create(&cere_host_accel_module);
}
"""


# ---------------------------------------------------------------------------
# Compiler & SHA-256 Cache Manager
# ---------------------------------------------------------------------------

_INIT_LOCK = threading.Lock()


def _is_disabled_env() -> bool:
    for var in ("AXON_DISABLE_POLYGLOT_ACCEL", "CERE_DISABLE_POLYGLOT_ACCEL"):
        if os.environ.get(var, "").strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def _resolve_cache_dir(cache_dir: Path | str | None = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
    else:
        env_dir = os.environ.get("AXON_POLYGLOT_CACHE_DIR", "").strip()
        p = Path(env_dir) if env_dir else DEFAULT_CACHE_DIR
    try:
        p.mkdir(parents=True, exist_ok=True)
        probe = p / f".probe_host_{os.getpid()}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return p
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "axon_polyglot_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _find_polyglot_bin() -> str | None:
    env_bin = os.environ.get("AXON_POLYGLOT_BIN", "").strip()
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    if DEFAULT_POLYGLOT_BIN.is_file() and os.access(DEFAULT_POLYGLOT_BIN, os.X_OK):
        return str(DEFAULT_POLYGLOT_BIN)
    return shutil.which("axon-polyglot")


def _find_c_compiler() -> str | None:
    for cand in ("clang-21", "clang", "gcc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _kernel_sha256(extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(_KERNEL_C_SOURCE.encode("utf-8"))
    if extra:
        h.update(b"\n--EXTRA--\n")
        h.update(extra.encode("utf-8"))
    return h.hexdigest()


class NativeRadixPrefixTree:
    """Drop-in replacement for `_RadixPrefixTree` backed by flat-arena C radix trie."""

    __slots__ = ("_mod", "_cap", "_py_fallback")

    def __init__(self, accel: PolyglotHostAccel | None = None) -> None:
        acc = accel or get_default_accel()
        if acc._pyext is not None and not acc.disabled:
            self._mod = acc._pyext
            self._cap = acc._pyext.radix_new()
            self._py_fallback = None
        else:
            self._mod = None
            self._cap = None
            self._py_fallback = RadixPrefixTreePy()

    def insert_and_match(self, token_ids: Sequence[int]) -> int:
        if self._mod is not None and self._cap is not None:
            return int(self._mod.radix_insert_and_match(self._cap, token_ids))
        assert self._py_fallback is not None
        return self._py_fallback.insert_and_match(token_ids)


class PolyglotHostAccel:
    """Manages SHA-256-cached native `.so` compilation and bit-exact fallback dispatch."""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        disable: bool | None = None,
    ) -> None:
        if disable is None:
            disable = _is_disabled_env()
        self.disabled = bool(disable)
        self.cache_dir = _resolve_cache_dir(cache_dir)
        self.kernel_sha = _kernel_sha256()
        self.polyglot_so_path: Path | None = None
        self.pyext_so_path: Path | None = None
        self.polyglot_cache_hit: bool = False
        self.pyext_cache_hit: bool = False
        self.compiler_used: str = "python_fallback"
        self.backend: str = "python_fallback"
        self.last_error: str | None = None

        self._cdll: ctypes.CDLL | None = None
        self._pyext: Any = None

        if not self.disabled:
            self._load_or_compile()

    def _compile_polyglot_cdll(self) -> tuple[Path | None, bool, str]:
        poly_bin = _find_polyglot_bin()
        cc_bin = _find_c_compiler()
        compiler_tag = "axon-polyglot" if poly_bin else (Path(cc_bin).name if cc_bin else "none")
        sha16 = _kernel_sha256(f"host_cdll:{compiler_tag}")[:16]
        so_path = self.cache_dir / f"cere_host_polyglot_kernel_{sha16}.so"

        if so_path.is_file() and so_path.stat().st_size > 0:
            return so_path, True, compiler_tag

        with tempfile.TemporaryDirectory(prefix="cere_host_polyglot_") as td:
            c_path = Path(td) / "cere_host_kernel.c"
            c_path.write_text(_KERNEL_C_SOURCE, encoding="utf-8")
            tmp_so = self.cache_dir / f".cere_host_polyglot_kernel_{sha16}.{os.getpid()}.tmp.so"
            try:
                if poly_bin:
                    work_dir = Path(td) / "work"
                    work_dir.mkdir(exist_ok=True)
                    res = subprocess.run(
                        [
                            poly_bin,
                            "compile",
                            str(c_path),
                            "-O",
                            "3",
                            "--work-dir",
                            str(work_dir),
                            "-o",
                            str(tmp_so),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if res.returncode == 0 and tmp_so.is_file():
                        os.replace(tmp_so, so_path)
                        return so_path, False, "axon-polyglot"
                    self.last_error = f"axon-polyglot failed ({res.returncode}): {res.stderr.strip()[:200]}"
                if cc_bin:
                    res = subprocess.run(
                        [
                            cc_bin,
                            "-O3",
                            "-march=native",
                            "-shared",
                            "-fPIC",
                            str(c_path),
                            "-o",
                            str(tmp_so),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if res.returncode == 0 and tmp_so.is_file():
                        os.replace(tmp_so, so_path)
                        return so_path, False, Path(cc_bin).name
                    self.last_error = f"{cc_bin} failed ({res.returncode}): {res.stderr.strip()[:200]}"
            except Exception as exc:
                self.last_error = f"cdll compile error: {exc}"
            finally:
                tmp_so.unlink(missing_ok=True)
        return None, False, "none"

    def _compile_pyext(self) -> tuple[Path | None, str | None, bool]:
        cc_bin = _find_c_compiler()
        inc_dir = sysconfig.get_path("include")
        if not cc_bin or not inc_dir or not (Path(inc_dir) / "Python.h").is_file():
            return None, None, False

        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        sha16 = _kernel_sha256(f"host_pyext:{py_tag}:{Path(cc_bin).name}:{_PYEXT_WRAPPER_C_TEMPLATE}")[:16]
        mod_name = f"_cere_host_polyglot_ext_{py_tag}_{sha16}"
        so_path = self.cache_dir / f"{mod_name}.so"

        if so_path.is_file() and so_path.stat().st_size > 0:
            return so_path, mod_name, True

        src = (
            _PYEXT_WRAPPER_C_TEMPLATE
            .replace("__KERNEL_C_SOURCE__", _KERNEL_C_SOURCE)
            .replace("__MOD_NAME__", mod_name)
        )
        with tempfile.TemporaryDirectory(prefix="cere_host_pyext_") as td:
            c_path = Path(td) / f"{mod_name}.c"
            c_path.write_text(src, encoding="utf-8")
            tmp_so = self.cache_dir / f".{mod_name}.{os.getpid()}.tmp.so"
            try:
                res = subprocess.run(
                    [
                        cc_bin,
                        "-O3",
                        "-march=native",
                        "-shared",
                        "-fPIC",
                        f"-I{inc_dir}",
                        str(c_path),
                        "-o",
                        str(tmp_so),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if res.returncode == 0 and tmp_so.is_file():
                    os.replace(tmp_so, so_path)
                    return so_path, mod_name, False
                self.last_error = f"pyext compile failed ({res.returncode}): {res.stderr.strip()[:200]}"
            except Exception as exc:
                self.last_error = f"pyext compile error: {exc}"
            finally:
                tmp_so.unlink(missing_ok=True)
        return None, None, False

    def _load_or_compile(self) -> None:
        cdll_path, cdll_hit, comp = self._compile_polyglot_cdll()
        if cdll_path is not None:
            try:
                lib = ctypes.CDLL(str(cdll_path))
                self._cdll = lib
                self.polyglot_so_path = cdll_path
                self.polyglot_cache_hit = cdll_hit
                self.compiler_used = comp
                self.backend = f"ctypes:{comp}"
            except Exception as exc:
                self.last_error = f"ctypes load failed: {exc}"

        pyext_path, mod_name, pyext_hit = self._compile_pyext()
        if pyext_path is not None and mod_name is not None:
            try:
                spec = importlib.util.spec_from_file_location(mod_name, str(pyext_path))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    self._pyext = mod
                    self.pyext_so_path = pyext_path
                    self.pyext_cache_hit = pyext_hit
                    self.backend = f"pyext+{self.compiler_used}"
            except Exception as exc:
                self.last_error = f"pyext load failed: {exc}"

    def is_accelerated(self) -> bool:
        return (not self.disabled) and (self._pyext is not None)

    def tokenize_prompt(self, text: str, vocab: dict[str, int]) -> tuple[list[int], str]:
        if self._pyext is not None and not self.disabled:
            res = self._pyext.tokenize_ascii_prompt(text, vocab)
            if res is not None:
                return res
        return tokenize_prompt_py(text, vocab)

    def count_tokens(self, text: str, vocab: dict[str, int]) -> int:
        if self._pyext is not None and not self.disabled:
            res = self._pyext.count_ascii_tokens(text, vocab)
            if res is not None:
                return int(res)
        return count_tokens_py(text, vocab)

    def extract_sse_chunks(self, raw_sse: str | bytes) -> list[str]:
        if self._pyext is not None and not self.disabled:
            res = self._pyext.extract_sse_chunks(raw_sse)
            if res is not None:
                return res
        return extract_sse_data_chunks_py(raw_sse)

    def fnv1a_prefix_score(self, a: Sequence[int], b: Sequence[int]) -> tuple[int, int]:
        if self._pyext is not None and not self.disabled:
            return self._pyext.fnv1a_prefix_score(a, b)
        return fnv1a_prefix_score_py(a, b)

    def make_radix_tree(self) -> NativeRadixPrefixTree:
        return NativeRadixPrefixTree(accel=self)

    def run_cere_host_batch(
        self,
        prompts: Sequence[str],
        vocab: dict[str, int],
    ) -> tuple[str, int, int]:
        """Run the 4-stage CERE host pipeline (tokenize, LE JSON frame, SSE, radix).
        Automatically falls back to `run_cere_host_batch_py` on non-ASCII or opt-out.
        """
        if self._pyext is not None and not self.disabled:
            res = self._pyext.run_cere_host_batch(prompts, vocab)
            if res is not None:
                packed_bytes, total_tokens, total_prefix_hits = res
                digest = hashlib.sha256(packed_bytes).hexdigest()[:16]
                return digest, int(total_tokens), int(total_prefix_hits)
        return run_cere_host_batch_py(prompts, vocab)

    def scan_jsonl_prefilter(
        self,
        raw: bytes | str,
        needles: Sequence[bytes | str] | None = None,
    ) -> list[bytes]:
        if self._pyext is not None and not self.disabled:
            buf = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
            b_needles = [n.encode("utf-8") if isinstance(n, str) else bytes(n) for n in (needles or ())]
            res = self._pyext.scan_jsonl_prefilter(buf, b_needles)
            if res is not None:
                return res
        return scan_jsonl_prefilter_py(raw, needles)

    def scan_jsonl_dedup_keys(
        self,
        path: Path | str,
        key_field: str = "dedup_key",
    ) -> tuple[set[str], int]:
        p = Path(path)
        if not p.is_file():
            return set(), 0
        if self._pyext is not None and not self.disabled:
            try:
                raw = p.read_bytes()
            except OSError:
                return set(), 0
            keys, total, fallbacks = self._pyext.scan_jsonl_dedup_keys_bytes(raw, key_field)
            for fb in fallbacks:
                try:
                    obj = json.loads(fb.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                if isinstance(obj, dict):
                    k = obj.get(key_field) or obj.get("ticket_id") or obj.get("task_id")
                    if k is not None:
                        keys.add(str(k))
            return keys, int(total)
        return scan_jsonl_dedup_keys_py(p, key_field=key_field)

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": not self.disabled,
            "accelerated": self.is_accelerated(),
            "backend": self.backend,
            "compiler_used": self.compiler_used,
            "kernel_sha256": self.kernel_sha[:16],
            "cache_dir": str(self.cache_dir),
            "polyglot_so_path": str(self.polyglot_so_path) if self.polyglot_so_path else None,
            "polyglot_cache_hit": self.polyglot_cache_hit,
            "pyext_so_path": str(self.pyext_so_path) if self.pyext_so_path else None,
            "pyext_cache_hit": self.pyext_cache_hit,
            "last_error": self.last_error,
        }


_DEFAULT_ACCEL: PolyglotHostAccel | None = None


def get_default_accel() -> PolyglotHostAccel:
    global _DEFAULT_ACCEL
    if _DEFAULT_ACCEL is None:
        with _INIT_LOCK:
            if _DEFAULT_ACCEL is None:
                _DEFAULT_ACCEL = PolyglotHostAccel()
    return _DEFAULT_ACCEL


def reset_default_accel() -> None:
    global _DEFAULT_ACCEL
    with _INIT_LOCK:
        _DEFAULT_ACCEL = None


# Module-level convenience functions respecting live env opt-out on fresh init
def tokenize_prompt(text: str, vocab: dict[str, int]) -> tuple[list[int], str]:
    return get_default_accel().tokenize_prompt(text, vocab)


def count_tokens(text: str, vocab: dict[str, int]) -> int:
    return get_default_accel().count_tokens(text, vocab)


def extract_sse_chunks(raw_sse: str | bytes) -> list[str]:
    return get_default_accel().extract_sse_chunks(raw_sse)


def fnv1a_prefix_score(a: Sequence[int], b: Sequence[int]) -> tuple[int, int]:
    return get_default_accel().fnv1a_prefix_score(a, b)


def run_cere_host_batch(
    prompts: Sequence[str],
    vocab: dict[str, int],
) -> tuple[str, int, int]:
    return get_default_accel().run_cere_host_batch(prompts, vocab)


def scan_jsonl_prefilter(
    raw: bytes | str,
    needles: Sequence[bytes | str] | None = None,
) -> list[bytes]:
    return get_default_accel().scan_jsonl_prefilter(raw, needles)


def scan_jsonl_dedup_keys(
    path: Path | str,
    key_field: str = "dedup_key",
) -> tuple[set[str], int]:
    return get_default_accel().scan_jsonl_dedup_keys(path, key_field=key_field)
