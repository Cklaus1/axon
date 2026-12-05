//! Tier 3C-2 — Schema-Specialized SWAR/SIMD Protocol & Serialization Fast-Paths.
//!
//! Zero-GC, branch-minimized 8-byte SWAR accelerators for the highest-frequency dynamic
//! protocol & serialization bottlenecks across Axon, Loopgate, Fusen, and MiCode:
//!   1. `extract_balanced_json_object_swar`: 8-byte SWAR balanced `{...}` JSON extractor
//!      (skips string/plain runs 8 bytes at a time, exact `\"` & `\\` escape handling).
//!   2. `canonicalize_json_keys`: deterministic lexicographical JSON object key sorting
//!      (eliminates Signal #7 `unsorted_json_keys` KV prefix-cache invalidations).
//!   3. `scan_sse_data_frames_swar`: zero-copy SWAR SSE `data:` frame splitter.
//!   4. `AsciiClassLut`: compiled 256-byte L1-resident branchless byte-class DFA table.

use std::collections::BTreeMap;

use serde_json::Value;

#[inline(always)]
fn swar_eq_mask(word: u64, byte: u8) -> u64 {
    let splat = (byte as u64).wrapping_mul(0x0101_0101_0101_0101u64);
    let x = word ^ splat;
    x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64
}

/// Find the first index `>= pos` in `bytes` equal to `needle` using 8-byte SWAR scanning.
#[inline]
pub fn swar_find_byte(bytes: &[u8], mut pos: usize, needle: u8) -> usize {
    let len = bytes.len();
    let end8 = len & !7usize;
    while pos + 8 <= end8 {
        // SAFETY: pos + 8 <= len
        let word = u64::from_le_bytes(unsafe { *(bytes.as_ptr().add(pos) as *const [u8; 8]) });
        let mask = swar_eq_mask(word, needle);
        if mask != 0 {
            return pos + (mask.trailing_zeros() >> 3) as usize;
        }
        pos += 8;
    }
    while pos < len {
        if bytes[pos] == needle {
            return pos;
        }
        pos += 1;
    }
    len
}

/// Find the first index `>= pos` in `bytes` matching any of 2 target bytes via 8-byte SWAR.
#[inline]
pub fn swar_find_any2(bytes: &[u8], mut pos: usize, a: u8, b: u8) -> usize {
    let len = bytes.len();
    let end8 = len & !7usize;
    while pos + 8 <= end8 {
        let word = u64::from_le_bytes(unsafe { *(bytes.as_ptr().add(pos) as *const [u8; 8]) });
        let mask = swar_eq_mask(word, a) | swar_eq_mask(word, b);
        if mask != 0 {
            return pos + (mask.trailing_zeros() >> 3) as usize;
        }
        pos += 8;
    }
    while pos < len {
        let ch = bytes[pos];
        if ch == a || ch == b {
            return pos;
        }
        pos += 1;
    }
    len
}

/// Find the first index `>= pos` in `bytes` matching any of 3 target bytes via 8-byte SWAR.
#[inline]
pub fn swar_find_any3(bytes: &[u8], mut pos: usize, a: u8, b: u8, c: u8) -> usize {
    let len = bytes.len();
    let end8 = len & !7usize;
    while pos + 8 <= end8 {
        let word = u64::from_le_bytes(unsafe { *(bytes.as_ptr().add(pos) as *const [u8; 8]) });
        let mask = swar_eq_mask(word, a) | swar_eq_mask(word, b) | swar_eq_mask(word, c);
        if mask != 0 {
            return pos + (mask.trailing_zeros() >> 3) as usize;
        }
        pos += 8;
    }
    while pos < len {
        let ch = bytes[pos];
        if ch == a || ch == b || ch == c {
            return pos;
        }
        pos += 1;
    }
    len
}

/// Tier 3C-2 SWAR balanced JSON object extractor.
///
/// Locates the first balanced `{ ... }` span at or after `start_offset`, skipping plain
/// string and non-structural interiors 8 bytes at a time via SWAR while handling nested
/// objects, escaped quotes `\"`, and escaped backslashes `\\` with 100% bit-exact fidelity.
/// Returns `Some((open_idx, close_idx_exclusive))`.
pub fn extract_balanced_json_object_swar(bytes: &[u8], start_offset: usize) -> Option<(usize, usize)> {
    let len = bytes.len();
    let open = swar_find_byte(bytes, start_offset.min(len), b'{');
    if open >= len {
        return None;
    }

    let mut i = open + 1;
    let mut depth: i32 = 1;
    let mut in_string = false;

    while i < len {
        if in_string {
            // Fast SWAR skip inside string until `"` or `\`
            i = swar_find_any2(bytes, i, b'"', b'\\');
            if i >= len {
                return None;
            }
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            in_string = false;
            i += 1;
        } else {
            // Fast SWAR skip outside string until `{`, `}`, or `"`
            i = swar_find_any3(bytes, i, b'{', b'}', b'"');
            if i >= len {
                return None;
            }
            match bytes[i] {
                b'"' => {
                    in_string = true;
                    i += 1;
                }
                b'{' => {
                    depth += 1;
                    i += 1;
                }
                b'}' => {
                    depth -= 1;
                    i += 1;
                    if depth == 0 {
                        return Some((open, i));
                    }
                }
                _ => i += 1,
            }
        }
    }
    None
}

/// Deterministic recursive JSON canonicalizer (sorts all object keys lexicographically).
/// Directly eliminates Signal #7 `unsorted_json_keys` KV prefix-cache invalidations.
pub fn canonicalize_json_keys(raw: &str) -> Option<String> {
    let val: Value = serde_json::from_str(raw).ok()?;
    let canon = sort_json_value_keys(val);
    serde_json::to_string(&canon).ok()
}

fn sort_json_value_keys(val: Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k, sort_json_value_keys(v));
            }
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sort_json_value_keys).collect()),
        other => other,
    }
}

/// Zero-copy SWAR Server-Sent Events (SSE) `data:` payload extractor.
/// Scans newlines 8 bytes at a time via `swar_find_byte` and returns borrowed payload slices.
pub fn scan_sse_data_frames_swar(buf: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let len = buf.len();
    let mut pos = 0usize;

    while pos < len {
        let nl = swar_find_byte(buf, pos, b'\n');
        let line_end = if nl > pos && buf[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        let line = &buf[pos..line_end];
        if line.len() >= 5 && &line[..5] == b"data:" {
            let payload = if line.len() > 5 && line[5] == b' ' {
                &line[6..]
            } else {
                &line[5..]
            };
            frames.push(payload);
        }
        pos = if nl < len { nl + 1 } else { len };
    }
    frames
}

/// Compiled 256-byte L1-resident branchless byte-class DFA table for lexers & protocol parsers.
#[derive(Debug, Clone, Copy)]
pub struct AsciiClassLut {
    pub table: [u8; 256],
}

impl AsciiClassLut {
    pub const WS: u8 = 1 << 0;
    pub const DIGIT: u8 = 1 << 1;
    pub const IDENT_START: u8 = 1 << 2;
    pub const IDENT_CONT: u8 = 1 << 3;
    pub const JSON_STRUCT: u8 = 1 << 4;

    pub const fn compile_standard() -> Self {
        let mut table = [0u8; 256];
        let mut i = 0usize;
        while i < 256 {
            let b = i as u8;
            let mut flags = 0u8;
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                flags |= Self::WS;
            }
            if b.is_ascii_digit() {
                flags |= Self::DIGIT | Self::IDENT_CONT;
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                flags |= Self::IDENT_START | Self::IDENT_CONT;
            }
            if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',' | b'"') {
                flags |= Self::JSON_STRUCT;
            }
            table[i] = flags;
            i += 1;
        }
        Self { table }
    }

    #[inline(always)]
    pub fn has_class(&self, b: u8, mask: u8) -> bool {
        (self.table[b as usize] & mask) != 0
    }

    /// Count contiguous bytes from `pos` matching `mask` (branchless L1 LUT loop).
    #[inline]
    pub fn scan_while(&self, bytes: &[u8], mut pos: usize, mask: u8) -> usize {
        let len = bytes.len();
        while pos < len && (self.table[bytes[pos] as usize] & mask) != 0 {
            pos += 1;
        }
        pos
    }
}
