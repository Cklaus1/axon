//! Wave 5 Pillar F — fast runtime primitives (#479, #481, #486).
//!
//! * `#479` — SWAR (SIMD Within A Register) scanners: 8 bytes per `u64` word
//!   using `0x8080_8080_8080_8080` high-bit masks, with an exact scalar tail.
//! * `#481` — `FastHashMap`, an open-addressed SwissTable-style flat table:
//!   one control byte per slot holding a 7-bit `h2` tag, probed one 16-slot
//!   group at a time (the group match is itself SWAR over two `u64` words).
//! * `#486` — `SsoStr`, a 24-byte small-string-optimised string: `<= 23`
//!   bytes live inline (zero heap allocation), longer bodies spill to the heap.
//!
//! The `#[no_mangle] extern "C"` entry points are codegen-emitted-IR call
//! targets (same ABI posture as the rest of this crate, see `lib.rs`).

use std::hash::{Hash, Hasher};

// ── #479 SWAR scanners ────────────────────────────────────────────────────────

const HIGH: u64 = 0x8080_8080_8080_8080;
const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const ONE: u64 = 0x0101_0101_0101_0101;

/// Lanes of `w` that are exactly zero, as `0x80` per lane (no false positives,
/// unlike the cheaper `(w - ONE) & !w & HIGH` form, whose borrow can flag the
/// lane above a true hit).
#[inline]
fn zero_lanes(w: u64) -> u64 {
    !(((w & LOW7).wrapping_add(LOW7)) | w | LOW7)
}

/// `0x80` per lane of `w` equal to `b`.
#[inline]
fn eq_lanes(w: u64, b: u8) -> u64 {
    zero_lanes(w ^ ONE.wrapping_mul(b as u64))
}

/// `0x80` per lane of `w` that is `<= 0x20` (space and ASCII control bytes).
///
/// A lane is `<= 0x20` iff its top 3 bits are zero or the byte is exactly
/// `0x20`; the masks keep every lane independent so no borrow crosses lanes.
#[inline]
fn le_0x20_lanes(w: u64) -> u64 {
    zero_lanes(w & 0xE0E0_E0E0_E0E0_E0E0) | eq_lanes(w, 0x20)
}

/// `0x80` per lane of `w` that is `< 0x20` (control bytes).
#[inline]
fn lt_0x20_lanes(w: u64) -> u64 {
    zero_lanes(w & 0xE0E0_E0E0_E0E0_E0E0)
}

/// Index of the first lane flagged in `lanes` (`lanes != 0`).
#[inline]
fn first_lane(lanes: u64) -> usize {
    (lanes.trailing_zeros() / 8) as usize
}

/// Safe core of [`swar_skip_ws`]: first index `>= pos` whose byte is `> 0x20`,
/// or `bytes.len()`.
pub fn skip_ws(bytes: &[u8], pos: usize) -> usize {
    let len = bytes.len();
    let mut i = pos.min(len);
    let rest = &bytes[i..];
    let (words, tail) = rest.as_chunks::<8>();
    for (j, w) in words.iter().enumerate() {
        let ws = le_0x20_lanes(u64::from_le_bytes(*w));
        // Whitespace lanes are the ones that are NOT stopping points; we stop
        // at the first lane that is not whitespace.
        let non_ws = !ws & HIGH;
        if non_ws != 0 {
            return i + j * 8 + first_lane(non_ws);
        }
    }
    i += words.len() * 8;
    for &b in tail {
        if b > 0x20 { break; }
        i += 1;
    }
    i
}

/// Safe core of [`swar_find_json_string_end`]: index of the terminating `"` of
/// a JSON string body starting at `pos`, honouring `\` escapes (the escaped
/// byte is skipped). An unescaped control byte (`< 0x20`) also stops the scan
/// Safe core of [`swar_find_json_string_end`]: index of the terminating `"` of
/// a JSON string body starting at `pos`, honouring `\` escapes (the escaped
/// byte is skipped). An unescaped control byte (`< 0x20`) also stops the scan
/// (malformed/unterminated string). Returns `bytes.len()` when neither exists.
pub fn find_json_string_end(bytes: &[u8], pos: usize) -> usize {
    let len = bytes.len();
    let mut i = pos.min(len);
    loop {
        let rest = &bytes[i..];
        let (words, tail) = rest.as_chunks::<8>();
        let mut stop: Option<usize> = None;
        for (j, w) in words.iter().enumerate() {
            let wl = u64::from_le_bytes(*w);
            let hit = eq_lanes(wl, b'"') | eq_lanes(wl, b'\\') | lt_0x20_lanes(wl);
            if hit != 0 {
                stop = Some(i + j * 8 + first_lane(hit));
                break;
            }
        }
        if stop.is_none() {
            for (k, &b) in tail.iter().enumerate() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    stop = Some(i + words.len() * 8 + k);
                    break;
                }
            }
        }
        if let Some(j) = stop {
            i = j;
        } else {
            return len;
        }
        match bytes[i] {
            b'"' => return i,
            c if c < 0x20 => return i,
            b'\\' => i = (i + 2).min(len), // escape pair; may straddle word edge
            _ => i += 1,
        }
        if i >= len {
            return len;
        }
    }
}

/// #479: skip ASCII whitespace (`<= 0x20`) from `pos`, 8 bytes per word.
/// Returns the first non-whitespace index (or `len`). Null `ptr`, negative
/// `len`/`pos` are clamped, never read.
#[no_mangle]
pub extern "C" fn swar_skip_ws(ptr: *const u8, len: i64, pos: i64) -> i64 {
    let len = len.max(0) as usize;
    let pos = pos.max(0) as usize;
    if ptr.is_null() {
        return pos.min(len) as i64;
    }
    // SAFETY: codegen's str ABI guarantees `ptr[..len]` is readable.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    skip_ws(bytes, pos) as i64
}

/// #479: end of a JSON string body starting at `pos` (the byte after the
/// opening quote): index of the closing `"`, or `len` if unterminated.
#[no_mangle]
pub extern "C" fn swar_find_json_string_end(ptr: *const u8, len: i64, pos: i64) -> i64 {
    let len = len.max(0) as usize;
    let pos = pos.max(0) as usize;
    if ptr.is_null() {
        return pos.min(len) as i64;
    }
    // SAFETY: as `swar_skip_ws`.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    find_json_string_end(bytes, pos) as i64
}

// ── #486 Small-string-optimised string ───────────────────────────────────────

/// Inline capacity: 23 body bytes + 1 tag/length byte = 24 bytes.
pub const SSO_INLINE_CAPACITY: usize = 23;
/// Tag byte value marking the heap layout (inline lengths are `0..=23`).
const HEAP_TAG: u8 = 0xFF;

/// #486: a 24-byte string that never allocates for bodies of `<= 23` bytes.
///
/// Layout: `tag` is the inline length (`0..=23`) or `HEAP_TAG`. Inline bodies
/// occupy `buf[..len]`; the heap layout stores a leaked `Box<str>`'s pointer
/// and length as bytes in `buf[0..16]`, reclaimed in `Drop`.
pub struct SsoStr {
    tag: u8,
    buf: [u8; SSO_INLINE_CAPACITY],
}

// SAFETY: the heap layout uniquely owns an immutable `str`; nothing is shared.
unsafe impl Send for SsoStr {}
unsafe impl Sync for SsoStr {}

impl SsoStr {
    /// Build from text, choosing the inline or heap layout.
    pub fn new(s: &str) -> Self {
        if s.len() <= SSO_INLINE_CAPACITY {
            let mut buf = [0u8; SSO_INLINE_CAPACITY];
            buf[..s.len()].copy_from_slice(s.as_bytes());
            Self {
                tag: s.len() as u8,
                buf,
            }
        } else {
            let boxed: Box<str> = s.into();
            let len = boxed.len();
            let ptr = Box::into_raw(boxed) as *mut u8 as usize;
            let mut buf = [0u8; SSO_INLINE_CAPACITY];
            buf[0..8].copy_from_slice(&(ptr as u64).to_ne_bytes());
            buf[8..16].copy_from_slice(&(len as u64).to_ne_bytes());
            Self { tag: HEAP_TAG, buf }
        }
    }

    /// `true` when the body lives inline (no heap allocation).
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.tag != HEAP_TAG
    }

    #[inline]
    fn heap_parts(&self) -> (*mut u8, usize) {
        // SAFETY: callers guarantee heap layout (tag == HEAP_TAG) and `buf` is in-bounds.
        let p = u64::from_ne_bytes(unsafe { std::ptr::read_unaligned(self.buf.as_ptr() as *const [u8; 8]) });
        let l = u64::from_ne_bytes(unsafe { std::ptr::read_unaligned(self.buf.as_ptr().add(8) as *const [u8; 8]) });
        (p as usize as *mut u8, l as usize)
    }

    /// The body.
    #[inline]
    pub fn as_str(&self) -> &str {
        if self.is_inline() {
            // SAFETY: `buf[..tag]` was copied from a `&str`, so it is UTF-8.
            unsafe { std::str::from_utf8_unchecked(&self.buf[..self.tag as usize]) }
        } else {
            let (ptr, len) = self.heap_parts();
            // SAFETY: `ptr`/`len` came from `Box::into_raw` of a `Box<str>` in
            // `new` and stay valid until `Drop`.
            unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) }
        }
    }

    /// Body length in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        if self.is_inline() {
            self.tag as usize
        } else {
            self.heap_parts().1
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for SsoStr {
    fn drop(&mut self) {
        if !self.is_inline() {
            let (ptr, len) = self.heap_parts();
            // SAFETY: reconstitutes the `Box<str>` leaked in `new`; `tag` is
            // reset so a (never-expected) double drop cannot free twice.
            unsafe {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len) as *mut str));
            }
            self.tag = 0;
        }
    }
}

impl Clone for SsoStr {
    fn clone(&self) -> Self {
        Self::new(self.as_str())
    }
}

impl Default for SsoStr {
    fn default() -> Self {
        Self::new("")
    }
}

impl std::fmt::Debug for SsoStr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl std::fmt::Display for SsoStr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl PartialEq for SsoStr {
    fn eq(&self, other: &Self) -> bool {
        if self.is_inline() && other.is_inline() {
            let (a, b) = (self.buf, other.buf);
            let (la, lb) = (self.tag as usize, other.tag as usize);
            if la != lb { return false; }
            // Branchless inline compare, 8-byte words then tail.
            let mut i = 0;
            while i + 8 <= la {
                let av = unsafe { std::ptr::read_unaligned(a.as_ptr().add(i) as *const u64) };
                let bv = unsafe { std::ptr::read_unaligned(b.as_ptr().add(i) as *const u64) };
                if av != bv { return false; }
                i += 8;
            }
            &a[i..la] == &b[i..la]
        } else {
            self.as_str() == other.as_str()
        }
    }
}
impl Eq for SsoStr {}

impl Hash for SsoStr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}

impl std::ops::Deref for SsoStr {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl From<&str> for SsoStr {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

// ── #481 SwissTable-style open-addressed map ─────────────────────────────────

/// Slots per probe group.
const GROUP: usize = 16;
const EMPTY: u8 = 0xFF;
const TOMB: u8 = 0xFE;

/// A small multiply-fold hasher (FxHash family + a SplitMix finaliser so the
/// top 7 bits used for `h2` and the low bits used for the slot are both mixed).
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let chunks = bytes.as_chunks::<8>();
        for c in chunks.0 {
            let mut b = [0u8; 8];
            b.copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(b));
        }
        let rem = chunks.1;
        if !rem.is_empty() {
            let mut b = [0u8; 8];
            b[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(b) ^ ((rem.len() as u64) << 56));
        }
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn write_i64(&mut self, x: i64) {
        self.write_u64(x as u64)
    }
    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.write_u64(x as u64)
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64)
    }
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
}

#[inline]
fn hash_of<K: Hash + ?Sized>(k: &K) -> u64 {
    let mut h = FastHasher::default();
    k.hash(&mut h);
    h.finish()
}

/// `h2`: the top 7 bits of the hash (`0..=0x7F`), which can never alias the
/// `EMPTY`/`TOMB` sentinels (both have the high bit set).
#[inline]
fn h2(h: u64) -> u8 {
    (h >> 57) as u8
}

/// Bitmask (bit `i` = slot `i` of the group) of control bytes equal to `tag`.
#[inline]
fn group_match(ctrl: &[u8], base: usize, tag: u8) -> u32 {
    group_mask(ctrl, base, |w| eq_lanes(w, tag))
}

/// Bitmask of `EMPTY` slots in the group.
#[inline]
fn group_empty(ctrl: &[u8], base: usize) -> u32 {
    group_mask(ctrl, base, |w| eq_lanes(w, EMPTY))
}

/// Bitmask of `EMPTY` or `TOMB` slots (both are `>= 0xFE`: high bit and low
/// bits `111_111x`) — the slots an insert may claim.
#[inline]
fn group_free(ctrl: &[u8], base: usize) -> u32 {
    group_mask(ctrl, base, |w| eq_lanes(w, EMPTY) | eq_lanes(w, TOMB))
}

#[inline]
fn group_mask(ctrl: &[u8], base: usize, f: impl Fn(u64) -> u64) -> u32 {
    // SAFETY: callers guarantee `base + 16 <= ctrl.len()`.
    let mut m = 0u32;
    for half in 0..2 {
        let w = unsafe { std::ptr::read_unaligned(ctrl.as_ptr().add(base + half * 8) as *const [u8; 8]) };
        let lanes = f(u64::from_le_bytes(w));
        // Gather the 0x80-per-lane flags into one bit per lane.
        let bits = ((lanes >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32;
        m |= bits << (half * 8);
    }
    m
}

/// A SwissTable-style flat hash map: control bytes + parallel slot array, open
/// addressing, linear probing by 16-slot group. Works for any `K: Hash + Eq`
/// (`i64` ids and `String`/`SsoStr` keys alike).
///
/// Tombstones keep probe chains intact. The table is kept at most 7/8 full
/// (occupied + tombstones), which guarantees every probe terminates at an
/// `EMPTY` slot; when pressure is mostly tombstones it rehashes in place.
#[derive(Clone)]
pub struct FastHashMap<K, V> {
    ctrl: Vec<u8>,
    slots: Vec<Option<(K, V)>>,
    len: usize,
    /// Occupied + tombstoned slots.
    used: usize,
}

enum Probe {
    Found(usize),
    /// Where the key would be inserted.
    Vacant(usize),
}

impl<K: Hash + Eq, V> Default for FastHashMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Hash + Eq, V> FastHashMap<K, V> {
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Capacity is rounded up to a power of two `>= GROUP` that holds `n`
    /// entries under the 7/8 load limit.
    pub fn with_capacity(n: usize) -> Self {
        let want = n.saturating_mul(8) / 7 + 1;
        let cap = want.max(GROUP).next_power_of_two();
        Self {
            ctrl: vec![EMPTY; cap],
            slots: (0..cap).map(|_| None).collect(),
            len: 0,
            used: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn mask(&self) -> usize {
        self.ctrl.len() - 1
    }

    fn probe<Q>(&self, k: &Q, h: u64) -> Probe
    where
        K: std::borrow::Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let tag = h2(h);
        let start = (h as usize) & self.mask() & !(GROUP - 1);
        let mut base = start;
        let mut vacant: Option<usize> = None;
        loop {
            let mut m = group_match(&self.ctrl, base, tag);
            while m != 0 {
                let i = base + m.trailing_zeros() as usize;
                if let Some((ek, _)) = &self.slots[i] {
                    if ek.borrow() == k {
                        return Probe::Found(i);
                    }
                }
                m &= m - 1;
            }
            if vacant.is_none() {
                let f = group_free(&self.ctrl, base);
                if f != 0 {
                    vacant = Some(base + f.trailing_zeros() as usize);
                }
            }
            if group_empty(&self.ctrl, base) != 0 {
                // An EMPTY ends the probe chain: the key is absent.
                return Probe::Vacant(vacant.expect("group with EMPTY has a free slot"));
            }
            base = (base + GROUP) & self.mask();
            if base == start {
                // Unreachable under the 7/8 load limit; be total anyway.
                return Probe::Vacant(vacant.unwrap_or(start));
            }
        }
    }

    /// Insert or overwrite, returning the previous value.
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        let h = hash_of(&k);
        if let Probe::Found(i) = self.probe(&k, h) {
            return self.slots[i].as_mut().map(|s| std::mem::replace(&mut s.1, v));
        }
        if self.used + 1 > self.ctrl.len() / 8 * 7 {
            self.rehash();
        }
        // Re-probe: a rehash moved every slot.
        let i = match self.probe(&k, h) {
            Probe::Vacant(i) | Probe::Found(i) => i,
        };
        if self.ctrl[i] == EMPTY {
            self.used += 1;
        }
        self.ctrl[i] = h2(h);
        self.slots[i] = Some((k, v));
        self.len += 1;
        None
    }

    pub fn get<Q>(&self, k: &Q) -> Option<&V>
    where
        K: std::borrow::Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        match self.probe(k, hash_of(k)) {
            Probe::Found(i) => self.slots[i].as_ref().map(|s| &s.1),
            Probe::Vacant(_) => None,
        }
    }

    pub fn contains_key<Q>(&self, k: &Q) -> bool
    where
        K: std::borrow::Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.get(k).is_some()
    }

    /// Remove `k`, leaving a tombstone so probe chains survive.
    pub fn remove<Q>(&mut self, k: &Q) -> Option<V>
    where
        K: std::borrow::Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        match self.probe(k, hash_of(k)) {
            Probe::Found(i) => {
                self.ctrl[i] = TOMB;
                self.len -= 1;
                self.slots[i].take().map(|s| s.1)
            }
            Probe::Vacant(_) => None,
        }
    }

    /// Live `(key, value)` pairs in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> + '_ {
        self.slots.iter().filter_map(|s| s.as_ref().map(|(k, v)| (k, v)))
    }

    /// Rebuild the table: double it when it is genuinely full, keep the size
    /// when the pressure is mostly tombstones. Either way tombstones vanish.
    fn rehash(&mut self) {
        let cap = if self.len >= self.ctrl.len() / 2 {
            self.ctrl.len() * 2
        } else {
            self.ctrl.len()
        };
        let old = std::mem::replace(&mut self.slots, (0..cap).map(|_| None).collect());
        self.ctrl = vec![EMPTY; cap];
        self.len = 0;
        self.used = 0;
        for (k, v) in old.into_iter().flatten() {
            let h = hash_of(&k);
            let i = match self.probe(&k, h) {
                Probe::Vacant(i) | Probe::Found(i) => i,
            };
            self.ctrl[i] = h2(h);
            self.slots[i] = Some((k, v));
            self.len += 1;
            self.used += 1;
        }
    }
}

/// #481: new `i64 -> i64` table for codegen; free with [`fast_map_free`].
#[no_mangle]
pub extern "C" fn fast_map_new() -> *mut FastHashMap<i64, i64> {
    Box::into_raw(Box::new(FastHashMap::new()))
}

/// #481: insert; returns `1` when `key` was new, `0` when it overwrote.
#[no_mangle]
pub extern "C" fn fast_map_insert(t: *mut FastHashMap<i64, i64>, key: i64, value: i64) -> i64 {
    if t.is_null() {
        return 0;
    }
    // SAFETY: `t` came from `fast_map_new` and is not aliased by codegen.
    i64::from(unsafe { (*t).insert(key, value) }.is_none())
}

/// #481: value for `key`, or `missing` when absent.
#[no_mangle]
pub extern "C" fn fast_map_get(t: *const FastHashMap<i64, i64>, key: i64, missing: i64) -> i64 {
    if t.is_null() {
        return missing;
    }
    // SAFETY: as `fast_map_insert`.
    unsafe { (*t).get(&key).copied().unwrap_or(missing) }
}

/// #481: remove `key`; returns `1` when it was present.
#[no_mangle]
pub extern "C" fn fast_map_remove(t: *mut FastHashMap<i64, i64>, key: i64) -> i64 {
    if t.is_null() {
        return 0;
    }
    // SAFETY: as `fast_map_insert`.
    i64::from(unsafe { (*t).remove(&key) }.is_some())
}

/// #481: live entry count.
#[no_mangle]
pub extern "C" fn fast_map_len(t: *const FastHashMap<i64, i64>) -> i64 {
    if t.is_null() {
        return 0;
    }
    // SAFETY: as `fast_map_insert`.
    unsafe { (*t).len() as i64 }
}

/// #481: free a table made by [`fast_map_new`].
#[no_mangle]
pub extern "C" fn fast_map_free(t: *mut FastHashMap<i64, i64>) {
    if !t.is_null() {
        // SAFETY: `t` came from `Box::into_raw` in `fast_map_new`.
        drop(unsafe { Box::from_raw(t) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_skip_ws(b: &[u8], pos: usize) -> usize {
        let mut i = pos.min(b.len());
        while i < b.len() && b[i] <= 0x20 {
            i += 1;
        }
        i
    }

    fn scalar_string_end(b: &[u8], pos: usize) -> usize {
        let mut i = pos.min(b.len());
        while i < b.len() {
            match b[i] {
                b'"' => return i,
                c if c < 0x20 => return i,
                b'\\' => i += 2,
                _ => i += 1,
            }
        }
        b.len()
    }

    /// Deterministic xorshift so the property tests need no `rand` dep.
    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn skip_ws_basic_and_word_boundaries() {
        assert_eq!(skip_ws(b"", 0), 0);
        assert_eq!(skip_ws(b"   x", 0), 3);
        assert_eq!(skip_ws(b"x", 0), 0);
        assert_eq!(skip_ws(b"        ", 0), 8);
        for n in 0..40 {
            let mut v = vec![b' '; n];
            v.push(b'a');
            v.extend_from_slice(b"   tail");
            assert_eq!(skip_ws(&v, 0), n, "n={n}");
        }
        assert_eq!(skip_ws(b"a  b", 99), 4); // pos past the end clamps
        assert_eq!(skip_ws(b"\t\n\r \x01\x20z", 0), 6);
    }

    #[test]
    fn skip_ws_matches_scalar_on_random_bytes() {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        for _ in 0..2000 {
            let n = (rng(&mut s) % 70) as usize;
            let v: Vec<u8> = (0..n)
                .map(|_| match rng(&mut s) % 4 {
                    0 => b' ',
                    1 => (rng(&mut s) % 0x21) as u8,
                    2 => 0x21 + (rng(&mut s) % 0x5E) as u8,
                    _ => (rng(&mut s) & 0xFF) as u8,
                })
                .collect();
            let pos = (rng(&mut s) % (n as u64 + 1)) as usize;
            assert_eq!(skip_ws(&v, pos), scalar_skip_ws(&v, pos), "{v:?} @ {pos}");
        }
    }

    #[test]
    fn le_0x20_lanes_is_exact_for_every_byte() {
        for b in 0u16..=255 {
            let b = b as u8;
            let w = u64::from_le_bytes([b, b ^ 0x55, b, 0x41, b, 0x20, 0x21, 0x1F]);
            let flagged = le_0x20_lanes(w);
            for (lane, byte) in w.to_le_bytes().iter().enumerate() {
                let got = (flagged >> (lane * 8)) & 0x80 != 0;
                assert_eq!(got, *byte <= 0x20, "byte {byte:#x} lane {lane}");
            }
        }
    }

    #[test]
    fn json_string_end_finds_quote_escape_and_control() {
        assert_eq!(find_json_string_end(b"abc\"rest", 0), 3);
        assert_eq!(find_json_string_end(b"\"", 0), 0);
        assert_eq!(find_json_string_end(b"abc", 0), 3); // unterminated
        assert_eq!(find_json_string_end(b"a\\\"b\"x", 0), 4); // \" is skipped
        assert_eq!(find_json_string_end(b"a\\\\\"x", 0), 3); // \\ then quote
        assert_eq!(find_json_string_end(b"ab\ncd\"", 0), 2); // raw control stops
        // An escape pair straddling the 8-byte word boundary.
        let s = b"1234567\\\"89\"";
        assert_eq!(find_json_string_end(s, 0), 11);
        // Long clean body, quote far past several words.
        let mut long = vec![b'x'; 100];
        long.push(b'"');
        assert_eq!(find_json_string_end(&long, 0), 100);
        assert_eq!(find_json_string_end(&long, 100), 100);
    }

    #[test]
    fn json_string_end_matches_scalar_on_random_bytes() {
        let mut s = 0xDEAD_BEEF_CAFE_F00Du64;
        for _ in 0..3000 {
            let n = (rng(&mut s) % 70) as usize;
            let v: Vec<u8> = (0..n)
                .map(|_| match rng(&mut s) % 8 {
                    0 => b'"',
                    1 => b'\\',
                    2 => (rng(&mut s) % 0x20) as u8,
                    3 => (rng(&mut s) & 0xFF) as u8,
                    _ => b'a' + (rng(&mut s) % 26) as u8,
                })
                .collect();
            let pos = (rng(&mut s) % (n as u64 + 1)) as usize;
            assert_eq!(
                find_json_string_end(&v, pos),
                scalar_string_end(&v, pos),
                "{v:?} @ {pos}"
            );
        }
    }

    #[test]
    fn ffi_scanners_clamp_null_and_negative_args() {
        let buf = b"  \t x\"";
        assert_eq!(swar_skip_ws(buf.as_ptr(), buf.len() as i64, 0), 4);
        assert_eq!(swar_skip_ws(buf.as_ptr(), buf.len() as i64, -5), 4);
        assert_eq!(swar_skip_ws(std::ptr::null(), 10, 3), 3);
        assert_eq!(swar_skip_ws(buf.as_ptr(), -1, 0), 0);
        assert_eq!(swar_find_json_string_end(buf.as_ptr(), buf.len() as i64, 4), 5);
        assert_eq!(swar_find_json_string_end(std::ptr::null(), 4, 9), 4);
    }

    #[test]
    fn sso_is_24_bytes_and_inline_up_to_23() {
        assert_eq!(std::mem::size_of::<SsoStr>(), 24);
        for n in 0..=SSO_INLINE_CAPACITY {
            let text = "a".repeat(n);
            let s = SsoStr::new(&text);
            assert!(s.is_inline(), "n={n}");
            assert_eq!(s.len(), n);
            assert_eq!(s.as_str(), text);
        }
        let s23 = SsoStr::new(&"é".repeat(11)); // 22 bytes, multibyte
        assert!(s23.is_inline());
        assert_eq!(s23.as_str(), "é".repeat(11));
    }

    #[test]
    fn sso_spills_to_heap_above_23_bytes() {
        let text = "b".repeat(24);
        let s = SsoStr::new(&text);
        assert!(!s.is_inline());
        assert_eq!(s.len(), 24);
        assert_eq!(s.as_str(), text);
        let long = "héllo wörld ".repeat(20);
        let s = SsoStr::new(&long);
        assert!(!s.is_inline());
        assert_eq!(&*s, long.as_str());
        assert!(!s.is_empty());
    }

    #[test]
    fn sso_clone_eq_hash_and_default() {
        let a = SsoStr::new("short");
        let b = a.clone();
        assert_eq!(a, b);
        let big = SsoStr::new(&"z".repeat(64));
        let big2 = big.clone();
        assert_eq!(big, big2);
        assert_ne!(a, big);
        assert!(SsoStr::default().is_empty() && SsoStr::default().is_inline());
        assert_eq!(hash_of(&a), hash_of("short"));
        assert_eq!(format!("{a}/{a:?}"), "short/\"short\"");
        // Drop of many heap strings must not double-free or leak-crash.
        let v: Vec<SsoStr> = (0..100).map(|i| SsoStr::new(&format!("{i:040}"))).collect();
        assert!(v.iter().all(|s| !s.is_inline()));
        drop(v);
    }

    #[test]
    fn map_i64_insert_get_remove_len() {
        let mut m: FastHashMap<i64, i64> = FastHashMap::new();
        assert!(m.is_empty());
        assert_eq!(m.insert(1, 10), None);
        assert_eq!(m.insert(1, 11), Some(10));
        assert_eq!(m.len(), 1);
        assert_eq!(m.get(&1), Some(&11));
        assert_eq!(m.get(&2), None);
        assert_eq!(m.remove(&1), Some(11));
        assert_eq!(m.remove(&1), None);
        assert!(m.is_empty());
        assert!(!m.contains_key(&1));
    }

    #[test]
    fn map_grows_and_matches_std_hashmap() {
        let mut m: FastHashMap<i64, i64> = FastHashMap::new();
        let mut r = std::collections::HashMap::new();
        let mut s = 0x0BAD_C0DE_1234_5678u64;
        for step in 0..20_000 {
            let k = (rng(&mut s) % 3000) as i64 - 1500;
            match rng(&mut s) % 3 {
                0 | 1 => assert_eq!(m.insert(k, step), r.insert(k, step)),
                _ => assert_eq!(m.remove(&k), r.remove(&k)),
            }
            assert_eq!(m.len(), r.len());
        }
        for (k, v) in &r {
            assert_eq!(m.get(k), Some(v));
        }
        assert_eq!(m.iter().count(), r.len());
    }

    #[test]
    fn map_tombstone_churn_does_not_grow_without_bound() {
        let mut m: FastHashMap<i64, i64> = FastHashMap::new();
        for i in 0..100_000i64 {
            m.insert(i, i);
            assert_eq!(m.remove(&i), Some(i));
        }
        assert!(m.is_empty());
        assert!(m.ctrl.len() <= 32, "cap {} after churn", m.ctrl.len());
        // Probe chains survive deletes: colliding neighbours stay reachable.
        for i in 0..200 {
            m.insert(i, i * 2);
        }
        for i in (0..200).step_by(2) {
            m.remove(&i);
        }
        for i in 0..200 {
            assert_eq!(m.get(&i).copied(), (i % 2 == 1).then_some(i * 2), "{i}");
        }
    }

    #[test]
    fn map_string_and_sso_keys() {
        let mut m: FastHashMap<String, usize> = FastHashMap::with_capacity(4);
        for i in 0..500 {
            m.insert(format!("key-{i}"), i);
        }
        assert_eq!(m.len(), 500);
        assert_eq!(m.get("key-123"), Some(&123)); // &str lookup via Borrow
        assert_eq!(m.remove("key-123"), Some(123));
        assert_eq!(m.get("key-123"), None);

        let mut s: FastHashMap<SsoStr, i64> = FastHashMap::new();
        s.insert(SsoStr::new("tiny"), 1);
        s.insert(SsoStr::new(&"long-".repeat(10)), 2);
        assert_eq!(s.get(&SsoStr::new("tiny")), Some(&1));
        assert_eq!(s.get(&SsoStr::new(&"long-".repeat(10))), Some(&2));
    }

    #[test]
    fn group_masks_are_exact() {
        let mut ctrl = vec![EMPTY; 16];
        ctrl[0] = 5;
        ctrl[7] = 5;
        ctrl[8] = 5;
        ctrl[15] = TOMB;
        ctrl[3] = 0x7F;
        assert_eq!(group_match(&ctrl, 0, 5), 1 | 1 << 7 | 1 << 8);
        assert_eq!(group_match(&ctrl, 0, 0x7F), 1 << 3);
        let empty = group_empty(&ctrl, 0);
        assert_eq!(empty & 1, 0);
        assert_eq!(empty & (1 << 15), 0);
        assert_ne!(empty & (1 << 1), 0);
        assert_ne!(group_free(&ctrl, 0) & (1 << 15), 0);
    }

    #[test]
    fn ffi_map_round_trip() {
        let t = fast_map_new();
        assert_eq!(fast_map_insert(t, 7, 70), 1);
        assert_eq!(fast_map_insert(t, 7, 71), 0);
        assert_eq!(fast_map_get(t, 7, -1), 71);
        assert_eq!(fast_map_get(t, 8, -1), -1);
        assert_eq!(fast_map_len(t), 1);
        assert_eq!(fast_map_remove(t, 7), 1);
        assert_eq!(fast_map_remove(t, 7), 0);
        assert_eq!(fast_map_len(t), 0);
        fast_map_free(t);
        assert_eq!(fast_map_len(std::ptr::null()), 0);
        fast_map_free(std::ptr::null_mut());
    }

    // ── #506/#507 differential equivalence + micro-benchmark ──────────────

    /// Naive scalar reference for the string scanner (simple byte loop).
    fn scalar_ref_skip_ws(b: &[u8], pos: usize) -> usize {
        let mut i = pos.min(b.len());
        while i < b.len() && b[i] <= 0x20 { i += 1; }
        i
    }
    fn scalar_ref_string_end(b: &[u8], pos: usize) -> usize {
        let mut i = pos.min(b.len());
        while i < b.len() {
            match b[i] {
                b'"' => return i,
                c if c < 0x20 => return i,
                b'\\' => i += 2,
                _ => i += 1,
            }
        }
        b.len()
    }

    fn gen_edge_bytes(rng_state: &mut u64, len: usize) -> Vec<u8> {
        let alphabet: &[u8] = &[b' ', b'\t', b'\n', b'\r', 0x00, 0x1F, 0x20, 0x21, b'a', b'\"', b'\\', 0x7F, 0x80, 0xC3, 0xA9, 0xFF];
        (0..len).map(|_| alphabet[(rng(rng_state) as usize) % alphabet.len()]).collect()
    }

    #[test]
    fn differential_scanners_edge_cases() {
        let mut s = 0x2024_5066_0A11_11A1u64;
        // Sizes 0..64 plus unaligned slices.
        let mut cases: Vec<(Vec<u8>, usize)> = Vec::new();
        for len in 0..=64usize {
            cases.push((gen_edge_bytes(&mut s, len), 0));
            cases.push((gen_edge_bytes(&mut s, len), len / 2));
            cases.push((gen_edge_bytes(&mut s, len), len));
        }
        // Unaligned slices: take offset slices of a 128-byte buffer.
        let base: Vec<u8> = (0..128).map(|i| [b' ', b'\t', b'x', b'\"', b'\\', 0x1F, 0x80, 0xC3][i % 8]).collect();
        for off in 0..=8usize {
            for len in [0usize, 1, 7, 8, 9, 15, 16, 33] {
                if off + len <= base.len() {
                    cases.push((base[off..off + len].to_vec(), 0));
                }
            }
        }
        for (v, pos) in cases {
            assert_eq!(skip_ws(&v, pos), scalar_ref_skip_ws(&v, pos), "ws {v:?} @{pos}");
            assert_eq!(find_json_string_end(&v, pos), scalar_ref_string_end(&v, pos), "str {v:?} @{pos}");
        }
    }

    #[test]
    fn differential_sso_and_map_quick() {
        let mut s = 0xABCD_EFEF_0011_2233u64;
        // SsoStr across inline/heap boundary incl. multibyte UTF-8.
        for n in 0..=40usize {
            let text = "é".repeat(n / 2) + &"x".repeat(n % 2);
            let s_sso = SsoStr::new(&text);
            assert_eq!(s_sso.as_str(), text.as_str());
            assert_eq!(s_sso.len(), text.len());
            assert_eq!(s_sso.is_inline(), text.len() <= SSO_INLINE_CAPACITY);
            assert_eq!(s_sso, SsoStr::new(&text));
        }
        // FastHashMap: hash collisions via same-bucket ids (via SplitMix-ish).
        let mut m: FastHashMap<u64, u64> = FastHashMap::new();
        let mut std_map: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
        for i in 0..5000u64 {
            let k = (rng(&mut s) % 17) ^ (i as u64 & 0); // heavy collisions
            let v = rng(&mut s);
            assert_eq!(m.insert(k, v), std_map.insert(k, v));
        }
        for k in 0..17u64 {
            assert_eq!(m.get(&k).copied(), std_map.get(&k).copied());
        }
        for k in 0..17u64 {
            let _ = m.remove(&k);
        }
        assert!(m.is_empty());
    }

    #[test]
    fn micro_bench_correctness_smoke() {
        // Correctness-only smoke (not a timing assertion): verify the optimized
        // paths stay exact on a representative workload.
        let mut s = 0xFEED_FACE_1234_5678u64;
        let big: Vec<u8> = (0..10_000).map(|_| [b' ', b'\t', b'x', b'\x01', 0xFF][(rng(&mut s) as usize) % 5]).collect();
        let mut m: FastHashMap<i64, i64> = FastHashMap::new();
        for i in 0..5000i64 {
            m.insert((rng(&mut s) % 100) as i64, i);
        }
        let mut hits = 0usize;
        for _i in 0..5000i64 {
            if m.get(&((rng(&mut s) % 100) as i64)).is_some() { hits += 1; }
        }
        // Smoke: hits can be anything; loop must not hang or panic and all scanners work.
        assert_eq!(skip_ws(&big, 0), scalar_ref_skip_ws(&big, 0));
        assert_eq!(find_json_string_end(&big, 0), scalar_ref_string_end(&big, 0));
        assert!(m.len() <= 5000);
        let _ = hits;
    }
}
