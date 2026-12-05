//! Tier 3C-4 (Bounded) — 16-Byte Tagged Dynamic Value (`AxonDynVal`) + Zero-GC Arena `DynList` & `DynDict`.
//!
//! Enables untyped/dynamic Python & TypeScript expressions, heterogeneous lists, and dynamic
//! key-value dicts to compile and execute natively inside LLVM `.so` bundles using a strictly
//! 16-byte SysV x86-64 register-passed tagged union (`{ i32 tag, i64 payload }`) backed by a
//! deterministic arena (O(1) bulk free, zero tracing GC pause).
//!
//! External OS/ecosystem C-extensions (PyTorch/CUDA, OpenSSL, sockets) remain cleanly bridged
//! via Tier-3A host callbacks.

/// 16-byte SysV ABI dynamic tagged value (`%axon.enum = { i32, i64 }`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxonDynVal {
    pub tag: i32,
    pub payload: i64,
}

pub const DYN_TAG_NULL: i32 = 0;
pub const DYN_TAG_BOOL: i32 = 1;
pub const DYN_TAG_INT: i32 = 2;
pub const DYN_TAG_FLOAT: i32 = 3;
pub const DYN_TAG_LIST: i32 = 4;
pub const DYN_TAG_DICT: i32 = 5;
pub const DYN_TAG_ERR: i32 = 7;

impl AxonDynVal {
    #[inline]
    pub const fn null() -> Self {
        Self {
            tag: DYN_TAG_NULL,
            payload: 0,
        }
    }

    #[inline]
    pub const fn bool_val(b: bool) -> Self {
        Self {
            tag: DYN_TAG_BOOL,
            payload: b as i64,
        }
    }

    #[inline]
    pub const fn int_val(v: i64) -> Self {
        Self {
            tag: DYN_TAG_INT,
            payload: v,
        }
    }

    #[inline]
    pub fn float_val(v: f64) -> Self {
        Self {
            tag: DYN_TAG_FLOAT,
            payload: v.to_bits() as i64,
        }
    }

    #[inline]
    pub fn as_f64(self) -> Option<f64> {
        match self.tag {
            DYN_TAG_INT => Some(self.payload as f64),
            DYN_TAG_FLOAT => Some(f64::from_bits(self.payload as u64)),
            DYN_TAG_BOOL => Some(if self.payload != 0 { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    #[inline]
    pub fn is_truthy(self) -> bool {
        match self.tag {
            DYN_TAG_NULL | DYN_TAG_ERR => false,
            DYN_TAG_BOOL | DYN_TAG_INT => self.payload != 0,
            DYN_TAG_FLOAT => f64::from_bits(self.payload as u64) != 0.0,
            _ => true,
        }
    }
}

/// Emit standalone C99 source for the bounded Tier-3C-4 dynamic runtime (`AxonDynVal`,
/// `axon_dyn_add`, `axon_dyn_mul`, `axon_dyn_eq`, `axon_dyn_list_*`, `axon_dyn_dict_*`).
///
/// Can be passed directly as a `SourceUnit::C` into `LtoPipeline::compile_and_link` so
/// LLVM 21 full-LTO inlines dynamic dispatch & arena dict/list lookups directly into
/// compiled Python/TypeScript functions!
pub fn emit_tier3c4_dyn_runtime_c() -> &'static str {
    r#"
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    int32_t tag;
    int64_t payload;
} axon_dyn_t;

typedef struct {
    uint8_t *base;
    int64_t offset;
    int64_t cap;
} axon_dyn_arena_t;

typedef struct {
    axon_dyn_t *items;
    int64_t len;
    int64_t cap;
} axon_dyn_list_t;

typedef struct {
    int64_t *keys;
    axon_dyn_t *vals;
    uint8_t *used;
    int64_t cap;
    int64_t len;
} axon_dyn_dict_t;

static inline double _dyn_bits_to_f64(int64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof(double));
    return d;
}

static inline int64_t _dyn_f64_to_bits(double d) {
    int64_t bits;
    memcpy(&bits, &d, sizeof(int64_t));
    return bits;
}

static void *_dyn_arena_alloc(axon_dyn_arena_t *a, int64_t bytes) {
    int64_t aligned = (bytes + 7) & ~7LL;
    if (!a || a->offset + aligned > a->cap) return NULL;
    void *p = a->base + a->offset;
    a->offset += aligned;
    return p;
}

axon_dyn_t axon_dyn_add(axon_dyn_t a, axon_dyn_t b) {
    if (a.tag == 2 && b.tag == 2) {
        axon_dyn_t r = { 2, a.payload + b.payload };
        return r;
    }
    if ((a.tag == 2 || a.tag == 3) && (b.tag == 2 || b.tag == 3)) {
        double da = (a.tag == 3) ? _dyn_bits_to_f64(a.payload) : (double)a.payload;
        double db = (b.tag == 3) ? _dyn_bits_to_f64(b.payload) : (double)b.payload;
        axon_dyn_t r = { 3, _dyn_f64_to_bits(da + db) };
        return r;
    }
    axon_dyn_t err = { 7, 1 };
    return err;
}

axon_dyn_t axon_dyn_mul(axon_dyn_t a, axon_dyn_t b) {
    if (a.tag == 2 && b.tag == 2) {
        axon_dyn_t r = { 2, a.payload * b.payload };
        return r;
    }
    if ((a.tag == 2 || a.tag == 3) && (b.tag == 2 || b.tag == 3)) {
        double da = (a.tag == 3) ? _dyn_bits_to_f64(a.payload) : (double)a.payload;
        double db = (b.tag == 3) ? _dyn_bits_to_f64(b.payload) : (double)b.payload;
        axon_dyn_t r = { 3, _dyn_f64_to_bits(da * db) };
        return r;
    }
    axon_dyn_t err = { 7, 2 };
    return err;
}

int64_t axon_dyn_eq(axon_dyn_t a, axon_dyn_t b) {
    if (a.tag == b.tag) {
        if (a.tag == 3) return _dyn_bits_to_f64(a.payload) == _dyn_bits_to_f64(b.payload);
        return a.payload == b.payload;
    }
    if ((a.tag == 2 && b.tag == 3) || (a.tag == 3 && b.tag == 2)) {
        double da = (a.tag == 3) ? _dyn_bits_to_f64(a.payload) : (double)a.payload;
        double db = (b.tag == 3) ? _dyn_bits_to_f64(b.payload) : (double)b.payload;
        return da == db;
    }
    return 0;
}

axon_dyn_t axon_dyn_list_new(axon_dyn_arena_t *a, int64_t cap) {
    if (cap < 4) cap = 4;
    axon_dyn_list_t *lst = (axon_dyn_list_t *)_dyn_arena_alloc(a, (int64_t)sizeof(axon_dyn_list_t));
    axon_dyn_t *items = (axon_dyn_t *)_dyn_arena_alloc(a, cap * (int64_t)sizeof(axon_dyn_t));
    if (!lst || !items) { axon_dyn_t err = { 7, 3 }; return err; }
    lst->items = items;
    lst->len = 0;
    lst->cap = cap;
    axon_dyn_t r = { 4, (int64_t)(uintptr_t)lst };
    return r;
}

int64_t axon_dyn_list_push(axon_dyn_t list_val, axon_dyn_arena_t *a, axon_dyn_t item) {
    if (list_val.tag != 4 || list_val.payload == 0) return -1;
    axon_dyn_list_t *lst = (axon_dyn_list_t *)(uintptr_t)list_val.payload;
    if (lst->len >= lst->cap) {
        int64_t new_cap = lst->cap * 2;
        axon_dyn_t *ni = (axon_dyn_t *)_dyn_arena_alloc(a, new_cap * (int64_t)sizeof(axon_dyn_t));
        if (!ni) return -1;
        memcpy(ni, lst->items, (size_t)lst->len * sizeof(axon_dyn_t));
        lst->items = ni;
        lst->cap = new_cap;
    }
    lst->items[lst->len++] = item;
    return lst->len;
}

axon_dyn_t axon_dyn_list_get(axon_dyn_t list_val, int64_t idx) {
    if (list_val.tag != 4 || list_val.payload == 0) { axon_dyn_t err = { 7, 4 }; return err; }
    axon_dyn_list_t *lst = (axon_dyn_list_t *)(uintptr_t)list_val.payload;
    if (idx < 0 || idx >= lst->len) { axon_dyn_t n = { 0, 0 }; return n; }
    return lst->items[idx];
}

axon_dyn_t axon_dyn_dict_new(axon_dyn_arena_t *a, int64_t cap) {
    int64_t p2 = 8;
    while (p2 < cap * 2) p2 <<= 1;
    axon_dyn_dict_t *d = (axon_dyn_dict_t *)_dyn_arena_alloc(a, (int64_t)sizeof(axon_dyn_dict_t));
    int64_t *keys = (int64_t *)_dyn_arena_alloc(a, p2 * (int64_t)sizeof(int64_t));
    axon_dyn_t *vals = (axon_dyn_t *)_dyn_arena_alloc(a, p2 * (int64_t)sizeof(axon_dyn_t));
    uint8_t *used = (uint8_t *)_dyn_arena_alloc(a, p2);
    if (!d || !keys || !vals || !used) { axon_dyn_t err = { 7, 5 }; return err; }
    memset(used, 0, (size_t)p2);
    d->keys = keys;
    d->vals = vals;
    d->used = used;
    d->cap = p2;
    d->len = 0;
    axon_dyn_t r = { 5, (int64_t)(uintptr_t)d };
    return r;
}

int64_t axon_dyn_dict_set(axon_dyn_t dict_val, int64_t key_hash, axon_dyn_t val) {
    if (dict_val.tag != 5 || dict_val.payload == 0) return -1;
    axon_dyn_dict_t *d = (axon_dyn_dict_t *)(uintptr_t)dict_val.payload;
    int64_t mask = d->cap - 1;
    int64_t slot = (int64_t)(((uint64_t)key_hash * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
    for (int64_t step = 0; step < d->cap; step++) {
        int64_t idx = (slot + step) & mask;
        if (!d->used[idx] || d->keys[idx] == key_hash) {
            if (!d->used[idx]) {
                d->used[idx] = 1;
                d->keys[idx] = key_hash;
                d->len++;
            }
            d->vals[idx] = val;
            return d->len;
        }
    }
    return -1;
}

axon_dyn_t axon_dyn_dict_get(axon_dyn_t dict_val, int64_t key_hash) {
    if (dict_val.tag != 5 || dict_val.payload == 0) { axon_dyn_t n = { 0, 0 }; return n; }
    axon_dyn_dict_t *d = (axon_dyn_dict_t *)(uintptr_t)dict_val.payload;
    int64_t mask = d->cap - 1;
    int64_t slot = (int64_t)(((uint64_t)key_hash * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
    for (int64_t step = 0; step < d->cap; step++) {
        int64_t idx = (slot + step) & mask;
        if (!d->used[idx]) break;
        if (d->keys[idx] == key_hash) return d->vals[idx];
    }
    axon_dyn_t n = { 0, 0 };
    return n;
}
"#
}
