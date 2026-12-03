//! Axon runtime library — channel and concurrency primitives.
//!
//! Compiled as a static library and linked into every Axon binary.  All
//! exported symbols use C linkage so the LLVM-emitted code can call them
//! directly by name.
//!
//! Channel implementation: a bounded MPSC/MPMC queue backed by a
//! `Mutex<VecDeque<i64>>` + two `Condvar`s (one for senders, one for receivers).
//! All channel values are `i64`; the codegen is responsible for casting other
//! integer types through `i64`.
//!
//! ## Lint posture (BUG_HUNT #35)
//!
//! Every `#[no_mangle] pub extern "C"` symbol here is a **codegen-emitted-IR
//! entry point**: the LLVM backend synthesizes the call, and the pointer/length
//! arguments come from codegen's own str/array ABI. The unsafe contract lives at
//! that ABI boundary (asserted-by-construction in the emitter), not at the Rust
//! signature — marking each FFI fn `unsafe fn` would not move the obligation to
//! a real human caller (there is none) and would force `unsafe {}` blocks into
//! the generated-call story where they add no safety. So we `allow`
//! `not_unsafe_ptr_arg_deref` and `missing_safety_doc` crate-wide *with this
//! rationale*, and extend the CI clippy gate to `--workspace` so every OTHER
//! lint in this crate is enforced (previously the gate was `-p axon-core` only,
//! hiding ~80 issues). Non-FFI lints are fixed normally, not allowed.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::missing_safety_doc)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};

pub mod adaptive_registry;
pub mod fast_primitives;
pub mod goal;
pub mod provenance;
pub mod region_arena;

// R13 slice 4: the native-link side of the `native::gfx` mock shim — the
// `#[no_mangle] extern "C"` `__axon_gfx_*` symbols codegen links, wrapping the
// shared `axon-gfx-mock` impl behind a process-global instance.
pub mod gfx_mock_ffi;

// R14 (iOS slices 1–2): the iOS `AxonRuntime` lifecycle bridge. Behind the
// off-by-default `ios` feature so the standard Linux `gate.sh` never builds it;
// inside, the cross-platform lifecycle CORE compiles on any host (tested on the
// gate when `--features ios` is passed) and only the `#[no_mangle] extern "C"`
// entry points are additionally `cfg(target_os="ios")`-gated. See the macOS CI
// workflow `.github/workflows/ios.yml` for the real iOS-simulator verification.
#[cfg(feature = "ios")]
pub mod mobile_ios;

// ── Axon str ABI — mirrors codegen's { i64 len, i8* ptr } ──────────────────────

/// Mirrors codegen's Axon `str` layout: LLVM `{ i64 len, i8* ptr }` by value.
///
/// SAFETY/ABI: on the supported targets (x86-64/aarch64 Linux) a 16-byte
/// `{i64, ptr}` aggregate is passed identically by `repr(C)` Rust and by LLVM,
/// so codegen's `str_ty.fn_type(&[str_ty, ...])` matches `fn f(s: AxonStr, ...)`.
/// This ABI match is asserted-by-construction and is RUNTIME-validated only by
/// the native build (R1-gated) — the unit tests below verify LOGIC, not ABI.
#[repr(C)]
pub struct AxonStr {
    pub len: i64,
    pub ptr: *const u8,
}

impl AxonStr {
    /// Reconstruct a `&str`. Caller guarantees ptr/len came from codegen's str ABI.
    pub unsafe fn as_str<'a>(&self) -> &'a str {
        if self.ptr.is_null() || self.len <= 0 {
            return "";
        }
        let bytes = std::slice::from_raw_parts(self.ptr, self.len as usize);
        std::str::from_utf8(bytes).unwrap_or("")
    }
}

// ── Channel ───────────────────────────────────────────────────────────────────

struct Chan {
    queue: Mutex<VecDeque<i64>>,
    not_empty: Condvar,
}

impl Chan {
    /// `capacity` is the initial RESERVATION, not a ceiling.
    ///
    /// It was also stored and enforced by a blocking `send`, which made this
    /// channel bounded while the interpreter's is unbounded. The field and the
    /// `not_full` condvar went with that: nothing waits for room any more, so a
    /// condvar for "no longer full" would be a signal with no listener — which
    /// reads, to the next person, as a synchronisation step that does something.
    fn new(capacity: usize) -> Self {
        Chan {
            queue: Mutex::new(VecDeque::with_capacity(capacity)),
            not_empty: Condvar::new(),
        }
    }

    /// Send never blocks: the buffer GROWS.
    ///
    /// This used to `wait` on `not_full` while `q.len() >= capacity`, which made
    /// the native channel bounded while the interpreter's is unbounded — an I-2
    /// divergence in a core primitive, and one that appeared as a HANG rather
    /// than a wrong answer. `chan<T>()` desugars to `Chan::new(16)`, so a program
    /// with 17 sends outstanding completed under `axon run` and hung forever as a
    /// native binary. Both engines agreed up to 16, which is why 53 parity
    /// harnesses never saw it: none of them queued more than a handful.
    ///
    /// Two of this project's own rules pick the winner. I-2 makes the
    /// interpreter the reference semantics, and it cannot block at all — it
    /// panics on `recv` from an empty channel and says so, because `spawn` bodies
    /// run eagerly. And spec phase-3 §4 specifies a "growable ring buffer".
    /// Blocking was the side that disagreed with both.
    ///
    /// The change is strictly more permissive: no program that completed before
    /// can fail now, and programs that hung now finish. What is given up is
    /// backpressure — a producer outrunning a consumer grows memory instead of
    /// waiting. That is the interpreter's behaviour today, so this makes the two
    /// engines answer the same way rather than choosing a new answer.
    ///
    fn send(&self, val: i64) {
        let mut q = self.queue.lock().unwrap();
        q.push_back(val);
        self.not_empty.notify_one();
    }

    fn recv(&self) -> i64 {
        let mut q = self.queue.lock().unwrap();
        while q.is_empty() {
            q = self.not_empty.wait(q).unwrap();
        }
        q.pop_front().unwrap()
    }

    // Non-blocking sibling of `recv`. Retained for completeness alongside the
    // blocking path even though the current codegen only emits blocking recv;
    // a future `select`/poll lowering will call it. (#35: kept, not deleted —
    // it's part of the channel's intended surface, not dead cruft.)
    #[allow(dead_code)]
    fn try_recv(&self) -> Option<i64> {
        let mut q = self.queue.lock().unwrap();
        if q.is_empty() {
            None
        } else {
            Some(q.pop_front().unwrap())
        }
    }

    fn has_data(&self) -> bool {
        !self.queue.lock().unwrap().is_empty()
    }
}

/// Create a new channel with the given capacity.
/// Returns an opaque pointer to an `Arc<Chan>`, heap-allocated.
#[no_mangle]
pub extern "C" fn __axon_chan_new(capacity: i64) -> *mut c_void {
    let cap = if capacity <= 0 { 1 } else { capacity as usize };
    let arc = Arc::new(Chan::new(cap));
    Arc::into_raw(arc) as *mut c_void
}

/// Send `val` to the channel.  Blocks if the buffer is full.
#[no_mangle]
pub extern "C" fn __axon_chan_send(chan: *mut c_void, val: i64) {
    assert!(!chan.is_null(), "axon_chan_send: null channel");
    let arc = unsafe { Arc::from_raw(chan as *const Chan) };
    arc.send(val);
    // Keep the Arc alive — don't drop it.
    let _ = Arc::into_raw(arc);
}

/// Receive a value from the channel.  Blocks until one is available.
#[no_mangle]
pub extern "C" fn __axon_chan_recv(chan: *mut c_void) -> i64 {
    assert!(!chan.is_null(), "axon_chan_recv: null channel");
    let arc = unsafe { Arc::from_raw(chan as *const Chan) };
    let val = arc.recv();
    let _ = Arc::into_raw(arc);
    val
}

/// Clone a channel handle — increments the Arc reference count.
/// Both the original and the clone refer to the same underlying channel.
#[no_mangle]
pub extern "C" fn __axon_chan_clone(chan: *mut c_void) -> *mut c_void {
    assert!(!chan.is_null(), "axon_chan_clone: null channel");
    let arc = unsafe { Arc::from_raw(chan as *const Chan) };
    let cloned = Arc::clone(&arc);
    let _ = Arc::into_raw(arc); // restore original
    Arc::into_raw(cloned) as *mut c_void
}

/// Drop the channel (decrease reference count).  Call when done.
#[no_mangle]
pub extern "C" fn __axon_chan_drop(chan: *mut c_void) {
    if !chan.is_null() {
        unsafe { drop(Arc::from_raw(chan as *const Chan)) };
    }
}

/// Select across N channels — returns the index of the first ready one.
///
/// Algorithm: spin-poll each channel in round-robin with a short sleep until
/// one has data available, then return its index.  This is a simple but correct
/// implementation; a production runtime would use platform futexes.
///
/// `chans` is a `*mut *mut c_void` array of `n` channel pointers.
/// The function does NOT consume the channels (reference counts unchanged).
#[no_mangle]
pub extern "C" fn __axon_select(chans: *mut *mut c_void, n: i64) -> i64 {
    use std::thread;
    use std::time::Duration;

    assert!(!chans.is_null() && n > 0, "axon_select: invalid args");
    let count = n as usize;

    // Poll in round-robin until a channel has data, then return its index.
    // The arm body is responsible for calling recv() to actually dequeue the value.
    loop {
        for i in 0..count {
            let ptr = unsafe { *chans.add(i) };
            if ptr.is_null() {
                continue;
            }
            let arc = unsafe { Arc::from_raw(ptr as *const Chan) };
            let ready = arc.has_data();
            let _ = Arc::into_raw(arc); // keep alive
            if ready {
                return i as i64;
            }
        }
        thread::sleep(Duration::from_micros(100));
    }
}

// ── Dict (R1c) ──────────────────────────────────────────────────────────────
//
// A string-keyed, tagged-value hash map — the native realization of the
// interpreter's dynamically-typed `Dict` (`Rc<RefCell<BTreeMap<String,Value>>>`).
// Codegen values are statically typed, so each stored value carries a TAG plus
// an 8-byte payload, exactly mirroring how the interpreter's `Value` enum
// discriminates int/float/str. The dict is an opaque `*mut c_void` handle to an
// `Arc<Mutex<HashMap<…>>>`, the same ownership model as channels above (created,
// mutated, dropped through C-ABI externs the codegen calls by name — never
// inline IR). See `governance/specs/R1c-dict-runtime.md`.
//
// Tag values (must match codegen's call-site dispatch): 0=Int, 1=Float, 2=Str.
// Payload: an i64 for Int, the f64 bit-pattern for Float, or a pointer to a
// heap `String` (boxed) for Str — the dict owns the Str copy.

// BTreeMap (NOT HashMap) so key-iteration order matches the interpreter's Dict
// (`Rc<RefCell<BTreeMap>>`) — dict_keys/values/to_pairs return entries in sorted
// key order, which the parity harnesses depend on.
use std::collections::BTreeMap as StdMap;

#[derive(Clone)]
enum DictVal {
    Int(i64),
    Float(f64),
    Str(String),
}

struct Dict {
    map: Mutex<StdMap<String, DictVal>>,
}

/// Abort (exit 101) if the dict holds any non-Int value. The v1 native dict ABI
/// hands values to codegen as raw i64, so a Str (pointer) or Float (bits) value
/// read out by the BULK readers (`dict_values` / `dict_to_pairs`) would be a
/// SILENT wrong value vs the interpreter (I-2) — the bulk-reader analog of
/// codegen's per-value `dict_get` non-int guard. (The single-value readers
/// guard at the codegen call site, where the tag is in an out-param.)
fn dict_abort_if_nonint(guard: &StdMap<String, DictVal>, who: &str) {
    if guard.values().any(|v| !matches!(v, DictVal::Int(_))) {
        eprintln!(
            "axon: panic: {who}: non-int-valued dicts (str/float) are not supported \
             by native codegen (v1 dict is int-valued) — use `axon run`"
        );
        std::process::exit(RUNTIME_PANIC_EXIT_CODE);
    }
}

/// Create an empty dict. Opaque handle to an `Arc<Dict>`.
#[no_mangle]
pub extern "C" fn __axon_dict_new() -> *mut c_void {
    let arc = Arc::new(Dict {
        map: Mutex::new(StdMap::new()),
    });
    Arc::into_raw(arc) as *mut c_void
}

/// One `(str, i64)` pair, matching codegen's tuple layout for `[(str, i64)]`:
/// an LLVM `{ {i64,i8*}, i64 }` (str struct first, then the i64 value). Used as
/// the element type for `__axon_dict_from_pairs`.
#[repr(C)]
pub struct StrI64Pair {
    pub key: AxonStr,
    pub val: i64,
}

/// Build a dict from a `[(str, i64)]` slice (v1: int values), matching the
/// interpreter. The slice is passed as (len, *const StrI64Pair) scalars (the
/// str_join slice-arg ABI). Later pairs win on a key conflict (BTreeMap insert
/// order = iteration order). Returns a fresh opaque handle; null/empty → {}.
#[no_mangle]
pub extern "C" fn __axon_dict_from_pairs(len: i64, data: *const StrI64Pair) -> *mut c_void {
    let mut out: StdMap<String, DictVal> = StdMap::new();
    if !data.is_null() && len > 0 {
        for i in 0..len as usize {
            let pair = unsafe { &*data.add(i) };
            let k = unsafe { pair.key.as_str() }.to_string();
            out.insert(k, DictVal::Int(pair.val));
        }
    }
    let arc = Arc::new(Dict {
        map: Mutex::new(out),
    });
    Arc::into_raw(arc) as *mut c_void
}

/// Merge two dicts into a FRESH dict (neither input is mutated), matching the
/// interpreter: start from d1's entries, then overlay d2's (so d2 wins on a key
/// conflict). Returns a new opaque handle. A null input is treated as empty.
#[no_mangle]
pub extern "C" fn __axon_dict_merge(d1: *mut c_void, d2: *mut c_void) -> *mut c_void {
    let mut out: StdMap<String, DictVal> = StdMap::new();
    if !d1.is_null() {
        let a = unsafe { dict_borrow(d1) };
        for (k, v) in a.map.lock().unwrap().iter() {
            out.insert(k.clone(), v.clone());
        }
    }
    if !d2.is_null() {
        let b = unsafe { dict_borrow(d2) };
        for (k, v) in b.map.lock().unwrap().iter() {
            out.insert(k.clone(), v.clone());
        }
    }
    let arc = Arc::new(Dict {
        map: Mutex::new(out),
    });
    Arc::into_raw(arc) as *mut c_void
}

// Borrow the Arc<Dict> from a raw handle WITHOUT consuming it (the caller still
// owns the handle). Returns a cloned Arc whose drop is balanced by into_raw.
#[inline]
unsafe fn dict_borrow(d: *mut c_void) -> Arc<Dict> {
    let arc = Arc::from_raw(d as *const Dict);
    let clone = Arc::clone(&arc);
    let _ = Arc::into_raw(arc); // keep the caller's handle alive
    clone
}

fn dict_key_of(key: AxonStr) -> String {
    unsafe { key.as_str() }.to_string()
}

fn dict_val_of(tag: i64, payload: i64, payload_str: *const u8, payload_str_len: i64) -> DictVal {
    match tag {
        1 => DictVal::Float(f64::from_bits(payload as u64)),
        2 => {
            // Str payload: reconstruct from (ptr,len) and own a copy.
            if payload_str.is_null() || payload_str_len < 0 {
                DictVal::Str(String::new())
            } else {
                let s =
                    unsafe { std::slice::from_raw_parts(payload_str, payload_str_len as usize) };
                DictVal::Str(String::from_utf8_lossy(s).into_owned())
            }
        }
        _ => DictVal::Int(payload),
    }
}

/// Set `key` → tagged value. Str payloads arrive as (ptr,len); int/float in
/// `payload`. The dict owns its key + Str-value copies.
fn dict_set_impl(
    d: *mut c_void,
    key: AxonStr,
    tag: i64,
    payload: i64,
    payload_str: *const u8,
    payload_str_len: i64,
) {
    if d.is_null() {
        return;
    }
    let dict = unsafe { dict_borrow(d) };
    let k = dict_key_of(key);
    let v = dict_val_of(tag, payload, payload_str, payload_str_len);
    dict.map.lock().unwrap().insert(k, v);
}
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn __axon_dict_set(
    d: *mut c_void,
    key: AxonStr,
    tag: i64,
    payload: i64,
    payload_str: *const u8,
    payload_str_len: i64,
) {
    dict_set_impl(d, key, tag, payload, payload_str, payload_str_len)
}
// wasm32: the by-value AxonStr key expands to (i64 len, i32 ptr) scalars.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_dict_set(
    d: *mut c_void,
    key_len: i64,
    key_ptr: *const u8,
    tag: i64,
    payload: i64,
    payload_str: *const u8,
    payload_str_len: i64,
) {
    dict_set_impl(
        d,
        AxonStr {
            len: key_len,
            ptr: key_ptr,
        },
        tag,
        payload,
        payload_str,
        payload_str_len,
    )
}

/// Look up `key`. Returns 1 if found (writing the tag + payload out-params), 0
/// if absent. For a Str value, `*out_payload` is set to a freshly-malloc'd,
/// null-terminated copy's pointer and `*out_str_len` to its byte length.
fn dict_get_impl(
    d: *mut c_void,
    key: AxonStr,
    out_tag: *mut i64,
    out_payload: *mut i64,
    out_str_len: *mut i64,
) -> bool {
    if d.is_null() {
        return false;
    }
    let dict = unsafe { dict_borrow(d) };
    let k = dict_key_of(key);
    let guard = dict.map.lock().unwrap();
    match guard.get(&k) {
        None => false,
        Some(v) => {
            unsafe {
                match v {
                    DictVal::Int(n) => {
                        *out_tag = 0;
                        *out_payload = *n;
                    }
                    DictVal::Float(f) => {
                        *out_tag = 1;
                        *out_payload = f.to_bits() as i64;
                    }
                    DictVal::Str(s) => {
                        *out_tag = 2;
                        let len = s.len();
                        let p = libc_malloc(len + 1);
                        std::ptr::copy_nonoverlapping(s.as_ptr(), p, len);
                        *p.add(len) = 0;
                        *out_payload = p as i64;
                        if !out_str_len.is_null() {
                            *out_str_len = len as i64;
                        }
                    }
                }
            }
            true
        }
    }
}
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn __axon_dict_get(
    d: *mut c_void,
    key: AxonStr,
    out_tag: *mut i64,
    out_payload: *mut i64,
    out_str_len: *mut i64,
) -> bool {
    dict_get_impl(d, key, out_tag, out_payload, out_str_len)
}
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_dict_get(
    d: *mut c_void,
    key_len: i64,
    key_ptr: *const u8,
    out_tag: *mut i64,
    out_payload: *mut i64,
    out_str_len: *mut i64,
) -> bool {
    dict_get_impl(
        d,
        AxonStr {
            len: key_len,
            ptr: key_ptr,
        },
        out_tag,
        out_payload,
        out_str_len,
    )
}

/// Whether `key` is present.
fn dict_has_impl(d: *mut c_void, key: AxonStr) -> bool {
    if d.is_null() {
        return false;
    }
    let dict = unsafe { dict_borrow(d) };
    let k = dict_key_of(key);
    let has = dict.map.lock().unwrap().contains_key(&k);
    has
}
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn __axon_dict_has(d: *mut c_void, key: AxonStr) -> bool {
    dict_has_impl(d, key)
}
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_dict_has(d: *mut c_void, key_len: i64, key_ptr: *const u8) -> bool {
    dict_has_impl(
        d,
        AxonStr {
            len: key_len,
            ptr: key_ptr,
        },
    )
}

/// Number of entries.
#[no_mangle]
pub extern "C" fn __axon_dict_len(d: *mut c_void) -> i64 {
    if d.is_null() {
        return 0;
    }
    let dict = unsafe { dict_borrow(d) };
    let n = dict.map.lock().unwrap().len() as i64;
    n
}

/// Remove `key`, returning whether it was present (writing the prior value's
/// tag + payload to the out-params, same convention as `__axon_dict_get`). For
/// a Str value, `*out_payload` is a freshly-malloc'd null-terminated copy.
fn dict_remove_impl(
    d: *mut c_void,
    key: AxonStr,
    out_tag: *mut i64,
    out_payload: *mut i64,
    out_str_len: *mut i64,
) -> bool {
    if d.is_null() {
        return false;
    }
    let dict = unsafe { dict_borrow(d) };
    let k = dict_key_of(key);
    let removed = dict.map.lock().unwrap().remove(&k);
    match removed {
        None => false,
        Some(v) => {
            unsafe {
                match v {
                    DictVal::Int(n) => {
                        *out_tag = 0;
                        *out_payload = n;
                    }
                    DictVal::Float(f) => {
                        *out_tag = 1;
                        *out_payload = f.to_bits() as i64;
                    }
                    DictVal::Str(s) => {
                        *out_tag = 2;
                        let len = s.len();
                        let p = libc_malloc(len + 1);
                        std::ptr::copy_nonoverlapping(s.as_ptr(), p, len);
                        *p.add(len) = 0;
                        *out_payload = p as i64;
                        if !out_str_len.is_null() {
                            *out_str_len = len as i64;
                        }
                    }
                }
            }
            true
        }
    }
}
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn __axon_dict_remove(
    d: *mut c_void,
    key: AxonStr,
    out_tag: *mut i64,
    out_payload: *mut i64,
    out_str_len: *mut i64,
) -> bool {
    dict_remove_impl(d, key, out_tag, out_payload, out_str_len)
}
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_dict_remove(
    d: *mut c_void,
    key_len: i64,
    key_ptr: *const u8,
    out_tag: *mut i64,
    out_payload: *mut i64,
    out_str_len: *mut i64,
) -> bool {
    dict_remove_impl(
        d,
        AxonStr {
            len: key_len,
            ptr: key_ptr,
        },
        out_tag,
        out_payload,
        out_str_len,
    )
}

/// Atomically bump an i64 counter at `key`: initialize to 1 if absent (or if
/// the existing value is non-Int — matching the interpreter's get-or-0 + 1),
/// else previous+1. Returns the new value. The common frequency-table primitive.
fn dict_inc_impl(d: *mut c_void, key: AxonStr) -> i64 {
    if d.is_null() {
        return 0;
    }
    let dict = unsafe { dict_borrow(d) };
    let k = dict_key_of(key);
    let mut guard = dict.map.lock().unwrap();
    let cur = match guard.get(&k) {
        Some(DictVal::Int(n)) => *n,
        _ => 0,
    };
    let next = match dict_inc_next(cur) {
        Some(n) => n,
        None => {
            drop(guard);
            eprintln!("axon: panic: integer overflow: {cur} + 1 exceeds i64");
            std::process::exit(RUNTIME_PANIC_EXIT_CODE);
        }
    };
    guard.insert(k, DictVal::Int(next));
    next
}
/// `cur + 1`, or `None` on i64 overflow: `dict_inc` panics there like `+`
/// (checker-soundness-2 CS2-2), as the interpreter does.
fn dict_inc_next(cur: i64) -> Option<i64> {
    cur.checked_add(1)
}
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn __axon_dict_inc(d: *mut c_void, key: AxonStr) -> i64 {
    dict_inc_impl(d, key)
}
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_dict_inc(d: *mut c_void, key_len: i64, key_ptr: *const u8) -> i64 {
    dict_inc_impl(
        d,
        AxonStr {
            len: key_len,
            ptr: key_ptr,
        },
    )
}

/// Collect the keys into a fresh `[str]` slice (BTreeMap order). Writes the
/// slice's `{len, data}` via out-params: `*out_len` = #keys, `*out_data` = a
/// malloc'd array of `AxonStr` structs (each key's bytes also malloc'd +
/// null-terminated). The codegen assembles the `{i64,ptr}` slice from these.
#[no_mangle]
pub extern "C" fn __axon_dict_keys(d: *mut c_void, out_len: *mut i64, out_data: *mut *mut u8) {
    if d.is_null() {
        unsafe {
            *out_len = 0;
            *out_data = std::ptr::null_mut();
        }
        return;
    }
    let dict = unsafe { dict_borrow(d) };
    let guard = dict.map.lock().unwrap();
    let n = guard.len();
    if n == 0 {
        unsafe {
            *out_len = 0;
            *out_data = std::ptr::null_mut();
        }
        return;
    }
    // Array of AxonStr ({i64,ptr} = 16 bytes each).
    let elem_size = std::mem::size_of::<AxonStr>();
    let arr = unsafe { libc_malloc(elem_size * n) } as *mut AxonStr;
    for (i, k) in guard.keys().enumerate() {
        let len = k.len();
        let buf = unsafe {
            let p = libc_malloc(len + 1);
            std::ptr::copy_nonoverlapping(k.as_ptr(), p, len);
            *p.add(len) = 0;
            p
        };
        unsafe {
            *arr.add(i) = AxonStr {
                len: len as i64,
                ptr: buf,
            };
        }
    }
    unsafe {
        *out_len = n as i64;
        *out_data = arr as *mut u8;
    }
}

/// Collect the values into a fresh `[i64]` slice (BTreeMap key order). Writes
/// the slice's `{len, data}` via out-params: `*out_len` = #values, `*out_data`
/// = a malloc'd array of `i64`. v1 reinterprets each value as `i64` with the
/// SAME convention as `__axon_dict_get` (Int→n, Float→bits, Str→ptr) — the
/// int-valued case is the supported surface, mirroring `dict_get`. The codegen
/// assembles the `{i64,ptr}` slice from these out-params.
#[no_mangle]
pub extern "C" fn __axon_dict_values(d: *mut c_void, out_len: *mut i64, out_data: *mut *mut u8) {
    if d.is_null() {
        unsafe {
            *out_len = 0;
            *out_data = std::ptr::null_mut();
        }
        return;
    }
    let dict = unsafe { dict_borrow(d) };
    let guard = dict.map.lock().unwrap();
    dict_abort_if_nonint(&guard, "dict_values");
    let n = guard.len();
    if n == 0 {
        unsafe {
            *out_len = 0;
            *out_data = std::ptr::null_mut();
        }
        return;
    }
    let arr = unsafe { libc_malloc(std::mem::size_of::<i64>() * n) } as *mut i64;
    for (i, v) in guard.values().enumerate() {
        let payload: i64 = match v {
            DictVal::Int(x) => *x,
            DictVal::Float(f) => f.to_bits() as i64,
            DictVal::Str(s) => s.as_ptr() as i64,
        };
        unsafe {
            *arr.add(i) = payload;
        }
    }
    unsafe {
        *out_len = n as i64;
        *out_data = arr as *mut u8;
    }
}

/// Split `s` on the separator `sep` into a fresh `[str]` slice, matching the
/// interpreter's `str_split` exactly: an empty `sep` yields the single element
/// `[s]`, otherwise Rust's `str::split` (so "a,,b".split(",") = ["a","","b"]).
/// Writes the slice's `{len, data}` via out-params: `*out_len` = #parts,
/// `*out_data` = a malloc'd array of `AxonStr` (each part's bytes malloc'd +
/// null-terminated). Same shape as `__axon_dict_keys`; codegen assembles the
/// `{i64,ptr}` slice from these.
// Shared body: split `s` on `sep` and write the `[str]` slice out-params (a
// malloc'd array of `AxonStr` + each part's bytes). The array element layout is
// `size_of::<AxonStr>()`, which is target-correct on BOTH native ({i64,64-ptr})
// and wasm32 ({i64,32-ptr}) — codegen reads it back with the same target str
// struct, so the layout agrees by construction.
fn str_split_impl(s: &str, sep: &str, out_len: *mut i64, out_data: *mut *mut u8) {
    let parts: Vec<&str> = if sep.is_empty() {
        vec![s]
    } else {
        s.split(sep).collect()
    };
    let n = parts.len();
    if n == 0 {
        unsafe {
            *out_len = 0;
            *out_data = std::ptr::null_mut();
        }
        return;
    }
    let elem_size = std::mem::size_of::<AxonStr>();
    let arr = unsafe { libc_malloc(elem_size * n) } as *mut AxonStr;
    for (i, part) in parts.iter().enumerate() {
        let len = part.len();
        let buf = unsafe {
            let p = libc_malloc(len + 1);
            std::ptr::copy_nonoverlapping(part.as_ptr(), p, len);
            *p.add(len) = 0;
            p
        };
        unsafe {
            *arr.add(i) = AxonStr {
                len: len as i64,
                ptr: buf,
            };
        }
    }
    unsafe {
        *out_len = n as i64;
        *out_data = arr as *mut u8;
    }
}
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn __axon_str_split(
    s: AxonStr,
    sep: AxonStr,
    out_len: *mut i64,
    out_data: *mut *mut u8,
) {
    str_split_impl(
        unsafe { s.as_str() },
        unsafe { sep.as_str() },
        out_len,
        out_data,
    )
}
// wasm32: codegen expands each by-value AxonStr arg into (i64 len, i32 ptr)
// scalars (the str_reverse ABI note). Reconstruct and delegate.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_str_split(
    s_len: i64,
    s_ptr: *const u8,
    sep_len: i64,
    sep_ptr: *const u8,
    out_len: *mut i64,
    out_data: *mut *mut u8,
) {
    let s = AxonStr {
        len: s_len,
        ptr: s_ptr,
    };
    let sep = AxonStr {
        len: sep_len,
        ptr: sep_ptr,
    };
    str_split_impl(
        unsafe { s.as_str() },
        unsafe { sep.as_str() },
        out_len,
        out_data,
    )
}

/// Collect the entries into a fresh `[(str, i64)]` slice (BTreeMap key order) —
/// the inverse of dict_from_pairs (v1 int-valued). Writes {len, data} via
/// out-params: `*out_data` = a malloc'd array of `StrI64Pair` (each key's bytes
/// malloc'd + null-terminated, the i64 value reinterpreted with the dict_values
/// convention). Same out-param shape as dict_keys; codegen wraps it in a
/// {i64, ptr} slice whose element is the (str,i64) tuple.
#[no_mangle]
pub extern "C" fn __axon_dict_to_pairs(d: *mut c_void, out_len: *mut i64, out_data: *mut *mut u8) {
    if d.is_null() {
        unsafe {
            *out_len = 0;
            *out_data = std::ptr::null_mut();
        }
        return;
    }
    let dict = unsafe { dict_borrow(d) };
    let guard = dict.map.lock().unwrap();
    dict_abort_if_nonint(&guard, "dict_to_pairs");
    let n = guard.len();
    if n == 0 {
        unsafe {
            *out_len = 0;
            *out_data = std::ptr::null_mut();
        }
        return;
    }
    let arr = unsafe { libc_malloc(std::mem::size_of::<StrI64Pair>() * n) } as *mut StrI64Pair;
    for (i, (k, v)) in guard.iter().enumerate() {
        let klen = k.len();
        let buf = unsafe {
            let p = libc_malloc(klen + 1);
            std::ptr::copy_nonoverlapping(k.as_ptr(), p, klen);
            *p.add(klen) = 0;
            p
        };
        let payload: i64 = match v {
            DictVal::Int(x) => *x,
            DictVal::Float(f) => f.to_bits() as i64,
            DictVal::Str(s) => s.as_ptr() as i64,
        };
        unsafe {
            *arr.add(i) = StrI64Pair {
                key: AxonStr {
                    len: klen as i64,
                    ptr: buf,
                },
                val: payload,
            };
        }
    }
    unsafe {
        *out_len = n as i64;
        *out_data = arr as *mut u8;
    }
}

/// Indirect-call a dict closure that receives `(env, key: AxonStr, val: i64)`.
/// On wasm32 codegen expands the by-value AxonStr param into (i64 len, i32 ptr)
/// scalars (same ABI as a direct extern call), so the transmute'd fn type differs
/// by target. Used by dict_filter/dict_each. (map_values' closure takes only
/// (env, i64) — no AxonStr — so it needs no target split.)
#[inline]
unsafe fn call_dict_key_val_closure(
    fn_ptr: *const c_void,
    env: *mut c_void,
    key: AxonStr,
    val: i64,
) -> i64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let f: extern "C" fn(*mut c_void, AxonStr, i64) -> i64 = std::mem::transmute(fn_ptr);
        f(env, key, val)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let f: extern "C" fn(*mut c_void, i64, *const u8, i64) -> i64 = std::mem::transmute(fn_ptr);
        f(env, key.len, key.ptr, val)
    }
}

/// Apply a closure to each value, returning a FRESH dict with the same keys and
/// mapped values (v1 int-valued), matching the interpreter. The closure arrives
/// as (fn_ptr, env) — the axon lambda ABI `i64 fn(i8* env, i64 val)` — and the
/// runtime indirect-calls it per value (the same transmute-and-call pattern as
/// __axon_spawn). Keys are unchanged; a null dict → {}.
#[no_mangle]
pub extern "C" fn __axon_dict_map_values(
    d: *mut c_void,
    fn_ptr: *const c_void,
    env: *mut c_void,
) -> *mut c_void {
    let mut out: StdMap<String, DictVal> = StdMap::new();
    if !d.is_null() {
        let dict = unsafe { dict_borrow(d) };
        let f: extern "C" fn(*mut c_void, i64) -> i64 = unsafe { std::mem::transmute(fn_ptr) };
        // Snapshot (key, int-value) first so the lambda can't observe a partial
        // map (and we don't hold the lock across the callback).
        let pairs: Vec<(String, i64)> = {
            let guard = dict.map.lock().unwrap();
            guard
                .iter()
                .map(|(k, v)| {
                    let iv = match v {
                        DictVal::Int(x) => *x,
                        DictVal::Float(fl) => fl.to_bits() as i64,
                        DictVal::Str(s) => s.as_ptr() as i64,
                    };
                    (k.clone(), iv)
                })
                .collect()
        };
        for (k, v) in pairs {
            let nv = f(env, v);
            out.insert(k, DictVal::Int(nv));
        }
    }
    let arc = Arc::new(Dict {
        map: Mutex::new(out),
    });
    Arc::into_raw(arc) as *mut c_void
}

/// Serialize a dict to `key=value\n` lines (BTreeMap key order), matching the
/// interpreter. v1 int-valued: values render as their decimal i64. Signals the
/// recoverable error (a key with `=`/newline, matching the interp's Err case)
/// the read_file way — via a NEGATIVE out_len, so codegen builds `Err(msg)`;
/// `out_len >= 0` → `Ok(serialized)`. The string buffer is malloc'd either way.
#[no_mangle]
pub extern "C" fn __axon_dict_to_str(d: *mut c_void, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let mut out = String::new();
    let mut err: Option<String> = None;
    if !d.is_null() {
        let dict = unsafe { dict_borrow(d) };
        let guard = dict.map.lock().unwrap();
        for (k, v) in guard.iter() {
            if k.contains('=') || k.contains('\n') {
                err = Some(format!(
                    "dict_to_str: key '{k}' contains an unrepresentable char (= or newline)"
                ));
                break;
            }
            // v1: int-valued render (matches the interpreter's `display` for Int).
            let vs = match v {
                DictVal::Int(x) => x.to_string(),
                DictVal::Float(f) => format!("{f}"),
                DictVal::Str(s) => s.clone(),
            };
            if vs.contains('\n') {
                err = Some(format!(
                    "dict_to_str: value for key '{k}' contains a newline (unsupported)"
                ));
                break;
            }
            out.push_str(k);
            out.push('=');
            out.push_str(&vs);
            out.push('\n');
        }
    }
    // read_file's Result<str,str> convention: out_len >= 0 → Ok(payload of that
    // length); out_len < 0 → Err, with the message length = -out_len. write_str_out
    // writes a positive length; the err path negates it. (Our err messages are
    // always non-empty, so -len is genuinely negative — no len-0 ambiguity.)
    match err {
        None => unsafe { write_str_out(&out, out_len, out_ptr) },
        Some(msg) => unsafe {
            write_str_out(&msg, out_len, out_ptr);
            *out_len = -*out_len;
        },
    }
}

/// Keep only the entries for which the predicate `f(key, val)` returns true,
/// returning a FRESH dict (v1 int-valued), matching the interpreter. The
/// predicate arrives as (fn_ptr, env) — the lambda ABI `i64 f(i8* env, AxonStr
/// key, i64 val)` now that lambda params are typed (str key = {i64,ptr} struct,
/// the bool result is i1 widened to i64) — and the runtime indirect-calls it per
/// entry, passing the key as an AxonStr over the live String bytes. Keys/values
/// unchanged for kept entries; a null dict → {}.
#[no_mangle]
pub extern "C" fn __axon_dict_filter(
    d: *mut c_void,
    fn_ptr: *const c_void,
    env: *mut c_void,
) -> *mut c_void {
    let mut out: StdMap<String, DictVal> = StdMap::new();
    if !d.is_null() {
        let dict = unsafe { dict_borrow(d) };
        // Snapshot first (don't hold the lock across the callback; the predicate
        // can't observe a partial result).
        let pairs: Vec<(String, DictVal)> = {
            let guard = dict.map.lock().unwrap();
            guard.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        for (k, v) in pairs {
            let iv = match &v {
                DictVal::Int(x) => *x,
                DictVal::Float(fl) => fl.to_bits() as i64,
                DictVal::Str(s) => s.as_ptr() as i64,
            };
            let key = AxonStr {
                len: k.len() as i64,
                ptr: k.as_ptr(),
            };
            // i1 result is zero-extended to i64 by the lambda's return site;
            // truthy = non-zero. (Closure call is target-ABI-aware.)
            if unsafe { call_dict_key_val_closure(fn_ptr, env, key, iv) } != 0 {
                out.insert(k, v);
            }
        }
    }
    let arc = Arc::new(Dict {
        map: Mutex::new(out),
    });
    Arc::into_raw(arc) as *mut c_void
}

/// Call `f(key, val)` for every entry (BTreeMap key order) for its side effects,
/// returning nothing — matching the interpreter's `dict_each`. The closure
/// arrives as (fn_ptr, env), ABI `i64 f(i8* env, AxonStr key, i64 val)` (the i64
/// result is ignored); the key is passed as an AxonStr over the live String
/// bytes. Snapshot-first so a callback that mutates the SAME dict can't perturb
/// the iteration / deadlock on the lock. Null dict → no-op.
#[no_mangle]
pub extern "C" fn __axon_dict_each(d: *mut c_void, fn_ptr: *const c_void, env: *mut c_void) {
    if d.is_null() {
        return;
    }
    let dict = unsafe { dict_borrow(d) };
    let pairs: Vec<(String, i64)> = {
        let guard = dict.map.lock().unwrap();
        guard
            .iter()
            .map(|(k, v)| {
                let iv = match v {
                    DictVal::Int(x) => *x,
                    DictVal::Float(fl) => fl.to_bits() as i64,
                    DictVal::Str(s) => s.as_ptr() as i64,
                };
                (k.clone(), iv)
            })
            .collect()
    };
    for (k, v) in pairs {
        let key = AxonStr {
            len: k.len() as i64,
            ptr: k.as_ptr(),
        };
        let _ = unsafe { call_dict_key_val_closure(fn_ptr, env, key, v) };
    }
}

/// Drop the dict handle (Arc decref).
#[no_mangle]
pub extern "C" fn __axon_dict_drop(d: *mut c_void) {
    if !d.is_null() {
        unsafe { drop(Arc::from_raw(d as *const Dict)) };
    }
}

// ── Spawn ─────────────────────────────────────────────────────────────────────

/// Give the CURRENT thread its own alternate signal stack, so the process-wide
/// SIGSEGV handler (installed on the main thread by
/// `__axon_install_recursion_guard`) can also convert a stack overflow in THIS
/// thread into the graceful exit-101 panic. `sigaltstack` is per-thread, so a
/// spawned worker that doesn't do this would still SIGSEGV on overflow. Returns
/// the backing buffer, which the caller must keep alive for the thread's lifetime.
#[cfg(unix)]
fn install_thread_recursion_guard() -> Option<Box<[u8]>> {
    let mut buf = vec![0u8; RECURSION_GUARD_ALTSTACK_SIZE].into_boxed_slice();
    let ss = libc::stack_t {
        ss_sp: buf.as_mut_ptr() as *mut c_void,
        ss_flags: 0,
        ss_size: RECURSION_GUARD_ALTSTACK_SIZE,
    };
    if unsafe { libc::sigaltstack(&ss, core::ptr::null_mut()) } != 0 {
        return None;
    }
    Some(buf)
}

/// Spawn a new OS thread.
///
/// `fn_ptr` is a function pointer with signature `fn(*mut c_void)`.
/// `env`    is the closure environment (captured variables), passed as the
///          sole argument.  May be null if the spawned function takes no captures.
#[no_mangle]
pub extern "C" fn __axon_spawn(fn_ptr: *const c_void, env: *mut c_void) {
    assert!(!fn_ptr.is_null(), "axon_spawn: null function pointer");
    let fn_ptr = fn_ptr as usize; // move into thread
    let env = env as usize;
    std::thread::spawn(move || {
        // Give this worker its own alt-stack so a stack overflow (deep recursion)
        // HERE also lands in the graceful exit-101 handler instead of SIGSEGV. The
        // buffer stays alive for the whole user-fn call (the handler _exits before
        // this returns, so it's always live when an overflow fires).
        #[cfg(unix)]
        let _guard_stack = install_thread_recursion_guard();
        let f: extern "C" fn(*mut c_void) = unsafe { std::mem::transmute(fn_ptr) };
        f(env as *mut c_void);
    });
}

// ── Builtins ──────────────────────────────────────────────────────────────────

// R7c (browser target): wasm32-unknown-unknown has NO stdout (no wasi). Output
// goes through a host function the JS/wasm-bindgen glue provides, declared here as
// an import (`env.axon_host_write`). The newline is written as a second call so
// the host needs only one primitive. (native + wasm32-wasip1 keep std stdout.)
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
extern "C" {
    fn axon_host_write(ptr: *const u8, len: i64);
}

/// C `malloc`/`free` shims for the browser target (wasm32-unknown-unknown has no
/// libc). codegen emits `malloc` for string interpolation (axon_concat) and a few
/// buffer builtins; route it to Rust's allocator (dlmalloc on this target — the
/// same path `libc_malloc` already uses). Matches the runtime's no-GC contract:
/// callers own the buffer and it's never freed (so `free` is a safe no-op — its
/// Layout isn't recoverable from a bare pointer anyway).
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
#[no_mangle]
pub extern "C" fn malloc(size: usize) -> *mut u8 {
    let n = if size == 0 { 1 } else { size };
    match std::alloc::Layout::from_size_align(n, 1) {
        Ok(layout) => unsafe { std::alloc::alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
#[no_mangle]
pub extern "C" fn free(_ptr: *mut u8) {
    // no-op: the runtime leaks by design (no GC); Layout isn't recoverable here.
}

/// C `puts` shim for the browser target (wasm32-unknown-unknown has no libc).
/// codegen lowers `println` to `puts(data_ptr)` (Axon strs are NUL-terminated),
/// which is undefined without a libc; route it to the host write import + a
/// newline so the JS/wasm-bindgen glue provides stdout. (native + wasm32-wasip1
/// use the real libc `puts`.)
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
#[no_mangle]
pub extern "C" fn puts(s: *const u8) -> i32 {
    if s.is_null() {
        return 0;
    }
    let mut len = 0isize;
    unsafe {
        while *s.offset(len) != 0 {
            len += 1;
        }
        if len > 0 {
            axon_host_write(s, len as i64);
        }
        let nl: u8 = b'\n';
        axon_host_write(&nl as *const u8, 1);
    }
    0
}

/// POSIX `write` shim for the browser target. codegen lowers `eprintln`/`eprint`
/// to `write(2, …)` (stderr). A browser has no fds: route fd 1 (stdout) to the
/// page via the host import, and DROP fd 2 (stderr) — a `console.error` host
/// import is the follow-on. Returns `count` so callers proceed. On wasm32,
/// `size_t`/`ssize_t` are i32, matching Rust `usize`/`isize`.
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
#[no_mangle]
pub extern "C" fn write(fd: i32, buf: *const u8, count: usize) -> isize {
    if fd == 1 && !buf.is_null() && count > 0 {
        unsafe { axon_host_write(buf, count as i64) };
    }
    count as isize
}

/// Print a string to stdout followed by a newline.
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
#[no_mangle]
pub extern "C" fn __axon_print(ptr: *const u8, len: i64) {
    unsafe {
        if !ptr.is_null() && len > 0 {
            axon_host_write(ptr, len);
        }
        let nl: u8 = b'\n';
        axon_host_write(&nl as *const u8, 1);
    }
}

/// Print a string to stdout followed by a newline.
#[cfg(not(all(target_arch = "wasm32", not(target_os = "wasi"))))]
#[no_mangle]
pub extern "C" fn __axon_print(ptr: *const u8, len: i64) {
    if ptr.is_null() || len <= 0 {
        println!();
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    let s = std::str::from_utf8(slice).unwrap_or("<invalid utf8>");
    println!("{s}");
}

/// Absolute value of an i64.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` to cut IR-generation
/// volume from the native build (R1, `governance/specs/R1-codegen-build-unblock.md`,
/// Batch 1). Behavior matches the interpreter oracle (`interp.rs` `abs_i64`,
/// which is Rust's `i64::abs`): `abs_i64(i64::MIN)` overflows. The interpreter
/// turns that into a panic-exit; a C-ABI extern cannot unwind, so we abort
/// deterministically with the same intent rather than invoke UB or silently
/// wrap (wrapping would reintroduce the interp↔codegen drift class of
/// BUG_HUNT #33/#36/#37). The common case is a branchless `i64::abs`.
/// Wrapping (modular) integer arithmetic — the deliberate opt-out from the
/// checked operators, which panic on overflow.
///
/// Semantics match the interpreter exactly (it is the reference):
///   `wrapping_div(i64::MIN, -1)` = `i64::MIN`  — the wrap of an unrepresentable 2^63
///   `wrapping_rem(i64::MIN, -1)` = `0`         — representable; `idiv` traps, the answer does not
/// A ZERO divisor panics in both: zero has no wrapped quotient, so returning
/// anything would be inventing a result.
#[no_mangle]
pub extern "C" fn __axon_wrapping_add(a: i64, b: i64) -> i64 {
    a.wrapping_add(b)
}

#[no_mangle]
pub extern "C" fn __axon_wrapping_sub(a: i64, b: i64) -> i64 {
    a.wrapping_sub(b)
}

#[no_mangle]
pub extern "C" fn __axon_wrapping_mul(a: i64, b: i64) -> i64 {
    a.wrapping_mul(b)
}

#[no_mangle]
pub extern "C" fn __axon_wrapping_div(a: i64, b: i64) -> i64 {
    if b == 0 {
        eprintln!("axon: panic: integer division by zero (wrapping_div)");
        std::process::exit(101);
    }
    a.wrapping_div(b)
}

#[no_mangle]
pub extern "C" fn __axon_wrapping_rem(a: i64, b: i64) -> i64 {
    if b == 0 {
        eprintln!("axon: panic: integer remainder by zero (wrapping_rem)");
        std::process::exit(101);
    }
    a.wrapping_rem(b)
}

#[no_mangle]
pub extern "C" fn __axon_abs_i64(n: i64) -> i64 {
    match n.checked_abs() {
        Some(v) => v,
        None => {
            eprintln!("axon: panic: abs_i64 overflow (i64::MIN has no positive)");
            // exit 101 (a runtime panic), NOT abort()'s SIGABRT (exit 134) — so a
            // native binary reports the SAME code the interpreter does for the
            // same fault. See RUNTIME_PANIC_EXIT_CODE.
            std::process::exit(RUNTIME_PANIC_EXIT_CODE);
        }
    }
}

/// Minimum of two i64 values.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 1). Matches the
/// interpreter oracle: `a.min(b)`.
#[no_mangle]
pub extern "C" fn __axon_min_i64(a: i64, b: i64) -> i64 {
    a.min(b)
}

// ── Recursion guard (stack-overflow → graceful panic) ────────────────────────
//
// The interpreter bounds recursion with a depth counter and panics gracefully
// (exit 101, "recursion limit exceeded …") on runaway/infinite recursion. Native
// code runs on the real OS stack, so the same program SIGSEGVs (exit 139, no
// diagnostic) when it overflows — a poor failure mode for a safety-first language
// (and for AI-authored code, which may recurse without bound). This installs a
// SIGSEGV handler that runs on a dedicated alternate stack (required — the normal
// stack is exhausted) and converts the fault into the SAME graceful exit code
// (101) plus a diagnostic, restoring native↔interp exit-code parity on the
// recursion fault. codegen emits a call to `__axon_install_recursion_guard` at
// program entry (native only; wasm has no signals). Async-signal-safe: the
// handler only calls `write` + `_exit`.
//
// Caveats (documented, not silent): the message is not byte-identical to the
// interpreter's (native can't know the depth/fn-name at the overflow point) — it
// agrees on the EXIT CODE; the alt-stack is per-thread, so only the main thread's
// overflow is converted (a worker fiber's would still SIGSEGV — an edge of an
// edge). A SIGSEGV from any other cause would also print this message, but in a
// memory-safe-by-construction language a stack overflow is the dominant cause.

#[cfg(unix)]
const RECURSION_GUARD_ALTSTACK_SIZE: usize = 64 * 1024;
#[cfg(unix)]
static mut RECURSION_GUARD_ALTSTACK: [u8; RECURSION_GUARD_ALTSTACK_SIZE] =
    [0u8; RECURSION_GUARD_ALTSTACK_SIZE];

#[cfg(unix)]
extern "C" fn axon_segv_handler(_sig: i32) {
    // async-signal-safe ONLY: write() + _exit(). No alloc, no formatting.
    const MSG: &[u8] =
        b"axon: panic: stack overflow (recursion too deep) \xe2\x80\x94 native uses the OS stack limit; under `axon run` raise it with AXON_MAX_DEPTH\n";
    unsafe {
        libc::write(2, MSG.as_ptr() as *const c_void, MSG.len());
        libc::_exit(RUNTIME_PANIC_EXIT_CODE);
    }
}

/// Install the stack-overflow → graceful-exit-101 handler. Called once at program
/// entry by codegen-emitted `main` (native targets only). No-op on non-unix.
#[no_mangle]
pub extern "C" fn __axon_install_recursion_guard() {
    #[cfg(unix)]
    unsafe {
        let ss = libc::stack_t {
            ss_sp: core::ptr::addr_of_mut!(RECURSION_GUARD_ALTSTACK) as *mut c_void,
            ss_flags: 0,
            ss_size: RECURSION_GUARD_ALTSTACK_SIZE,
        };
        // If sigaltstack fails we simply don't install the handler (fall back to
        // the raw SIGSEGV) rather than risk a handler with no stack to run on.
        if libc::sigaltstack(&ss, core::ptr::null_mut()) != 0 {
            return;
        }
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = axon_segv_handler as *const () as usize;
        sa.sa_flags = libc::SA_ONSTACK;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGSEGV, &sa, core::ptr::null_mut());
    }
}

// ── String builtins — scalar-return (R1 Batch 2) ───────────────────────────────

/// Check if haystack contains needle.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 2). Matches the
/// interpreter oracle: `a.contains(b)`.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_contains(a: AxonStr, b: AxonStr) -> bool {
    let a = unsafe { a.as_str() };
    let b = unsafe { b.as_str() };
    a.contains(b)
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_contains(
    a_len: i64,
    a_ptr: *const u8,
    b_len: i64,
    b_ptr: *const u8,
) -> bool {
    let a = unsafe {
        AxonStr {
            len: a_len,
            ptr: a_ptr,
        }
        .as_str()
    };
    let b = unsafe {
        AxonStr {
            len: b_len,
            ptr: b_ptr,
        }
        .as_str()
    };
    a.contains(b)
}

/// Lexicographic byte-order comparison, returning -1 / 0 / 1.
///
/// The i64 return (rather than a dedicated ordering type) is what makes this
/// usable as an `arr_sort_by` comparator without a wrapper. Matches the
/// interpreter oracle: `a.cmp(b)` over `str`, which is byte order.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_cmp(a: AxonStr, b: AxonStr) -> i64 {
    let a = unsafe { a.as_str() };
    let b = unsafe { b.as_str() };
    match a.cmp(b) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_cmp(
    a_len: i64,
    a_ptr: *const u8,
    b_len: i64,
    b_ptr: *const u8,
) -> i64 {
    let a = unsafe {
        AxonStr {
            len: a_len,
            ptr: a_ptr,
        }
        .as_str()
    };
    let b = unsafe {
        AxonStr {
            len: b_len,
            ptr: b_ptr,
        }
        .as_str()
    };
    match a.cmp(b) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

/// Check if haystack starts with prefix.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 2). Matches the
/// interpreter oracle: `a.starts_with(b)`.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_starts_with(a: AxonStr, b: AxonStr) -> bool {
    let a = unsafe { a.as_str() };
    let b = unsafe { b.as_str() };
    a.starts_with(b)
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_starts_with(
    a_len: i64,
    a_ptr: *const u8,
    b_len: i64,
    b_ptr: *const u8,
) -> bool {
    let a = unsafe {
        AxonStr {
            len: a_len,
            ptr: a_ptr,
        }
        .as_str()
    };
    let b = unsafe {
        AxonStr {
            len: b_len,
            ptr: b_ptr,
        }
        .as_str()
    };
    a.starts_with(b)
}

/// Check if haystack ends with suffix.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 2). Matches the
/// interpreter oracle: `a.ends_with(b)`.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_ends_with(a: AxonStr, b: AxonStr) -> bool {
    let a = unsafe { a.as_str() };
    let b = unsafe { b.as_str() };
    a.ends_with(b)
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_ends_with(
    a_len: i64,
    a_ptr: *const u8,
    b_len: i64,
    b_ptr: *const u8,
) -> bool {
    let a = unsafe {
        AxonStr {
            len: a_len,
            ptr: a_ptr,
        }
        .as_str()
    };
    let b = unsafe {
        AxonStr {
            len: b_len,
            ptr: b_ptr,
        }
        .as_str()
    };
    a.ends_with(b)
}

/// Byte index of first occurrence of needle in haystack, or -1 if not found.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 2). Matches the
/// interpreter oracle: `h.find(needle).map(|i| i as i64).unwrap_or(-1)`.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_index_of(hay: AxonStr, needle: AxonStr) -> i64 {
    let hay = unsafe { hay.as_str() };
    let needle = unsafe { needle.as_str() };
    hay.find(needle).map(|i| i as i64).unwrap_or(-1)
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_index_of(
    hay_len: i64,
    hay_ptr: *const u8,
    needle_len: i64,
    needle_ptr: *const u8,
) -> i64 {
    let hay = unsafe {
        AxonStr {
            len: hay_len,
            ptr: hay_ptr,
        }
        .as_str()
    };
    let needle = unsafe {
        AxonStr {
            len: needle_len,
            ptr: needle_ptr,
        }
        .as_str()
    };
    hay.find(needle).map(|i| i as i64).unwrap_or(-1)
}

/// Byte length of the string.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 2). Matches the
/// interpreter oracle: `s.len() as i64` (byte length, not char count).
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_len(s: AxonStr) -> i64 {
    let s = unsafe { s.as_str() };
    s.len() as i64
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_len(s_len: i64, s_ptr: *const u8) -> i64 {
    let s = unsafe {
        AxonStr {
            len: s_len,
            ptr: s_ptr,
        }
        .as_str()
    };
    s.len() as i64
}

/// Byte value at index i, or -1 if out of bounds.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 2). Matches the
/// interpreter oracle: `s.as_bytes().get(i.max(0) as usize).map(|b| *b as i64).unwrap_or(-1)`.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_char_at(s: AxonStr, i: i64) -> i64 {
    let s = unsafe { s.as_str() };
    let i = i.max(0) as usize;
    s.as_bytes().get(i).map(|b| *b as i64).unwrap_or(-1)
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_char_at(s_len: i64, s_ptr: *const u8, i: i64) -> i64 {
    let s = unsafe {
        AxonStr {
            len: s_len,
            ptr: s_ptr,
        }
        .as_str()
    };
    let i = i.max(0) as usize;
    s.as_bytes().get(i).map(|b| *b as i64).unwrap_or(-1)
}

/// Maximum of two i64 values.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 1). Matches the
/// interpreter oracle: `a.max(b)`.
#[no_mangle]
pub extern "C" fn __axon_max_i64(a: i64, b: i64) -> i64 {
    a.max(b)
}

/// Sign of an i64: -1 if negative, 0 if zero, 1 if positive.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 1). Matches the
/// interpreter oracle: `n.signum()`.
#[no_mangle]
pub extern "C" fn __axon_sign_i64(n: i64) -> i64 {
    n.signum()
}

/// Clamp i64 `n` to `[lo, hi]` — returns `n.max(lo).min(hi)`.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 1). Matches the
/// interpreter oracle.
#[no_mangle]
pub extern "C" fn __axon_clamp_i64(n: i64, lo: i64, hi: i64) -> i64 {
    n.max(lo).min(hi)
}

/// Clamp f64 `n` to `[lo, hi]` — returns `n.max(lo).min(hi)`.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 1). Matches the
/// interpreter oracle.
#[no_mangle]
pub extern "C" fn __axon_clamp_f64(n: f64, lo: f64, hi: f64) -> f64 {
    n.max(lo).min(hi)
}

/// Absolute value of an i32.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` to cut IR-generation
/// volume from the native build (R1, `governance/specs/R1-codegen-build-unblock.md`,
/// Batch 3). Behavior matches the interpreter oracle (`interp.rs` `abs_i32`,
/// which is Rust's `i64::abs` computed on the i32 value). `abs_i32(i32::MIN)`
/// overflows. The interpreter turns that into a panic-exit; a C-ABI extern
/// cannot unwind, so we abort deterministically with the same intent rather
/// than invoke UB or silently wrap.
#[no_mangle]
pub extern "C" fn __axon_abs_i32(n: i32) -> i32 {
    match n.checked_abs() {
        Some(v) => v,
        None => {
            eprintln!("axon: panic: abs_i32 overflow (i32::MIN has no positive)");
            std::process::exit(RUNTIME_PANIC_EXIT_CODE);
        }
    }
}

/// Minimum of two i32 values.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 3). Matches the
/// interpreter oracle: `a.min(b)`.
#[no_mangle]
pub extern "C" fn __axon_min_i32(a: i32, b: i32) -> i32 {
    a.min(b)
}

/// Maximum of two i32 values.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 3). Matches the
/// interpreter oracle: `a.max(b)`.
#[no_mangle]
pub extern "C" fn __axon_max_i32(a: i32, b: i32) -> i32 {
    a.max(b)
}

/// Absolute value of an f64.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 3). Matches the
/// interpreter oracle: `x.abs()`. No overflow semantics for f64.
#[no_mangle]
pub extern "C" fn __axon_abs_f64(x: f64) -> f64 {
    x.abs()
}

/// Integer power, checked: the exact value, else exit 101 like `*` overflow.
///
/// Migrated from inline LLVM IR in `codegen/builtins.rs` (R1,
/// `governance/specs/R1-codegen-build-unblock.md`, Batch 1). Matches the
/// interpreter oracle (`interp/builtins.rs` `pow_i64`). Negative exponent and
/// overflow exit (no C-ABI unwind), matching the interpreter's panics.
#[no_mangle]
pub extern "C" fn __axon_pow_i64(base: i64, exp: i64) -> i64 {
    if exp < 0 {
        eprintln!("axon: panic: pow_i64: negative exponent");
        std::process::exit(RUNTIME_PANIC_EXIT_CODE);
    }
    match pow_i64_checked(base, exp) {
        Some(v) => v,
        None => {
            eprintln!("axon: panic: integer overflow: pow_i64({base}, {exp}) exceeds i64");
            std::process::exit(RUNTIME_PANIC_EXIT_CODE);
        }
    }
}

/// `base ** exp` for `exp >= 0`, `None` on i64 overflow (checker-soundness-2
/// CS2-2). An exponent above u32::MAX is never truncated: only bases 0, 1 and
/// -1 have an in-range power there.
fn pow_i64_checked(base: i64, exp: i64) -> Option<i64> {
    match u32::try_from(exp) {
        Ok(e) => base.checked_pow(e),
        Err(_) => match base {
            0 => Some(0),
            1 => Some(1),
            -1 => Some(if exp % 2 == 0 { 1 } else { -1 }),
            _ => None,
        },
    }
}

/// Integer square root (returns i64).
#[no_mangle]
pub extern "C" fn __axon_sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// Integer power.
#[no_mangle]
pub extern "C" fn __axon_pow(base: f64, exp: f64) -> f64 {
    base.powf(exp)
}

/// Floor.
#[no_mangle]
pub extern "C" fn __axon_floor(x: f64) -> f64 {
    x.floor()
}

/// Ceil.
#[no_mangle]
pub extern "C" fn __axon_ceil(x: f64) -> f64 {
    x.ceil()
}

// ── Phase 4: I/O builtins ──────────────────────────────────────────────────────

/// Read one line from stdin.
/// Returns `(len: i64, ptr: *mut u8)` via out-params.
/// The caller owns the buffer and must free it.
#[no_mangle]
pub extern "C" fn __axon_read_line(out_len: *mut i64, out_ptr: *mut *mut u8) {
    use std::io::BufRead;
    let stdin = std::io::stdin();
    let mut line = String::new();
    stdin.lock().read_line(&mut line).unwrap_or(0);
    // Strip trailing newline.
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    let len = line.len();
    let buf = unsafe {
        let p = libc_malloc(len + 1);
        std::ptr::copy_nonoverlapping(line.as_ptr(), p, len);
        *p.add(len) = 0;
        p
    };
    unsafe {
        *out_len = len as i64;
        *out_ptr = buf;
    }
}

/// Read the entire contents of `path` (null-terminated) into a heap buffer.
/// Returns `(len: i64, ptr: *mut u8)` via out-params.
/// On error, sets len to -1 and writes the error message into ptr.
#[no_mangle]
pub extern "C" fn __axon_read_file(
    path_ptr: *const u8,
    path_len: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let path = unsafe {
        let s = std::slice::from_raw_parts(path_ptr, path_len as usize);
        std::str::from_utf8_unchecked(s)
    };
    match std::fs::read_to_string(path) {
        Ok(content) => {
            let len = content.len();
            let buf = unsafe {
                let p = libc_malloc(len + 1);
                std::ptr::copy_nonoverlapping(content.as_ptr(), p, len);
                *p.add(len) = 0;
                p
            };
            unsafe {
                *out_len = len as i64;
                *out_ptr = buf;
            }
        }
        Err(e) => {
            let msg = e.to_string();
            let len = msg.len();
            let buf = unsafe {
                let p = libc_malloc(len + 1);
                std::ptr::copy_nonoverlapping(msg.as_ptr(), p, len);
                *p.add(len) = 0;
                p
            };
            unsafe {
                *out_len = -(len as i64);
                *out_ptr = buf;
            }
        }
    }
}

/// R6: spawn a process — the native `exec` builtin. `cmd` is the program;
/// `args_ptr` points to `args_count` `AxonStr` argument structs (the `[str]`
/// array's element buffer). Returns the captured stdout on success or the error
/// message, via the same ±len out-param convention as `__axon_read_file`
/// (len ≥ 0 → Ok stdout; len < 0 → Err with `|len|`). Mirrors the interpreter's
/// DefaultHost::exec so native==interp.
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_exec(
    cmd_len: i64,
    cmd_ptr: *const u8,
    args_ptr: *const AxonStr,
    args_count: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_exec_impl(
        unsafe {
            AxonStr {
                len: cmd_len,
                ptr: cmd_ptr,
            }
            .as_str()
        },
        args_ptr,
        args_count,
        out_len,
        out_ptr,
    )
}
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_exec(
    cmd: AxonStr,
    args_ptr: *const AxonStr,
    args_count: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_exec_impl(
        unsafe { cmd.as_str() },
        args_ptr,
        args_count,
        out_len,
        out_ptr,
    )
}
fn __axon_exec_impl(
    cmd_s: &str,
    args_ptr: *const AxonStr,
    args_count: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let args: Vec<String> = if args_ptr.is_null() || args_count <= 0 {
        Vec::new()
    } else {
        let slice = unsafe { std::slice::from_raw_parts(args_ptr, args_count as usize) };
        slice
            .iter()
            .map(|a| unsafe { a.as_str() }.to_string())
            .collect()
    };
    let (text, is_err) = match std::process::Command::new(cmd_s).args(&args).output() {
        Ok(output) if output.status.success() => {
            (String::from_utf8_lossy(&output.stdout).into_owned(), false)
        }
        Ok(output) => {
            let code = output
                .status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string());
            let stderr = String::from_utf8_lossy(&output.stderr);
            (
                format!("exec `{cmd_s}` exited {code}: {}", stderr.trim()),
                true,
            )
        }
        Err(e) => (format!("exec `{cmd_s}` failed: {e}"), true),
    };
    let len = text.len();
    let buf = unsafe {
        let p = libc_malloc(len + 1);
        std::ptr::copy_nonoverlapping(text.as_ptr(), p, len);
        *p.add(len) = 0;
        p
    };
    unsafe {
        *out_len = if is_err { -(len as i64) } else { len as i64 };
        *out_ptr = buf;
    }
}

/// Write `content` to `path`.  Returns 0 on success; on error returns the error
/// message length (positive) and writes the message to `*out_ptr`.
#[no_mangle]
pub extern "C" fn __axon_write_file(
    path_ptr: *const u8,
    path_len: i64,
    content_ptr: *const u8,
    content_len: i64,
    out_err_len: *mut i64,
    out_err_ptr: *mut *mut u8,
) {
    let path = unsafe {
        let s = std::slice::from_raw_parts(path_ptr, path_len as usize);
        std::str::from_utf8_unchecked(s)
    };
    let content = unsafe { std::slice::from_raw_parts(content_ptr, content_len as usize) };
    match std::fs::write(path, content) {
        Ok(()) => unsafe {
            *out_err_len = 0;
            *out_err_ptr = std::ptr::null_mut();
        },
        Err(e) => {
            let msg = e.to_string();
            let len = msg.len();
            let buf = unsafe {
                let p = libc_malloc(len + 1);
                std::ptr::copy_nonoverlapping(msg.as_ptr(), p, len);
                *p.add(len) = 0;
                p
            };
            unsafe {
                *out_err_len = len as i64;
                *out_err_ptr = buf;
            }
        }
    }
}

// ── Phase 4: Time builtins ─────────────────────────────────────────────────────

/// Suspend the current thread for at least `ms` milliseconds.
#[no_mangle]
pub extern "C" fn __axon_sleep_ms(ms: i64) {
    // Under a virtual clock, advance the timeline rather than blocking — the
    // program still observes `ms` elapsed. Matches the interpreter.
    if vclock::advance(ms) {
        return;
    }
    if ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(ms as u64));
    }
}

/// Return the current wall-clock time as milliseconds since the Unix epoch.
#[no_mangle]
pub extern "C" fn __axon_now_ms() -> i64 {
    // Honour the virtual clock so a native binary replays like the interpreter
    // does (I-2). This duplicates `axon-core`'s `clock.rs` because axon-core does
    // not depend on axon-rt; `scripts/clock_parity.sh` is what keeps the two
    // honest. Precedent: native silently ignored AXON_AI_MOCK until that was
    // found and fixed the same way.
    if let Some(t) = vclock::now_ms() {
        return t;
    }
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Monotonic nanoseconds for timing (`now_ns`). `std::time::Instant` (which is
/// `CLOCK_MONOTONIC` on Linux) relative to a process-local anchor taken at the
/// FIRST read — the same origin `axon-core`'s `host::monotonic_ns` uses, so the
/// two engines agree on what the number means. Only differences are
/// meaningful; it never decreases and never follows wall-clock jumps.
///
/// Under `AXON_CLOCK` it reads the SAME virtual timeline as `__axon_now_ms`, as
/// ns since the configured start (`(virtual_ms - start_ms) * 1_000_000`) and
/// advances it by one tick — mirroring `clock::now_ns`;
/// `scripts/clock_parity.sh` pins the agreement.
#[no_mangle]
pub extern "C" fn __axon_now_ns() -> i64 {
    if let Some(t) = vclock::now_ns() {
        return t;
    }
    static ANCHOR: std::sync::LazyLock<std::time::Instant> =
        std::sync::LazyLock::new(std::time::Instant::now);
    i64::try_from(ANCHOR.elapsed().as_nanos()).unwrap_or(i64::MAX)
}

/// Refuse to run a native binary under an INTERPRETER-ONLY control.
///
/// Neither variable is read anywhere in `codegen/` or in this crate's host
/// paths, so a native binary silently ignores both. Measured on a program whose
/// only effect is one `write_file`:
///
/// ```text
/// interp  AXON_REPLAY=j axon run w.ax  -> "done", exit 0, file NOT created
/// native  AXON_REPLAY=j ./wbin         -> "done", exit 0, file CREATED
/// ```
///
/// The native run looks exactly like a successful replay and performs the
/// effect anyway. `scripts/replay_host_gate.sh` states the stake in its own
/// header: "a replay that quietly consults live state produces an
/// authoritative-looking transcript of a run that never happened, which is
/// strictly worse for an auditor than having no replay at all."
///
/// `AXON_RECORD` is refused for the mirror reason: a native run would write NO
/// journal, and an empty journal is indistinguishable from a run that touched
/// nothing.
///
/// REFUSAL, not implementation. Native replay would mean routing every host
/// call through a journal in `axon-rt`, which is a substantial piece of work;
/// refusing costs nothing and converts a silent wrong answer into an explicit
/// one. This is a RUN-time check because these variables are only ever set at
/// run time — the build-time refusal used for `AXON_ALLOWED_EFFECTS` cannot
/// apply. It is consistent with what this crate already does: it reads
/// `AXON_CLOCK`, `AXON_AI_MOCK` and `AXON_MAX_DEPTH` at runtime today.
///
/// CORRECTION. The sentence above once read that the build-time refusal used
/// for `AXON_ALLOWED_EFFECTS` "cannot apply" here because that variable is
/// only ever set at build time. That was wrong, and it is the assumption that
/// kept D-002 open after it was declared fixed: the ceiling is a RUN-time
/// control, and a build-time refusal only stops you COMPILING while one
/// happens to be set. Measured — a binary built with no ceiling and run under
/// `AXON_ALLOWED_EFFECTS=Pure` printed "IO HAPPENED" and exited 0, where
/// `axon run` on the same source exited 8. That is the production shape, since
/// `axon-guest-init` reads the ceiling from MMDS and execs a payload built
/// earlier. Both ceilings are therefore in the list below.
#[no_mangle]
pub extern "C" fn __axon_rt_refuse_interp_only_env() {
    // A TABLE, not a `match` with a catch-all. The previous shape ended in
    // `_ =>`, so any variable added to the list silently inherited the audit
    // ledger's consequence text — a new control would have been refused with a
    // sentence describing a different control. Pairing each name with its own
    // consequence makes that unrepresentable rather than merely unlikely.
    const REFUSED: &[(&str, &str)] = &[
        (
            "AXON_REPLAY",
            "perform the effects for real while looking like a replay",
        ),
        (
            "AXON_RECORD",
            "record nothing, leaving an empty journal that reads as a run which \
             touched nothing",
        ),
        // Measured: interp wrote 2 ledger entries for one `write_file`; the
        // native binary did not create the ledger file at all.
        (
            "AXON_AUDIT_LEDGER",
            "perform capability-bearing operations while writing NO audit \
             entries — a ledger indistinguishable from a run that did nothing",
        ),
        // Measured, with one cache and one program: `axon run` returned the
        // cached response with no key set; the native binary ignored the cache
        // and reached for the live API ("ANTHROPIC_API_KEY is not set"). With
        // a key present that is a live, billed call — under a variable whose
        // documented promise is "no live call / mock / API key".
        (
            "AXON_AI_REPLAY",
            "make LIVE model calls while the operator believes the run is \
             replayed — billing real tokens and returning fresh answers under \
             a variable that promises neither",
        ),
        // Measured: same 3-line program, same `AXON_ALLOWED_EFFECTS=Pure`.
        // `axon run` refused with exit 8; a binary built earlier printed
        // "IO HAPPENED" and exited 0.
        (
            "AXON_ALLOWED_EFFECTS",
            "perform every effect the ceiling forbids, with no warning and \
             exit 0 — a ceiling the interpreter enforces and this engine \
             cannot",
        ),
        // The ambient path/host scope is read by the interpreter only, exactly
        // as the effect ceiling above is: a native or wasi binary would run
        // every write, read and connect the scope forbids.
        (
            "AXON_ALLOWED_FS_READ",
            "read every path the scope forbids, with no warning and exit 0 — \
             a read scope the interpreter enforces and this engine cannot",
        ),
        (
            "AXON_ALLOWED_FS_WRITE",
            "write every path the scope forbids, with no warning and exit 0 — \
             a write scope the interpreter enforces and this engine cannot",
        ),
        (
            "AXON_ALLOWED_NET",
            "reach every host the scope forbids, with no warning and exit 0 — \
             a host scope the interpreter enforces and this engine cannot",
        ),
        (
            "AXON_BUDGET_TOKENS",
            "spend AI tokens past a cap the operator set and the program \
             cannot raise",
        ),
        (
            "AXON_CEILING",
            "run past every bound in the operator's ceiling file (effects, \
             fs/net scope, AI tokens, depth, steps, wall clock) — none of \
             which this engine reads",
        ),
        // ceilings CE-5: the step and wall-clock ceilings are counted by the
        // interpreter only.
        (
            "AXON_MAX_STEPS",
            "run past the step ceiling the operator set, to completion or \
             forever — a bound the interpreter counts and this engine cannot",
        ),
        (
            "AXON_WALL_MS",
            "run past the wall-clock ceiling the operator set — a bound the \
             interpreter checks and this engine cannot",
        ),
        (
            "AXON_REQUIRE_IMPORTS_DIGEST",
            "run imported code no one checked against the approved closure — \
             a built binary cannot recompute the modules it was linked from",
        ),
    ];
    for (var, consequence) in REFUSED {
        if std::env::var_os(var).is_some() {
            // Name the engine ACCURATELY. This refusal is emitted for
            // wasm32-wasip1 as well as native, and a wasi guest told it is a
            // "NATIVELY BUILT binary" sends the reader looking at the wrong
            // engine — the same class of misreport this control exists to
            // prevent, just smaller.
            let engine = if cfg!(target_arch = "wasm32") {
                "a COMPILED wasm binary"
            } else {
                "a NATIVELY BUILT binary"
            };
            eprintln!(
                "axon: `{var}` is set, but this is {engine} and \
                 that control is honoured by the interpreter only.\n  \
                 Refusing to run: continuing would {consequence}.\n  \
                 Run the program with `axon run`, which implements it."
            );
            std::process::exit(2);
        }
    }
}

/// Seed the C RNG that native `random_i64`/`random_f64` lower to.
///
/// Native codegen emits a bare `rand()` and NOTHING ever called `srand`, so a
/// natively built binary produced the SAME "random" value on every run, on
/// every machine, and ignored `AXON_SEED` entirely. Measured on one program:
///
/// ```text
/// interp   seed=1 -> 269761   seed=42 -> 75435    seed=999 -> 243488
/// native   seed=1 -> 289383   seed=42 -> 289383   seed=999 -> 289383
/// ```
///
/// Two defects in one: a documented control (`AXON_SEED`) silently dropped by
/// one engine, and — worse, because it is not a parity question — randomness
/// that is not random. `CLAUDE.md` gives `AXON_CLOCK` the caveat "Honoured by
/// interp AND native"; the `AXON_SEED` row carries no engine caveat at all, so
/// a reader has no way to know.
///
/// Called once from `main`'s prologue, alongside the recursion guard and the
/// adaptive registry. When `AXON_SEED` is unset the seed comes from the clock,
/// which restores ordinary randomness; when it is set the run is reproducible,
/// which is what the variable is for.
///
/// Gated on `cfg(unix)`, which is how `libc` is DECLARED in this crate's
/// manifest — not on `not(target_arch = "wasm32")`. The first version of this
/// function was ungated and broke the wasm32 build of `axon-rt` outright
/// (E0433: unresolved crate `libc`), taking eight wasm parity harnesses down
/// with it. Gating on the architecture would have fixed the symptom and left
/// the same hole on Windows; gating on the same predicate as the dependency
/// cannot drift from it.
///
/// The fallback arm is a no-op rather than absent, so the symbol every
/// prologue calls always exists.
///
/// D-012, PARTLY CLOSED. This was gated `cfg(unix)` alone while codegen also
/// skipped the call for every wasm target, so a wasm artifact honoured no seed.
/// The gap was worse than "honours no seed" suggests, and worse along the axis
/// this function's own history calls out as the more serious half: measured on
/// wasm32-wasip1, `random_i64(1, 1000000)` twice returned 1 and 883707 on EVERY
/// run and under EVERY seed. Not unreproducible — never random. "Honours no
/// seed" reads as "varies, but you cannot pin it"; the truth was the exact
/// opposite.
///
/// WASI is therefore seeded like unix now (it has both a libc and a clock).
/// wasm32-unknown-unknown still is not: it has neither, so there is nothing to
/// seed and nothing to seed it from. That half of D-012 stays open, and stays
/// distinct — the two wasm targets are not one engine.
#[cfg(any(unix, target_os = "wasi"))]
#[no_mangle]
pub extern "C" fn __axon_rt_seed_rng() {
    let seed = match std::env::var("AXON_SEED")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        Some(s) => s,
        None => std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1),
    };
    // SAFETY: `srand` takes an unsigned int and returns nothing.
    unsafe { libc::srand(seed as libc::c_uint) };
}

/// No-op seeding where there is no `libc` to seed. The symbol must still
/// exist: `main`'s prologue emits a call to it unconditionally on non-wasm
/// targets, so removing it would trade a compile error for a link error.
#[cfg(not(any(unix, target_os = "wasi")))]
#[no_mangle]
pub extern "C" fn __axon_rt_seed_rng() {}

/// Deterministic virtual clock for the NATIVE runtime — the mirror of
/// `axon-core`'s `clock.rs`. See that module for the full rationale; the short
/// version is that a monotonic virtual clock (not a frozen one) is what lets a
/// run that reads the time be replayed without changing what the program
/// computes.
///
/// `AXON_CLOCK=<start_ms>` or `<start_ms>:<tick_ms>`; tick defaults to 1 and may
/// be 0 for a clock that only moves when `sleep_ms` advances it.
mod vclock {
    use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

    static ENABLED: AtomicBool = AtomicBool::new(false);
    static INITIALIZED: AtomicBool = AtomicBool::new(false);
    static CURRENT: AtomicI64 = AtomicI64::new(0);
    static TICK: AtomicI64 = AtomicI64::new(1);
    /// The configured start: the origin of the virtual `now_ns`.
    static START: AtomicI64 = AtomicI64::new(0);

    fn init_from_env() {
        if INITIALIZED.swap(true, Ordering::SeqCst) {
            return;
        }
        let Ok(raw) = std::env::var("AXON_CLOCK") else {
            return;
        };
        let raw = raw.trim();
        if raw.is_empty() {
            return;
        }
        let (start, tick) = match raw.split_once(':') {
            Some((s, t)) => (s.trim().parse::<i64>(), t.trim().parse::<i64>().ok()),
            None => (raw.parse::<i64>(), None),
        };
        // Malformed input leaves the clock OFF rather than inventing a timeline.
        if let Ok(start) = start {
            CURRENT.store(start, Ordering::SeqCst);
            START.store(start, Ordering::SeqCst);
            TICK.store(tick.unwrap_or(1).max(0), Ordering::SeqCst);
            ENABLED.store(true, Ordering::SeqCst);
        }
    }

    fn enabled() -> bool {
        init_from_env();
        ENABLED.load(Ordering::SeqCst)
    }

    /// The virtual "now", advancing by `tick`. `None` → use the real clock.
    pub fn now_ms() -> Option<i64> {
        if !enabled() {
            return None;
        }
        Some(CURRENT.fetch_add(TICK.load(Ordering::SeqCst), Ordering::SeqCst))
    }

    /// The virtual clock read in ns SINCE THE CONFIGURED START —
    /// `(virtual_ms - start_ms) * 1_000_000`, advancing by `tick` like a
    /// `now_ms` read. Relative, because an epoch-scale start in ns overflows
    /// i64 (see `clock::now_ns` in axon-core). `None` → use the real clock.
    pub fn now_ns() -> Option<i64> {
        now_ms().map(|ms| {
            ms.saturating_sub(START.load(Ordering::SeqCst))
                .max(0)
                .saturating_mul(1_000_000)
        })
    }

    /// Advance by `ms`. `false` → the caller should really sleep.
    pub fn advance(ms: i64) -> bool {
        if !enabled() {
            return false;
        }
        CURRENT.fetch_add(ms.max(0), Ordering::SeqCst);
        true
    }
}

// ── Phase 10: i64_to_str_radix ────────────────────────────────────────────────

/// Convert `n` to a string in the given `base` (2–36).
///
/// Negative numbers get a `'-'` prefix.  Bases outside [2, 36] produce an
/// empty string.  The caller owns the returned buffer (heap-allocated with
/// `std::alloc`); it is never freed by the runtime (no GC in Phase 1–10).
///
/// Out-params: `*out_len` receives the byte length; `*out_ptr` receives the
/// pointer to the first byte of a NUL-terminated buffer.
/// Format a 64-bit value as UNSIGNED decimal.
///
/// `to_str` routes through `__axon_i64_to_str_radix`, which formats SIGNED — so
/// a `u64` whose top bit is set printed as a negative number: `as_u64(-1)` gave
/// `-1` natively where the interpreter gives `18446744073709551615`. The
/// narrow unsigned types avoid this because they are ZERO-extended to i64 on
/// the way in; at 64 bits there is no widening left to do, so the formatter
/// itself has to know.
#[no_mangle]
pub extern "C" fn __axon_u64_to_str(n: i64, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let s = (n as u64).to_string();
    let bytes = s.into_bytes().into_boxed_slice();
    let len = bytes.len() as i64;
    let ptr = Box::into_raw(bytes) as *mut u8;
    unsafe {
        *out_len = len;
        *out_ptr = ptr;
    }
}

#[no_mangle]
pub extern "C" fn __axon_i64_to_str_radix(
    n: i64,
    base: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    // Validate base. I-2: the interpreter PANICS on an out-of-range base
    // (`i64_to_str_radix: radix must be 2..=36, got N`, exit 101); native used to
    // return an empty string + exit 0 — a soundness divergence (it silently
    // accepted an invalid base). Panic identically. (`to_str(i64)` always passes
    // base 10, so this never fires on that path.)
    if !(2..=36).contains(&base) {
        eprintln!("axon: panic: i64_to_str_radix: radix must be 2..=36, got {base}");
        std::process::exit(RUNTIME_PANIC_EXIT_CODE);
    }
    let base = base as u64;

    // Handle sign.
    let negative = n < 0;
    // Use u64 to avoid overflow on i64::MIN.
    let mut value: u64 = if negative {
        (n as i128).unsigned_abs() as u64
    } else {
        n as u64
    };

    // Build digits in reverse into a fixed-size stack buffer.
    // Max digits: base-2 gives 64 digits; +1 for sign; +1 for NUL = 66.
    let mut tmp = [0u8; 66];
    let mut pos = 66usize;

    // NUL terminator at the very end.
    pos -= 1;
    tmp[pos] = 0;

    // Digits.
    loop {
        pos -= 1;
        let digit = (value % base) as u8;
        tmp[pos] = if digit < 10 {
            b'0' + digit
        } else {
            b'a' + (digit - 10)
        };
        value /= base;
        if value == 0 {
            break;
        }
    }

    // Sign.
    if negative {
        pos -= 1;
        tmp[pos] = b'-';
    }

    let len = 65 - pos; // excludes the NUL at index 65
    let buf = unsafe { libc_malloc(len + 1) };
    unsafe {
        std::ptr::copy_nonoverlapping(tmp.as_ptr().add(pos), buf, len + 1);
        *out_len = len as i64;
        *out_ptr = buf;
    }
}

/// `%.6g`-format an f64, matching the interpreter oracle (interp/value.rs
/// `fmt_g`, which the differential fuzzer converged onto C's snprintf("%.6g")).
/// Copied here VERBATIM so codegen's to_str_f64 can delegate instead of calling
/// libc snprintf — making native==interp by construction AND unblocking f64
/// printing on the browser target (wasm32-unknown-unknown, no libc). KEEP IN SYNC
/// with interp `fmt_g`.
fn axon_fmt_g(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.into();
    }
    let p: i32 = 6;
    let e = x.abs().log10().floor() as i32;
    if e < -4 || e >= p {
        let raw = format!("{:.*e}", (p - 1) as usize, x);
        let (mantissa, exp) = raw.split_once('e').unwrap_or((raw.as_str(), "0"));
        let mut m = mantissa.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        let exp_n: i32 = exp.parse().unwrap_or(0);
        let sign = if exp_n < 0 { '-' } else { '+' };
        return format!("{m}e{sign}{:02}", exp_n.abs());
    }
    let decimals = (p - 1 - e).max(0) as usize;
    let mut s = format!("{:.*}", decimals, x);
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// `to_str_f64(x)` → `%.6g` string via the shared `axon_fmt_g` (no libc snprintf).
#[no_mangle]
pub extern "C" fn __axon_f64_to_str(x: f64, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let s = axon_fmt_g(x);
    unsafe { write_str_out(&s, out_len, out_ptr) }
}

/// Write a str result via out-params: malloc a NUL-terminated buffer, copy the
/// string bytes, set *out_len and *out_ptr.  Caller owns the returned buffer.
#[inline(never)]
unsafe fn write_str_out(s: &str, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let len = s.len();
    let buf = libc_malloc(len + 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf, len);
        *buf.add(len) = 0; // NUL-terminate
        *out_len = len as i64;
        *out_ptr = buf;
    }
}

// ── R1 Batch 2b: str_repeat ───────────────────────────────────────────────────
/// `str_repeat(s, n)` — repeats string `s` `n` times (n clamped to max(0,n)).
/// Uses the out-param convention: the caller allocates slots; this function
/// mallocs the result and writes {byte_length, buffer_ptr}. The result's size
/// is checked before allocating: too large exits 101 with the interpreter's
/// `str_repeat: result too large` (checker-soundness-2 CS2-2).
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_repeat(s: AxonStr, n: i64, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let src = unsafe { s.as_str() };
    let result = str_repeat_checked(src, n);
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

/// The byte size of `n` copies of a `len`-byte string, `None` when it exceeds
/// the largest allocation (`isize::MAX`).
fn str_repeat_size(len: usize, n: i64) -> Option<usize> {
    len.checked_mul(n.max(0) as usize)
        .filter(|&t| t <= isize::MAX as usize)
}

fn str_repeat_checked(src: &str, n: i64) -> String {
    let count = n.max(0) as usize;
    let mut out = String::new();
    match str_repeat_size(src.len(), n) {
        Some(t) if out.try_reserve_exact(t).is_ok() => {}
        _ => {
            eprintln!(
                "axon: panic: str_repeat: result too large ({count} copies of a {}-byte string)",
                src.len()
            );
            std::process::exit(RUNTIME_PANIC_EXIT_CODE);
        }
    }
    if !src.is_empty() {
        for _ in 0..count {
            out.push_str(src);
        }
    }
    out
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_repeat(
    s_len: i64,
    s_ptr: *const u8,
    n: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let src = unsafe {
        AxonStr {
            len: s_len,
            ptr: s_ptr,
        }
        .as_str()
    };
    let result = str_repeat_checked(src, n);
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

// ── R1 Batch 2b: str_slice ────────────────────────────────────────────────────
/// `str_slice(s, start, end)` — byte-indexed slice of `s`.
/// Clamps start to [0, len], end to [start, len]; returns "" if byte range
/// crosses a UTF-8 boundary (s.get returns None).
/// R42 §2 / E2200 — refuse a byte range that splits a UTF-8 character.
///
/// `str::get(a..b)` returns `None` for a non-boundary range, and both engines
/// used to `unwrap_or("")` it. That turned the language card's own taught
/// per-character idiom, `str_eq(str_slice(s, i, i + 1), " ")`, into
/// `str_eq("", " ")` on every non-ASCII input — a silent wrong answer, which is
/// the failure mode this project refuses everywhere else.
///
/// Rounding to the nearest boundary was rejected: it swaps one silent wrong
/// answer for another the caller cannot detect. The message text is kept
/// byte-identical to the interpreter's so `utf8_boundary_parity.sh` compares
/// output, not just exit codes.
#[cfg(not(target_arch = "wasm32"))]
fn str_slice_boundary_panic(start: usize, end: usize) -> ! {
    eprintln!(
        "axon: panic: str_slice: E2200 byte range {start}..{end} splits a UTF-8 character \
         (slice on character boundaries, or use str_char_slice)"
    );
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_slice(
    s: AxonStr,
    start: i64,
    end: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let src = unsafe { s.as_str() };
    let start = (start.max(0) as usize).min(src.len());
    let end = (end.max(0) as usize).min(src.len());
    let start = start.min(end);
    if !src.is_char_boundary(start) || !src.is_char_boundary(end) {
        str_slice_boundary_panic(start, end);
    }
    let slice = &src[start..end];
    unsafe { write_str_out(slice, out_len, out_ptr) }
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_slice(
    s_len: i64,
    s_ptr: *const u8,
    start: i64,
    end: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let src = unsafe {
        AxonStr {
            len: s_len,
            ptr: s_ptr,
        }
        .as_str()
    };
    let start = (start.max(0) as usize).min(src.len());
    let end = (end.max(0) as usize).min(src.len());
    let start = start.min(end);
    // Same E2200 refusal as native/interp. wasm32 has no `process::exit` here,
    // so this aborts — the wasm host reports a trap, which is the substrate's
    // equivalent of the panic-class exit and keeps the three engines from
    // disagreeing about whether a split range is legal.
    if !src.is_char_boundary(start) || !src.is_char_boundary(end) {
        core::panic!("axon: panic: str_slice: E2200 byte range splits a UTF-8 character");
    }
    let slice = &src[start..end];
    unsafe { write_str_out(slice, out_len, out_ptr) }
}

/// `str_pad_start(s, width, fill)` / `str_pad_end` — pad with the first CHAR of
/// `fill` repeated `width - s.len()` times, matching the interpreter exactly
/// (`fill.chars().next().unwrap_or(' ')`, byte-length threshold `s.len() >=
/// width`). The old inline codegen `memset`'d the first BYTE of fill, so a
/// multibyte fill char (`★`, `é`) produced INVALID UTF-8 (`0xE2 0xE2 …`) and
/// padded to exactly `width` bytes rather than `width - s.len()` whole chars.
/// I-2-canonical. Same multi-arg str→str out-param ABI as str_repeat.
fn axon_str_pad(s: &str, width: i64, fill: &str, start: bool) -> String {
    let width = width.max(0) as usize;
    let fill_char = fill.chars().next().unwrap_or(' ');
    if s.len() >= width {
        s.to_string()
    } else {
        let pad = fill_char.to_string().repeat(width - s.len());
        if start {
            format!("{}{}", pad, s)
        } else {
            format!("{}{}", s, pad)
        }
    }
}
macro_rules! axon_str_pad_fn {
    ($name:ident, $start:expr) => {
        #[no_mangle]
        #[cfg(not(target_arch = "wasm32"))]
        pub extern "C" fn $name(
            s: AxonStr,
            width: i64,
            fill: AxonStr,
            out_len: *mut i64,
            out_ptr: *mut *mut u8,
        ) {
            let result = axon_str_pad(
                unsafe { s.as_str() },
                width,
                unsafe { fill.as_str() },
                $start,
            );
            unsafe { write_str_out(&result, out_len, out_ptr) }
        }
        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn $name(
            s_len: i64,
            s_ptr: *const u8,
            width: i64,
            fill_len: i64,
            fill_ptr: *const u8,
            out_len: *mut i64,
            out_ptr: *mut *mut u8,
        ) {
            let s = AxonStr {
                len: s_len,
                ptr: s_ptr,
            };
            let fill = AxonStr {
                len: fill_len,
                ptr: fill_ptr,
            };
            let result = axon_str_pad(
                unsafe { s.as_str() },
                width,
                unsafe { fill.as_str() },
                $start,
            );
            unsafe { write_str_out(&result, out_len, out_ptr) }
        }
    };
}
axon_str_pad_fn!(__axon_str_pad_start, true);
axon_str_pad_fn!(__axon_str_pad_end, false);

// ── BUG_HUNT #37: parse_int Err message (echoes the input, like the interp) ──
/// Build the `parse_int` error message for a failed input, matching the
/// interpreter's I-2-canonical form `` could not parse `<input>` as a base-10
/// integer ``. Codegen calls this from the Err branch (it has the input str)
/// instead of emitting a static message, so native==interp on the message too.
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_parse_int_err(
    input_len: i64,
    input_ptr: *const u8,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_parse_int_err_impl(
        unsafe {
            AxonStr {
                len: input_len,
                ptr: input_ptr,
            }
            .as_str()
        },
        out_len,
        out_ptr,
    )
}
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_parse_int_err(input: AxonStr, out_len: *mut i64, out_ptr: *mut *mut u8) {
    __axon_parse_int_err_impl(unsafe { input.as_str() }, out_len, out_ptr)
}
fn __axon_parse_int_err_impl(src: &str, out_len: *mut i64, out_ptr: *mut *mut u8) {
    // Mirror the interpreter (interp/builtins.rs): a radix-prefixed input gets a
    // hint, tested on the trimmed input; the message echoes the raw input.
    let lower = src.trim().to_ascii_lowercase();
    let hint = if lower.starts_with("0x") || lower.starts_with("0o") || lower.starts_with("0b") {
        " (parse_int is base-10 only; strip the radix prefix)"
    } else {
        ""
    };
    let msg = format!("could not parse `{src}` as a base-10 integer{hint}");
    unsafe { write_str_out(&msg, out_len, out_ptr) }
}

// ── BUG_HUNT #22: parse_int_radix (radix-aware integer parse) ─────────────────
/// `parse_int_radix(s, base) -> Result<i64, str>`. The whole parse lives here
/// (the delegate-to-rt pattern, like #37/#38/#39) so codegen only assembles the
/// Result struct. On success writes `*out_ok = 1` and `*out_val = n`. On failure
/// writes `*out_ok = 0` and the error message via `out_len`/`out_ptr` (the same
/// ±/buffer convention `write_str_out` uses). Semantics are byte-identical to
/// the interpreter (`interp.rs` `parse_int_radix`): a matching radix prefix
/// (`0x`/`0o`/`0b`) is stripped, a leading `-` is preserved, an out-of-range
/// base or bad digit is a recoverable Err — never a panic.
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_parse_int_radix(
    s_len: i64,
    s_ptr: *const u8,
    base: i64,
    out_ok: *mut i64,
    out_val: *mut i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_parse_int_radix_impl(
        unsafe {
            AxonStr {
                len: s_len,
                ptr: s_ptr,
            }
            .as_str()
        },
        base,
        out_ok,
        out_val,
        out_len,
        out_ptr,
    )
}
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_parse_int_radix(
    s: AxonStr,
    base: i64,
    out_ok: *mut i64,
    out_val: *mut i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_parse_int_radix_impl(
        unsafe { s.as_str() },
        base,
        out_ok,
        out_val,
        out_len,
        out_ptr,
    )
}
#[allow(clippy::too_many_arguments)]
fn __axon_parse_int_radix_impl(
    src: &str,
    base: i64,
    out_ok: *mut i64,
    out_val: *mut i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let set_ok = |n: i64| unsafe {
        *out_ok = 1;
        *out_val = n;
    };
    let set_err = |msg: &str| unsafe {
        *out_ok = 0;
        *out_val = 0;
        write_str_out(msg, out_len, out_ptr);
    };

    if !(2..=36).contains(&base) {
        set_err(&format!("parse_int_radix: base must be 2..=36, got {base}"));
        return;
    }
    let t = src.trim();
    let (sign, rest) = match t.strip_prefix('-') {
        Some(r) => ("-", r),
        None => ("", t),
    };
    let lower = rest.to_ascii_lowercase();
    let digits = match base {
        16 if lower.starts_with("0x") => &rest[2..],
        8 if lower.starts_with("0o") => &rest[2..],
        2 if lower.starts_with("0b") => &rest[2..],
        _ => rest,
    };
    let normalized = format!("{sign}{digits}");
    match i64::from_str_radix(&normalized, base as u32) {
        Ok(n) => set_ok(n),
        Err(_) => set_err(&format!("could not parse `{src}` as a base-{base} integer")),
    }
}

// ── parse_float (whole-string, I-2 with the interpreter) ──────────────────────
/// `parse_float(s) -> Result<f64, str>`. The whole parse lives here (the
/// delegate-to-rt pattern, like parse_int_radix): codegen only assembles the
/// Result. Byte-identical to the interpreter (`interp/builtins.rs` parse_float):
/// `s.trim().parse::<f64>()` — WHOLE-string (so `"12abc"` is Err, unlike libc
/// `strtod` which prefix-parses), and the Err message echoes the ORIGINAL input.
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_parse_float(
    s_len: i64,
    s_ptr: *const u8,
    out_ok: *mut i64,
    out_val: *mut f64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_parse_float_impl(
        unsafe {
            AxonStr {
                len: s_len,
                ptr: s_ptr,
            }
            .as_str()
        },
        out_ok,
        out_val,
        out_len,
        out_ptr,
    )
}
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_parse_float(
    s: AxonStr,
    out_ok: *mut i64,
    out_val: *mut f64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_parse_float_impl(unsafe { s.as_str() }, out_ok, out_val, out_len, out_ptr)
}
fn __axon_parse_float_impl(
    src: &str,
    out_ok: *mut i64,
    out_val: *mut f64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    match src.trim().parse::<f64>() {
        Ok(f) => unsafe {
            *out_ok = 1;
            *out_val = f;
        },
        Err(_) => unsafe {
            *out_ok = 0;
            *out_val = 0.0;
            write_str_out(
                &format!("could not parse `{src}` as a float"),
                out_len,
                out_ptr,
            );
        },
    }
}

// ── parse_bool (whole-string, I-2 with the interpreter) ───────────────────────
/// `parse_bool(s) -> Result<bool, str>`. Delegate-to-rt: accepts exactly
/// `"true"`/`"false"` AFTER `trim()` (so `"  true  "` is Ok, unlike the old
/// hand-emitted codegen which compared the raw bytes), `out_val` = 1/0. The Err
/// message echoes the original input, matching `interp/builtins.rs` parse_bool.
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_parse_bool(
    s_len: i64,
    s_ptr: *const u8,
    out_ok: *mut i64,
    out_val: *mut i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_parse_bool_impl(
        unsafe {
            AxonStr {
                len: s_len,
                ptr: s_ptr,
            }
            .as_str()
        },
        out_ok,
        out_val,
        out_len,
        out_ptr,
    )
}
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_parse_bool(
    s: AxonStr,
    out_ok: *mut i64,
    out_val: *mut i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    __axon_parse_bool_impl(unsafe { s.as_str() }, out_ok, out_val, out_len, out_ptr)
}
fn __axon_parse_bool_impl(
    src: &str,
    out_ok: *mut i64,
    out_val: *mut i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    match src.trim() {
        "true" => unsafe {
            *out_ok = 1;
            *out_val = 1;
        },
        "false" => unsafe {
            *out_ok = 1;
            *out_val = 0;
        },
        _ => unsafe {
            *out_ok = 0;
            *out_val = 0;
            write_str_out(
                &format!("could not parse `{src}` as a bool (expected `true` or `false`)"),
                out_len,
                out_ptr,
            );
        },
    }
}

// ── str_count (non-overlapping match count, I-2 with the interpreter) ─────────
/// `str_count(s, needle) -> i64`. Delegates to Rust's `s.matches(needle).count()`
/// — byte-identical to the interpreter (`interp/builtins.rs`). The old inline
/// codegen used a `strstr` loop that returned 0 for an empty needle (interp
/// returns one match per char boundary = char_count+1) and mis-handles an
/// embedded NUL (strstr stops at it). Returns the count directly (scalar).
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_count(s: AxonStr, needle: AxonStr) -> i64 {
    __axon_str_count_impl(unsafe { s.as_str() }, unsafe { needle.as_str() })
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_str_count(
    s_len: i64,
    s_ptr: *const u8,
    n_len: i64,
    n_ptr: *const u8,
) -> i64 {
    __axon_str_count_impl(
        unsafe {
            AxonStr {
                len: s_len,
                ptr: s_ptr,
            }
            .as_str()
        },
        unsafe {
            AxonStr {
                len: n_len,
                ptr: n_ptr,
            }
            .as_str()
        },
    )
}
fn __axon_str_count_impl(s: &str, needle: &str) -> i64 {
    s.matches(needle).count() as i64
}

// ── BUG_HUNT #38: str_reverse (char-correct, not byte-reverse) ────────────────
/// `str_reverse(s)` — reverse by Unicode scalar (char), matching the
/// interpreter (`chars().rev()`). The old inline codegen reversed BYTES, which
/// mangles any multibyte UTF-8 (`str_reverse("héllo")` → invalid bytes); this
/// is the I-2-canonical implementation codegen now calls instead.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_reverse(s: AxonStr, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let src = unsafe { s.as_str() };
    let result: String = src.chars().rev().collect();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

// wasm32 ABI bridge (R7): LLVM (codegen) expands a by-value `{i64 len, ptr}`
// struct arg into SCALARS — so codegen calls `__axon_str_reverse(i64 len,
// i32 ptr, …)`. rustc, by contrast, would pass `AxonStr` INDIRECTLY on wasm32
// (a single i32 pointer), so the by-value signature above mismatches the
// codegen call (`function signature mismatch` → trap). On wasm we therefore
// declare the EXPANDED scalar form that matches codegen exactly, and rebuild
// the AxonStr inside. (Native keeps the by-value form, which agrees there.)
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_str_reverse(
    s_len: i64,
    s_ptr: *const u8,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let s = AxonStr {
        len: s_len,
        ptr: s_ptr,
    };
    let src = unsafe { s.as_str() };
    let result: String = src.chars().rev().collect();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

/// `str_to_upper(s)` / `str_to_lower(s)` — full Unicode case mapping, matching
/// the interpreter (`str::to_uppercase` / `to_lowercase`). The old inline
/// codegen converted only ASCII `a-z`/`A-Z` byte-wise, so it DIVERGED on any
/// non-ASCII letter (`str_to_upper("héllo")` → "HéLLO" native vs "HÉLLO"
/// interp) and could not represent case maps that GROW the string (`ß`→`SS`).
/// Same str→str out-param ABI as str_reverse; `write_str_out` uses the result
/// String's own byte length, so growth is handled correctly. I-2-canonical.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_to_upper(s: AxonStr, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let result = unsafe { s.as_str() }.to_uppercase();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_str_to_upper(
    s_len: i64,
    s_ptr: *const u8,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let s = AxonStr {
        len: s_len,
        ptr: s_ptr,
    };
    let result = unsafe { s.as_str() }.to_uppercase();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_to_lower(s: AxonStr, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let result = unsafe { s.as_str() }.to_lowercase();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_str_to_lower(
    s_len: i64,
    s_ptr: *const u8,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let s = AxonStr {
        len: s_len,
        ptr: s_ptr,
    };
    let result = unsafe { s.as_str() }.to_lowercase();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

/// `str_trim(s)` / `str_trim_start` / `str_trim_end` — trim Unicode whitespace,
/// matching the interpreter (`str::trim`/`trim_start`/`trim_end`). The old inline
/// codegen trimmed every byte `<= 32`, which both UNDER-trims (keeps U+00A0 and
/// other Unicode whitespace the interp removes) and OVER-trims (strips ASCII
/// control chars like `\x01` the interp keeps — Rust's `char::is_whitespace` is
/// the Unicode White_Space set, not "byte <= 32"). Reachable via runtime strings
/// (read_file / ai_complete / str_split), not just literals. I-2-canonical.
/// Same str→str out-param ABI as str_reverse.
macro_rules! axon_str_trim_fn {
    ($name:ident, $method:ident) => {
        #[no_mangle]
        #[cfg(not(target_arch = "wasm32"))]
        pub extern "C" fn $name(s: AxonStr, out_len: *mut i64, out_ptr: *mut *mut u8) {
            let result = unsafe { s.as_str() }.$method().to_string();
            unsafe { write_str_out(&result, out_len, out_ptr) }
        }
        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn $name(
            s_len: i64,
            s_ptr: *const u8,
            out_len: *mut i64,
            out_ptr: *mut *mut u8,
        ) {
            let s = AxonStr {
                len: s_len,
                ptr: s_ptr,
            };
            let result = unsafe { s.as_str() }.$method().to_string();
            unsafe { write_str_out(&result, out_len, out_ptr) }
        }
    };
}
axon_str_trim_fn!(__axon_str_trim, trim);
axon_str_trim_fn!(__axon_str_trim_start, trim_start);
axon_str_trim_fn!(__axon_str_trim_end, trim_end);

/// `str_digits_only(s)` — keep only the ASCII digit chars, matching the
/// interpreter (`chars().filter(is_ascii_digit)`). Same str→str out-param ABI as
/// str_reverse; native takes AxonStr by value, wasm32 takes the expanded scalar
/// form (see the str_reverse ABI note above).
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_digits_only(s: AxonStr, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let src = unsafe { s.as_str() };
    let result: String = src.chars().filter(|c| c.is_ascii_digit()).collect();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_str_digits_only(
    s_len: i64,
    s_ptr: *const u8,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let s = AxonStr {
        len: s_len,
        ptr: s_ptr,
    };
    let src = unsafe { s.as_str() };
    let result: String = src.chars().filter(|c| c.is_ascii_digit()).collect();
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

/// `str_join(parts, sep)` — join a `[str]` slice with `sep`, matching the
/// interpreter (Rust `slice::join`). The slice is passed as two SCALARS
/// (`slice_len`, `slice_data` → an array of `AxonStr`, the same element layout
/// str_split produces) rather than a by-value struct, sidestepping the
/// slice-struct ABI; `sep` keeps the str by-value (native) / scalar (wasm) form.
/// `slice_data` may be null when `slice_len == 0` (empty slice → "").
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_join(
    slice_len: i64,
    slice_data: *const AxonStr,
    sep: AxonStr,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let sep = unsafe { sep.as_str() };
    let result = unsafe { join_axonstr_slice(slice_len, slice_data, sep) };
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn __axon_str_join(
    slice_len: i64,
    slice_data: *const AxonStr,
    sep_len: i64,
    sep_ptr: *const u8,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let sep = unsafe {
        AxonStr {
            len: sep_len,
            ptr: sep_ptr,
        }
        .as_str()
    };
    let result = unsafe { join_axonstr_slice(slice_len, slice_data, sep) };
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

/// Shared join body: read `slice_len` `AxonStr` elements from `slice_data` and
/// join them with `sep`. Extracted so the native + wasm entry points can't drift.
unsafe fn join_axonstr_slice(slice_len: i64, slice_data: *const AxonStr, sep: &str) -> String {
    if slice_len <= 0 || slice_data.is_null() {
        return String::new();
    }
    let n = slice_len as usize;
    let mut parts: Vec<&str> = Vec::with_capacity(n);
    for i in 0..n {
        let elem = &*slice_data.add(i);
        parts.push(elem.as_str());
    }
    parts.join(sep)
}

// ── BUG_HUNT #39: str_replace (matches Rust str::replace) ─────────────────────
/// `str_replace(s, from, to)` — replace every occurrence of `from` with `to`,
/// matching the interpreter (Rust `str::replace`). In particular an empty
/// `from` interleaves `to` between every char (and at both ends), e.g.
/// `str_replace("abc", "", "X")` → `"XaXbXcX"`. The old inline codegen skipped
/// the empty-`from` case (returned `s` unchanged) — a silent divergence.
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_str_replace(
    s: AxonStr,
    from: AxonStr,
    to: AxonStr,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let src = unsafe { s.as_str() };
    let from_s = unsafe { from.as_str() };
    let to_s = unsafe { to.as_str() };
    let result = src.replace(from_s, to_s);
    unsafe { write_str_out(&result, out_len, out_ptr) }
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn __axon_str_replace(
    s_len: i64,
    s_ptr: *const u8,
    from_len: i64,
    from_ptr: *const u8,
    to_len: i64,
    to_ptr: *const u8,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    let src = unsafe {
        AxonStr {
            len: s_len,
            ptr: s_ptr,
        }
        .as_str()
    };
    let from_s = unsafe {
        AxonStr {
            len: from_len,
            ptr: from_ptr,
        }
        .as_str()
    };
    let to_s = unsafe {
        AxonStr {
            len: to_len,
            ptr: to_ptr,
        }
        .as_str()
    };
    let result = src.replace(from_s, to_s);
    unsafe { write_str_out(&result, out_len, out_ptr) }
}

// ── ASI Layer-3: @[verify] runtime enforcement ────────────────────────────────

/// Exit code for an `@[verify]` / deploy-gate rejection. Must match the
/// interpreter's `interp::VERIFY_FAILED_EXIT_CODE` (axon-rt has no dependency
/// on axon-core, so the value is duplicated, not imported) — BUG_HUNT #26.
pub const VERIFY_FAILED_EXIT_CODE: i32 = 3;

/// Runtime panic for `@[verify(confidence OP K)]` violations.
///
/// Codegen injects a call to this symbol at every return site of an
/// `@[verify]`-annotated function whose `Uncertain<T>` return value has a
/// runtime confidence that fails the predicate.  The static `verify::check_verify`
/// pass catches *definite* violations at compile time; this runtime hook
/// catches violations whose source is unknown to the static lattice
/// (e.g. confidence flowing in from `ai_extract_uncertain_*`).
///
/// Behaviour: writes a one-line error message to stderr and exits with
/// [`VERIFY_FAILED_EXIT_CODE`] (3). A `@[verify]` violation is a *policy*
/// rejection — the artifact didn't meet its declared bound — distinct from a
/// bug-crash (SIGABRT / 101), so CI can branch on it. This mirrors the
/// interpreter, which exits 3 on the same condition (BUG_HUNT #26). Previously
/// this called `abort()`, conflating policy rejection with a programmer error.
///
/// Parameters:
/// * `fn_name_ptr` / `fn_name_len` — pointer + byte length of the offending
///   function's name (Axon `str` ABI).
/// * `op_ptr` / `op_len` — the source-level operator string (`">="`, `">"`,
///   `"<="`, `"<"`, `"=="`, `"!="`).  Used only for the message; the runtime
///   does no semantic interpretation.
/// * `ident_ptr` / `ident_len` — the SUBJECT of the predicate as written in
///   source (`"confidence"` or `"value"`).  Message-only, like `op`.
/// * `bound` — the literal `f64` from the predicate.
/// * `actual` — the runtime confidence extracted from the `Uncertain<T>`
///   value at the return site.
#[no_mangle]
pub extern "C" fn __axon_verify_panic(
    fn_name_ptr: *const u8,
    fn_name_len: i64,
    op_ptr: *const u8,
    op_len: i64,
    ident_ptr: *const u8,
    ident_len: i64,
    bound: f64,
    actual: f64,
) -> ! {
    let msg = format_verify_panic(
        verify_slice_to_str(fn_name_ptr, fn_name_len),
        verify_slice_to_str(op_ptr, op_len),
        verify_slice_to_str(ident_ptr, ident_len),
        bound,
        actual,
    );
    eprintln!("{msg}");
    std::process::exit(VERIFY_FAILED_EXIT_CODE);
}

/// Exit code for a runtime refinement-precondition violation — a non-constant
/// argument failed a parameter's `where` predicate. Must match the
/// interpreter's `interp::REFINE_VIOLATION_EXIT_CODE` (axon-rt has no dependency
/// on axon-core, so the value is duplicated, not imported). Distinct from 101
/// (bug-panic), 3 (@[verify] postcondition), 4 (corrigible), 5 (ai-policy), 2
/// (static) so a supervisor can branch on "a caller passed an out-of-contract
/// value" specifically.
pub const REFINE_VIOLATION_EXIT_CODE: i32 = 6;

/// Runtime panic for a refinement-type precondition violation in native code.
///
/// Codegen injects a guarded call to this symbol at function entry, on the
/// branch where a refined parameter's `where` predicate evaluated false (with
/// `_` bound to the actual argument). The static checker discharges the
/// predicate for compile-time-CONSTANT args (E1209); this runtime hook is the
/// spec's Z3-free fallback for NON-constant args (compiler-phase5.md §4,
/// `--proof-timeout 0`: "every predicate becomes a runtime check").
///
/// Behaviour: writes a one-line message to stderr and exits with
/// [`REFINE_VIOLATION_EXIT_CODE`] (6) — a precondition breach is the caller's
/// contract violation, distinct from a bug-crash (101) and from a `@[verify]`
/// postcondition (3). The interpreter exits 6 on the same condition, so native
/// and `axon run` agree on the observable exit code (I-2).
///
/// Parameters are the Axon `str` ABI for three build-time-known names:
/// * `fn_ptr` / `fn_len` — the function whose precondition was violated.
/// * `param_ptr` / `param_len` — the offending parameter's name.
/// * `refine_ptr` / `refine_len` — the refinement type's name.
///
/// The runtime *value* is not passed — it is not a build-time string — but the
/// names locate the violation, and the exit code is the machine-observable
/// signal the parity harness and supervisors branch on.
#[no_mangle]
pub extern "C" fn __axon_refine_panic(
    fn_ptr: *const u8,
    fn_len: i64,
    param_ptr: *const u8,
    param_len: i64,
    refine_ptr: *const u8,
    refine_len: i64,
) -> ! {
    let s = |ptr: *const u8, len: i64| -> &'static str {
        if ptr.is_null() || len <= 0 {
            "?"
        } else {
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            std::str::from_utf8(bytes).unwrap_or("?")
        }
    };
    eprintln!(
        "axon: refinement violated: parameter `{}` of `{}` violates the refinement `{}` — \
         the value does not satisfy the type's predicate",
        s(param_ptr, param_len),
        s(fn_ptr, fn_len),
        s(refine_ptr, refine_len),
    );
    std::process::exit(REFINE_VIOLATION_EXIT_CODE);
}

/// The native mirror of `axon_core::interp::returned_exit_status` — what a value
/// that fell out of `main` becomes.
///
/// Codegen routes `main`'s `i64` return through this so a native binary reports
/// the same status, and prints the same line, as `axon run` does for the same
/// return (I-2). Two hazards, both measured rather than imagined: a status is one
/// byte, so `fn main() -> i64 { 3240 }` was observed as 168; and 2..=15 and 101
/// belong to the enforcement ledger (`governance/EXIT_CODES.md`), so a program
/// whose answer was 6 was indistinguishable from a refinement violation.
///
/// A status the program STATES with `exit(n)` is a different matter and is
/// honoured as written — see [`__axon_exit_status`].
///
/// The rule is DUPLICATED rather than shared because this crate deliberately
/// depends on nothing (it is linked into every native binary). The copies are
/// held together by `scripts/exit_code_parity.sh`; change one, change both.
#[no_mangle]
pub extern "C" fn __axon_main_status(n: i64) -> i64 {
    const LEDGER_TOP: i64 = 15;
    let advice = "print it (`println(to_str(v))`) and return 0; if you MEAN a status, state it \
                  with `exit(n)`, which is honoured as written — see governance/EXIT_CODES.md";
    if n == 0 || n == 1 {
        return n;
    }
    let complaint = if (2..=LEDGER_TOP).contains(&n) || n == RUNTIME_PANIC_EXIT_CODE as i64 {
        format!(
            "axon: `main` returned {n}, and {n} is RESERVED — the exit-code ledger assigns it, \
             so exiting with it would make this run indistinguishable from a guard firing. \
             Exiting 1 instead; {advice}"
        )
    } else if !(0..=255).contains(&n) {
        format!(
            "axon: `main` returned {n}, which is not a status — a status is one byte, so the \
             caller would have seen {}. Exiting 1 instead; {advice}",
            n.rem_euclid(256)
        )
    } else {
        return n;
    };
    complain(&complaint);
    1
}

/// The native mirror of `axon_core::interp::stated_exit_status` — what `exit(n)`
/// becomes.
///
/// Stating a status is deliberate, so the ledger vocabulary is available: a
/// userland deploy gate may `exit(3)` and mean the same "policy rejection" the
/// `@[verify]` gate means (BUG_HUNT #26/#34). Only a value that is not a status
/// at all is refused — `exit(3240)` would be seen as 168.
#[no_mangle]
pub extern "C" fn __axon_exit_status(n: i64) -> i64 {
    if (0..=255).contains(&n) {
        return n;
    }
    complain(&format!(
        "axon: exit({n}) is not a status — a status is one byte, so the caller would have seen \
         {}. Exiting 1 instead; pass a value in 0..=255.",
        n.rem_euclid(256)
    ));
    1
}

/// Flush stdout before writing to stderr, so the two streams stay in the order
/// the program produced them — the interpreter does the same before every
/// diagnostic, and a differing interleaving is a parity failure.
fn complain(msg: &str) {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    eprintln!("{msg}");
}

/// The exit code for a genuine runtime panic (integer overflow, division by
/// zero, and the other checked-arithmetic traps). Matches the interpreter's
/// `interp::run` panic path, which exits 101 on `Flow::Panic` — so a native
/// binary and `axon run` report the SAME code for the same fault. (101 is also
/// Rust's own default panic exit, which is where the interpreter's value came
/// from.) Distinct from VERIFY_FAILED_EXIT_CODE (3 — a policy rejection).
pub const RUNTIME_PANIC_EXIT_CODE: i32 = 101;

/// Runtime trap for a checked-arithmetic fault in native code — integer
/// overflow (`+`/`-`/`*`) or division/remainder by zero. Emitted by codegen as a
/// guarded call on the failing branch (mirrors the `__axon_verify_panic`
/// pattern). Prints the SAME `axon: panic: <msg>` line the interpreter prints for
/// the same fault and exits 101 — NOT a raw SIGFPE (exit 136, no message) from a
/// hardware divide, and NOT a silent two's-complement wrap (the worst case: a
/// wrong answer masquerading as success, ARCHITECTURE INVARIANTS I-9). The
/// interpreter is the reference semantics (`interp/value.rs` checked
/// arithmetic); this brings native into line.
///
/// The message is formatted HERE from the operands so it matches the
/// interpreter's text byte-for-byte (the overflow message embeds the runtime
/// operand values, which codegen cannot know at IR-build time):
///   * `kind` 0 — overflow → `"integer overflow: {a} {op} {b} exceeds i64"`
///   * `kind` 1 — div by zero → `"integer division by zero"`
///   * `kind` 2 — remainder by zero → `"integer remainder by zero"`
///
/// `op_ptr`/`op_len` are the Axon `str` ABI for the operator glyph (`"+"`,
/// `"-"`, `"*"`) used only in the overflow message; ignored for kinds 1/2.
#[no_mangle]
pub extern "C" fn __axon_arith_panic(
    kind: i64,
    op_ptr: *const u8,
    op_len: i64,
    a: i64,
    b: i64,
) -> ! {
    let msg = match kind {
        1 => "integer division by zero".to_string(),
        2 => "integer remainder by zero".to_string(),
        _ => {
            let op = if op_ptr.is_null() || op_len <= 0 {
                "+"
            } else {
                let bytes = unsafe { std::slice::from_raw_parts(op_ptr, op_len as usize) };
                std::str::from_utf8(bytes).unwrap_or("+")
            };
            format!("integer overflow: {a} {op} {b} exceeds i64")
        }
    };
    eprintln!("axon: panic: {msg}");
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

/// Runtime trap for an out-of-bounds array/slice index in native code. Emitted
/// by codegen as a guarded call before every `a[i]` load when `i < 0 || i >=
/// len`. Prints the SAME message the interpreter prints (`index {idx} out of
/// bounds (len {len})`, eval.rs) and exits 101 — NOT an unchecked raw GEP read
/// (which returns garbage / reads arbitrary memory at exit 0, both a
/// silent-wrong-result I-9 violation AND a memory-safety hole). `idx` is the
/// signed index as written (a negative index prints as negative, matching the
/// interpreter, which casts to usize and overflows the bound).
#[no_mangle]
pub extern "C" fn __axon_bounds_panic(idx: i64, len: i64) -> ! {
    eprintln!("axon: panic: index {idx} out of bounds (len {len})");
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

/// Generic runtime panic with a caller-supplied message (Axon `str` ABI). For
/// faults whose message is a fixed string known at IR-build time — e.g.
/// `arr_max_i64: array is empty`. Codegen emits the message as a global string
/// and calls this on the fault branch, so native prints the SAME `axon: panic:
/// <msg>` line the interpreter prints and exits 101 (previously native called
/// the bare C `exit(101)` with NO message, diverging from the interpreter's
/// text).
#[no_mangle]
pub extern "C" fn __axon_msg_panic(msg_ptr: *const u8, msg_len: i64) -> ! {
    let msg = if msg_ptr.is_null() || msg_len <= 0 {
        "runtime panic"
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(msg_ptr, msg_len as usize) };
        std::str::from_utf8(bytes).unwrap_or("runtime panic")
    };
    eprintln!("axon: panic: {msg}");
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

/// Like `__axon_msg_panic`, but appends a runtime i64 to the message — for the
/// interpreter messages that interpolate a value, e.g. `arr_chunk: chunk size
/// must be positive, got <n>`. Prints `axon: panic: <msg><n>` and exits 101, so
/// native matches the interpreter's stderr text byte-for-byte.
#[no_mangle]
pub extern "C" fn __axon_msg_panic_i64(msg_ptr: *const u8, msg_len: i64, n: i64) -> ! {
    let msg = if msg_ptr.is_null() || msg_len <= 0 {
        ""
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(msg_ptr, msg_len as usize) };
        std::str::from_utf8(bytes).unwrap_or("")
    };
    eprintln!("axon: panic: {msg}{n}");
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

/// native-parity NP-5: the interpreter's `alloc_array_err` text for an
/// `arr_range`/`arr_repeat` whose storage cannot be allocated. `kind` 0: the
/// byte size exceeds `isize::MAX` (std's `CapacityOverflow`); 1: `malloc`
/// returned null (std's `AllocError`). The reasons are std's
/// `TryReserveError` `Display` texts, pinned by a test below.
fn format_alloc_array_panic(name: &str, count: u64, kind: i64) -> String {
    let reason = if kind == 0 {
        "the computed capacity exceeded the collection's maximum"
    } else {
        "the memory allocator returned an error"
    };
    format!("{name}: cannot allocate an array of {count} elements (memory allocation failed because {reason})")
}

/// native-parity NP-5: prints `axon: panic: <format_alloc_array_panic>` and
/// exits 101, the interpreter's line for the same refused allocation (native
/// used to die in the SIGSEGV handler saying "stack overflow").
#[no_mangle]
pub extern "C" fn __axon_alloc_array_panic(
    name_ptr: *const u8,
    name_len: i64,
    count: u64,
    kind: i64,
) -> ! {
    let name = if name_ptr.is_null() || name_len <= 0 {
        ""
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(name_ptr, name_len as usize) };
        std::str::from_utf8(bytes).unwrap_or("")
    };
    eprintln!(
        "axon: panic: {}",
        format_alloc_array_panic(name, count, kind)
    );
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

// ── assert_eq panic helpers (I-2 stderr text + values) ───────────────────────
// The interpreter prints `axon: panic: assertion failed: <a> != <b>` to STDERR
// with the ACTUAL values; native codegen used to printf a generic message to
// STDOUT (wrong stream, no values, no prefix). These print the interpreter's
// exact line (same Rust Display/Debug formatting) and exit 101.
#[no_mangle]
pub extern "C" fn __axon_assert_eq_i64_panic(a: i64, b: i64) -> ! {
    eprintln!("axon: panic: assertion failed: {a} != {b}");
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}
#[no_mangle]
pub extern "C" fn __axon_assert_eq_f64_panic(a: f64, b: f64) -> ! {
    // `{a}`/`{b}` use Rust's f64 Display — identical to the interpreter, which
    // also formats with `{}` (NOT the `%.6g` form `to_str_f64` uses).
    eprintln!("axon: panic: assertion failed: {a} != {b}");
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}
#[no_mangle]
#[cfg(not(target_arch = "wasm32"))]
pub extern "C" fn __axon_assert_eq_str_panic(a: AxonStr, b: AxonStr) -> ! {
    __axon_assert_eq_str_panic_impl(unsafe { a.as_str() }, unsafe { b.as_str() })
}
#[no_mangle]
#[cfg(target_arch = "wasm32")]
pub extern "C" fn __axon_assert_eq_str_panic(
    a_len: i64,
    a_ptr: *const u8,
    b_len: i64,
    b_ptr: *const u8,
) -> ! {
    __axon_assert_eq_str_panic_impl(
        unsafe {
            AxonStr {
                len: a_len,
                ptr: a_ptr,
            }
            .as_str()
        },
        unsafe {
            AxonStr {
                len: b_len,
                ptr: b_ptr,
            }
            .as_str()
        },
    )
}
fn __axon_assert_eq_str_panic_impl(a: &str, b: &str) -> ! {
    // `{a:?}`/`{b:?}` = Rust Debug (quoted + escaped) — matches the interpreter's
    // `format!("assertion failed: {a:?} != {b:?}")`.
    eprintln!("axon: panic: assertion failed: {a:?} != {b:?}");
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

/// random_i64 inverted-bounds panic — prints the interpreter's EXACT line (with
/// the lo/hi values) to STDERR and exits 101. Native codegen used to printf a
/// generic, value-less message to STDOUT with no `axon: panic:` prefix.
#[no_mangle]
pub extern "C" fn __axon_random_inverted_panic(lo: i64, hi: i64) -> ! {
    eprintln!(
        "axon: panic: random_i64: inverted bounds — lo ({lo}) must be <= hi ({hi}); \
         the range is [lo, hi). Did you swap the arguments?"
    );
    std::process::exit(RUNTIME_PANIC_EXIT_CODE);
}

/// Produce the verify-panic message without aborting.  Factored out so unit
/// tests can assert on the formatted text without taking the process down.
///
/// Takes `&str`, not the three `(ptr, len)` pairs the C ABI delivers. Those made
/// it an 8-argument function — over clippy's limit, which had the repo's own
/// `gate.sh --strict` RED since 2026-09-08 — and pushed the unsafe slice
/// conversion past the ABI boundary into a pure formatting helper. It belongs at
/// the boundary, done once, which is where it is now.
///
/// `ident` is the SUBJECT of the predicate, passed in from codegen. It used to be
/// the hardcoded word "confidence", right only for the original
/// `@[verify(confidence OP K)]` on an `Uncertain<T>` return. Once scalar returns
/// were armed too, `@[verify(value > 100)] fn f(..) -> i64` failed with
/// "confidence > 100 failed" — naming a field the function does not have, against
/// a predicate the author never wrote.
fn format_verify_panic(fn_name: &str, op: &str, ident: &str, bound: f64, actual: f64) -> String {
    format!(
        "axon: verify violation in {}: {ident} {op} {bound} failed (actual={actual})",
        verify_fn_label(fn_name)
    )
}

/// Founder-facing label for a `@[verify]`-armed function. Mirrors
/// `interp::verify_fn_label` so the native and interpreted paths agree
/// (BUG_HUNT #25): the generated deploy-gate symbol `assert_deployable` is an
/// impl detail and must not leak; author-named gates keep their own name.
fn verify_fn_label(fn_name: &str) -> String {
    if fn_name == "assert_deployable" {
        "the deploy gate".to_string()
    } else {
        format!("`{fn_name}`")
    }
}

fn verify_slice_to_str<'a>(ptr: *const u8, len: i64) -> &'a str {
    if ptr.is_null() || len <= 0 {
        return "<unknown>";
    }
    unsafe {
        let bytes = std::slice::from_raw_parts(ptr, len as usize);
        std::str::from_utf8(bytes).unwrap_or("<invalid utf8>")
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────────

unsafe fn libc_malloc(size: usize) -> *mut u8 {
    let layout = std::alloc::Layout::from_size_align(size, 1).unwrap();
    std::alloc::alloc(layout)
}

// Note: libc_free is intentionally omitted — our libc_malloc uses
// std::alloc::alloc which requires the exact Layout for dealloc.
// Tests leak intentionally; the runtime pattern (no GC) means callers
// own the buffer but the test harness doesn't bother freeing.

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod verify_panic_tests {
    use super::*;

    #[test]
    fn message_contains_fn_name_op_bound_actual() {
        let fn_name = b"safe_extract";
        let op = b">=";
        let ident = b"confidence";
        let msg = format_verify_panic(
            core::str::from_utf8(fn_name).unwrap(),
            core::str::from_utf8(op).unwrap(),
            core::str::from_utf8(ident).unwrap(),
            0.8,
            0.42,
        );
        assert!(msg.contains("safe_extract"), "msg: {msg}");
        assert!(msg.contains(">="), "msg: {msg}");
        assert!(msg.contains("0.8"), "msg: {msg}");
        assert!(msg.contains("0.42"), "msg: {msg}");
        assert!(msg.contains("verify violation"), "msg: {msg}");
    }

    #[test]
    fn message_hides_generated_deploy_gate_symbol() {
        // BUG_HUNT #25: the generated `assert_deployable` gate must read as
        // "the deploy gate" to founders, not leak the internal symbol —
        // matching the interpreter path.
        let fn_name = b"assert_deployable";
        let op = b">=";
        let ident = b"confidence";
        let msg = format_verify_panic(
            core::str::from_utf8(fn_name).unwrap(),
            core::str::from_utf8(op).unwrap(),
            core::str::from_utf8(ident).unwrap(),
            0.9,
            0.6,
        );
        assert!(msg.contains("the deploy gate"), "msg: {msg}");
        assert!(
            !msg.contains("assert_deployable"),
            "internal symbol leaked: {msg}"
        );
    }

    #[test]
    fn message_names_the_predicate_subject_the_author_wrote() {
        // `@[verify(value > 100)] fn f(n: i64) -> i64` used to fail with
        // "confidence > 100 failed" on the native path -- the word was a
        // literal in the format string, correct only for the original
        // Uncertain-return form. It named a field the function does not have.
        // The interpreter reported "value" throughout, so this was also a
        // native<->interp message divergence on the same program.
        let fn_name = b"f";
        let op = b">";
        let ident = b"value";
        let msg = format_verify_panic(
            core::str::from_utf8(fn_name).unwrap(),
            core::str::from_utf8(op).unwrap(),
            core::str::from_utf8(ident).unwrap(),
            100.0,
            6.0,
        );
        assert!(msg.contains("value > 100"), "msg: {msg}");
        assert!(!msg.contains("confidence"), "hardcoded subject back: {msg}");
    }

    #[test]
    fn message_handles_null_ptrs_gracefully() {
        // Null-pointer handling lives in `verify_slice_to_str`, which is where
        // the C ABI boundary is. It used to be reachable only through
        // `format_verify_panic` because that took the raw pairs itself; the
        // coverage is kept, aimed at the code that actually does the work.
        let unknown = verify_slice_to_str(std::ptr::null(), 0);
        assert_eq!(unknown, "<unknown>", "a null name must not panic");

        // ...and the placeholder must survive into the message the user sees.
        let msg = format_verify_panic(unknown, unknown, unknown, 0.5, 0.1);
        assert!(msg.contains("<unknown>"), "msg: {msg}");
    }
}

#[cfg(test)]
mod alloc_array_panic_tests {
    use super::*;

    /// native-parity NP-5: the two reasons are std's `TryReserveError` texts,
    /// which the interpreter prints; a toolchain change must not drift them.
    #[test]
    fn reasons_match_std_try_reserve_error_display() {
        let overflow = Vec::<i64>::new().try_reserve_exact(usize::MAX).unwrap_err();
        assert_eq!(
            format_alloc_array_panic("arr_range", 7, 0),
            format!("arr_range: cannot allocate an array of 7 elements ({overflow})")
        );
        // `isize::MAX` bytes passes the capacity check and reaches the
        // allocator, which refuses it.
        let refused = Vec::<u8>::new()
            .try_reserve_exact(isize::MAX as usize)
            .unwrap_err();
        assert_eq!(
            format_alloc_array_panic("arr_repeat", 9, 1),
            format!("arr_repeat: cannot allocate an array of 9 elements ({refused})")
        );
    }
}

// ── R1 Batch 1: migrated-builtin parity (R1-codegen-build-unblock.md §8) ──────
#[cfg(test)]
mod migrated_builtin_tests {
    use super::*;

    /// The interpreter oracle for `abs_i64` is Rust's `i64::abs` (interp.rs:
    /// `as_int(..).abs()`). The migrated extern must agree across a value sweep
    /// for every input where the oracle is defined (i.e. not i64::MIN, which
    /// overflows in both — covered separately).
    #[test]
    fn migrated_abs_i64_matches_interpreter() {
        let oracle = |n: i64| n.abs(); // exactly interp.rs's abs_i64
        let sweep = [
            0i64,
            1,
            -1,
            42,
            -42,
            7,
            -7,
            1000,
            -1000,
            i64::MAX,
            i64::MAX - 1,
            i64::MIN + 1,
        ];
        for &n in &sweep {
            assert_eq!(
                __axon_abs_i64(n),
                oracle(n),
                "abs_i64({n}) diverges from the interpreter oracle"
            );
        }
    }

    #[test]
    fn migrated_abs_i64_common_cases() {
        assert_eq!(__axon_abs_i64(-5), 5);
        assert_eq!(__axon_abs_i64(5), 5);
        assert_eq!(__axon_abs_i64(0), 0);
        assert_eq!(__axon_abs_i64(i64::MIN + 1), i64::MAX);
    }

    // Note: __axon_abs_i64(i64::MIN) aborts (matching the interpreter's
    // panic-exit on negate-overflow). Not unit-tested here because
    // process::abort would kill the test runner — the behavior is asserted by
    // the interpreter-side test that abs_i64(i64::MIN) exits 101.

    // ── min_i64: matches interp.rs a.min(b) ──────────────────────────
    #[test]
    fn migrated_min_i64_matches_interpreter() {
        let oracle = |a: i64, b: i64| a.min(b);
        let vals = [0i64, 1, -1, 42, -42, 7, -7, 1000, -1000, i64::MAX, i64::MIN];
        for &a in &vals {
            for &b in &vals {
                assert_eq!(
                    __axon_min_i64(a, b),
                    oracle(a, b),
                    "min_i64({a}, {b}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_min_i64_common_cases() {
        assert_eq!(__axon_min_i64(3, 7), 3);
        assert_eq!(__axon_min_i64(7, 3), 3);
        assert_eq!(__axon_min_i64(0, 0), 0);
        assert_eq!(__axon_min_i64(i64::MIN, i64::MAX), i64::MIN);
    }

    // ── max_i64: matches interp.rs a.max(b) ──────────────────────────
    #[test]
    fn migrated_max_i64_matches_interpreter() {
        let oracle = |a: i64, b: i64| a.max(b);
        let vals = [0i64, 1, -1, 42, -42, 7, -7, 1000, -1000, i64::MAX, i64::MIN];
        for &a in &vals {
            for &b in &vals {
                assert_eq!(
                    __axon_max_i64(a, b),
                    oracle(a, b),
                    "max_i64({a}, {b}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_max_i64_common_cases() {
        assert_eq!(__axon_max_i64(3, 7), 7);
        assert_eq!(__axon_max_i64(7, 3), 7);
        assert_eq!(__axon_max_i64(0, 0), 0);
        assert_eq!(__axon_max_i64(i64::MAX, i64::MIN), i64::MAX);
    }

    // ── sign_i64: matches interp.rs n.signum() ───────────────────────
    #[test]
    fn migrated_sign_i64_matches_interpreter() {
        let oracle = |n: i64| n.signum();
        for &n in &[
            0i64,
            1,
            -1,
            42,
            -42,
            i64::MAX,
            i64::MIN,
            i64::MAX - 1,
            i64::MIN + 1,
        ] {
            assert_eq!(
                __axon_sign_i64(n),
                oracle(n),
                "sign_i64({n}) diverges from interpreter"
            );
        }
    }

    #[test]
    fn migrated_sign_i64_common_cases() {
        assert_eq!(__axon_sign_i64(5), 1);
        assert_eq!(__axon_sign_i64(-3), -1);
        assert_eq!(__axon_sign_i64(0), 0);
    }

    // ── clamp_i64: matches interp.rs n.max(lo).min(hi) ───────────────
    #[test]
    fn migrated_clamp_i64_matches_interpreter() {
        let oracle = |n: i64, lo: i64, hi: i64| n.max(lo).min(hi);
        let vals = [0i64, 1, -1, 42, -42, 100, i64::MAX, i64::MIN];
        for &n in &vals {
            for &lo in &vals {
                for &hi in &vals {
                    // Skip cases where lo > hi (clamp has undefined semantics for invalid range).
                    if lo > hi {
                        continue;
                    }
                    assert_eq!(
                        __axon_clamp_i64(n, lo, hi),
                        oracle(n, lo, hi),
                        "clamp_i64({n}, {lo}, {hi}) diverges"
                    );
                }
            }
        }
    }

    #[test]
    fn migrated_clamp_i64_common_cases() {
        assert_eq!(__axon_clamp_i64(5, 0, 10), 5);
        assert_eq!(__axon_clamp_i64(-5, 0, 10), 0);
        assert_eq!(__axon_clamp_i64(15, 0, 10), 10);
        assert_eq!(__axon_clamp_i64(0, 0, 0), 0);
    }

    // ── clamp_f64: matches interp.rs n.max(lo).min(hi) ───────────────
    #[test]
    fn migrated_clamp_f64_matches_interpreter() {
        let oracle = |n: f64, lo: f64, hi: f64| n.max(lo).min(hi);
        let vals: [f64; 8] = [
            0.0,
            1.0,
            -1.0,
            42.0,
            -42.0,
            100.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &n in &vals {
            for &lo in &vals {
                for &hi in &vals {
                    if lo > hi {
                        continue;
                    }
                    // NaN propagates naturally in both Rust and the LLVM IR version;
                    // assert_eq handles it since NaN != NaN so both sides diverge equally.
                    let result = __axon_clamp_f64(n, lo, hi);
                    let expected = oracle(n, lo, hi);
                    if n.is_nan() || lo.is_nan() || hi.is_nan() {
                        assert!(result.is_nan(), "clamp_f64({n}, {lo}, {hi}) expected NaN");
                    } else {
                        assert_eq!(result, expected, "clamp_f64({n}, {lo}, {hi}) diverges");
                    }
                }
            }
        }
    }

    #[test]
    fn migrated_clamp_f64_common_cases() {
        assert_eq!(__axon_clamp_f64(5.0, 0.0, 10.0), 5.0);
        assert_eq!(__axon_clamp_f64(-5.0, 0.0, 10.0), 0.0);
        assert_eq!(__axon_clamp_f64(15.0, 0.0, 10.0), 10.0);
        assert_eq!(__axon_clamp_f64(0.0, 0.0, 0.0), 0.0);
    }

    // ── pow_i64: matches interp/builtins.rs `pow_i64`, exp>=0 ─────────
    // The interpreter oracle (checker-soundness-2 CS2-2): the exact power, or
    // an overflow panic like `*` -- never a wrapped value -- and an exponent
    // above u32::MAX is never truncated: only bases 0, 1 and -1 have an
    // in-range power there.
    fn pow_oracle(base: i64, exp: i64) -> Option<i64> {
        let mut acc: i128 = 1;
        for _ in 0..exp.min(64) {
            acc *= base as i128;
            if acc > i64::MAX as i128 || acc < i64::MIN as i128 {
                return None;
            }
        }
        match base {
            0 if exp > 0 => Some(0),
            1 => Some(1),
            -1 => Some(if exp % 2 == 0 { 1 } else { -1 }),
            _ => Some(acc as i64),
        }
    }

    #[test]
    fn migrated_pow_i64_matches_interpreter() {
        // Negative exponent and overflow exit 101 (not testable in-process);
        // `pow_i64_checked` is the value `__axon_pow_i64` returns or panics on.
        let bases = [0i64, 1, -1, 2, -2, 3, 10, -10, i64::MAX, i64::MIN];
        let exps = [
            0i64,
            1,
            2,
            3,
            4,
            10,
            31,
            39,
            40,
            62,
            63,
            64,
            4294967295,
            4294967296,
            4294967297,
            i64::MAX,
        ];
        for &base in &bases {
            for &exp in &exps {
                assert_eq!(
                    pow_i64_checked(base, exp),
                    pow_oracle(base, exp),
                    "ATTACK: native pow_i64 wraps or truncates where the interpreter panics [pow_i64] pow_i64({base}, {exp})"
                );
            }
        }
    }

    #[test]
    fn migrated_pow_i64_common_cases() {
        assert_eq!(__axon_pow_i64(2, 0), 1);
        assert_eq!(__axon_pow_i64(2, 10), 1024);
        assert_eq!(__axon_pow_i64(0, 5), 0);
        assert_eq!(__axon_pow_i64(1, 99), 1);
        assert_eq!(__axon_pow_i64(-2, 3), -8);
        assert_eq!(__axon_pow_i64(3, 39), 4052555153018976267);
        assert_eq!(__axon_pow_i64(2, 62), 1 << 62);
        assert_eq!(__axon_pow_i64(-2, 63), i64::MIN);
        assert_eq!(__axon_pow_i64(-1, 4294967297), -1);
        assert_eq!(pow_i64_checked(3, 40), None);
        assert_eq!(pow_i64_checked(2, 4294967296), None);
        assert_eq!(pow_i64_checked(2, 63), None);
    }

    // Note: __axon_pow_i64 exits 101 on a negative exponent or an overflow
    // (matching the interpreter's panic). Not unit-tested here because
    // process::exit would kill the test runner.

    #[test]
    fn dict_inc_and_str_repeat_size_are_checked() {
        assert_eq!(dict_inc_next(5), Some(6));
        assert_eq!(dict_inc_next(i64::MAX), None);
        assert_eq!(str_repeat_size(2, i64::MAX), None);
        assert_eq!(str_repeat_size(0, i64::MAX), Some(0));
        assert_eq!(str_repeat_size(2, 3), Some(6));
        assert_eq!(str_repeat_size(2, -4), Some(0));
    }

    // ── Helper: build an AxonStr from a Rust &str ─────────────────────
    fn s(x: &str) -> AxonStr {
        AxonStr {
            len: x.len() as i64,
            ptr: x.as_ptr(),
        }
    }

    // ── parse_int_radix (BUG_HUNT #22): matches interp.rs semantics ───
    /// Call __axon_parse_int_radix and decode the out-params into a
    /// `Result<i64, String>` mirroring the Axon `Result<i64, str>`.
    fn parse_radix(input: &str, base: i64) -> Result<i64, String> {
        let mut ok: i64 = -1;
        let mut val: i64 = 0;
        let mut len: i64 = 0;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        __axon_parse_int_radix(s(input), base, &mut ok, &mut val, &mut len, &mut ptr);
        if ok == 1 {
            Ok(val)
        } else {
            let msg = unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len as usize)).into_owned()
            };
            Err(msg)
        }
    }

    #[test]
    fn parse_int_radix_matches_interpreter_semantics() {
        // Prefix-stripping per base.
        assert_eq!(parse_radix("0x1F", 16), Ok(31));
        assert_eq!(parse_radix("1F", 16), Ok(31));
        assert_eq!(parse_radix("0b1010", 2), Ok(10));
        assert_eq!(parse_radix("0o17", 8), Ok(15));
        // Sign preserved.
        assert_eq!(parse_radix("-2A", 16), Ok(-42));
        // Whitespace trimmed.
        assert_eq!(parse_radix("  ff  ", 16), Ok(255));
        // Base 10 rejects hex digits.
        assert!(parse_radix("ff", 10).is_err());
        // Bad digit for the base → Err naming the input, not a panic.
        let e = parse_radix("zzz", 16).unwrap_err();
        assert!(e.contains("zzz") && e.contains("base-16"), "got {e}");
        // Out-of-range base → Err, not a panic.
        let e = parse_radix("10", 99).unwrap_err();
        assert!(e.contains("base must be 2..=36"), "got {e}");
        let e = parse_radix("10", 1).unwrap_err();
        assert!(e.contains("base must be 2..=36"), "got {e}");
        // The 0x prefix is NOT stripped for a non-16 base (it's just bad digits).
        assert!(parse_radix("0x1F", 10).is_err());
    }

    // ── str_contains: matches interp.rs a.contains(b) ─────────────────
    #[test]
    fn migrated_str_contains_matches_interpreter() {
        let oracle = |a: &str, b: &str| a.contains(b);
        for &a in &["hello world", "", "a", "hello", "abcdef"] {
            for &b in &["world", "hello", "", "o", "xyz", "lo wo"] {
                assert_eq!(
                    __axon_str_contains(s(a), s(b)),
                    oracle(a, b),
                    "str_contains({a:?}, {b:?}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_str_contains_common_cases() {
        assert!(__axon_str_contains(s("hello world"), s("world")));
        assert!(!(__axon_str_contains(s("hello world"), s("xyz"))));
        assert!(__axon_str_contains(s("hello"), s(""))); // empty needle always matches
        assert!(__axon_str_contains(s(""), s(""))); // empty haystack, empty needle
        assert!(!(__axon_str_contains(s(""), s("a")))); // empty haystack
                                                        // UTF-8 multibyte: "héllo" contains "él"
        assert!(__axon_str_contains(s("héllo"), s("él")));
        assert!(!(__axon_str_contains(s("héllo"), s("xyz"))));
    }

    // ── str_cmp: matches interp.rs a.cmp(b) mapped to -1/0/1 ──────────
    // Non-ASCII is called out explicitly: every previous divergence in this
    // family (to_upper/to_lower/trim/pad) was an inline-IR ASCII assumption
    // that an ASCII-only corpus hid. This one delegates to Rust's str Ord,
    // so the test is here to keep it that way rather than to find a bug.
    #[test]
    fn str_cmp_matches_interpreter() {
        for (a, b) in [
            ("apple", "banana"),
            ("banana", "apple"),
            ("same", "same"),
            ("abc", "abcd"),
            ("", "a"),
            ("", ""),
            ("héllo", "hello"),
            ("Z", "a"),
        ] {
            let expect = match a.cmp(b) {
                core::cmp::Ordering::Less => -1,
                core::cmp::Ordering::Equal => 0,
                core::cmp::Ordering::Greater => 1,
            };
            assert_eq!(
                __axon_str_cmp(s(a), s(b)),
                expect,
                "str_cmp({a:?}, {b:?}) diverges"
            );
        }
    }

    /// The return must be exactly -1/0/1, not just correctly-signed: it is
    /// documented as a comparator and callers may compare it to a literal.
    #[test]
    fn str_cmp_returns_normalized_three_way() {
        assert_eq!(__axon_str_cmp(s("a"), s("zzzzzzzz")), -1);
        assert_eq!(__axon_str_cmp(s("zzzzzzzz"), s("a")), 1);
    }

    // ── str_starts_with: matches interp.rs a.starts_with(b) ───────────
    #[test]
    fn migrated_str_starts_with_matches_interpreter() {
        let oracle = |a: &str, b: &str| a.starts_with(b);
        for &a in &["hello world", "", "a", "hello"] {
            for &b in &["hello", "world", "hell", "xyz", "o wo", ""] {
                assert_eq!(
                    __axon_str_starts_with(s(a), s(b)),
                    oracle(a, b),
                    "str_starts_with({a:?}, {b:?}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_str_starts_with_common_cases() {
        assert!(__axon_str_starts_with(s("hello world"), s("hello")));
        assert!(!(__axon_str_starts_with(s("hello world"), s("world"))));
        assert!(__axon_str_starts_with(s("hello"), s(""))); // empty prefix always matches
                                                            // UTF-8: "héllo" starts with "hé"
        assert!(__axon_str_starts_with(s("héllo"), s("hé")));
    }

    // ── str_ends_with: matches interp.rs a.ends_with(b) ───────────────
    #[test]
    fn migrated_str_ends_with_matches_interpreter() {
        let oracle = |a: &str, b: &str| a.ends_with(b);
        for &a in &["hello world", "", "a", "hello"] {
            for &b in &["world", "hello", "ld", "xyz", "helo", ""] {
                assert_eq!(
                    __axon_str_ends_with(s(a), s(b)),
                    oracle(a, b),
                    "str_ends_with({a:?}, {b:?}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_str_ends_with_common_cases() {
        assert!(__axon_str_ends_with(s("hello world"), s("world")));
        assert!(!(__axon_str_ends_with(s("hello world"), s("hello"))));
        assert!(__axon_str_ends_with(s("hello"), s(""))); // empty suffix always matches
                                                          // UTF-8: "héllo" ends with "llo"
        assert!(__axon_str_ends_with(s("héllo"), s("llo")));
    }

    // ── str_index_of: matches interp.rs h.find(needle) ────────────────
    #[test]
    fn migrated_str_index_of_matches_interpreter() {
        let oracle = |h: &str, n: &str| h.find(n).map(|i| i as i64).unwrap_or(-1);
        for &h in &["hello world", "", "a", "ababab", "abcdef"] {
            for &n in &["world", "ab", "", "xyz", "a", "b", "abc", "bcd"] {
                assert_eq!(
                    __axon_str_index_of(s(h), s(n)),
                    oracle(h, n),
                    "str_index_of({h:?}, {n:?}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_str_index_of_common_cases() {
        assert_eq!(__axon_str_index_of(s("hello world"), s("world")), 6);
        assert_eq!(__axon_str_index_of(s("hello world"), s("xyz")), -1);
        assert_eq!(__axon_str_index_of(s("hello"), s("")), 0); // empty needle → 0
                                                               // UTF-8: "héllo" — "l" first at byte 3 (h=0, é=1..2, l=3)
        assert_eq!(__axon_str_index_of(s("héllo"), s("l")), 3);
        assert_eq!(__axon_str_index_of(s("héllo"), s("xyz")), -1);
    }

    // ── str_len: matches interp.rs s.len() ───────────────────────────
    #[test]
    fn migrated_str_len_matches_interpreter() {
        for s_val in &["hello", "", "a", "abc", "hello world", "héllo"] {
            assert_eq!(
                __axon_str_len(s(s_val)),
                s_val.len() as i64,
                "str_len({s_val:?}) diverges"
            );
        }
    }

    #[test]
    fn migrated_str_len_common_cases() {
        assert_eq!(__axon_str_len(s("")), 0);
        assert_eq!(__axon_str_len(s("a")), 1);
        assert_eq!(__axon_str_len(s("hello world")), 11);
        // UTF-8: "héllo" is 6 bytes (é = 2 bytes)
        assert_eq!(__axon_str_len(s("héllo")), 6);
        // Emoji: "🦀" is 4 bytes
        assert_eq!(__axon_str_len(s("🦀")), 4);
    }

    // ── char_at: matches interp.rs s.as_bytes().get(i).unwrap_or(-1) ──
    #[test]
    fn migrated_char_at_matches_interpreter() {
        for s_val in &["hello", "a", "", "héllo", "🦀"] {
            // Test all byte positions and some OOB
            for i in -3i64..(s_val.len() as i64 + 2) {
                let expected = {
                    let bytes = s_val.as_bytes();
                    let i_clamped = i.max(0) as usize;
                    bytes.get(i_clamped).map(|b| *b as i64).unwrap_or(-1)
                };
                assert_eq!(
                    __axon_char_at(s(s_val), i),
                    expected,
                    "char_at({s_val:?}, {i}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_char_at_common_cases() {
        // Note: the oracle uses i.max(0) as usize — negative indices clamp to 0
        // (matching interp.rs). Codegen's separate LLVM path does OOB for negative;
        // we match the interpreter as specified in R1 Batch 2.
        assert_eq!(__axon_char_at(s("hello world"), 0), b'h' as i64); // 104
        assert_eq!(__axon_char_at(s("hello world"), 6), b'w' as i64); // 119
        assert_eq!(__axon_char_at(s("hello world"), 100), -1); // OOB
        assert_eq!(__axon_char_at(s("hello world"), -1), b'h' as i64); // -1 clamped to 0 → 'h'=104
        assert_eq!(__axon_char_at(s(""), 0), -1); // empty → -1
                                                  // UTF-8: first byte of 'é' is 0xc3 (195) at position 1
        assert_eq!(__axon_char_at(s("héllo"), 1), 195);
        // Emoji: first byte of '🦀' is 0xf0 (240)
        assert_eq!(__axon_char_at(s("🦀"), 0), 240);
    }

    // ── R1 Batch 2b: str_repeat ──────────────────────────────────────────────

    /// Helper to call an out-param str-returning builtin and get the malloc'd
    /// result back as a Rust String.
    fn call_str_ret(f: impl FnOnce(*mut i64, *mut *mut u8)) -> String {
        let mut len: i64 = 0;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        f(&mut len, &mut ptr);
        assert!(!ptr.is_null(), "result pointer must not be null");
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
        let s = String::from_utf8_lossy(bytes).into_owned();
        // Intentionally leak — test harness doesn't free.
        // Runtime callers own the buffer but the interpreter never frees.
        s
    }

    /// str_repeat(s, n): out-param malloc + write roundtrip.
    #[test]
    fn migrated_str_repeat_outparam_roundtrip() {
        // Basic repeat
        let got = call_str_ret(|l, p| __axon_str_repeat(s("ab"), 3, l, p));
        assert_eq!(got, "ababab");

        // Zero repeat → empty
        let got = call_str_ret(|l, p| __axon_str_repeat(s("ab"), 0, l, p));
        assert_eq!(got, "");

        // Negative repeat → empty (interp clamps to 0)
        let got = call_str_ret(|l, p| __axon_str_repeat(s("x"), -5, l, p));
        assert_eq!(got, "");

        // Empty input → empty output
        let got = call_str_ret(|l, p| __axon_str_repeat(s(""), 5, l, p));
        assert_eq!(got, "");

        // Single-char repeat
        let got = call_str_ret(|l, p| __axon_str_repeat(s("x"), 4, l, p));
        assert_eq!(got, "xxxx");
    }

    /// str_repeat: compare against the interpreter oracle.
    #[test]
    fn migrated_str_repeat_matches_interpreter() {
        let cases: Vec<(i64, &str)> = vec![
            (0, "hello"),
            (1, "hello"),
            (2, "hello"),
            (3, "ab"),
            (5, "x"),
            (-1, "hello"),
            (-100, "anything"),
            (0, ""),
            (1, ""),
            (10, "a"),
        ];
        for (n, src) in cases {
            let oracle = src.repeat(n.max(0) as usize);
            let got = call_str_ret(|l, p| __axon_str_repeat(s(src), n, l, p));
            assert_eq!(
                got, oracle,
                "str_repeat({src:?}, {n}) — interpreter says {oracle:?}, rt gave {got:?}"
            );
        }
    }

    // ── R1 Batch 2b: str_slice ──────────────────────────────────────────────

    #[test]
    fn migrated_str_slice_outparam_roundtrip() {
        let got = call_str_ret(|l, p| __axon_str_slice(s("hello"), 1, 4, l, p));
        assert_eq!(got, "ell");

        // end > len → clamp to len
        let got = call_str_ret(|l, p| __axon_str_slice(s("hello"), 0, 100, l, p));
        assert_eq!(got, "hello");

        // start > end → empty
        let got = call_str_ret(|l, p| __axon_str_slice(s("hello"), 3, 1, l, p));
        assert_eq!(got, "");

        // Negative indices clamped to 0
        let got = call_str_ret(|l, p| __axon_str_slice(s("hello"), -5, 2, l, p));
        assert_eq!(got, "he");

        // Zero range
        let got = call_str_ret(|l, p| __axon_str_slice(s("hello"), 2, 2, l, p));
        assert_eq!(got, "");
    }

    #[test]
    fn migrated_str_slice_matches_interpreter() {
        // RETARGETED by R42 T1. This block used to slice "héllo" 0..2 — a
        // MID-CODEPOINT range — and assert the result was `""`, matching
        // `s.get(..).unwrap_or("")`. That pinned the bug rather than the
        // contract: silently returning `""` for a split range is exactly what
        // E2200 now refuses.
        //
        // The refusal cannot be asserted from here: it is a panic-class
        // `process::exit(101)`, which would kill this whole test binary (it did
        // — 50 of 70 tests never ran). Process-exiting paths are observable only
        // from a subprocess, so the split-range contract lives at the .ax level
        // in `cli_run.rs::str_slice_refuses_a_range_that_splits_a_utf8_character`
        // and in `utf8_boundary_parity.sh`, which also proves interp and native
        // agree on the message and exit code.
        //
        // What remains here is the half this layer CAN check: multi-byte input
        // sliced ON its boundaries still matches the interpreter oracle.
        let s_val = "héllo"; // h(0) é(1,2) l(3) l(4) o(5)
        for (start, end, expected) in [(0i64, 1i64, "h"), (1, 3, "é"), (0, 3, "hé"), (3, 6, "llo")]
        {
            let got = call_str_ret(|l, p| __axon_str_slice(s(s_val), start, end, l, p));
            assert_eq!(
                got, expected,
                "str_slice({s_val:?}, {start}, {end}) on a boundary"
            );
            assert_eq!(
                got,
                &s_val[start as usize..end as usize],
                "must match the interp oracle for an aligned range"
            );
        }

        // Normal cases — match the interp oracle exactly
        let cases = [
            ("hello", 0i64, 5i64, "hello"),
            ("hello", 0i64, 0i64, ""),
            ("hello", -1i64, 3i64, "hel"),  // negative clamped to 0
            ("hello", 2i64, 100i64, "llo"), // end clamped to len
        ];
        for (src, start, end, expected) in cases {
            // Interp oracle: end clamped to s.len(), start clamped to 0 then min(end)
            let s_end = (end.max(0) as usize).min(src.len());
            let s_start = (start.max(0) as usize).min(src.len()).min(s_end);
            let s_clamped = src.get(s_start..s_end).unwrap_or("");
            let got = call_str_ret(|l, p| __axon_str_slice(s(src), start, end, l, p));
            assert_eq!(got, expected, "str_slice({src:?}, {start}, {end})");
            assert_eq!(got, s_clamped, "must also match oracle");
        }
    }

    // ── BUG_HUNT #38: str_reverse (char-correct, matches chars().rev()) ──
    #[test]
    fn str_reverse_matches_interpreter_chars_rev() {
        let oracle = |x: &str| -> String { x.chars().rev().collect() };
        for &x in &["", "a", "hello", "héllo", "🦀ab", "naïve", "日本語"] {
            let got = call_str_ret(|l, p| __axon_str_reverse(s(x), l, p));
            assert_eq!(
                got,
                oracle(x),
                "str_reverse({x:?}) must reverse by char, not byte"
            );
            // The result must be valid UTF-8 (the #38 bug produced invalid bytes).
            assert!(
                got.chars().count() == x.chars().count(),
                "char count preserved for {x:?}"
            );
        }
    }

    // ── BUG_HUNT #39: str_replace (matches Rust str::replace, incl. empty from) ──
    #[test]
    fn str_replace_matches_interpreter_incl_empty_from() {
        let oracle = |x: &str, f: &str, t: &str| -> String { x.replace(f, t) };
        let cases = [
            ("abc", "", "X"), // the #39 case: empty from interleaves → "XaXbXcX"
            ("abc", "b", "ZZ"),
            ("aaa", "a", ""),
            ("hello world", "o", "0"),
            ("", "x", "y"),
            ("héllo", "l", "L"),
        ];
        for (x, f, t) in cases {
            let got = call_str_ret(|l, p| __axon_str_replace(s(x), s(f), s(t), l, p));
            assert_eq!(got, oracle(x, f, t), "str_replace({x:?}, {f:?}, {t:?})");
        }
    }

    // ── R1 Batch 3: scalar builtins (abs_i32, min_i32, max_i32, abs_f64) ──

    // ── abs_i32: matches interp.rs i32::abs — computed in i64 then returned ─
    #[test]
    fn migrated_abs_i32_matches_interpreter() {
        // The interpreter oracle: as_int(..).abs() — for i32 values this is
        // (n as i64).abs() which is safe because the input is i32-range.
        let oracle = |n: i32| (n as i64).abs() as i32;
        let sweep = [
            0i32,
            1,
            -1,
            42,
            -42,
            7,
            -7,
            1000,
            -1000,
            i32::MAX,
            i32::MAX - 1,
            i32::MIN + 1,
        ];
        for &n in &sweep {
            assert_eq!(
                __axon_abs_i32(n),
                oracle(n),
                "abs_i32({n}) diverges from the interpreter oracle"
            );
        }
    }

    #[test]
    fn migrated_abs_i32_common_cases() {
        assert_eq!(__axon_abs_i32(-5), 5);
        assert_eq!(__axon_abs_i32(5), 5);
        assert_eq!(__axon_abs_i32(0), 0);
        assert_eq!(__axon_abs_i32(i32::MIN + 1), i32::MAX);
        // Note: __axon_abs_i32(i32::MIN) aborts (matching the interpreter's
        // panic-exit on negate-overflow). Not unit-tested here because
        // process::abort would kill the test runner — the behavior is asserted
        // by the interpreter-side test that abs_i32(i32::MIN) exits 101.
    }

    // ── min_i32: matches interp.rs a.min(b) ──────────────────────────
    #[test]
    fn migrated_min_i32_matches_interpreter() {
        let oracle = |a: i32, b: i32| a.min(b);
        let vals = [0i32, 1, -1, 42, -42, 7, -7, 1000, -1000, i32::MAX, i32::MIN];
        for &a in &vals {
            for &b in &vals {
                assert_eq!(
                    __axon_min_i32(a, b),
                    oracle(a, b),
                    "min_i32({a}, {b}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_min_i32_common_cases() {
        assert_eq!(__axon_min_i32(3, 7), 3);
        assert_eq!(__axon_min_i32(7, 3), 3);
        assert_eq!(__axon_min_i32(0, 0), 0);
        assert_eq!(__axon_min_i32(i32::MIN, i32::MAX), i32::MIN);
    }

    // ── max_i32: matches interp.rs a.max(b) ──────────────────────────
    #[test]
    fn migrated_max_i32_matches_interpreter() {
        let oracle = |a: i32, b: i32| a.max(b);
        let vals = [0i32, 1, -1, 42, -42, 7, -7, 1000, -1000, i32::MAX, i32::MIN];
        for &a in &vals {
            for &b in &vals {
                assert_eq!(
                    __axon_max_i32(a, b),
                    oracle(a, b),
                    "max_i32({a}, {b}) diverges"
                );
            }
        }
    }

    #[test]
    fn migrated_max_i32_common_cases() {
        assert_eq!(__axon_max_i32(3, 7), 7);
        assert_eq!(__axon_max_i32(7, 3), 7);
        assert_eq!(__axon_max_i32(0, 0), 0);
        assert_eq!(__axon_max_i32(i32::MAX, i32::MIN), i32::MAX);
    }

    // ── abs_f64: matches interp.rs x.abs() ───────────────────────────
    #[test]
    fn migrated_abs_f64_matches_interpreter() {
        let oracle = |x: f64| x.abs();
        let vals: [f64; 12] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            3.5,
            -3.5,
            100.0,
            -100.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
        ];
        for &x in &vals {
            assert_eq!(
                __axon_abs_f64(x),
                oracle(x),
                "abs_f64({x}) diverges from the interpreter oracle"
            );
        }
    }

    #[test]
    fn migrated_abs_f64_common_cases() {
        assert_eq!(__axon_abs_f64(-3.5), 3.5);
        assert_eq!(__axon_abs_f64(3.5), 3.5);
        assert_eq!(__axon_abs_f64(0.0), 0.0);
        // abs(-0.0) == 0.0 (sign is lost, as expected)
        assert!(__axon_abs_f64(-0.0).is_sign_positive());
    }
}
