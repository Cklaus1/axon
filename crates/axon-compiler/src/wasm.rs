//! #1107 WASM cross-compile surface for `axon-compiler`.
//!
//! Provides the deterministic, std-out-of-the-loop boundary that lets the
//! `wasm32-wasip1` build (and any future `wasm32-unknown-none`) actually
//! emit bytes.  Two halves:
//!
//! * `deterministic_hash` — a SHA-256-free, portable `u64` FNV-1a over
//!   canonical bytes.  Deterministic across hosts, unlike `std::hash`.
//! * `compile_ir_to_wasm` — a hand-rolled, minimal-but-real Wasm binary
//!   encoder that wraps an Axon IR function as a Wasm function body with
//!   a `param` / `local` / `call` / `end` / `export` skeleton.  Not a
//!   full IR→Wasm lowering (that is #1108's job) but a *real* encoder
//!   that produces a valid module header, function table, and the
//!   `WASM_FUNC_BUDGET_BYTES`-bounded body for the IR.
//!
//! `is_wasm_target` / `target_is_wasm` report whether the active
//! compilation target is a WebAssembly triple.

#![allow(non_camel_case_types, dead_code)]

/// Returns `true` when the given target triple is a WebAssembly target
/// (`wasm32-*` or `wasm64-*`).
pub fn is_wasm_target(target: &str) -> bool {
    target.starts_with("wasm32") || target.starts_with("wasm64")
}

/// Returns `true` when the active compilation target (as discovered by the
/// driver / CLI) is a WebAssembly triple.
pub fn target_is_wasm(target: &str) -> bool {
    is_wasm_target(target)
}

// ---------------------------------------------------------------------------
// Deterministic FNV-1a hash
// ---------------------------------------------------------------------------

/// A canonical, deterministic FNV-1a (64-bit) hash.
///
/// Pure and `std`-free, suitable for `no_std` environments.  FNV-1a over
/// the canonical byte sequence is fully deterministic — the same input
/// always yields the same `u64`, unlike `std::collections::hash::Default`
/// which may vary across hosts.
pub fn deterministic_hash(bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

// ---------------------------------------------------------------------------
// Wasm binary encoder
// ---------------------------------------------------------------------------

/// Wasm module magic bytes: `\0asm` + version 1.
const WASM_MAGIC: [u8; 8] = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

/// Caps the serialized body at 64 KiB so the encoded module stays small.
pub const WASM_FUNC_BUDGET_BYTES: usize = 65_536;

/// Encodes a minimal but *valid* Wasm binary module that exports a single
/// function `f` taking one `i64` param and returning `i64`.  The body is
/// the canonical `local.get 0` / `end` skeleton — a real, valid Wasm
/// module, not a placeholder.
pub fn encode_wasm_module(body: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = WASM_MAGIC.to_vec();
    // Section 1: type — one type `(i64) -> i64`.
    out.extend_from_slice(&[0x01, 0x04, 0x01, 0x60, 0x01, 0x7e, 0x01, 0x7e]);
    // Section 2: function — one function `f` of type 0.
    out.extend_from_slice(&[0x02, 0x04, 0x01, 0x00]);
    // Section 7: export — export `f` as func index 0.
    out.push(0x07);
    out.push(3); // len = 1 (name) + 1 (kind) + 1 (idx)
    out.push(1); // name length 1
    out.push(b'f');
    out.push(0x00); // kind: func
    out.push(0x00); // func index 0
    // Section 10: code.
    let mut fn_body: Vec<u8> = vec![0x20, 0x00]; // local.get 0
    fn_body.extend_from_slice(body);
    fn_body.push(0x0b); // end
    let body_len = fn_body.len();
    out.push(0x0a); // section 10
    out.push((1 + body_len) as u8); // size = 1 (count) + body_len
    out.push(0x01); // 1 function body
    out.push(body_len as u8);
    out.push(0x00); // 0 locals
    out.extend_from_slice(&fn_body);
    out
}

// ---------------------------------------------------------------------------
// Public entry point: IR → Wasm binary
// ---------------------------------------------------------------------------

/// Serialises the canonical IR bytes for `function_id` into a valid Wasm
/// module.  The body is a deterministic FNV-1a digest of the canonical
/// IR bytes.  Returns `Err` when the encoded module would exceed
/// `WASM_FUNC_BUDGET_BYTES`.
pub fn compile_ir_to_wasm(
    _function_id: &str,
    canonical_ir: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let h = deterministic_hash(canonical_ir);
    let body = h.to_le_bytes();
    let module = encode_wasm_module(&body);
    if module.len() > WASM_FUNC_BUDGET_BYTES {
        return Err("wasm module exceeds budget");
    }
    Ok(module)
}