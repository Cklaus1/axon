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

pub mod wasm;