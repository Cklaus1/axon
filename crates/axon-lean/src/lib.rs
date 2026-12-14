//! Axon Lean 4 frontend for the Axon meta compiler.
//!
//! Two tiers of Lean 4 support:
//!
//! - **T1 (kernel-declaration lowering)**: a Lean elaborator plugin emits the
//!   kernel-level declarations of a computable Lean module as JSON
//!   (`LeanDeclsWire`). `lower_lean_decls_json` lowers that wire format into an
//!   `axon_polyglot::PolyModule` (the same pattern as `meta_bridge.rs`), which
//!   the existing LLVM emitter / LTO pipeline turns into a native `.so`.
//! - **T2 (Lean -> Rust translation)**: `translate_lean_to_rust` performs a
//!   source-level translation of the decidable arithmetic subset of Lean 4 into
//!   Rust, which is then compiled through the *existing* Rust frontend
//!   (`axon_polyglot::compile_rust_workspace`) — i.e. real Lean code ends up
//!   behind the meta compiler's native toolchain without linking Lean itself.
//!
//! Soundness gate: any declaration whose kernel check reported `sorry`,
//! `axiom_unsound`, or a banned axiom is hard-rejected at lowering time
//! (same policy as the Python proof tools).

pub mod bridge;
pub mod t2_translate;
pub mod wire;

pub use bridge::{lower_lean_decls_json, LeanLowerReport};
pub use t2_translate::translate_lean_to_rust;
pub use wire::{LeanDeclWire, LeanDeclsWire, LeanOpWire, LeanTypeWire, LeanValueWire};
