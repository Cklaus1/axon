//! Forge Intelligence profile (Forge v0.4 draft), `tasks/forge-intel-spec.md`.
//!
//! A candidate compiler. It owns typed contracts, a verification reducer, a
//! guard, a pathway graph compiler and a weight-space core compiler, and it
//! holds no authority: nothing here moves a candidate into service, and no
//! function mints a CX-32 evidence identity or a CX-13 execution receipt.
//!
//! The library performs no I/O except through [`proc`], reads no environment
//! variable and never looks for a binary. `cortex` and `axon-loop` are reached
//! as child processes only.
//!
//! Module map (spec section 2). Each module is owned by one spec item:
//!
//! | module | item |
//! |---|---|
//! | [`error`], [`proc`], [`contracts`] | FI-1 |
//! | [`primitive`] | FI-2 |
//! | [`verify`] | FI-3 |
//! | [`attach`] | FI-4 |
//! | [`strategy`], [`mod@bench`] | FI-5 |
//! | [`perf`] (`report` FI-6, `variants` FI-9) | FI-6, FI-9 |
//! | [`guard`] | FI-7 |
//! | [`pathway`] | FI-8 |
//! | [`ws`] | FI-10 |

pub mod attach;
pub mod bench;
pub mod contracts;
pub mod cortex_loop;
pub mod cortex_loop_v3;
pub mod cortex_loop_v5;
pub mod error;
pub mod guard;
pub mod primitive;
pub mod orchestrate;
pub mod pathway;
pub mod perf;
pub mod proc;
pub mod registry;
pub mod rsi;
pub mod static_linter;
pub mod strategy;
pub mod verify;
pub mod ws;
