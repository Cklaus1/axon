//! `axon-fusen-fast`: Ultra-low-latency Rust Fusen hot-path runtime.
//!
//! Modules:
//! - [`proxy`] (`#131`): Zero-copy HTTP/1.1 + `AF_UNIX` streaming reverse proxy with
//!   persistent keep-alive upstream pooling, `X-Axon-Trace-Id` injection, and Tier-0
//!   short-circuiting before forwarding to `:18496` / `:18485` / `:3456`.
//! - [`tier0`] (`#137`): Zero-lock prefix/keyword trie + deterministic in-process
//!   evaluators (exact rational arithmetic, SemVer compare/bump, bitmask/hex/binary
//!   math, cron humanizer, unit conversions, JSON minifier/validator).
//! - [`semantic_index`] (`#138`): SIMD-friendly HNSW + exact cosine semantic memo
//!   index over 128-dim L2-normalized hashed n-gram embeddings.
//! - [`wire`] (`#179`): Compact length-prefixed binary TLV framing (`AXF1`) with
//!   zero-copy slice decoding for the `forge-intel` UNIX daemon.

pub mod proxy;
pub mod semantic_index;
pub mod tier0;
pub mod wire;
