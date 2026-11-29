#![allow(dead_code)]
//! Shared test support for every test target of this crate.
//!
//! * [`SplitMix64`]: the generator for generated-input tests. No property-test
//!   crate is in the workspace; a test uses a fixed seed list ([`SEEDS`]) and
//!   prints the failing seed in its assert message.
//! * [`axon_bin`], [`cortex_bin`], [`axon_loop_bin`]: the only way a test of
//!   this crate obtains another package's binary. A binary that cannot be
//!   built FAILS the test (the helper panics); it is never skipped. The crate's
//!   own binary is `env!("CARGO_BIN_EXE_forge-intel")`.
//! * [`pkg_dir`]: the Forge v0.4 package, read at run time.

use std::path::PathBuf;

use serde_json::Value;

#[path = "../../../axon-core/tests/script_spawn/mod.rs"]
pub mod script_spawn;

/// The fixed seed list for generated-input tests.
pub const SEEDS: [u64; 8] = [
    0,
    1,
    0x9E37_79B9_7F4A_7C15,
    0xDEAD_BEEF,
    42,
    0x0123_4567_89AB_CDEF,
    u64::MAX,
    20_261_129,
];

/// splitmix64 (Steele, Lea, Flood 2014): the whole state is one `u64`.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..n`. `n` must be positive. The modulo bias is irrelevant
    /// at the sizes tests use.
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "below(0)");
        self.next_u64() % n
    }

    pub fn chance(&mut self, one_in: u64) -> bool {
        self.below(one_in) == 0
    }

    /// Fisher-Yates.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            items.swap(i, j);
        }
    }
}

/// `docs/forge_v0_4/forge-build-v0_4`, the package the contracts are checked
/// against.
pub fn pkg_dir() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/forge_v0_4/forge-build-v0_4"
    ))
}

/// The repository `docs` directory; `INPUT_LOCK.json` paths are relative to it.
pub fn docs_dir() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs"))
}

pub fn read_text(path: &std::path::Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// A tracked JSON file read with the ordinary parser (schemas and fixtures are
/// not contract documents).
pub fn read_json(path: &std::path::Path) -> Value {
    serde_json::from_str(&read_text(path))
        .unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

/// The same JSON document as `value`, as text with object keys in a seeded
/// random order and seeded random whitespace between tokens.
pub fn scrambled_text(value: &Value, rng: &mut SplitMix64) -> String {
    fn gap(rng: &mut SplitMix64, out: &mut String) {
        for _ in 0..rng.below(3) {
            out.push([' ', '\n', '\t', '\r'][rng.below(4) as usize]);
        }
    }
    fn write(value: &Value, rng: &mut SplitMix64, out: &mut String) {
        match value {
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    gap(rng, out);
                    write(item, rng, out);
                    gap(rng, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                rng.shuffle(&mut keys);
                out.push('{');
                for (i, key) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    gap(rng, out);
                    out.push_str(&serde_json::to_string(key).unwrap());
                    gap(rng, out);
                    out.push(':');
                    gap(rng, out);
                    write(&map[key], rng, out);
                    gap(rng, out);
                }
                out.push('}');
            }
            scalar => out.push_str(&serde_json::to_string(scalar).unwrap()),
        }
    }
    let mut out = String::new();
    gap(rng, &mut out);
    write(value, rng, &mut out);
    gap(rng, &mut out);
    out
}

/// The interpreter built for this tree.
pub fn axon_bin() -> PathBuf {
    script_spawn::workspace_bin(
        "AXON_BIN",
        &[
            "build",
            "-p",
            "axon-core",
            "--no-default-features",
            "--bin",
            "axon",
        ],
        "axon",
    )
}

/// `cortex` built for this tree.
pub fn cortex_bin() -> PathBuf {
    script_spawn::workspace_bin(
        "CORTEX_BIN",
        &["build", "-p", "axon-cortex", "--bin", "cortex"],
        "cortex",
    )
}

/// `axon-loop` built for this tree.
pub fn axon_loop_bin() -> PathBuf {
    script_spawn::workspace_bin(
        "AXON_LOOP_BIN",
        &["build", "-p", "axon-loop", "--bin", "axon-loop"],
        "axon-loop",
    )
}
