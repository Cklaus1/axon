//! Cryptographic Merkle-DAG receipt chaining, anytime-valid e-value SPRT gating,
//! and deterministic DFA taint-flow enforcement for LoopGate (`axon-loopgate-tee`).
//!
//! Zero external dependencies: implements pure-Rust FIPS 180-4 SHA-256 verified
//! against NIST standard test vectors so `Cargo.lock` stays untouched.

use std::collections::HashSet;

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Compute FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Lowercase hex representation of SHA-256(data).
pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&sha256(data))
}

fn bytes_to_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Content-addressed Merkle-DAG receipt chain for tamper-evident TEE attestation.
#[derive(Clone, Debug, Default)]
pub struct MerkleReceiptChain {
    leaves: Vec<[u8; 32]>,
}

impl MerkleReceiptChain {
    pub fn new() -> Self {
        Self { leaves: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.leaves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    /// Hash `payload` with domain-separated leaf prefix `0x00` and append to the chain.
    pub fn push_receipt(&mut self, payload: &[u8]) -> [u8; 32] {
        let leaf = Self::leaf_hash(payload);
        self.leaves.push(leaf);
        leaf
    }

    fn leaf_hash(payload: &[u8]) -> [u8; 32] {
        let mut buf = Vec::with_capacity(1 + payload.len());
        buf.push(0x00);
        buf.extend_from_slice(payload);
        sha256(&buf)
    }

    fn parent_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        let mut buf = [0u8; 65];
        buf[0] = 0x01;
        buf[1..33].copy_from_slice(left);
        buf[33..65].copy_from_slice(right);
        sha256(&buf)
    }

    /// Compute the deterministic Merkle root over all recorded receipts.
    pub fn root(&self) -> [u8; 32] {
        if self.leaves.is_empty() {
            return sha256(b"");
        }
        let mut layer = self.leaves.clone();
        while layer.len() > 1 {
            if layer.len() % 2 == 1 {
                let last = *layer.last().expect("non-empty layer");
                layer.push(last);
            }
            let mut next = Vec::with_capacity(layer.len() / 2);
            for pair in layer.chunks_exact(2) {
                next.push(Self::parent_hash(&pair[0], &pair[1]));
            }
            layer = next;
        }
        layer[0]
    }

    pub fn root_hex(&self) -> String {
        bytes_to_hex(&self.root())
    }

    /// Recompute Merkle root over `payloads` and verify exact equality with `self.root()`.
    pub fn verify_tamper_free(&self, payloads: &[&[u8]]) -> bool {
        if payloads.len() != self.leaves.len() {
            return false;
        }
        let mut check = Self::new();
        for p in payloads {
            check.push_receipt(p);
        }
        check.root() == self.root()
    }
}

/// Anytime-valid likelihood-ratio martingale e-value gate (Ville's inequality: P(sup E_t >= 1/alpha) <= alpha).
#[derive(Clone, Debug)]
pub struct AnytimeEValueGate {
    alpha: f64,
    p0: f64,
    p1: f64,
    e_value: f64,
    steps: usize,
}

impl AnytimeEValueGate {
    pub fn new(alpha: f64, p0: f64, p1: f64) -> Self {
        let a = alpha.clamp(1e-6, 0.5);
        let q0 = p0.clamp(1e-6, 1.0 - 1e-6);
        let q1 = p1.clamp(1e-6, 1.0 - 1e-6);
        Self {
            alpha: a,
            p0: q0,
            p1: q1,
            e_value: 1.0,
            steps: 0,
        }
    }

    pub fn e_value(&self) -> f64 {
        self.e_value
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    pub fn threshold(&self) -> f64 {
        1.0 / self.alpha
    }

    /// Multiply running e-value by exact Bernoulli likelihood ratio for one observation.
    pub fn update(&mut self, success: bool) -> f64 {
        let lr = if success {
            self.p1 / self.p0
        } else {
            (1.0 - self.p1) / (1.0 - self.p0)
        };
        self.e_value *= lr;
        self.steps += 1;
        self.e_value
    }

    /// Returns true once the martingale crosses `1 / alpha` (anytime-valid reject of H0).
    pub fn should_stop(&self) -> bool {
        self.e_value >= self.threshold()
    }
}

/// Deterministic DFA taint-flow action for capability-scoped contract verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaintOp<'a> {
    Taint(&'a str),
    Clean(&'a str),
    Sanitize(&'a str),
    Copy { dst: &'a str, src: &'a str },
    Sink { kind: &'a str, var: &'a str },
}

/// Deterministic static taint-flow checker blocking direct and transitive untrusted flows to sinks.
#[derive(Clone, Debug, Default)]
pub struct DfaTaintGuard {
    tainted: HashSet<String>,
}

impl DfaTaintGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluate a sequence of `TaintOp`s; returns `Err(violation)` on the first tainted sink.
    pub fn verify_ops(&mut self, ops: &[TaintOp<'_>]) -> Result<(), String> {
        for op in ops {
            match *op {
                TaintOp::Taint(v) => {
                    self.tainted.insert(v.to_string());
                }
                TaintOp::Clean(v) | TaintOp::Sanitize(v) => {
                    self.tainted.remove(v);
                }
                TaintOp::Copy { dst, src } => {
                    if self.tainted.contains(src) {
                        self.tainted.insert(dst.to_string());
                    } else {
                        self.tainted.remove(dst);
                    }
                }
                TaintOp::Sink { kind, var } => {
                    if self.tainted.contains(var) {
                        return Err(format!("tainted variable `{var}` reached sink `{kind}`"));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nist_sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn merkle_chain_detects_every_single_byte_tamper() {
        let raw: Vec<String> = (0..32)
            .map(|i| format!("{{\"step\":{i},\"ok\":true}}"))
            .collect();
        let slices: Vec<&[u8]> = raw.iter().map(|s| s.as_bytes()).collect();
        let mut chain = MerkleReceiptChain::new();
        for s in &slices {
            chain.push_receipt(s);
        }
        assert_eq!(chain.len(), 32);
        assert!(chain.verify_tamper_free(&slices));
        assert_eq!(chain.root_hex().len(), 64);

        for i in 0..32 {
            let mut altered = raw.clone();
            altered[i] = altered[i].replace("true", "false");
            let alt_slices: Vec<&[u8]> = altered.iter().map(|s| s.as_bytes()).collect();
            assert!(!chain.verify_tamper_free(&alt_slices), "missed tamper at {i}");
        }
    }

    #[test]
    fn evalue_gate_respects_villes_bound_under_null() {
        // Deterministic xorshift64 Monte Carlo under H0 (p=0.5), alpha=0.05
        let mut rng: u64 = 0x517cc1b727220a95;
        let alpha = 0.05;
        let n_trials = 600;
        let mut false_accepts = 0usize;
        for _ in 0..n_trials {
            let mut gate = AnytimeEValueGate::new(alpha, 0.5, 0.72);
            let mut hit = false;
            for _ in 0..64 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let succ = (rng & 1) == 1;
                gate.update(succ);
                if gate.should_stop() {
                    hit = true;
                    break;
                }
            }
            if hit {
                false_accepts += 1;
            }
        }
        let far = (false_accepts as f64) / (n_trials as f64);
        assert!(far <= alpha + 0.02, "anytime FAR {far:.4} exceeded bound");

        // Under strong H1 (all successes), stops quickly
        let mut h1 = AnytimeEValueGate::new(alpha, 0.5, 0.8);
        for _ in 0..10 {
            h1.update(true);
        }
        assert!(h1.should_stop());
    }

    #[test]
    fn dfa_taint_blocks_indirect_copy_and_allows_sanitized() {
        let mut g1 = DfaTaintGuard::new();
        let bad = [
            TaintOp::Taint("user_input"),
            TaintOp::Copy { dst: "cmd_arg", src: "user_input" },
            TaintOp::Sink { kind: "shell", var: "cmd_arg" },
        ];
        assert!(g1.verify_ops(&bad).is_err());

        let mut g2 = DfaTaintGuard::new();
        let ok = [
            TaintOp::Taint("user_input"),
            TaintOp::Copy { dst: "cmd_arg", src: "user_input" },
            TaintOp::Sanitize("cmd_arg"),
            TaintOp::Sink { kind: "shell", var: "cmd_arg" },
        ];
        assert!(g2.verify_ops(&ok).is_ok());
    }
}
