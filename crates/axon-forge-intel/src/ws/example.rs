//! The worked example: bracket-depth counting to a declared maximum depth.
//!
//! The input is a fixed number of tokens, each [`OPEN`], [`CLOSE`] or
//! [`OTHER`]. The depth starts at 0. An opening bracket raises it, unless it is
//! already at the maximum depth; a closing bracket lowers it, unless it is
//! already 0. Either exception leaves the depth where it is and clears the
//! `within` flag. The outputs are the final depth and `within`, in that order.
//!
//! Two things in this file compute that function and share nothing:
//!
//! * [`bracket_depth`], the native reference: a loop, written by hand, that
//!   does not use the circuit IR;
//! * [`bracket_depth_circuit`], the affine/ReLU circuit.
//!
//! The circuit, per token `x_i` with the depth `d` before it and maximum `D`:
//!
//! ```text
//! s = d + x_i                      the unclamped depth, in [-1, D + 1]
//! d' = D - relu(D - relu(s))       s clamped to [0, D]
//! under = relu(-s)                 1 when a closing bracket met depth 0
//! over = relu(s - D)               1 when an opening bracket met depth D
//! ```
//!
//! and at the end `within = relu(1 - sum(under + over))`. The clamp is written
//! as two nested ReLUs because the bounds pass can prove that form in range
//! with intervals alone; `relu(s) - relu(s - D)` is the same function and is
//! not provable that way.

use crate::contracts::{Dtype, NumericProfile, OverflowPolicy};

use super::circuit::{Circuit, Decimal, Wire, WireSpec};
use super::compile::{CoreRequest, CoreSource, ReferenceDecl};
use super::NativeReference;

/// The token value of an opening bracket.
pub const OPEN: i64 = 1;
/// The token value of a closing bracket.
pub const CLOSE: i64 = -1;
/// The token value of anything else.
pub const OTHER: i64 = 0;

/// The token values of a text: `(` is [`OPEN`], `)` is [`CLOSE`], any other
/// character is [`OTHER`].
pub fn tokens(text: &str) -> Vec<i64> {
    text.chars()
        .map(|c| match c {
            '(' => OPEN,
            ')' => CLOSE,
            _ => OTHER,
        })
        .collect()
}

/// The native reference: the final depth and whether the depth stayed within
/// `0..=max_depth` throughout. `None` when a token is not one of the three
/// values. Hand-written; it does not use the circuit IR.
pub fn bracket_depth(max_depth: u32, tokens: &[i64]) -> Option<(u32, bool)> {
    let mut depth = 0;
    let mut within = true;
    for token in tokens {
        match *token {
            OPEN if depth < max_depth => depth += 1,
            CLOSE if depth > 0 => depth -= 1,
            OPEN | CLOSE => within = false,
            OTHER => {}
            _ => return None,
        }
    }
    Some((depth, within))
}

/// [`bracket_depth`] as a [`NativeReference`]: one input per token, outputs
/// `[depth, within]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BracketDepthReference {
    /// The declared maximum depth.
    pub max_depth: u32,
}

impl NativeReference for BracketDepthReference {
    fn eval(&self, inputs: &[i64], outputs: &mut [i64]) -> bool {
        match (bracket_depth(self.max_depth, inputs), outputs) {
            (Some((depth, within)), [depth_out, within_out]) => {
                *depth_out = i64::from(depth);
                *within_out = i64::from(within);
                true
            }
            _ => false,
        }
    }
}

/// The bracket-depth circuit for `tokens` tokens and a maximum depth of
/// `max_depth`. Inputs `x1..`, outputs the last depth wire and `within`.
pub fn bracket_depth_circuit(tokens: u32, max_depth: u32) -> Circuit {
    let top = i64::from(max_depth);
    let int = |min: i64, max: i64| WireSpec::BoundedInt { min, max };
    let one = Decimal::int(1);
    let minus_one = Decimal::int(-1);
    let depth_spec = int(0, top);
    let mut wires = vec![Wire::affine("d0", depth_spec, Decimal::ZERO, &[])];
    let mut faults: Vec<String> = Vec::new();
    for i in 1..=tokens {
        let name = |stem: &str| format!("{stem}{i}");
        let before = format!("d{}", i - 1);
        wires.push(Wire::input(name("x"), int(CLOSE, OPEN)));
        wires.push(Wire::affine(
            name("s"),
            int(-1, top + 1),
            Decimal::ZERO,
            &[(&before, one), (&name("x"), one)],
        ));
        // The clamp to [0, max_depth].
        wires.push(Wire::relu(name("p"), int(0, top + 1), &name("s")));
        wires.push(Wire::affine(
            name("q"),
            int(-1, top),
            Decimal::int(top),
            &[(&name("p"), minus_one)],
        ));
        wires.push(Wire::relu(name("r"), depth_spec, &name("q")));
        wires.push(Wire::affine(
            name("d"),
            depth_spec,
            Decimal::int(top),
            &[(&name("r"), minus_one)],
        ));
        // A closing bracket at depth 0.
        wires.push(Wire::affine(
            name("n"),
            int(-top - 1, 1),
            Decimal::ZERO,
            &[(&name("s"), minus_one)],
        ));
        wires.push(Wire::relu(name("under"), WireSpec::Bool, &name("n")));
        // An opening bracket at the maximum depth.
        wires.push(Wire::affine(
            name("t"),
            int(-top - 1, 1),
            Decimal::int(-top),
            &[(&name("s"), one)],
        ));
        wires.push(Wire::relu(name("over"), WireSpec::Bool, &name("t")));
        faults.push(name("under"));
        faults.push(name("over"));
    }
    let fault_terms: Vec<(&str, Decimal)> = faults.iter().map(|f| (f.as_str(), one)).collect();
    let fault_max = 2 * i64::from(tokens);
    wires.push(Wire::affine(
        "faults",
        int(0, fault_max),
        Decimal::ZERO,
        &fault_terms,
    ));
    wires.push(Wire::affine(
        "slack",
        int(1 - fault_max, 1),
        one,
        &[("faults", minus_one)],
    ));
    wires.push(Wire::relu("within", WireSpec::Bool, "slack"));
    Circuit {
        wires,
        outputs: vec![format!("d{tokens}"), "within".to_string()],
    }
}

/// The compilation request of the example: the circuit, a `reject` profile in
/// `dtype`, the whole declared domain (`3^tokens` points) and the built-in
/// reference.
pub fn bracket_depth_request(tokens: u32, max_depth: u32, dtype: Dtype) -> CoreRequest {
    CoreRequest {
        source: CoreSource {
            circuit: bracket_depth_circuit(tokens, max_depth),
            numeric_profile: NumericProfile {
                dtype,
                overflow_policy: OverflowPolicy::Reject,
                max_abs_intermediate: None,
            },
            domain: None,
            sample: None,
        },
        native_reference: ReferenceDecl::BracketDepth { max_depth },
    }
}
