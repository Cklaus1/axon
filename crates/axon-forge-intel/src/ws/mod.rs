//! Weight-space core compiler (FI-10).
//!
//! `PKG/profiles/intelligence/architecture/weight-space.md`, core only. A
//! core is a fixed-coefficient circuit; nothing here fits a host, loads a
//! binding or moves a candidate into service.
//!
//! The pipeline, one module per stage:
//!
//! 1. [`circuit`]: the typed IR. Boolean, bounded-integer and fixed-point
//!    wires; input, affine and ReLU gates; fixed decimal coefficients. A source
//!    [`Circuit`] is checked into a [`TypedCircuit`], where every value is an
//!    integer in the raw unit of its wire and every coefficient is an integer.
//!    The canonical serialization of the source gives the `ir_digest`.
//! 2. [`bounds`]: interval analysis proves that every wire stays in its
//!    declared range and that no intermediate exceeds what the declared numeric
//!    profile represents exactly. The proof is a [`BoundsCertificate`]; a
//!    circuit the analysis cannot prove is refused.
//! 3. [`native`]: the `native_integer` lowering (I015), a straight-line checked
//!    64-bit program.
//! 4. [`sparse`]: the `sparse_tensor` lowering, one sparse affine layer per
//!    circuit depth, run by a reference interpreter in the declared profile
//!    (`int64`, `fp32` or `fp64`).
//! 5. [`mod@qualify`]: three-way qualification. Both lowerings are compared with an
//!    independent [`NativeReference`], a hand-written function that does not
//!    use the IR. Agreement on every point of a declared domain of at most 2^20
//!    points is `proved_within_domain`; agreement on a seeded sample is
//!    `empirically_qualified` for the tested scope. There is no third value
//!    (I014): a disagreement is reported with the point and yields no document.
//! 6. [`compile`]: [`compile_core`] returns a [`CoreBody`] and a
//!    [`QualificationObservation`]. [`core_document`] turns them into a
//!    `WeightSpaceCore` document only with caller-supplied evidence references.
//!    A [`CoreRequest`] is the JSON input: a source and the name of a built-in
//!    reference.
//!
//! [`example`] is the worked example, bracket-depth counting to a declared
//! maximum depth. [`binding`] is `fit_binding`, which exists as its refusal
//! rule only (spec row FI-94).
//!
//! Not built here, and not in the FI-10 list: constant folding, dead-unit
//! elimination, the `fused_kernel` and `layerwise_residual` lowerings, and the
//! wire types `one_hot_symbol`, `register` and `tensor`.

pub mod binding;
pub mod bounds;
pub mod circuit;
pub mod compile;
pub mod example;
pub mod native;
pub mod qualify;
pub mod sparse;

use std::fmt;

pub use binding::{fit_binding, needed_operations, NeededOperation};
pub use bounds::{
    certify, certify_for_host_precision, exact_integer_limit, BoundsCertificate, HostPrecision,
    WireBound,
};
pub use circuit::{Circuit, Decimal, Gate, Op, Term, TypedCircuit, TypedWire, Wire, WireSpec};
pub use compile::{
    compile_core, core_document, CoreBody, CoreCompilation, CoreEvidence, CoreRequest, CoreSource,
    QualificationObservation, ReferenceDecl,
};
pub use native::{NativeOp, NativeOpKind, NativeProgram, NativeRunner};
pub use qualify::{
    qualify, Disagreement, Domain, DomainInput, Fault, Method, Outcome, Qualification, SamplePlan,
    Verdict, EXHAUSTIVE_LIMIT, SAMPLE_PRNG,
};
pub use sparse::{SparseLayer, SparseProgram, SparseRunner};

/// Why an evaluation produced no outputs. Inside the declared domain a
/// lowering of a certified circuit never returns one of these; qualification
/// counts any of them as a disagreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalError {
    /// The input or output slice has the wrong length.
    Arity {
        /// The length the program declares.
        expected: usize,
        /// The length it was given.
        found: usize,
    },
    /// An input is outside its declared range: the point is not in the domain.
    InputOutOfRange {
        /// The position of the input.
        input: usize,
    },
    /// 64-bit integer arithmetic overflowed while computing a slot.
    Overflow {
        /// The slot being computed.
        slot: u32,
    },
    /// A wire left its declared range (overflow policy `reject`).
    OutOfRange {
        /// The slot of the wire.
        slot: u32,
    },
    /// A float-profile output is not a finite integer.
    NotIntegral {
        /// The position of the output.
        output: usize,
    },
    /// The program does not have the shape its lowering produces.
    Malformed,
    /// The native reference is not defined at the point.
    Undefined,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::Arity { expected, found } => {
                write!(f, "expected {expected} value(s), found {found}")
            }
            EvalError::InputOutOfRange { input } => {
                write!(f, "input {input} is outside its declared range")
            }
            EvalError::Overflow { slot } => write!(f, "64-bit overflow at slot {slot}"),
            EvalError::OutOfRange { slot } => {
                write!(f, "slot {slot} left its declared range")
            }
            EvalError::NotIntegral { output } => {
                write!(f, "output {output} is not a finite integer")
            }
            EvalError::Malformed => f.write_str("malformed program"),
            EvalError::Undefined => f.write_str("the reference is undefined here"),
        }
    }
}

/// Where a lowered program reads one input, and the declared range it guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputSlot {
    /// The slot the input is written to.
    pub slot: u32,
    /// The smallest admissible raw value.
    pub min: i64,
    /// The largest admissible raw value.
    pub max: i64,
}

/// An independent native reference: a hand-written function that does not use
/// the circuit IR. It is the third party of the three-way qualification and
/// the thing `native_reference_ref` names.
///
/// Inputs and outputs are raw integers in circuit input and output order. The
/// return value is `false` where the reference is undefined.
pub trait NativeReference {
    /// Writes the outputs for `inputs`.
    fn eval(&self, inputs: &[i64], outputs: &mut [i64]) -> bool;
}

impl<F: Fn(&[i64], &mut [i64]) -> bool> NativeReference for F {
    fn eval(&self, inputs: &[i64], outputs: &mut [i64]) -> bool {
        self(inputs, outputs)
    }
}
