//! The typed circuit IR.
//!
//! A [`Circuit`] is the source form: wires in definition order, each with a
//! declared type and range and the gate that drives it. A gate reads earlier
//! wires only, so a circuit is acyclic by construction. Quantities are fixed
//! decimals ([`Decimal`]), written as decimal strings in JSON.
//!
//! [`Circuit::check`] gives the [`TypedCircuit`], the form every later stage
//! reads. There, a wire of scale `s` carries the integer `value * 10^s` (its
//! raw value), ranges are raw, and every coefficient is the integer that maps
//! raw inputs to the raw output. A coefficient that would need rounding at the
//! output scale is refused, so integer evaluation of a typed circuit is the
//! exact value of the source circuit.
//!
//! Fixed-point rule for an affine gate with output scale `t`: a term with
//! coefficient scale `c` on a wire of scale `s` needs `s + c <= t`, and its
//! integer multiplier is `mantissa * 10^(t - s - c)`. A ReLU keeps the scale of
//! its input.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::contracts::walk::{is_decimal_string, str_enum, ArrayRule, Obj, Out};
use crate::contracts::WireType;
use crate::error::{ForgeError, Result};

/// The kind schema refusals of a circuit source carry.
pub(crate) const K: &str = "ws-core-source";
const OP: &str = "ws.circuit";
const DECIMAL_PATTERN: &str = "^-?(0|[1-9][0-9]*)(\\.[0-9]+)?$";

/// The largest number of fraction digits a [`Decimal`] or a fixed-point wire
/// has: `10^18` is the largest power of ten in 64 bits.
pub const MAX_SCALE: u8 = 18;

/// A fixed decimal, `mantissa / 10^scale`, kept normalized (no trailing zero in
/// the fraction), so equal values are equal and print the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Decimal {
    mantissa: i64,
    scale: u8,
}

impl Decimal {
    /// Zero.
    pub const ZERO: Decimal = Decimal::int(0);

    /// An integer.
    pub const fn int(value: i64) -> Decimal {
        Decimal {
            mantissa: value,
            scale: 0,
        }
    }

    /// `mantissa / 10^scale`. `None` when `scale` is above [`MAX_SCALE`].
    pub fn new(mantissa: i64, scale: u8) -> Option<Decimal> {
        if scale > MAX_SCALE {
            return None;
        }
        let (mut mantissa, mut scale) = (mantissa, scale);
        while scale > 0 && mantissa % 10 == 0 {
            mantissa /= 10;
            scale -= 1;
        }
        Some(Decimal { mantissa, scale })
    }

    /// Reads `^-?(0|[1-9][0-9]*)(\.[0-9]+)?$`. `None` for any other text, for
    /// more than [`MAX_SCALE`] fraction digits and for a value outside 64 bits.
    pub fn parse(text: &str) -> Option<Decimal> {
        if !is_decimal_string(text) {
            return None;
        }
        let (negative, body) = match text.strip_prefix('-') {
            Some(body) => (true, body),
            None => (false, text),
        };
        let (int, frac) = body.split_once('.').unwrap_or((body, ""));
        if frac.len() > usize::from(MAX_SCALE) {
            return None;
        }
        // Accumulated below zero, so the most negative 64-bit value parses.
        let mut below: i64 = 0;
        for digit in int.bytes().chain(frac.bytes()) {
            below = below
                .checked_mul(10)?
                .checked_sub(i64::from(digit - b'0'))?;
        }
        let mantissa = if negative {
            below
        } else {
            below.checked_neg()?
        };
        Decimal::new(mantissa, frac.len() as u8)
    }

    /// The numerator of the normalized form.
    pub fn mantissa(self) -> i64 {
        self.mantissa
    }

    /// The number of fraction digits of the normalized form.
    pub fn scale(self) -> u8 {
        self.scale
    }

    /// The exact integer `value * 10^scale`: the raw value on a wire of that
    /// scale. `None` when it would need rounding or does not fit 64 bits.
    pub fn raw_at(self, scale: u8) -> Option<i64> {
        let shift = scale.checked_sub(self.scale)?;
        self.mantissa
            .checked_mul(10_i64.checked_pow(u32::from(shift))?)
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.scale == 0 {
            return write!(f, "{}", self.mantissa);
        }
        let unit = 10_u64.pow(u32::from(self.scale));
        let abs = self.mantissa.unsigned_abs();
        let sign = if self.mantissa < 0 { "-" } else { "" };
        write!(
            f,
            "{sign}{}.{:0width$}",
            abs / unit,
            abs % unit,
            width = usize::from(self.scale)
        )
    }
}

/// The declared type and range of a wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireSpec {
    /// A boolean: 0 or 1.
    Bool,
    /// An integer in `min..=max`.
    BoundedInt {
        /// The smallest value.
        min: i64,
        /// The largest value.
        max: i64,
    },
    /// A fixed-point number with `scale` fraction digits in `min..=max`.
    FixedDecimal {
        /// The number of fraction digits.
        scale: u8,
        /// The smallest value.
        min: Decimal,
        /// The largest value.
        max: Decimal,
    },
}

impl WireSpec {
    /// The contract wire type.
    pub fn kind(self) -> WireType {
        match self {
            WireSpec::Bool => WireType::Bool,
            WireSpec::BoundedInt { .. } => WireType::BoundedInt,
            WireSpec::FixedDecimal { .. } => WireType::FixedDecimal,
        }
    }
}

/// One term of an affine gate: a fixed coefficient on an earlier wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Term {
    /// The name of an earlier wire.
    pub wire: String,
    /// The fixed coefficient.
    pub coeff: Decimal,
}

/// What drives a wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gate {
    /// The caller supplies the value.
    Input,
    /// `bias + sum(coeff * wire)`.
    Affine {
        /// The constant term.
        bias: Decimal,
        /// The terms, each on a distinct earlier wire. May be empty.
        terms: Vec<Term>,
    },
    /// `max(0, input)`.
    Relu {
        /// The name of an earlier wire.
        input: String,
    },
}

/// A wire: its name, its declared type and range, and its gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wire {
    /// The name, unique in the circuit.
    pub name: String,
    /// The declared type and range.
    pub spec: WireSpec,
    /// The gate that drives the wire.
    pub gate: Gate,
}

impl Wire {
    /// An input wire.
    pub fn input(name: impl Into<String>, spec: WireSpec) -> Wire {
        Wire {
            name: name.into(),
            spec,
            gate: Gate::Input,
        }
    }

    /// An affine wire.
    pub fn affine(
        name: impl Into<String>,
        spec: WireSpec,
        bias: Decimal,
        terms: &[(&str, Decimal)],
    ) -> Wire {
        Wire {
            name: name.into(),
            spec,
            gate: Gate::Affine {
                bias,
                terms: terms
                    .iter()
                    .map(|(wire, coeff)| Term {
                        wire: (*wire).to_string(),
                        coeff: *coeff,
                    })
                    .collect(),
            },
        }
    }

    /// A ReLU wire.
    pub fn relu(name: impl Into<String>, spec: WireSpec, input: &str) -> Wire {
        Wire {
            name: name.into(),
            spec,
            gate: Gate::Relu {
                input: input.to_string(),
            },
        }
    }

    fn read(path: &str, value: &Value) -> Result<Wire> {
        let mut o = Obj::new(K, path, value)?;
        let name = o.string("name", 1)?;
        let spec = match o.enumeration::<WireType>("type")? {
            WireType::Bool => WireSpec::Bool,
            WireType::BoundedInt => WireSpec::BoundedInt {
                min: integer(&mut o, "min")?,
                max: integer(&mut o, "max")?,
            },
            WireType::FixedDecimal => {
                let scale = o.uint("scale", 0)?;
                if scale > u64::from(MAX_SCALE) {
                    return Err(o.refuse("scale", format!("scale {scale} is above {MAX_SCALE}")));
                }
                WireSpec::FixedDecimal {
                    scale: scale as u8,
                    min: decimal(&mut o, "min")?,
                    max: decimal(&mut o, "max")?,
                }
            }
            other => {
                return Err(ForgeError::refused(
                    OP,
                    o.at("type"),
                    format!(
                        "{other} wires are not built: this IR has bool, bounded_int and \
                         fixed_decimal wires"
                    ),
                ))
            }
        };
        let gate = {
            let mut g = o.object("gate")?;
            let gate = match g.enumeration::<GateKind>("kind")? {
                GateKind::Input => Gate::Input,
                GateKind::Affine => {
                    let bias = decimal(&mut g, "bias")?;
                    let mut terms = Vec::new();
                    for (term_path, item) in g.array("terms", 0)? {
                        let mut t = Obj::new(K, term_path, item)?;
                        terms.push(Term {
                            wire: t.string("wire", 1)?,
                            coeff: decimal(&mut t, "coeff")?,
                        });
                        t.finish()?;
                    }
                    Gate::Affine { bias, terms }
                }
                GateKind::Relu => Gate::Relu {
                    input: g.string("input", 1)?,
                },
            };
            g.finish()?;
            gate
        };
        o.finish()?;
        Ok(Wire { name, spec, gate })
    }

    fn to_value(&self) -> Value {
        let out = Out::new()
            .put("name", self.name.as_str())
            .put("type", self.spec.kind());
        let out = match self.spec {
            WireSpec::Bool => out,
            WireSpec::BoundedInt { min, max } => {
                out.put("min", min.to_string()).put("max", max.to_string())
            }
            WireSpec::FixedDecimal { scale, min, max } => out
                .put("scale", u64::from(scale))
                .put("min", min.to_string())
                .put("max", max.to_string()),
        };
        let gate = match &self.gate {
            Gate::Input => Out::new().put("kind", GateKind::Input),
            Gate::Affine { bias, terms } => Out::new()
                .put("kind", GateKind::Affine)
                .put("bias", bias.to_string())
                .put(
                    "terms",
                    Value::Array(
                        terms
                            .iter()
                            .map(|t| {
                                Out::new()
                                    .put("wire", t.wire.as_str())
                                    .put("coeff", t.coeff.to_string())
                                    .done()
                            })
                            .collect(),
                    ),
                ),
            Gate::Relu { input } => Out::new()
                .put("kind", GateKind::Relu)
                .put("input", input.as_str()),
        };
        out.put("gate", gate.done()).done()
    }
}

str_enum! {
    /// The gate kinds, as their source strings.
    GateKind {
        Input => "input",
        Affine => "affine",
        Relu => "relu",
    }
}

/// A required decimal-string property.
pub(crate) fn decimal(o: &mut Obj<'_>, key: &'static str) -> Result<Decimal> {
    let text = o.pattern(key, is_decimal_string, DECIMAL_PATTERN)?;
    Decimal::parse(&text).ok_or_else(|| {
        o.refuse(
            key,
            format!("{text:?} has more than {MAX_SCALE} fraction digits or does not fit 64 bits"),
        )
    })
}

/// A required decimal-string property that is an integer.
pub(crate) fn integer(o: &mut Obj<'_>, key: &'static str) -> Result<i64> {
    let value = decimal(o, key)?;
    if value.scale() != 0 {
        return Err(o.refuse(key, format!("{value} is not an integer")));
    }
    Ok(value.mantissa())
}

/// A circuit in source form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Circuit {
    /// The wires, in definition order.
    pub wires: Vec<Wire>,
    /// The names of the output wires, in output order.
    pub outputs: Vec<String>,
}

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(OP, field, reason)
}

impl Circuit {
    /// Reads the JSON form. A shape refusal is a schema-layer error of kind
    /// `ws-core-source`.
    pub fn from_value(value: &Value) -> Result<Circuit> {
        Circuit::read("$", value)
    }

    pub(crate) fn read(path: &str, value: &Value) -> Result<Circuit> {
        let mut o = Obj::new(K, path, value)?;
        let mut wires = Vec::new();
        for (wire_path, item) in o.array("wires", 1)? {
            wires.push(Wire::read(&wire_path, item)?);
        }
        let outputs = o.strings(
            "outputs",
            ArrayRule {
                unique: true,
                ..ArrayRule::NON_EMPTY
            },
        )?;
        o.finish()?;
        Ok(Circuit { wires, outputs })
    }

    /// The JSON form. Its canonical bytes are what [`TypedCircuit::ir_digest`]
    /// hashes.
    pub fn to_value(&self) -> Value {
        Out::new()
            .put(
                "wires",
                Value::Array(self.wires.iter().map(Wire::to_value).collect()),
            )
            .put("outputs", self.outputs.clone())
            .done()
    }

    /// Type-checks the circuit and resolves it to integers.
    ///
    /// Refuses: no wire, no input or no output; an empty or repeated name; a
    /// gate that names a wire not defined before it; an empty declared range; a
    /// range, bias or coefficient that is not exact at the scale of its wire; a
    /// ReLU whose input has another scale; a term that repeats a wire.
    pub fn check(&self) -> Result<TypedCircuit> {
        if self.wires.is_empty() {
            return Err(refuse("wires", "a circuit has at least one wire"));
        }
        let mut index: BTreeMap<&str, usize> = BTreeMap::new();
        let mut wires: Vec<TypedWire> = Vec::with_capacity(self.wires.len());
        let mut inputs = Vec::new();
        for (i, wire) in self.wires.iter().enumerate() {
            let at = |field: &str| format!("wires[{i}].{field}");
            if wire.name.is_empty() {
                return Err(refuse(at("name"), "a wire name is not empty"));
            }
            let (scale, min, max) = match wire.spec {
                WireSpec::Bool => (0, 0, 1),
                WireSpec::BoundedInt { min, max } => (0, min, max),
                WireSpec::FixedDecimal { scale, min, max } => {
                    if scale > MAX_SCALE {
                        return Err(refuse(
                            at("scale"),
                            format!("scale {scale} is above {MAX_SCALE}"),
                        ));
                    }
                    let raw = |field: &str, value: Decimal| {
                        value.raw_at(scale).ok_or_else(|| {
                            refuse(at(field), format!("{value} is not exact at scale {scale}"))
                        })
                    };
                    (scale, raw("min", min)?, raw("max", max)?)
                }
            };
            if min > max {
                return Err(refuse(at("min"), "the declared range is empty"));
            }
            let lookup = |field: String, name: &str| {
                index.get(name).copied().ok_or_else(|| {
                    refuse(
                        field,
                        format!("{name:?} names no wire defined before this one"),
                    )
                })
            };
            let (op, depth) = match &wire.gate {
                Gate::Input => {
                    inputs.push(i);
                    (Op::Input, 0)
                }
                Gate::Relu { input } => {
                    let source = lookup(at("gate.input"), input)?;
                    if wires[source].scale != scale {
                        return Err(refuse(
                            at("gate.input"),
                            format!(
                                "a ReLU keeps the scale of its input: {input:?} has scale {}, \
                                 this wire has scale {scale}",
                                wires[source].scale
                            ),
                        ));
                    }
                    (Op::Relu { input: source }, wires[source].depth + 1)
                }
                Gate::Affine { bias, terms } => {
                    let raw_bias = bias.raw_at(scale).ok_or_else(|| {
                        refuse(
                            at("gate.bias"),
                            format!("{bias} is not exact at scale {scale}"),
                        )
                    })?;
                    let mut resolved: Vec<(usize, i64)> = Vec::with_capacity(terms.len());
                    let mut depth = 1;
                    for (k, term) in terms.iter().enumerate() {
                        let source = lookup(at(&format!("gate.terms[{k}].wire")), &term.wire)?;
                        if resolved.iter().any(|(seen, _)| *seen == source) {
                            return Err(refuse(
                                at(&format!("gate.terms[{k}].wire")),
                                format!("{:?} appears in more than one term", term.wire),
                            ));
                        }
                        let coeff_field = || at(&format!("gate.terms[{k}].coeff"));
                        let product_scale = wires[source].scale + term.coeff.scale();
                        let multiplier = scale
                            .checked_sub(product_scale)
                            .ok_or_else(|| {
                                refuse(
                                    coeff_field(),
                                    format!(
                                        "{} on a wire of scale {} has {product_scale} fraction \
                                         digits, this wire has {scale}: the term would need \
                                         rounding",
                                        term.coeff, wires[source].scale
                                    ),
                                )
                            })
                            .and_then(|shift| {
                                10_i64
                                    .checked_pow(u32::from(shift))
                                    .and_then(|unit| term.coeff.mantissa().checked_mul(unit))
                                    .ok_or_else(|| {
                                        refuse(
                                            coeff_field(),
                                            "the integer multiplier does not fit 64 bits",
                                        )
                                    })
                            })?;
                        depth = depth.max(wires[source].depth + 1);
                        resolved.push((source, multiplier));
                    }
                    (
                        Op::Affine {
                            bias: raw_bias,
                            terms: resolved,
                        },
                        depth,
                    )
                }
            };
            if index.insert(wire.name.as_str(), i).is_some() {
                return Err(refuse(
                    at("name"),
                    format!("{:?} is declared more than once", wire.name),
                ));
            }
            wires.push(TypedWire {
                name: wire.name.clone(),
                kind: wire.spec.kind(),
                scale,
                min,
                max,
                op,
                depth,
            });
        }
        if inputs.is_empty() {
            return Err(refuse("wires", "a circuit has at least one input gate"));
        }
        if self.outputs.is_empty() {
            return Err(refuse("outputs", "a circuit has at least one output"));
        }
        let mut outputs = Vec::with_capacity(self.outputs.len());
        for (k, name) in self.outputs.iter().enumerate() {
            let wire = index.get(name.as_str()).copied().ok_or_else(|| {
                refuse(format!("outputs[{k}]"), format!("{name:?} names no wire"))
            })?;
            if outputs.contains(&wire) {
                return Err(refuse(
                    format!("outputs[{k}]"),
                    format!("{name:?} is listed more than once"),
                ));
            }
            outputs.push(wire);
        }
        let bytes = axon_canonical::canonical_bytes(&self.to_value())?;
        let ir_digest = format!("sha256:{:x}", Sha256::digest(&bytes));
        Ok(TypedCircuit {
            wires,
            inputs,
            outputs,
            ir_digest,
        })
    }
}

/// What computes a typed wire, over raw integers and wire indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// The caller supplies the value.
    Input,
    /// `bias + sum(multiplier * wire)`.
    Affine {
        /// The constant term, raw at the scale of the wire.
        bias: i64,
        /// `(wire index, integer multiplier)`, each wire once.
        terms: Vec<(usize, i64)>,
    },
    /// `max(0, input)`.
    Relu {
        /// The index of the input wire.
        input: usize,
    },
}

/// A checked wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedWire {
    name: String,
    kind: WireType,
    scale: u8,
    min: i64,
    max: i64,
    op: Op,
    depth: u32,
}

impl TypedWire {
    /// The name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The contract wire type.
    pub fn kind(&self) -> WireType {
        self.kind
    }

    /// The number of fraction digits; 0 for a boolean or an integer.
    pub fn scale(&self) -> u8 {
        self.scale
    }

    /// The smallest declared raw value.
    pub fn min(&self) -> i64 {
        self.min
    }

    /// The largest declared raw value.
    pub fn max(&self) -> i64 {
        self.max
    }

    /// What computes the wire.
    pub fn op(&self) -> &Op {
        &self.op
    }

    /// 0 for an input; otherwise one more than the deepest wire the gate reads.
    pub fn depth(&self) -> u32 {
        self.depth
    }
}

/// A circuit that passed [`Circuit::check`]. Built nowhere else, so its
/// indices are valid and every gate reads earlier wires only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedCircuit {
    wires: Vec<TypedWire>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    ir_digest: String,
}

impl TypedCircuit {
    /// The wires, in definition order.
    pub fn wires(&self) -> &[TypedWire] {
        &self.wires
    }

    /// The indices of the input wires, in input order.
    pub fn inputs(&self) -> &[usize] {
        &self.inputs
    }

    /// The indices of the output wires, in output order.
    pub fn outputs(&self) -> &[usize] {
        &self.outputs
    }

    /// `sha256:` of the canonical bytes of the source circuit. Reproducible:
    /// it does not depend on key order, whitespace or how a decimal was
    /// spelled.
    pub fn ir_digest(&self) -> &str {
        &self.ir_digest
    }

    /// The wire types the circuit uses, in schema order, each once.
    pub fn wire_types(&self) -> Vec<WireType> {
        WireType::ALL
            .iter()
            .copied()
            .filter(|kind| self.wires.iter().any(|w| w.kind == *kind))
            .collect()
    }
}
