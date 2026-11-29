//! The `native_integer` lowering (I015): a straight-line program over 64-bit
//! integers, one operation per gate in wire order.
//!
//! Arithmetic is checked, and each result is compared with the declared range
//! of its wire: the overflow policy is `reject`, so a value that leaves its
//! range ends the run with an error instead of flowing on. For a certified
//! circuit and a point of the domain neither can happen.

use serde_json::Value;

use crate::contracts::walk::Out;

use super::circuit::{Op, TypedCircuit};
use super::{EvalError, InputSlot};

/// One operation: compute a slot from earlier slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeOp {
    /// The slot written.
    pub dst: u32,
    /// The smallest raw value the wire may take.
    pub min: i64,
    /// The largest raw value the wire may take.
    pub max: i64,
    /// What is computed.
    pub kind: NativeOpKind,
}

/// What a [`NativeOp`] computes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeOpKind {
    /// `bias + sum(multiplier * slot)`.
    Affine {
        /// The constant term.
        bias: i64,
        /// `(slot, multiplier)`.
        terms: Vec<(u32, i64)>,
    },
    /// `max(0, slot)`.
    Relu {
        /// The slot read.
        src: u32,
    },
}

/// The `native_integer` lowering of a circuit. The fields are public so a
/// reader can inspect or serialize it; [`NativeProgram::runner`] refuses a
/// program whose slots are out of bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    /// The number of slots: one per wire.
    pub slots: u32,
    /// The inputs, in input order.
    pub inputs: Vec<InputSlot>,
    /// The operations, in execution order.
    pub ops: Vec<NativeOp>,
    /// The slots read as outputs, in output order.
    pub outputs: Vec<u32>,
}

/// Lowers a typed circuit to its `native_integer` form.
pub fn lower(circuit: &TypedCircuit) -> NativeProgram {
    let mut inputs = Vec::with_capacity(circuit.inputs().len());
    let mut ops = Vec::with_capacity(circuit.wires().len() - circuit.inputs().len());
    for (slot, wire) in circuit.wires().iter().enumerate() {
        let dst = slot as u32;
        let kind = match wire.op() {
            Op::Input => {
                inputs.push(InputSlot {
                    slot: dst,
                    min: wire.min(),
                    max: wire.max(),
                });
                continue;
            }
            Op::Affine { bias, terms } => NativeOpKind::Affine {
                bias: *bias,
                terms: terms.iter().map(|(s, m)| (*s as u32, *m)).collect(),
            },
            Op::Relu { input } => NativeOpKind::Relu { src: *input as u32 },
        };
        ops.push(NativeOp {
            dst,
            min: wire.min(),
            max: wire.max(),
            kind,
        });
    }
    NativeProgram {
        slots: circuit.wires().len() as u32,
        inputs,
        ops,
        outputs: circuit.outputs().iter().map(|o| *o as u32).collect(),
    }
}

impl NativeProgram {
    /// A runner that owns the slot file, so repeated runs do not allocate.
    /// [`EvalError::Malformed`] when a slot index is out of bounds.
    pub fn runner(&self) -> Result<NativeRunner<'_>, EvalError> {
        let in_bounds = |slot: &u32| *slot < self.slots;
        let ops_ok = self.ops.iter().all(|op| {
            in_bounds(&op.dst)
                && match &op.kind {
                    NativeOpKind::Affine { terms, .. } => terms.iter().all(|(s, _)| in_bounds(s)),
                    NativeOpKind::Relu { src } => in_bounds(src),
                }
        });
        if !ops_ok
            || !self.inputs.iter().all(|i| in_bounds(&i.slot))
            || !self.outputs.iter().all(in_bounds)
        {
            return Err(EvalError::Malformed);
        }
        Ok(NativeRunner {
            program: self,
            slots: vec![0; self.slots as usize],
        })
    }

    /// Runs the program once.
    pub fn run(&self, inputs: &[i64]) -> Result<Vec<i64>, EvalError> {
        let mut outputs = vec![0; self.outputs.len()];
        self.runner()?.run(inputs, &mut outputs)?;
        Ok(outputs)
    }

    /// The JSON form. Raw values are decimal strings.
    pub fn to_value(&self) -> Value {
        let ops = self
            .ops
            .iter()
            .map(|op| {
                let out = Out::new()
                    .put("dst", op.dst)
                    .put("min", op.min.to_string())
                    .put("max", op.max.to_string());
                let out = match &op.kind {
                    NativeOpKind::Affine { bias, terms } => {
                        out.put("op", "affine").put("bias", bias.to_string()).put(
                            "terms",
                            Value::Array(
                                terms
                                    .iter()
                                    .map(|(src, multiplier)| {
                                        Out::new()
                                            .put("src", *src)
                                            .put("multiplier", multiplier.to_string())
                                            .done()
                                    })
                                    .collect(),
                            ),
                        )
                    }
                    NativeOpKind::Relu { src } => out.put("op", "relu").put("src", *src),
                };
                out.done()
            })
            .collect();
        Out::new()
            .put("slots", self.slots)
            .put("inputs", inputs_value(&self.inputs))
            .put("ops", Value::Array(ops))
            .put("outputs", self.outputs.clone())
            .done()
    }
}

/// The JSON form of an input list, shared by both lowerings.
pub(crate) fn inputs_value(inputs: &[InputSlot]) -> Value {
    Value::Array(
        inputs
            .iter()
            .map(|i| {
                Out::new()
                    .put("slot", i.slot)
                    .put("min", i.min.to_string())
                    .put("max", i.max.to_string())
                    .done()
            })
            .collect(),
    )
}

/// A [`NativeProgram`] with its slot file.
#[derive(Debug)]
pub struct NativeRunner<'a> {
    program: &'a NativeProgram,
    slots: Vec<i64>,
}

impl NativeRunner<'_> {
    /// Runs the program on one point. `outputs` has one element per output.
    pub fn run(&mut self, inputs: &[i64], outputs: &mut [i64]) -> Result<(), EvalError> {
        let program = self.program;
        if inputs.len() != program.inputs.len() {
            return Err(EvalError::Arity {
                expected: program.inputs.len(),
                found: inputs.len(),
            });
        }
        if outputs.len() != program.outputs.len() {
            return Err(EvalError::Arity {
                expected: program.outputs.len(),
                found: outputs.len(),
            });
        }
        for (position, (input, value)) in program.inputs.iter().zip(inputs).enumerate() {
            if *value < input.min || *value > input.max {
                return Err(EvalError::InputOutOfRange { input: position });
            }
            self.slots[input.slot as usize] = *value;
        }
        for op in &program.ops {
            let overflow = EvalError::Overflow { slot: op.dst };
            let value = match &op.kind {
                NativeOpKind::Affine { bias, terms } => {
                    let mut sum = *bias;
                    for (src, multiplier) in terms {
                        sum = multiplier
                            .checked_mul(self.slots[*src as usize])
                            .and_then(|product| sum.checked_add(product))
                            .ok_or(overflow)?;
                    }
                    sum
                }
                NativeOpKind::Relu { src } => self.slots[*src as usize].max(0),
            };
            if value < op.min || value > op.max {
                return Err(EvalError::OutOfRange { slot: op.dst });
            }
            self.slots[op.dst as usize] = value;
        }
        for (output, slot) in outputs.iter_mut().zip(&program.outputs) {
            *output = self.slots[*slot as usize];
        }
        Ok(())
    }

    /// The value of every slot after the last successful run, in wire order.
    pub fn slots(&self) -> &[i64] {
        &self.slots
    }
}
