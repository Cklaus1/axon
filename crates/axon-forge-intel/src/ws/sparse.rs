//! The `sparse_tensor` lowering and its reference interpreter.
//!
//! The state is a vector with one slot per wire. Layer `d` holds every gate of
//! circuit depth `d` as one row of a sparse matrix in compressed-row form:
//!
//! ```text
//! state[rows[r]] = act_r(bias[r] + sum(vals[k] * state[cols[k]]))
//!     for k in row_ptr[r]..row_ptr[r + 1],   act_r = ReLU if relu[r] else identity
//! ```
//!
//! A row reads only slots written by earlier layers, so the rows of a layer are
//! independent of one another, as in a tensor program. Coefficients are stored
//! as integers; they are fixed, not learned.
//!
//! The interpreter evaluates the layers in the declared numeric profile. In
//! `int64` the arithmetic is checked. In `fp32` and `fp64` it is IEEE
//! arithmetic with no check at all, one multiply and one add per stored
//! coefficient, so a value past what the type represents exactly is rounded
//! as a tensor runtime would round it. That is the point: the three-way
//! qualification then reports the lowering as not exact. An output is read
//! back as an integer, and a non-integral or non-finite output is an error.

use serde_json::Value;

use crate::contracts::walk::Out;
use crate::contracts::Dtype;

use super::bounds::HostPrecision;
use super::circuit::{Op, TypedCircuit};
use super::native::inputs_value;
use super::{EvalError, InputSlot};

/// One layer: the gates of one circuit depth, in compressed-row form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseLayer {
    /// The slot each row writes.
    pub rows: Vec<u32>,
    /// Row `r` owns the entries `row_ptr[r]..row_ptr[r + 1]`.
    pub row_ptr: Vec<u32>,
    /// The slot each entry reads.
    pub cols: Vec<u32>,
    /// The coefficient of each entry.
    pub vals: Vec<i64>,
    /// The constant term of each row.
    pub bias: Vec<i64>,
    /// Whether each row ends in a ReLU.
    pub relu: Vec<bool>,
}

impl SparseLayer {
    fn empty() -> SparseLayer {
        SparseLayer {
            rows: Vec::new(),
            row_ptr: vec![0],
            cols: Vec::new(),
            vals: Vec::new(),
            bias: Vec::new(),
            relu: Vec::new(),
        }
    }

    fn push_row(&mut self, dst: u32, bias: i64, relu: bool) {
        self.rows.push(dst);
        self.bias.push(bias);
        self.relu.push(relu);
        self.row_ptr.push(self.cols.len() as u32);
    }

    fn shape_ok(&self, width: u32) -> bool {
        let rows = self.rows.len();
        self.bias.len() == rows
            && self.relu.len() == rows
            && self.row_ptr.len() == rows + 1
            && self.cols.len() == self.vals.len()
            && self.row_ptr.first() == Some(&0)
            && self.row_ptr.last().copied() == u32::try_from(self.cols.len()).ok()
            && self.row_ptr.windows(2).all(|pair| pair[0] <= pair[1])
            && self.rows.iter().chain(&self.cols).all(|slot| *slot < width)
    }
}

/// The `sparse_tensor` lowering of a circuit, for one numeric profile. The
/// fields are public so a reader can inspect or serialize it;
/// [`SparseProgram::runner`] refuses a program whose arrays do not fit
/// together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseProgram {
    /// The numeric type the interpreter evaluates in.
    pub dtype: Dtype,
    /// The length of the state vector: one slot per wire.
    pub width: u32,
    /// The inputs, in input order.
    pub inputs: Vec<InputSlot>,
    /// The layers, in evaluation order.
    pub layers: Vec<SparseLayer>,
    /// The slots read as outputs, in output order.
    pub outputs: Vec<u32>,
}

/// Lowers a typed circuit to its `sparse_tensor` form for `dtype`.
pub fn lower(circuit: &TypedCircuit, dtype: Dtype) -> SparseProgram {
    let depth = circuit.wires().iter().map(|w| w.depth()).max().unwrap_or(0);
    let mut layers: Vec<SparseLayer> = (0..depth).map(|_| SparseLayer::empty()).collect();
    let mut inputs = Vec::with_capacity(circuit.inputs().len());
    for (slot, wire) in circuit.wires().iter().enumerate() {
        let dst = slot as u32;
        match wire.op() {
            Op::Input => inputs.push(InputSlot {
                slot: dst,
                min: wire.min(),
                max: wire.max(),
            }),
            Op::Affine { bias, terms } => {
                let layer = &mut layers[wire.depth() as usize - 1];
                for (source, multiplier) in terms {
                    layer.cols.push(*source as u32);
                    layer.vals.push(*multiplier);
                }
                layer.push_row(dst, *bias, false);
            }
            Op::Relu { input } => {
                let layer = &mut layers[wire.depth() as usize - 1];
                layer.cols.push(*input as u32);
                layer.vals.push(1);
                layer.push_row(dst, 0, true);
            }
        }
    }
    SparseProgram {
        dtype,
        width: circuit.wires().len() as u32,
        inputs,
        layers,
        outputs: circuit.outputs().iter().map(|o| *o as u32).collect(),
    }
}

impl SparseProgram {
    /// A reference interpreter that owns the state vector, so repeated runs do
    /// not allocate. [`EvalError::Malformed`] when the arrays do not fit
    /// together or a slot is out of bounds.
    pub fn runner(&self) -> Result<SparseRunner<'_>, EvalError> {
        let in_bounds = |slot: &u32| *slot < self.width;
        if !self.layers.iter().all(|l| l.shape_ok(self.width))
            || !self.inputs.iter().all(|i| in_bounds(&i.slot))
            || !self.outputs.iter().all(in_bounds)
        {
            return Err(EvalError::Malformed);
        }
        let width = self.width as usize;
        Ok(SparseRunner {
            program: self,
            state: match self.dtype {
                Dtype::Int64 => State::Int64(vec![0; width]),
                Dtype::Fp32 => State::Fp32(vec![0.0; width]),
                Dtype::Fp64 => State::Fp64(vec![0.0; width]),
            },
        })
    }

    /// Runs the program once in its numeric profile.
    pub fn run(&self, inputs: &[i64]) -> Result<Vec<i64>, EvalError> {
        let mut outputs = vec![0; self.outputs.len()];
        self.runner()?.run(inputs, &mut outputs)?;
        Ok(outputs)
    }

    /// Runs the program once simulating `precision` (including `bf16` and
    /// `fp16` round-to-nearest-even arithmetic) to qualify host-precision
    /// exactness (`architecture/weight-space.md`).
    pub fn run_at_precision(
        &self,
        inputs: &[i64],
        precision: HostPrecision,
    ) -> Result<Vec<i64>, EvalError> {
        let in_bounds = |slot: &u32| *slot < self.width;
        if !self.layers.iter().all(|l| l.shape_ok(self.width))
            || !self.inputs.iter().all(|i| in_bounds(&i.slot))
            || !self.outputs.iter().all(in_bounds)
        {
            return Err(EvalError::Malformed);
        }
        let width = self.width as usize;
        let mut outputs = vec![0; self.outputs.len()];
        match precision {
            HostPrecision::Int64 => forward(self, &mut vec![0i64; width], inputs, &mut outputs)?,
            HostPrecision::Fp32 => forward(self, &mut vec![0.0f32; width], inputs, &mut outputs)?,
            HostPrecision::Fp64 => forward(self, &mut vec![0.0f64; width], inputs, &mut outputs)?,
            HostPrecision::Bf16 => {
                forward(self, &mut vec![Bf16(0.0); width], inputs, &mut outputs)?
            }
            HostPrecision::Fp16 => {
                forward(self, &mut vec![Fp16(0.0); width], inputs, &mut outputs)?
            }
        }
        Ok(outputs)
    }

    /// The JSON form. Coefficients are decimal strings.
    pub fn to_value(&self) -> Value {
        let strings =
            |values: &[i64]| Value::Array(values.iter().map(|v| v.to_string().into()).collect());
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                Out::new()
                    .put("rows", layer.rows.clone())
                    .put("row_ptr", layer.row_ptr.clone())
                    .put("cols", layer.cols.clone())
                    .put("vals", strings(&layer.vals))
                    .put("bias", strings(&layer.bias))
                    .put("relu", layer.relu.clone())
                    .done()
            })
            .collect();
        Out::new()
            .put("dtype", self.dtype)
            .put("width", self.width)
            .put("inputs", inputs_value(&self.inputs))
            .put("layers", Value::Array(layers))
            .put("outputs", self.outputs.clone())
            .done()
    }
}

/// A number type the interpreter can evaluate in.
trait Scalar: Copy {
    fn from_int(value: i64) -> Self;
    /// `self + coefficient * x`, or `None` where the type detects overflow.
    fn add_product(self, coefficient: i64, x: Self) -> Option<Self>;
    fn relu(self) -> Self;
    /// The value as an integer, or `None` when it is not one.
    fn to_int(self) -> Option<i64>;
}

impl Scalar for i64 {
    fn from_int(value: i64) -> i64 {
        value
    }

    fn add_product(self, coefficient: i64, x: i64) -> Option<i64> {
        self.checked_add(coefficient.checked_mul(x)?)
    }

    fn relu(self) -> i64 {
        self.max(0)
    }

    fn to_int(self) -> Option<i64> {
        Some(self)
    }
}

macro_rules! float_scalar {
    ($float:ty) => {
        impl Scalar for $float {
            fn from_int(value: i64) -> $float {
                value as $float
            }

            fn add_product(self, coefficient: i64, x: $float) -> Option<$float> {
                Some(self + coefficient as $float * x)
            }

            fn relu(self) -> $float {
                self.max(0.0)
            }

            fn to_int(self) -> Option<i64> {
                // 2^63 is exact in both float types; inside the half-open range
                // the cast does not saturate. NaN and the infinities fail the
                // comparisons.
                const TWO_63: $float = 9_223_372_036_854_775_808.0;
                (self.fract() == 0.0 && (-TWO_63..TWO_63).contains(&self)).then(|| self as i64)
            }
        }
    };
}

float_scalar!(f32);
float_scalar!(f64);

/// Software BF16 scalar (round-to-nearest-even on every op).
#[derive(Debug, Clone, Copy)]
struct Bf16(f32);

impl Bf16 {
    fn round(x: f32) -> f32 {
        if x.is_nan() || x.is_infinite() || x == 0.0 {
            return x;
        }
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
        f32::from_bits(rounded)
    }
}

impl Scalar for Bf16 {
    fn from_int(value: i64) -> Bf16 {
        Bf16(Self::round(value as f32))
    }

    fn add_product(self, coefficient: i64, x: Bf16) -> Option<Bf16> {
        let prod = Self::round(Self::round(coefficient as f32) * x.0);
        Some(Bf16(Self::round(self.0 + prod)))
    }

    fn relu(self) -> Bf16 {
        Bf16(self.0.max(0.0))
    }

    fn to_int(self) -> Option<i64> {
        self.0.to_int()
    }
}

/// Software IEEE-754 FP16 scalar (round-to-nearest-even on every op).
#[derive(Debug, Clone, Copy)]
struct Fp16(f32);

impl Fp16 {
    fn round(x: f32) -> f32 {
        if x.is_nan() || x.is_infinite() || x == 0.0 {
            return x;
        }
        let bits = x.to_bits();
        let sign = bits & 0x8000_0000;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x007F_FFFF;
        if exp > 15 {
            return f32::from_bits(sign | 0x7F80_0000); // overflow -> inf
        }
        if exp < -24 {
            return f32::from_bits(sign); // underflow -> signed zero
        }
        if exp < -14 {
            // Subnormal in fp16: shift right by (-14 - exp) + 13 bits from 24-bit significand.
            let full = 0x0080_0000 | mant;
            let shift = (-14 - exp + 13) as u32;
            let half = 1u32 << (shift - 1);
            let lsb = (full >> shift) & 1;
            let rounded = (full + half - 1 + lsb) >> shift;
            if rounded == 0 {
                return f32::from_bits(sign);
            }
            let val = (rounded as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        // Normal fp16: 10 mantissa bits (drop low 13 bits with RNE).
        let lsb = (mant >> 13) & 1;
        let rounded_mant = mant + 0x0FFF + lsb;
        let (final_exp, final_mant) = if rounded_mant >= 0x0080_0000 {
            (exp + 1, 0)
        } else {
            (exp, rounded_mant & 0x007F_E000)
        };
        if final_exp > 15 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        f32::from_bits(sign | (((final_exp + 127) as u32) << 23) | final_mant)
    }
}

impl Scalar for Fp16 {
    fn from_int(value: i64) -> Fp16 {
        Fp16(Self::round(value as f32))
    }

    fn add_product(self, coefficient: i64, x: Fp16) -> Option<Fp16> {
        let prod = Self::round(Self::round(coefficient as f32) * x.0);
        Some(Fp16(Self::round(self.0 + prod)))
    }

    fn relu(self) -> Fp16 {
        Fp16(self.0.max(0.0))
    }

    fn to_int(self) -> Option<i64> {
        self.0.to_int()
    }
}

#[derive(Debug)]
enum State {
    Int64(Vec<i64>),
    Fp32(Vec<f32>),
    Fp64(Vec<f64>),
}

/// A [`SparseProgram`] with its state vector: the reference interpreter.
#[derive(Debug)]
pub struct SparseRunner<'a> {
    program: &'a SparseProgram,
    state: State,
}

impl SparseRunner<'_> {
    /// Runs the program on one point in its numeric profile. `outputs` has one
    /// element per output.
    pub fn run(&mut self, inputs: &[i64], outputs: &mut [i64]) -> Result<(), EvalError> {
        match &mut self.state {
            State::Int64(state) => forward(self.program, state, inputs, outputs),
            State::Fp32(state) => forward(self.program, state, inputs, outputs),
            State::Fp64(state) => forward(self.program, state, inputs, outputs),
        }
    }
}

/// One forward pass. The shape was checked by [`SparseProgram::runner`], so
/// every index is in bounds.
fn forward<S: Scalar>(
    program: &SparseProgram,
    state: &mut [S],
    inputs: &[i64],
    outputs: &mut [i64],
) -> Result<(), EvalError> {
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
        state[input.slot as usize] = S::from_int(*value);
    }
    for layer in &program.layers {
        for (row, dst) in layer.rows.iter().enumerate() {
            let entries = layer.row_ptr[row] as usize..layer.row_ptr[row + 1] as usize;
            let mut sum = S::from_int(layer.bias[row]);
            for (coefficient, col) in layer.vals[entries.clone()].iter().zip(&layer.cols[entries]) {
                sum = sum
                    .add_product(*coefficient, state[*col as usize])
                    .ok_or(EvalError::Overflow { slot: *dst })?;
            }
            state[*dst as usize] = if layer.relu[row] { sum.relu() } else { sum };
        }
    }
    for (position, (output, slot)) in outputs.iter_mut().zip(&program.outputs).enumerate() {
        *output = state[*slot as usize]
            .to_int()
            .ok_or(EvalError::NotIntegral { output: position })?;
    }
    Ok(())
}
