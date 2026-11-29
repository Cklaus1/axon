//! The built-in pure operation set.
//!
//! No capability registry exists in this build (spec row FI-91), so the
//! compiler knows the meaning of exactly these six capabilities and of no
//! other. Constant folding evaluates a node only when its capability is one of
//! them; `compile` holds a node that names one to its port signature and a
//! constant on a port of a built-in type to that type.
//!
//! Every operation is total, deterministic and free of effects. Integers are
//! 32-bit two's complement and arithmetic wraps, so every result is a strict
//! JSON integer.

use serde_json::Value;

/// The built-in integer type: a JSON integer in the `i32` range.
pub const INT_TYPE: &str = "pathway.type.int@1";
/// The built-in boolean type: a JSON boolean.
pub const BOOL_TYPE: &str = "pathway.type.bool@1";

/// One built-in operation.
#[derive(Debug)]
pub struct Operation {
    /// The capability revision that names it.
    pub capability_ref: &'static str,
    /// The input port types.
    pub inputs: &'static [&'static str],
    /// The output port types.
    pub outputs: &'static [&'static str],
    function: fn(&[Value]) -> Option<Vec<Value>>,
}

impl Operation {
    /// The outputs for these inputs; `None` when the inputs are not of the
    /// operation's input types.
    pub fn apply(&self, inputs: &[Value]) -> Option<Vec<Value>> {
        if inputs.len() != self.inputs.len() {
            return None;
        }
        (self.function)(inputs)
    }
}

/// The six operations, in a fixed order.
pub const OPERATIONS: &[Operation] = &[
    Operation {
        capability_ref: "pathway.op.neg@1",
        inputs: &[INT_TYPE],
        outputs: &[INT_TYPE],
        function: |v| Some(vec![int(&v[0])?.wrapping_neg().into()]),
    },
    Operation {
        capability_ref: "pathway.op.add@1",
        inputs: &[INT_TYPE, INT_TYPE],
        outputs: &[INT_TYPE],
        function: |v| Some(vec![int(&v[0])?.wrapping_add(int(&v[1])?).into()]),
    },
    Operation {
        capability_ref: "pathway.op.mul@1",
        inputs: &[INT_TYPE, INT_TYPE],
        outputs: &[INT_TYPE],
        function: |v| Some(vec![int(&v[0])?.wrapping_mul(int(&v[1])?).into()]),
    },
    Operation {
        capability_ref: "pathway.op.lt@1",
        inputs: &[INT_TYPE, INT_TYPE],
        outputs: &[BOOL_TYPE],
        function: |v| Some(vec![(int(&v[0])? < int(&v[1])?).into()]),
    },
    Operation {
        capability_ref: "pathway.op.select@1",
        inputs: &[BOOL_TYPE, INT_TYPE, INT_TYPE],
        outputs: &[INT_TYPE],
        function: |v| {
            let (then, otherwise) = (int(&v[1])?, int(&v[2])?);
            let chosen = if v[0].as_bool()? { then } else { otherwise };
            Some(vec![chosen.into()])
        },
    },
    Operation {
        capability_ref: "pathway.op.minmax@1",
        inputs: &[INT_TYPE, INT_TYPE],
        outputs: &[INT_TYPE, INT_TYPE],
        function: |v| {
            let (a, b) = (int(&v[0])?, int(&v[1])?);
            Some(vec![a.min(b).into(), a.max(b).into()])
        },
    },
];

/// The built-in operation a capability revision names, if any.
pub fn operation(capability_ref: &str) -> Option<&'static Operation> {
    OPERATIONS
        .iter()
        .find(|op| op.capability_ref == capability_ref)
}

/// Whether `value` is a value of the built-in type `type_ref`; `None` when
/// the type is not built in, in which case the compiler cannot tell.
pub fn conforms(type_ref: &str, value: &Value) -> Option<bool> {
    match type_ref {
        INT_TYPE => Some(int(value).is_some()),
        BOOL_TYPE => Some(value.is_boolean()),
        _ => None,
    }
}

fn int(v: &Value) -> Option<i32> {
    v.as_i64().and_then(|n| i32::try_from(n).ok())
}
