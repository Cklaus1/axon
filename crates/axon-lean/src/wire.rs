//! Wire format emitted by the Lean 4 elaborator plugin (`lean/axon_export.lean`).
//!
//! The plugin walks the kernel environment of a compiled Lean module and emits
//! one `LeanDeclWire` per `def`/`theorem` whose body is pure arithmetic over the
//! Tier-1 scalar types (`Nat` -> `I64`, `Int` -> `I64`, `Bool` -> `Bool`,
//! `Float` -> `F64`). Propositional (`Prop`) content is *erased*: theorems are
//! emitted only when the plugin has an explicit `axon_compute` marker, and any
//! declaration carrying `sorry`/banned axioms is flagged `sound: false` so the
//! Rust side can hard-reject it.

use serde::{Deserialize, Serialize};

/// Scalar types the Lean plugin can lower to the Polyglot Tier-1 IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeanTypeWire {
    Unit,
    Bool,
    I64,
    F64,
}

/// Constant values in the wire format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum LeanValueWire {
    Unit,
    Bool(bool),
    I64(i64),
    F64(f64),
    /// Reference to a parameter (resolved at lowering time to `Expr::var`).
    Var(String),
}

/// One SSA-style operation inside a Lean definition body.
///
/// Mirrors `meta_bridge::MetaIrOp` so the lowering logic stays symmetrical,
/// but tags are Lean-native (`nat_add`, `int_mul`, ...) where the semantics
/// differ from generic arithmetic.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum LeanOpWire {
    Const {
        dst: String,
        ty: LeanTypeWire,
        value: Option<LeanValueWire>,
    },
    Add { dst: String, lhs: String, rhs: String },
    Sub { dst: String, lhs: String, rhs: String },
    Mul { dst: String, lhs: String, rhs: String },
    /// Lean `Nat.div` / `/` on naturals: floor division.
    Div { dst: String, lhs: String, rhs: String },
    /// Lean `Nat.mod` / `%` on naturals.
    Mod { dst: String, lhs: String, rhs: String },
    Eq { dst: String, lhs: String, rhs: String },
    Lt { dst: String, lhs: String, rhs: String },
    Le { dst: String, lhs: String, rhs: String },
    Gt { dst: String, lhs: String, rhs: String },
    Ge { dst: String, lhs: String, rhs: String },
    And { dst: String, lhs: String, rhs: String },
    Or { dst: String, lhs: String, rhs: String },
    Not { dst: String, operand: String },
    /// `if c then a else b` elaborated to a select.
    Select { dst: String, cond: String, then_val: String, else_val: String },
    /// Tail call of an already-lowered Lean definition.
    Call { dst: String, callee: String, args: Vec<String> },
    Return { value: Option<String> },
}

/// One parameter of a Lean definition.
#[derive(Debug, Clone, Deserialize)]
pub struct LeanParamWire {
    pub name: String,
    pub ty: LeanTypeWire,
}

/// One kernel declaration exported by the Lean plugin.
#[derive(Debug, Clone, Deserialize)]
pub struct LeanDeclWire {
    /// Kernel name, e.g. `AxonDemo.double`.
    pub name: String,
    /// `def` or `theorem` (theorems are only exported with `axon_compute`).
    pub kind: String,
    pub params: Vec<LeanParamWire>,
    pub ret_ty: LeanTypeWire,
    pub ops: Vec<LeanOpWire>,
    /// False when the declaration depends on `sorry`/banned axioms; the Rust
    /// side must hard-reject such declarations (soundness gate).
    #[serde(default = "default_sound")]
    pub sound: bool,
    /// Banned axioms detected in the declaration's constant graph (empty if clean).
    #[serde(default)]
    pub banned_axioms: Vec<String>,
}

fn default_sound() -> bool {
    true
}

/// Top-level module export: the unit the Rust bridge consumes.
#[derive(Debug, Clone, Deserialize)]
pub struct LeanDeclsWire {
    pub module: String,
    #[serde(default)]
    pub decls: Vec<LeanDeclWire>,
}
