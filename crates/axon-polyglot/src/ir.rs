use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::error::Result;

/// Source language of a polyglot function or external symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLang {
    Python,
    TypeScript,
    C,
    Rust,
    PolyIr,
}

impl SourceLang {
    pub fn as_str(&self) -> &'static str {
        match self {
            SourceLang::Python => "python",
            SourceLang::TypeScript => "typescript",
            SourceLang::C => "c",
            SourceLang::Rust => "rust",
            SourceLang::PolyIr => "poly_ir",
        }
    }
}

/// Strongly typed Axon Polyglot IR value & pointer types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolyType {
    I64,
    F64,
    Bool,
    Void,
    PtrI64,
    PtrF64,
    PtrU8,
}

impl PolyType {
    pub fn is_ptr(self) -> bool {
        matches!(self, PolyType::PtrI64 | PolyType::PtrF64 | PolyType::PtrU8)
    }

    pub fn is_numeric(self) -> bool {
        matches!(self, PolyType::I64 | PolyType::F64)
    }

    /// Element type produced when indexing into a pointer type.
    pub fn elem_type(self) -> Option<PolyType> {
        match self {
            PolyType::PtrI64 => Some(PolyType::I64),
            PolyType::PtrF64 => Some(PolyType::F64),
            // Bytes are widened to I64 for arithmetic in Python/TS expressions,
            // while loads/stores use LLVM `i8`.
            PolyType::PtrU8 => Some(PolyType::I64),
            _ => None,
        }
    }

    /// LLVM 21 type representation (opaque pointers).
    pub fn llvm_type(self) -> &'static str {
        match self {
            PolyType::I64 => "i64",
            PolyType::F64 => "double",
            PolyType::Bool => "i1",
            PolyType::Void => "void",
            PolyType::PtrI64 | PolyType::PtrF64 | PolyType::PtrU8 => "ptr",
        }
    }

    /// LLVM element type for GEP/load/store on pointer types.
    pub fn llvm_pointee_type(self) -> Option<&'static str> {
        match self {
            PolyType::PtrI64 => Some("i64"),
            PolyType::PtrF64 => Some("double"),
            PolyType::PtrU8 => Some("i8"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    /// Floating-point or C/TS division.
    Div,
    /// Floor integer division (Python `//`).
    FloorDiv,
    /// Remainder (C/TS `%`).
    Mod,
    /// Python floor modulo (`%` with Python sign semantics).
    PyMod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    /// Arithmetic right shift (`>>`).
    Shr,
    /// Logical (unsigned) right shift (`>>>`).
    UShr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinOp {
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        )
    }

    pub fn is_logical(self) -> bool {
        matches!(self, BinOp::And | BinOp::Or)
    }

    pub fn is_bitwise(self) -> bool {
        matches!(
            self,
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Expr {
    IntLit {
        value: i64,
    },
    FloatLit {
        value: f64,
    },
    BoolLit {
        value: bool,
    },
    Var {
        name: String,
    },
    BinOp {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    UnaryOp {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Cast {
        expr: Box<Expr>,
        target: PolyType,
    },
    Select {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
}

impl Expr {
    pub fn int(v: i64) -> Self {
        Expr::IntLit { value: v }
    }

    pub fn float(v: f64) -> Self {
        Expr::FloatLit { value: v }
    }

    pub fn bool(v: bool) -> Self {
        Expr::BoolLit { value: v }
    }

    pub fn var(name: impl Into<String>) -> Self {
        Expr::Var { name: name.into() }
    }

    pub fn bin(op: BinOp, lhs: Expr, rhs: Expr) -> Self {
        Expr::BinOp {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn unary(op: UnaryOp, expr: Expr) -> Self {
        Expr::UnaryOp {
            op,
            expr: Box::new(expr),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Stmt {
    VarDecl {
        name: String,
        ty: Option<PolyType>,
        init: Expr,
    },
    Assign {
        name: String,
        value: Expr,
    },
    IndexAssign {
        array: String,
        index: Expr,
        value: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    ForRange {
        var: String,
        start: Expr,
        end: Expr,
        step: Option<Expr>,
        body: Vec<Stmt>,
    },
    Return {
        value: Option<Expr>,
    },
    ExprStmt {
        expr: Expr,
    },
    Break,
    Continue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub ty: PolyType,
    #[serde(default)]
    pub noalias: bool,
}

impl Param {
    pub fn new(name: impl Into<String>, ty: PolyType) -> Self {
        Self {
            name: name.into(),
            ty,
            noalias: ty.is_ptr(),
        }
    }
}

/// External cross-language function declaration (C, Rust, or another PolyModule).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternDecl {
    pub name: String,
    pub source_lang: SourceLang,
    pub params: Vec<Param>,
    pub ret_type: PolyType,
    #[serde(default)]
    pub pure: bool,
}

/// A typed function in Axon Polyglot IR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolyFunction {
    pub name: String,
    pub source_lang: SourceLang,
    pub params: Vec<Param>,
    pub ret_type: PolyType,
    /// When true, all pointer parameters receive LLVM `noalias` attributes.
    #[serde(default = "default_true")]
    pub noalias: bool,
    /// When true, function has no observable side effects (LLVM `memory(none)` if no ptr args).
    #[serde(default)]
    pub pure: bool,
    /// Optional fast-math flag for floating-point kernels.
    #[serde(default)]
    pub fast_math: bool,
    pub body: Vec<Stmt>,
}

fn default_true() -> bool {
    true
}

/// A polyglot compilation unit containing IR functions and external cross-language declarations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolyModule {
    pub name: String,
    pub functions: Vec<PolyFunction>,
    #[serde(default)]
    pub externs: Vec<ExternDecl>,
}

impl PolyModule {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            functions: Vec::new(),
            externs: Vec::new(),
        }
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    pub fn get_function(&self, name: &str) -> Option<&PolyFunction> {
        self.functions.iter().find(|f| f.name == name)
    }

    pub fn get_function_mut(&mut self, name: &str) -> Option<&mut PolyFunction> {
        self.functions.iter_mut().find(|f| f.name == name)
    }

    /// Replace an existing function by name (useful for `axon-superopt` / `axon-meta-exec`),
    /// returning true if a function was replaced.
    pub fn replace_function(&mut self, func: PolyFunction) -> bool {
        if let Some(slot) = self.functions.iter_mut().find(|f| f.name == func.name) {
            *slot = func;
            true
        } else {
            false
        }
    }

    /// Add an extern declaration unless a definition or extern with the same name already exists.
    pub fn add_extern(&mut self, ext: ExternDecl) {
        if self.functions.iter().any(|f| f.name == ext.name) {
            return;
        }
        if let Some(existing) = self.externs.iter_mut().find(|e| e.name == ext.name) {
            // Prefer declarations from concrete languages (C/Rust) over inferred stubs.
            if existing.source_lang == SourceLang::PolyIr {
                *existing = ext;
            }
            return;
        }
        self.externs.push(ext);
    }

    /// Merge another `PolyModule` into `self`, resolving any cross-module externs that are now defined locally.
    pub fn merge(&mut self, other: PolyModule) {
        for f in other.functions {
            if let Some(slot) = self.functions.iter_mut().find(|x| x.name == f.name) {
                *slot = f;
            } else {
                self.functions.push(f);
            }
        }
        for e in other.externs {
            self.add_extern(e);
        }
        self.prune_defined_externs();
    }

    /// Remove any extern declarations that now have local definitions in `self.functions`.
    pub fn prune_defined_externs(&mut self) {
        let defined: HashSet<String> = self.functions.iter().map(|f| f.name.clone()).collect();
        self.externs.retain(|e| !defined.contains(&e.name));
    }

    /// Map of all known function signatures (both locally defined and externs).
    pub fn signature_map(&self) -> HashMap<String, (Vec<PolyType>, PolyType)> {
        let mut map = HashMap::new();
        for e in &self.externs {
            map.insert(
                e.name.clone(),
                (e.params.iter().map(|p| p.ty).collect(), e.ret_type),
            );
        }
        for f in &self.functions {
            map.insert(
                f.name.clone(),
                (f.params.iter().map(|p| p.ty).collect(), f.ret_type),
            );
        }
        map
    }
}
