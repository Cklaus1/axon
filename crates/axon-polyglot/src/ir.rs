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
    Axon,
}

impl SourceLang {
    pub fn as_str(&self) -> &'static str {
        match self {
            SourceLang::Python => "python",
            SourceLang::TypeScript => "typescript",
            SourceLang::C => "c",
            SourceLang::Rust => "rust",
            SourceLang::PolyIr => "poly_ir",
            SourceLang::Axon => "axon",
        }
    }
}

/// Capability tier of a function or module across the Axon Meta-Compiler stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityTier {
    /// Raw i64/f64/bool scalars and flat raw pointers (`*i64`, `*f64`, `*u8`).
    Tier0RawKernels,
    /// `f32`/`i32`/`u32` numerics, fat `Slice<T>`/`StrSlice` (`{ptr, len}`), POD `#[repr(C)]` structs, and `&self` trampolines.
    Tier1SlicesStructsF32,
    /// Zero-GC arena-allocated `ArenaVec<T>`, `Option`/`Result` tagged values, and `axon-meta-exec` SemanticModule lowering.
    Tier2ArenaAndStructured,
    /// Hybrid hot-region outlining with host callbacks / deopt guards (future Tier 3A).
    Tier3AHybridOutlining,
    /// Closed-world monomorphized closures, generics, tagged enums, and stackless iterators (Tier 3B).
    Tier3BClosedWorld,
    /// Owned RAII containers (`Vec`/`String`/`Result`) & `&self` crate-level differential superopt (Tier 3C-1).
    Tier3C1RaiiCrate,
    /// Schema-specialized SWAR/SIMD protocol & serialization fast-paths (JSON, SSE, LUT DFA; Tier 3C-2).
    Tier3C2ProtocolFastPath,
    /// General tracing GC / dynamic reflection / eval (explicitly delegated to host runtime; Tier 3C-4).
    Tier3CDynamicHostOnly,
}

impl CapabilityTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            CapabilityTier::Tier0RawKernels => "tier0_raw_kernels",
            CapabilityTier::Tier1SlicesStructsF32 => "tier1_slices_structs_f32",
            CapabilityTier::Tier2ArenaAndStructured => "tier2_arena_and_structured",
            CapabilityTier::Tier3AHybridOutlining => "tier3a_hybrid_outlining",
            CapabilityTier::Tier3BClosedWorld => "tier3b_closed_world",
            CapabilityTier::Tier3C1RaiiCrate => "tier3c1_raii_crate",
            CapabilityTier::Tier3C2ProtocolFastPath => "tier3c2_protocol_fastpath",
            CapabilityTier::Tier3CDynamicHostOnly => "tier3c_dynamic_host_only",
        }
    }
}

/// Strongly typed Axon Polyglot IR value, slice, struct, option/result & arena-vector types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolyType {
    // Tier 0: Raw scalars & flat pointers
    I64,
    F64,
    Bool,
    Void,
    PtrI64,
    PtrF64,
    PtrU8,
    // Tier 1: Compact numerics, fat slices (`{ ptr, i64 }`), UTF-8 `StrSlice`, and POD `#[repr(C)]` structs
    I32,
    U32,
    F32,
    PtrI32,
    PtrF32,
    SliceI64,
    SliceF64,
    SliceF32,
    SliceI32,
    SliceU8,
    StrSlice,
    Struct(u32),
    PtrStruct(u32),
    // Tier 2: Tagged Option/Result & zero-GC bump-arena vectors
    OptionI64,
    OptionF64,
    ResultI64,
    PtrArena,
    ArenaVecI64,
    ArenaVecF64,
    ArenaVecF32,
    ArenaVecU8,
    // Tier 3A: Speculative deopt envelopes & typed host-callback function pointers
    DeoptI64,
    DeoptF64,
    FnPtr,
    // Tier 3B: Closed-world tagged union / algebraic enum (`{ i32 tag, i64 payload }`)
    Enum(u32),
}

impl PolyType {
    pub fn is_ptr(self) -> bool {
        matches!(
            self,
            PolyType::PtrI64
                | PolyType::PtrF64
                | PolyType::PtrU8
                | PolyType::PtrI32
                | PolyType::PtrF32
                | PolyType::PtrStruct(_)
                | PolyType::PtrArena
                | PolyType::FnPtr
        )
    }

    pub fn is_slice(self) -> bool {
        matches!(
            self,
            PolyType::SliceI64
                | PolyType::SliceF64
                | PolyType::SliceF32
                | PolyType::SliceI32
                | PolyType::SliceU8
                | PolyType::StrSlice
        )
    }

    pub fn is_arena_vec(self) -> bool {
        matches!(
            self,
            PolyType::ArenaVecI64
                | PolyType::ArenaVecF64
                | PolyType::ArenaVecF32
                | PolyType::ArenaVecU8
        )
    }

    pub fn is_byte_indexed(self) -> bool {
        matches!(
            self,
            PolyType::PtrU8 | PolyType::SliceU8 | PolyType::StrSlice | PolyType::ArenaVecU8
        )
    }

    pub fn is_numeric(self) -> bool {
        matches!(
            self,
            PolyType::I64 | PolyType::I32 | PolyType::U32 | PolyType::F64 | PolyType::F32
        )
    }

    pub fn is_int(self) -> bool {
        matches!(self, PolyType::I64 | PolyType::I32 | PolyType::U32)
    }

    pub fn is_float(self) -> bool {
        matches!(self, PolyType::F64 | PolyType::F32)
    }

    pub fn tier(self) -> CapabilityTier {
        match self {
            PolyType::I64
            | PolyType::F64
            | PolyType::Bool
            | PolyType::Void
            | PolyType::PtrI64
            | PolyType::PtrF64
            | PolyType::PtrU8 => CapabilityTier::Tier0RawKernels,
            PolyType::I32
            | PolyType::U32
            | PolyType::F32
            | PolyType::PtrI32
            | PolyType::PtrF32
            | PolyType::SliceI64
            | PolyType::SliceF64
            | PolyType::SliceF32
            | PolyType::SliceI32
            | PolyType::SliceU8
            | PolyType::StrSlice
            | PolyType::Struct(_)
            | PolyType::PtrStruct(_) => CapabilityTier::Tier1SlicesStructsF32,
            PolyType::OptionI64
            | PolyType::OptionF64
            | PolyType::ResultI64
            | PolyType::PtrArena
            | PolyType::ArenaVecI64
            | PolyType::ArenaVecF64
            | PolyType::ArenaVecF32
            | PolyType::ArenaVecU8 => CapabilityTier::Tier2ArenaAndStructured,
            PolyType::DeoptI64 | PolyType::DeoptF64 | PolyType::FnPtr => {
                CapabilityTier::Tier3AHybridOutlining
            }
            PolyType::Enum(_) => CapabilityTier::Tier3BClosedWorld,
        }
    }

    /// Element type produced when indexing into a pointer, fat slice, or arena vector.
    pub fn elem_type(self) -> Option<PolyType> {
        match self {
            PolyType::PtrI64 | PolyType::SliceI64 | PolyType::ArenaVecI64 => Some(PolyType::I64),
            PolyType::PtrF64 | PolyType::SliceF64 | PolyType::ArenaVecF64 => Some(PolyType::F64),
            PolyType::PtrF32 | PolyType::SliceF32 | PolyType::ArenaVecF32 => Some(PolyType::F32),
            PolyType::PtrI32 | PolyType::SliceI32 => Some(PolyType::I32),
            // Bytes are widened to I64 for arithmetic in Python/TS expressions,
            // while loads/stores use LLVM `i8`.
            PolyType::PtrU8 | PolyType::SliceU8 | PolyType::StrSlice | PolyType::ArenaVecU8 => {
                Some(PolyType::I64)
            }
            _ => None,
        }
    }

    /// Byte size of an element for arena allocation / memcpy growth.
    pub fn elem_byte_size(self) -> Option<i64> {
        match self {
            PolyType::PtrI64 | PolyType::SliceI64 | PolyType::ArenaVecI64 => Some(8),
            PolyType::PtrF64 | PolyType::SliceF64 | PolyType::ArenaVecF64 => Some(8),
            PolyType::PtrF32 | PolyType::SliceF32 | PolyType::ArenaVecF32 => Some(4),
            PolyType::PtrI32 | PolyType::SliceI32 => Some(4),
            PolyType::PtrU8 | PolyType::SliceU8 | PolyType::StrSlice | PolyType::ArenaVecU8 => {
                Some(1)
            }
            _ => None,
        }
    }

    /// LLVM 21 type representation (opaque pointers).
    pub fn llvm_type(self) -> &'static str {
        match self {
            PolyType::I64 => "i64",
            PolyType::I32 | PolyType::U32 => "i32",
            PolyType::F64 => "double",
            PolyType::F32 => "float",
            PolyType::Bool => "i1",
            PolyType::Void => "void",
            PolyType::PtrI64
            | PolyType::PtrF64
            | PolyType::PtrU8
            | PolyType::PtrI32
            | PolyType::PtrF32
            | PolyType::PtrStruct(_)
            | PolyType::PtrArena
            | PolyType::FnPtr => "ptr",
            PolyType::SliceI64
            | PolyType::SliceF64
            | PolyType::SliceF32
            | PolyType::SliceI32
            | PolyType::SliceU8
            | PolyType::StrSlice => "%axon.slice",
            PolyType::Struct(_) => "ptr", // Struct values use resolved `%struct.<name>` via `llvm_type_in_module`
            PolyType::OptionI64 => "%axon.opt.i64",
            PolyType::OptionF64 => "%axon.opt.f64",
            PolyType::ResultI64 => "%axon.res.i64",
            PolyType::ArenaVecI64
            | PolyType::ArenaVecF64
            | PolyType::ArenaVecF32
            | PolyType::ArenaVecU8 => "%axon.vec",
            PolyType::DeoptI64 => "%axon.deopt.i64",
            PolyType::DeoptF64 => "%axon.deopt.f64",
            PolyType::Enum(_) => "%axon.enum",
        }
    }

    /// Resolve LLVM type name with module struct definitions for `PolyType::Struct(id)`.
    pub fn llvm_type_in_module(self, structs: &[StructDef]) -> String {
        match self {
            PolyType::Struct(id) => structs
                .get(id as usize)
                .map(|s| format!("%struct.{}", s.name))
                .unwrap_or_else(|| format!("%struct.anon_{id}")),
            other => other.llvm_type().to_string(),
        }
    }

    /// LLVM element type for GEP/load/store on pointer, slice, or arena vector types.
    pub fn llvm_pointee_type(self) -> Option<&'static str> {
        match self {
            PolyType::PtrI64 | PolyType::SliceI64 | PolyType::ArenaVecI64 => Some("i64"),
            PolyType::PtrF64 | PolyType::SliceF64 | PolyType::ArenaVecF64 => Some("double"),
            PolyType::PtrF32 | PolyType::SliceF32 | PolyType::ArenaVecF32 => Some("float"),
            PolyType::PtrI32 | PolyType::SliceI32 => Some("i32"),
            PolyType::PtrU8 | PolyType::SliceU8 | PolyType::StrSlice | PolyType::ArenaVecU8 => {
                Some("i8")
            }
            PolyType::PtrArena => Some("%axon.arena"),
            _ => None,
        }
    }
}

/// Field in a Tier-1 POD `#[repr(C)]` struct definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructField {
    pub name: String,
    pub ty: PolyType,
}

/// Tier-1 POD `#[repr(C)]` struct layout shared across Python, TypeScript, C, Rust, and `axon-meta-exec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructDef {
    pub name: String,
    pub fields: Vec<StructField>,
}

/// Variant inside a Tier-3B closed-world algebraic enum (`{ i32 tag, i64 payload }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumVariant {
    pub name: String,
    pub tag: i32,
    #[serde(default)]
    pub payload_ty: Option<PolyType>,
}

/// Tier-3B closed-world tagged union / algebraic enum definition (zero-heap, O(1) LLVM switch).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumDef {
    pub name: String,
    pub variants: Vec<EnumVariant>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    /// A UTF-8 string literal, legal only inside `sys_write_str(fd, <lit>)`.
    StrLit {
        value: String,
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
    // Tier 1: Slice/Str/ArenaVec length, zero-copy sub-slicing, and POD struct field access
    Len {
        expr: Box<Expr>,
    },
    Field {
        base: Box<Expr>,
        field: String,
    },
    SliceMake {
        ptr: Box<Expr>,
        len: Box<Expr>,
        slice_ty: PolyType,
    },
    SliceSub {
        base: Box<Expr>,
        start: Box<Expr>,
        end: Box<Expr>,
    },
    // Tier 2: Option/Result value constructors & guards + Arena-backed vector construction
    OptionSome {
        value: Box<Expr>,
        opt_ty: PolyType,
    },
    OptionNone {
        opt_ty: PolyType,
    },
    ResultOk {
        value: Box<Expr>,
    },
    ResultErr {
        code: Box<Expr>,
    },
    IsSome {
        expr: Box<Expr>,
    },
    UnwrapOr {
        expr: Box<Expr>,
        default: Box<Expr>,
    },
    ArenaVecNew {
        arena: Box<Expr>,
        initial_cap: Box<Expr>,
        vec_ty: PolyType,
    },
    // Tier 3A: Speculative deopt ok-envelope & indirect typed host-callback trampoline
    DeoptOk {
        value: Box<Expr>,
        deopt_ty: PolyType,
    },
    HostCallback {
        fn_ptr: Box<Expr>,
        args: Vec<Expr>,
        ret_ty: PolyType,
    },
    // Tier 3B: Closed-world tagged union / algebraic enum operations
    EnumMake {
        enum_id: u32,
        variant_tag: i32,
        payload: Option<Box<Expr>>,
    },
    EnumTag {
        expr: Box<Expr>,
    },
    EnumPayload {
        expr: Box<Expr>,
        payload_ty: PolyType,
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

/// One match arm inside a Tier-3B `Stmt::MatchEnum` (compiles to O(1) LLVM `switch`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchArm {
    pub tag: i32,
    #[serde(default)]
    pub binding: Option<(String, PolyType)>,
    pub body: Vec<Stmt>,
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
    /// Tier 1: Mutate a field on a POD `#[repr(C)]` struct pointer or local struct value.
    FieldAssign {
        target: String,
        field: String,
        value: Expr,
    },
    /// Tier 2: Push an element onto an `ArenaVec<T>`, growing via bump-arena reallocation if needed.
    VecPush {
        vec: String,
        arena: String,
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
    /// Tier 3A: Speculative guard — if `!cond`, immediately returns `{ deopted: true, value: 0, reason_id }`.
    DeoptGuard {
        cond: Expr,
        reason_id: i32,
    },
    /// Tier 3B: O(1) LLVM `switch` dispatch on a closed-world tagged enum (or integer state ID).
    MatchEnum {
        scrutinee: Expr,
        arms: Vec<MatchArm>,
        #[serde(default)]
        default_body: Vec<Stmt>,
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
    /// `#6` When true, emit as an `nvptx64` `ptx_kernel` entry point for GPU PTX compilation.
    #[serde(default)]
    pub gpu_kernel: bool,
    pub body: Vec<Stmt>,
}

fn default_true() -> bool {
    true
}

/// A polyglot compilation unit containing IR functions, Tier-1 POD structs, Tier-3B enums, and externs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolyModule {
    pub name: String,
    pub functions: Vec<PolyFunction>,
    #[serde(default)]
    pub externs: Vec<ExternDecl>,
    #[serde(default)]
    pub structs: Vec<StructDef>,
    #[serde(default)]
    pub enums: Vec<EnumDef>,
}

impl PolyModule {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            functions: Vec::new(),
            externs: Vec::new(),
            structs: Vec::new(),
            enums: Vec::new(),
        }
    }

    /// Register or fetch a Tier-3B closed-world algebraic enum definition and return its `u32` ID.
    pub fn add_enum(&mut self, def: EnumDef) -> u32 {
        if let Some(idx) = self.enums.iter().position(|e| e.name == def.name) {
            self.enums[idx] = def;
            return idx as u32;
        }
        let id = self.enums.len() as u32;
        self.enums.push(def);
        id
    }

    pub fn find_enum_id(&self, name: &str) -> Option<u32> {
        self.enums
            .iter()
            .position(|e| e.name == name)
            .map(|i| i as u32)
    }

    /// Register or fetch a POD `#[repr(C)]` struct definition and return its stable `u32` ID.
    pub fn add_struct(&mut self, def: StructDef) -> u32 {
        if let Some(idx) = self.structs.iter().position(|s| s.name == def.name) {
            self.structs[idx] = def;
            return idx as u32;
        }
        let id = self.structs.len() as u32;
        self.structs.push(def);
        id
    }

    pub fn find_struct_id(&self, name: &str) -> Option<u32> {
        self.structs
            .iter()
            .position(|s| s.name == name)
            .map(|i| i as u32)
    }

    /// Classify the highest capability tier used by any type/struct/expression in this module.
    pub fn classify_tier(&self) -> CapabilityTier {
        let mut tier = CapabilityTier::Tier0RawKernels;
        if !self.structs.is_empty() {
            tier = tier.max(CapabilityTier::Tier1SlicesStructsF32);
        }
        if !self.enums.is_empty() {
            tier = tier.max(CapabilityTier::Tier3BClosedWorld);
        }
        for ext in &self.externs {
            tier = tier.max(ext.ret_type.tier());
            for p in &ext.params {
                tier = tier.max(p.ty.tier());
            }
        }
        for f in &self.functions {
            tier = tier.max(f.ret_type.tier());
            for p in &f.params {
                tier = tier.max(p.ty.tier());
            }
            tier = tier.max(classify_stmts_tier(&f.body));
        }
        tier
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

    /// Merge another `PolyModule` into `self`, remapping struct IDs and resolving cross-module externs.
    pub fn merge(&mut self, other: PolyModule) {
        let mut struct_remap: HashMap<u32, u32> = HashMap::new();
        for (old_idx, sdef) in other.structs.into_iter().enumerate() {
            let new_id = self.add_struct(sdef);
            struct_remap.insert(old_idx as u32, new_id);
        }
        for edef in other.enums {
            self.add_enum(edef);
        }
        for mut f in other.functions {
            if !struct_remap.is_empty() {
                remap_function_structs(&mut f, &struct_remap);
            }
            if let Some(slot) = self.functions.iter_mut().find(|x| x.name == f.name) {
                *slot = f;
            } else {
                self.functions.push(f);
            }
        }
        for mut e in other.externs {
            if !struct_remap.is_empty() {
                remap_type_structs(&mut e.ret_type, &struct_remap);
                for p in &mut e.params {
                    remap_type_structs(&mut p.ty, &struct_remap);
                }
            }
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

fn classify_stmts_tier(stmts: &[Stmt]) -> CapabilityTier {
    let mut tier = CapabilityTier::Tier0RawKernels;
    for s in stmts {
        match s {
            Stmt::VarDecl { ty, init, .. } => {
                if let Some(t) = ty {
                    tier = tier.max(t.tier());
                }
                tier = tier.max(classify_expr_tier(init));
            }
            Stmt::Assign { value, .. } => tier = tier.max(classify_expr_tier(value)),
            Stmt::IndexAssign { index, value, .. } => {
                tier = tier.max(classify_expr_tier(index)).max(classify_expr_tier(value));
            }
            Stmt::FieldAssign { value, .. } => {
                tier = tier
                    .max(CapabilityTier::Tier1SlicesStructsF32)
                    .max(classify_expr_tier(value));
            }
            Stmt::VecPush { value, .. } => {
                tier = tier
                    .max(CapabilityTier::Tier2ArenaAndStructured)
                    .max(classify_expr_tier(value));
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                tier = tier
                    .max(classify_expr_tier(cond))
                    .max(classify_stmts_tier(then_body))
                    .max(classify_stmts_tier(else_body));
            }
            Stmt::While { cond, body } => {
                tier = tier
                    .max(classify_expr_tier(cond))
                    .max(classify_stmts_tier(body));
            }
            Stmt::ForRange {
                start,
                end,
                step,
                body,
                ..
            } => {
                tier = tier
                    .max(classify_expr_tier(start))
                    .max(classify_expr_tier(end))
                    .max(classify_stmts_tier(body));
                if let Some(st) = step {
                    tier = tier.max(classify_expr_tier(st));
                }
            }
            Stmt::Return { value } => {
                if let Some(v) = value {
                    tier = tier.max(classify_expr_tier(v));
                }
            }
            Stmt::ExprStmt { expr } => tier = tier.max(classify_expr_tier(expr)),
            Stmt::DeoptGuard { cond, .. } => {
                tier = tier
                    .max(CapabilityTier::Tier3AHybridOutlining)
                    .max(classify_expr_tier(cond));
            }
            Stmt::MatchEnum {
                scrutinee,
                arms,
                default_body,
            } => {
                tier = tier
                    .max(CapabilityTier::Tier3BClosedWorld)
                    .max(classify_expr_tier(scrutinee))
                    .max(classify_stmts_tier(default_body));
                for arm in arms {
                    tier = tier.max(classify_stmts_tier(&arm.body));
                }
            }
            Stmt::Break | Stmt::Continue => {}
        }
    }
    tier
}

fn classify_expr_tier(expr: &Expr) -> CapabilityTier {
    match expr {
        Expr::StrLit { .. }
        | Expr::IntLit { .. }
        | Expr::FloatLit { .. }
        | Expr::BoolLit { .. }
        | Expr::Var { .. } => CapabilityTier::Tier0RawKernels,
        Expr::BinOp { lhs, rhs, .. } => classify_expr_tier(lhs).max(classify_expr_tier(rhs)),
        Expr::UnaryOp { expr, .. } => classify_expr_tier(expr),
        Expr::Call { args, .. } => args
            .iter()
            .fold(CapabilityTier::Tier0RawKernels, |acc, a| {
                acc.max(classify_expr_tier(a))
            }),
        Expr::Index { base, index } => classify_expr_tier(base).max(classify_expr_tier(index)),
        Expr::Cast { expr, target } => classify_expr_tier(expr).max(target.tier()),
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => classify_expr_tier(cond)
            .max(classify_expr_tier(then_expr))
            .max(classify_expr_tier(else_expr)),
        Expr::Len { expr } => CapabilityTier::Tier1SlicesStructsF32.max(classify_expr_tier(expr)),
        Expr::Field { base, .. } => {
            CapabilityTier::Tier1SlicesStructsF32.max(classify_expr_tier(base))
        }
        Expr::SliceMake {
            ptr,
            len,
            slice_ty,
        } => CapabilityTier::Tier1SlicesStructsF32
            .max(slice_ty.tier())
            .max(classify_expr_tier(ptr))
            .max(classify_expr_tier(len)),
        Expr::SliceSub { base, start, end } => CapabilityTier::Tier1SlicesStructsF32
            .max(classify_expr_tier(base))
            .max(classify_expr_tier(start))
            .max(classify_expr_tier(end)),
        Expr::OptionSome { value, opt_ty } => CapabilityTier::Tier2ArenaAndStructured
            .max(opt_ty.tier())
            .max(classify_expr_tier(value)),
        Expr::OptionNone { opt_ty } => CapabilityTier::Tier2ArenaAndStructured.max(opt_ty.tier()),
        Expr::ResultOk { value } => {
            CapabilityTier::Tier2ArenaAndStructured.max(classify_expr_tier(value))
        }
        Expr::ResultErr { code } => {
            CapabilityTier::Tier2ArenaAndStructured.max(classify_expr_tier(code))
        }
        Expr::IsSome { expr } => {
            CapabilityTier::Tier2ArenaAndStructured.max(classify_expr_tier(expr))
        }
        Expr::UnwrapOr { expr, default } => CapabilityTier::Tier2ArenaAndStructured
            .max(classify_expr_tier(expr))
            .max(classify_expr_tier(default)),
        Expr::ArenaVecNew {
            arena,
            initial_cap,
            vec_ty,
        } => CapabilityTier::Tier2ArenaAndStructured
            .max(vec_ty.tier())
            .max(classify_expr_tier(arena))
            .max(classify_expr_tier(initial_cap)),
        Expr::DeoptOk { value, deopt_ty } => CapabilityTier::Tier3AHybridOutlining
            .max(deopt_ty.tier())
            .max(classify_expr_tier(value)),
        Expr::HostCallback {
            fn_ptr,
            args,
            ret_ty,
        } => {
            let mut t = CapabilityTier::Tier3AHybridOutlining
                .max(ret_ty.tier())
                .max(classify_expr_tier(fn_ptr));
            for a in args {
                t = t.max(classify_expr_tier(a));
            }
            t
        }
        Expr::EnumMake { payload, .. } => {
            let mut t = CapabilityTier::Tier3BClosedWorld;
            if let Some(p) = payload {
                t = t.max(classify_expr_tier(p));
            }
            t
        }
        Expr::EnumTag { expr } => {
            CapabilityTier::Tier3BClosedWorld.max(classify_expr_tier(expr))
        }
        Expr::EnumPayload { expr, payload_ty } => CapabilityTier::Tier3BClosedWorld
            .max(payload_ty.tier())
            .max(classify_expr_tier(expr)),
    }
}

fn remap_type_structs(ty: &mut PolyType, remap: &HashMap<u32, u32>) {
    match ty {
        PolyType::Struct(id) | PolyType::PtrStruct(id) => {
            if let Some(&new_id) = remap.get(id) {
                *id = new_id;
            }
        }
        _ => {}
    }
}

fn remap_function_structs(f: &mut PolyFunction, remap: &HashMap<u32, u32>) {
    remap_type_structs(&mut f.ret_type, remap);
    for p in &mut f.params {
        remap_type_structs(&mut p.ty, remap);
    }
    remap_stmts_structs(&mut f.body, remap);
}

fn remap_stmts_structs(stmts: &mut [Stmt], remap: &HashMap<u32, u32>) {
    for s in stmts {
        match s {
            Stmt::VarDecl { ty, init, .. } => {
                if let Some(t) = ty {
                    remap_type_structs(t, remap);
                }
                remap_expr_structs(init, remap);
            }
            Stmt::Assign { value, .. }
            | Stmt::FieldAssign { value, .. }
            | Stmt::VecPush { value, .. } => remap_expr_structs(value, remap),
            Stmt::IndexAssign { index, value, .. } => {
                remap_expr_structs(index, remap);
                remap_expr_structs(value, remap);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                remap_expr_structs(cond, remap);
                remap_stmts_structs(then_body, remap);
                remap_stmts_structs(else_body, remap);
            }
            Stmt::While { cond, body } => {
                remap_expr_structs(cond, remap);
                remap_stmts_structs(body, remap);
            }
            Stmt::ForRange {
                start,
                end,
                step,
                body,
                ..
            } => {
                remap_expr_structs(start, remap);
                remap_expr_structs(end, remap);
                if let Some(st) = step {
                    remap_expr_structs(st, remap);
                }
                remap_stmts_structs(body, remap);
            }
            Stmt::Return { value } => {
                if let Some(v) = value {
                    remap_expr_structs(v, remap);
                }
            }
            Stmt::ExprStmt { expr } => remap_expr_structs(expr, remap),
            Stmt::DeoptGuard { cond, .. } => remap_expr_structs(cond, remap),
            Stmt::MatchEnum {
                scrutinee,
                arms,
                default_body,
            } => {
                remap_expr_structs(scrutinee, remap);
                for arm in arms {
                    if let Some((_, ty)) = &mut arm.binding {
                        remap_type_structs(ty, remap);
                    }
                    remap_stmts_structs(&mut arm.body, remap);
                }
                remap_stmts_structs(default_body, remap);
            }
            Stmt::Break | Stmt::Continue => {}
        }
    }
}

fn remap_expr_structs(expr: &mut Expr, remap: &HashMap<u32, u32>) {
    match expr {
        Expr::StrLit { .. }
        | Expr::IntLit { .. }
        | Expr::FloatLit { .. }
        | Expr::BoolLit { .. }
        | Expr::Var { .. }
        | Expr::OptionNone { .. } => {}
        Expr::BinOp { lhs, rhs, .. } => {
            remap_expr_structs(lhs, remap);
            remap_expr_structs(rhs, remap);
        }
        Expr::UnaryOp { expr, .. }
        | Expr::Len { expr }
        | Expr::Field { base: expr, .. }
        | Expr::OptionSome { value: expr, .. }
        | Expr::ResultOk { value: expr }
        | Expr::ResultErr { code: expr }
        | Expr::IsSome { expr } => remap_expr_structs(expr, remap),
        Expr::Call { args, .. } => {
            for a in args {
                remap_expr_structs(a, remap);
            }
        }
        Expr::Index { base, index } => {
            remap_expr_structs(base, remap);
            remap_expr_structs(index, remap);
        }
        Expr::Cast { expr, target } => {
            remap_expr_structs(expr, remap);
            remap_type_structs(target, remap);
        }
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            remap_expr_structs(cond, remap);
            remap_expr_structs(then_expr, remap);
            remap_expr_structs(else_expr, remap);
        }
        Expr::SliceMake { ptr, len, .. } => {
            remap_expr_structs(ptr, remap);
            remap_expr_structs(len, remap);
        }
        Expr::SliceSub { base, start, end } => {
            remap_expr_structs(base, remap);
            remap_expr_structs(start, remap);
            remap_expr_structs(end, remap);
        }
        Expr::UnwrapOr { expr, default } => {
            remap_expr_structs(expr, remap);
            remap_expr_structs(default, remap);
        }
        Expr::ArenaVecNew {
            arena, initial_cap, ..
        } => {
            remap_expr_structs(arena, remap);
            remap_expr_structs(initial_cap, remap);
        }
        Expr::DeoptOk { value, .. } => remap_expr_structs(value, remap),
        Expr::HostCallback {
            fn_ptr,
            args,
            ret_ty,
        } => {
            remap_expr_structs(fn_ptr, remap);
            for a in args {
                remap_expr_structs(a, remap);
            }
            remap_type_structs(ret_ty, remap);
        }
        Expr::EnumMake { payload, .. } => {
            if let Some(p) = payload {
                remap_expr_structs(p, remap);
            }
        }
        Expr::EnumTag { expr } => remap_expr_structs(expr, remap),
        Expr::EnumPayload { expr, payload_ty } => {
            remap_expr_structs(expr, remap);
            remap_type_structs(payload_ty, remap);
        }
    }
}
