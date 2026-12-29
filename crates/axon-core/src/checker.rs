//! Type checker for Axon — Phase 1 (12 rules).
//!
//! This module runs after type inference has resolved the type of every
//! expression.  It collects *all* errors rather than stopping at the first
//! one.
//!
//! ## Rules implemented
//! R01 E0301 – Option<T> used without unwrapping
//! R02 E0302 – Result<T,E> return value ignored
//! R03 E0303 – `?` operator inside a non-Result function
//! R04 E0304 – non-exhaustive match on Option / Result
//! R05 E0305 – wrong argument count
//! R06 E0306 – wrong argument type
//! R07 E0307 – return type mismatch
//! R08 E0308 – unknown type annotation
//! R11 E0309 – field access on non-struct / missing field
//! R12        – Deferred types are transparent (no error)

use std::collections::{HashMap, HashSet};

use crate::ast::{AxonType, Expr, FmtPart, FnDef, Item, MatchArm, Pattern, Program, Stmt};
use crate::error::{
    levenshtein, E1103, E1206, E1207, E1208, E1209, E1210, E1211, E1500, E1503, E1504, E1505,
    E1704, E1810, E2300, E2302,
};
use crate::fxhash::FxHashMap;
use crate::types::Type;

#[path = "checker_path.rs"]
mod node_path;
use node_path::PathRef;

// ── Error codes ───────────────────────────────────────────────────────────────

/// Type mismatch (shared with inference pass).
pub const E0102: &str = "E0102";
pub const E0301: &str = "E0301";
pub const E0302: &str = "E0302";
pub const E0303: &str = "E0303";
pub const E0304: &str = "E0304";
pub const E0305: &str = "E0305";
pub const E0306: &str = "E0306";
pub const E0307: &str = "E0307";
pub const E0308: &str = "E0308";
pub const E0309: &str = "E0309";
pub const E0401: &str = "E0401"; // struct has no field (Phase 3 canonical code)
pub const E0402: &str = "E0402"; // indexing a non-indexable (non-array) type
pub const E0403: &str = "E0403"; // calling a data field as a method (`p.x()`)
pub const E0404: &str = "E0404"; // enum-variant literal names a nonexistent variant
pub const E0405: &str = "E0405"; // a pattern's type can't match the match subject
pub const E0406: &str = "E0406"; // a field is set more than once in a struct literal
pub const E0407: &str = "E0407"; // integer division/remainder by a literal zero

// Trait validation error codes (Phase 3+)
pub const E0501: &str = "E0501"; // impl block names a trait that does not exist
pub const E0502: &str = "E0502"; // impl block is missing required trait methods
pub const E0503: &str = "E0503"; // impl method signature differs from trait declaration
pub const E0504: &str = "E0504"; // trait bound not satisfied: type does not implement trait
pub const E0505: &str = "E0505"; // impl for a type the runtime represents as another

// ── Severity ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

/// Is strict mode on? (`AXON_STRICT=1`)
///
/// Strict mode promotes advisory diagnostics that describe a real hazard — today
/// just E0302, an unused `Result` — from warnings to errors. The DEFAULT is
/// permissive because most dropped results are harmless and refusing to compile
/// for the common case taxes every author.
///
/// Read from the environment rather than threaded through the checker so CI can
/// turn it on globally for a whole build without every call site learning a new
/// parameter. `axon deploy` sets it itself: a deploy is the consequential path, so
/// the safe default there is the opposite of the safe default while authoring.
pub fn strict_mode() -> bool {
    std::env::var("AXON_STRICT")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

// ── CheckError ────────────────────────────────────────────────────────────────

/// A diagnostic produced by the type checker.
/// This mirrors the `AxonError` struct described in `error.rs` (which is a
/// stub while the two modules are developed in parallel).
#[derive(Debug, Clone)]
pub struct CheckError {
    pub code: &'static str,
    pub message: String,
    pub node_id: String,
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub expected: Option<String>,
    pub found: Option<String>,
    pub fix: Option<String>,
    pub severity: Severity,
    pub span: crate::span::Span,
}

impl CheckError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            node_id: String::new(),
            file: String::new(),
            line: 0,
            col: 0,
            expected: Option::None,
            found: Option::None,
            fix: Option::None,
            severity: Severity::Error,
            span: crate::span::Span::dummy(),
        }
    }

    pub fn warning(code: &'static str, message: impl Into<String>) -> Self {
        let mut e = Self::new(code, message);
        e.severity = Severity::Warning;
        e
    }

    pub fn info(code: &'static str, message: impl Into<String>) -> Self {
        let mut e = Self::new(code, message);
        e.severity = Severity::Info;
        e
    }

    pub fn at(mut self, file: impl Into<String>, line: u32, col: u32) -> Self {
        self.file = file.into();
        self.line = line;
        self.col = col;
        self
    }

    pub fn with_span(mut self, span: crate::span::Span) -> Self {
        self.span = span;
        self
    }

    pub fn node(mut self, id: impl Into<String>) -> Self {
        self.node_id = id.into();
        self
    }

    pub fn expected(mut self, e: impl Into<String>) -> Self {
        self.expected = Option::Some(e.into());
        self
    }

    pub fn found(mut self, f: impl Into<String>) -> Self {
        self.found = Option::Some(f.into());
        self
    }

    pub fn fix(mut self, f: impl Into<String>) -> Self {
        self.fix = Option::Some(f.into());
        self
    }
}

// ── Integer widening (implicit coercion at call sites) ────────────────────────

/// The type a local is bound to in the checker's scope (AX-63). On wasm32 a
/// type nested past [`crate::infer::MAX_TYPE_DEPTH`] is not stored: the binding
/// takes `Unknown`, which every structural check skips. Inference refuses that
/// binding with E0301 first (both `lib.rs` and the CLI run it before the
/// checker), so the program is rejected; this keeps the checker from cloning,
/// comparing and dropping a type deeper than the wasm32 stack can hold on its
/// way to the rest of the report.
fn bound_type(ty: Type) -> Type {
    match crate::infer::MAX_TYPE_DEPTH {
        Some(limit) if ty.nests_deeper_than(limit) => Type::Unknown,
        _ => ty,
    }
}

/// Returns true if `from` can be implicitly widened to `to` at a call site.
/// Only signed-integer widening is allowed (i8→i16→i32→i64); no float or
/// cross-kind widening.  This makes `to_str(abs_i32(-5))` valid at the
/// language level, matching what codegen already emits via sext.
/// Returns true if `ty` recursively contains an unresolved type parameter or Unknown.
/// Used to suppress false-positive E0306 for generic callers (e.g. `is_none(None)`).
fn type_contains_unresolved(ty: &Type) -> bool {
    match ty {
        Type::TypeParam(_) | Type::Unknown | Type::Var(_) | Type::Deferred(_) => true,
        // Uncertain<T> and Temporal<T> are AI-typed — suppress false-positive E0306.
        Type::Uncertain(_) | Type::Temporal(_) => true,
        Type::Option(inner) | Type::Slice(inner) | Type::Chan(inner) => {
            type_contains_unresolved(inner)
        }
        Type::Result(ok, err) => type_contains_unresolved(ok) || type_contains_unresolved(err),
        Type::Tuple(elems) => elems.iter().any(type_contains_unresolved),
        // A lambda's `fn(..) -> ..` type has an `Unknown` return, and an
        // `Unknown` param when unannotated (O-SF-01).
        Type::Fn(params, ret) => {
            params.iter().any(type_contains_unresolved) || type_contains_unresolved(ret)
        }
        _ => false,
    }
}

/// True when a builtin signature's `Type::Deferred(name)` is a *type parameter*
/// slot (`T`, `U`, `V`, `K`, `E`, and CS2-3a's numeric `Num`) rather than an
/// opaque deferred type (`Dict`, `Uncertain<…>`).
///
/// `parse_type_str` (infer.rs) has no type-variable arm, so every one of these
/// lands as `Deferred`; the name is the only thing that tells them apart.
///
/// Shared with `infer.rs`, which uses it to promote those slots to `TypeParam`
/// so each call site instantiates fresh unification vars. The two passes MUST
/// agree on which slots are generic — a private copy in each would let them
/// drift, and inference would then solve a slot the checker still treats as a
/// wildcard (or the reverse).
pub(crate) fn is_builtin_type_param_name(n: &str) -> bool {
    n == "Num"
        || (!DEFERRED_PREFIXES.iter().any(|p| n.starts_with(p))
            && !n.is_empty()
            && n.len() <= 2
            && n.starts_with(|c: char| c.is_ascii_uppercase())
            && n.chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
}

/// Structurally match a builtin's declared parameter type against a concrete
/// argument type, recording every `T ↦ concrete` binding it implies.
///
/// Used to keep a *generic* builtin from degrading into an *untyped* one: a
/// signature that names `T` twice (`arr_push([T], T)`, `arr_contains`,
/// `arr_concat`) means the two slots must agree. Unresolved argument types
/// (empty-array literals, inference variables) bind nothing — silence, not a
/// guess.
fn collect_builtin_type_param_bindings(param: &Type, arg: &Type, out: &mut Vec<(String, Type)>) {
    match (param, arg) {
        // `TypeParam` and `Deferred` are the same slot seen at two stages:
        // infer promotes a builtin's type-variable slots to `TypeParam` when it
        // registers the signature, and this pass reads those same signatures.
        // Matching only `Deferred` would silently stop binding `T` and let a
        // mixed `arr_push` through.
        (Type::TypeParam(n), a) | (Type::Deferred(n), a) if is_builtin_type_param_name(n) => {
            if !type_contains_unresolved(a) {
                out.push((n.clone(), a.clone()));
            }
        }
        (Type::Slice(p), Type::Slice(a))
        | (Type::Option(p), Type::Option(a))
        | (Type::Chan(p), Type::Chan(a)) => collect_builtin_type_param_bindings(p, a, out),
        (Type::Result(po, pe), Type::Result(ao, ae)) => {
            collect_builtin_type_param_bindings(po, ao, out);
            collect_builtin_type_param_bindings(pe, ae, out);
        }
        (Type::Tuple(ps), Type::Tuple(as_)) if ps.len() == as_.len() => {
            for (p, a) in ps.iter().zip(as_.iter()) {
                collect_builtin_type_param_bindings(p, a, out);
            }
        }
        _ => {}
    }
}

fn is_integer_widening(from: &Type, to: &Type) -> bool {
    let rank = |t: &Type| match t {
        Type::I8 => Some(0u8),
        Type::I16 => Some(1),
        Type::I32 => Some(2),
        Type::I64 => Some(3),
        _ => None,
    };
    matches!((rank(from), rank(to)), (Some(f), Some(t)) if f < t)
}

/// True when `t` is any fixed-width integer type (signed or unsigned). (R19)
fn is_int_width(t: &Type) -> bool {
    matches!(
        t,
        Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::U8 | Type::U16 | Type::U32 | Type::U64
    )
}

/// Fix text for a type name borrowed from another language, or `None`.
///
/// Closed table, for the same reason `parse_help` and `foreign_keyword_help`
/// are closed: a compiler hint must be deterministic and offline. Every target
/// named here is in `PRIMITIVE_NAMES` or is real Axon syntax — a hint that
/// names a type this build does not have would send the reader somewhere
/// worse than where they started.
fn foreign_type_help(name: &str) -> Option<String> {
    // `Dict` and `None` are deliberately absent: both are already VALID here
    // (`Dict` via DEFERRED_PREFIXES, `None` as the `Option` variant), so a row
    // for either would be unreachable — and an unreachable row reads as
    // coverage it is not.
    let (lang, fix) = match name {
        "int" | "integer" | "long" | "Int" | "Integer" => ("Python/Java/Go", "`i64`"),
        "float" | "double" | "Float" | "Double" => ("Python/Java", "`f64`"),
        "string" | "Str" | "&str" => ("Python/Rust", "`str`"),
        "boolean" | "Bool" | "Boolean" => ("Java/Python", "`bool`"),
        // Axon has no character type; a one-character string is the idiom, and
        // `str_slice(s, i, i + 1)` is how you get one.
        "char" | "Char" | "byte" => (
            "Rust/Java",
            "`str` — Axon has no character type; use a one-character string",
        ),
        "void" | "NoneType" | "null" => (
            "C/Python",
            "`()` for no value, or `Option<T>` for a value that may be absent",
        ),
        "list" | "List" | "Vec" | "Array" | "array" => {
            ("Python/Rust", "`[T]` — an Axon slice, e.g. `[i64]`")
        }
        "dict" | "map" | "Map" | "HashMap" => ("Python/Rust", "`Dict`"),
        "usize" | "isize" | "size_t" => ("Rust/C", "`i64` — Axon indexes and lengths are `i64`"),
        _ => return None,
    };
    Some(format!(
        "`{name}` is a {lang} type name — Axon writes {fix}"
    ))
}

/// CS2-5: inference's `Type::App("B", args)` (a generic struct applied to
/// arguments) reaches the checker as the `Deferred("B")` it resolved to before
/// `App` existed; the argument check is inference's (E0102). CS2-3b likewise:
/// a typed `Type::Dict(V)` reaches the checker as the opaque `Deferred("Dict")`
/// handle, and the value-type check is inference's.
fn erase_app(ty: Type) -> Type {
    let rec = |t: Box<Type>| Box::new(erase_app(*t));
    match ty {
        Type::App(n, _) => Type::Deferred(n),
        Type::Dict(_) => Type::Deferred("Dict".to_string()),
        Type::Option(i) => Type::Option(rec(i)),
        Type::Result(o, e) => Type::Result(rec(o), rec(e)),
        Type::Slice(i) => Type::Slice(rec(i)),
        Type::Chan(i) => Type::Chan(rec(i)),
        Type::Uncertain(i) => Type::Uncertain(rec(i)),
        Type::Temporal(i) => Type::Temporal(rec(i)),
        Type::RawPtr(i) => Type::RawPtr(rec(i)),
        Type::Tuple(ts) => Type::Tuple(ts.into_iter().map(erase_app).collect()),
        Type::Fn(ps, r) => Type::Fn(ps.into_iter().map(erase_app).collect(), rec(r)),
        other => other,
    }
}

fn erase_app_sig(s: FnSig) -> FnSig {
    FnSig {
        params: s.params.into_iter().map(erase_app).collect(),
        ret: erase_app(s.ret),
    }
}

/// How many parameters a builtin's `fn(...)` parameter type declares, or `None`
/// when the type is not a closure type.
///
/// The arity is already written down in the BUILTINS table (`fn(T) -> U`,
/// `fn(U, T) -> U`); this just reads it, so the two cannot drift.
fn closure_arity(ty: &Type) -> Option<usize> {
    match ty {
        Type::Fn(ps, _) => Some(ps.len()),
        _ => None,
    }
}
/// A concrete lambda to write, for the arity the callee wants.
fn lambda_shape_hint(want: usize) -> String {
    match want {
        0 => "`|| …`".to_string(),
        1 => "`|x| …`".to_string(),
        2 => "`|a, b| …`".to_string(),
        n => format!("a closure of {n} parameters"),
    }
}

/// Repair advice for a field access on something that is not a struct.
///
/// Three cases, in order of how much can be said:
///   - a length-ish name on a str or array — `len(x)`, the single most common
///     one and the reason this exists;
///   - any other name on a str or array — the `str_`/`arr_` family, since a
///     free function is what a method or property becomes here;
///   - a scalar — no fields exist at all, so say that rather than imply the
///     name was merely misspelt.
fn non_struct_field_help(recv: &Type, field: &str) -> String {
    let is_str = matches!(recv, Type::Str);
    let is_arr = matches!(recv, Type::Slice(_));
    if is_str || is_arr {
        if matches!(field, "len" | "length" | "size" | "count") {
            let arg = if is_arr { "&xs" } else { "s" };
            return format!(
                "`len({arg})` — length is a free function, not a field, and it is \
                 polymorphic over `str` and arrays"
            );
        }
        // Only name `{fam}{field}` when that builtin REALLY EXISTS. The first
        // draft of this printed it unconditionally, so `s.upper` was answered
        // with `str_upper` — which is not a thing; the builtin is
        // `str_to_upper`. That is the exact defect this help was added to fix,
        // reproduced inside the fix. Verify, then suggest.
        let fam = if is_str { "str_" } else { "arr_" };
        let candidate = format!("{fam}{field}");
        if crate::builtins::is_known_builtin(&candidate) {
            return format!(
                "`{candidate}(x, …)` — Axon has no methods or properties, so this \
                 is a free function"
            );
        }
        return format!(
            "Axon has no methods or properties — there is no `{candidate}` \
             either. `axon reference` lists the whole `{fam}` family"
        );
    }
    format!(
        "`{}` is a scalar and has no fields — only a struct or enum variant has \
         them",
        recv.display()
    )
}

// ── Known primitives (for R08) ────────────────────────────────────────────────

const PRIMITIVE_NAMES: &[&str] = &[
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "Decimal", "bool", "str",
    "String", "()", "unit",
];

/// Deferred type name prefixes (R08 / R12): always valid, never emit E0308.
/// `Dict` is here because the string-keyed map primitive doesn't have a
/// first-class generic surface yet — `Dict` annotations type-check as
/// deferred until that lands.
pub(crate) const DEFERRED_PREFIXES: &[&str] = &["Uncertain", "Temporal", "Goal", "Dict"];

/// Phase 5: the value a refinement predicate's binder `_` is bound to when
/// discharging a constant-argument obligation. Only forms this slice can fold
/// are represented (an i64 constant, or a string-literal value — which serves
/// both `str_len(_)` length reasoning and `str_eq(_, "lit")` equality).
/// Phase 13 Slice 2: Float added for distribution moment predicates.
#[derive(Clone)]
#[allow(dead_code)]
enum RefineVal {
    Int(i64),
    Float(f64),
    Str(String),
    /// A struct value: field name → its (constant) RefineVal. Backs whole-struct
    /// refinements where the binder `_` is the instance and `_.field` projects.
    Struct(HashMap<String, RefineVal>),
}

fn is_known_type_name(
    name: &str,
    struct_fields: &HashMap<String, Vec<(String, Type)>>,
    enum_names: &[String],
) -> bool {
    if PRIMITIVE_NAMES.contains(&name) {
        return true;
    }
    // EXACT names only (amendment 117, loop finding 50): `starts_with` made any
    // `DictFoo`/`GoalBar` a known type, so a sealed `DictTable` the operator
    // defined was refused (E0004) while a `DictTableZ9` nothing defines was
    // accepted.
    if DEFERRED_PREFIXES.contains(&name) {
        return true;
    }
    if struct_fields.contains_key(name) {
        return true;
    }
    if enum_names.iter().any(|e| e == name) {
        return true;
    }
    false
}

// ── Function signature ────────────────────────────────────────────────────────

/// Resolved signature of a function (populated by the inference phase and
/// passed into the checker).
#[derive(Debug, Clone)]
pub struct FnSig {
    pub params: Vec<Type>,
    pub ret: Type,
}

// ── CheckCtx ─────────────────────────────────────────────────────────────────

pub struct CheckCtx {
    pub file: String,
    pub fn_sigs: HashMap<String, FnSig>,
    /// Every user fn's own signature (infer's `user_fn_sigs`): the call-site
    /// sig of a call that `builtins::call_prefers_builtin` sends to the user
    /// fn although `fn_sigs` holds the builtin's (CS-4). Set by the caller.
    pub user_fn_sigs: HashMap<String, FnSig>,
    /// CS2-5: inference's `method_receiver_type_params` - a method receiver
    /// with no declared type (an untyped lambda param) that resolved to a
    /// declared type parameter, keyed by the receiver's address. Set by the
    /// caller ([`CheckCtx::with_method_receiver_type_params`]).
    method_receiver_type_params: HashMap<usize, String>,
    /// O-SF-01: the `fn(..) -> ..` type of each top-level `let` bound to a fn
    /// value ([`CheckCtx::fn_value_type`]), so a call through it is checked.
    top_let_fn_types: HashMap<String, Type>,
    pub struct_fields: HashMap<String, Vec<(String, Type)>>,
    /// Resolved type for each expression node, keyed by node-path string.
    /// Populated via `check_program` just before checking starts.
    pub expr_types: HashMap<String, Type>,
    pub errors: Vec<CheckError>,
    /// Current function's declared return type (set during `check_fn`).
    current_ret_ty: Option<Type>,
    /// Phase 5: the refinement name of the CURRENT function's return type, if it
    /// is a named refinement (`-> Positive`). Drives the return-site obligation
    /// (R03): a constant return value is checked against the predicate.
    current_ret_refinement: Option<String>,
    /// Exact node-path of the CURRENT function body (`#fn_<name>.body`). The
    /// R07 body-tail return-type check (E0307) must fire ONLY for this path —
    /// `ends_with(".body")` alone also matches match-arm bodies
    /// (`…arm_N.body`), which would compare an arm's tail against the function's
    /// return type and false-flag (e.g. `state = match s { _ => { … } }`).
    fn_body_path: String,
    /// Enum names collected from the program for R08 resolution.
    known_enums: Vec<String>,
    /// Variant lists for user-defined enums — used by Fix #10 for exhaustiveness.
    pub enum_variants: HashMap<String, Vec<String>>,
    /// Every module name the program declares (`mod helper`, and each segment
    /// of a `use` path). Only picks the E0404 message for an unresolved `M::f`
    /// path: a declared module's items are merged flat and never reached as
    /// `M::f` (O-SF-03), so the fix differs from an undeclared qualifier's.
    pub known_modules: std::collections::HashSet<String>,

    /// Field NAMES of each enum variant, keyed `"Enum::Variant"`.
    ///
    /// `enum_variants` holds only variant names, which is all E0404 needed. The
    /// "you called a variant" hint wants to print the braced form the reader
    /// should have written, and a hint that says `{ field: … }` when it could say
    /// `{ r: … }` leaves the reader a second lookup.
    pub enum_variant_fields: HashMap<String, Vec<String>>,
    /// Field TYPES of each enum variant, keyed `"Enum::Variant"`, in the order
    /// of `enum_variant_fields` (CS3-1: the exhaustiveness walk reads a payload
    /// `bool` or nested enum through them).
    enum_variant_field_types: HashMap<String, Vec<Type>>,
    /// Generic type parameters in scope for the current item (R08 suppression),
    /// each with the traits it is bounded by (CS2-5: a method call on a
    /// receiver of type `T` is looked up in these traits). A type's, enum's or
    /// trait's own params carry no bounds.
    current_generic_params: HashMap<String, Vec<String>>,
    /// Trait definitions collected from the program: trait_name → TraitDef.
    /// Populated during `check_program` for E0501/E0502/E0503 validation.
    trait_defs: HashMap<String, crate::ast::TraitDef>,
    /// Impl table: concrete type name → set of trait names it implements.
    /// Built from `ImplBlock` items during `check_program` for E0504.
    impl_table: HashMap<String, HashSet<String>>,
    /// Method table: concrete type name → set of method names defined on it
    /// (across all impl blocks, trait and inherent). Built during
    /// `check_program`; used to tell a genuine method call `p.m()` from calling
    /// a DATA field `p.x()` (E0403).
    type_methods: HashMap<String, HashSet<String>>,
    /// The subset of `type_methods` defined by SEALED impls (the candidate's
    /// own). A call from a sealed module is judged against this set alone, so an
    /// operator-defined method and a missing one get the same E0403 (existence
    /// oracle, amendment 108).
    sealed_type_methods: HashMap<String, HashSet<String>>,
    /// Per-function generic bounds: fn_name → Vec<(param_name, trait_names)>.
    /// Built from `FnDef.generic_bounds` during `check_program` for E0504.
    fn_bounds: HashMap<String, Vec<(String, Vec<String>)>>,
    /// Span of the statement (or sub-expression) currently being checked.
    /// Updated at every `Stmt` boundary inside `check_expr` so that diagnostics
    /// emitted from deeper visits carry source-location info even when the
    /// individual `Expr` variant has no span field of its own.
    current_span: crate::span::Span,
    /// Layer-1 ASI: identifiers in the current fn body whose `.confidence`
    /// field is accessed somewhere. Populated on entry to `check_fn` via a
    /// pre-walk, then read in `Expr::FieldAccess` to suppress W0701.
    confidence_observed: HashSet<String>,
    /// `@[adaptive]` fn names (populated in `check_program`).
    adaptive_fns: HashSet<String>,
    /// `@[pure]` fn names (Phase 5 §2). A `@[pure]` fn may only call other
    /// `@[pure]` fns and the pure-builtin allowlist; `check_purity` enforces it.
    pure_fns: HashSet<String>,
    /// `@[total]` fn names (Phase 5 §3). A `@[total]` fn may only call other
    /// `@[total]` fns and (always-terminating) builtins — otherwise it could
    /// launder non-termination through an un-annotated helper; `check_totality`
    /// enforces it (E1208).
    total_fns: HashSet<String>,
    /// `@[total]` fn → body, for mutual-recursion cycle detection (a 2+-fn cycle
    /// among total fns has no per-fn decreasing measure, so it can't be proven to
    /// terminate → E1208, sound by refusal).
    total_fn_defs: HashMap<String, Expr>,
    /// `@[total]` fns that sit on a call cycle through at least one OTHER total
    /// fn, computed once after the pre-pass (AX-66: asking each of `N` fns whether
    /// it reaches itself was an `O(N)` walk apiece, `O(N²)` for a chain).
    total_cycle_members: HashSet<String>,
    /// Named refinements defined in terms of themselves (E0308 at each).
    refinement_cycle_members: HashSet<String>,
    /// Names of impl methods whose body is IMPURE (calls an impure builtin / a
    /// non-`@[pure]` fn / spawn / …). A `@[pure]` fn calling such a method via
    /// `x.m()` is E1207 — closes the MethodCall hole in the purity gate (a pure
    /// getter, whose body is pure, is NOT here, so it stays callable: no false
    /// positive). Over dispatch: a name is impure if ANY impl method of that name
    /// is impure (the checker has no receiver type — conservative, sound).
    impure_method_names: HashSet<String>,
    /// Phase 5: `@[pure]` fn → (param names, body expr). Lets a refinement
    /// predicate CALL a pure function over the bound constant (depth ≤ 4),
    /// inlining its body in the constant evaluator. Pure fns are I/O-free
    /// (enforced by check_purity), so this is a safe compile-time evaluation.
    pure_fn_defs: HashMap<String, (Vec<String>, Expr)>,
    /// Phase 5: named refinement types (`type Positive = i64 where …`) → their
    /// erased base `Type`. Recognised as valid type annotations (no E0308) and
    /// resolved to the base wherever a value's type is computed (so `n: Positive`
    /// is treated as `i64` for arithmetic / arg compatibility / etc.).
    refinement_base: HashMap<String, Type>,
    /// Phase 5: named refinement → its predicate Expr (the binder is `_`). Used
    /// to discharge the constant-argument proof obligation (sub-slice 3): at a
    /// call `f(arg)` whose param is a refinement, if `arg` is a compile-time
    /// constant, the predicate is evaluated with `_` bound to it (E1201/E1202).
    refinement_pred: HashMap<String, Expr>,
    /// Phase 5: per-user-fn, the refinement name of each parameter slot (None for
    /// an unrefined param). Populated from fn signatures so a call site can find
    /// which arguments carry a proof obligation.
    fn_param_refinements: HashMap<String, Vec<Option<String>>>,
    /// checker-soundness-2 CS2-7: the calls (keyed by the `Expr::Call` node's
    /// address) that provably run a block-local `let f = |x: T, ..| ..` whose
    /// params are refinements, with `f`'s name and per-param refinement
    /// (`None` = unrefined). Filled when the block is entered
    /// (`refined_lambda_calls_in`); a constant argument is then checked like a
    /// named fn's (E1209).
    refined_lambda_calls: HashMap<usize, (String, Vec<Option<String>>)>,
    /// Phase 5: per-struct, `field_name → refinement_name` for fields whose
    /// declared type is a refinement. Drives the R04 struct-construction
    /// obligation (a constant field value is checked against the predicate).
    struct_field_refinements: HashMap<String, HashMap<String, String>>,
    /// Phase 5: a WHOLE-struct refinement predicate per struct (`type Range = {…}
    /// where _.lo <= _.hi`). Checked at construction when all fields are constant.
    struct_refinements: HashMap<String, Expr>,
    /// `@[sensitive(...)]` struct type names → the category (pii/phi/financial/…).
    /// Such a value may not flow into an external AI call (E1206, PRD §4).
    sensitive_types: HashMap<String, String>,
    /// Transitive taint (PRD §4 / R6): user-fn name → the set of its parameter
    /// INDICES whose value reaches an exfiltration sink (an AI call / write_file
    /// / exec — directly, or through another exfiltrating fn). Computed to a
    /// fixpoint in `check_program`. A sensitive value passed at one of these
    /// argument positions is E1206, closing the "launder through a helper" hole.
    exfiltrating_params: HashMap<String, HashSet<usize>>,
    /// Return-value taint (PRD §4 / R6): user-fn name → the set of its parameter
    /// INDICES whose sensitivity flows to the RETURN value (the fn returns the
    /// param, a field of it, or the result of calling another taint-returning fn
    /// with it). Computed in the same fixpoint. A call `f(sensitive_arg)` at such
    /// a position yields a sensitive result, so `let e = get_email(u)` taints `e`.
    taint_returning_params: HashMap<String, HashSet<usize>>,
    /// Local taint (PRD §4 / R6): within the current function, local-binding name
    /// → (source description, category) for a local that was bound to a sensitive
    /// value (a sensitive struct, or a field of one — `let e = u.email`). Lets
    /// `sink(e)` be flagged even though `e`'s static type is a plain `str`. Reset
    /// per function in `check_fn`; populated as `let` bindings are walked.
    sensitive_locals: HashMap<String, (String, String)>,
    /// Cached once per `check_program` call so `sealed_at` never locks the
    /// global `SEALED_DIRS` mutex per function.
    sealed_dirs: Vec<std::path::PathBuf>,
    /// Wave A4: transitive IO witness per user function (fn_name -> witness chain)
    /// for `@[total]` / `@[verified]` call-graph enforcement.
    rattle_fn_io_callee: HashMap<String, String>,
    /// Wave A4: transitive panic witness per user function (fn_name -> witness chain)
    /// for `@[total]` / `@[never_panics]` call-graph enforcement.
    rattle_fn_panic_callee: HashMap<String, String>,
}

impl CheckCtx {
    pub fn new(
        file: impl Into<String>,
        fn_sigs: HashMap<String, FnSig>,
        struct_fields: HashMap<String, Vec<(String, Type)>>,
    ) -> Self {
        Self {
            file: file.into(),
            fn_sigs: fn_sigs
                .into_iter()
                .map(|(k, s)| (k, erase_app_sig(s)))
                .collect(),
            user_fn_sigs: HashMap::new(),
            method_receiver_type_params: HashMap::new(),
            top_let_fn_types: HashMap::new(),
            struct_fields: struct_fields
                .into_iter()
                .map(|(k, fs)| (k, fs.into_iter().map(|(n, t)| (n, erase_app(t))).collect()))
                .collect(),
            expr_types: HashMap::new(),
            errors: Vec::new(),
            current_ret_ty: Option::None,
            current_ret_refinement: Option::None,
            fn_body_path: String::new(),
            known_enums: Vec::new(),
            enum_variants: HashMap::new(),
            enum_variant_fields: HashMap::new(),
            enum_variant_field_types: HashMap::new(),
            known_modules: std::collections::HashSet::new(),
            current_generic_params: HashMap::new(),
            trait_defs: HashMap::new(),
            impl_table: HashMap::new(),
            type_methods: HashMap::new(),
            sealed_type_methods: HashMap::new(),
            fn_bounds: HashMap::new(),
            current_span: crate::span::Span::dummy(),
            confidence_observed: HashSet::new(),
            adaptive_fns: HashSet::new(),
            pure_fns: HashSet::new(),
            total_fns: HashSet::new(),
            total_fn_defs: HashMap::new(),
            total_cycle_members: HashSet::new(),
            refinement_cycle_members: HashSet::new(),
            impure_method_names: HashSet::new(),
            pure_fn_defs: HashMap::new(),
            refinement_base: HashMap::new(),
            refinement_pred: HashMap::new(),
            fn_param_refinements: HashMap::new(),
            refined_lambda_calls: HashMap::new(),
            struct_field_refinements: HashMap::new(),
            struct_refinements: HashMap::new(),
            sensitive_types: HashMap::new(),
            exfiltrating_params: HashMap::new(),
            taint_returning_params: HashMap::new(),
            sensitive_locals: HashMap::new(),
            sealed_dirs: Vec::new(),
            rattle_fn_io_callee: HashMap::new(),
            rattle_fn_panic_callee: HashMap::new(),
        }
    }

    /// Set [`CheckCtx::user_fn_sigs`] from inference's `user_fn_sigs` (CS-4).
    pub fn with_user_fn_sigs(mut self, sigs: &HashMap<String, crate::infer::FnSig>) -> Self {
        self.user_fn_sigs = sigs
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    erase_app_sig(FnSig {
                        params: v.params.clone(),
                        ret: v.ret.clone(),
                    }),
                )
            })
            .collect();
        self
    }

    /// Set [`CheckCtx::method_receiver_type_params`] from inference's (CS2-5).
    pub fn with_method_receiver_type_params(mut self, recvs: &HashMap<usize, String>) -> Self {
        self.method_receiver_type_params = recvs.clone();
        self
    }

    /// True if `name` is a user-defined top-level fn (it has a signature and is
    /// not a builtin). Used where a fn named as a VALUE (AX-25) must be treated
    /// as a call to it.
    fn is_user_fn_name(&self, name: &str) -> bool {
        self.fn_sigs.contains_key(name) && !crate::builtins::is_known_builtin(name)
    }

    /// CS-4: the signature of the fn a call by `name` with `args` reaches —
    /// the builtin's when `call_prefers_builtin` holds, the user fn's otherwise.
    fn call_sig(&self, name: &str, args: &[Expr]) -> Option<&FnSig> {
        if crate::builtins::call_prefers_builtin(name, crate::builtins::call_has_mut_arg(args)) {
            self.fn_sigs.get(name)
        } else {
            self.user_fn_sigs
                .get(name)
                .or_else(|| self.fn_sigs.get(name))
        }
    }

    /// O-SF-01: the `fn(..) -> ..` type of a fn VALUE whose signature is
    /// known without inference: a lambda (its arity is always known; an
    /// unannotated param and the return are `Unknown`), a top-level `let` bound
    /// to one, or a user fn named as a value. A builtin (or a fn that shadows
    /// one, `call_prefers_builtin`) is not a value (the resolver refuses it).
    /// `None` for anything else, and for a name a local binds.
    ///
    /// CS2-6: also an element of an array of fn values (`ops[0]`), the result
    /// of a call whose return is a fn (`mk()`), and a fn-typed struct field
    /// (`h.f`), so a call through any of them is checked like a call by name.
    fn fn_value_type(&self, expr: &Expr, scope: &FxHashMap<String, Type>) -> Option<Type> {
        match expr {
            Expr::Lambda { params, .. } => Some(Type::Fn(
                params.iter().map(|p| self.lambda_param_type(p)).collect(),
                Box::new(Type::Unknown),
            )),
            Expr::Ident(name) if !scope.contains_key(name) => {
                if let Some(ty) = self.top_let_fn_types.get(name) {
                    return Some(ty.clone());
                }
                if crate::builtins::call_prefers_builtin(name, false) {
                    return None;
                }
                self.user_fn_sigs
                    .get(name)
                    .or_else(|| self.fn_sigs.get(name))
                    .map(|s| Type::Fn(s.params.clone(), Box::new(s.ret.clone())))
            }
            Expr::Index { receiver, .. } => match self.value_type(receiver, scope) {
                Type::Slice(elem) if matches!(*elem, Type::Fn(..)) => Some(*elem),
                _ => None,
            },
            Expr::Call { callee, args, .. } => {
                let ret = match callee.as_ref() {
                    Expr::Ident(name) => match scope.get(name.as_str()) {
                        Some(Type::Fn(_, ret)) => (**ret).clone(),
                        Some(_) => return None,
                        None => self.call_sig(name, args)?.ret.clone(),
                    },
                    other => match self.fn_value_type(other, scope)? {
                        Type::Fn(_, ret) => *ret,
                        _ => return None,
                    },
                };
                matches!(ret, Type::Fn(..)).then_some(ret)
            }
            Expr::FieldAccess { receiver, field } => match self.value_type(receiver, scope) {
                Type::Struct(sname) => self
                    .struct_fields
                    .get(&sname)?
                    .iter()
                    .find(|(f, _)| f == field)
                    .map(|(_, t)| t.clone())
                    .filter(|t| matches!(t, Type::Fn(..))),
                _ => None,
            },
            _ => None,
        }
    }

    /// CS2-6: the syntactic type of `expr`, a fn value's `fn(..) -> ..` type
    /// when the fallback has none.
    fn value_type(&self, expr: &Expr, scope: &FxHashMap<String, Type>) -> Type {
        match self.resolve_expr_type(expr, &PathRef::root("#fn_value"), scope) {
            Type::Unknown => self.fn_value_type(expr, scope).unwrap_or(Type::Unknown),
            ty => ty,
        }
    }

    /// A lambda parameter's declared type, resolved as a fn parameter's is;
    /// `Unknown` when it has no annotation.
    ///
    /// `type Name = str` parses as an enum whose one variant, without fields,
    /// is named `str`: the alias the program means, which the interpreter
    /// erases. Such a type resolves to the primitive it names, and to `Unknown`
    /// when the variant names anything else (a struct alias, or a real
    /// one-variant enum), so a call through the lambda is not refused on it.
    fn lambda_param_type(&self, p: &crate::ast::LambdaParam) -> Type {
        p.ty.as_ref().map_or(Type::Unknown, |t| {
            self.resolve_refinements(enumify(axon_type_to_type(t), &self.known_enums))
                .map_leaves(&mut |leaf| match &leaf {
                    Type::Enum(name) => match self.enum_variants.get(name).map(Vec::as_slice) {
                        Some([variant])
                            if self
                                .enum_variant_fields
                                .get(&format!("{name}::{variant}"))
                                .is_none_or(Vec::is_empty) =>
                        {
                            match axon_type_to_type(&AxonType::Named(variant.clone())) {
                                Type::Struct(_) | Type::Deferred(_) => Type::Unknown,
                                prim => prim,
                            }
                        }
                        _ => leaf,
                    },
                    _ => leaf,
                })
        })
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Public entry point
    // ─────────────────────────────────────────────────────────────────────────

    /// Run all checks on the program and return every collected error.
    ///
    /// `expr_types` maps node-path strings to the resolved `Type` for each
    /// expression, as produced by the inference phase.
    pub fn check_program(
        &mut self,
        program: &Program,
        expr_types: HashMap<String, Type>,
    ) -> Vec<CheckError> {
        self.expr_types = expr_types;
        self.sealed_dirs = crate::resolver::sealed_module_dirs();

        // Every declared module name (`mod helper`; every segment of a `use`
        // path), for the E0404 message of an unresolved `M::f` (see
        // `known_modules`).
        for item in &program.items {
            match item {
                Item::ModDecl(m) => {
                    self.known_modules.insert(m.name.clone());
                }
                Item::UseDecl(u) => {
                    for seg in &u.path {
                        self.known_modules.insert(seg.clone());
                    }
                }
                _ => {}
            }
        }

        // Collect enum names, trait defs, impl table, and fn bounds.
        for item in &program.items {
            match item {
                Item::EnumDef(e) => {
                    self.known_enums.push(e.name.clone());
                    let variants = e.variants.iter().map(|v| v.name.clone()).collect();
                    self.enum_variants.insert(e.name.clone(), variants);
                    for v in &e.variants {
                        let key = format!("{}::{}", e.name, v.name);
                        self.enum_variant_field_types.insert(
                            key.clone(),
                            v.fields.iter().map(|f| axon_type_to_type(&f.ty)).collect(),
                        );
                        self.enum_variant_fields
                            .insert(key, v.fields.iter().map(|f| f.name.clone()).collect());
                    }
                }
                Item::TraitDef(t) => {
                    self.trait_defs.insert(t.name.clone(), t.clone());
                }
                Item::ImplBlock(blk) => {
                    let ty_name = axon_type_name(&blk.for_type);
                    // A method call dispatches on the VALUE's runtime type,
                    // and an `f32` is an `f64` value, an `isize`/`usize` an
                    // `i64` one: an impl keyed by the declared name would
                    // never run, and the `f64`/`i64` impl would answer for it
                    // (C9 round 4c, amendment 72).
                    if let Some(rep) = match ty_name.as_str() {
                        "f32" => Some("f64"),
                        "isize" | "usize" => Some("i64"),
                        _ => None,
                    } {
                        self.errors.push(
                            CheckError::new(
                                E0505,
                                format!(
                                    "an impl for `{ty_name}` never runs: `{ty_name}` values are represented as `{rep}`, and a method call dispatches on that"
                                ),
                            )
                            .with_span(blk.span)
                            .fix(format!("implement the trait for `{rep}` instead")),
                        );
                    }
                    // Record: type implements trait_name (E0504), for trait impls.
                    if !blk.trait_name.is_empty() {
                        self.impl_table
                            .entry(ty_name.clone())
                            .or_default()
                            .insert(blk.trait_name.clone());
                    }
                    // Record every method name defined on this type (trait AND
                    // inherent impls) so `p.method()` can be told from calling a
                    // data field `p.x()` (E0403).
                    if crate::resolver::span_in_sealed(
                        blk.span,
                        &crate::resolver::sealed_module_dirs(),
                    ) {
                        let sm = self.sealed_type_methods.entry(ty_name.clone()).or_default();
                        for m in &blk.methods {
                            sm.insert(m.name.clone());
                        }
                    }
                    let methods = self.type_methods.entry(ty_name).or_default();
                    for m in &blk.methods {
                        methods.insert(m.name.clone());
                    }
                }
                Item::FnDef(f) if !f.generic_bounds.is_empty() => {
                    self.fn_bounds
                        .insert(f.name.clone(), f.generic_bounds.clone());
                }
                _ => {}
            }
        }

        // Validate impl blocks before checking bodies (E0501/E0502/E0503).
        for item in &program.items {
            if let Item::ImplBlock(blk) = item {
                self.check_impl_block(blk);
            }
        }

        // Collect @[adaptive] fn names for E1500 validation.
        for item in &program.items {
            if let Item::FnDef(f) = item {
                if f.attrs.iter().any(|a| a.name == "adaptive") {
                    self.adaptive_fns.insert(f.name.clone());
                }
            }
        }

        // Wave A4: Build module-level user-fn call graph and compute transitive
        // fixed-point IO/panic reachability for @[total]/@[never_panics]/@[verified].
        self.build_rattle_transitive_effects(program);

        // Phase 5 §2: collect @[pure] fn names, then enforce purity (P01/P02/P04).
        // A @[pure] fn may only call other @[pure] fns + the pure-builtin
        // allowlist; an impure call is E1207. Done as a pre-pass so a @[pure] fn
        // calling another (forward-declared) @[pure] fn is accepted (P05).
        // CS2-8: the reach walker for refinement predicates, built only when
        // the program has one.
        let refine_walker = program
            .items
            .iter()
            .any(|i| match i {
                Item::RefineDef(_) => true,
                Item::TypeDef(td) => td.refinement.is_some(),
                _ => false,
            })
            .then(|| crate::capabilities::RefinementWalker::new(program));
        for item in &program.items {
            if let Item::FnDef(f) = item {
                if f.attrs.iter().any(|a| a.name == "pure") {
                    self.pure_fns.insert(f.name.clone());
                    // Record (params, body) for inlining into a predicate.
                    let pnames: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
                    self.pure_fn_defs
                        .insert(f.name.clone(), (pnames, f.body.clone()));
                }
                // Phase 5 §3: collect @[total] fn names + bodies (pre-pass, so a
                // total fn calling a forward-declared total fn is accepted, and
                // the body map supports mutual-recursion cycle detection).
                if f.attrs.iter().any(|a| a.name == "total") {
                    self.total_fns.insert(f.name.clone());
                    self.total_fn_defs.insert(f.name.clone(), f.body.clone());
                }
            }
            // Phase 5: register named refinements → erased base + predicate.
            if let Item::RefineDef(r) = item {
                self.refinement_base
                    .insert(r.name.clone(), axon_type_to_type(&r.base));
                self.refinement_pred
                    .insert(r.name.clone(), (*r.predicate).clone());
                // A refinement predicate is a STATIC, deterministic contract: it
                // must be pure. An impure builtin in it (now_ms/random_i64/IO/AI…)
                // makes the "type" non-deterministic and meaningless. Reject it.
                if let Some(w) = &refine_walker {
                    self.reject_impure_refinement(&r.predicate, &r.name, w, r.span);
                }
            }
            // Whole-struct refinement predicates must be pure for the same reason.
            if let Item::TypeDef(td) = item {
                if let Some(pred) = &td.refinement {
                    if let Some(w) = &refine_walker {
                        self.reject_impure_refinement(pred, &td.name, w, td.span);
                    }
                }
            }
        }
        self.total_cycle_members = self.find_total_cycle_members();
        self.refinement_cycle_members = self.find_refinement_cycle_members();
        // O-SF-01: the fn type of each top-level `let` bound to a fn value, in
        // source order (one may name an earlier one). After the enums and
        // refinements, which a lambda's parameter annotations resolve through.
        let no_locals = FxHashMap::default();
        for item in &program.items {
            if let Item::LetDef { name, value, .. } = item {
                if let Some(ty) = self.fn_value_type(value, &no_locals) {
                    self.top_let_fn_types.insert(name.clone(), ty);
                }
            }
        }
        // Phase 5: record each user fn's per-param refinement name (None if the
        // param isn't a refinement) so a call site can find proof obligations.
        // Enter this pass if there's ANY refinement — named, or a whole-struct
        // predicate (which needs no named refinement).
        let has_struct_refine = program
            .items
            .iter()
            .any(|i| matches!(i, Item::TypeDef(td) if td.refinement.is_some()));
        if !self.refinement_pred.is_empty() || has_struct_refine {
            for item in &program.items {
                if let Item::FnDef(f) = item {
                    let slots: Vec<Option<String>> = f
                        .params
                        .iter()
                        .map(|p| match &p.ty {
                            AxonType::Named(n) if self.refinement_pred.contains_key(n) => {
                                Some(n.clone())
                            }
                            _ => None,
                        })
                        .collect();
                    if slots.iter().any(|s| s.is_some()) {
                        self.fn_param_refinements.insert(f.name.clone(), slots);
                    }
                }
                // Struct fields whose declared type is a refinement (R04).
                if let Item::TypeDef(td) = item {
                    let refs: HashMap<String, String> = td
                        .fields
                        .iter()
                        .filter_map(|f| match &f.ty {
                            AxonType::Named(n) if self.refinement_pred.contains_key(n) => {
                                Some((f.name.clone(), n.clone()))
                            }
                            _ => None,
                        })
                        .collect();
                    if !refs.is_empty() {
                        self.struct_field_refinements.insert(td.name.clone(), refs);
                    }
                    // Whole-struct refinement predicate (`{…} where _.lo <= _.hi`).
                    if let Some(pred) = &td.refinement {
                        self.struct_refinements
                            .insert(td.name.clone(), (**pred).clone());
                    }
                }
                // An enum variant's fields, keyed `E::V` as its literal is
                // named (checker-soundness-2 CS2-7).
                if let Item::EnumDef(ed) = item {
                    for v in &ed.variants {
                        let refs: HashMap<String, String> = v
                            .fields
                            .iter()
                            .filter_map(|f| match &f.ty {
                                AxonType::Named(n) if self.refinement_pred.contains_key(n) => {
                                    Some((f.name.clone(), n.clone()))
                                }
                                _ => None,
                            })
                            .collect();
                        if !refs.is_empty() {
                            self.struct_field_refinements
                                .insert(format!("{}::{}", ed.name, v.name), refs);
                        }
                    }
                }
            }
        }
        // Determine which impl-method NAMES are impure (body calls an impure
        // builtin / a non-@[pure] fn / spawn / …), so a @[pure] fn calling such a
        // method via `x.m()` can be flagged. A pure getter has no violations →
        // stays callable. Computed once, after pure_fns is populated.
        for item in &program.items {
            if let Item::ImplBlock(blk) = item {
                for m in &blk.methods {
                    let mut v: Vec<(String, &'static str)> = Vec::new();
                    Self::collect_purity_violations(&m.body, &self.pure_fns, &mut v);
                    let names_impure_fn = crate::ast::value_position_idents(&m.body)
                        .iter()
                        .any(|n| self.is_user_fn_name(n) && !self.pure_fns.contains(n));
                    if !v.is_empty() || names_impure_fn {
                        self.impure_method_names.insert(m.name.clone());
                    }
                }
            }
        }
        if !self.pure_fns.is_empty() {
            for item in &program.items {
                if let Item::FnDef(f) = item {
                    if self.pure_fns.contains(&f.name) {
                        self.check_purity(f);
                    }
                }
            }
        }
        // …and @[pure] IMPL METHODS — `check_program`'s loops only matched
        // `Item::FnDef`, so a `@[pure]`/`@[total]` attribute on an impl-block
        // method was silently UNENFORCED (the capability-surface item-walk gap).
        // Check each method's own body directly (run unconditionally — a program
        // may have pure methods but no free pure fns, so the guard above wouldn't
        // fire). Methods are NOT added to `pure_fns`: they dispatch via MethodCall
        // not Ident, and a bare method name could collide with a free fn — so
        // method-to-METHOD purity stays a documented residual; the method's own
        // body (I/O, impure free-fn calls) is now enforced.
        for item in &program.items {
            if let Item::ImplBlock(blk) = item {
                for m in &blk.methods {
                    if m.attrs.iter().any(|a| a.name == "pure") {
                        self.check_purity(m);
                    }
                }
            }
        }

        // R23 eBPF: a `@[bpf]` program is deterministic-by-construction. Validate
        // its kind (E2302) and its helper calls against the capability allowlist
        // (E2300) here; the auto-implied @[total]/@[no_alloc] gates below pick up
        // @[bpf] fns via `fn_is_total`/`fn_is_no_alloc`.
        self.check_bpf_programs(program);

        // SQLi-by-construction: every `sql_query(template, params)` must have a
        // string-LITERAL template, so user data can only enter as a bound `?`
        // parameter — a concatenated/interpolated template is E1210. Walks free
        // fns and impl methods (an unsafe query laundered through a method body
        // is caught too). Not gated on @[contained] — injection is checked always.
        for item in &program.items {
            match item {
                Item::FnDef(f) => self.check_sql_safety(&f.body, f.span),
                Item::ImplBlock(blk) => {
                    for m in &blk.methods {
                        self.check_sql_safety(&m.body, m.span);
                    }
                }
                _ => {}
            }
        }

        // Phase 5 §3: a @[total] fn must terminate. For a recursive @[total] fn,
        // require a strictly-decreasing well-founded measure at every recursive
        // call; a non-recursive @[total] fn passes silently. E1208 otherwise.
        // R23: `@[bpf]` implies `@[total]`.
        for item in &program.items {
            if let Item::FnDef(f) = item {
                if Self::fn_is_total(f) {
                    self.check_totality(f);
                }
            }
            // @[total] IMPL METHODS too (same item-walk gap as @[pure] above): a
            // `@[total]` method with an unbounded `while` / non-decreasing
            // recursion was silently accepted. check_totality enforces the
            // method's own body; method-to-method totality is the same documented
            // residual as @[pure] (methods aren't added to total_fns).
            if let Item::ImplBlock(blk) = item {
                for m in &blk.methods {
                    if m.attrs.iter().any(|a| a.name == "total") {
                        self.check_totality(m);
                    }
                }
            }
        }

        // R17 Slice 3 (§4 / E1704): a `@[no_alloc]` fn (ISR / early-boot) must
        // not reach any heap-allocating operation — directly OR transitively.
        // Compute the set of user fns that (transitively) allocate, to a
        // fixpoint, then flag each `@[no_alloc]` fn that allocates. The
        // transitive analysis closes the laundering hole: hiding a `str_concat`
        // behind an un-annotated helper still trips E1704.
        // R23: `@[bpf]` implies `@[no_alloc]`.
        let has_no_alloc = program.items.iter().any(|it| match it {
            Item::FnDef(f) => Self::fn_is_no_alloc(f),
            Item::ImplBlock(blk) => blk
                .methods
                .iter()
                .any(|m| m.attrs.iter().any(|a| a.name == "no_alloc")),
            _ => false,
        });
        if has_no_alloc {
            let allocating = Self::compute_allocating_fns(program);
            for item in &program.items {
                if let Item::FnDef(f) = item {
                    if Self::fn_is_no_alloc(f) {
                        self.check_no_alloc(f, &allocating);
                    }
                }
                if let Item::ImplBlock(blk) = item {
                    for m in &blk.methods {
                        if m.attrs.iter().any(|a| a.name == "no_alloc") {
                            self.check_no_alloc(m, &allocating);
                        }
                    }
                }
            }
        }

        // R24 TEE (§2 / E1810): `tee_unseal` — declassifying a sealed Secret —
        // may ONLY be called from inside an `@[enclave]`-annotated fn. Scan every
        // NON-enclave fn (and impl method) body for a `tee_unseal` call and emit
        // E1810 for each. The rule is lexical-by-design (no laundering hole: a
        // helper that calls `tee_unseal` must itself carry `@[enclave]`, or it
        // trips E1810 — there is no un-annotated fn that may unseal). This is a
        // pure type/checker rule, enforced with NO TEE hardware; it is the real,
        // locally-verifiable differentiator of the confidential-computing target.
        for item in &program.items {
            match item {
                Item::FnDef(f) if !f.attrs.iter().any(|a| a.name == "enclave") => {
                    self.check_enclave_unseal(&f.name, &f.body, f.span);
                }
                Item::ImplBlock(blk) => {
                    for m in &blk.methods {
                        if !m.attrs.iter().any(|a| a.name == "enclave") {
                            self.check_enclave_unseal(&m.name, &m.body, m.span);
                        }
                    }
                }
                _ => {}
            }
        }

        // PRD §4: collect `@[sensitive(category)]` struct types. A value of such
        // a type may not flow into an external AI call (E1206). The category
        // (pii/phi/financial/…) is the attr's first arg, "sensitive" if absent.
        for item in &program.items {
            if let Item::TypeDef(t) = item {
                if let Some(a) = t.attrs.iter().find(|a| a.name == "sensitive") {
                    let category = a
                        .args
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "sensitive".into());
                    self.sensitive_types.insert(t.name.clone(), category);
                }
            }
        }

        // PRD §4 / R6 transitive taint: compute which user-fn parameters reach an
        // exfiltration sink, to a fixpoint, so a sensitive value laundered through
        // a helper (`relay(u.email)` where `relay(s) { ai_complete(s) }`) is still
        // E1206. Only worth computing when something is actually sensitive.
        if !self.sensitive_types.is_empty() {
            self.compute_exfiltrating_params(program);
        }

        for item in &program.items {
            self.check_item(item);
        }
        self.check_refinement_predicates(program);
        self.check_verify_predicates(program);
        // AX-08: `&mut [T]` parameter mode + no writes through a shared `&`.
        self.errors
            .extend(crate::mut_borrow::check_program(program));

        std::mem::take(&mut self.errors)
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Trait impl validation (E0501 / E0502 / E0503)
    // ─────────────────────────────────────────────────────────────────────────

    fn check_impl_block(&mut self, blk: &crate::ast::ImplBlock) {
        // E0501: Trait does not exist.
        let trait_def = match self.trait_defs.get(&blk.trait_name).cloned() {
            Some(t) => t,
            None => {
                self.errors.push(
                    CheckError::new(
                        E0501,
                        format!(
                            "trait `{}` not found — cannot implement unknown trait",
                            blk.trait_name
                        ),
                    )
                    .with_span(blk.span),
                );
                return; // E0502/E0503 are meaningless without a known trait
            }
        };

        let type_name = axon_type_name(&blk.for_type);
        let impl_method_names: std::collections::HashSet<&str> =
            blk.methods.iter().map(|m| m.name.as_str()).collect();

        // E0502: Required method(s) missing from impl block.
        for required in &trait_def.methods {
            if !impl_method_names.contains(required.name.as_str()) {
                self.errors.push(
                    CheckError::new(
                        E0502,
                        format!(
                            "impl of `{}` for `{type_name}` is missing method `{}`",
                            blk.trait_name, required.name
                        ),
                    )
                    .with_span(blk.span),
                );
            }
        }

        // E0503: Method signature mismatch.
        for impl_method in &blk.methods {
            let trait_method = match trait_def
                .methods
                .iter()
                .find(|m| m.name == impl_method.name)
            {
                Some(m) => m,
                None => continue, // extra method not in trait — not an error at this level
            };

            // Compare parameter count (excluding `self` if present).
            let trait_arity = trait_method.params.len();
            let impl_arity = impl_method.params.len();
            if trait_arity != impl_arity {
                self.errors.push(
                    CheckError::new(
                        E0503,
                        format!(
                            "method `{}` in impl of `{}` for `{type_name}` has {} parameter{}, \
                             but trait declares {}",
                            impl_method.name,
                            blk.trait_name,
                            impl_arity,
                            if impl_arity == 1 { "" } else { "s" },
                            trait_arity,
                        ),
                    )
                    .with_span(impl_method.span),
                );
                continue;
            }

            // Compare parameter types.
            for (i, (impl_param, trait_param)) in impl_method
                .params
                .iter()
                .zip(trait_method.params.iter())
                .enumerate()
            {
                if !axon_types_compatible(&impl_param.ty, &trait_param.ty) {
                    self.errors.push(
                        CheckError::new(
                            E0503,
                            format!(
                                "method `{}` in impl of `{}` for `{type_name}`: \
                                 parameter {} (`{}`) has type `{}`, but trait expects `{}`",
                                impl_method.name,
                                blk.trait_name,
                                i,
                                impl_param.name,
                                axon_type_display(&impl_param.ty),
                                axon_type_display(&trait_param.ty),
                            ),
                        )
                        .with_span(impl_method.span),
                    );
                }
            }

            // Compare return types.
            let impl_ret = impl_method.return_type.as_ref();
            let trait_ret = trait_method.return_type.as_ref();
            match (impl_ret, trait_ret) {
                (Some(a), Some(b)) if !axon_types_compatible(a, b) => {
                    self.errors.push(
                        CheckError::new(
                            E0503,
                            format!(
                                "method `{}` in impl of `{}` for `{type_name}`: \
                                 return type is `{}`, but trait declares `{}`",
                                impl_method.name,
                                blk.trait_name,
                                axon_type_display(a),
                                axon_type_display(b),
                            ),
                        )
                        .with_span(impl_method.span),
                    );
                }
                (None, Some(b)) => {
                    self.errors.push(
                        CheckError::new(
                            E0503,
                            format!(
                                "method `{}` in impl of `{}` for `{type_name}`: \
                                 missing return type (trait declares `{}`)",
                                impl_method.name,
                                blk.trait_name,
                                axon_type_display(b),
                            ),
                        )
                        .with_span(impl_method.span),
                    );
                }
                (Some(a), None) => {
                    self.errors.push(
                        CheckError::new(
                            E0503,
                            format!(
                                "method `{}` in impl of `{}` for `{type_name}`: \
                                 has return type `{}` but trait declares no return",
                                impl_method.name,
                                blk.trait_name,
                                axon_type_display(a),
                            ),
                        )
                        .with_span(impl_method.span),
                    );
                }
                _ => {}
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Item-level
    // ─────────────────────────────────────────────────────────────────────────

    /// CS-1: type every refinement predicate (named, inline, whole-struct) in
    /// the scope it runs in — module items, builtins and its binders
    /// ([`crate::resolver::refine_binders`]) — and refuse (E1211) one that is
    /// ill-typed, is not `bool`, or compares an integer literal with an f64.
    /// Unbound names are the resolver's (also E1211, never reported here).
    fn check_refinement_predicates(&mut self, program: &Program) {
        let binders = crate::resolver::refine_binders(program);
        let mut ictx: Option<crate::infer::InferCtx> = None;
        for item in &program.items {
            let (name, pred, b, span) = match item {
                Item::RefineDef(r) => {
                    let b = binders.get(&r.name).cloned().unwrap_or_default();
                    (&r.name, r.predicate.as_ref(), b, r.span)
                }
                Item::TypeDef(t) => match t.refinement.as_deref() {
                    Some(p) => {
                        let b = vec![("_".to_string(), AxonType::Named(t.name.clone()))];
                        (&t.name, p, b, t.span)
                    }
                    None => continue,
                },
                _ => continue,
            };
            let ictx = ictx.get_or_insert_with(|| {
                crate::infer::InferCtx::for_predicates(self.file.clone(), program)
            });
            let subject = if name.starts_with("__refine_") {
                "inline refinement predicate".to_string()
            } else {
                format!("refinement predicate of `{name}`")
            };
            let typing = ictx.infer_predicate(pred, &b, span);
            if let Some(msg) = predicate_type_problem(&subject, &typing) {
                let file = self.file.clone();
                self.errors.push(
                    CheckError::new(E1211, msg)
                        .node(format!("#refine_{name}.where"))
                        .at(&file, 0, 0)
                        .with_span(span)
                        .fix("the value is `_` (inside a whole-struct refinement: `_.field`)"),
                );
            }
        }
    }

    /// CS-2: type every `@[verify]` predicate ([`Self::check_verify_predicate`]).
    fn check_verify_predicates(&mut self, program: &Program) {
        let mut fns: Vec<&FnDef> = Vec::new();
        for item in &program.items {
            match item {
                Item::FnDef(f) => fns.push(f),
                Item::ImplBlock(b) => fns.extend(b.methods.iter()),
                _ => {}
            }
        }
        fns.retain(|f| f.verify.is_some());
        if fns.is_empty() {
            return;
        }
        let mut ictx = crate::infer::InferCtx::for_predicates(self.file.clone(), program);
        for f in fns {
            self.check_verify_predicate(&mut ictx, f);
        }
    }

    /// CS-2: type `f`'s `@[verify]` predicate in the scope it runs in — module
    /// items, builtins, the binders of the return's shape
    /// ([`crate::resolver::verify_shape_binders`]) and the params (NH-1 a) —
    /// and refuse (E1103) one that is ill-typed, is not `bool`, or compares an
    /// integer literal with an f64. The decodable simple shape `ident CMP
    /// literal` over a numeric binder is not typed: the runtime compares it as
    /// f64 (E-6). Unbound names and binder collisions are the resolver's.
    /// CS-3 (E-1): a verify on a return the runtime cannot check is E1103.
    fn check_verify_predicate(&mut self, ictx: &mut crate::infer::InferCtx, f: &FnDef) {
        use crate::ast::BinOp;
        let Some(v) = &f.verify else { return };
        let ret = f.return_type.as_ref();
        let wrapped = match ret {
            Some(AxonType::Generic { base, args })
                if args.len() == 1 && (base == "Uncertain" || base == "Temporal") =>
            {
                Some(&args[0])
            }
            _ => None,
        };
        let scalar_ret = ret.is_some_and(|t| self.verify_scalar(t));
        if wrapped.is_none() && !scalar_ret {
            let ty = ret.map_or_else(|| "()".to_string(), axon_type_display);
            let file = self.file.clone();
            self.errors.push(
                CheckError::new(
                    E1103,
                    format!(
                        "this `@[verify]` on `{}` is never checked: `{ty}` returns are not \
                         supported",
                        f.name
                    ),
                )
                .node(format!("#fn_{}.verify", f.name))
                .at(&file, 0, 0)
                .with_span(v.span)
                .fix(
                    "return a scalar (`i64`, `f64`, `bool`, …), an `Uncertain<T>` or a \
                     `Temporal<T>`, or remove the `@[verify]`",
                ),
            );
            return;
        }
        if let Some((ident, op, _)) =
            crate::verify::decode_verify_predicate_with_ident(&v.predicate)
        {
            // The runtime takes the simple shape only for a numeric binder;
            // any other ident is evaluated (and so typed) as a composite.
            let numeric_binder = match wrapped {
                Some(t) => ident == "confidence" || (ident == "value" && self.verify_scalar(t)),
                None => ident == "value",
            };
            if numeric_binder
                && matches!(
                    op,
                    BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq | BinOp::Eq | BinOp::NotEq
                )
            {
                return;
            }
        }
        let mut bindings: Vec<(String, AxonType)> =
            crate::resolver::verify_shape_binders(f.return_type.as_ref())
                .into_iter()
                .map(|(n, t)| (n.to_string(), t))
                .collect();
        for p in &f.params {
            if !bindings.iter().any(|(n, _)| *n == p.name) {
                bindings.push((p.name.clone(), p.ty.clone()));
            }
        }
        let typing = ictx.infer_predicate(&v.predicate, &bindings, v.span);
        let subject = format!("verify predicate of `{}`", f.name);
        if let Some(msg) = predicate_type_problem(&subject, &typing) {
            let file = self.file.clone();
            self.errors.push(
                CheckError::new(E1103, msg)
                    .node(format!("#fn_{}.verify", f.name))
                    .at(&file, 0, 0)
                    .with_span(v.span)
                    .fix(
                        "the predicate sees `value` (the return, or the `T` of an \
                         `Uncertain<T>`/`Temporal<T>`), `confidence` for those two, \
                         `source_tag` for `Uncertain`, and the fn's params",
                    ),
            );
        }
    }

    /// CS-3: whether `ty` is a scalar at runtime (an integer, float or
    /// `bool`, or a refinement of one, through its chain), which a
    /// `@[verify]` can check.
    fn verify_scalar(&self, ty: &AxonType) -> bool {
        let AxonType::Named(n) = ty else { return false };
        let mut name = n.as_str();
        // Bounded: a refinement cycle (E0308) must not spin.
        for _ in 0..self.refinement_base.len() {
            match self.refinement_parent(name) {
                Some(p) => name = p,
                None => break,
            }
        }
        self.refinement_base
            .get(name)
            .cloned()
            .or_else(|| Type::from_name(name))
            .is_some_and(|t| t.is_integer() || matches!(t, Type::F32 | Type::F64 | Type::Bool))
    }

    fn check_item(&mut self, item: &Item) {
        match item {
            Item::FnDef(f) => self.check_fn(f),
            Item::TypeDef(td) => {
                // R08: validate field type annotations.
                // Generic params of the typedef (e.g. A, B in `type Pair<A,B>`) are valid.
                let prev_generics = std::mem::replace(
                    &mut self.current_generic_params,
                    td.generic_params
                        .iter()
                        .map(|p| (p.clone(), Vec::new()))
                        .collect(),
                );
                if self.sealed_at(td.span) {
                    if let Some(p) = td.refinement.as_deref() {
                        let root = format!("#typedef_{}.where", td.name);
                        self.check_sealed_predicate(p, &PathRef::root(&root), td.span);
                    }
                }
                for field in &td.fields {
                    let root = format!("#typedef_{}.field_{}", td.name, field.name);
                    let path = PathRef::root(&root);
                    // `TypeField` has no span of its own, so the typedef's is
                    // the closest honest location -- the right `type` block,
                    // if not the exact field line.
                    self.check_axon_type(&field.ty, &path, Some(td.span));
                }
                self.current_generic_params = prev_generics;
            }
            Item::ImplBlock(blk) => {
                for m in &blk.methods {
                    self.check_fn(m);
                }
            }
            // Phase 5: a named refinement `type Name = T where P`. Sub-slice 1
            // registers the form; predicate well-formedness + proof obligations
            // (R01-R05, constant-arg comptime / SMT) are later sub-slices.
            Item::RefineDef(r) => {
                if self.refinement_cycle_members.contains(&r.name) {
                    let file = self.file.clone();
                    self.errors.push(
                        CheckError::new(
                            E0308,
                            format!(
                                "type '{}' is defined in terms of itself: {}",
                                r.name,
                                self.describe_refinement_cycle(&r.name)
                            ),
                        )
                        .node(format!("#refine_{}.base", r.name))
                        .at(&file, 0, 0)
                        .with_span(r.span)
                        .fix(
                            "give one of the types in the cycle a concrete base \
                             (e.g. `type Name = i64 where ...`)",
                        ),
                    );
                }
                if self.sealed_at(r.span) {
                    let base_root = format!("#refine_{}.base", r.name);
                    self.check_axon_type(&r.base, &PathRef::root(&base_root), Some(r.span));
                    let where_root = format!("#refine_{}.where", r.name);
                    self.check_sealed_predicate(&r.predicate, &PathRef::root(&where_root), r.span);
                }
            }
            // Sealed items only: the type positions an unsealed program leaves
            // unchecked are checked as an annotation is, so a name nothing
            // defines is refused there exactly as an operator's was (C9 round
            // 13, amendment 114: one accept/refuse for both).
            Item::EnumDef(e) if self.sealed_at(e.span) => {
                let prev = std::mem::replace(
                    &mut self.current_generic_params,
                    e.generic_params
                        .iter()
                        .map(|p| (p.clone(), Vec::new()))
                        .collect(),
                );
                for v in &e.variants {
                    for f in &v.fields {
                        let root = format!("#enum_{}.{}.{}", e.name, v.name, f.name);
                        let path = PathRef::root(&root);
                        self.check_axon_type(&f.ty, &path, Some(e.span));
                    }
                }
                self.current_generic_params = prev;
            }
            Item::TraitDef(t) if self.sealed_at(t.span) => {
                // `Self` is the receiver's type in a method signature.
                let prev = std::mem::replace(
                    &mut self.current_generic_params,
                    t.generic_params
                        .iter()
                        .cloned()
                        .chain(std::iter::once("Self".to_string()))
                        .map(|p| (p, Vec::new()))
                        .collect(),
                );
                for m in &t.methods {
                    for p in &m.params {
                        let root = format!("#trait_{}.{}.{}", t.name, m.name, p.name);
                        let path = PathRef::root(&root);
                        self.check_axon_type(&p.ty, &path, Some(m.span));
                    }
                    if let Some(rt) = &m.return_type {
                        let root = format!("#trait_{}.{}.ret", t.name, m.name);
                        let path = PathRef::root(&root);
                        self.check_axon_type(rt, &path, Some(m.span));
                    }
                }
                self.current_generic_params = prev;
            }
            // A sealed module-level `let`: its initializer is walked as a predicate is
            // (round 15, amendment 121; loop finding 7). Nothing walked it, so a struct
            // literal, an enum path or a type path in it that names an OPERATOR type was
            // refused by the merged check's backstop (E0004) while the same shape naming a
            // type nothing defines was accepted: an accept/refuse oracle.
            Item::LetDef { name, value, span } if self.sealed_at(*span) => {
                let root = format!("#let_{name}");
                self.check_sealed_predicate(value, &PathRef::root(&root), *span);
            }
            Item::EnumDef(_)
            | Item::ModDecl(_)
            | Item::UseDecl(_)
            | Item::TraitDef(_)
            | Item::LetDef { .. } => {}
        }
    }

    /// A sealed refinement / `where` / `@[verify]` predicate is walked as an
    /// expression, so a struct literal, enum path or type path in it is
    /// name-checked as one in a body is (amendment 117, loop finding 9): only
    /// fn calls in a predicate were, and a name nothing defines was accepted
    /// where the operator's own was refused. `_` is the implicit binder.
    fn check_sealed_predicate(&mut self, pred: &Expr, path: &PathRef<'_>, span: crate::span::Span) {
        let prev = self.current_span;
        self.current_span = span;
        let mut scope: FxHashMap<String, Type> = FxHashMap::default();
        scope.insert("_".to_string(), Type::Unknown);
        self.check_expr(pred, path, &mut scope);
        self.current_span = prev;
    }

    /// Whether `span` lies in a sealed module (a `--seal` run only).
    #[inline]
    fn sealed_at(&self, span: crate::span::Span) -> bool {
        !self.sealed_dirs.is_empty() && crate::resolver::span_in_sealed(span, &self.sealed_dirs)
    }

    fn check_fn(&mut self, f: &FnDef) {
        // Reset the per-function sensitive-local tracking (R6 local taint).
        // Seed it with any parameter whose declared type is a `@[sensitive]`
        // struct, so `fn leak(u: User) { sink(u.email) }` is covered and a local
        // copy of a param field inherits taint.
        self.sensitive_locals.clear();
        for p in &f.params {
            if let AxonType::Named(tn) = &p.ty {
                if let Some(cat) = self.sensitive_types.get(tn) {
                    self.sensitive_locals
                        .insert(p.name.clone(), (tn.clone(), cat.clone()));
                }
            }
        }
        // Bring generic type params into scope so R08 doesn't flag them as
        // unknown, each with its declared bounds (CS2-5).
        let prev_generics = if f.generic_params.is_empty() && f.generic_bounds.is_empty() {
            if self.current_generic_params.is_empty() {
                None
            } else {
                Some(std::mem::take(&mut self.current_generic_params))
            }
        } else {
            let mut generics: HashMap<String, Vec<String>> = f
                .generic_params
                .iter()
                .map(|p| (p.clone(), Vec::new()))
                .collect();
            for (p, traits) in &f.generic_bounds {
                generics
                    .entry(p.clone())
                    .or_default()
                    .extend(traits.iter().cloned());
            }
            Some(std::mem::replace(&mut self.current_generic_params, generics))
        };
        // Seed `current_span` from the function header so any diagnostic raised
        // before we descend into the body is at least pointed at the function.
        let prev_span = self.current_span;
        if !f.span.is_dummy() {
            self.current_span = f.span;
        }

        // Sealed only: a bound naming no trait (and no type) is refused as an
        // annotation naming no type is (amendment 114).
        if self.sealed_at(f.span) {
            for (_, bounds) in &f.generic_bounds {
                for b in bounds {
                    if !self.trait_defs.contains_key(b) {
                        let root = format!("#fn_{}.bound_{b}", f.name);
                        self.check_axon_type(
                            &AxonType::Named(b.clone()),
                            &PathRef::root(&root),
                            Some(f.span),
                        );
                    }
                }
            }
        }

        // Sealed only: the `@[verify]` predicate is an expression like any other
        // (amendment 117, loop finding 9).
        if self.sealed_at(f.span) {
            if let Some(v) = &f.verify {
                let root = format!("#fn_{}.verify", f.name);
                self.check_sealed_predicate(&v.predicate, &PathRef::root(&root), f.span);
            }
        }

        // Wave R3B (Rattle-inspired): enforce `@[total]`, `@[never_panics]`,
        // `@[verified]`/`@[unconfined]`/`@[checked]` and reject vacuous `ensures { true }`.
        self.check_rattle_surface_contracts(f);

        // R5 goal sugar: validate `#[goal(...)]` attributes on the function.
        if let Some(goal_attr) = f.attrs.iter().find(|a| a.name == "goal") {
            // E1504: a `#[goal]` fn must have zero params (entry point, not consumer).
            if !f.params.is_empty() {
                // The reader who hits this has almost always written BOTH
                // `@[adaptive]` and `@[goal]` on one fn — the natural reading of
                // "an adaptive metric with a goal". They are opposite roles:
                // `@[adaptive]` marks the parameterised METRIC the optimizer
                // tunes, `@[goal]` marks a zero-arg ENTRY POINT. The old text
                // said only "params are reserved for future use", which reads
                // as a limitation to wait out rather than a contradiction to
                // resolve, and carried no help at all.
                //
                // `@[...]` is the documented spelling and what every example
                // uses; `#[...]` also parses (verified — both forms run), so
                // this is house style, not a correctness fix.
                let also_adaptive = f.attrs.iter().any(|a| a.name == "adaptive");
                let fix = if also_adaptive {
                    format!(
                        "`{}` is also `@[adaptive]`, and the two are opposite roles: \
                         `@[adaptive]` marks the parameterised metric the optimizer \
                         tunes, `@[goal]` marks a zero-argument entry point. Drop \
                         `@[goal]` here and name the metric from the call instead: \
                         `goal_run(\"{}\", target, max_evals)`",
                        f.name, f.name
                    )
                } else {
                    format!(
                        "remove the parameter(s) from `{}`: a `@[goal]` fn is an \
                         entry point the optimizer calls with no arguments. If this \
                         is meant to be the tuned METRIC, annotate it `@[adaptive]` \
                         instead and keep the parameter",
                        f.name
                    )
                };
                self.errors.push(
                    CheckError::new(
                        E1504,
                        format!(
                            "`{}` is a `@[goal]` function — it must take no parameters",
                            f.name
                        ),
                    )
                    .fix(fix)
                    .with_span(f.span),
                );
            }
            // E1500: the metric must name an `@[adaptive]` fn.
            let mut metric_name: Option<String> = None;
            let mut all_numbers = true;
            let mut bad_strategy: Option<String> = None;
            for arg in &goal_attr.args {
                if let Some((k, v)) = arg.split_once(':') {
                    let k = k.trim().to_lowercase();
                    let v = v.trim();
                    match k.as_str() {
                        "metric" => metric_name = Some(v.to_string()),
                        "target" | "max_evals" | "holdout" | "lo" | "hi"
                            if v.parse::<f64>().is_err() && v.parse::<i64>().is_err() =>
                        {
                            all_numbers = false;
                        }
                        // R5: `test_set: [a, b, c]` (rendered `"a,b,c"`) — every
                        // element must parse as an integer.
                        "test_set" if v.split(',').any(|p| p.trim().parse::<i64>().is_err()) => {
                            all_numbers = false;
                        }
                        // R5 (PRD L889-899): `strategy:` must be one of the
                        // closed set; an unknown name is E1505.
                        "strategy" => {
                            let known = matches!(
                                v.to_lowercase().as_str(),
                                "hill_climb"
                                    | "hillclimb"
                                    | "random"
                                    | "multistart"
                                    | "tournament"
                                    | "bayesian"
                                    | "puct"
                                    | "mcts"
                            );
                            if !known {
                                bad_strategy = Some(v.to_string());
                            }
                        }
                        _ => {}
                    }
                }
            }
            if let Some(ref m) = metric_name {
                let is_adaptive = self.adaptive_fns.contains(m.as_str());
                if !is_adaptive {
                    self.errors.push(
                        CheckError::new(
                            E1500,
                            format!(
                                "`#[goal(metric: {})]` — metric fn `{}` must be annotated `@[adaptive]`",
                                m, m
                            ),
                        )
                        .with_span(f.span),
                    );
                }
            }
            // E1503: numeric fields must parse.
            if !all_numbers {
                self.errors.push(
                    CheckError::new(
                        E1503,
                        "`#[goal(...)]` — target/max_evals/holdout/lo/hi must be numeric values, and test_set must be a list of integers"
                            .to_string(),
                    )
                    .with_span(f.span),
                );
            }
            // E1505: the strategy must be one of the closed set.
            if let Some(bad) = bad_strategy {
                self.errors.push(
                    CheckError::new(
                        E1505,
                        format!(
                            "`@[goal(strategy: {bad})]` — unknown strategy; expected one of \
                             hill_climb | random | multistart | tournament | bayesian"
                        ),
                    )
                    .with_span(f.span),
                );
            }
        }

        // R08: validate parameter type annotations.
        for param in &f.params {
            if matches!(&param.ty, AxonType::Named(n) if Type::from_name(n).is_some()) {
                continue;
            }
            let root = format!("#fn_{}.param_{}", f.name, param.name);
            let path = PathRef::root(&root);
            self.check_axon_type(&param.ty, &path, Some(param.span));
        }

        // R08: validate return type annotation.
        if let Option::Some(ret_ty) = &f.return_type {
            if !matches!(ret_ty, AxonType::Named(n) if Type::from_name(n).is_some()) {
                let root = format!("#fn_{}.return_type", f.name);
                let path = PathRef::root(&root);
                // No span on the return annotation itself; the fn's is the
                // closest honest one.
                self.check_axon_type(ret_ty, &path, Some(f.span));
            }
        }

        // Resolve the declared return type for R03 / R07 checks. `enumify` maps
        // known enum names to `Type::Enum` — `axon_type_to_type` is context-free
        // and defaults unknown names to `Struct`, which would otherwise not match
        // an enum-variant literal's inferred `Type::Enum` (e.g. a function that
        // returns an enum: `fn make() -> Plan { Plan::Step { … } }`).
        let resolved_ret = f
            .return_type
            .as_ref()
            .map(|t| self.resolve_refinements(enumify(axon_type_to_type(t), &self.known_enums)))
            .unwrap_or(Type::Unit);

        let prev_ret = self.current_ret_ty.replace(resolved_ret);
        // Phase 5: track a named-refinement return type for the R03 obligation.
        let ret_refinement = match &f.return_type {
            Option::Some(AxonType::Named(n)) if self.refinement_pred.contains_key(n) => {
                Option::Some(n.clone())
            }
            _ => Option::None,
        };
        let prev_ret_refine = std::mem::replace(&mut self.current_ret_refinement, ret_refinement);

        let fn_root = format!("#fn_{}", f.name);
        let fn_path = PathRef::root(&fn_root);
        let mut scope: FxHashMap<String, Type> = FxHashMap::default();
        scope.reserve(f.params.len() + 8);

        // Seed scope with parameters (same enum-aware resolution as the return
        // type). Phase 5: a refinement-typed param erases to its base, so
        // `n: Positive` binds as `i64` for arithmetic / arg compatibility.
        for param in &f.params {
            let pty =
                self.resolve_refinements(enumify(axon_type_to_type(&param.ty), &self.known_enums));
            scope.insert(param.name.clone(), pty);
        }

        // R5: #[goal] fns bind `goal_met` in their body scope.
        if f.attrs.iter().any(|a| a.name == "goal") {
            scope.insert("goal_met".to_string(), Type::I64);
        }

        // Layer-1 ASI: pre-walk the body to collect identifier names whose
        // `.confidence` field is accessed somewhere. This drives the W0701
        // heuristic raised in `Expr::FieldAccess` for `.value` accesses.
        let prev_observed = std::mem::take(&mut self.confidence_observed);
        Self::collect_confidence_observed(&f.body, &mut self.confidence_observed);

        let body_path = fn_path.child("body");
        let prev_body_path = std::mem::replace(&mut self.fn_body_path, body_path.render());
        self.check_expr(&f.body, &body_path, &mut scope);
        self.fn_body_path = prev_body_path;

        self.confidence_observed = prev_observed;
        self.current_ret_ty = prev_ret;
        self.current_ret_refinement = prev_ret_refine;
        if let Some(prev) = prev_generics {
            self.current_generic_params = prev;
        }
        self.current_span = prev_span;
    }

    /// Phase 5 §1 sub-slice 3 — the constant-argument proof obligation (R02).
    /// At a call `f(arg₁, …)` whose parameter `i` is a refinement `T where P`,
    /// if `argᵢ` is a compile-time constant, evaluate `P[argᵢ/_]`: a `false`
    /// result is E1201 (the refinement is provably violated). A non-constant
    /// argument can't be discharged here — that needs the SMT backend (§4) — so
    /// it's silently left for the runtime/solver (no E1202 noise yet). No Z3.
    fn check_refinement_args(&mut self, fn_name: &str, args: &[Expr], node_path: &PathRef<'_>) {
        let Some(slots) = self.fn_param_refinements.get(fn_name).cloned() else {
            return;
        };
        self.check_refinement_slots(fn_name, &slots, args, node_path);
    }

    /// The constant-argument obligation of [`Self::check_refinement_args`]
    /// against `slots` (per-param refinement name): a named fn's, or a
    /// refined lambda's (checker-soundness-2 CS2-7).
    fn check_refinement_slots(
        &mut self,
        fn_name: &str,
        slots: &[Option<String>],
        args: &[Expr],
        node_path: &PathRef<'_>,
    ) {
        for (i, arg) in args.iter().enumerate() {
            let Some(Some(rname)) = slots.get(i) else {
                continue;
            };
            let Some(pred) = self.refinement_pred.get(rname).cloned() else {
                continue;
            };
            // The binder value: an i64 constant, or a string literal's length
            // (for `str_len(_)` predicates). Anything else is non-constant and
            // deferred (no obligation discharged here).
            let bound = if let Some(v) = const_eval_int(arg) {
                RefineVal::Int(v)
            } else if let Expr::Literal(crate::ast::Literal::Str(s)) = arg {
                RefineVal::Str(s.clone())
            } else {
                continue;
            };
            // Only a PROVABLY-false predicate is an error; satisfied or
            // not-statically-evaluable both defer (the latter to §4 / runtime).
            if self.eval_refinement_pred(&pred, &bound) == Some(false) {
                let file = self.file.clone();
                let span = self.current_span;
                let shown = match bound {
                    RefineVal::Int(v) => v.to_string(),
                    RefineVal::Float(f) => f.to_string(),
                    RefineVal::Str(s) => format!("{s:?}"),
                    RefineVal::Struct(_) => "the struct value".to_string(),
                };
                self.errors.push(
                    CheckError::new(
                        E1209,
                        format!(
                            "argument {i} of `{fn_name}` ({shown}) violates the refinement \
                             `{rname}` — the constant does not satisfy the type's predicate"
                        ),
                    )
                    .node(node_path.idx("arg", i))
                    .at(&file, 0, 0)
                    .with_span(span)
                    .fix(format!(
                        "pass a value that satisfies `{rname}`'s predicate, or change the \
                         parameter type"
                    )),
                );
            }
        }
    }

    /// checker-soundness-2 CS2-7: a lambda's per-param refinement name (as
    /// `fn_param_refinements` holds a fn's); `None` when no param is refined.
    fn lambda_refine_slots(
        &self,
        params: &[crate::ast::LambdaParam],
    ) -> Option<Vec<Option<String>>> {
        let slots: Vec<Option<String>> = params
            .iter()
            .map(|p| match &p.ty {
                Some(AxonType::Named(n)) if self.refinement_pred.contains_key(n) => Some(n.clone()),
                _ => None,
            })
            .collect();
        slots.iter().any(Option::is_some).then_some(slots)
    }

    /// checker-soundness-2 CS2-7: record, for each `let f = <lambda with
    /// refined params>` in `stmts`, the later calls that provably run it
    /// ([`calls_of_binding`]), so their constant arguments are checked.
    fn refined_lambda_calls_in(&mut self, stmts: &[Stmt]) {
        if self.refinement_pred.is_empty() {
            return;
        }
        for (i, s) in stmts.iter().enumerate() {
            let Expr::Let { name, value, .. } = &s.expr else {
                continue;
            };
            let Expr::Lambda { params, .. } = value.as_ref() else {
                continue;
            };
            let Some(slots) = self.lambda_refine_slots(params) else {
                continue;
            };
            let mut calls = Vec::new();
            calls_of_binding(name, &stmts[i + 1..], &mut calls);
            for c in calls {
                self.refined_lambda_calls
                    .insert(c as *const Expr as usize, (name.clone(), slots.clone()));
            }
        }
    }

    /// Phase 5 R03 — the return-site obligation. When the current function's
    /// return type is a named refinement and `ret_expr` is a compile-time
    /// constant, the predicate must hold for it (else E1209). Same soundness as
    /// the argument obligation: only a provably-false constant errors.
    fn check_return_refinement(&mut self, ret_expr: &Expr, node_path: &PathRef<'_>) {
        let Some(rname) = self.current_ret_refinement.clone() else {
            return;
        };
        let Some(pred) = self.refinement_pred.get(&rname).cloned() else {
            return;
        };
        let bound = if let Some(v) = const_eval_int(ret_expr) {
            RefineVal::Int(v)
        } else if let Expr::Literal(crate::ast::Literal::Str(s)) = ret_expr {
            RefineVal::Str(s.clone())
        } else {
            return;
        };
        if self.eval_refinement_pred(&pred, &bound) == Some(false) {
            let file = self.file.clone();
            let span = self.current_span;
            let shown = match bound {
                RefineVal::Int(v) => v.to_string(),
                RefineVal::Float(f) => f.to_string(),
                RefineVal::Str(s) => format!("{s:?}"),
                RefineVal::Struct(_) => "the struct value".to_string(),
            };
            self.errors.push(
                CheckError::new(
                    E1209,
                    format!(
                        "the returned constant ({shown}) violates the refinement return type \
                         `{rname}` — it does not satisfy the type's predicate"
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(span)
                .fix(format!(
                    "return a value that satisfies `{rname}`'s predicate, or change the return type"
                )),
            );
        }
    }

    /// Phase 5 — the let-binding refinement obligation. A `let p: T = <value>`
    /// whose annotation `T` is a refinement, with a CONSTANT value, must satisfy
    /// the predicate (else E1209). Mirrors `check_return_refinement`; a
    /// non-constant value defers to the runtime check. Only a provably-false
    /// constant errors (sound). No-op when the annotation isn't a refinement.
    fn check_let_refinement(
        &mut self,
        annot: &Option<AxonType>,
        name: &str,
        value: &Expr,
        node_path: &PathRef<'_>,
    ) {
        let Some(AxonType::Named(rname)) = annot else {
            return;
        };
        let Some(pred) = self.refinement_pred.get(rname).cloned() else {
            return;
        };
        let bound = if let Some(v) = const_eval_int(value) {
            RefineVal::Int(v)
        } else if let Expr::Literal(crate::ast::Literal::Str(s)) = value {
            RefineVal::Str(s.clone())
        } else {
            return;
        };
        if self.eval_refinement_pred(&pred, &bound) == Some(false) {
            let file = self.file.clone();
            let span = self.current_span;
            let shown = match bound {
                RefineVal::Int(v) => v.to_string(),
                RefineVal::Float(f) => f.to_string(),
                RefineVal::Str(s) => format!("{s:?}"),
                RefineVal::Struct(_) => "the struct value".to_string(),
            };
            self.errors.push(
                CheckError::new(
                    E1209,
                    format!(
                        "the value bound to `{name}` ({shown}) violates the refinement `{rname}` \
                         — it does not satisfy the type's predicate"
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(span)
                .fix(format!(
                    "bind a value that satisfies `{rname}`'s predicate, or change the annotation"
                )),
            );
        }
    }

    /// Phase 5 R04 — the struct-construction obligation. A constant value
    /// assigned to a refinement-typed field must satisfy the predicate (E1209).
    fn check_field_refinement(
        &mut self,
        rname: &str,
        fname: &str,
        struct_name: &str,
        fexpr: &Expr,
        node_path: &PathRef<'_>,
    ) {
        let Some(pred) = self.refinement_pred.get(rname).cloned() else {
            return;
        };
        let bound = if let Some(v) = const_eval_int(fexpr) {
            RefineVal::Int(v)
        } else if let Expr::Literal(crate::ast::Literal::Str(s)) = fexpr {
            RefineVal::Str(s.clone())
        } else {
            return;
        };
        if self.eval_refinement_pred(&pred, &bound) == Some(false) {
            let file = self.file.clone();
            let span = self.current_span;
            let shown = match bound {
                RefineVal::Int(v) => v.to_string(),
                RefineVal::Float(f) => f.to_string(),
                RefineVal::Str(s) => format!("{s:?}"),
                RefineVal::Struct(_) => "the struct value".to_string(),
            };
            self.errors.push(
                CheckError::new(
                    E1209,
                    format!(
                        "field `{fname}` of `{struct_name}` is set to {shown}, which violates its \
                         refinement type `{rname}` — the constant does not satisfy the predicate"
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(span)
                .fix(format!(
                    "set `{fname}` to a value that satisfies `{rname}`'s predicate"
                )),
            );
        }
    }

    /// Evaluate a refinement predicate with the binder `_` bound to a constant
    /// value. Supports the Phase-5 predicate subset over constants: integer
    /// arithmetic, comparisons, `&&`/`||`/`!`, `str_len`/`str_eq`, and CALLS into
    /// `@[pure]` functions (depth ≤ 4 — the body is inlined with its parameters
    /// bound to the evaluated arguments). Returns `None` when the predicate uses
    /// a form this evaluator can't fold (the obligation is then deferred).
    fn eval_refinement_pred(&self, pred: &Expr, bound: &RefineVal) -> Option<bool> {
        let mut env = HashMap::new();
        env.insert("_".to_string(), bound.clone());
        self.eval_pred_bool(pred, &env, 0)
    }

    fn eval_pred_bool(
        &self,
        e: &Expr,
        env: &HashMap<String, RefineVal>,
        depth: u32,
    ) -> Option<bool> {
        use crate::ast::BinOp;
        match e {
            Expr::Literal(crate::ast::Literal::Bool(v)) => Some(*v),
            Expr::UnaryOp {
                op: crate::ast::UnaryOp::Not,
                operand,
            } => Some(!self.eval_pred_bool(operand, env, depth)?),
            Expr::Call { callee, args, .. } => {
                if let Expr::Ident(fname) = callee.as_ref() {
                    // `str_eq(x, "lit")` — equality of a bound string vs a literal.
                    if fname == "str_eq" && args.len() == 2 {
                        let l = self.eval_pred_str(&args[0], env);
                        let r = self.eval_pred_str(&args[1], env);
                        if let (Some(a), Some(b)) = (l, r) {
                            return Some(a == b);
                        }
                        return None;
                    }
                    // A call into a @[pure] fn returning bool — inline its body
                    // (depth ≤ 4), binding params to the evaluated args.
                    if let Some(v) = self.eval_pure_call_bool(fname, args, env, depth) {
                        return Some(v);
                    }
                }
                None
            }
            Expr::BinOp { op, left, right } => match op {
                BinOp::And => Some(
                    self.eval_pred_bool(left, env, depth)?
                        && self.eval_pred_bool(right, env, depth)?,
                ),
                BinOp::Or => Some(
                    self.eval_pred_bool(left, env, depth)?
                        || self.eval_pred_bool(right, env, depth)?,
                ),
                BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq => {
                    // Try integer comparison first; fall back to float (Phase 13
                    // distribution moment predicates produce f64 values).
                    if let (Some(l), Some(r)) = (
                        self.eval_pred_int(left, env, depth),
                        self.eval_pred_int(right, env, depth),
                    ) {
                        return Some(match op {
                            BinOp::Eq => l == r,
                            BinOp::NotEq => l != r,
                            BinOp::Lt => l < r,
                            BinOp::Gt => l > r,
                            BinOp::LtEq => l <= r,
                            BinOp::GtEq => l >= r,
                            _ => unreachable!(),
                        });
                    }
                    if let (Some(l), Some(r)) = (
                        self.eval_pred_f64(left, env, depth),
                        self.eval_pred_f64(right, env, depth),
                    ) {
                        return Some(match op {
                            BinOp::Eq => (l - r).abs() < f64::EPSILON,
                            BinOp::NotEq => (l - r).abs() >= f64::EPSILON,
                            BinOp::Lt => l < r,
                            BinOp::Gt => l > r,
                            BinOp::LtEq => l <= r,
                            BinOp::GtEq => l >= r,
                            _ => unreachable!(),
                        });
                    }
                    None
                }
                _ => None,
            },
            // A pure-fn body may be a single `if c { a } else { b }` returning bool.
            Expr::If { cond, then, else_ } => {
                let c = self.eval_pred_bool(cond, env, depth)?;
                if c {
                    self.eval_pred_bool(then, env, depth)
                } else {
                    self.eval_pred_bool(else_.as_ref()?, env, depth)
                }
            }
            Expr::Block(stmts) => {
                // A pure-fn body block: evaluate to its tail expression.
                self.eval_pred_bool(&stmts.last()?.expr, env, depth)
            }
            // A bare bool identifier isn't representable in RefineVal (int/str
            // only) — defer rather than guess.
            _ => None,
        }
    }

    /// Resolve a predicate sub-expression to a string (a bound str var or a
    /// string literal).
    fn eval_pred_str(&self, e: &Expr, env: &HashMap<String, RefineVal>) -> Option<String> {
        match e {
            Expr::Ident(n) => match env.get(n)? {
                RefineVal::Str(s) => Some(s.clone()),
                _ => None,
            },
            Expr::Literal(crate::ast::Literal::Str(s)) => Some(s.clone()),
            _ => None,
        }
    }

    /// Inline a `@[pure]` function call that returns bool, binding its params to
    /// the evaluated arguments. Depth-bounded (≤ 4) so a recursive/expensive
    /// predicate can't blow the checker; returns `None` past the limit (defer).
    fn eval_pure_call_bool(
        &self,
        fname: &str,
        args: &[Expr],
        env: &HashMap<String, RefineVal>,
        depth: u32,
    ) -> Option<bool> {
        if depth >= 4 {
            return None;
        }
        let (params, body) = self.pure_fn_defs.get(fname)?;
        if params.len() != args.len() {
            return None;
        }
        let mut new_env = HashMap::new();
        for (p, a) in params.iter().zip(args.iter()) {
            // Each arg must evaluate to an int (the only param kind a constant
            // predicate can pass through today) — str-param pure fns defer.
            let v = self.eval_pred_int(a, env, depth)?;
            new_env.insert(p.clone(), RefineVal::Int(v));
        }
        self.eval_pred_bool(body, &new_env, depth + 1)
    }

    /// Evaluate an integer-valued sub-expression of a predicate.
    fn eval_pred_int(&self, e: &Expr, env: &HashMap<String, RefineVal>, depth: u32) -> Option<i64> {
        use crate::ast::{BinOp, Literal, UnaryOp};
        match e {
            // A bound variable (`_` or a pure-fn param) → its integer value.
            Expr::Ident(n) => match env.get(n)? {
                RefineVal::Int(v) => Some(*v),
                _ => None,
            },
            // Field projection `_.field` (or `x.field`) → the struct binder's
            // integer field. Supports a whole-struct refinement `_.lo <= _.hi`.
            Expr::FieldAccess { receiver, field } => {
                if let Expr::Ident(n) = receiver.as_ref() {
                    if let RefineVal::Struct(fields) = env.get(n)? {
                        if let RefineVal::Int(v) = fields.get(field)? {
                            return Some(*v);
                        }
                    }
                }
                None
            }
            // `str_len(x)` → the bound string's char count.
            Expr::Call { callee, args, .. } => {
                if let Expr::Ident(fname) = callee.as_ref() {
                    if fname == "str_len" && args.len() == 1 {
                        if let Some(s) = self.eval_pred_str(&args[0], env) {
                            return Some(s.chars().count() as i64);
                        }
                    }
                    // A @[pure] fn returning i64, inlined.
                    if let Some(v) = self.eval_pure_call_int(fname, args, env, depth) {
                        return Some(v);
                    }
                }
                None
            }
            Expr::Literal(Literal::Int(n)) => Some(*n),
            Expr::UnaryOp {
                op: UnaryOp::Neg,
                operand,
            } => self.eval_pred_int(operand, env, depth)?.checked_neg(),
            Expr::If { cond, then, else_ } => {
                if self.eval_pred_bool(cond, env, depth)? {
                    self.eval_pred_int(then, env, depth)
                } else {
                    self.eval_pred_int(else_.as_ref()?, env, depth)
                }
            }
            Expr::Block(stmts) => self.eval_pred_int(&stmts.last()?.expr, env, depth),
            Expr::BinOp { op, left, right } => {
                let l = self.eval_pred_int(left, env, depth)?;
                let r = self.eval_pred_int(right, env, depth)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div if r != 0 => l.checked_div(r),
                    BinOp::Rem if r != 0 => l.checked_rem(r),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Inline a `@[pure]` function call that returns i64, binding params to the
    /// evaluated int arguments. Depth-bounded (≤ 4).
    fn eval_pure_call_int(
        &self,
        fname: &str,
        args: &[Expr],
        env: &HashMap<String, RefineVal>,
        depth: u32,
    ) -> Option<i64> {
        if depth >= 4 {
            return None;
        }
        let (params, body) = self.pure_fn_defs.get(fname)?;
        if params.len() != args.len() {
            return None;
        }
        let mut new_env = HashMap::new();
        for (p, a) in params.iter().zip(args.iter()) {
            let v = self.eval_pred_int(a, env, depth)?;
            new_env.insert(p.clone(), RefineVal::Int(v));
        }
        self.eval_pred_int(body, &new_env, depth + 1)
    }

    /// Phase 13 Slice 2: Evaluate a float-valued sub-expression of a predicate.
    /// Recognises float literals, bound Float/Int variables, distribution moment
    /// expressions `E[dist]` / `Var[dist]`, probability expressions `P(dist op k)`,
    /// and float arithmetic — all closed-form for constant distribution parameters.
    fn eval_pred_f64(&self, e: &Expr, env: &HashMap<String, RefineVal>, depth: u32) -> Option<f64> {
        use crate::ast::{BinOp, Literal};
        match e {
            Expr::Literal(Literal::Float(f)) => Some(*f),
            Expr::Literal(Literal::Int(n)) => Some(*n as f64),
            Expr::Ident(n) => match env.get(n)? {
                RefineVal::Float(f) => Some(*f),
                RefineVal::Int(n) => Some(*n as f64),
                _ => None,
            },
            // E[dist] / Var[dist] — index notation for distribution moments
            Expr::Index { receiver, index } => {
                if let Expr::Ident(tag) = receiver.as_ref() {
                    if matches!(tag.as_str(), "E" | "Var") {
                        let dist_rv = self.eval_pred_dist(index, env, depth)?;
                        return checker_dist_moment(tag, &dist_rv);
                    }
                }
                None
            }
            // P(dist op k) — tail probability
            Expr::Call { callee, args, .. } => {
                if let Expr::Ident(name) = callee.as_ref() {
                    if name == "P" && args.len() == 1 {
                        if let Expr::BinOp { op, left, right } = &args[0] {
                            let dist_rv = self.eval_pred_dist(left, env, depth)?;
                            let k = self.eval_pred_f64(right, env, depth)?;
                            let cdf = checker_dist_cdf(&dist_rv, k)?;
                            return Some(match op {
                                BinOp::LtEq | BinOp::Lt => cdf,
                                BinOp::Gt | BinOp::GtEq => 1.0 - cdf,
                                _ => return None,
                            });
                        }
                    }
                }
                None
            }
            Expr::BinOp { op, left, right } => {
                let l = self.eval_pred_f64(left, env, depth)?;
                let r = self.eval_pred_f64(right, env, depth)?;
                match op {
                    BinOp::Add => Some(l + r),
                    BinOp::Sub => Some(l - r),
                    BinOp::Mul => Some(l * r),
                    BinOp::Div if r != 0.0 => Some(l / r),
                    _ => None,
                }
            }
            Expr::UnaryOp {
                op: crate::ast::UnaryOp::Neg,
                operand,
            } => Some(-self.eval_pred_f64(operand, env, depth)?),
            _ => None,
        }
    }

    /// Evaluate a distribution-valued sub-expression in a predicate context.
    /// Returns a struct-like map of field name → RefineVal suitable for
    /// `checker_dist_moment` / `checker_dist_cdf`.
    fn eval_pred_dist(
        &self,
        e: &Expr,
        env: &HashMap<String, RefineVal>,
        depth: u32,
    ) -> Option<HashMap<String, f64>> {
        match e {
            Expr::Ident(n) => {
                if let RefineVal::Struct(fields) = env.get(n)? {
                    let mut out = HashMap::new();
                    for (k, v) in fields {
                        if let Some(f) = refine_val_to_f64(v) {
                            out.insert(k.clone(), f);
                        }
                    }
                    Some(out)
                } else {
                    None
                }
            }
            // Constant struct literal in a predicate (unlikely but correct)
            Expr::StructLit { fields, .. } => {
                let mut out = HashMap::new();
                for (k, v) in fields {
                    if let Some(f) = self.eval_pred_f64(v, env, depth) {
                        out.insert(k.clone(), f);
                    }
                }
                if out.is_empty() {
                    None
                } else {
                    Some(out)
                }
            }
            _ => None,
        }
    }

    /// Phase 5: replace any named-refinement type with its erased base, at
    /// every nesting depth (a refinement resolves to `Struct(name)` via
    /// `axon_type_to_type`; swap it for the registered base). Idempotent for
    /// non-refinement types.
    fn resolve_refinements(&self, ty: Type) -> Type {
        ty.map_leaves(&mut |leaf| {
            let base = match &leaf {
                Type::Struct(n) | Type::Deferred(n) => self.refinement_base.get(n),
                _ => None,
            };
            base.cloned().unwrap_or(leaf)
        })
    }

    /// Phase 5 §2 — enforce `@[pure]` (P01/P02/P04). Walks the body of a
    /// `@[pure]` function and emits E1207 for any operation that is not
    /// referentially transparent: a call to an impure builtin or to a non-pure
    /// user function (P01/P04), `spawn`/channel ops, or a `?`-less side effect.
    /// `@[pure]` propagates one way (P05): a non-pure fn may call a pure one, but
    /// not the reverse — checked here because `pure_fns` is fully populated.
    fn check_purity(&mut self, f: &FnDef) {
        let span = f.span;
        let fname = f.name.clone();
        // `@[pure]` IS the empty effect row (Phase 5 §2 / Phase 6 E06). Declaring
        // both `@[pure]` AND a non-empty `| {…}` row is a direct contradiction —
        // the attribute promises no effects while the row claims some. Flag it so
        // the two annotations can't silently disagree.
        if let Some(row) = &f.effect_row {
            if !row.effects.is_empty() {
                let effs = row.effects.join(", ");
                let file = self.file.clone();
                self.errors.push(
                    CheckError::new(
                        E1207,
                        format!(
                            "`@[pure]` function `{fname}` also declares the effect row \
                             `| {{{effs}}}` — `@[pure]` means the EMPTY effect row, so it \
                             cannot also claim effects"
                        ),
                    )
                    .at(&file, 0, 0)
                    .with_span(span)
                    .fix(format!(
                        "drop the `@[pure]` attribute (keep `| {{{effs}}}`), or drop the \
                         `| {{{effs}}}` row (keep `@[pure]`) — not both"
                    )),
                );
            }
        }
        let mut violations: Vec<(String, &'static str)> = Vec::new();
        Self::collect_purity_violations(&f.body, &self.pure_fns, &mut violations);
        // AX-25: a non-`@[pure]` user fn named as a VALUE (`arr_map(xs, g)`,
        // `let h = g`) is called through that value — by a pure builtin, or by
        // this fn — so it is the same violation as calling it directly.
        for n in crate::ast::value_position_idents(&f.body) {
            if self.is_user_fn_name(&n) && !self.pure_fns.contains(&n) {
                violations.push((n, "non-pure function"));
            }
        }
        // Also flag `x.m()` where method `m` is impure — collect_purity_violations
        // only inspects Ident callees, so an impure METHOD call slipped through
        // (the MethodCall-vs-Call gap). A pure getter is not in
        // impure_method_names, so it stays callable (no false positive).
        if !self.impure_method_names.is_empty() {
            Self::collect_impure_method_calls(&f.body, &self.impure_method_names, &mut violations);
        }
        for (callee, kind) in violations {
            let file = self.file.clone();
            self.errors.push(
                CheckError::new(
                    E1207,
                    format!(
                        "`@[pure]` function `{fname}` performs an impure operation: {kind} `{callee}` \
                         — a pure function may only call other `@[pure]` functions and pure builtins"
                    ),
                )
                .at(&file, 0, 0)
                .with_span(span)
                .fix(format!(
                    "remove the `@[pure]` attribute from `{fname}`, or replace `{callee}` with a pure \
                     equivalent (no I/O, AI, channels, randomness, time, or mutation)"
                )),
            );
        }
    }

    /// R17 Slice 3 (E1704): compute the set of user-fn names that (transitively)
    /// allocate on the heap. A fn allocates if it directly calls a
    /// heap-allocating builtin, builds an interpolated string (`FmtStr`), or
    /// calls an already-known-allocating user fn. Iterated to a fixpoint so the
    /// transitive case is closed (an allocator hidden behind an un-annotated
    /// helper still propagates up). Mirrors `transitive_builtin_effects`.
    fn compute_allocating_fns(program: &Program) -> HashSet<String> {
        // Map fn-name → set of called user-fn names + a "directly allocates" bit.
        let mut direct: HashMap<String, (bool, Vec<String>)> = HashMap::new();
        for item in &program.items {
            match item {
                Item::FnDef(f) => {
                    direct.insert(f.name.clone(), Self::scan_allocation(&f.body));
                }
                Item::ImplBlock(blk) => {
                    for m in &blk.methods {
                        // Methods dispatch via MethodCall, not by bare name; we
                        // index them by their own name for the direct-alloc bit.
                        direct.insert(m.name.clone(), Self::scan_allocation(&m.body));
                    }
                }
                _ => {}
            }
        }
        let mut allocating: HashSet<String> = HashSet::new();
        // Seed with fns that directly allocate.
        for (name, (d, _)) in &direct {
            if *d {
                allocating.insert(name.clone());
            }
        }
        // Propagate: a fn calling a known-allocating user fn also allocates.
        loop {
            let mut changed = false;
            for (name, (_, calls)) in &direct {
                if allocating.contains(name) {
                    continue;
                }
                if calls.iter().any(|c| allocating.contains(c)) {
                    allocating.insert(name.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        allocating
    }

    /// Scan a fn body for direct allocation. Returns `(directly_allocates,
    /// called_user_fn_names)`. "Directly allocates" = calls a heap-allocating
    /// builtin or evaluates an interpolated `FmtStr`. Called user-fn names are
    /// the Ident callees that are NOT builtins (resolved transitively by the
    /// fixpoint in `compute_allocating_fns`).
    fn scan_allocation(body: &Expr) -> (bool, Vec<String>) {
        let mut allocates = false;
        let mut calls: Vec<String> = Vec::new();
        Self::scan_allocation_rec(body, &mut allocates, &mut calls);
        // AX-25: a fn named as a VALUE can be called through it — an edge too.
        calls.extend(
            crate::ast::value_position_idents(body)
                .into_iter()
                .filter(|n| !crate::builtins::is_known_builtin(n)),
        );
        (allocates, calls)
    }

    fn scan_allocation_rec(expr: &Expr, allocates: &mut bool, calls: &mut Vec<String>) {
        match expr {
            // An interpolated string materialises a fresh heap str via concat.
            // A single literal segment (no interpolation) does NOT allocate at
            // runtime — it is a static str — so only flag genuine interpolation
            // (≥1 Expr part).
            Expr::FmtStr { parts } if parts.iter().any(|p| matches!(p, FmtPart::Expr(_))) => {
                *allocates = true;
            }
            Expr::Call { callee, .. } => {
                if let Expr::Ident(name) = callee.as_ref() {
                    if crate::builtins::is_heap_allocating_builtin(name) {
                        *allocates = true;
                    } else if !crate::builtins::is_known_builtin(name) {
                        calls.push(name.clone());
                    }
                }
            }
            _ => {}
        }
        Self::for_each_child(expr, &mut |c| {
            Self::scan_allocation_rec(c, allocates, calls)
        });
    }

    /// R17 Slice 3 (E1704): a `@[no_alloc]` fn must not reach a heap allocation.
    /// Emit E1704 naming the first allocating builtin / interpolation / helper.
    fn check_no_alloc(&mut self, f: &FnDef, allocating_fns: &HashSet<String>) {
        let span = f.span;
        let fname = f.name.clone();
        let mut violations: Vec<(String, &'static str)> = Vec::new();
        Self::collect_no_alloc_violations(&f.body, allocating_fns, &mut violations);
        // AX-25: an allocating fn named as a VALUE is called through it.
        for n in crate::ast::value_position_idents(&f.body) {
            if allocating_fns.contains(&n) {
                violations.push((n, "allocating function"));
            }
        }
        for (callee, kind) in violations {
            let file = self.file.clone();
            self.errors.push(
                CheckError::new(
                    E1704,
                    format!(
                        "`@[no_alloc]` function `{fname}` reaches a heap allocation: {kind} `{callee}` \
                         — an ISR / early-boot fn must be allocation-free"
                    ),
                )
                .at(&file, 0, 0)
                .with_span(span)
                .fix(format!(
                    "remove `@[no_alloc]` from `{fname}`, or eliminate `{callee}` (avoid str/array/dict \
                     construction and string interpolation; use fixed scalars / volatile MMIO)"
                )),
            );
        }
    }

    /// R23 eBPF: a fn is treated as `@[total]` if it is explicitly annotated
    /// `@[total]` OR it is a `@[bpf]` program (BPF programs are bounded by
    /// construction — the verifier rejects unbounded loops, so Axon enforces
    /// `@[total]` up front to refuse them BEFORE codegen).
    fn fn_is_total(f: &FnDef) -> bool {
        f.attrs.iter().any(|a| a.name == "total" || a.name == "bpf")
    }

    /// R23 eBPF: a fn is treated as `@[no_alloc]` if explicitly annotated OR it
    /// is a `@[bpf]` program (eBPF has no heap, so `@[bpf]` implies `@[no_alloc]`).
    fn fn_is_no_alloc(f: &FnDef) -> bool {
        f.attrs
            .iter()
            .any(|a| a.name == "no_alloc" || a.name == "bpf")
    }

    /// R23 eBPF: validate each `@[bpf(kind: K)]` program — the kind is one of the
    /// supported program types (E2302), and every BPF helper it calls is on the
    /// capability allowlist (E2300). The allowlist check is the novelty: an
    /// un-granted helper is refused at CHECK TIME with a clean Axon error, never
    /// at kernel load time. (`@[total]`/`@[no_alloc]` are auto-implied and
    /// enforced by the existing E1208/E1704 gates via `fn_is_total`/`fn_is_no_alloc`.)
    fn check_bpf_programs(&mut self, program: &Program) {
        for item in &program.items {
            let Item::FnDef(f) = item else { continue };
            let Some(bpf_attr) = f.attrs.iter().find(|a| a.name == "bpf") else {
                continue;
            };
            // Validate the program kind (default socket_filter if unspecified).
            let kind = bpf_attr
                .args
                .iter()
                .find_map(|a| {
                    a.strip_prefix("kind:")
                        .map(|s| s.trim().to_string())
                        .or_else(|| {
                            // bare arg form `@[bpf(xdp)]`
                            if !a.contains(':') {
                                Some(a.trim().to_string())
                            } else {
                                None
                            }
                        })
                })
                .unwrap_or_else(|| "socket_filter".to_string());
            if crate::builtins::bpf_kind_section(&kind).is_none() {
                let file = self.file.clone();
                self.errors.push(
                    CheckError::new(
                        E2302,
                        format!(
                            "unknown `@[bpf]` kind `{kind}`; supported: socket_filter, xdp, \
                             tracepoint, kprobe"
                        ),
                    )
                    .at(&file, 0, 0)
                    .with_span(f.span),
                );
            }
            // Every called builtin whose name starts with `bpf_` must be on the
            // capability allowlist. A non-allowlisted `bpf_*` helper is E2300.
            let mut bad_helpers: Vec<String> = Vec::new();
            Self::collect_bad_bpf_helpers(&f.body, &mut bad_helpers);
            for helper in bad_helpers {
                let file = self.file.clone();
                let allowed = crate::builtins::BPF_HELPER_BUILTINS.join(", ");
                self.errors.push(
                    CheckError::new(
                        E2300,
                        format!(
                            "BPF helper `{helper}` is not in the Axon capability allowlist; \
                             allowed: {allowed}"
                        ),
                    )
                    .at(&file, 0, 0)
                    .with_span(f.span)
                    .fix(format!(
                        "remove the call to `{helper}`, or add it to the BPF capability allowlist \
                         (BPF_HELPER_BUILTINS) with its helper id"
                    )),
                );
            }
        }
    }

    /// Collect calls in `expr` to a `bpf_*`-named function that is NOT on the
    /// allowlist (E2300). A `bpf_*` name that is not a known builtin at all is
    /// still flagged — it cannot be lowered to a verifiable BPF helper.
    fn collect_bad_bpf_helpers(expr: &Expr, out: &mut Vec<String>) {
        if let Expr::Call { callee, .. } = expr {
            if let Expr::Ident(name) = callee.as_ref() {
                if name.starts_with("bpf_") && !crate::builtins::is_bpf_helper(name) {
                    out.push(name.clone());
                }
            }
        }
        Self::for_each_child(expr, &mut |c| Self::collect_bad_bpf_helpers(c, out));
    }

    /// Collect heap-allocation sites inside a `@[no_alloc]` body: allocating
    /// builtin calls, interpolated `FmtStr`, and calls to (transitively)
    /// allocating user fns.
    fn collect_no_alloc_violations(
        expr: &Expr,
        allocating_fns: &HashSet<String>,
        out: &mut Vec<(String, &'static str)>,
    ) {
        match expr {
            Expr::FmtStr { parts } if parts.iter().any(|p| matches!(p, FmtPart::Expr(_))) => {
                out.push(("string interpolation".to_string(), "heap"));
            }
            Expr::Call { callee, .. } => {
                if let Expr::Ident(name) = callee.as_ref() {
                    if crate::builtins::is_heap_allocating_builtin(name) {
                        out.push((name.clone(), "allocating builtin"));
                    } else if allocating_fns.contains(name) {
                        out.push((name.clone(), "allocating function"));
                    }
                }
            }
            _ => {}
        }
        Self::for_each_child(expr, &mut |c| {
            Self::collect_no_alloc_violations(c, allocating_fns, out)
        });
    }

    /// R24 TEE (E1810): a NON-`@[enclave]` fn body may not call `tee_unseal`.
    /// `tee_unseal` is the in-enclave Secret-declassification primitive — it is
    /// the boundary where data you "can't read" outside the TEE becomes readable.
    /// Unsealing OUTSIDE the enclave region defeats the whole point, so the
    /// checker refuses it. Emits one E1810 per `tee_unseal` call site, naming the
    /// enclosing fn and pointing the author at `@[enclave]`.
    fn check_enclave_unseal(&mut self, fname: &str, body: &Expr, span: crate::span::Span) {
        let mut sites: usize = 0;
        Self::count_tee_unseal(body, &mut sites);
        for _ in 0..sites {
            let file = self.file.clone();
            self.errors.push(
                CheckError::new(
                    E1810,
                    format!(
                        "`tee_unseal` (Secret declassification) called from `{fname}`, which is not \
                         an `@[enclave]` function — a sealed Secret may only be unsealed INSIDE the \
                         trusted execution environment"
                    ),
                )
                .at(&file, 0, 0)
                .with_span(span)
                .fix(format!(
                    "annotate `{fname}` with `@[enclave]` so the unseal runs in-enclave, or move the \
                     `tee_unseal` call into an `@[enclave]` fn and pass the unsealed value out as a \
                     non-Secret result (the TEE boundary is the declassification point)"
                )),
            );
        }
    }

    /// Count direct `tee_unseal(...)` call sites in an expression tree. Lexical
    /// by design: a `tee_unseal` reached through a helper still trips E1810 on the
    /// HELPER (which must itself be `@[enclave]`), so there is no laundering path.
    fn count_tee_unseal(expr: &Expr, count: &mut usize) {
        if let Expr::Call { callee, .. } = expr {
            if let Expr::Ident(name) = callee.as_ref() {
                if name == "tee_unseal" {
                    *count += 1;
                }
            }
        }
        Self::for_each_child(expr, &mut |c| Self::count_tee_unseal(c, count));
    }

    /// Collect `x.m()` MethodCalls whose method name is in `impure_methods`
    /// (their impl body is impure). Pushed as ("m", "impure method") so the
    /// E1207 message reads uniformly with the Ident-call violations.
    fn collect_impure_method_calls(
        expr: &Expr,
        impure_methods: &HashSet<String>,
        out: &mut Vec<(String, &'static str)>,
    ) {
        if let Expr::MethodCall { method, .. } = expr {
            if impure_methods.contains(method) {
                out.push((method.clone(), "impure method"));
            }
        }
        Self::for_each_child(expr, &mut |c| {
            Self::collect_impure_method_calls(c, impure_methods, out)
        });
    }

    /// Phase 5/6: a refinement predicate must be PURE — it is a static,
    /// deterministic contract, so an impure builtin in it (now_ms, random_i64,
    /// I/O, AI, channels, …) makes the refinement non-deterministic and
    /// meaningless. Reject any impure builtin used in `pred` with E1209, naming
    /// the offending builtin. CS2-8: when the predicate calls none directly,
    /// it is walked with the capabilities reach walker, so an effect behind a
    /// user fn, a method or a type hook (`Time` included), and a call nothing
    /// can classify (`reach.unknown`), is E1209 too.
    fn reject_impure_refinement<'p>(
        &mut self,
        pred: &'p Expr,
        refine_name: &str,
        walker: &crate::capabilities::RefinementWalker<'p>,
        span: crate::span::Span,
    ) {
        let mut violations: Vec<(String, &'static str)> = Vec::new();
        Self::collect_purity_violations(pred, &HashSet::new(), &mut violations);
        let mut shallow = false;
        for (callee, kind) in violations {
            if kind == "impure builtin" {
                shallow = true;
                let file = self.file.clone();
                self.errors.push(
                    CheckError::new(
                        E1209,
                        format!(
                            "refinement `{refine_name}` uses the impure builtin `{callee}` — a \
                             refinement predicate must be pure (deterministic), so it may not call \
                             I/O, AI, time, randomness, or channel builtins"
                        ),
                    )
                    .at(&file, 0, 0)
                    .with_span(span)
                    .fix(format!(
                        "remove `{callee}` from the predicate; a refinement must depend only on \
                         the value `_` and pure computation"
                    )),
                );
            }
        }
        if shallow {
            return;
        }
        let reach = walker.reach(pred);
        let effectful = !reach.capabilities.is_empty() || !reach.effects.is_empty();
        if !effectful && !reach.unknown {
            return;
        }
        let mut helpers: Vec<String> = Vec::new();
        crate::ast::walk_expr(pred, &mut |e| {
            if let Expr::Ident(n) = e {
                if self.is_user_fn_name(n) && !helpers.contains(n) {
                    helpers.push(n.clone());
                }
            }
        });
        let through = if helpers.is_empty() {
            "a method or a type it checks".to_string()
        } else {
            helpers
                .iter()
                .map(|h| format!("`{h}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let what = if effectful {
            let labels: Vec<&str> = reach
                .capabilities
                .iter()
                .chain(reach.effects.iter())
                .map(String::as_str)
                .collect();
            let names: Vec<String> = reach.builtins.iter().map(|b| format!("`{b}`")).collect();
            format!("{} ({})", names.join(", "), labels.join(", "))
        } else {
            "a call nothing can classify (a function named at runtime, a fn value, or inline \
             assembly)"
                .to_string()
        };
        let file = self.file.clone();
        self.errors.push(
            CheckError::new(
                E1209,
                format!(
                    "refinement `{refine_name}` reaches {what} through {through}; a refinement \
                     predicate must be pure (deterministic), so nothing it calls may do I/O, AI, \
                     time, randomness or channel work"
                ),
            )
            .at(&file, 0, 0)
            .with_span(span)
            .fix(format!(
                "make the predicate of `{refine_name}` depend only on the value `_` and pure \
                 computation: move the effect out of {through}"
            )),
        );
    }

    /// Recursively collect impure operations inside a `@[pure]` function body.
    /// `(name, kind)` where kind ∈ {"impure builtin", "non-pure function",
    /// "concurrency primitive"}.
    fn collect_purity_violations(
        expr: &Expr,
        pure_fns: &HashSet<String>,
        out: &mut Vec<(String, &'static str)>,
    ) {
        match expr {
            Expr::Call { callee, args, .. } => {
                if let Expr::Ident(name) = callee.as_ref() {
                    if crate::builtins::is_impure_builtin(name) {
                        out.push((name.clone(), "impure builtin"));
                    } else if crate::builtins::is_known_builtin(name) {
                        // a pure (or pure-allowlisted) builtin — fine.
                    } else if !pure_fns.contains(name) {
                        // A user function not marked `@[pure]` (P01). Unknown
                        // names are left to E0001; here we only flag a resolved
                        // user fn that exists but lacks `@[pure]`.
                        out.push((name.clone(), "non-pure function"));
                    }
                }
                Self::collect_purity_violations(callee, pure_fns, out);
                for a in args {
                    Self::collect_purity_violations(a, pure_fns, out);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                Self::collect_purity_violations(receiver, pure_fns, out);
                for a in args {
                    Self::collect_purity_violations(a, pure_fns, out);
                }
            }
            Expr::Spawn(inner) => {
                out.push(("spawn".to_string(), "concurrency primitive"));
                Self::collect_purity_violations(inner, pure_fns, out);
            }
            Expr::Select(_) => {
                out.push(("select".to_string(), "concurrency primitive"));
            }
            // Structural recursion over every child-bearing variant.
            Expr::Block(stmts) => {
                for s in stmts {
                    Self::collect_purity_violations(&s.expr, pure_fns, out);
                }
            }
            Expr::WithHandler { handler, body } => {
                if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                    for arm in arms.iter().chain(return_arm.as_deref()) {
                        Self::collect_purity_violations(&arm.body, pure_fns, out);
                    }
                }
                Self::collect_purity_violations(body, pure_fns, out);
            }
            Expr::Let { value, .. } | Expr::Own { value, .. } | Expr::RefBind { value, .. } => {
                Self::collect_purity_violations(value, pure_fns, out);
            }
            Expr::BinOp { left, right, .. } => {
                Self::collect_purity_violations(left, pure_fns, out);
                Self::collect_purity_violations(right, pure_fns, out);
            }
            Expr::UnaryOp { operand, .. } | Expr::Question(operand) | Expr::Comptime(operand) => {
                Self::collect_purity_violations(operand, pure_fns, out);
            }
            Expr::Match { subject, arms } => {
                Self::collect_purity_violations(subject, pure_fns, out);
                for arm in arms {
                    Self::collect_purity_violations(&arm.body, pure_fns, out);
                }
            }
            Expr::If { cond, then, else_ } => {
                Self::collect_purity_violations(cond, pure_fns, out);
                Self::collect_purity_violations(then, pure_fns, out);
                if let Some(e) = else_ {
                    Self::collect_purity_violations(e, pure_fns, out);
                }
            }
            Expr::Return(Some(inner)) => Self::collect_purity_violations(inner, pure_fns, out),
            Expr::FieldAccess { receiver, .. } => {
                Self::collect_purity_violations(receiver, pure_fns, out)
            }
            Expr::Index { receiver, index } => {
                Self::collect_purity_violations(receiver, pure_fns, out);
                Self::collect_purity_violations(index, pure_fns, out);
            }
            Expr::Tuple(es) | Expr::Array(es) => {
                for e in es {
                    Self::collect_purity_violations(e, pure_fns, out);
                }
            }
            Expr::Ok(inner) | Expr::Err(inner) | Expr::Some(inner) => {
                Self::collect_purity_violations(inner, pure_fns, out);
            }
            Expr::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    Self::collect_purity_violations(fe, pure_fns, out);
                }
            }
            Expr::While { cond, body, .. } => {
                Self::collect_purity_violations(cond, pure_fns, out);
                for s in body {
                    Self::collect_purity_violations(&s.expr, pure_fns, out);
                }
            }
            Expr::WhileLet { expr, body, .. } => {
                Self::collect_purity_violations(expr, pure_fns, out);
                for s in body {
                    Self::collect_purity_violations(&s.expr, pure_fns, out);
                }
            }
            Expr::Assign { value, .. } => Self::collect_purity_violations(value, pure_fns, out),
            Expr::AssignTo { place, value } => {
                Self::collect_purity_violations(place, pure_fns, out);
                Self::collect_purity_violations(value, pure_fns, out);
            }
            Expr::For {
                start, end, body, ..
            } => {
                Self::collect_purity_violations(start, pure_fns, out);
                Self::collect_purity_violations(end, pure_fns, out);
                for s in body {
                    Self::collect_purity_violations(&s.expr, pure_fns, out);
                }
            }
            Expr::FmtStr { parts } => {
                for p in parts {
                    if let crate::ast::FmtPart::Expr(e) = p {
                        Self::collect_purity_violations(e, pure_fns, out);
                    }
                }
            }
            // AUDIT T29 (finding P4-FE-01). A lambda body is NOT a leaf: it is
            // code this function causes to run. Listing it here meant the
            // purity walker never looked inside one, so an impure operation
            // laundered through a closure passed clean:
            //
            //     @[pure] fn f(xs: &[i64]) -> i64 {
            //         arr_fold(xs, 0, |a, x| { println("boom") a + x })
            //     }
            //
            // checked exit 0, while the same `println` written directly in the
            // body is correctly E1207. Same shape as the @[contained] and
            // @[sensitive] laundering holes: a guard that inspects only the
            // immediate body is escapable by moving the work one hop.
            Expr::Lambda { body, .. } => {
                Self::collect_purity_violations(body, pure_fns, out);
            }
            // Leaves / no child exprs to walk.
            Expr::Ident(_)
            | Expr::Literal(_)
            | Expr::None
            | Expr::Break
            | Expr::Continue
            | Expr::Return(None)
            | Expr::InlineAsm { .. } => {}
        }
    }

    /// Phase 5 §3 — discharge the `@[total]` termination obligation. Collect
    /// every self-recursive call site; if there are none, the fn is trivially
    /// total (pass silently). Otherwise require ONE parameter index that
    /// strictly decreases at EVERY recursive call — an automatic well-founded
    /// measure. Two measure kinds are recognised (the rest of §3 needs the
    /// refinement/SMT machinery):
    ///   - i64 param: the recursive call passes `p - K` (K>0) or `p / K` (K>1),
    ///     i.e. a strictly-smaller derivation of the same parameter.
    ///   - slice param: the recursive call passes `tail(p)` / `arr_drop(p, K)` /
    ///     `arr_tail(p)` — a strictly-shorter slice.
    ///
    /// Mutual recursion is out of scope (only self-recursion is analysed). E1208
    /// when no single index decreases across all sites.
    fn check_totality(&mut self, f: &FnDef) {
        // A `while` loop is unbounded — its termination is not decidable in
        // general, and the totality analysis only reasons about recursion and
        // bounded `for` ranges. So a `@[total]` fn may not use `while`: it
        // claims termination the checker cannot establish (verified: a `@[total]`
        // fn with `while n < 10 { }` was accepted yet hangs forever). Require
        // bounded `for` loops or structural recursion instead.
        if Self::body_has_while(&f.body) {
            let file = self.file.clone();
            self.errors.push(
                CheckError::new(
                    E1208,
                    format!(
                        "`@[total]` function `{}` uses a `while` loop, whose termination cannot \
                         be established — a total function must use a bounded `for` range or \
                         structural recursion instead",
                        f.name
                    ),
                )
                .at(&file, 0, 0)
                .with_span(f.span)
                .fix(
                    "replace the `while` loop with a bounded `for i in a..b { … }` loop, or \
                      drop the `@[total]` attribute"
                        .to_string(),
                ),
            );
        }
        // A `@[total]` fn may only call other `@[total]` fns (and always-
        // terminating builtins). Otherwise non-termination launders through an
        // un-annotated helper: `@[total] f(){ loops() }` where `fn loops(){loops()}`
        // would pass (f has no self-recursion) yet never returns. A call to a
        // non-total USER fn is E1208. Self-calls are exempt (the measure check
        // below handles them); builtins are total. (Mutual recursion among total
        // fns is still out of scope — the measure check only sees self-calls — a
        // documented limit, but now the partners must at least be annotated.)
        let mut bad_callees: Vec<String> = Vec::new();
        Self::collect_nontotal_callees(&f.body, &f.name, &self.total_fns, &mut bad_callees);
        // AX-25: a user fn named as a VALUE is called through it (by a builtin
        // like `arr_map`, or later via the value). Calls through a value have no
        // call site the measure check below can inspect, so naming `f` ITSELF as
        // a value is unprovable recursion, and naming a non-total fn is a call
        // to it.
        for n in crate::ast::value_position_idents(&f.body) {
            if (n == f.name || (self.is_user_fn_name(&n) && !self.total_fns.contains(&n)))
                && !bad_callees.contains(&n)
            {
                bad_callees.push(n);
            }
        }
        if let Some(callee) = bad_callees.first() {
            let file = self.file.clone();
            let fname = f.name.clone();
            let (msg, fix) = if *callee == fname {
                (
                    format!(
                        "`@[total]` function `{fname}` uses itself as a value — a call through \
                         that value is recursion with no call site the decreasing-measure check \
                         can inspect, so `{fname}` cannot be proven total"
                    ),
                    format!(
                        "recurse by calling `{fname}(..)` directly with a strictly smaller \
                         argument, or remove `@[total]` from `{fname}`"
                    ),
                )
            } else {
                (
                    format!(
                        "`@[total]` function `{fname}` calls `{callee}`, which is not `@[total]` — \
                         its termination is not established, so `{fname}` cannot be proven total"
                    ),
                    format!(
                        "mark `{callee}` `@[total]` (the checker will verify it), or remove \
                         `@[total]` from `{fname}`"
                    ),
                )
            };
            self.errors.push(
                CheckError::new(E1208, msg)
                    .at(&file, 0, 0)
                    .with_span(f.span)
                    .fix(fix),
            );
        }

        // Mutual recursion among `@[total]` fns: `a → b → a`. Each fn has NO
        // self-recursion, so the measure check below passes vacuously, yet the
        // pair loops forever. The per-fn decreasing-measure analysis can't span
        // two fns, so a cycle of length ≥2 is unprovable → refuse (E1208), the
        // same sound-by-refusal stance as `@[total]` + `while`. (A direct
        // self-cycle `a → a` is NOT flagged here — it's handled by the measure.)
        if self.total_reaches_through_other(&f.name) {
            let file = self.file.clone();
            let fname = f.name.clone();
            self.errors.push(
                CheckError::new(
                    E1208,
                    format!(
                        "`@[total]` function `{fname}` is part of a mutual-recursion cycle — \
                         the checker proves termination per-function, so it cannot establish that \
                         a cycle spanning multiple functions terminates"
                    ),
                )
                .at(&file, 0, 0)
                .with_span(f.span)
                .fix(
                    "restructure the mutual recursion into a single self-recursive `@[total]` \
                     function with a decreasing measure, or remove `@[total]`"
                        .to_string(),
                ),
            );
            return;
        }

        let mut sites: Vec<Vec<Expr>> = Vec::new();
        Self::collect_self_calls(&f.body, &f.name, &mut sites);
        if sites.is_empty() {
            return; // non-recursive → trivially total.
        }
        let arity = f.params.len();
        // A parameter index "works" if its argument strictly decreases at EVERY
        // recursive call site.
        let decreasing_idx = (0..arity).find(|&i| {
            sites.iter().all(|args| {
                args.get(i)
                    .map(|a| Self::arg_strictly_decreases(a, &f.params[i].name))
                    .unwrap_or(false)
            })
        });
        if decreasing_idx.is_none() {
            let file = self.file.clone();
            let fname = f.name.clone();
            self.errors.push(
                CheckError::new(
                    E1208,
                    format!(
                        "`@[total]` function `{fname}` has no strictly-decreasing measure at its \
                         recursive call(s) — the checker could not prove it terminates"
                    ),
                )
                .at(&file, 0, 0)
                .with_span(f.span)
                .fix(
                    "make a single argument strictly smaller at every recursive call \
                     (e.g. `n - 1` on an i64 parameter, or `tail(v)` on a slice parameter), \
                     or remove `@[total]`"
                        .to_string(),
                ),
            );
        }
    }

    /// The refinement a refinement is defined by (`type A = B where ..` -> `B`),
    /// if that is itself a named refinement.
    fn refinement_parent(&self, name: &str) -> Option<&str> {
        match self.refinement_base.get(name) {
            Option::Some(Type::Struct(n) | Type::Deferred(n))
                if self.refinement_base.contains_key(n.as_str()) =>
            {
                Option::Some(n.as_str())
            }
            _ => Option::None,
        }
    }

    /// Every refinement on a cycle (`type A = B ..`, `type B = A ..`, or
    /// `type S = S ..`). Each refinement has one parent, so the walk from each
    /// unvisited name follows the chain once and every name is visited once:
    /// `O(refinements)`, with no recursion (AX-66: a chain of `N` was `N` frames).
    fn find_refinement_cycle_members(&self) -> HashSet<String> {
        const ON_PATH: u8 = 1;
        const DONE: u8 = 2;
        let mut state: HashMap<&str, u8> = HashMap::new();
        let mut members = HashSet::new();
        for start in self.refinement_base.keys() {
            let mut path: Vec<&str> = Vec::new();
            let mut cur = Option::Some(start.as_str());
            while let Option::Some(name) = cur {
                match state.get(name) {
                    Option::None => {
                        state.insert(name, ON_PATH);
                        path.push(name);
                        cur = self.refinement_parent(name);
                    }
                    Option::Some(&ON_PATH) => {
                        // Back onto this walk's own path: that tail is the cycle.
                        let at = path.iter().position(|p| *p == name).unwrap_or(0);
                        members.extend(path[at..].iter().map(|p| p.to_string()));
                        break;
                    }
                    Option::Some(_) => break,
                }
            }
            for name in path {
                state.insert(name, DONE);
            }
        }
        members
    }

    /// The names from `start` round its cycle back to `start`, for the message
    /// (`A -> B -> A`); a long cycle is cut short with `...`.
    fn describe_refinement_cycle(&self, start: &str) -> String {
        const SHOWN: usize = 8;
        let mut parts = vec![start.to_string()];
        let mut cur = start;
        while let Option::Some(next) = self.refinement_parent(cur) {
            if parts.len() == SHOWN {
                parts.push("...".to_string());
                break;
            }
            parts.push(next.to_string());
            if next == start {
                break;
            }
            cur = next;
        }
        parts.join(" -> ")
    }

    /// Does `start` (a `@[total]` fn) reach ITSELF via a call path that passes
    /// through at least one OTHER total fn? (i.e. is it in a mutual-recursion
    /// cycle of length ≥2.) A direct self-cycle is excluded — that's the measure
    /// check's job.
    fn total_reaches_through_other(&self, start: &str) -> bool {
        self.total_cycle_members.contains(start)
    }

    /// Every total fn on a call cycle of length ≥2: the members of a strongly
    /// connected component with more than one fn (a fn reaches itself through
    /// another fn exactly when its component holds another). Tarjan's algorithm
    /// on an explicit stack, `O(fns + calls)`, so a chain of `N` total fns costs
    /// `N` steps and no recursion (AX-66: each of `N` walks was `O(N)` deep, a
    /// wasm32 trap at 3,000 on flat source).
    fn find_total_cycle_members(&self) -> HashSet<String> {
        let names: Vec<&String> = self.total_fn_defs.keys().collect();
        let id: HashMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let edges: Vec<Vec<usize>> = names
            .iter()
            .map(|n| {
                let mut callees = Vec::new();
                Self::collect_total_callees(&self.total_fn_defs[*n], &self.total_fns, &mut callees);
                callees
                    .iter()
                    .filter_map(|c| id.get(c.as_str()).copied())
                    .collect()
            })
            .collect();

        const UNSEEN: usize = usize::MAX;
        let n = names.len();
        let mut index = vec![UNSEEN; n];
        let mut low = vec![0usize; n];
        let mut on_stack = vec![false; n];
        let mut component: Vec<usize> = Vec::new();
        let mut next_index = 0usize;
        let mut members = HashSet::new();
        // (fn, next edge to take)
        let mut walk: Vec<(usize, usize)> = Vec::new();
        for root in 0..n {
            if index[root] != UNSEEN {
                continue;
            }
            index[root] = next_index;
            low[root] = next_index;
            next_index += 1;
            component.push(root);
            on_stack[root] = true;
            walk.push((root, 0));
            while let Some(&mut (v, ref mut next_edge)) = walk.last_mut() {
                if let Some(&w) = edges[v].get(*next_edge) {
                    *next_edge += 1;
                    if index[w] == UNSEEN {
                        index[w] = next_index;
                        low[w] = next_index;
                        next_index += 1;
                        component.push(w);
                        on_stack[w] = true;
                        walk.push((w, 0));
                    } else if on_stack[w] {
                        low[v] = low[v].min(index[w]);
                    }
                    continue;
                }
                walk.pop();
                if let Some(&(parent, _)) = walk.last() {
                    low[parent] = low[parent].min(low[v]);
                }
                if low[v] == index[v] {
                    let start = component
                        .iter()
                        .rposition(|&m| m == v)
                        .expect("a component root is on the stack");
                    let scc: Vec<usize> = component.drain(start..).collect();
                    for &m in &scc {
                        on_stack[m] = false;
                    }
                    if scc.len() > 1 {
                        members.extend(scc.iter().map(|&m| names[m].clone()));
                    }
                }
            }
        }
        members
    }

    /// Collect the names of called fns that ARE `@[total]` (the call-graph edges
    /// used for cycle detection). Includes self-edges (harmless — the visited set
    /// bounds traversal). A total fn named as a VALUE is an edge too (AX-25):
    /// it can be called through that value. `for_each_child` also reaches a
    /// plain-ident callee, so the `Ident` arm alone covers both forms.
    fn collect_total_callees(expr: &Expr, total_fns: &HashSet<String>, out: &mut Vec<String>) {
        if let Expr::Ident(n) = expr {
            if total_fns.contains(n) && !out.contains(n) {
                out.push(n.clone());
            }
        }
        Self::for_each_child(expr, &mut |c| {
            Self::collect_total_callees(c, total_fns, out)
        });
    }

    /// Collect the names of called USER functions that are NOT `@[total]` (and
    /// are not the enclosing fn `self_name`, whose recursion the measure check
    /// handles). A callee that is a builtin or a known total fn is fine; anything
    /// else is a termination-laundering risk. `known_builtin` callees are skipped
    /// (builtins always terminate).
    fn collect_nontotal_callees(
        expr: &Expr,
        self_name: &str,
        total_fns: &HashSet<String>,
        out: &mut Vec<String>,
    ) {
        if let Expr::Call { callee, .. } = expr {
            if let Expr::Ident(n) = callee.as_ref() {
                if n != self_name
                    && !total_fns.contains(n)
                    && !crate::builtins::is_known_builtin(n)
                    && !out.contains(n)
                {
                    out.push(n.clone());
                }
            }
        }
        Self::for_each_child(expr, &mut |c| {
            Self::collect_nontotal_callees(c, self_name, total_fns, out)
        });
    }

    /// Collect the argument lists of every self-recursive call to `name` in
    /// `expr`. Each entry is one call site's args.
    fn collect_self_calls(expr: &Expr, name: &str, out: &mut Vec<Vec<Expr>>) {
        if let Expr::Call { callee, args, .. } = expr {
            if matches!(callee.as_ref(), Expr::Ident(n) if n == name) {
                out.push(args.clone());
            }
        }
        Self::for_each_child(expr, &mut |c| Self::collect_self_calls(c, name, out));
    }

    /// True if `expr` contains a `while`/`while let` loop anywhere — used to
    /// reject `@[total]` functions, whose termination analysis cannot reason
    /// about unbounded loops (only recursion + bounded `for` ranges).
    fn body_has_while(expr: &Expr) -> bool {
        if matches!(expr, Expr::While { .. } | Expr::WhileLet { .. }) {
            return true;
        }
        let mut found = false;
        Self::for_each_child(expr, &mut |c| {
            if !found {
                found = Self::body_has_while(c);
            }
        });
        found
    }

    /// True if `arg` is a strictly-smaller derivation of the parameter `pname`:
    /// `pname - K` (K>0), `pname / K` (K>1), or a shortening builtin applied to
    /// `pname` (`tail`/`arr_tail`/`arr_drop`).
    fn arg_strictly_decreases(arg: &Expr, pname: &str) -> bool {
        match arg {
            // pname - positive-literal   /   pname / literal>1
            Expr::BinOp { op, left, right } => {
                let left_is_param = matches!(left.as_ref(), Expr::Ident(n) if n == pname);
                match op {
                    crate::ast::BinOp::Sub => left_is_param && Self::is_positive_int_literal(right),
                    crate::ast::BinOp::Div => {
                        left_is_param
                            && Self::int_literal_value(right)
                                .map(|v| v > 1)
                                .unwrap_or(false)
                    }
                    _ => false,
                }
            }
            // tail(pname) / arr_tail(pname) / arr_drop(pname, _)
            Expr::Call { callee, args, .. } => {
                if let Expr::Ident(fname) = callee.as_ref() {
                    let shortens = matches!(
                        fname.as_str(),
                        "tail" | "arr_tail" | "arr_drop" | "arr_skip"
                    );
                    let first_is_param = args.first().is_some_and(|a| {
                        let inner = match a {
                            Expr::UnaryOp {
                                op: crate::ast::UnaryOp::Ref | crate::ast::UnaryOp::RefMut,
                                operand,
                            } => operand.as_ref(),
                            other => other,
                        };
                        matches!(inner, Expr::Ident(n) if n == pname)
                    });
                    shortens && first_is_param
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn is_positive_int_literal(e: &Expr) -> bool {
        Self::int_literal_value(e).map(|v| v > 0).unwrap_or(false)
    }

    /// The i64 value of an integer literal (handles `0 - n` only as non-literal).
    fn int_literal_value(e: &Expr) -> Option<i64> {
        match e {
            Expr::Literal(crate::ast::Literal::Int(n)) => Some(*n),
            _ => None,
        }
    }

    /// Apply `g` to every direct child expression of `expr` (one level). Shared
    /// recursion helper.
    /// SQLi-by-construction (E1210). Every `sql_query(template, params)` must take a
    /// string-LITERAL template, so user data can only enter as a bound `?` parameter.
    /// A template built by concatenation (`Expr::BinOp`), interpolation (`Expr::FmtStr`),
    /// or any non-`Literal::Str` value could let attacker input become SQL STRUCTURE —
    /// the definition of an injection — so it is refused. This is the same literal-only
    /// discipline the `@[contained]` path/host checks use, applied to the query sink, and
    /// it is checked everywhere (not gated on `@[contained]`). Emits with the enclosing
    /// fn's span (`Expr::Call` carries none).
    fn check_sql_safety(&mut self, body: &Expr, span: crate::span::Span) {
        let mut violations = 0usize;
        Self::collect_sql_injection(body, &mut violations);
        if violations == 0 {
            return;
        }
        let file = self.file.clone();
        for _ in 0..violations {
            self.errors.push(
                CheckError::new(
                    E1210,
                    "`sql_query` template must be a string literal — a template built by \
                     concatenation or interpolation lets user input become SQL structure \
                     (SQL injection)",
                )
                .at(&file, 0, 0)
                .with_span(span)
                .fix(
                    "keep the SQL as a literal with `?` placeholders and pass user data via \
                     the `params` array, e.g. sql_query(\"SELECT * FROM t WHERE id = ?\", [user_id])",
                ),
            );
        }
    }

    /// Count `sql_query` calls whose first argument (the template) is not a string
    /// literal. Static + recursive via `for_each_child` so a query laundered through a
    /// nested expression or impl-method body is still found.
    fn collect_sql_injection(expr: &Expr, out: &mut usize) {
        if let Expr::Call { callee, args, .. } = expr {
            if let Expr::Ident(name) = callee.as_ref() {
                if name == "sql_query"
                    && !matches!(
                        args.first(),
                        Some(Expr::Literal(crate::ast::Literal::Str(_)))
                    )
                {
                    *out += 1;
                }
            }
        }
        Self::for_each_child(expr, &mut |c| Self::collect_sql_injection(c, out));
    }

    fn for_each_child(expr: &Expr, g: &mut dyn FnMut(&Expr)) {
        match expr {
            Expr::Block(stmts) => stmts.iter().for_each(|s| g(&s.expr)),
            Expr::Let { value, .. }
            | Expr::Own { value, .. }
            | Expr::RefBind { value, .. }
            | Expr::Question(value)
            | Expr::Comptime(value)
            | Expr::Spawn(value)
            | Expr::Assign { value, .. } => g(value),
            Expr::UnaryOp { operand, .. } => g(operand),
            Expr::Call { callee, args, .. } => {
                g(callee);
                for a in args {
                    g(a);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                g(receiver);
                for a in args {
                    g(a);
                }
            }
            Expr::BinOp { left, right, .. } => {
                g(left);
                g(right);
            }
            Expr::Match { subject, arms } => {
                g(subject);
                arms.iter().for_each(|a| {
                    // Walk the arm GUARD too, not just the body — a guard is a full
                    // expression and can hide a relevant call (e.g. a non-literal
                    // `sql_query` template → E1210, or a `while` under @[total]). Every
                    // for_each_child consumer inherits this; omitting it was a
                    // walker-coverage hole (the SQLi red-team found it via a match guard).
                    if let Some(guard) = &a.guard {
                        g(guard);
                    }
                    g(&a.body);
                });
            }
            Expr::If { cond, then, else_ } => {
                g(cond);
                g(then);
                if let Some(e) = else_ {
                    g(e);
                }
            }
            Expr::Return(Some(inner)) | Expr::Ok(inner) | Expr::Err(inner) | Expr::Some(inner) => {
                g(inner)
            }
            Expr::FieldAccess { receiver, .. } => g(receiver),
            Expr::Index { receiver, index } => {
                g(receiver);
                g(index);
            }
            Expr::Tuple(es) | Expr::Array(es) => {
                for e in es {
                    g(e);
                }
            }
            Expr::StructLit { fields, .. } => fields.iter().for_each(|(_, fe)| g(fe)),
            Expr::While { cond, body, .. } => {
                g(cond);
                body.iter().for_each(|s| g(&s.expr));
            }
            Expr::WhileLet { expr, body, .. } => {
                g(expr);
                body.iter().for_each(|s| g(&s.expr));
            }
            Expr::For {
                start, end, body, ..
            } => {
                g(start);
                g(end);
                body.iter().for_each(|s| g(&s.expr));
            }
            Expr::AssignTo { place, value } => {
                g(place);
                g(value);
            }
            Expr::Select(arms) => {
                for arm in arms {
                    g(&arm.recv);
                    g(&arm.body);
                }
            }
            Expr::FmtStr { parts } => parts.iter().for_each(|p| {
                if let crate::ast::FmtPart::Expr(e) = p {
                    g(e);
                }
            }),
            Expr::WithHandler { handler, body } => {
                if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                    for arm in arms.iter().chain(return_arm.as_deref()) {
                        g(&arm.body);
                    }
                }
                g(body);
            }
            // A lambda's body is a child too — walking it lets analyses (e.g. the
            // @[total] while-check, recursion collection) see constructs hidden
            // inside a closure. Previously skipped, which let a `while` in a
            // lambda escape the @[total] termination check.
            Expr::Lambda { body, .. } => g(body),
            Expr::Ident(_)
            | Expr::Literal(_)
            | Expr::None
            | Expr::Break
            | Expr::Continue
            | Expr::Return(None)
            | Expr::InlineAsm { .. } => {}
        }
    }

    /// Pre-walk an expression tree, recording every identifier name `x` where
    /// `x.confidence` (or a chained `x.foo.confidence`) is read. Conservative —
    /// false positives on collisions across scopes are acceptable for W0701.
    fn collect_confidence_observed(expr: &Expr, out: &mut HashSet<String>) {
        match expr {
            Expr::FieldAccess { receiver, field } => {
                if field == "confidence" {
                    if let Expr::Ident(name) = receiver.as_ref() {
                        out.insert(name.clone());
                    }
                }
                Self::collect_confidence_observed(receiver, out);
            }
            Expr::Block(stmts) => {
                for s in stmts {
                    Self::collect_confidence_observed(&s.expr, out);
                }
            }
            Expr::If { cond, then, else_ } => {
                Self::collect_confidence_observed(cond, out);
                Self::collect_confidence_observed(then, out);
                if let Some(e) = else_ {
                    Self::collect_confidence_observed(e, out);
                }
            }
            Expr::Match { subject, arms } => {
                Self::collect_confidence_observed(subject, out);
                for arm in arms {
                    Self::collect_confidence_observed(&arm.body, out);
                }
            }
            Expr::Call { callee, args, .. } => {
                Self::collect_confidence_observed(callee, out);
                for a in args {
                    Self::collect_confidence_observed(a, out);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                Self::collect_confidence_observed(receiver, out);
                for a in args {
                    Self::collect_confidence_observed(a, out);
                }
            }
            Expr::BinOp { left, right, .. } => {
                Self::collect_confidence_observed(left, out);
                Self::collect_confidence_observed(right, out);
            }
            Expr::UnaryOp { operand, .. } => Self::collect_confidence_observed(operand, out),
            Expr::While { cond, body } => {
                Self::collect_confidence_observed(cond, out);
                for s in body {
                    Self::collect_confidence_observed(&s.expr, out);
                }
            }
            Expr::WhileLet { expr, body, .. } => {
                Self::collect_confidence_observed(expr, out);
                for s in body {
                    Self::collect_confidence_observed(&s.expr, out);
                }
            }
            Expr::For {
                start, end, body, ..
            } => {
                Self::collect_confidence_observed(start, out);
                Self::collect_confidence_observed(end, out);
                for s in body {
                    Self::collect_confidence_observed(&s.expr, out);
                }
            }
            Expr::Index { receiver, index } => {
                Self::collect_confidence_observed(receiver, out);
                Self::collect_confidence_observed(index, out);
            }
            Expr::Spawn(inner) | Expr::Comptime(inner) => {
                Self::collect_confidence_observed(inner, out);
            }
            Expr::Lambda { body, .. } => Self::collect_confidence_observed(body, out),
            Expr::Ok(inner) | Expr::Err(inner) | Expr::Some(inner) => {
                Self::collect_confidence_observed(inner, out);
            }
            Expr::FmtStr { parts } => {
                for part in parts {
                    if let crate::ast::FmtPart::Expr(e) = part {
                        Self::collect_confidence_observed(e, out);
                    }
                }
            }
            Expr::Array(elems) | Expr::Tuple(elems) => {
                for e in elems {
                    Self::collect_confidence_observed(e, out);
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_n, e) in fields {
                    Self::collect_confidence_observed(e, out);
                }
            }
            Expr::Select(arms) => {
                for arm in arms {
                    Self::collect_confidence_observed(&arm.recv, out);
                    Self::collect_confidence_observed(&arm.body, out);
                }
            }
            Expr::Question(inner) => Self::collect_confidence_observed(inner, out),
            Expr::Let { value, .. } | Expr::Own { value, .. } | Expr::RefBind { value, .. } => {
                Self::collect_confidence_observed(value, out);
            }
            Expr::Assign { value, .. } => Self::collect_confidence_observed(value, out),
            Expr::Return(Some(e)) => {
                Self::collect_confidence_observed(e, out);
            }
            // Leaf / no-receiver variants
            _ => {}
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Statement
    // ─────────────────────────────────────────────────────────────────────────

    fn check_stmt(&mut self, stmt: &Stmt, node_path: &PathRef<'_>, scope: &mut FxHashMap<String, Type>) {
        // Track the statement span so deeply-nested errors can attach a
        // useful source location (rustc-style `file:line:col`).
        if !stmt.span.is_dummy() {
            self.current_span = stmt.span;
        }
        self.check_expr(&stmt.expr, node_path, scope);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Expression
    // ─────────────────────────────────────────────────────────────────────────

    /// The body of an `if`/`else` branch or a match arm. A `let` in its block
    /// is local to it (the interpreter scopes it so), so the block is checked
    /// in a copy of `scope` and the binding does not shadow the outer local
    /// for the statements after it (impl audit CS5: a block-local `let c =
    /// D::Up` made `match c` after the block resolve `c` to `D`).
    fn check_branch(
        &mut self,
        expr: &Expr,
        node_path: &PathRef<'_>,
        scope: &mut FxHashMap<String, Type>,
    ) {
        match expr {
            Expr::Block(stmts) if declares_local(stmts) => {
                let mut inner = scope.clone();
                self.check_expr(expr, node_path, &mut inner);
            }
            _ => self.check_expr(expr, node_path, scope),
        }
    }

    fn check_expr(&mut self, expr: &Expr, node_path: &PathRef<'_>, scope: &mut FxHashMap<String, Type>) {
        match expr {
            // ── Block ────────────────────────────────────────────────────────
            Expr::Block(stmts) => {
                self.refined_lambda_calls_in(stmts);
                let n = stmts.len();
                // Unreachable-code (W0005): once a statement unconditionally
                // diverts control (`return`/`break`/`continue`), every following
                // statement in this block is dead. Warn ONCE on the first one.
                if let Some(term_idx) = stmts
                    .iter()
                    .take(n.saturating_sub(1))
                    .position(|s| is_terminator(&s.expr))
                {
                    if term_idx + 1 < n {
                        let file = self.file.clone();
                        self.errors.push(
                            CheckError::warning(
                                crate::error::W0005,
                                "unreachable code: this and the following statements can never run (an earlier `return`/`break`/`continue` always diverts control)".to_string(),
                            )
                            .node(node_path.idx("stmt", term_idx + 1))
                            .at(&file, 0, 0)
                            .fix("remove the dead code, or move it before the diverting statement".to_string()),
                        );
                    }
                }
                for (i, stmt) in stmts.iter().enumerate() {
                    let stmt_path = node_path.idx("stmt", i);
                    let is_last = i + 1 == n;

                    if is_last {
                        self.check_stmt(stmt, &stmt_path, scope);
                        // R07: the final expression of the function body must
                        // match the declared return type. Gate on the EXACT
                        // function-body path — `ends_with(".body")` also matches
                        // match-arm bodies (`…arm_N.body`), which would compare an
                        // arm's tail against the fn return type and false-flag.
                        if node_path.is(&self.fn_body_path) {
                            let expr_ty = self.resolve_expr_type(&stmt.expr, &stmt_path, scope);
                            self.check_return_type_match(&expr_ty, node_path, &stmt_path);
                            // R03: the body-tail (implicit return) into a
                            // refinement return type must satisfy the predicate.
                            self.check_return_refinement(&stmt.expr, &stmt_path);
                        }
                    } else {
                        // Non-final statement: R02 if a call returns Result
                        // and the result is not being stored or propagated.
                        self.check_stmt_result_ignored(&stmt.expr, &stmt_path, scope);
                        self.check_stmt(stmt, &stmt_path, scope);
                    }
                }
            }

            // Phase 6: `with <handler> { body }`. Check the handler arm bodies
            // and the wrapped body (the handler is otherwise inert in this slice).
            Expr::WithHandler { handler, body } => {
                if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                    for (i, arm) in arms.iter().chain(return_arm.as_deref()).enumerate() {
                        self.check_expr(&arm.body, &node_path.idx("handler_arm", i), scope);
                    }
                }
                self.check_expr(body, &node_path.child("with_body"), scope);
            }

            // ── Binding forms ────────────────────────────────────────────────
            // The RHS is "used" (stored), so R02 does not apply.
            Expr::Let {
                name,
                value,
                ty: annot,
            }
            | Expr::Own {
                name,
                value,
                ty: annot,
            }
            | Expr::RefBind {
                name,
                value,
                ty: annot,
            } => {
                let val_path = node_path.child("value");
                self.check_expr(value, &val_path, scope);
                // Phase 5: a `let p: T where P = <const>` annotation carries a
                // refinement obligation — discharge it for a constant value
                // (E1209), mirroring the param/return/field constant checks. A
                // non-constant value defers to the runtime check (interp/codegen).
                self.check_let_refinement(annot, name, value, &val_path);
                // An unknown type in a LET annotation used to be accepted in
                // silence: `let w: Widget = 1` type-checked clean and ran. The
                // same name is rejected in a param, a return type or a struct
                // field, so this was a hole in one of four annotation sites, not
                // a deliberate rule. It survived because an unresolved name
                // infers to `Type::Deferred`, which unifies with ANYTHING -- so
                // the `constrain` that produces E0102 for `let w: str = 1` finds
                // nothing to complain about here. That is the same
                // Deferred-as-wildcard shape as the builtin type-param bug, at a
                // different site.
                //
                // Reported with no span: `Expr::Let` carries no span field (no
                // `Expr` variant does), so the diagnostic names the file and the
                // type but not the line. That is worse than the param and field
                // sites and better than silence -- the message names the offending
                // type, which is usually enough to find it. Expression spans would
                // fix it here and at several other sites at once.
                if let Some(a) = annot {
                    self.check_axon_type(a, &node_path.child("ty"), None);
                }
                // R19 Slice B: when the annotation names a non-i64 fixed-width
                // integer type (u8, u16, u32, u64, i8, i16, i32), use the ANNOTATION
                // type for the scope binding rather than resolving the value's
                // inferred type. Without this, `let a: u8 = 60` would bind `a: I64`
                // in the checker's scope (because the literal resolves to I64), and a
                // later `fn_taking_u8(a)` would emit a spurious E0306.
                let ty = if let Some(annot_type) = annot.as_ref().and_then(|a| {
                    if let crate::ast::AxonType::Named(n) = a {
                        match n.as_str() {
                            "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" => {
                                Type::from_name(n)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                }) {
                    annot_type
                } else {
                    // O-SF-01: a lambda or a fn named as a value has no type
                    // in the syntactic fallback; bind its `fn(..) -> ..` type,
                    // so a call through the local is checked like a direct call.
                    match self.resolve_expr_type(value, &val_path, scope) {
                        Type::Unknown => self.fn_value_type(value, scope).unwrap_or(Type::Unknown),
                        ty => ty,
                    }
                };
                scope.insert(name.clone(), bound_type(ty));
                // R6 local taint: if this binds a sensitive value (a sensitive
                // struct, or a field of one — `let e = u.email`), remember that
                // the LOCAL is now tainted, so a later `sink(e)` is caught even
                // though `e`'s static type is a plain scalar. (Only when some
                // type is sensitive — otherwise the map stays empty.)
                if !self.sensitive_types.is_empty() {
                    // Direct sensitive value (`let e = u.email`), OR a container
                    // literal that EMBEDS a sensitive value (`let w = Wrapper {
                    // data: u.email }`, `let t = (u.email, _)`). The container case
                    // over-approximates (the whole local is tainted), which is the
                    // safe direction for a security check — a later `w.data` /
                    // `t.0` extraction is then flagged.
                    // `sensitive_flow_in` already recurses into struct/array/tuple
                    // literals (case (c)), so a container that embeds a sensitive
                    // value taints the whole local (over-approximation, the safe
                    // direction). A later `w.data` / `t.0` extraction on the
                    // tainted local is then caught by the field/index walk in (a0).
                    match self.sensitive_flow_in(value, &val_path, scope) {
                        Some(src) => {
                            self.sensitive_locals.insert(name.clone(), src);
                        }
                        // A rebind to a NON-sensitive value clears any prior taint
                        // on this name (`let e = u.email; let e = "public"`), so a
                        // later use of the re-bound `e` is not falsely flagged.
                        None => {
                            self.sensitive_locals.remove(name);
                        }
                    }
                }
            }

            // ── Call ─────────────────────────────────────────────────────────
            Expr::Call { callee, args, .. } => {
                // Phase 13 Slice 2: P(dist op k) — skip checking args entirely;
                // the argument is a comparison with a distribution struct on the
                // left which does not type-check via the normal comparison rules.
                if let Expr::Ident(name) = callee.as_ref() {
                    if crate::builtins::is_prob_pred_ident(name) {
                        return; // skip all further checks for prob predicates
                    }
                }
                self.check_expr(callee, &node_path.child("callee"), scope);
                for (i, arg) in args.iter().enumerate() {
                    self.check_expr(arg, &node_path.idx("arg", i), scope);
                }
                // R13 native FFI: `M::fn(...)` argument boundary checks
                // (E1801 non-representable, E1802 cross-module handle).
                if let Expr::StructLit { name, fields } = callee.as_ref() {
                    if fields.is_empty() {
                        if let Some((_m, nf)) = crate::native::resolve_call(name) {
                            self.check_native_call_args(nf, args, node_path, scope);
                        }
                    }
                }
                // `Shape::Circle(1.0)` — a REAL variant of a REAL enum, called
                // with Rust's tuple-variant syntax. Axon variants carry named
                // fields and are built with braces, so this passed the checker
                // and panicked at runtime with "value of type Shape is not
                // callable" — a message about callability, for a mistake about
                // syntax, at a point where the program had already started.
                //
                // Both halves must be known for this to fire. An unknown variant
                // is E0404's job just below, and an unknown enum name is not
                // necessarily an enum at all (`gfx::clear(…)` is a module call).
                if let Expr::StructLit { name, fields } = callee.as_ref() {
                    if fields.is_empty() {
                        if let Some((enum_name, variant)) = name.split_once("::") {
                            if self
                                .enum_variants
                                .get(enum_name)
                                .is_some_and(|vs| vs.iter().any(|v| v == variant))
                            {
                                let file = self.file.clone();
                                let span = self.current_span;
                                let fields_hint = self
                                    .enum_variant_fields
                                    .get(name)
                                    .filter(|fs| !fs.is_empty())
                                    .map(|fs| {
                                        fs.iter()
                                            .map(|n| format!("{n}: …"))
                                            .collect::<Vec<_>>()
                                            .join(", ")
                                    })
                                    .unwrap_or_else(|| "field: …".to_string());
                                self.errors.push(
                                    CheckError::new(
                                        E0404,
                                        format!(
                                            "`{name}` is an enum variant, not a function — it cannot be called"
                                        ),
                                    )
                                    .node(node_path)
                                    .at(&file, 0, 0)
                                    .with_span(span)
                                    .fix(format!(
                                        "Axon variants carry NAMED fields and are built with braces: `{name} {{ {fields_hint} }}`"
                                    )),
                                );
                            }
                        }
                    }
                }
                // PRD §4 (privacy): a `@[sensitive]` value may not cross the
                // program boundary. Catches an arg to an EXFILTRATION sink — an
                // AI call (to a model), `write_file` (to disk), or `exec` (to a
                // process) — that is either (a) a value of a sensitive struct
                // type, or (b) a field of a sensitive struct / a field whose
                // type is sensitive → E1206.
                if let Expr::Ident(name) = callee.as_ref() {
                    if !self.sensitive_types.is_empty() {
                        // A direct builtin sink taints EVERY argument position; a
                        // user fn known to exfiltrate taints only the positions
                        // whose param reaches a sink (transitive taint).
                        let builtin_boundary = exfiltration_sink_kind(name);
                        let user_sink_positions = self.exfiltrating_params.get(name);
                        if builtin_boundary.is_some() || user_sink_positions.is_some() {
                            for (i, arg) in args.iter().enumerate() {
                                let is_sink_pos = builtin_boundary.is_some()
                                    || user_sink_positions.is_some_and(|s| s.contains(&i));
                                if !is_sink_pos {
                                    continue;
                                }
                                let apath = node_path.idx("arg", i);
                                if let Some((sname, cat)) =
                                    self.sensitive_flow_in(arg, &apath, scope)
                                {
                                    let file = self.file.clone();
                                    // For a builtin the boundary names the sink
                                    // kind; for a user fn it's an indirect leak
                                    // (the fn forwards this arg to a sink).
                                    let boundary =
                                        builtin_boundary.unwrap_or("exfiltrating function");
                                    let detail = if builtin_boundary.is_some() {
                                        format!(
                                            "the {boundary} `{name}` — sensitive data must never leave \
                                             the program boundary"
                                        )
                                    } else {
                                        format!(
                                            "`{name}`, which forwards argument {i} to an exfiltration \
                                             sink (AI call / file write / exec) — sensitive data must \
                                             never leave the program boundary"
                                        )
                                    };
                                    self.errors.push(
                                        CheckError::new(
                                            E1206,
                                            format!(
                                                "a `@[sensitive({cat})]` value from `{sname}` is passed to {detail}"
                                            ),
                                        )
                                        .node(&apath)
                                        .at(&file, 0, 0).with_span(self.current_span)
                                        .fix(format!(
                                            "strip the sensitive fields before the call (e.g. build a redacted \
                                             projection of `{sname}`), or move the call behind a local-only boundary"
                                        )),
                                    );
                                }
                            }
                        }
                    }
                }

                // checker-soundness-2 CS2-7: a call that runs a lambda with
                // refined params (the lambda itself, or a block-local
                // `let f = |x: Pos| ..` it provably names) checks a constant
                // argument against the refinement, as a named fn's call does.
                // A recorded call is re-matched (callee name, a local fn
                // value in scope) so a reused node address never matches.
                let refined = match callee.as_ref() {
                    Expr::Lambda { params, .. } => self
                        .lambda_refine_slots(params)
                        .map(|slots| ("lambda".to_string(), slots)),
                    Expr::Ident(n) if matches!(scope.get(n.as_str()), Some(Type::Fn(..))) => self
                        .refined_lambda_calls
                        .get(&(expr as *const Expr as usize))
                        .filter(|(name, _)| name == n)
                        .cloned(),
                    _ => None,
                };
                if let Some((label, slots)) = refined {
                    self.check_refinement_slots(&label, &slots, args, node_path);
                }

                // R05 / R06 — only for named (direct) calls.
                if let Expr::Ident(name) = callee.as_ref() {
                    match scope.get(name.as_str()).cloned() {
                        // O-SF-01: a local holding a closure is what a call by
                        // its name runs, before any builtin or fn of that name
                        // (`dispatch_named`), so its own `fn(..) -> ..` type
                        // decides the call, and a local of unknown type is not
                        // checked against the signature of the fn it shadows.
                        Some(Type::Fn(params, ret)) => {
                            let sig = FnSig { params, ret: *ret };
                            self.check_args_against_sig(name, &sig, args, node_path, scope);
                        }
                        Some(Type::Unknown | Type::Deferred(_) | Type::Var(_)) => {}
                        // A top-level `let` holding a closure runs when no
                        // builtin or fn has its name.
                        None if self.call_sig(name, args).is_none() => {
                            if let Some(Type::Fn(params, ret)) =
                                self.top_let_fn_types.get(name).cloned()
                            {
                                let sig = FnSig { params, ret: *ret };
                                self.check_args_against_sig(name, &sig, args, node_path, scope);
                            }
                        }
                        local => {
                            // Fix #3: detect calling a local variable that is not a function.
                            if let Some(ty) = local {
                                let file = self.file.clone();
                                self.errors.push(
                                    CheckError::new(
                                        E0306,
                                        format!("cannot call non-function value '{name}'"),
                                    )
                                    .node(node_path)
                                    .at(&file, 0, 0)
                                    .with_span(self.current_span)
                                    .fix(format!(
                                        "'{name}' is a local variable of type {}, not a function",
                                        ty.display()
                                    )),
                                );
                            }
                            self.check_call_arity_and_types(name, args, node_path, scope);
                            self.check_refinement_args(name, args, node_path);
                        }
                    }
                } else if let Some(Type::Fn(params, ret)) = self.fn_value_type(callee, scope) {
                    // CS2-6: a call through a fn value that is not a name
                    // (`ops[0](..)`, `mk()(..)`, `(h.f)(..)`) is checked against
                    // that value's type, as a call by name is.
                    let sig = FnSig { params, ret: *ret };
                    let label = callee_label(callee);
                    self.check_args_against_sig(&label, &sig, args, node_path, scope);
                }
            }

            // ── MethodCall ───────────────────────────────────────────────────
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => {
                let rpath = node_path.child("receiver");
                self.check_expr(receiver, &rpath, scope);
                for (i, arg) in args.iter().enumerate() {
                    self.check_expr(arg, &node_path.idx("arg", i), scope);
                }
                // `recv.method(args)` is only valid when `method` is a method
                // defined on the receiver's type (via an impl block) or a builtin
                // channel method. Calling anything else — a data field `p.x()`, an
                // `Option`/`Result` (`o.unwrap()`), or a bare type with no such
                // impl (`n.foo()`, `[1].push()`, `"s".upper()`) — was silently
                // accepted at check time then panicked at runtime ("no method `m`
                // on type `T`"). Flag E0403 when the receiver resolves to a
                // concrete type whose `type_methods` set lacks `method`.
                //
                // Keyed by the SAME name the interpreter uses to register/look up
                // methods (Value::type_name() / type_name_of()), so a user impl on
                // a primitive (`impl Trait for i64`) is correctly recognized.
                let recv_ty = self.resolve_expr_type(receiver, &rpath, scope);
                let method_key: Option<String> = match &recv_ty {
                    Type::Struct(n) | Type::Enum(n) => Some(n.clone()),
                    other => method_lookup_key(other).map(|s| s.to_string()),
                };
                // A GENERIC PARAMETER is not a type whose methods are known here:
                // `fn describe<T: Shape>(s: T) { s.name() }` gets its methods from
                // the BOUND, and `type_methods` is keyed by concrete type (an
                // `impl SomeTrait for T` cannot be written). CS2-5: the method is
                // looked up in the declared methods of the bound traits. An
                // unbounded `T`, or a bounded one whose traits all lack the
                // method, is E0403: the call checked clean and panicked "no
                // method" at run time for an argument without it. A bound naming
                // a trait this program does not declare is left unchecked. A
                // receiver the checker cannot type (an untyped lambda param,
                // `arr_fold(xs, 0, |a, x| a + x.perim())` over `xs: [T]`) uses
                // the type parameter inference resolved it to.
                let generic_param = match &recv_ty {
                    Type::Struct(n) | Type::Enum(n) | Type::TypeParam(n) => self
                        .current_generic_params
                        .get(n)
                        .map(|b| (n.clone(), b.clone())),
                    Type::Unknown => self
                        .method_receiver_type_params
                        .get(&(receiver.as_ref() as *const Expr as usize))
                        .and_then(|n| {
                            self.current_generic_params
                                .get(n)
                                .map(|b| (n.clone(), b.clone()))
                        }),
                    _ => None,
                };
                if let Some((tp, bounds)) = &generic_param {
                    let known = bounds.iter().all(|b| self.trait_defs.contains_key(b));
                    let declared = bounds.iter().any(|b| {
                        self.trait_defs
                            .get(b)
                            .is_some_and(|t| t.methods.iter().any(|m| &m.name == method))
                    });
                    if known && !declared {
                        let (msg, hint) = if bounds.is_empty() {
                            (
                                format!(
                                    "no method `{method}` on type parameter `{tp}` - it has no bound; add `{tp}: Trait`"
                                ),
                                format!(
                                    "add `{tp}: Trait` where `trait Trait {{ fn {method}(self) ... }}` declares it"
                                ),
                            )
                        } else {
                            (
                                format!(
                                    "no method `{method}` on type parameter `{tp}` - its bound `{}` does not declare it",
                                    bounds.join(" + ")
                                ),
                                format!(
                                    "declare `fn {method}` in `{}`, or add a bound whose trait declares it",
                                    bounds[0]
                                ),
                            )
                        };
                        let file = self.file.clone();
                        let span = self.current_span;
                        self.errors.push(
                            CheckError::new(E0403, msg)
                                .node(node_path)
                                .at(&file, 0, 0)
                                .with_span(span)
                                .fix(hint),
                        );
                    }
                }
                let method_key = method_key.filter(|_| generic_param.is_none());
                if let Some(key) = method_key {
                    let key = key.as_str();
                    let sealed_site = {
                        let dirs = crate::resolver::sealed_module_dirs();
                        !dirs.is_empty()
                            && crate::resolver::span_in_sealed(self.current_span, &dirs)
                    };
                    let has_method = if sealed_site {
                        &self.sealed_type_methods
                    } else {
                        &self.type_methods
                    }
                    .get(key)
                    .is_some_and(|ms| ms.contains(method));
                    if !has_method {
                        let file = self.file.clone();
                        // Tailor the message + hint to the receiver shape.
                        let is_data_field = matches!(&recv_ty, Type::Struct(s)
                            if self.struct_fields.get(s).is_some_and(|fs| fs.iter().any(|(n,_)| n == method)));
                        let (msg, hint): (String, String) = if is_data_field {
                            (
                                format!("`{method}` is a data field of `{key}`, not a method — it cannot be called"),
                                format!("remove the call parentheses to read the field: `…{method}`"),
                            )
                        } else if matches!(recv_ty, Type::Option(_)) {
                            (
                                format!("`Option` has no method `{method}` — Axon has no null/unwrap; Option is destructured by matching"),
                                "match on it instead: `match opt { Some(v) => …  None => … }`".to_string(),
                            )
                        } else if matches!(recv_ty, Type::Result(_, _)) {
                            (
                                format!("`Result` has no method `{method}` — Axon has no null/unwrap; Result is destructured by matching"),
                                "match on it instead: `match res { Ok(v) => …  Err(e) => … }`".to_string(),
                            )
                        } else if let Some(free) = free_fn_for_method(key, method) {
                            // `xs.len()`, `s.trim()`, `xs.push(3)` — method-call
                            // syntax over a builtin. Universal across Rust, Python
                            // and JS, and the generic advice below told the reader
                            // to WRITE AN IMPL for a function that already exists.
                            let recv = match receiver.as_ref() {
                                Expr::Ident(n) => n.clone(),
                                _ => "x".to_string(),
                            };
                            let rest = if args.is_empty() { "" } else { ", …" };
                            (
                                format!(
                                    "no method `{method}` on type `{}` — Axon builtins are free functions, not methods",
                                    recv_ty.display()
                                ),
                                format!("write `{free}({recv}{rest})` instead of `{recv}.{method}(…)`"),
                            )
                        } else {
                            (
                                format!("no method `{method}` on type `{}`", recv_ty.display()),
                                format!("define it with `impl SomeTrait for {key} {{ fn {method}(self: {key}) … }}`, or call a free function"),
                            )
                        };
                        // The sibling E0305 in this same chain carries
                        // `current_span`; this one omitted it, and `.at(&file, 0,
                        // 0)` alone is the serializer's "no location" sentinel. A
                        // reader told to `match` on their `Option` instead of
                        // calling `.unwrap()` needs to know WHICH call.
                        let span = self.current_span;
                        self.errors.push(
                            CheckError::new(E0403, msg)
                                .node(node_path)
                                .at(&file, 0, 0)
                                .with_span(span)
                                .fix(hint),
                        );
                    } else if let Some(sig) = self.fn_sigs.get(&format!("{key}__{method}")).cloned()
                    {
                        // ARITY check for the impl method (was MISSING — a wrong
                        // arg count passed both infer and the checker, then panicked
                        // at runtime "expected N args, got M"). Method sigs include
                        // `self` as param 0, so the explicit call args map to
                        // params[1..]. Arity ONLY — type-checking `self` across impls
                        // is fragile (skip it to avoid false positives). If the
                        // mangled sig isn't found we simply don't check (no FP).
                        let expected = sig.params.len().saturating_sub(1);
                        if args.len() != expected {
                            let file = self.file.clone();
                            let span = self.current_span;
                            self.errors.push(
                                CheckError::new(
                                    E0305,
                                    format!(
                                        "method `{method}` on `{key}` takes {expected} argument{} but {} {} supplied",
                                        if expected == 1 { "" } else { "s" },
                                        args.len(),
                                        if args.len() == 1 { "was" } else { "were" },
                                    ),
                                )
                                .node(node_path)
                                .at(&file, 0, 0)
                                .with_span(span)
                                .expected(expected.to_string())
                                .found(args.len().to_string())
                                .fix(format!(
                                    "`{method}` takes {expected} argument(s) besides the receiver `self`"
                                )),
                            );
                        }
                    }
                    // @[sensitive] exfiltration through a METHOD: if `key__method`
                    // forwards a parameter to a sink (computed by the taint fixpoint,
                    // which now covers impl methods), and the matching explicit arg
                    // is a sensitive value, it's E1206 — the MethodCall analog of the
                    // Call-site check (was missing entirely). Method param idx `p`
                    // includes `self` at 0, so the explicit arg is at `p - 1`.
                    if has_method && !self.sensitive_types.is_empty() {
                        if let Some(positions) = self
                            .exfiltrating_params
                            .get(&format!("{key}__{method}"))
                            .cloned()
                        {
                            for p in positions {
                                if p == 0 {
                                    continue; // the receiver (`self`) slot
                                }
                                if let Some(arg) = args.get(p - 1) {
                                    let apath = node_path.idx("arg", p - 1);
                                    if let Some((sname, cat)) =
                                        self.sensitive_flow_in(arg, &apath, scope)
                                    {
                                        let file = self.file.clone();
                                        let ai = p - 1;
                                        self.errors.push(
                                            CheckError::new(
                                                E1206,
                                                format!(
                                                    "a `@[sensitive({cat})]` value from `{sname}` is passed to `{method}`, \
                                                     which forwards argument {ai} to an exfiltration sink (AI call / file \
                                                     write / exec) — sensitive data must never leave the program boundary"
                                                ),
                                            )
                                            .node(&apath)
                                            .at(&file, 0, 0).with_span(self.current_span)
                                            .fix(format!(
                                                "strip the sensitive fields before the call (e.g. build a redacted \
                                                 projection of `{sname}`), or move the call behind a local-only boundary"
                                            )),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── BinOp ────────────────────────────────────────────────────────
            Expr::BinOp { .. } => {
                self.check_binop_chain(expr, node_path, scope);
            }

            // ── UnaryOp ──────────────────────────────────────────────────────
            Expr::UnaryOp { op, operand } => {
                use crate::ast::UnaryOp;
                let opath = node_path.child("operand");
                self.check_expr(operand, &opath, scope);
                let ty = self.resolve_expr_type(operand, &opath, scope);
                self.check_not_option_used_as_value(&ty, &opath);
                // Fix #14: unary negation requires a numeric operand.
                if matches!(op, UnaryOp::Neg) {
                    // R13 E1803: cannot negate a native handle.
                    self.check_handle_not_arithmetic(&ty, &opath, "used in arithmetic");
                    self.check_numeric_operand(&ty, &opath);
                }
                // `Not` already constrained to Bool via inference.
                // `Ref` is transparent in Phase 1.
            }

            // ── Question (?) ─────────────────────────────────────────────────
            Expr::Question(inner) => {
                // R03: `?` is only valid inside a Result-returning function.
                let file = self.file.clone();
                let span = self.current_span;
                match &self.current_ret_ty {
                    Option::Some(ret) if ret.is_result() => {}
                    Option::Some(ret) => {
                        let ret_display = ret.display();
                        self.errors.push(
                            CheckError::new(
                                E0303,
                                format!(
                                    "the `?` operator can only be used in a function that returns `Result`, \
                                     but the enclosing function returns `{ret_display}`"
                                ),
                            )
                            .node(node_path)
                            .at(&file, 0, 0)
                            .with_span(span)
                            .expected("Result<T, E>")
                            .found(ret_display)
                            .fix("change the function's return type to `Result<T, E>`, or handle the error with `match`"),
                        );
                    }
                    Option::None => {
                        self.errors.push(
                            CheckError::new(
                                E0303,
                                "the `?` operator was used outside of a function",
                            )
                            .node(node_path)
                            .at(&file, 0, 0)
                            .with_span(span)
                            .fix("only use `?` inside a function that returns `Result<T, E>`"),
                        );
                    }
                }
                self.check_expr(inner, &node_path.child("inner"), scope);
            }

            // ── Match ────────────────────────────────────────────────────────
            Expr::Match { subject, arms } => {
                let subj_path = node_path.child("subject");
                self.check_expr(subject, &subj_path, scope);

                // R04: exhaustiveness for Option / Result.
                let subj_ty = self.resolve_expr_type(subject, &subj_path, scope);
                self.check_match_exhaustiveness(&subj_ty, arms, node_path);
                // E0409: a bare variant name in any arm, the last included.
                // E0405 (CS5-5): a variant of another enum, `_` arm or not.
                for arm in arms {
                    self.check_bare_variant_patterns(&arm.pattern, &subj_ty, node_path);
                    self.check_foreign_variant_patterns(&arm.pattern, &subj_ty, node_path);
                }

                for (i, arm) in arms.iter().enumerate() {
                    // A name the pattern binds shadows an outer local, a
                    // top-level `let` or fn of that name in the guard and body
                    // (the interpreter binds every `Pattern::Ident`), so a call
                    // by it is not checked against the outer `fn(..)` type.
                    let mut bound = Vec::new();
                    crate::resolver::collect_pattern_binding_names(&arm.pattern, &mut bound);
                    let mut inner;
                    let arm_scope = if bound.is_empty() {
                        &mut *scope
                    } else {
                        inner = scope.clone();
                        for name in bound {
                            inner.insert(name, Type::Unknown);
                        }
                        &mut inner
                    };
                    if let Option::Some(guard) = &arm.guard {
                        self.check_expr(guard, &node_path.idx("arm", i).child("guard"), arm_scope);
                    }
                    self.check_branch(&arm.body, &node_path.idx("arm", i).child("body"), arm_scope);
                }
            }

            // ── If ───────────────────────────────────────────────────────────
            Expr::If { cond, then, else_ } => {
                self.check_expr(cond, &node_path.child("cond"), scope);
                self.check_branch(then, &node_path.child("then"), scope);
                if let Option::Some(e) = else_ {
                    self.check_branch(e, &node_path.child("else"), scope);
                }
            }

            // ── Return ───────────────────────────────────────────────────────
            Expr::Return(val) => {
                if let Option::Some(v) = val {
                    let vpath = node_path.child("value");
                    self.check_expr(v, &vpath, scope);
                    // R07: returned value must match declared return type.
                    let val_ty = self.resolve_expr_type(v, &vpath, scope);
                    self.check_return_type_match(&val_ty, node_path, &vpath);
                    // R03: a constant return into a refinement return type must
                    // satisfy the predicate.
                    self.check_return_refinement(v, &vpath);
                } else {
                    // Bare `return;` implies Unit.
                    self.check_return_type_match(&Type::Unit, node_path, node_path);
                }
            }

            // ── FieldAccess ──────────────────────────────────────────────────
            Expr::FieldAccess { receiver, field } => {
                let recv_path = node_path.child("receiver");
                self.check_expr(receiver, &recv_path, scope);
                // R11
                let recv_ty = self.resolve_expr_type(receiver, &recv_path, scope);
                self.check_field_access(&recv_ty, field, node_path);

                // ── W0701: uncertainty discarded ───────────────────────────
                // If `.value` is read on an `Uncertain<T>` and the enclosing
                // function never inspects the same identifier's `.confidence`,
                // emit a Layer-1 informational warning. Heuristic — suppression
                // is identifier-name-keyed, so chained / aliased forms may
                // false-positive (acceptable per spec).
                if field == "value" && matches!(recv_ty, Type::Uncertain(_)) {
                    if let Expr::Ident(name) = receiver.as_ref() {
                        if !self.confidence_observed.contains(name) {
                            let file = self.file.clone();
                            self.errors.push(
                                CheckError::warning(
                                    crate::error::W0701,
                                    format!(
                                        "uncertainty discarded: '{name}.value' read without checking '{name}.confidence' in this function",
                                    ),
                                )
                                .node(node_path)
                                .at(&file, 0, 0)
                                .fix("guard with `if {ident}.confidence > THRESHOLD {{ ... }}` before reading `.value`"),
                            );
                        }
                    }
                }
            }

            // ── Index ────────────────────────────────────────────────────────
            Expr::Index { receiver, index } => {
                // Phase 13 Slice 2: E[dist] and Var[dist] are distribution moment
                // predicates — skip all array/I64 constraints for them.
                if let Expr::Ident(tag) = receiver.as_ref() {
                    if crate::builtins::is_prob_pred_ident(tag) {
                        self.check_expr(index, &node_path.child("index"), scope);
                        return;
                    }
                }
                let recv_path = node_path.child("receiver");
                self.check_expr(receiver, &recv_path, scope);
                self.check_expr(index, &node_path.child("index"), scope);
                // R11-sibling: indexing is only valid on a slice/array. A
                // concrete non-slice receiver (`n[0]` where `n: i64`, or a bool,
                // or a struct) used to be silently accepted at check time and
                // panic at runtime ("indexing non-array (i64)"). Flag it as
                // E0402. Skip Unknown/Var/Deferred (let inference own those) and
                // tuples (those are accessed via `.0`/`.1`, reported elsewhere).
                let recv_ty = self.resolve_expr_type(receiver, &recv_path, scope);
                // R13 E1803: indexing a native handle is forging — forbidden.
                // (Checked before the `is_deferred()` indexable short-circuit,
                // which would otherwise silently accept `handle[i]`.)
                self.check_handle_not_arithmetic(&recv_ty, &recv_path, "indexed");
                let indexable = matches!(recv_ty, Type::Slice(_))
                    || recv_ty.is_deferred()
                    || matches!(recv_ty, Type::Unknown | Type::Var(_));
                if !indexable {
                    let file = self.file.clone();
                    // `for c in s { … }` over a STRING. The collection form of
                    // `for` desugars into an index loop over `__forarr_N`, so
                    // the failure surfaced as "cannot index a value of type str"
                    // with advice about `a[i]` — describing a construct the
                    // author never wrote, and leaking the desugaring at the one
                    // moment it should be invisible. The generated name is the
                    // marker that this is a loop rather than an index.
                    let from_for_in = matches!(
                        receiver.as_ref(),
                        Expr::Ident(n) if n.starts_with("__forarr_")
                    );
                    let (msg, hint) = if from_for_in && recv_ty == Type::Str {
                        (
                            "`for x in …` iterates an ARRAY, and a `str` is not one — \
                             Axon has no character type to iterate over"
                                .to_string(),
                            // NOT "split it into characters first": `str_split`
                            // with an empty separator returns `[s]`, the whole
                            // string as one element (its own doc says so), so
                            // that advice reads as a way to get characters and
                            // silently gives you one. Running the hint is what
                            // caught it.
                            "walk it by index: \
                             `for i in 0..str_len(s) { let c = str_slice(s, i, i + 1) … }`. \
                             `char_at(s, i)` gives the byte value instead, as an `i64`"
                                .to_string(),
                        )
                    } else if from_for_in {
                        (
                            format!(
                                "`for x in …` iterates an array, but this is a {}",
                                recv_ty.display()
                            ),
                            "iterate an array (`for x in xs`) or a range \
                             (`for i in 0..n`)"
                                .to_string(),
                        )
                    } else {
                        (
                            format!("cannot index a value of type {}", recv_ty.display()),
                            if recv_ty == Type::Str {
                                "a `str` is not indexable — take a one-character slice with \
                                 `str_slice(s, i, i + 1)`, or the byte value with \
                                 `char_at(s, i)`"
                                    .to_string()
                            } else {
                                "indexing `a[i]` is only valid on an array/slice `[T]`".to_string()
                            },
                        )
                    };
                    self.errors.push(
                        CheckError::new(E0402, msg)
                            .node(node_path)
                            .at(&file, 0, 0)
                            .with_span(self.current_span)
                            .fix(hint),
                    );
                }
                // A CONSTANT index that can be proved out of range.
                //
                // Same class as the constant divide-by-zero already caught as
                // E0407: the operand folds, the failure is certain, and leaving
                // it to the runtime turns a compile error into a panic. Two
                // cases are decidable without tracking any lengths:
                //
                //   xs[-1]        negative, so out of range for EVERY array —
                //                 and it is Python's last-element idiom, which
                //                 Axon does not have
                //   [1,2,3][7]    both the literal and the index are right here
                //
                // NOT decided: `let xs = [1,2,3]` then `xs[5]`. That needs the
                // binding's length carried to the use site AND proof it was
                // never reassigned (`xs = arr_push(xs, 4)` changes it), and a
                // false positive here refuses a correct program. It stays a
                // runtime panic, deliberately.
                if let Some(i) = const_eval_int(index) {
                    let len = match receiver.as_ref() {
                        Expr::Array(elems) => Some(elems.len() as i64),
                        _ => None,
                    };
                    let bad = if i < 0 {
                        Some(
                            "negative — Axon has no Python-style indexing from the end".to_string(),
                        )
                    } else {
                        len.filter(|n| i >= *n)
                            .map(|n| format!("past the end of a {n}-element array"))
                    };
                    if let Some(why) = bad {
                        let file = self.file.clone();
                        let hint = if i < 0 {
                            "index from the front: the last element of `xs` is `xs[len(xs) - 1]`"
                                .to_string()
                        } else {
                            format!(
                                "valid indices are 0..{}",
                                len.unwrap_or(0).saturating_sub(1)
                            )
                        };
                        self.errors.push(
                            CheckError::new(E0402, format!("index {i} is {why}"))
                                .node(node_path)
                                .at(&file, 0, 0)
                                .with_span(self.current_span)
                                .fix(hint),
                        );
                    }
                }
            }

            // ── Spawn / Comptime ─────────────────────────────────────────────
            Expr::Spawn(inner) | Expr::Comptime(inner) => {
                self.check_expr(inner, &node_path.child("inner"), scope);
            }

            // ── Inline asm (R17 Slice 1) ─────────────────────────────────────
            Expr::InlineAsm { .. } => {
                // Type is Unit; no sub-expressions to walk. Hardware-only:
                // the interpreter refuses this at runtime (E0910).
            }

            // ── Select ───────────────────────────────────────────────────────
            Expr::Select(arms) => {
                for (i, arm) in arms.iter().enumerate() {
                    self.check_expr(&arm.recv, &node_path.idx("arm", i).child("recv"), scope);
                    self.check_expr(&arm.body, &node_path.idx("arm", i).child("body"), scope);
                }
            }

            // ── Lambda ───────────────────────────────────────────────────────
            // Introduce a fresh return-type context so `?` / return checks
            // inside the lambda do not bleed into the outer function.
            Expr::Lambda {
                params,
                body,
                captures: _,
            } => {
                // Sealed only (see `check_item`): an annotation on a lambda
                // parameter naming a type nothing defines is refused.
                if self.sealed_at(self.current_span) {
                    for p in params {
                        if let Some(t) = &p.ty {
                            self.check_axon_type(t, &node_path.named("param", &p.name), None);
                        }
                    }
                }
                // O-SF-01: the parameters shadow outer locals of the same name
                // (an outer `f` holding a fn value is not the param `f`).
                let mut inner = scope.clone();
                for p in params {
                    inner.insert(p.name.clone(), self.lambda_param_type(p));
                }
                let prev = self.current_ret_ty.take();
                self.check_expr(body, &node_path.child("body"), &mut inner);
                self.current_ret_ty = prev;
            }

            // ── Wrapper constructors ─────────────────────────────────────────
            Expr::Ok(inner) | Expr::Err(inner) | Expr::Some(inner) => {
                self.check_expr(inner, &node_path.child("inner"), scope);
            }

            // ── While ────────────────────────────────────────────────────────
            Expr::While { cond, body } => {
                self.check_expr(cond, &node_path.child("cond"), scope);
                let mut inner;
                let body_scope = if declares_local(body) {
                    inner = scope.clone();
                    &mut inner
                } else {
                    &mut *scope
                };
                for (i, stmt) in body.iter().enumerate() {
                    self.check_stmt(stmt, &node_path.idx("body_stmt", i), body_scope);
                }
            }
            Expr::WhileLet {
                pattern,
                expr,
                body,
            } => {
                let expr_path = node_path.child("while_let_expr");
                self.check_expr(expr, &expr_path, scope);
                let expr_ty = self.resolve_expr_type(expr, &expr_path, scope);
                self.check_bare_variant_patterns(pattern, &expr_ty, node_path);
                self.check_foreign_variant_patterns(pattern, &expr_ty, node_path);
                let mut inner;
                let body_scope = if declares_local(body) {
                    inner = scope.clone();
                    &mut inner
                } else {
                    &mut *scope
                };
                for (i, stmt) in body.iter().enumerate() {
                    self.check_stmt(stmt, &node_path.idx("while_let_body", i), body_scope);
                }
            }
            Expr::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.check_expr(start, &node_path.child("start"), scope);
                self.check_expr(end, &node_path.child("end"), scope);
                let mut inner = scope.clone();
                inner.insert(var.clone(), crate::types::Type::I64);
                for (i, stmt) in body.iter().enumerate() {
                    self.check_stmt(stmt, &node_path.idx("for_body", i), &mut inner);
                }
            }

            // ── Assign (rebind existing local) ────────────────────────────────
            Expr::Assign { name, value } => {
                let val_path = node_path.child("value");
                self.check_expr(value, &val_path, scope);
                let ty = self.resolve_expr_type(value, &val_path, scope);
                // A reassignment does NOT change the variable's type (Axon vars are
                // single-type; a type-changing reassignment is an infer-level error).
                // Crucially, do NOT overwrite a known declared type with `Unknown`
                // when the RHS is a BinOp / lambda / unknown-call (all of which
                // resolve to `Unknown` in the checker's syntactic fallback) — that
                // erasure made every downstream structural check (field access,
                // arity, option-as-value) silently SKIP the variable after a
                // reassignment like `x = x + 1`, missing real errors (e.g. `x.foo`
                // on an i64). Keep the prior type when the new one is Unknown.
                if !matches!(ty, Type::Unknown) || !scope.contains_key(name) {
                    scope.insert(name.clone(), bound_type(ty));
                }
            }
            Expr::AssignTo { place, value } => {
                self.check_expr(place, &node_path.child("place"), scope);
                self.check_expr(value, &node_path.child("value"), scope);
            }

            // ── FmtStr: check each interpolated sub-expression ──────────────
            Expr::FmtStr { parts } => {
                for part in parts {
                    if let FmtPart::Expr(e) = part {
                        self.check_expr(e, &node_path.child("fmt_part"), scope);
                    }
                }
            }

            // ── StructLit (incl. enum-variant literals `Enum::Variant {..}`) ──
            Expr::StructLit { name, fields } => {
                // In a sealed module a literal of a type nothing defines is
                // refused as an annotation naming it is (`unknown type`): it was
                // accepted and built an anonymous value, while the operator's own
                // type of the same shape was refused, so the pair said which
                // names the operator defined (C9 round 13, amendment 114). The
                // sealed-only check this runs in has no operator types, so the
                // two now get the one refusal.
                if self.sealed_at(self.current_span) {
                    let head = name.split("::").next().unwrap_or(name).to_string();
                    self.check_axon_type(&AxonType::Named(head), node_path, None);
                }
                // Check field VALUE expressions (infer owns field-name validation
                // for structs via E0101; this walks nested exprs for other rules).
                for (i, (_fname, fexpr)) in fields.iter().enumerate() {
                    self.check_expr(fexpr, &node_path.idx("field", i), scope);
                }
                // R04: a constant field value whose declared field type is a
                // refinement must satisfy the predicate.
                if let Some(field_refs) = self.struct_field_refinements.get(name).cloned() {
                    for (i, (fname, fexpr)) in fields.iter().enumerate() {
                        let Some(rname) = field_refs.get(fname) else {
                            continue;
                        };
                        self.check_field_refinement(
                            rname,
                            fname,
                            name,
                            fexpr,
                            &node_path.idx("field", i),
                        );
                    }
                }
                // Phase 5: a WHOLE-struct refinement (`{…} where _.lo <= _.hi`) —
                // if every field value is a compile-time constant, build the
                // struct binder and evaluate the predicate; a provably-false one
                // is E1209.
                if let Some(pred) = self.struct_refinements.get(name).cloned() {
                    let mut fmap: HashMap<String, RefineVal> = HashMap::new();
                    let mut all_const = true;
                    for (fname, fexpr) in fields {
                        if let Some(v) = const_eval_int(fexpr) {
                            fmap.insert(fname.clone(), RefineVal::Int(v));
                        } else if let Expr::Literal(crate::ast::Literal::Str(s)) = fexpr {
                            fmap.insert(fname.clone(), RefineVal::Str(s.clone()));
                        } else {
                            all_const = false;
                            break;
                        }
                    }
                    if all_const
                        && self.eval_refinement_pred(&pred, &RefineVal::Struct(fmap)) == Some(false)
                    {
                        let file = self.file.clone();
                        let span = self.current_span;
                        self.errors.push(
                            CheckError::new(
                                E1209,
                                format!(
                                    "this `{name}` literal violates the struct refinement — its \
                                     constant fields do not satisfy the type's predicate"
                                ),
                            )
                            .node(node_path)
                            .at(&file, 0, 0)
                            .with_span(span)
                            .fix(format!(
                                "set the fields so `{name}`'s `where` predicate holds"
                            )),
                        );
                    }
                }
                // Duplicate field in the literal (`P { x: 1, x: 2 }`): last-wins
                // silently dropped the first value. Flag each repeat as E0406.
                {
                    let mut seen: std::collections::HashSet<&str> =
                        std::collections::HashSet::new();
                    for (fname, _) in fields {
                        if !seen.insert(fname.as_str()) {
                            let file = self.file.clone();
                            self.errors.push(
                                CheckError::new(
                                    E0406,
                                    format!("field `{fname}` is set more than once in this `{name}` literal"),
                                )
                                .node(node_path)
                                .at(&file, 0, 0).with_span(self.current_span)
                                .fix(format!("remove the duplicate `{fname}:` entry")),
                            );
                        }
                    }
                }
                // Enum-variant literal: `Enum::Variant`. Validate the variant
                // actually exists on the enum — `S::C` for a missing `C` was
                // silently accepted (built a bogus Value::Enum), then matching it
                // panicked at runtime ("no match arm matched"). Flag E0404.
                if let Some((enum_name, variant)) = name.split_once("::") {
                    // An UNDECLARED qualified path. `Vec::new()` / `HashMap::new()`
                    // — the Rust and Java reflexes — type-checked clean and then
                    // panicked with "value of type Vec is not callable", because
                    // the variant check below only fires when the enum is KNOWN.
                    // Unqualified, the same typo is E0001; adding `::` skipped
                    // name resolution altogether.
                    //
                    // Exemptions, each for a real construct: a BUILTIN whose
                    // own name contains `::` (`Chan::new` is an entry in the
                    // BUILTINS table, not a path — checked by name so any future
                    // one is covered without touching this), a native FFI
                    // function resolved by table (`gfx::clear` after `use
                    // native::gfx`), and the `ai_extract::<T>(…)` turbofish,
                    // whose synthetic callee name also contains `::` but is not
                    // a path at all.
                    //
                    // A declared module is NOT an exemption (O-SF-03): a user
                    // module's items are merged flat into the program, so
                    // `helper::f` reached nothing in either engine and panicked
                    // ("value of type helper is not callable"), and a native
                    // module's misspelled `gfx::nope` panicked the same way
                    // ("value of type gfx is not callable"). Both are refused
                    // here with their own fix.
                    let is_turbofish = name.contains("::<");
                    if !is_turbofish
                        && !crate::builtins::is_known_builtin(name)
                        && !self.enum_variants.contains_key(enum_name)
                        && crate::native::resolve_call(name).is_none()
                    {
                        let file = self.file.clone();
                        let span = self.current_span;
                        let (msg, fix) = if let Some(native) = crate::native::module(enum_name) {
                            let fns: Vec<&str> = native.functions.iter().map(|f| f.name).collect();
                            (
                                format!("native module `{enum_name}` has no function `{variant}`"),
                                format!(
                                    "`{enum_name}` has: {}; a native call is `{enum_name}::<fn>(…)` after `use native::{enum_name}`",
                                    fns.join(", ")
                                ),
                            )
                        } else if self.known_modules.contains(enum_name) {
                            (
                                format!(
                                    "`{enum_name}::{variant}` does not reach `{variant}`: a module's items are not namespaced by its name"
                                ),
                                format!(
                                    "a module's items are merged into this program by `use` — write `use {enum_name}.{{{variant}}}` and call `{variant}(…)` directly"
                                ),
                            )
                        } else {
                            (
                                format!("no type or module `{enum_name}` in this scope"),
                                format!(
                                    "`{enum_name}::{variant}` names nothing this program declares. Axon has no `Vec`/`HashMap` — an array literal is `[1, 2]` and a dict is `dict_new()`; for a module, add `mod {enum_name}` and `use {enum_name}.{{{variant}}}`, then call `{variant}(…)`"
                                ),
                            )
                        };
                        self.errors.push(
                            CheckError::new(E0404, msg)
                                .node(node_path)
                                .at(&file, 0, 0)
                                .with_span(span)
                                .fix(fix),
                        );
                    }
                    if let Some(variants) = self.enum_variants.get(enum_name) {
                        if !variants.iter().any(|v| v == variant) {
                            let file = self.file.clone();
                            self.errors.push(
                                CheckError::new(
                                    E0404,
                                    format!("enum `{enum_name}` has no variant `{variant}`"),
                                )
                                .node(node_path)
                                .at(&file, 0, 0)
                                .with_span(self.current_span)
                                .fix(format!("`{enum_name}` variants: {}", variants.join(", "))),
                            );
                        }
                    }
                }
            }

            // ── Leaves ───────────────────────────────────────────────────────
            // A sealed container literal is walked too (amendment 117, loop
            // finding 25): a struct literal, enum path or type path in an
            // element was never name-checked, so a name nothing defines was
            // accepted where the operator's own was refused. An unsealed
            // program's arrays are untouched.
            Expr::Array(elems) | Expr::Tuple(elems) => {
                if self.sealed_at(self.current_span) {
                    for (i, e) in elems.iter().enumerate() {
                        self.check_expr(e, &node_path.idx("elem", i), scope);
                    }
                }
            }
            Expr::Ident(_) | Expr::Literal(_) | Expr::None | Expr::Break | Expr::Continue => {}
        }
    }

    /// A `BinOp` node and everything below it on the left, checked without
    /// recursing down the left spine (AX-64): `1 + 1 + … + 1` is `N` nodes deep
    /// to the left, and one recursive frame per level is a stack overflow at
    /// the scale this has been seen at (100,000 terms). The spine is walked
    /// down once, then checked innermost first, which is the order the
    /// recursion visited it in: each node's left operand, then its right
    /// operand, then the node itself. Returns the top node's chain kind
    /// (`Some(Str | Slice)` for a concatenation chain, see
    /// [`Self::check_binop_node`]).
    fn check_binop_chain(
        &mut self,
        expr: &Expr,
        node_path: &PathRef<'_>,
        scope: &mut FxHashMap<String, Type>,
    ) -> Option<Type> {
        // Fast path: single BinOp (left is not a BinOp) — zero Vec / Rc allocations.
        if let Expr::BinOp { op, left, right } = expr {
            if !matches!(left.as_ref(), Expr::BinOp { .. }) {
                let lpath = node_path.child("left");
                let rpath = node_path.child("right");
                self.check_expr(left, &lpath, scope);
                let right_chain = if matches!(right.as_ref(), Expr::BinOp { .. }) {
                    self.check_binop_chain(right, &rpath, scope)
                } else {
                    self.check_expr(right, &rpath, scope);
                    Option::None
                };
                let (lleaf, rleaf) = if matches!(op, crate::ast::BinOp::Add) {
                    let l = self.concat_leaf(left, &lpath, scope);
                    let r = if matches!(right.as_ref(), Expr::BinOp { .. }) {
                        right_chain.map(Option::Some)
                    } else {
                        self.concat_leaf(right, &rpath, scope)
                    };
                    (l, r)
                } else {
                    (Option::None, Option::None)
                };
                return self.check_binop_node(
                    expr, node_path, op, left, right, &lpath, &rpath, lleaf, rleaf, scope,
                );
            }
        }

        #[derive(Clone, Copy)]
        struct Link<'e> {
            expr: &'e Expr,
            op: &'e crate::ast::BinOp,
            left: &'e Expr,
            right: &'e Expr,
            depth: usize,
        }
        let mut stack_spine: [Option<Link<'_>>; 8] = [None; 8];
        let mut stack_len = 0usize;
        let mut heap_spine: Vec<Link<'_>> = Vec::new();
        let mut cur = expr;
        let mut depth = 0usize;
        while let Expr::BinOp { op, left, right } = cur {
            let link = Link {
                expr: cur,
                op,
                left,
                right,
                depth,
            };
            if stack_len < stack_spine.len() {
                stack_spine[stack_len] = Some(link);
                stack_len += 1;
            } else {
                heap_spine.push(link);
            }
            depth += 1;
            cur = left;
        }
        // `cur` is the innermost left operand: not a `BinOp`.
        let leaf_path = node_path.left_chain(depth);
        self.check_expr(cur, &leaf_path, scope);
        let mut inner: Option<Type> = Option::None;
        let mut n = 0usize;
        for link in heap_spine
            .iter()
            .rev()
            .chain(stack_spine[..stack_len].iter().rev().map(|o| o.as_ref().unwrap()))
        {
            let link_path = node_path.left_chain(link.depth);
            let lpath = node_path.left_chain(link.depth + 1);
            let rpath = link_path.child("right");
            let right_chain = if matches!(link.right, Expr::BinOp { .. }) {
                self.check_binop_chain(link.right, &rpath, scope)
            } else {
                self.check_expr(link.right, &rpath, scope);
                Option::None
            };
            let (lleaf, rleaf) = if matches!(link.op, crate::ast::BinOp::Add) {
                let l = if n == 0 {
                    self.concat_leaf(link.left, &lpath, scope)
                } else {
                    inner.take().map(Option::Some)
                };
                let r = if matches!(link.right, Expr::BinOp { .. }) {
                    right_chain.map(Option::Some)
                } else {
                    self.concat_leaf(link.right, &rpath, scope)
                };
                (l, r)
            } else {
                (Option::None, Option::None)
            };
            inner = self.check_binop_node(
                link.expr, &link_path, link.op, link.left, link.right, &lpath, &rpath, lleaf,
                rleaf, scope,
            );
            n += 1;
        }
        inner
    }

    /// One `BinOp` node's own checks, run after both operands have been checked.
    /// `lleaf`/`rleaf` are the operands' concatenation kinds (see
    /// [`Self::concat_leaf`]); the node's own is returned: `Some(Str | Slice)`
    /// when it is a chain of that kind, else `None`.
    #[allow(clippy::too_many_arguments)]
    fn check_binop_node(
        &mut self,
        expr: &Expr,
        node_path: &PathRef<'_>,
        op: &crate::ast::BinOp,
        left: &Expr,
        right: &Expr,
        lpath: &PathRef<'_>,
        rpath: &PathRef<'_>,
        lleaf: Option<Option<Type>>,
        rleaf: Option<Option<Type>>,
        scope: &FxHashMap<String, Type>,
    ) -> Option<Type> {
        // The concatenation kind of `left + right`, from the operands' kinds.
        let cat = if matches!(op, crate::ast::BinOp::Add) {
            Self::concat_combine(lleaf, rleaf)
        } else {
            Option::None
        };
        // R01: operands must not be a bare Option<T>/Result<T, E>. For
        // `==`/`!=` the comparison itself is the problem (CS3-5 row 8).
        let lty = self.resolve_expr_type(left, lpath, scope);
        let rty = self.resolve_expr_type(right, rpath, scope);
        let cmp = match op {
            crate::ast::BinOp::Eq => Some("=="),
            crate::ast::BinOp::NotEq => Some("!="),
            _ => Option::None,
        };
        if let Some(cmp) = cmp {
            self.check_wrapper_not_compared([(&lty, lpath), (&rty, rpath)], cmp);
        } else {
            self.check_not_option_used_as_value(&lty, lpath);
            self.check_not_option_used_as_value(&rty, rpath);
            self.check_not_result_used_as_value(&lty, lpath);
            self.check_not_result_used_as_value(&rty, rpath);
        }
        // `char_at(s, i) == "a"` — comparing a BYTE VALUE with a string.
        //
        // `char_at` returns the byte as an `i64`, and the reader who
        // wrote this is thinking of a character type Axon does not have.
        // Measured 2026-08-06, this one construct caused ALL THREE
        // remaining failures in the RLM fluency gate, in every one of six
        // runs and in both repair arms — the three tasks that iterate a
        // string are exactly the ones that invite a char comparison.
        //
        // The PARSE tier already names it, for `'a'` with single quotes.
        // Written with double quotes the program parses fine and dies
        // here instead, where the message was infer's bare "type mismatch
        // in equality operands (expected str), found i64" — which never
        // mentions `char_at`, the only thing in the line that could
        // explain why an `i64` appeared.
        //
        // Emitted as E03xx WITH help so `collapse_refined_type_errors`
        // drops that bare E0102 at the same span, rather than the reader
        // getting both.
        if matches!(
            op,
            BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq
        ) {
            let char_side = [(&lty, left), (&rty, right)]
                .iter()
                .any(|(t, e)| **t == Type::I64 && is_char_at_call(e));
            let str_side = lty == Type::Str || rty == Type::Str;
            if char_side && str_side {
                let file = self.file.clone();
                let span = self.current_span;
                self.errors.push(
                    CheckError::new(
                        E0301,
                        "`char_at` returns the BYTE VALUE as an `i64`, so it cannot be \
                         compared with a `str` — Axon has no character type"
                            .to_string(),
                    )
                    .node(node_path)
                    .at(&file, 0, 0)
                    .with_span(span)
                    .expected("i64".to_string())
                    .found("str".to_string())
                    .fix(
                        "compare numerically (`char_at(s, i) == 32` for a space), or take \
                         a one-character slice and compare as text: \
                         `str_eq(str_slice(s, i, i + 1), \" \")`"
                            .to_string(),
                    ),
                );
            }
        }
        // Ordering (`<` `>` `<=` `>=`) is defined for NUMBERS only. The
        // interpreter panics at runtime on anything else — "cannot apply
        // Lt to str / str" — and nothing rejected it first, so `"a" < "b"`,
        // `true < false`, `[1] < [2]`, `(1,2) < (1,3)` and `P{..} < P{..}`
        // all passed `axon check` and then died. A program that checks
        // clean and panics is the worst diagnostic shape available: the
        // one tool whose job is to answer "is this program OK" said yes.
        //
        // Deliberately keyed on CONCRETE unorderable types. `Unknown`,
        // `Var`, `Deferred`, `TypeParam` and the wrappers are left alone —
        // a generic `T` may well be instantiated at a numeric type, and
        // rejecting on an unresolved type would be a false positive.
        if matches!(
            op,
            crate::ast::BinOp::Lt
                | crate::ast::BinOp::Gt
                | crate::ast::BinOp::LtEq
                | crate::ast::BinOp::GtEq
        ) {
            for (t, p) in [(&lty, &lpath), (&rty, &rpath)] {
                let fix = match t {
                    Type::Str => Option::Some(
                        "`str` has no `<` — use `str_cmp(a, b)`, which returns -1, 0 or 1"
                            .to_string(),
                    ),
                    Type::Bool => Option::Some(
                        "booleans are not ordered — use `==`, or combine them with `&&` / `||`"
                            .to_string(),
                    ),
                    Type::Slice(_) | Type::Tuple(_) => Option::Some(
                        "sequences are not ordered — compare a specific element (`a[0] < b[0]`) or their lengths"
                            .to_string(),
                    ),
                    // Only for a name this checker KNOWS is a struct or
                    // enum. An unresolved generic `T` arrives here as
                    // `Struct("T")`, and rejecting it broke
                    // `fn smaller<T>(a: T, b: T) -> bool { a < b }` —
                    // caught by this rule's own companion test, which
                    // exists because "reject ordering" is trivially
                    // satisfiable by rejecting too much.
                    Type::Struct(n) | Type::Enum(n)
                        if !self.current_generic_params.contains_key(n)
                            && (self.struct_fields.contains_key(n)
                                || self.known_enums.contains(n)) =>
                    {
                        Option::Some(format!(
                            "`{n}` is not ordered — compare a specific field (`a.field < b.field`)"
                        ))
                    }
                    _ => Option::None,
                };
                if let Option::Some(fix) = fix {
                    let file = self.file.clone();
                    let span = self.current_span;
                    self.errors.push(
                        CheckError::new(
                            E0301,
                            format!(
                                "`{}` cannot be ordered with `<`/`>`/`<=`/`>=` — \
                                 this panics at runtime",
                                t.display()
                            ),
                        )
                        .node(*p)
                        .at(&file, 0, 0)
                        .with_span(span)
                        .expected("numeric type (i64, f64, …)".to_string())
                        .found(t.display())
                        .fix(fix),
                    );
                    break; // one diagnostic per comparison, not two
                }
            }
        }

        // Fix #4: arithmetic operands must be numeric types.
        use crate::ast::BinOp;
        if matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem
        ) {
            // R13 E1803: arithmetic on a native handle is forbidden
            // (opaque, unforgeable). Checked BEFORE check_numeric_operand,
            // which short-circuits on Deferred (handles are Deferred).
            self.check_handle_not_arithmetic(&lty, lpath, "used in arithmetic");
            self.check_handle_not_arithmetic(&rty, rpath, "used in arithmetic");
            // N2a: `str + str` is CONCATENATION, and the interpreter has
            // implemented it all along (`interp/value.rs:681`
            // `(Add, Str(a), Str(b)) => Ok(Str(a + &b))`). Only this
            // check refused it, so the evaluator arm was unreachable —
            // the checker being more restrictive than the reference
            // oracle, which is the same shape as M4 in the opposite
            // direction.
            //
            // Deliberately narrow: BOTH sides must be `str`, and only
            // for `Add`. `"a" - "b"` stays refused here.
            //
            // The `rty` half is belt-and-braces, and mutation-testing
            // showed why that is worth saying rather than assuming:
            // loosening this to `lty == Str` alone did NOT fail the
            // mixed-operand test, because INFER already refuses
            // `"a" + 1` by unification ("type mismatch in arithmetic
            // operands"), a different E0102 from this one. So that test
            // covers infer, not this clause. The clause stays because it
            // makes this check's intent independent of another pass —
            // if unification ever loosened, `str + int` must not become
            // silently legal here.
            // A CHAIN of concatenations must work too. `"a" + "b"` was
            // accepted while `"a" + "b" + "c"` was refused, because the
            // nested `+`'s type is not in `expr_types` under the path
            // this walk builds, and `resolve_expr_type` deliberately has
            // no `BinOp` arm (see the note there — resolving binops
            // naively breaks `Uncertain`/`Temporal`). So the outer `+`
            // saw one `Unknown` operand, concluded "not a concat", and
            // ran the numeric check on the other one — producing
            // "arithmetic operand has non-numeric type str" whose help
            // then advised converting a number the author never wrote.
            //
            // `concat_chain_ty` closes only that hole: it resolves an
            // `Add` whose leaves are all `str` (or all `[T]`) and
            // nothing else, so the `Uncertain`/`Temporal` hazard the
            // note describes cannot arise — those never resolve to
            // `Str`/`Slice`.
            //
            // A side the checker cannot type (a `match` arm binding
            // like `Err(e)`) joins the other side's kind — see
            // `concat_operands_kind`.
            let str_concat = cat.as_ref() == Some(&Type::Str);
            // N2b: same permission for `[T] + [T]`. Element types must
            // already agree — infer unifies them — so this only has to
            // stop the numeric check from firing on two arrays.
            let arr_concat = matches!(cat, Option::Some(Type::Slice(_)));
            if !str_concat && !arr_concat {
                self.check_numeric_operand(&lty, lpath);
                self.check_numeric_operand(&rty, rpath);
            }
        }
        // Integer division/remainder by a divisor that CONSTANT-FOLDS to
        // zero always panics at runtime ("integer division by zero").
        // Catch it statically as E0407 — covers a literal `0` AND a
        // constant integer expression like `(2 - 2)` / `(0 * 5)`. A float
        // `/0.0` is `inf` (not a panic) and a non-constant divisor can't
        // be known here, so both are left alone.
        if matches!(op, BinOp::Div | BinOp::Rem) && const_eval_int(right) == Some(0) {
            let file = self.file.clone();
            let verb = if matches!(op, BinOp::Div) {
                "division"
            } else {
                "remainder"
            };
            self.errors.push(
                CheckError::new(
                    E0407,
                    format!("integer {verb} by zero — this always panics at runtime"),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(self.current_span)
                .fix(
                    "guard the divisor (`if d != 0 { … }`) or use a non-zero constant".to_string(),
                ),
            );
        }

        // This node's own chain kind, for the `+` above it.
        // Note: `resolve_expr_type` has no syntactic fallback for `Expr::BinOp`,
        // so when `expr_types` is empty (production) it always returns `Unknown`.
        if !self.expr_types.is_empty() {
            match self.resolve_expr_type(expr, node_path, scope) {
                Type::Str => return Option::Some(Type::Str),
                t @ Type::Slice(_) => return Option::Some(t),
                _ => {}
            }
        }
        cat
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R02 — detect ignored Result at statement level
    // ─────────────────────────────────────────────────────────────────────────

    /// Only non-final statement expressions are checked here.
    /// Binding forms, `?`, and `match` all "consume" the value.
    fn check_stmt_result_ignored(
        &mut self,
        expr: &Expr,
        node_path: &PathRef<'_>,
        scope: &mut FxHashMap<String, Type>,
    ) {
        match expr {
            // These consume / store the Result — not ignored.
            Expr::Let { .. } | Expr::Own { .. } | Expr::RefBind { .. } => {}
            Expr::Question(_) => {}
            Expr::Match { .. } => {}
            // Any call-like expression at statement level whose type is Result.
            Expr::Call { .. } | Expr::MethodCall { .. } => {
                let ty = self.resolve_expr_type(expr, node_path, scope);
                if ty.is_result() && !ty.is_deferred() {
                    let file = self.file.clone();
                    let span = self.current_span;
                    let ty_disp = ty.display();
                    // WARNING BY DEFAULT, error under strict mode.
                    //
                    // A dropped `Result` is usually harmless (the call usually
                    // succeeds), and blocking compilation for the usual case is
                    // friction on every author — human or model. So the default
                    // favours getting code running, and the strict mode exists for
                    // where the cost of a silently-swallowed failure is real: CI,
                    // and `axon deploy`, which turns it on automatically because a
                    // deploy is by definition the consequential path.
                    //
                    // The code stays E0302 in both modes rather than becoming a
                    // W-code under one of them: tooling, tests and `axon trace`
                    // key on the code, and having the identifier change with a flag
                    // would mean a consumer could not match on it at all.
                    //
                    // Honest note on the trade, since it was measured rather than
                    // assumed: on the tasks_hard set the model dropped a
                    // `write_file` Result 6 times in 36 attempts, and the warning
                    // path is the one where the program exits 0 with a wrong
                    // answer — the shape a repair loop gets no signal from (see
                    // W0002's shadowing case, which cost a task exactly this way).
                    // The default is a deliberate ease-of-authoring choice, with
                    // strict mode as the recovery for when that matters.
                    let diag = if strict_mode() {
                        CheckError::new(
                            E0302,
                            format!(
                                "the `{ty_disp}` returned by this call must be used — \
                                 unhandled errors are silently dropped",
                            ),
                        )
                    } else {
                        CheckError::warning(
                            E0302,
                            format!(
                                "the `{ty_disp}` returned by this call is unused — \
                                 an error here would be silently dropped",
                            ),
                        )
                    };
                    self.errors.push(
                        diag.node(node_path)
                            .at(&file, 0, 0)
                            .with_span(span)
                            .found(ty_disp)
                            .fix(
                                // The third option is the one that was MISSING, and its
                                // absence is what made this error feel arbitrary rather
                                // than helpful. `?` and `match` both HANDLE the error;
                                // neither expresses "I deliberately do not care", so a
                                // reader who genuinely wants to discard the Result had
                                // no way to learn that `let _ =` is accepted — and an
                                // undiscoverable escape hatch reads exactly like no
                                // escape hatch at all.
                                //
                                // That distinction is the whole justification for E0302
                                // being an ERROR here when Rust only warns and Go lets
                                // it pass: refusing the ACCIDENTAL drop is worth it
                                // precisely because the DELIBERATE one costs eight
                                // characters. Measured: the model dropped a
                                // `write_file` Result 6 times in 36 attempts on the
                                // tasks_hard set, and a silently-skipped write is a
                                // wrong answer that a repair loop gets no signal from.
                                "add `?` to propagate the error, or wrap the call in \
                              `match call() { Ok(v) => v, Err(e) => /* handle */ }`. \
                              To ignore it on purpose, bind it away: `let _ = call()`",
                            ),
                    );
                }
            }
            _ => {}
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R01 — Option<T> used directly as a value
    // ─────────────────────────────────────────────────────────────────────────

    /// CS3-5 row 8: `o == Some(1)`, `o != None`, `r == Ok(1)`. Axon's `==` does
    /// not compare `Option`/`Result` values, and the operand-as-value text
    /// ("cannot be used directly ... (expected i64)") pointed at a type the
    /// reader never wrote. Say that the comparison is the problem and show it
    /// as a match: once per comparison, naming the better-resolved wrapped
    /// operand (`found != None` is one mistake, not two).
    fn check_wrapper_not_compared(&mut self, operands: [(&Type, &PathRef<'_>); 2], op: &str) {
        let wrapped =
            |ty: &Type| !ty.is_deferred() && (ty.is_option() || matches!(ty, Type::Result(_, _)));
        let Some((ty, node_path)) = operands
            .iter()
            .filter(|(t, _)| wrapped(t))
            .min_by_key(|(t, _)| t.display().contains("<unknown>"))
        else {
            return;
        };
        let (kind, example) = if ty.is_option() {
            ("Option", "match o { Some(1) => true, _ => false }")
        } else {
            ("Result", "match r { Ok(1) => true, _ => false }")
        };
        let shown = ty.display();
        let operand = if shown.contains("<unknown>") {
            String::new()
        } else {
            format!(" (the operand is `{shown}`)")
        };
        let file = self.file.clone();
        let span = self.current_span;
        self.errors.push(
            CheckError::new(
                E0301,
                format!("`{op}` does not compare `{kind}` values{operand} — match it: `{example}`"),
            )
            .node(*node_path)
            .at(&file, 0, 0)
            .with_span(span)
            .fix(format!(
                "match it: `{example}` — one arm per case you test, `_ => false` for the rest"
            )),
        );
    }

    /// The `Result` counterpart of `check_not_option_used_as_value`.
    ///
    /// `Option` had a tailored E0301 naming the problem and the repair; `Result`
    /// had nothing, so `parse_int("12") + 1` — the reader forgetting that
    /// parsing can fail, which is the single most common way to meet a `Result`
    /// — produced only infer's bare "type mismatch in arithmetic operands
    /// (expected i64)". That says the operands disagree and not WHICH side is
    /// wrapped, and carries no hint at all.
    fn check_not_result_used_as_value(&mut self, ty: &Type, node_path: &PathRef<'_>) {
        if ty.is_deferred() {
            return; // R12: deferred types are transparent
        }
        if let Type::Result(ok, _err) = ty {
            let file = self.file.clone();
            let span = self.current_span;
            let inner = ok.display();
            self.errors.push(
                CheckError::new(
                    E0301,
                    format!(
                        "value of type `{}` cannot be used directly — \
                         the `Ok`/`Err` cases must be handled first",
                        ty.display()
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(span)
                .expected(inner.clone())
                .found(ty.display())
                .fix(format!(
                    "match it: `match x {{ Ok(v) => …  Err(e) => … }}` — each arm \
                     produces a `{inner}`. Inside a fn that itself returns a \
                     `Result`, `parse_int(s)?` propagates the error instead"
                )),
            );
        }
    }

    fn check_not_option_used_as_value(&mut self, ty: &Type, node_path: &PathRef<'_>) {
        if ty.is_deferred() {
            return; // R12: deferred types are transparent
        }
        if ty.is_option() {
            let file = self.file.clone();
            let span = self.current_span;
            let inner = match ty {
                Type::Option(inner) => inner.display(),
                _ => "T".to_string(),
            };
            self.errors.push(
                CheckError::new(
                    E0301,
                    format!(
                        "value of type `Option<{inner}>` cannot be used directly — \
                         the `Some`/`None` cases must be handled first",
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(span)
                .expected(inner.clone())
                .found(format!("Option<{inner}>"))
                // NOT `x.unwrap_or(default)`, which this hint recommended for as
                // long as it has existed. Axon has no method syntax and no
                // unwrap, so a reader who followed it got E0403 — "`Option` has
                // no method `unwrap_or` — Axon has no null/unwrap" — from the
                // same compiler that had just told them to write it. There is no
                // free-function form either (`is_some` does not exist); matching
                // is the whole of the answer, so the hint says only that.
                .fix(format!(
                    "match it: `match x {{ Some(v) => …  None => … }}` — each arm \
                         produces a `{inner}`"
                )),
            );
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Fix #4 — arithmetic operands must be numeric
    // ─────────────────────────────────────────────────────────────────────────

    /// R13 E1803: a native `Handle` is opaque — it cannot be constructed,
    /// indexed, or used in arithmetic. Fires when an operand at an arithmetic /
    /// index / negation site resolves to a native handle carrier. This is what
    /// makes a handle UNFORGEABLE at the surface: there is no operation that
    /// turns an i64 into a handle or pulls an index out of one.
    fn check_handle_not_arithmetic(&mut self, ty: &Type, node_path: &PathRef<'_>, verb: &str) {
        if crate::native::is_native_handle(ty) {
            let file = self.file.clone();
            self.errors.push(
                CheckError::new(
                    crate::error::E1803,
                    format!(
                        "`Handle` is opaque — it cannot be {verb}; a native handle is an \
                         unforgeable token, not a number"
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(self.current_span)
                .fix(
                    "pass the handle to the native function that consumes or borrows it; \
                     do not do arithmetic on it"
                        .to_string(),
                ),
            );
        }
    }

    /// R13: validate the arguments of a native `M::fn(...)` call against its
    /// FFI signature. Emits E1801 (a non-FFI-representable arg type) and E1802
    /// (a handle from a different module than the param expects). Arity is
    /// checked too (reusing the generic too-few/too-many message shape).
    fn check_native_call_args(
        &mut self,
        nf: &crate::native::NativeFn,
        args: &[Expr],
        node_path: &PathRef<'_>,
        scope: &mut FxHashMap<String, Type>,
    ) {
        let file = self.file.clone();
        if args.len() != nf.params.len() {
            self.errors.push(
                CheckError::new(
                    crate::error::E1801,
                    format!(
                        "native fn `{}` takes {} argument(s), but {} were supplied",
                        nf.name,
                        nf.params.len(),
                        args.len()
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(self.current_span),
            );
            return;
        }
        for (i, arg) in args.iter().enumerate() {
            let apath = node_path.idx("arg", i);
            let arg_ty = self.resolve_expr_type(arg, &apath, scope);
            // Unknown/Var: inference hasn't resolved it — let other passes own it.
            if matches!(arg_ty, Type::Unknown | Type::Var(_)) {
                continue;
            }
            // E1801: the arg type must be FFI-representable. A user struct,
            // Option, Result, closure, generic, tuple, etc. is refused HERE at
            // check time — it never reaches codegen (mirrors E0910).
            if !crate::native::is_ffi_repr(&arg_ty) {
                self.errors.push(
                    CheckError::new(
                        crate::error::E1801,
                        format!(
                            "type `{}` is not FFI-representable at the native boundary \
                             (allowed: scalars, str, [scalar], Handle)",
                            arg_ty.display()
                        ),
                    )
                    .node(&apath)
                    .at(&file, 0, 0)
                    .with_span(self.current_span)
                    .found(arg_ty.display())
                    .fix(
                        "pass only scalars, str, a [scalar] slice, or a native Handle \
                         across the FFI boundary"
                            .to_string(),
                    ),
                );
                continue;
            }
            // E1802: a handle arg must be the same module+name the param expects
            // — handles do not cross modules.
            let (expected_ty, _mode) = &nf.params[i];
            let expected = expected_ty.to_type();
            if crate::native::is_native_handle(&expected)
                && crate::native::is_native_handle(&arg_ty)
            {
                if let (Type::Deferred(ek), Type::Deferred(ak)) = (&expected, &arg_ty) {
                    if ek != ak {
                        // Extract a readable B::H / A::H label.
                        let exp_lbl = crate::native::parse_handle_key(ek)
                            .map(|(m, n, _)| format!("{m}::{n}"))
                            .unwrap_or_else(|| ek.clone());
                        let got_lbl = crate::native::parse_handle_key(ak)
                            .map(|(m, n, _)| format!("{m}::{n}"))
                            .unwrap_or_else(|| ak.clone());
                        self.errors.push(
                            CheckError::new(
                                crate::error::E1802,
                                format!(
                                    "expected handle `{exp_lbl}`, found `{got_lbl}` — handles \
                                     do not cross modules"
                                ),
                            )
                            .node(&apath)
                            .at(&file, 0, 0)
                            .with_span(self.current_span)
                            .expected(exp_lbl)
                            .found(got_lbl),
                        );
                    }
                }
            }
        }
    }

    fn check_numeric_operand(&mut self, ty: &Type, node_path: &PathRef<'_>) {
        // Skip unknowns, vars, deferred — only fire on concrete non-numeric types.
        if ty.is_deferred() || matches!(ty, Type::Unknown | Type::Var(_)) {
            return;
        }
        // An `Option` or `Result` operand is not numeric, but saying so is the
        // WRONG account of it: the mistake is the unhandled wrapper, not the
        // arithmetic, and `check_not_option_used_as_value` /
        // `check_not_result_used_as_value` already reported it at this span with
        // the repair. Both now carry hints, so without this guard the reader
        // gets two hint-bearing diagnostics for one mistake and the collapse
        // cannot choose between them.
        if ty.is_option() || matches!(ty, Type::Result(_, _)) {
            return;
        }
        if !ty.is_numeric() {
            let file = self.file.clone();
            // E0301, not E0102, and WITH a hint — both deliberate.
            //
            // Infer reports the same failure as a bare E0102 ("type mismatch in
            // arithmetic operands"), so one mistake produced two diagnostics at
            // one span and neither carried a repair.
            // `collapse_refined_type_errors` drops an E0102 when a hint-bearing
            // E03xx covers its span, so stating this one properly makes the
            // duplicate disappear through the existing rule instead of a new one.
            let hint = match ty {
                Type::Bool => "`bool` is not a number — combine conditions with \
                               `&&` / `||` / `!`, and compare with `==`"
                    .to_string(),
                Type::Str => "`+` joins two `str`s, but not a `str` and a number — \
                              convert first: `s + to_str(n)`"
                    .to_string(),
                other => format!(
                    "arithmetic is for numbers (`i64`/`f64`); `+` also joins two \
                     `str`s or two arrays, but `{}` is neither",
                    other.display()
                ),
            };
            self.errors.push(
                CheckError::new(
                    E0301,
                    format!("arithmetic operand has non-numeric type {}", ty.display()),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(self.current_span)
                .expected("numeric type (i64, f64, i32, …)")
                .found(ty.display())
                .fix(hint),
            );
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R05 / R06 — argument count and types
    // ─────────────────────────────────────────────────────────────────────────

    fn check_call_arity_and_types(
        &mut self,
        name: &str,
        args: &[Expr],
        node_path: &PathRef<'_>,
        scope: &mut FxHashMap<String, Type>,
    ) {
        let sig = match self.call_sig(name, args).cloned() {
            Option::Some(s) => s,
            Option::None => return, // Unknown function — inference handles it.
        };
        self.check_args_against_sig(name, &sig, args, node_path, scope);

        // E0504 — trait bound satisfaction check.
        // For each (type_param, bounds) on this function, find which args use that
        // type param and check that the concrete resolved type implements each bound.
        self.check_trait_bounds(name, args, node_path, scope, &sig);
    }

    /// R05/R06 for a call by `name` whose callee has signature `sig`: a named
    /// fn's, or (O-SF-01) the `fn(..) -> ..` type of the fn value it holds.
    fn check_args_against_sig(
        &mut self,
        name: &str,
        sig: &FnSig,
        args: &[Expr],
        node_path: &PathRef<'_>,
        scope: &FxHashMap<String, Type>,
    ) {
        // R05 — argument count.
        if args.len() != sig.params.len() {
            let file = self.file.clone();
            let span = self.current_span;
            let expected_n = sig.params.len();
            let got_n = args.len();
            // Spell out the expected signature so the user sees what's missing
            // (`_` for a param of unknown type, e.g. an unannotated lambda's).
            let sig_render = if expected_n == 0 {
                format!("`{name}()`")
            } else {
                let params: Vec<String> = sig
                    .params
                    .iter()
                    .map(|p| match p {
                        Type::Unknown => "_".to_string(),
                        p => p.display(),
                    })
                    .collect();
                format!("`{name}({})`", params.join(", "))
            };
            let hint = if got_n < expected_n {
                let missing = expected_n - got_n;
                format!("you supplied {got_n}; supply {missing} more (signature: {sig_render})")
            } else {
                let extra = got_n - expected_n;
                format!("you supplied {got_n}; remove {extra} (signature: {sig_render})")
            };
            self.errors.push(
                CheckError::new(
                    E0305,
                    format!(
                        "function `{name}` takes {expected_n} argument{} but {got_n} {} supplied",
                        if expected_n == 1 { "" } else { "s" },
                        if got_n == 1 { "was" } else { "were" },
                    ),
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(span)
                .expected(expected_n.to_string())
                .found(got_n.to_string())
                .fix(hint),
            );
            // Continue so R06 can fire on the arguments we do have.
        }

        // R06 — argument types.
        // Bindings for the type parameters a builtin signature names more than
        // once (`arr_push([T], T)`, `arr_contains`, `arr_index_of`,
        // `arr_concat`): tp name → (arg index that bound it, concrete type).
        let mut tp_bindings: HashMap<String, (usize, Type)> = HashMap::new();
        for (i, (arg, param_ty)) in args.iter().zip(sig.params.iter()).enumerate() {
            let arg_path = node_path.idx("arg", i);
            let arg_ty = self.resolve_expr_type(arg, &arg_path, scope);

            // A generic slot accepts ANY type — but the same `T` in two slots
            // must be the SAME type, or "generic" would just mean "untyped".
            // `arr_push([1, 2], "str")` binds T=i64 then T=str: refuse.
            let mut bindings: Vec<(String, Type)> = Vec::new();
            collect_builtin_type_param_bindings(param_ty, &arg_ty, &mut bindings);
            let mut conflicted = false;
            for (tp, bound) in bindings {
                match tp_bindings.get(&tp) {
                    Option::Some((first_i, first_ty)) => {
                        if *first_ty != bound
                            && !is_integer_widening(&bound, first_ty)
                            && !is_integer_widening(first_ty, &bound)
                        {
                            let file = self.file.clone();
                            let span = self.current_span;
                            let first_disp = first_ty.display();
                            let bound_disp = bound.display();
                            let first_i = *first_i;
                            self.errors.push(
                                CheckError::new(
                                    E0306,
                                    format!(
                                        "argument {i} of `{name}` has the wrong type — the \
                                         element type `{tp}` was already fixed to \
                                         `{first_disp}` by argument {first_i}"
                                    ),
                                )
                                .node(&arg_path)
                                .at(&file, 0, 0)
                                .with_span(span)
                                .expected(first_disp.clone())
                                .found(bound_disp)
                                .fix(format!(
                                    "`{name}` is generic but not heterogeneous — every `{tp}` \
                                     slot must be the same type; pass a `{first_disp}` here, or \
                                     make argument {first_i} match"
                                )),
                            );
                            conflicted = true;
                        }
                    }
                    Option::None => {
                        tp_bindings.insert(tp, (i, bound));
                    }
                }
            }
            if conflicted {
                continue;
            }

            // A *concrete wrapper* arg (`()`, `Option<_>`, `Result<_,_>`) can
            // never satisfy a *deferred opaque* parameter (`Dict`, `Uncertain`,
            // `Temporal`, `Goal`). This must run BEFORE the deferred/unknown skip
            // below, which fires on `param_ty.is_deferred()` REGARDLESS of the
            // arg — so it would swallow a provably-wrong arg.
            //
            // The trap: builtins like `dict_set`/`dict_inc` mutate in place and
            // return `()`, `dict_get` returns `Option<V>`, `dict_to_str` returns
            // `Result<str,str>` — and their first param is the deferred `Dict`.
            // Feeding any of those back into a `Dict` slot —
            //     dict_set(dict_set(d,…),…)   // () into Dict
            //     dict_set(dict_get(d,k),…)   // Option into Dict
            //     dict_len(dict_to_str(d))    // Result into Dict
            // — was waved through by the deferred-skip and surfaced only as an
            // interpreter panic ("expected dict, got Option") or a codegen E0701,
            // never as a clean compile-time error.
            //
            // These wrapper variants are fully concrete and are NEVER what a
            // deferred opaque type unifies to (`Type::Deferred` only ever wraps
            // Dict/Uncertain/Temporal/Goal — checked: it never wraps
            // Option/Result/Unit). A generic *value* slot (`dict_set`'s `v: T`)
            // is `Type::TypeParam`, NOT deferred — so legitimately storing an
            // `Option` as a dict value is unaffected.
            // M4: a NAMED function passed where a closure is expected.
            //
            // `arr_map([1,2,3], double)` passed `axon check` and then PANICKED at
            // run with "undefined identifier `double`" — a check/run soundness
            // divergence, and the interpreter is this project's reference oracle,
            // so the checker accepting it is the bug. Passing a named fn to a
            // higher-order builtin is the first thing a model writes.
            //
            // Refused rather than supported: making the interpreter resolve
            // fn-names-as-values would oblige native codegen to match or create
            // an interp/native divergence (invariant I-2), which is a language
            // feature, not a fix. The diagnostic names the working form instead,
            // so the reader is one edit away rather than stuck.
            // A builtin's `fn(T) -> U` parameter parses to `Type::Fn` (CS2-3a);
            // inference unifies the closure with it, and this keeps the arity
            // check because its message names the shape to write.
            if matches!(param_ty, Type::Fn(..)) {
                // A LAMBDA with the wrong number of parameters. The expected
                // count is already declarative — `arr_map`'s param type is
                // `fn(T) -> U` (one), `arr_fold`'s is `fn(U, T) -> U` (two) —
                // but nothing compared it to what was written, so
                // `arr_map(&xs, |a, b| a + b)` type-checked clean and panicked
                // at run time with `lambda: expected 2 args, got 1`.
                //
                // Measured across the higher-order builtins: 7 of 8 accepted a
                // wrong-arity closure and deferred the failure to run time.
                // Check-clean-then-panic is the worst feedback available — the
                // reader is told nothing at the moment they could act on it.
                if let Expr::Lambda { params, .. } = arg {
                    if let Some(want) = closure_arity(param_ty) {
                        let got = params.len();
                        if got != want {
                            let file = self.file.clone();
                            let pname = format!("argument {}", i + 1);
                            self.errors.push(
                                CheckError::new(
                                    E0306,
                                    format!(
                                        "the closure passed as {pname} to `{name}` takes \
                                         {got} parameter{} but {want} {} expected",
                                        if got == 1 { "" } else { "s" },
                                        if want == 1 { "is" } else { "are" },
                                    ),
                                )
                                .node("call")
                                .at(&file, 0, 0)
                                .with_span(self.current_span)
                                .fix(format!(
                                    "`{name}` calls it as `{}` — write {}",
                                    param_ty.display(),
                                    lambda_shape_hint(want),
                                )),
                            );
                        }
                    }
                }
                // A named fn passed as a value is a first-class closure (AX-25),
                // so it gets the same arity check the lambda form gets above:
                // `arr_fold(&xs, 0, inc)` with a one-parameter `inc` would
                // otherwise check clean and fail when the builtin calls it.
                if let Expr::Ident(callee) = arg {
                    let is_local = scope.contains_key(callee);
                    let callee_arity = if is_local {
                        None
                    } else {
                        self.fn_sigs.get(callee).map(|s| s.params.len())
                    };
                    if let (Some(got), Some(want)) = (callee_arity, closure_arity(param_ty)) {
                        if got != want {
                            let file = self.file.clone();
                            self.errors.push(
                                CheckError::new(
                                    E0306,
                                    format!(
                                        "the function `{callee}` passed as argument {} to \
                                         `{name}` takes {got} parameter{} but {want} {} \
                                         expected",
                                        i + 1,
                                        if got == 1 { "" } else { "s" },
                                        if want == 1 { "is" } else { "are" },
                                    ),
                                )
                                .node(&arg_path)
                                .at(&file, 0, 0)
                                .with_span(self.current_span)
                                .fix(format!(
                                    "`{name}` calls it as `{}` — pass a function of that \
                                     shape, or adapt it with {}",
                                    param_ty.display(),
                                    lambda_shape_hint(want),
                                )),
                            );
                            continue;
                        }
                    }
                }
            }

            let arg_is_concrete_wrapper =
                matches!(arg_ty, Type::Unit | Type::Option(_) | Type::Result(_, _));
            // Only an *opaque* deferred param (Dict/Uncertain/Temporal/Goal)
            // rejects these wrappers. A bare generic type-param also resolves to
            // `Type::Deferred` (e.g. `dict_set`'s value `v: T` → `Deferred("T")`),
            // but a `T` slot legitimately accepts ANY value — including an
            // `Option` stored as a dict value. Distinguish the two by the
            // deferred name: an opaque type starts with a DEFERRED_PREFIXES entry;
            // a type-param (`T`, `K`, `V`, `E`) does not.
            let param_is_opaque_deferred = matches!(param_ty, Type::Deferred(n)
                if DEFERRED_PREFIXES.iter().any(|p| n.starts_with(p)));
            if arg_is_concrete_wrapper && param_is_opaque_deferred {
                let file = self.file.clone();
                let span = self.current_span;
                // Friendlier `found` label: the inner of these synthesized
                // wrappers is `Unknown` (the payload is genuinely unresolved),
                // which would render as `Option<<unknown>>`. Show `Option<_>` /
                // `Result<_,_>` / `()` instead.
                let found_disp = match &arg_ty {
                    Type::Unit => "()".to_string(),
                    Type::Option(_) => "Option<_>".to_string(),
                    _ => "Result<_, _>".to_string(),
                };
                let hint = match &arg_ty {
                    Type::Unit => format!(
                        "this argument is `()` — the value of a `()`-returning call (e.g. \
                         `dict_set`/`dict_inc` mutate in place and return `()`); bind the \
                         original `{}` to a variable and pass that instead of nesting the call",
                        param_ty.display()
                    ),
                    Type::Option(_) => format!(
                        "this argument is an `{found_disp}` (e.g. from `dict_get`); unwrap it \
                         with `match`/`unwrap_or` to obtain a `{}` before passing it",
                        param_ty.display()
                    ),
                    _ => format!(
                        "this argument is a `{found_disp}` (e.g. from `dict_to_str`); unwrap it \
                         with `match`/`?` to obtain a `{}` before passing it",
                        param_ty.display()
                    ),
                };
                self.errors.push(
                    CheckError::new(
                        E0306,
                        format!("argument {i} of `{name}` has the wrong type"),
                    )
                    .node(&arg_path)
                    .at(&file, 0, 0)
                    .with_span(span)
                    .expected(param_ty.display())
                    .found(found_disp)
                    .fix(hint),
                );
                continue;
            }

            // R19: a literal int arg coerces to a fixed-width/unsigned param —
            // infer owns the coercion + E1900 range-check, so don't double-report
            // E0306 here. Sound: only *literals* coerce; a non-literal int →
            // narrower/unsigned still mismatches, and unsigned arithmetic stays
            // rejected until Slice B (I-9, no i64-backed half-measure).
            if matches!(arg, Expr::Literal(crate::ast::Literal::Int(_)))
                && is_int_width(param_ty)
                && is_int_width(&arg_ty)
                && *param_ty != arg_ty
            {
                continue;
            }

            // Skip when either side is unresolved or deferred (R12).
            // Also skip when either type recursively contains TypeParam/Unknown (generic callers).
            if arg_ty == Type::Unknown
                || *param_ty == Type::Unknown
                || matches!(arg_ty, Type::Var(_))
                || matches!(param_ty, Type::Var(_))
                || arg_ty.is_deferred()
                || param_ty.is_deferred()
                || type_contains_unresolved(&arg_ty)
                || type_contains_unresolved(param_ty)
                // `len` accepts a slice/array as well as its declared `str` param
                // (the interpreter handles both); mirrors the infer special-case.
                || (name == "len" && matches!(arg_ty, Type::Slice(_)))
                // `to_str` is polymorphic over scalars (i64/i32/.../f64/bool);
                // the interpreter dispatches on the runtime value (BUG_HUNT #29).
                // Mirrors the infer special-case. A non-scalar arg still flows to
                // the declared `i64` param and errors below.
                || (name == "to_str" && (arg_ty.is_scalar() || arg_ty.is_str()))
            {
                continue;
            }

            // R01 specialisation: if the arg is Option<T> and the param
            // expects the inner T, emit E0301 rather than E0306.
            if let Type::Option(inner) = &arg_ty {
                if **inner == *param_ty {
                    let file = self.file.clone();
                    let span = self.current_span;
                    self.errors.push(
                        CheckError::new(
                            E0301,
                            format!(
                                "argument {i} of `{name}` has type `Option<{inner_disp}>`, but \
                                 the parameter expects `{param_disp}` — the `Option` must be \
                                 unwrapped first",
                                inner_disp = inner.display(),
                                param_disp = param_ty.display(),
                            ),
                        )
                        .node(&arg_path)
                        .at(&file, 0, 0)
                        .with_span(span)
                        .expected(param_ty.display())
                        .found(arg_ty.display())
                        // Same correction as E0301's: `arg.unwrap_or(default)`
                        // is not Axon, and E0403 refuses it by name.
                        .fix(format!(
                            "match it first and pass the result: \
                             `let v = match arg {{ Some(v) => v  None => … }}` — `v` is a `{}`",
                            param_ty.display()
                        )),
                    );
                    continue;
                }
            }

            // Generic R06 type mismatch.
            // Fix #16: include function name and parameter index for clarity.
            // Allow implicit integer widening (e.g. i32 arg where i64 expected).
            // Allow concrete type coercion to dyn Trait when the type implements the trait.
            let dyn_coercion_ok = if let Type::DynTrait(trait_name) = param_ty {
                let concrete_name = match &arg_ty {
                    Type::Struct(n) | Type::Enum(n) => Some(n.as_str()),
                    _ => None,
                };
                concrete_name
                    .map(|n| {
                        self.impl_table
                            .get(n)
                            .map(|set| set.contains(trait_name.as_str()))
                            .unwrap_or(false)
                    })
                    .unwrap_or(false)
            } else {
                false
            };
            if arg_ty != *param_ty && !is_integer_widening(&arg_ty, param_ty) && !dyn_coercion_ok {
                let file = self.file.clone();
                let span = self.current_span;
                let expected_disp = param_ty.display();
                let found_disp = arg_ty.display();
                // Be specific when the mismatch is a common conversion the user
                // can fix in-place (e.g. integer narrowing, str ↔ String, etc.).
                let hint = if is_integer_widening(param_ty, &arg_ty) {
                    format!(
                        "argument is `{found_disp}` but parameter is `{expected_disp}`; \
                         narrow with `as {expected_disp}` (truncation may occur)"
                    )
                } else if matches!(arg_ty, Type::I64 | Type::I32 | Type::I16 | Type::I8)
                    && matches!(param_ty, Type::F64 | Type::F32)
                {
                    format!("convert with `as {expected_disp}` to widen the integer to a float")
                } else if matches!(param_ty, Type::Str)
                    && matches!(arg_ty, Type::I64 | Type::I32 | Type::I16 | Type::I8)
                {
                    // A `str` parameter handed an integer. The generic advice below
                    // ("cast with `as str`") is ACTIVELY WRONG here: there is no
                    // int->str cast, and `to_str` yields the number's DIGITS, not a
                    // character. Measured against the RLM harness this is the blocker
                    // on 3 of 8 tasks — the model writes
                    // `str_contains(vowels, char_at(s, i))` or `char_at(s, i) == " "`,
                    // because per-character work is the obvious approach and
                    // `char_at` returns a BYTE VALUE. Pointing it at `as str` burns
                    // the whole repair round, so name the idiom that works.
                    //
                    // `char_at` is named unconditionally rather than only when the
                    // argument is literally a `char_at(...)` call: the usual shape
                    // binds it first (`let c = char_at(s, i)`) and passes the
                    // IDENTIFIER, which this check cannot trace back. An int where a
                    // str is expected is overwhelmingly char_at-derived in string
                    // code, so the mention earns its place even when it is not.
                    format!(
                        "expected `str`, found `{found_disp}` — there is no `as str` cast, and \
                         `to_str(x)` gives a number's DIGITS. If this value came from \
                         `char_at` (which returns a BYTE VALUE), use `str_slice(s, i, i + 1)` \
                         for a one-character `str` instead"
                    )
                } else if matches!(param_ty, Type::Str) && matches!(arg_ty, Type::Slice(_)) {
                    // A `str` parameter handed a COLLECTION. Same defect as the
                    // int->str case above: the generic advice says "cast with `as
                    // str`", and there is no such cast from an array. Measured
                    // against the RLM harness this is the single most common error
                    // the model produces -- 11 of 18 errors in one 8-run sweep were
                    // `str_split`/`str_chars` on a `[Row]` or `[str]`, and every one
                    // of them was told to cast.
                    //
                    // The shape is always the same: the raw text was parsed ONCE
                    // into an array, and a later step reaches for text again and
                    // grabs the parsed binding. The repair is never a cast; it is
                    // either "use the arr_ functions" or "index one element out
                    // first", so name both.
                    format!(
                        "expected `str`, found `{found_disp}` — there is no `as str` cast from a \
                         collection. `{found_disp}` has already been parsed out of text; work on \
                         it with the `arr_` functions, or index ONE element out first if you need \
                         its text (`str_split(xs[0], \",\")`)"
                    )
                } else {
                    format!(
                        "expected `{expected_disp}`, found `{found_disp}` — \
                         change the argument's type or cast with `as {expected_disp}` if compatible"
                    )
                };
                self.errors.push(
                    CheckError::new(
                        E0306,
                        // The expected/found pair is carried by the structured
                        // `.expected()/.found()` fields below; every renderer
                        // (CLI JSON, `display()`, LSP) re-appends it, so keep it
                        // out of the message itself to avoid printing it twice
                        // (cf. E0307). The `i` index + `name` stay in the message.
                        format!("argument {i} of `{name}` has the wrong type"),
                    )
                    .node(&arg_path)
                    .at(&file, 0, 0)
                    .with_span(span)
                    .expected(expected_disp.clone())
                    .found(found_disp.clone())
                    .fix(hint),
                );
            }
        }
    }

    fn check_trait_bounds(
        &mut self,
        fn_name: &str,
        args: &[Expr],
        node_path: &PathRef<'_>,
        scope: &mut FxHashMap<String, Type>,
        sig: &FnSig,
    ) {
        let bounds = match self.fn_bounds.get(fn_name).cloned() {
            Some(b) if !b.is_empty() => b,
            _ => return,
        };

        // For each (param_name → concrete Type) mapping derived from inference,
        // we use the sig's param types: if sig param is TypeParam("T"), match against
        // the concrete arg type resolved at the call site.
        for (type_param_name, trait_names) in &bounds {
            // Find which parameter positions declare this type param.
            for (i, param_ty) in sig.params.iter().enumerate() {
                if !matches!(param_ty, Type::TypeParam(n) if n == type_param_name) {
                    continue;
                }
                let Some(arg) = args.get(i) else { continue };
                let arg_path = node_path.idx("arg", i);
                let arg_ty = self.resolve_expr_type(arg, &arg_path, scope);

                // Skip if unresolved.
                if matches!(arg_ty, Type::Unknown | Type::Var(_) | Type::TypeParam(_)) {
                    continue;
                }

                // Get the type name to look up in impl_table.
                let type_name = match &arg_ty {
                    Type::Struct(n) | Type::Enum(n) => n.clone(),
                    Type::I64 => "i64".into(),
                    Type::I32 => "i32".into(),
                    Type::I16 => "i16".into(),
                    Type::I8 => "i8".into(),
                    Type::U64 => "u64".into(),
                    Type::U32 => "u32".into(),
                    Type::U16 => "u16".into(),
                    Type::U8 => "u8".into(),
                    Type::F64 => "f64".into(),
                    Type::F32 => "f32".into(),
                    Type::Bool => "bool".into(),
                    Type::Str => "str".into(),
                    _ => continue,
                };

                for trait_name in trait_names {
                    let implements = self
                        .impl_table
                        .get(&type_name)
                        .map(|set| set.contains(trait_name.as_str()))
                        .unwrap_or(false);

                    if !implements {
                        let file = self.file.clone();
                        self.errors.push(
                            CheckError::new(
                                E0504,
                                format!(
                                    "fn `{fn_name}` requires `{type_param_name}: {trait_name}`, \
                                     but `{type_name}` does not implement `{trait_name}`",
                                ),
                            )
                            .node(&arg_path)
                            .at(&file, 0, 0)
                            .with_span(self.current_span)
                            .fix(format!("add `impl {trait_name} for {type_name} {{ ... }}`")),
                        );
                    }
                }
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R04 — match exhaustiveness for Option and Result
    // ─────────────────────────────────────────────────────────────────────────

    /// E0409: a `Pattern::Ident` whose expected type is enum `E` and whose
    /// name is a variant of `E` binds a new variable that matches every `E`
    /// (the interpreter and codegen bind every bare name), so `Green =>` is a
    /// catch-all, not a comparison. Walks `pat` with its expected type through
    /// `Some`/`None`, `Ok`/`Err`, tuples and variant fields; stops where the
    /// type is unknown. A shorthand field (`E::V { f }`) and the parser's
    /// `__`-prefixed synthetic names are pure bindings and are skipped.
    fn check_bare_variant_patterns(&mut self, pat: &Pattern, ty: &Type, node_path: &PathRef<'_>) {
        match pat {
            Pattern::Ident(n) => {
                if n.starts_with("__") {
                    return;
                }
                let enum_name = match ty {
                    Type::Enum(e) => e,
                    Type::Struct(e) if self.enum_variants.contains_key(e) => e,
                    _ => return,
                };
                if !self
                    .enum_variants
                    .get(enum_name)
                    .is_some_and(|vs| vs.iter().any(|v| v == n))
                {
                    return;
                }
                let qualified = format!("{enum_name}::{n}");
                let help = match self.enum_variant_fields.get(&qualified) {
                    Some(fs) if !fs.is_empty() => {
                        format!("write `{qualified} {{ {} }}`", fs.join(", "))
                    }
                    _ => format!("write `{qualified}`"),
                };
                let file = self.file.clone();
                self.errors.push(
                    CheckError::new(
                        crate::error::E0409,
                        format!(
                            "`{n}` in a pattern binds a new variable that matches every \
                             `{enum_name}`; it does not compare against the variant `{qualified}`"
                        ),
                    )
                    .node(node_path)
                    .at(&file, 0, 0)
                    .with_span(self.current_span)
                    .fix(help),
                );
            }
            Pattern::Some(inner) => {
                if let Type::Option(t) = ty {
                    self.check_bare_variant_patterns(inner, t, node_path);
                }
            }
            Pattern::Ok(inner) => {
                if let Type::Result(t, _) = ty {
                    self.check_bare_variant_patterns(inner, t, node_path);
                }
            }
            Pattern::Err(inner) => {
                if let Type::Result(_, e) = ty {
                    self.check_bare_variant_patterns(inner, e, node_path);
                }
            }
            Pattern::Tuple(elems) => {
                if let Type::Tuple(tys) = ty {
                    if tys.len() == elems.len() {
                        for (p, t) in elems.iter().zip(tys) {
                            self.check_bare_variant_patterns(p, t, node_path);
                        }
                    }
                }
            }
            Pattern::Struct { name, fields } => {
                // The variant's own path names its enum; a bare `V { .. }`
                // takes the enum from the expected type.
                let mut segs = name.rsplit("::");
                let variant = segs.next().unwrap_or(name);
                let enum_name = match (segs.next(), ty) {
                    (Some(e), _) => e,
                    (None, Type::Enum(e)) => e.as_str(),
                    (None, Type::Struct(e)) if self.enum_variants.contains_key(e) => e.as_str(),
                    _ => return,
                };
                let key = format!("{enum_name}::{variant}");
                let (Some(names), Some(tys)) = (
                    self.enum_variant_fields.get(&key),
                    self.enum_variant_field_types.get(&key),
                ) else {
                    return;
                };
                let typed: Vec<(&Pattern, Type)> = fields
                    .iter()
                    .filter(|(fname, fpat)| !matches!(fpat, Pattern::Ident(b) if b == fname))
                    .filter_map(|(fname, fpat)| {
                        let i = names.iter().position(|k| k == fname)?;
                        Some((fpat, tys.get(i)?.clone()))
                    })
                    .collect();
                for (p, t) in typed {
                    self.check_bare_variant_patterns(p, &t, node_path);
                }
            }
            Pattern::Wildcard | Pattern::Literal(_) | Pattern::None => {}
        }
    }

    /// E0405 (CS5-5, carries CS4-5; O-AF-04): a qualified pattern `D::Up`
    /// matched against a value of another enum `C` can never match, so its arm
    /// is dead (the interpreter and VM compare the full `D::Up` name; `en`,
    /// where `C` also has an `Up`, runs the catch-all). Walks `pat` with its
    /// expected type through `Some`/`Ok`/`Err` and tuples (NH-2 (a)); called
    /// from `match` (and so `if let`) and `while let`. Only a known variant of a
    /// known enum other than the subject's is refused: an unknown one keeps its
    /// E0001 alone. Enum NAMES are compared (no type args).
    fn check_foreign_variant_patterns(&mut self, pat: &Pattern, ty: &Type, node_path: &PathRef<'_>) {
        match pat {
            Pattern::Some(inner) => {
                if let Type::Option(t) = ty {
                    self.check_foreign_variant_patterns(inner, t, node_path);
                }
            }
            Pattern::Ok(inner) => {
                if let Type::Result(t, _) = ty {
                    self.check_foreign_variant_patterns(inner, t, node_path);
                }
            }
            Pattern::Err(inner) => {
                if let Type::Result(_, e) = ty {
                    self.check_foreign_variant_patterns(inner, e, node_path);
                }
            }
            Pattern::Tuple(elems) => {
                if let Type::Tuple(tys) = ty {
                    if tys.len() == elems.len() {
                        for (p, t) in elems.iter().zip(tys) {
                            self.check_foreign_variant_patterns(p, t, node_path);
                        }
                    }
                }
            }
            Pattern::Struct { name, .. } => {
                let subject_enum = match ty {
                    Type::Enum(e) => e,
                    Type::Struct(e) if self.enum_variants.contains_key(e) => e,
                    _ => return,
                };
                let Some((pat_enum, variant)) = name.rsplit_once("::") else {
                    return;
                };
                let known_variant = self
                    .enum_variants
                    .get(pat_enum)
                    .is_some_and(|vs| vs.iter().any(|v| v == variant));
                if pat_enum != subject_enum && known_variant {
                    let file = self.file.clone();
                    self.errors.push(
                        CheckError::new(
                            E0405,
                            format!(
                                "this match is on `{subject_enum}`, but `{name}` is a variant of \
                                 `{pat_enum}` — it can never match"
                            ),
                        )
                        .node(node_path)
                        .at(&file, 0, 0)
                        .with_span(self.current_span)
                        .expected(subject_enum.clone())
                        .found(pat_enum.to_string())
                        .fix(format!("use a `{subject_enum}::` variant")),
                    );
                }
            }
            Pattern::Ident(_) | Pattern::Wildcard | Pattern::Literal(_) | Pattern::None => {}
        }
    }

    fn check_match_exhaustiveness(
        &mut self,
        subject_ty: &Type,
        arms: &[MatchArm],
        node_path: &PathRef<'_>,
    ) {
        if subject_ty.is_deferred() {
            return;
        }

        // Unreachable-arm detection (W0004): a later arm whose head constructor
        // exactly duplicates an earlier one is dead code (`S::A => …  S::A => …`,
        // `None => …  None => …`, `0 => …  0 => …`). Only flag heads we can match
        // CONCLUSIVELY equal — skip bind/wildcard/deep-subpattern arms (a guard or
        // a sub-pattern difference can make a repeat reachable). The first
        // occurrence wins; warn on each subsequent duplicate.
        // LF-2: an `if let` whose pattern always matches gets its own W0004
        // (a tuple pattern included, which the generic loop does not see); its
        // only other finding would be the same catch-all arm.
        if !self.warn_irrefutable_if_let(arms, node_path) {
            let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
            let mut catch_all_seen = false;
            for arm in arms {
                let file = self.file.clone();
                // Any arm AFTER an unguarded catch-all (`_` or a bare binding) is
                // unreachable — the catch-all already matched everything.
                if catch_all_seen {
                    self.errors.push(
                        CheckError::warning(
                            crate::error::W0004,
                            "unreachable match arm: an earlier `_`/binding arm already covers every value".to_string(),
                        )
                        .node(node_path)
                        .at(&file, 0, 0)
                        .fix("remove this arm, or move it above the catch-all".to_string()),
                    );
                    continue;
                }
                // A guard makes even an identical head potentially reachable, and
                // a GUARDED catch-all does not actually cover everything.
                if arm.guard.is_some() {
                    continue;
                }
                if matches!(arm.pattern, Pattern::Wildcard | Pattern::Ident(_)) {
                    catch_all_seen = true;
                    continue;
                }
                if let Some(key) = conclusive_pattern_key(&arm.pattern) {
                    if !seen.insert(key.clone()) {
                        self.errors.push(
                            CheckError::warning(
                                crate::error::W0004,
                                format!("unreachable match arm: `{key}` is already covered by an earlier arm"),
                            )
                            .node(node_path)
                            .at(&file, 0, 0)
                            .fix("remove the duplicate arm, or change its pattern".to_string()),
                        );
                    }
                }
            }
        }

        // Literal-pattern type check (E0405): a literal pattern whose type can't
        // match the subject is always-dead (`match n /*i64*/ { "x" => … }`,
        // `match b /*bool*/ { 5 => … }`). Silently fell through to a catch-all
        // before. Only fires when the subject is a concrete scalar and the
        // literal's type definitively differs (i64/i32 are mutually compatible).
        if let Some(subj) = scalar_kind(subject_ty) {
            for arm in arms {
                if let Pattern::Literal(lit) = &arm.pattern {
                    let lit_kind = literal_scalar_kind(lit);
                    if lit_kind != subj {
                        let file = self.file.clone();
                        self.errors.push(
                            CheckError::new(
                                E0405,
                                format!(
                                    "this match is on `{}`, but the pattern is a `{lit_kind}` literal — it can never match",
                                    subject_ty.display()
                                ),
                            )
                            .node(node_path)
                            .at(&file, 0, 0).with_span(self.current_span)
                            .expected(subj.to_string())
                            .found(lit_kind.to_string())
                            .fix(format!("use a `{subj}` literal pattern, or match on a `{lit_kind}` value")),
                        );
                    }
                }
            }
        }

        // A wildcard pattern or a plain identifier covers all constructors —
        // unless it carries a guard: a guard can be false, so a guarded arm
        // covers nothing for exhaustiveness (CS2-4, E-7).
        let has_wildcard = arms.iter().any(|arm| {
            arm.guard.is_none() && matches!(arm.pattern, Pattern::Wildcard | Pattern::Ident(_))
        });

        if has_wildcard {
            return;
        }
        let unguarded = |a: &&MatchArm| a.guard.is_none();

        let file = self.file.clone();
        // The enum a subject's constructors come from (a sum type may reach
        // here as a `Struct`).
        let enum_name = match subject_ty {
            Type::Enum(n) => Some(n.as_str()),
            Type::Struct(n) if self.enum_variants.contains_key(n) => Some(n.as_str()),
            _ => None,
        };
        if let Type::Enum(enum_name) = subject_ty {
            // Each arm's destructured FIELD names must exist on the variant it
            // matches. Nothing else looked at them, so
            //
            //     type S = A { v: i64 } | B { w: i64 }
            //     match s { S::A { zz } => …  S::B { w } => … }
            //
            // passed `check` and then panicked "no match arm matched" —
            // which reads as a missing arm when the arm is right there and
            // only the field name is wrong. A struct LITERAL with a bad field
            // is E0101 and a struct PATTERN is a parse error; enum-variant
            // patterns were the one shape with no check.
            for arm in arms {
                let Pattern::Struct { name, fields } = &arm.pattern else {
                    continue;
                };
                let key = if name.contains("::") {
                    name.clone()
                } else {
                    format!("{enum_name}::{name}")
                };
                let Some(known) = self.enum_variant_fields.get(&key) else {
                    continue;
                };
                for (fname, _) in fields {
                    if !known.iter().any(|k| k == fname) {
                        let file = self.file.clone();
                        let span = self.current_span;
                        let listed = if known.is_empty() {
                            "it has none".to_string()
                        } else {
                            format!("`{}`", known.join("`, `"))
                        };
                        self.errors.push(
                            CheckError::new(
                                E0401,
                                format!("variant `{key}` has no field `{fname}`"),
                            )
                            .node(node_path)
                            .at(&file, 0, 0)
                            .with_span(span)
                            .fix(format!("`{key}` fields: {listed}")),
                        );
                    }
                }
            }
        }

        // A top-level constructor that no unguarded arm names keeps its own
        // message and fix-it: `missing Some(_) arm`, `missing variant 'B'`.
        let names_head = |want: &dyn Fn(&Pattern) -> bool| {
            arms.iter().filter(unguarded).any(|a| want(&a.pattern))
        };
        let mut missing: Vec<(String, String)> = Vec::new();
        match subject_ty {
            Type::Option(_) => {
                if !names_head(&|p| matches!(p, Pattern::Some(_))) {
                    missing.push((
                        "non-exhaustive match — missing Some(_) arm".to_string(),
                        "add arm: Some(v) => { /* handle value */ }".to_string(),
                    ));
                }
                if !names_head(&|p| matches!(p, Pattern::None)) {
                    missing.push((
                        "non-exhaustive match — missing None arm".to_string(),
                        "add arm: None => { /* handle missing */ }".to_string(),
                    ));
                }
            }
            Type::Result(_, _) => {
                if !names_head(&|p| matches!(p, Pattern::Ok(_))) {
                    missing.push((
                        "non-exhaustive match — missing Ok(_) arm".to_string(),
                        "add arm: Ok(v) => { /* handle success */ }".to_string(),
                    ));
                }
                if !names_head(&|p| matches!(p, Pattern::Err(_))) {
                    missing.push((
                        "non-exhaustive match — missing Err(_) arm".to_string(),
                        "add arm: Err(e) => { /* handle error */ }".to_string(),
                    ));
                }
            }
            _ => {
                let enum_name = enum_name.unwrap_or_default();
                for variant in self.enum_variants.get(enum_name).into_iter().flatten() {
                    let named = names_head(&|p| {
                        matches!(p, Pattern::Struct { name, .. }
                            if name.rsplit("::").next() == Some(variant.as_str()))
                    });
                    if named {
                        continue;
                    }
                    // CS3-5 (6): the fix-it is an arm that parses as written.
                    let fix = match self
                        .enum_variant_fields
                        .get(&format!("{enum_name}::{variant}"))
                    {
                        Some(fs) if !fs.is_empty() => format!(
                            "add arm: {enum_name}::{variant} {{ {} }} => {{ /* handle */ }}",
                            fs.iter()
                                .map(|f| format!("{f}: _"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        _ => format!("add arm: {enum_name}::{variant} => {{ /* handle */ }}"),
                    };
                    missing.push((
                        format!(
                            "non-exhaustive match on enum '{enum_name}' — \
                             missing variant '{variant}'"
                        ),
                        fix,
                    ));
                }
            }
        }
        if !missing.is_empty() {
            for (message, fix) in missing {
                self.errors.push(
                    CheckError::new(E0304, message)
                        .node(node_path)
                        .at(&file, 0, 0)
                        .with_span(self.current_span)
                        .fix(fix),
                );
            }
            return;
        }

        // CS3-1: is a value left that no unguarded arm matches? One usefulness
        // walk (Maranget 2007) over every subject whose constructors are known
        // or can be read off the patterns. The 256-combination cap refuses
        // only a tuple or scalar subject, as CS2-4 did (an irrefutable arm
        // exempts it); a walk over budget accepts.
        let capped = match subject_ty {
            Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::F32
            | Type::F64
            | Type::Decimal
            | Type::Str
            | Type::Bool
            | Type::Tuple(_) => true,
            Type::Option(_)
            | Type::Result(_, _)
            | Type::Var(_)
            | Type::Unknown
            | Type::TypeParam(_) => false,
            _ if enum_name.is_some() => false,
            _ => return,
        };
        let shown = if capped
            && self.cover_product(subject_ty).is_none()
            && !arms
                .iter()
                .filter(unguarded)
                .any(|a| self.pattern_irrefutable(&a.pattern))
        {
            None
        } else {
            let rows: Vec<Vec<&Pattern>> = arms
                .iter()
                .filter(unguarded)
                .map(|a| vec![&a.pattern])
                .collect();
            let mut leaves = 0usize;
            match self.usefulness(&rows, std::slice::from_ref(subject_ty), &mut leaves) {
                Walk::Covered | Walk::Undecided | Walk::OverBudget => return,
                Walk::Missing(w) => Some(w.concat()),
            }
        };
        let on = match subject_ty {
            Type::Var(_) | Type::Unknown => String::new(),
            _ => format!(" on `{}`", subject_ty.display()),
        };
        let message = match shown {
            None => format!(
                "non-exhaustive match{on} — more than 256 combinations to cover; add a `_ =>` arm"
            ),
            Some(w) if w.chars().all(|c| "_(), ".contains(c)) => {
                format!("non-exhaustive match{on} — add a `_ =>` arm")
            }
            Some(w) => format!(
                "non-exhaustive match{on} — no arm covers `{w}`; add that arm or a `_ =>` arm"
            ),
        };
        self.errors.push(
            CheckError::new(E0304, message)
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(self.current_span)
                .fix("add the missing arm, or a catch-all `_ => { /* handle */ }` (a guarded arm covers nothing)"),
        );
    }

    /// CS3-1: is the all-wildcard row useful against `rows` (Maranget,
    /// "Warnings for pattern matching", 2007)? `rows` holds one pattern per
    /// column of `tys`, one row per unguarded arm. `Missing` carries a value
    /// no row matches, one rendered pattern per column. A column whose
    /// constructors neither its type nor its patterns decide is `Undecided`
    /// (accept); more than [`WALK_BUDGET`] leaf checks is `OverBudget`.
    fn usefulness(&self, rows: &[Vec<&Pattern>], tys: &[Type], leaves: &mut usize) -> Walk {
        if rows.is_empty() || tys.is_empty() {
            *leaves += 1;
            if *leaves > WALK_BUDGET {
                return Walk::OverBudget;
            }
            return if rows.is_empty() {
                Walk::Missing(vec!["_".to_string(); tys.len()])
            } else {
                Walk::Covered
            };
        }
        let heads: Vec<&Pattern> = rows.iter().map(|r| r[0]).filter(|p| !is_wild(p)).collect();
        let ctors = if heads.is_empty() {
            Vec::new()
        } else {
            let sig = self
                .walk_sig(&tys[0])
                .filter(|s| sig_fits(s, &heads))
                .or_else(|| self.walk_sig_from_patterns(&heads));
            match sig {
                Some(Sig::Finite(ctors)) => ctors,
                Some(Sig::Infinite) => Vec::new(),
                None => return Walk::Undecided,
            }
        };
        // An incomplete signature (an infinite domain, or a constructor no
        // head names): only the rows whose head is a wildcard cover the rest.
        let absent = ctors
            .iter()
            .find(|(c, _)| !heads.iter().any(|h| ctor_matches(c, h)));
        if ctors.is_empty() || absent.is_some() {
            let default: Vec<Vec<&Pattern>> = rows
                .iter()
                .filter(|r| is_wild(r[0]))
                .map(|r| r[1..].to_vec())
                .collect();
            return match self.usefulness(&default, &tys[1..], leaves) {
                Walk::Missing(mut w) => {
                    let head = match absent {
                        Some((c, sub)) => render_ctor(c, &vec!["_".to_string(); sub.len()]),
                        None => "_".to_string(),
                    };
                    w.insert(0, head);
                    Walk::Missing(w)
                }
                other => other,
            };
        }
        // A complete signature: specialize per constructor. A wildcard head
        // expands to the constructor's arity of wildcards; a row whose head
        // is another constructor is dropped.
        for (c, sub) in &ctors {
            let spec: Vec<Vec<&Pattern>> = rows
                .iter()
                .filter_map(|r| {
                    let mut row = specialize(c, sub.len(), r[0])?;
                    row.extend_from_slice(&r[1..]);
                    Some(row)
                })
                .collect();
            let mut sub_tys = sub.clone();
            sub_tys.extend_from_slice(&tys[1..]);
            match self.usefulness(&spec, &sub_tys, leaves) {
                Walk::Covered => {}
                Walk::Missing(mut w) => {
                    let rest = w.split_off(sub.len());
                    let mut out = vec![render_ctor(c, &w)];
                    out.extend(rest);
                    return Walk::Missing(out);
                }
                other => return other,
            }
        }
        Walk::Covered
    }

    /// The constructors of `ty` with their field types (CS3-1); `None` when
    /// the type does not say (an unknown type, or an enum not declared here).
    fn walk_sig(&self, ty: &Type) -> Option<Sig> {
        Some(match ty {
            Type::Bool => Sig::Finite(vec![
                (Ctor::Bool(true), vec![]),
                (Ctor::Bool(false), vec![]),
            ]),
            Type::Option(t) => Sig::Finite(vec![
                (Ctor::Some, vec![(**t).clone()]),
                (Ctor::None, vec![]),
            ]),
            Type::Result(t, e) => Sig::Finite(vec![
                (Ctor::Ok, vec![(**t).clone()]),
                (Ctor::Err, vec![(**e).clone()]),
            ]),
            Type::Tuple(ts) => Sig::Finite(vec![(Ctor::Tuple(ts.len()), ts.clone())]),
            Type::Enum(n) | Type::Struct(n) if self.enum_variants.contains_key(n) => Sig::Finite(
                self.enum_variants[n]
                    .iter()
                    .map(|v| {
                        let key = format!("{n}::{v}");
                        let names = self
                            .enum_variant_fields
                            .get(&key)
                            .cloned()
                            .unwrap_or_default();
                        let tys = self.enum_variant_field_types.get(&key);
                        let field_tys = (0..names.len())
                            .map(|i| tys.and_then(|t| t.get(i)).cloned().unwrap_or(Type::Unknown))
                            .collect();
                        (Ctor::Variant(n.clone(), v.clone(), names), field_tys)
                    })
                    .collect(),
            ),
            Type::Struct(n) if self.struct_fields.contains_key(n) => {
                let (names, tys): (Vec<String>, Vec<Type>) =
                    self.struct_fields[n].iter().cloned().unzip();
                Sig::Finite(vec![(Ctor::Struct(n.clone(), names), tys)])
            }
            Type::Enum(_)
            | Type::Struct(_)
            | Type::Var(_)
            | Type::Unknown
            | Type::Deferred(_)
            | Type::TypeParam(_) => return None,
            _ => Sig::Infinite,
        })
    }

    /// The constructors of a column whose type does not decide them, read off
    /// its head patterns (CS3-1); `None` when the patterns do not decide them
    /// either (they disagree, or name an enum not declared here).
    fn walk_sig_from_patterns(&self, heads: &[&Pattern]) -> Option<Sig> {
        let sig = match heads.first()? {
            Pattern::Literal(crate::ast::Literal::Bool(_)) => self.walk_sig(&Type::Bool)?,
            Pattern::Literal(_) => Sig::Infinite,
            Pattern::Some(_) | Pattern::None => {
                self.walk_sig(&Type::Option(Box::new(Type::Unknown)))?
            }
            Pattern::Ok(_) | Pattern::Err(_) => self.walk_sig(&Type::Result(
                Box::new(Type::Unknown),
                Box::new(Type::Unknown),
            ))?,
            Pattern::Tuple(ps) => self.walk_sig(&Type::Tuple(vec![Type::Unknown; ps.len()]))?,
            Pattern::Struct { name, .. }
                if !name.contains("::") && self.struct_fields.contains_key(name) =>
            {
                self.walk_sig(&Type::Struct(name.clone()))?
            }
            Pattern::Struct { name, .. } => {
                let owner = match name.rsplit_once("::") {
                    Some((enum_name, _)) => enum_name,
                    None => {
                        let mut owners = self
                            .enum_variants
                            .iter()
                            .filter(|(_, vs)| vs.contains(name))
                            .map(|(e, _)| e.as_str());
                        let owner = owners.next()?;
                        if owners.next().is_some() {
                            return None;
                        }
                        owner
                    }
                };
                if !self.enum_variants.contains_key(owner) {
                    return None;
                }
                self.walk_sig(&Type::Enum(owner.to_string()))?
            }
            Pattern::Wildcard | Pattern::Ident(_) => return None,
        };
        sig_fits(&sig, heads).then_some(sig)
    }

    /// The CS2-4 combination count of a tuple or scalar subject: the product
    /// of its flattened components' constructor counts (bool 2, `Option` and
    /// `Result` 2, an enum its variants, anything else 1); `None` above 256.
    fn cover_product(&self, ty: &Type) -> Option<usize> {
        Some(match ty {
            Type::Tuple(ts) => {
                return ts.iter().try_fold(1usize, |acc, t| {
                    acc.checked_mul(self.cover_product(t)?)
                        .filter(|n| *n <= 256)
                })
            }
            Type::Bool | Type::Option(_) | Type::Result(_, _) => 2,
            Type::Enum(n) | Type::Struct(n) => self.enum_variants.get(n).map_or(1, Vec::len),
            _ => 1,
        })
    }

    /// LF-2: if `arms` is an `if let` desugar whose pattern is irrefutable
    /// (`if let x = e`, `if let (a, b) = t`, ...), push the `if let` W0004 and
    /// return true.
    fn warn_irrefutable_if_let(&mut self, arms: &[MatchArm], node_path: &PathRef<'_>) -> bool {
        if !crate::ast::is_if_let_desugar(arms)
            || arms[0].guard.is_some()
            || !self.pattern_irrefutable(&arms[0].pattern)
        {
            return false;
        }
        let file = self.file.clone();
        self.errors.push(
            CheckError::warning(
                crate::error::W0004,
                "irrefutable `if let`: the pattern always matches, so the `else` branch never runs"
                    .to_string(),
            )
            .node(node_path)
            .at(&file, 0, 0)
            .fix("write `let PAT = EXPR` (a tuple pattern) or drop the `if let`".to_string()),
        );
        true
    }

    /// A pattern that matches every value of its type: a binding, `_`, a tuple
    /// of irrefutable patterns, or a destructure of a known struct whose field
    /// patterns are irrefutable.
    fn pattern_irrefutable(&self, p: &Pattern) -> bool {
        match p {
            Pattern::Wildcard | Pattern::Ident(_) => true,
            Pattern::Tuple(ps) => ps.iter().all(|q| self.pattern_irrefutable(q)),
            Pattern::Struct { name, fields } => {
                !name.contains("::")
                    && self.struct_fields.contains_key(name)
                    && fields.iter().all(|(_, f)| self.pattern_irrefutable(f))
            }
            _ => false,
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R07 — return type agreement
    // ─────────────────────────────────────────────────────────────────────────

    fn check_return_type_match(
        &mut self,
        val_ty: &Type,
        node_path: &PathRef<'_>,
        _val_path: &PathRef<'_>,
    ) {
        // R12: deferred types are always compatible.
        if val_ty.is_deferred() {
            return;
        }

        let ret_ty = match &self.current_ret_ty {
            Option::Some(t) => t.clone(),
            Option::None => return,
        };

        if ret_ty.is_deferred() {
            return;
        }

        // Unknown on either side (including nested Unknown): let inference report the error.
        if *val_ty == Type::Unknown
            || ret_ty == Type::Unknown
            || matches!(val_ty, Type::Var(_))
            || matches!(&ret_ty, Type::Var(_))
            || type_contains_unresolved(val_ty)
            || type_contains_unresolved(&ret_ty)
        {
            return;
        }

        if *val_ty != ret_ty {
            let file = self.file.clone();
            let span = self.current_span;
            let expected = ret_ty.display();
            let found = val_ty.display();
            // Tailor the suggestion to common shapes: returning a value where
            // `()`/`Unit` is expected, or a bare T where Result<T,_> is expected.
            let hint = match (&ret_ty, val_ty) {
                (Type::Result(ok, _), v) if &**ok == v => {
                    format!("wrap the value with `Ok(...)` to return `{expected}`")
                }
                (Type::Option(inner), v) if &**inner == v => {
                    format!("wrap the value with `Some(...)` to return `{expected}`")
                }
                (Type::Unit, _) => "the function returns `()`; remove the trailing expression \
                     or end the block with `;`"
                    .to_string(),
                _ => format!(
                    "the function declares `-> {expected}`, but the body produces `{found}` — \
                     adjust the final expression (or change the declared return type)"
                ),
            };
            self.errors.push(
                CheckError::new(
                    E0307,
                    // The expected/found pair is carried by the structured
                    // `.expected()/.found()` fields below; every renderer
                    // (CLI JSON, `display()`, LSP) re-appends it, so keep it
                    // out of the message itself to avoid printing it twice. When
                    // both sides PRINT the same, the pair alone explains nothing,
                    // so the message names the hidden difference.
                    match hidden_type_difference(&ret_ty, val_ty) {
                        Some(diff) => {
                            format!("return type mismatch: the two types print alike, but {diff}")
                        }
                        None => "return type mismatch".to_string(),
                    },
                )
                .node(node_path)
                .at(&file, 0, 0)
                .with_span(span)
                .expected(expected)
                .found(found)
                .fix(hint),
            );
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R6 transitive taint — which fn params reach an exfiltration sink
    // ─────────────────────────────────────────────────────────────────────────

    /// Populate `self.exfiltrating_params` to a fixpoint. A parameter index of a
    /// function is "exfiltrating" when that parameter's value flows — as a direct
    /// identifier argument — into an exfiltration sink: a builtin sink
    /// (`ai_complete`/`ai_extract*`/`write_file`/`exec`), or another user fn at one
    /// of ITS already-known exfiltrating positions. Iterating to a fixpoint
    /// propagates taint through chains of helpers.
    fn compute_exfiltrating_params(&mut self, program: &Program) {
        // Collect the (name, param-names, body) of every user fn once — free fns
        // AND impl-block methods (keyed by the mangled `{Type}__{method}`, matching
        // infer's collect_sigs, so a MethodCall site can look the method up). Was
        // free-fns-only, so sensitive data laundered through a METHOD that forwards
        // an arg to a sink escaped E1206 (the MethodCall-vs-Call gap class).
        let ast_type_simple_name = |ty: &AxonType| -> String {
            match ty {
                AxonType::Named(n) => n.clone(),
                AxonType::Generic { base, .. } => base.clone(),
                _ => "Unknown".into(),
            }
        };
        let mut fns: Vec<(String, Vec<String>, &Expr)> = Vec::new();
        for item in &program.items {
            match item {
                Item::FnDef(f) => fns.push((
                    f.name.clone(),
                    f.params.iter().map(|p| p.name.clone()).collect(),
                    &f.body,
                )),
                Item::ImplBlock(blk) => {
                    let ty = ast_type_simple_name(&blk.for_type);
                    for m in &blk.methods {
                        fns.push((
                            format!("{ty}__{}", m.name),
                            m.params.iter().map(|p| p.name.clone()).collect(),
                            &m.body,
                        ));
                    }
                }
                _ => {}
            }
        }

        let mut changed = true;
        // Bounded by the number of (fn, param) pairs; the fixpoint converges
        // because the exfiltrating set only grows. The outer guard is a safety
        // cap against any pathological case.
        let max_rounds = fns.len() + 2;
        let mut rounds = 0;
        while changed && rounds <= max_rounds {
            changed = false;
            rounds += 1;
            for (fname, params, body) in &fns {
                for (idx, pname) in params.iter().enumerate() {
                    // (1) Param flows to an exfiltration sink.
                    if !self
                        .exfiltrating_params
                        .get(fname)
                        .is_some_and(|s| s.contains(&idx))
                        && self.param_reaches_sink(pname, body)
                    {
                        self.exfiltrating_params
                            .entry(fname.clone())
                            .or_default()
                            .insert(idx);
                        changed = true;
                    }
                    // (2) Param's sensitivity flows to the RETURN value.
                    if !self
                        .taint_returning_params
                        .get(fname)
                        .is_some_and(|s| s.contains(&idx))
                        && self.param_reaches_return(pname, body)
                    {
                        self.taint_returning_params
                            .entry(fname.clone())
                            .or_default()
                            .insert(idx);
                        changed = true;
                    }
                }
            }
        }
    }

    /// True when the parameter `pname` flows to the function's RETURN value: it
    /// appears (as the ident, a field of it, an index, an interpolation, or the
    /// result of calling a taint-returning fn with it) in a tail/return position.
    fn param_reaches_return(&self, pname: &str, body: &Expr) -> bool {
        self.expr_carries_param_taint(pname, self.tail_exprs(body).as_slice())
    }

    /// The set of expressions in RETURN position of a body: the block's trailing
    /// expression (recursively through nested blocks / if / match arms) plus every
    /// explicit `return <e>`.
    fn tail_exprs<'e>(&self, body: &'e Expr) -> Vec<&'e Expr> {
        let mut out = Vec::new();
        collect_return_exprs(body, &mut out);
        out
    }

    /// True if any of `exprs` carries the taint of param `pname` — directly
    /// (ident / field / index / fmtstr), or as the result of a call to a
    /// taint-returning fn whose tainted-arg position carries `pname`.
    fn expr_carries_param_taint(&self, pname: &str, exprs: &[&Expr]) -> bool {
        exprs.iter().any(|e| {
            if arg_carries_ident(e, pname) {
                return true;
            }
            if let Expr::Call { callee, args, .. } = e {
                if let Expr::Ident(cn) = callee.as_ref() {
                    if let Some(positions) = self.taint_returning_params.get(cn) {
                        for (i, arg) in args.iter().enumerate() {
                            if positions.contains(&i) && arg_carries_ident(arg, pname) {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        })
    }

    /// True when the identifier `pname` flows as a direct argument into an
    /// exfiltration sink anywhere in `body` (a builtin sink, or a user fn at one
    /// of its currently-known exfiltrating positions). Reads
    /// `self.exfiltrating_params` (the partial fixpoint).
    fn param_reaches_sink(&self, pname: &str, body: &Expr) -> bool {
        let mut found = false;
        self.walk_for_sink_flow(pname, body, &mut found);
        found
    }

    fn walk_for_sink_flow(&self, pname: &str, e: &Expr, found: &mut bool) {
        if *found {
            return;
        }
        if let Expr::Call { callee, args, .. } = e {
            if let Expr::Ident(callee_name) = callee.as_ref() {
                for (i, arg) in args.iter().enumerate() {
                    // Does this arg carry the parameter `pname`? Either the bare
                    // identifier, or a field access on it (`p.email`), or an
                    // interpolation that mentions it.
                    if arg_carries_ident(arg, pname) {
                        let is_builtin_sink = exfiltration_sink_kind(callee_name).is_some();
                        let is_user_sink = self
                            .exfiltrating_params
                            .get(callee_name)
                            .is_some_and(|s| s.contains(&i));
                        if is_builtin_sink || is_user_sink {
                            *found = true;
                            return;
                        }
                    }
                }
            }
        }
        // Recurse into every sub-expression.
        each_subexpr(e, &mut |sub| self.walk_for_sink_flow(pname, sub, found));
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R08 — unknown type annotation
    // ─────────────────────────────────────────────────────────────────────────

    /// `span` locates the ANNOTATION for the reader. `AxonType` carries no
    /// span of its own, so it has to come from the item that owns the
    /// annotation -- a param, a return type, a struct field. Without it E0308
    /// serialized with no line at all, and in a file with several functions
    /// "unknown type 'Widget'" does not say which annotation is wrong.
    fn check_axon_type(
        &mut self,
        ty: &AxonType,
        node_path: &PathRef<'_>,
        span: Option<crate::span::Span>,
    ) {
        match ty {
            AxonType::Named(name) => {
                // Suppress E0308 for names that are generic type parameters of the
                // enclosing function (e.g. `T` in `fn identity<T>(x: T) -> T`).
                if self.current_generic_params.contains_key(name.as_str()) {
                    return;
                }
                let known_enums = self.known_enums.clone();
                if !is_known_type_name(name, &self.struct_fields, &known_enums)
                    && !self.refinement_base.contains_key(name)
                {
                    let mut candidates: Vec<String> =
                        PRIMITIVE_NAMES.iter().map(|s| s.to_string()).collect();
                    for k in self.struct_fields.keys() {
                        candidates.push(k.clone());
                    }
                    for k in &known_enums {
                        candidates.push(k.clone());
                    }
                    // A type name borrowed from another language is a stronger
                    // signal than edit distance, and it is checked FIRST for
                    // that reason: `int` is not within the spelling cutoff of
                    // `i64`, so the reader used to get "check the type name" —
                    // which restates that the name is wrong and says nothing
                    // about what to write. Same class as `foreign_keyword_help`
                    // in the resolver, one tier up.
                    let fix = match foreign_type_help(name) {
                        Option::Some(h) => h,
                        Option::None => match closest_name(name, &candidates) {
                            Option::Some(s) => format!("did you mean '{s}'?"),
                            Option::None => "check the type name".to_string(),
                        },
                    };
                    let file = self.file.clone();
                    let mut e = CheckError::new(E0308, format!("unknown type '{name}'"))
                        .node(node_path)
                        .at(&file, 0, 0)
                        .with_span(self.current_span)
                        .fix(fix);
                    // Same arrangement as the E0403 site above: `.at(file, 0, 0)`
                    // is the serializer's "no location" sentinel, and
                    // `with_span` is what actually puts a line on it.
                    if let Some(sp) = span {
                        e = e.with_span(sp);
                    }
                    self.errors.push(e);
                }
            }
            AxonType::Result { ok, err } => {
                self.check_axon_type(ok, &node_path.child("ok"), span);
                self.check_axon_type(err, &node_path.child("err"), span);
            }
            AxonType::Option(inner) => {
                self.check_axon_type(inner, &node_path.child("inner"), span);
            }
            AxonType::Chan(inner)
            | AxonType::Slice(inner)
            | AxonType::Ref(inner)
            | AxonType::RefMut(inner)
            | AxonType::RawPtr(inner) => {
                self.check_axon_type(inner, &node_path.child("inner"), span);
            }
            AxonType::Generic { base, args } => {
                // Validate the base name (deferred prefixes are always OK).
                self.check_axon_type(
                    &AxonType::Named(base.clone()),
                    &node_path.child("base"),
                    span,
                );
                for (i, arg) in args.iter().enumerate() {
                    self.check_axon_type(arg, &node_path.idx("arg", i), span);
                }
            }
            AxonType::Fn { params, ret } => {
                for (i, p) in params.iter().enumerate() {
                    self.check_axon_type(p, &node_path.idx("param", i), span);
                }
                self.check_axon_type(ret, &node_path.child("ret"), span);
            }
            AxonType::TypeParam(_) => {}
            // Sealed only: the trait a `dyn` names is a name like any other
            // (amendment 117, loop findings 5, 8). It was a leaf, so a trait the
            // operator defined was refused by the merged check (E0004) while one
            // nothing defines was accepted.
            AxonType::DynTrait(tr) => {
                let here = span.unwrap_or(self.current_span);
                if self.sealed_at(here) && !self.trait_defs.contains_key(tr) {
                    self.check_axon_type(&AxonType::Named(tr.clone()), node_path, span);
                }
            }
            AxonType::Tuple(elems) => {
                for (i, elem) in elems.iter().enumerate() {
                    self.check_axon_type(elem, &node_path.idx("elem", i), span);
                }
            }
            AxonType::Union(members) => {
                // Each branch of a union is independently checked; an unknown
                // branch still triggers E0308 against that branch alone.
                for (i, m) in members.iter().enumerate() {
                    self.check_axon_type(m, &node_path.idx("union", i), span);
                }
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // R11 — field access on non-struct
    // ─────────────────────────────────────────────────────────────────────────

    fn check_field_access(&mut self, recv_ty: &Type, field: &str, node_path: &PathRef<'_>) {
        if recv_ty.is_deferred() {
            return; // R12
        }

        // Layer-1 ASI: Uncertain<T> / Temporal<T> have a fixed virtual field set.
        match recv_ty {
            Type::Uncertain(_) => {
                if !matches!(field, "value" | "confidence" | "source_tag") {
                    let file = self.file.clone();
                    self.errors.push(
                        CheckError::new(E0401, format!("Uncertain<T> has no field '{field}'"))
                            .node(node_path)
                            .at(&file, 0, 0)
                            .with_span(self.current_span)
                            // No `.found(field)`: the driver appends ", found {found}"
                            // and the field name isn't a type — it would render the
                            // nonsensical "has no field 'x', found x" (cf. 2bcee30).
                            // The valid field set rides `fix` (→ help).
                            .fix("Uncertain<T> fields: value, confidence, source_tag"),
                    );
                }
                return;
            }
            Type::Temporal(_) => {
                if !matches!(
                    field,
                    "value" | "confidence" | "horizon_ms" | "decay" | "valid_until_ms"
                ) {
                    let file = self.file.clone();
                    self.errors.push(
                        CheckError::new(
                            E0401,
                            format!("Temporal<T> has no field '{field}'"),
                        )
                        .node(node_path)
                        .at(&file, 0, 0).with_span(self.current_span)
                        // No `.found(field)` — see the Uncertain<T> note above.
                        .fix("Temporal<T> fields: value, confidence, horizon_ms, decay, valid_until_ms"),
                    );
                }
                return;
            }
            _ => {}
        }

        // Tuple field access: numeric index, in-range.
        if let Type::Tuple(elems) = recv_ty {
            match field.parse::<usize>() {
                Ok(i) if i < elems.len() => return,
                Ok(i) => {
                    let file = self.file.clone();
                    self.errors.push(
                        CheckError::new(
                            E0401,
                            format!("tuple index {i} out of bounds (length {})", elems.len()),
                        )
                        .node(node_path)
                        .at(&file, 0, 0)
                        .with_span(self.current_span),
                        // No `.found(field)`: the index is already in the message;
                        // the driver's ", found {found}" suffix would echo it as a
                        // bogus "type" (cf. 2bcee30).
                    );
                    return;
                }
                Err(_) => {
                    let file = self.file.clone();
                    self.errors.push(
                        CheckError::new(
                            E0401,
                            format!("tuple field must be a numeric index, got '{field}'"),
                        )
                        .node(node_path)
                        .at(&file, 0, 0)
                        .with_span(self.current_span),
                        // No `.found(field)` — see the tuple-OOB note above.
                    );
                    return;
                }
            }
        }

        match recv_ty {
            Type::Struct(struct_name) => {
                match self.struct_fields.get(struct_name).cloned() {
                    Option::Some(fields) => {
                        if !fields.iter().any(|(n, _)| n == field) {
                            let field_names: Vec<String> =
                                fields.iter().map(|(n, _)| n.clone()).collect();
                            let file = self.file.clone();
                            self.errors.push(
                                CheckError::new(
                                    E0401,
                                    format!("struct '{}' has no field '{field}'", struct_name),
                                )
                                .node(node_path)
                                .at(&file, 0, 0)
                                .with_span(self.current_span)
                                // No `.found(field)`: the driver appends ", found
                                // {found}" to the message, which for a field-
                                // existence error reads as the nonsensical
                                // "has no field 'z', found z". The known-fields
                                // list already rides in `fix` (→ help).
                                .fix(format!(
                                    "'{struct_name}' fields: {}",
                                    field_names.join(", ")
                                )),
                            );
                        }
                    }
                    Option::None => {
                        let file = self.file.clone();
                        self.errors.push(
                            CheckError::new(
                                E0401,
                                format!(
                                    "unknown struct '{}' — cannot access field '{field}'",
                                    struct_name
                                ),
                            )
                            .node(node_path)
                            .at(&file, 0, 0)
                            .with_span(self.current_span),
                        );
                    }
                }
            }
            Type::Unknown => {
                // Let inference report the error.
            }
            other => {
                let file = self.file.clone();
                self.errors.push(
                    CheckError::new(E0401, format!("{} has no field '{field}'", other.display()))
                        .node(node_path)
                        .at(&file, 0, 0)
                        .with_span(self.current_span)
                        // The struct arm lists the fields that DO exist; this
                        // arm said only that the field is absent. That is the
                        // right shape for a struct typo and the wrong one here,
                        // because a field on a str or an array is not a typo —
                        // it is the method/property habit from another
                        // language, and `s.len` has an answer (`len(s)`) that
                        // the message never mentioned. The E0403 arm already
                        // answers the CALL form, `s.len()`; this is the same
                        // advice for the form without parentheses.
                        .fix(non_struct_field_help(other, field)),
                    // No `.found(field)`: the field name is already named in the
                    // message, and it's not a type — the driver's ", found
                    // {found}" suffix would render "i64 has no field 'foo', found
                    // foo" (the same wart 2bcee30 fixed for the struct arm).
                );
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Type resolution
    // ─────────────────────────────────────────────────────────────────────────

    /// Return the resolved type for an expression.
    ///
    /// Primary source: `expr_types` map (populated by inference).
    /// Fallback: lightweight syntactic analysis of the expression itself.
    /// PRD §4: does `arg` carry sensitive data into a sink? Returns
    /// `Some((source_name, category))` when the arg's resolved type is a
    /// `@[sensitive]` struct, OR when the arg is a field access whose receiver
    /// is a sensitive struct (`u.email`). The field case names the struct as
    /// the source (a field of a sensitive type inherits its sensitivity — the
    /// "can't exfiltrate sensitive fields" rule). Returns `None` otherwise.
    fn sensitive_flow_in(
        &self,
        arg: &Expr,
        apath: &PathRef<'_>,
        scope: &FxHashMap<String, Type>,
    ) -> Option<(String, String)> {
        // (a0) The arg is a bare local that was bound to a sensitive value earlier
        // in this function (`let e = u.email; sink(e)`). Its static type is a plain
        // scalar, but its provenance is tainted (tracked in `sensitive_locals`).
        if let Expr::Ident(n) = arg {
            if let Some(src) = self.sensitive_locals.get(n) {
                return Some(src.clone());
            }
        }
        // (a0b) A field/element extracted from a tainted NON-struct local — a
        // container that bundled a sensitive value (`let w = Wrapper{data:u.email}
        // ...}; sink(w.data)`; `let t = (u.email, _); sink(t.0)`). The whole local
        // is conservatively tainted. Guarded so a sensitive STRUCT local falls
        // through to case (b), which produces the precise `Struct.field` source.
        if let Expr::FieldAccess { receiver, .. } | Expr::Index { receiver, .. } = arg {
            // Walk to the root identifier.
            let mut root = receiver.as_ref();
            while let Expr::FieldAccess { receiver: r, .. } | Expr::Index { receiver: r, .. } = root
            {
                root = r.as_ref();
            }
            if let Expr::Ident(n) = root {
                let receiver_is_sensitive_struct = matches!(
                    self.resolve_expr_type(receiver, &apath.child("receiver"), scope),
                    Type::Struct(ref s) if self.sensitive_types.contains_key(s)
                );
                if !receiver_is_sensitive_struct {
                    if let Some(src) = self.sensitive_locals.get(n) {
                        return Some(src.clone());
                    }
                }
            }
        }
        // (a1) The arg is a call to a TAINT-RETURNING fn whose tainting parameter
        // is itself fed a sensitive value (`get_email(u)` where get_email returns
        // `u.email` and `u` is sensitive). The result inherits the sensitivity.
        if let Expr::Call { callee, args, .. } = arg {
            if let Expr::Ident(cn) = callee.as_ref() {
                if let Some(positions) = self.taint_returning_params.get(cn) {
                    for (i, inner) in args.iter().enumerate() {
                        if positions.contains(&i) {
                            let ipath = apath.idx("arg", i);
                            if let Some(src) = self.sensitive_flow_in(inner, &ipath, scope) {
                                return Some(src);
                            }
                        }
                    }
                }
            }
        }
        // (a) The whole value is a sensitive struct.
        if let Type::Struct(sname) = self.resolve_expr_type(arg, apath, scope) {
            if let Some(cat) = self.sensitive_types.get(&sname) {
                return Some((sname, cat.clone()));
            }
        }
        // (b) A field access `<receiver>.field`.
        if let Expr::FieldAccess { receiver, field } = arg {
            let rpath = apath.child("receiver");
            if let Type::Struct(rstruct) = self.resolve_expr_type(receiver, &rpath, scope) {
                // (b1) The receiver itself is a sensitive struct — reading any of
                // its fields exfiltrates sensitive data (PRD "can't exfiltrate
                // sensitive fields").
                if let Some(cat) = self.sensitive_types.get(&rstruct) {
                    return Some((format!("{rstruct}.{field}"), cat.clone()));
                }
                // (b2) The FIELD's declared type is itself a sensitive struct
                // (`w.user` where Wrapper.user: User and User is @[sensitive]).
                // resolve_expr_type doesn't resolve nested field types, so look
                // the field's type up directly in the struct field map.
                if let Some(fields) = self.struct_fields.get(&rstruct) {
                    if let Some((_, Type::Struct(fstruct))) =
                        fields.iter().find(|(n, _)| n == field)
                    {
                        if let Some(cat) = self.sensitive_types.get(fstruct) {
                            return Some((fstruct.clone(), cat.clone()));
                        }
                    }
                }
            }
        }
        // (c) A composite literal that BUNDLES a sensitive value — an array
        // (`[u.name]`) or a struct literal (`Wrapper { user: u }`). Recurse into
        // the elements/field values so wrapping a sensitive value in a container
        // doesn't launder it past the sink.
        match arg {
            Expr::Array(elems) => {
                for (i, e) in elems.iter().enumerate() {
                    if let Some(found) = self.sensitive_flow_in(e, &apath.idx("elem", i), scope) {
                        return Some(found);
                    }
                }
            }
            Expr::StructLit { fields, .. } => {
                for (fname, e) in fields {
                    if let Some(found) = self.sensitive_flow_in(e, &apath.field(fname), scope) {
                        return Some(found);
                    }
                }
            }
            Expr::Tuple(elems) => {
                for (i, e) in elems.iter().enumerate() {
                    if let Some(found) = self.sensitive_flow_in(e, &apath.idx("elem", i), scope) {
                        return Some(found);
                    }
                }
            }
            // (d) A BUILTIN call that DERIVES its result from a sensitive arg —
            // `str_to_upper(u.email)`, `str_concat(u.email, x)`, `str_len(u.email)`.
            // Every builtin's output is a function of its inputs (none discard +
            // re-synthesise data), so the result still carries the secret; recurse
            // into its args. User fns are NOT blanket-recursed here — their precise
            // flow is (a1) above (taint only when the fn returns its tainted arg),
            // so a fn that drops its arg doesn't cause a false positive.
            Expr::Call { callee, args, .. } => {
                if let Expr::Ident(cn) = callee.as_ref() {
                    if crate::builtins::is_known_builtin(cn) {
                        for (i, e) in args.iter().enumerate() {
                            if let Some(found) =
                                self.sensitive_flow_in(e, &apath.idx("arg", i), scope)
                            {
                                return Some(found);
                            }
                        }
                    }
                }
            }
            // (e) String interpolation — `"addr: {u.email}"` embeds the secret in
            // the result text. Recurse into each interpolated sub-expression. (The
            // direct-sink form is caught at the sink; this closes the let-bound
            // launder `let e = "{u.email}"; sink(e)`.)
            Expr::FmtStr { parts } => {
                for (i, p) in parts.iter().enumerate() {
                    if let crate::ast::FmtPart::Expr(e) = p {
                        if let Some(found) = self.sensitive_flow_in(e, &apath.idx("part", i), scope)
                        {
                            return Some(found);
                        }
                    }
                }
            }
            // (f) Arithmetic / comparison / logical ops over a sensitive operand —
            // the result is derived from (and leaks information about) the secret.
            Expr::BinOp { left, right, .. } => {
                if let Some(found) = self.sensitive_flow_in(left, &apath.child("left"), scope) {
                    return Some(found);
                }
                if let Some(found) = self.sensitive_flow_in(right, &apath.child("right"), scope) {
                    return Some(found);
                }
            }
            Expr::UnaryOp { operand, .. } => {
                if let Some(found) = self.sensitive_flow_in(operand, &apath.child("operand"), scope)
                {
                    return Some(found);
                }
            }
            // (g) Value-producing control flow — `let e = if c { u.email } else { x }`,
            // `let e = match k { _ => u.email }`. The result is one of the branch /
            // arm bodies, so a sensitive value in any of them flows out. (Residual:
            // a pattern that DESTRUCTURES a sensitive subject — `match u { User{email}
            // => email }` — binds the field to a fresh name not in sensitive_locals;
            // and result-depends-on-sensitive-subject leakage is not modelled. Both
            // need pattern-binding / control-dependence taint — documented limits.)
            Expr::If { then, else_, .. } => {
                if let Some(found) = self.sensitive_flow_in(then, &apath.child("then"), scope) {
                    return Some(found);
                }
                if let Some(e) = else_ {
                    if let Some(found) = self.sensitive_flow_in(e, &apath.child("else"), scope) {
                        return Some(found);
                    }
                }
            }
            Expr::Match { arms, .. } => {
                for (i, arm) in arms.iter().enumerate() {
                    if let Some(found) =
                        self.sensitive_flow_in(&arm.body, &apath.idx("arm", i), scope)
                    {
                        return Some(found);
                    }
                }
            }
            // (h) A block — the value is its tail expression.
            Expr::Block(stmts) => {
                if let Some(tail) = stmts.last() {
                    if let Some(found) =
                        self.sensitive_flow_in(&tail.expr, &apath.child("tail"), scope)
                    {
                        return Some(found);
                    }
                }
            }
            _ => {}
        }
        None
    }

    /// The kind of one operand of a `+` that is not itself a `BinOp`:
    /// `Some(Some(kind))` for a `str`/array, `Some(None)` for an operand this
    /// walk cannot type (it adopts the other side's kind), `None` for anything
    /// else (not a concatenation).
    ///
    /// A side this walk cannot type (`Unknown`/`Var`/deferred — e.g. a
    /// `match` arm binding such as `Err(e)`, which the checker scope does not
    /// carry) takes the kind of the other side: `"err " + e` was refused as
    /// "arithmetic operand has non-numeric type str". Infer has already
    /// unified both operands of the `+`, so a genuine `str + i64` never gets
    /// here silently (it is infer's E0102).
    ///
    /// A `BinOp` operand never comes here: its kind is the kind of the chain
    /// below it, which [`Self::check_binop_chain`] carries up as it checks that
    /// chain, so a chain of `N` operators costs `N` steps, not `N²`.
    fn concat_leaf(
        &self,
        expr: &Expr,
        node_path: &PathRef<'_>,
        scope: &FxHashMap<String, Type>,
    ) -> Option<Option<Type>> {
        match self.resolve_expr_type(expr, node_path, scope) {
            Type::Str => Option::Some(Option::Some(Type::Str)),
            t @ Type::Slice(_) => Option::Some(Option::Some(t)),
            t if t.is_deferred() || matches!(t, Type::Unknown | Type::Var(_)) => {
                Option::Some(Option::None)
            }
            _ => Option::None,
        }
    }

    /// The concatenation kind (`Str` / `Slice`) of `left + right`, or `None`
    /// if the two operands do not form one. Both sides must be the same KIND
    /// (`str + [T]` stays an error); an untypable side adopts the other's.
    fn concat_combine(l: Option<Option<Type>>, r: Option<Option<Type>>) -> Option<Type> {
        match (l?, r?) {
            (Option::Some(Type::Str), Option::Some(Type::Str))
            | (Option::Some(Type::Str), Option::None)
            | (Option::None, Option::Some(Type::Str)) => Option::Some(Type::Str),
            (Option::Some(l @ Type::Slice(_)), Option::Some(Type::Slice(_)))
            | (Option::Some(l @ Type::Slice(_)), Option::None)
            | (Option::None, Option::Some(l @ Type::Slice(_))) => Option::Some(l),
            _ => Option::None,
        }
    }

    fn resolve_expr_type(
        &self,
        expr: &Expr,
        node_path: &PathRef<'_>,
        scope: &FxHashMap<String, Type>,
    ) -> Type {
        // 1. Use inference-provided type when available.
        // Inference's map is empty in production (only tests inject one); skip
        // rendering the path text when there is nothing to look up.
        if !self.expr_types.is_empty() {
            if let Option::Some(ty) = self.expr_types.get(&node_path.render()) {
                return ty.clone();
            }
        }

        // 2. Syntactic fallback.
        match expr {
            Expr::Literal(lit) => match lit {
                crate::ast::Literal::Int(_) => Type::I64,
                crate::ast::Literal::Float(_) => Type::F64,
                crate::ast::Literal::Str(_) => Type::Str,
                crate::ast::Literal::Bool(_) => Type::Bool,
                crate::ast::Literal::Decimal(_) => Type::Decimal,
            },
            Expr::None => Type::Option(Box::new(Type::Unknown)),
            Expr::Some(inner) => {
                let inner_ty = self.resolve_expr_type(inner, &node_path.child("inner"), scope);
                Type::Option(Box::new(inner_ty))
            }
            Expr::Ok(inner) => {
                let inner_ty = self.resolve_expr_type(inner, &node_path.child("inner"), scope);
                Type::Result(Box::new(inner_ty), Box::new(Type::Unknown))
            }
            Expr::Err(inner) => {
                let inner_ty = self.resolve_expr_type(inner, &node_path.child("inner"), scope);
                Type::Result(Box::new(Type::Unknown), Box::new(inner_ty))
            }
            Expr::Ident(name) => scope.get(name.as_str()).cloned().unwrap_or(Type::Unknown),
            Expr::Block(stmts) => {
                if let Option::Some(last) = stmts.last() {
                    self.resolve_expr_type(
                        &last.expr,
                        &node_path.idx("stmt", stmts.len() - 1),
                        scope,
                    )
                } else {
                    Type::Unit
                }
            }
            Expr::Call { callee, args, .. } => {
                // R13: a native `M::fn(...)` call resolves to its FFI return type
                // (the StructLit-callee `::`-name resolves in the registry).
                if let Expr::StructLit { name, fields } = callee.as_ref() {
                    if fields.is_empty() {
                        if let Option::Some((_m, nf)) = crate::native::resolve_call(name) {
                            return nf.ret.to_type();
                        }
                    }
                }
                // CS2-6: a call by a name a local binds runs the local, and a
                // call through a fn value (`ops[0](..)`, `mk()(..)`, `(h.f)(..)`)
                // runs that value: each returns its fn type's return.
                let value_ret = match callee.as_ref() {
                    Expr::Ident(name) => scope.get(name.as_str()).map(|t| match t {
                        Type::Fn(_, ret) => (**ret).clone(),
                        _ => Type::Unknown,
                    }),
                    other => Some(match self.fn_value_type(other, scope) {
                        Some(Type::Fn(_, ret)) => *ret,
                        _ => Type::Unknown,
                    }),
                };
                if let Some(ret) = value_ret {
                    return if type_contains_unresolved(&ret) {
                        Type::Unknown
                    } else {
                        ret
                    };
                }
                if let Expr::Ident(name) = callee.as_ref() {
                    if let Option::Some(sig) = self.call_sig(name, args) {
                        if type_contains_unresolved(&sig.ret) {
                            // Collapsing the whole return to `Unknown` loses the
                            // OUTER wrapper shape — and the arg-type loop's
                            // `arg_ty == Unknown` skip then swallows it. For a
                            // builtin whose return is `Option<T>`/`Result<T,E>`
                            // with only the INNER type unresolved (e.g.
                            // `dict_get -> Option<T>`, `dict_to_str ->
                            // Result<str,str>`), keep the wrapper but blank the
                            // inner to `Unknown`. That preserves enough shape for
                            // the concrete-wrapper-into-deferred-slot guard to
                            // fire (passing `dict_get(d,k)` straight into a `Dict`
                            // slot is a type error) while still treating the
                            // payload as unresolved everywhere else.
                            return match &sig.ret {
                                Type::Option(_) => Type::Option(Box::new(Type::Unknown)),
                                Type::Result(_, _) => {
                                    Type::Result(Box::new(Type::Unknown), Box::new(Type::Unknown))
                                }
                                // `Dict` is "unresolved" only in the sense that
                                // the string-keyed map has no generic surface
                                // yet — the TYPE is perfectly well known, and
                                // collapsing it to `Unknown` is what let
                                // `dict_new().get("a", 0)` check clean and
                                // panic at run time ("no method `get` on type
                                // `()`"). Kept as itself so the method check
                                // can answer it; every other deferred return
                                // still collapses, so nothing else changes.
                                Type::Deferred(n) if n == "Dict" || n.starts_with("Dict<") => {
                                    sig.ret.clone()
                                }
                                _ => Type::Unknown,
                            };
                        }
                        return sig.ret.clone();
                    }
                }
                Type::Unknown
            }
            Expr::Array(elems) => {
                // Resolve the element type from the first element so `a[i].foo`
                // (field access on a scalar element) can be caught — a bare
                // `Slice(Unknown)` would lose the element type and let it slip to
                // a runtime panic. Empty literal → Unknown element.
                let elem_ty = elems
                    .first()
                    .map(
                        |e| match self.resolve_expr_type(e, &node_path.child("elem_0"), scope) {
                            // CS2-6: an array of fn values (`[add, sub]`) keeps
                            // its element's `fn(..) -> ..` type, so `ops[0](..)`
                            // is checked.
                            Type::Unknown => self.fn_value_type(e, scope).unwrap_or(Type::Unknown),
                            ty => ty,
                        },
                    )
                    .unwrap_or(Type::Unknown);
                Type::Slice(Box::new(elem_ty))
            }
            Expr::Tuple(elems) => {
                // Recurse per element so `t.0`, `t.1` can be checked structurally
                // even when inference didn't register an expr_types entry.
                let tys: Vec<Type> = elems
                    .iter()
                    .enumerate()
                    .map(|(i, e)| self.resolve_expr_type(e, &node_path.idx("elem", i), scope))
                    .collect();
                Type::Tuple(tys)
            }
            // Chained/nested field access: resolve the receiver's struct, then
            // look up the field's declared type. Without this arm `p.x` falls to
            // `Type::Unknown` below, so `p.x.y` (accessing `.y` on the i64 field
            // `p.x`) resolved its receiver to Unknown → check_field_access's
            // Unknown arm deferred to inference, which ALSO misses it → the error
            // slipped to a runtime "field access on non-struct" panic. Resolving
            // the field type here lets the existing R11 check flag it statically.
            Expr::FieldAccess { receiver, field } => {
                let recv_ty = self.resolve_expr_type(receiver, &node_path.child("receiver"), scope);
                match recv_ty {
                    Type::Struct(sname) => self
                        .struct_fields
                        .get(&sname)
                        .and_then(|fields| {
                            fields
                                .iter()
                                .find(|(n, _)| n == field)
                                .map(|(_, t)| t.clone())
                        })
                        // Unknown field name: leave Unknown so the R11 field-
                        // existence check (which owns that error + the known-
                        // fields hint) reports it, not this resolver.
                        .unwrap_or(Type::Unknown),
                    // Tuple element type when the field is a valid numeric index.
                    Type::Tuple(elems) => field
                        .parse::<usize>()
                        .ok()
                        .and_then(|i| elems.get(i).cloned())
                        .unwrap_or(Type::Unknown),
                    _ => Type::Unknown,
                }
            }
            // Indexing a slice/array yields the element type, so `a[0].foo`
            // resolves `a[0]` to the element and the R11 check can flag a field
            // access on a non-struct element (else it slips to a runtime "field
            // access on non-struct" panic, same class as the FieldAccess arm).
            Expr::Index { receiver, index } => {
                let _ = index;
                let recv_ty = self.resolve_expr_type(receiver, &node_path.child("receiver"), scope);
                match recv_ty {
                    Type::Slice(elem) => *elem,
                    // str/other receivers are not indexable (the R11 Index check
                    // reports E0402); leave Unknown so no wrong type flows on.
                    _ => Type::Unknown,
                }
            }
            // An `if`/`else` expression's type is its branch type, so
            // `(if c { 5 } else { 6 }).foo` can be checked. Only commit to a type
            // when BOTH branches resolve to the SAME concrete type (what a real
            // unifier requires); a mismatch or any Unknown stays Unknown and lets
            // inference own it. (This is now safe to feed downstream: the E0307
            // body-tail check is gated on the exact fn-body path, so a match-arm
            // if-expr no longer leaks into the return-type comparison.)
            Expr::If {
                then,
                else_: Some(e),
                ..
            } => {
                let then_ty = self.resolve_expr_type(then, &node_path.child("then"), scope);
                let else_ty = self.resolve_expr_type(e, &node_path.child("else"), scope);
                if then_ty == else_ty && !matches!(then_ty, Type::Unknown) {
                    then_ty
                } else {
                    Type::Unknown
                }
            }
            // No else branch → the if is `()`-typed; leave Unknown for inference.
            Expr::If { else_: None, .. } => Type::Unknown,
            // `expr?` unwraps a Result<T,E> / Option<T> to its inner T, so
            // `get()?.foo` (field access on the unwrapped scalar) can be checked
            // instead of slipping to a runtime panic.
            Expr::Question(inner) => {
                let inner_ty = self.resolve_expr_type(inner, &node_path.child("inner"), scope);
                match inner_ty {
                    Type::Result(ok, _) => *ok,
                    Type::Option(t) => *t,
                    _ => Type::Unknown,
                }
            }
            // A `match` expression's type is its arms' common type — same
            // unify-or-Unknown rule as `if` (so `(match s { … }).foo` and a
            // let-bound match result can be field-checked). Empty/none-agreeing
            // → Unknown.
            Expr::Match { arms, .. } => {
                let mut arm_ty: Option<Type> = None;
                for (i, arm) in arms.iter().enumerate() {
                    let t = self.resolve_expr_type(
                        &arm.body,
                        &node_path.idx("arm", i).child("body"),
                        scope,
                    );
                    if matches!(t, Type::Unknown) {
                        arm_ty = None;
                        break;
                    }
                    match &arm_ty {
                        None => arm_ty = Some(t),
                        Some(prev) if *prev == t => {}
                        Some(_) => {
                            arm_ty = None;
                            break;
                        }
                    }
                }
                arm_ty.unwrap_or(Type::Unknown)
            }
            // NOTE: deliberately NO `Expr::BinOp` arm. Resolving an arithmetic
            // binop to its operand type to catch `(1 + 2).foo` is unsound here:
            // an `Uncertain<T>`/`Temporal<T>` operand makes `a + b` stay
            // Uncertain/Temporal (and carry `.value`/`.confidence`), but a naive
            // operand-type resolution collapses it to the inner `i64`, which then
            // false-flags `(ua + ub).value` as a non-field. Comparison/logical
            // ops are always bool but `(a < b).foo` is too rare to special-case.
            // Leave binops to inference.
            Expr::FmtStr { .. } => Type::Str,
            Expr::StructLit { name, .. } => {
                // Resolve struct literal type by looking up struct fields.
                // If the name contains "::" (e.g. "Expr::Lit"), it is an enum variant
                // struct literal — the resulting type is the parent enum, not a struct.
                // Without this, passing an enum variant literal as a function argument
                // would either produce a spurious E0306 (if the enum name happened to
                // appear in struct_fields) or silently skip the check (Type::Unknown).
                if name.contains("::") {
                    let enum_name = name.split("::").next().unwrap_or(name).to_string();
                    if self.known_enums.contains(&enum_name) {
                        return Type::Enum(enum_name);
                    }
                }
                let base_name = name.split("::").next().unwrap_or(name);
                if self.struct_fields.contains_key(base_name) {
                    Type::Struct(base_name.to_string())
                } else {
                    Type::Unknown
                }
            }
            _ => Type::Unknown,
        }
    }
}

/// When `expected` and `found` differ but `Type::display` renders them the same
/// (a struct, an enum, an unresolved name and a type parameter all print as the
/// bare name), describe the first position where they part: `"at tuple element
/// 0 the declared type is enum `A` and the body's is struct `A`"`. `None` when
/// the types are equal or already print differently — the expected/found pair
/// then says it all.
fn hidden_type_difference(expected: &Type, found: &Type) -> Option<String> {
    if expected == found || expected.display() != found.display() {
        return None;
    }
    let mut path = Vec::new();
    let (e, f) = first_type_difference(expected, found, &mut path);
    let at = if path.is_empty() {
        String::new()
    } else {
        format!("at {} ", path.join(" → "))
    };
    Some(format!(
        "{at}the declared type is {} and the body's is {}",
        describe_type_kind(e),
        describe_type_kind(f)
    ))
}

/// Descend through the containers `a` and `b` share and return the first pair
/// of nodes that differ, recording the route in `path`.
fn first_type_difference<'t>(
    a: &'t Type,
    b: &'t Type,
    path: &mut Vec<String>,
) -> (&'t Type, &'t Type) {
    let children: Vec<(String, &Type, &Type)> = match (a, b) {
        (Type::Option(x), Type::Option(y)) => vec![("the Option payload".into(), &**x, &**y)],
        (Type::Slice(x), Type::Slice(y)) => vec![("the array element".into(), &**x, &**y)],
        (Type::Chan(x), Type::Chan(y)) => vec![("the chan element".into(), &**x, &**y)],
        (Type::Uncertain(x), Type::Uncertain(y)) => {
            vec![("the Uncertain payload".into(), &**x, &**y)]
        }
        (Type::Temporal(x), Type::Temporal(y)) => {
            vec![("the Temporal payload".into(), &**x, &**y)]
        }
        (Type::RawPtr(x), Type::RawPtr(y)) => vec![("the pointee".into(), &**x, &**y)],
        (Type::Result(xo, xe), Type::Result(yo, ye)) => vec![
            ("the Ok type".into(), &**xo, &**yo),
            ("the Err type".into(), &**xe, &**ye),
        ],
        (Type::Tuple(xs), Type::Tuple(ys)) if xs.len() == ys.len() => xs
            .iter()
            .zip(ys)
            .enumerate()
            .map(|(i, (x, y))| (format!("tuple element {i}"), x, y))
            .collect(),
        (Type::Fn(xp, xr), Type::Fn(yp, yr)) if xp.len() == yp.len() => xp
            .iter()
            .zip(yp)
            .enumerate()
            .map(|(i, (x, y))| (format!("fn parameter {i}"), x, y))
            .chain(std::iter::once(("the fn return type".into(), &**xr, &**yr)))
            .collect(),
        _ => return (a, b),
    };
    match children.into_iter().find(|(_, x, y)| x != y) {
        Some((label, x, y)) => {
            path.push(label);
            first_type_difference(x, y, path)
        }
        None => (a, b),
    }
}

/// What kind of type a node is, for a diagnostic where the bare name is
/// ambiguous.
fn describe_type_kind(t: &Type) -> String {
    match t {
        Type::Struct(n) => format!("struct `{n}`"),
        Type::Enum(n) => format!("enum `{n}`"),
        Type::Deferred(n) => format!("unresolved named type `{n}`"),
        Type::TypeParam(n) => format!("type parameter `{n}`"),
        other => format!("`{}`", other.display()),
    }
}

// ── AxonType → Type conversion ────────────────────────────────────────────────

/// Convert an AST type annotation to a resolved `Type`.
///
/// This is a best-effort conversion: named types that the checker does not
/// know about become `Type::Struct(name)` so the R08 pass can flag them
/// independently.
/// Rewrite `Type::Struct(n)` → `Type::Enum(n)` at every nesting depth (tuples,
/// fn types and every other container, via `Type::map_leaves`) when `n` is a
/// known enum. `axon_type_to_type` is context-free and defaults unknown named
/// types to `Struct`; enum and struct names don't overlap, so this is a safe
/// normalization for declared annotations.
fn enumify(t: Type, enums: &[String]) -> Type {
    t.map_leaves(&mut |leaf| match leaf {
        Type::Struct(n) if enums.iter().any(|e| e == &n) => Type::Enum(n),
        other => other,
    })
}

/// CS-1/CS-2: the one refusal for a typed predicate, if it has a problem: an
/// integer literal against an f64 operand (the runtime does not widen it,
/// E-6), else the first type error in it, else a concrete non-`bool` result.
/// A result still unknown after solving is accepted.
fn predicate_type_problem(subject: &str, typing: &crate::infer::PredicateTyping) -> Option<String> {
    if let Some((lit, other, _)) = typing.int_against_float.first() {
        return Some(format!(
            "{subject}: `{lit}` is i64 and the operand is {}: write `{lit}.0`",
            other.display()
        ));
    }
    if let Some(e) = typing.errors.first() {
        return Some(format!("{subject} has an ill-typed operand: {}", e.message));
    }
    fn is_bool_or_open(t: &Type) -> bool {
        match t {
            Type::Bool | Type::Var(_) | Type::Unknown | Type::Deferred(_) | Type::Never => true,
            Type::TypeParam(_) => true,
            Type::Uncertain(inner) => is_bool_or_open(inner),
            _ => false,
        }
    }
    (!is_bool_or_open(&typing.ty))
        .then(|| format!("{subject} is `{}`, not bool", typing.ty.display()))
}

pub fn axon_type_to_type(ty: &AxonType) -> Type {
    match ty {
        AxonType::Named(n) => match n.as_str() {
            "i8" => Type::I8,
            "i16" => Type::I16,
            "i32" => Type::I32,
            "i64" => Type::I64,
            "u8" => Type::U8,
            "u16" => Type::U16,
            "u32" => Type::U32,
            "u64" => Type::U64,
            "f32" => Type::F32,
            "f64" => Type::F64,
            "Decimal" => Type::Decimal,
            "bool" => Type::Bool,
            "str" | "String" => Type::Str,
            "()" | "unit" => Type::Unit,
            "never" | "Never" | "!" => Type::Never,
            other => {
                if DEFERRED_PREFIXES.contains(&other) {
                    Type::Deferred(other.to_string())
                } else {
                    Type::Struct(other.to_string())
                }
            }
        },
        AxonType::Result { ok, err } => Type::Result(
            Box::new(axon_type_to_type(ok)),
            Box::new(axon_type_to_type(err)),
        ),
        AxonType::Option(inner) => Type::Option(Box::new(axon_type_to_type(inner))),
        AxonType::Chan(inner) => Type::Chan(Box::new(axon_type_to_type(inner))),
        AxonType::Slice(inner) => Type::Slice(Box::new(axon_type_to_type(inner))),
        AxonType::Generic { base, args } => {
            if DEFERRED_PREFIXES.contains(&base.as_str()) {
                return Type::Deferred(base.clone());
            }
            let _ = args;
            Type::Struct(base.clone())
        }
        AxonType::Fn { params, ret } => Type::Fn(
            params.iter().map(axon_type_to_type).collect(),
            Box::new(axon_type_to_type(ret)),
        ),
        AxonType::Ref(inner) | AxonType::RefMut(inner) => axon_type_to_type(inner),
        AxonType::TypeParam(name) => Type::TypeParam(name.clone()),
        AxonType::DynTrait(name) => Type::DynTrait(name.clone()),
        AxonType::Tuple(elems) => Type::Tuple(elems.iter().map(axon_type_to_type).collect()),
        // Union types are not yet first-class in the semantic type system.
        // Treat permissively as `Type::Unknown` to skip strict signature checks
        // (E0306 etc.) for union-typed arguments.
        AxonType::Union(_) => Type::Unknown,
        // R17 HAL
        AxonType::RawPtr(inner) => Type::RawPtr(Box::new(axon_type_to_type(inner))),
    }
}

// ── AxonType helpers for E0501/E0502/E0503 ────────────────────────────────────

/// Returns a human-readable name for an `AxonType`, used in error messages.
/// The name under which methods are registered/looked up for a value of this
/// type — matching the interpreter's `Value::type_name()` / `type_name_of()`
/// keys, so `type_methods[key]` reflects exactly the methods callable at
/// runtime. Returns `None` for types where the checker can't be sure of the
/// receiver (Unknown/Var/Deferred) or which dispatch through other paths
/// (channels = builtin methods; fn/dyn = not method receivers) — those are left
/// to inference / the runtime to avoid false E0403s.
/// A canonical key for a match pattern's head constructor, returned ONLY when
/// the pattern conclusively determines its coverage — so a second arm with the
/// same key is provably unreachable (W0004). Returns `None` for patterns where a
/// repeat could still be reachable (wildcard/ident bind-alls — though those make
/// LATER arms unreachable, not themselves; sub-patterns that differ, e.g.
/// `Some(1)` vs `Some(2)`; struct/variant patterns whose fields bind sub-patterns
/// that could differ). Conservative by design: a missed duplicate is silent, a
/// false "unreachable" would be wrong.
fn conclusive_pattern_key(p: &Pattern) -> Option<String> {
    match p {
        // A fieldless or all-binding variant/struct pattern: the head alone
        // decides coverage. `S::A`, `S::A { x }` (x just binds) → key on the name.
        // If any field carries a NESTED non-binding sub-pattern, bail (it could
        // differ between arms), so only accept fields that are wildcard/ident.
        Pattern::Struct { name, fields } => {
            if fields
                .iter()
                .all(|(_, fp)| matches!(fp, Pattern::Wildcard | Pattern::Ident(_)))
            {
                Some(name.to_string())
            } else {
                None
            }
        }
        Pattern::None => Some("None".to_string()),
        // A literal pattern is conclusive (`0`, `"x"`, `true`).
        Pattern::Literal(lit) => Some(format!("lit:{lit:?}")),
        // Some(x)/Ok(x)/Err(x) ONLY when the inner is a bind-all (so the head
        // alone decides); a deeper sub-pattern (`Some(1)`) could differ.
        Pattern::Some(inner) if matches!(**inner, Pattern::Wildcard | Pattern::Ident(_)) => {
            Some("Some".to_string())
        }
        Pattern::Ok(inner) if matches!(**inner, Pattern::Wildcard | Pattern::Ident(_)) => {
            Some("Ok".to_string())
        }
        Pattern::Err(inner) if matches!(**inner, Pattern::Wildcard | Pattern::Ident(_)) => {
            Some("Err".to_string())
        }
        // Wildcard/Ident bind-alls, deep Some/Ok/Err, tuples: not keyed (a repeat
        // of a bind-all is handled by exhaustiveness, not duplicate detection).
        _ => None,
    }
}

/// Leaf checks a CS3-1 usefulness walk may spend before it accepts.
const WALK_BUDGET: usize = 256;

/// The sub-pattern a binding head or an omitted field expands to.
static WILD: Pattern = Pattern::Wildcard;

/// The answer of a CS3-1 usefulness walk.
enum Walk {
    /// Every value is matched by an unguarded arm.
    Covered,
    /// A value no arm matches, one rendered pattern per column.
    Missing(Vec<String>),
    /// A column's constructors are not known: accept.
    Undecided,
    /// More than [`WALK_BUDGET`] leaf checks: accept.
    OverBudget,
}

/// A constructor of a pattern column (CS3-1). An enum variant and a struct
/// carry their field names in declaration order.
enum Ctor {
    Bool(bool),
    Some,
    None,
    Ok,
    Err,
    Tuple(usize),
    Variant(String, String, Vec<String>),
    Struct(String, Vec<String>),
}

/// The constructors of a column's type, each with its field types; an
/// infinite domain (int, str, float, ...) has none to enumerate.
enum Sig {
    Finite(Vec<(Ctor, Vec<Type>)>),
    Infinite,
}

fn is_wild(p: &Pattern) -> bool {
    matches!(p, Pattern::Wildcard | Pattern::Ident(_))
}

/// Is `p`'s head the constructor `c`?
fn ctor_matches(c: &Ctor, p: &Pattern) -> bool {
    match (c, p) {
        (Ctor::Bool(b), Pattern::Literal(crate::ast::Literal::Bool(x))) => b == x,
        (Ctor::Some, Pattern::Some(_))
        | (Ctor::None, Pattern::None)
        | (Ctor::Ok, Pattern::Ok(_))
        | (Ctor::Err, Pattern::Err(_)) => true,
        (Ctor::Tuple(n), Pattern::Tuple(ps)) => ps.len() == *n,
        (Ctor::Variant(e, v, _), Pattern::Struct { name, .. }) => match name.rsplit_once("::") {
            Some((pe, pv)) => pe == e && pv == v,
            None => name == v,
        },
        (Ctor::Struct(n, _), Pattern::Struct { name, .. }) => name == n,
        _ => false,
    }
}

/// Does every head pattern of a column belong to `sig`?
fn sig_fits(sig: &Sig, heads: &[&Pattern]) -> bool {
    match sig {
        Sig::Finite(ctors) => heads
            .iter()
            .all(|h| ctors.iter().any(|(c, _)| ctor_matches(c, h))),
        Sig::Infinite => heads.iter().all(|h| matches!(h, Pattern::Literal(_))),
    }
}

/// The sub-patterns of `p` under constructor `c` of `arity` fields: a binding
/// head expands to wildcards, an omitted struct field is a wildcard, and a
/// head of another constructor drops the row (`None`).
fn specialize<'p>(c: &Ctor, arity: usize, p: &'p Pattern) -> Option<Vec<&'p Pattern>> {
    if is_wild(p) {
        return Some(vec![&WILD; arity]);
    }
    if !ctor_matches(c, p) {
        return None;
    }
    Some(match (c, p) {
        (_, Pattern::Some(q) | Pattern::Ok(q) | Pattern::Err(q)) => vec![&**q],
        (_, Pattern::Tuple(ps)) => ps.iter().collect(),
        (Ctor::Variant(_, _, names) | Ctor::Struct(_, names), Pattern::Struct { fields, .. }) => {
            let mut subs = Vec::with_capacity(names.len());
            for n in names {
                subs.push(match fields.iter().find(|(f, _)| f == n) {
                    Some((_, q)) => q,
                    None => &WILD,
                });
            }
            subs
        }
        _ => Vec::new(),
    })
}

/// Constructor `c` applied to the rendered sub-patterns `subs`, as Axon
/// pattern syntax (a witness of a non-exhaustive match).
fn render_ctor(c: &Ctor, subs: &[String]) -> String {
    let braced = |head: String, names: &[String]| {
        if names.is_empty() {
            return head;
        }
        let fields: Vec<String> = names
            .iter()
            .zip(subs)
            .map(|(n, s)| format!("{n}: {s}"))
            .collect();
        format!("{head} {{ {} }}", fields.join(", "))
    };
    match c {
        Ctor::Bool(b) => b.to_string(),
        Ctor::Some => format!("Some({})", subs[0]),
        Ctor::None => "None".to_string(),
        Ctor::Ok => format!("Ok({})", subs[0]),
        Ctor::Err => format!("Err({})", subs[0]),
        Ctor::Tuple(_) => format!("({})", subs.join(", ")),
        Ctor::Variant(e, v, names) => braced(format!("{e}::{v}"), names),
        Ctor::Struct(n, names) => braced(n.clone(), names),
    }
}

/// The scalar "kind" a subject type belongs to for literal-pattern matching, or
/// `None` for non-scalar / inference-pending types (where no E0405 should fire).
/// `i64`/`i32` collapse to one "int" kind (mutually compatible by widening).
fn scalar_kind(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::I64 | Type::I32 => Some("int"),
        Type::F64 => Some("float"),
        Type::Bool => Some("bool"),
        Type::Str => Some("str"),
        _ => None,
    }
}

/// The scalar kind of a literal pattern — aligned with `scalar_kind` so an
/// int-literal pattern against an int subject compares equal.
fn literal_scalar_kind(lit: &crate::ast::Literal) -> &'static str {
    use crate::ast::Literal;
    match lit {
        Literal::Int(_) => "int",
        Literal::Float(_) => "float",
        Literal::Bool(_) => "bool",
        Literal::Str(_) => "str",
        Literal::Decimal(_) => "decimal",
    }
}

/// True when an expression unconditionally diverts control flow, so any
/// statement after it in the same block is unreachable. Conservative: only the
/// bare control-flow forms (`return`, `break`, `continue`). An `if` whose every
/// branch diverts is NOT treated as a terminator here (that needs branch
/// analysis); this catches the common straight-line dead-code case.
fn is_terminator(e: &Expr) -> bool {
    matches!(e, Expr::Return(_) | Expr::Break | Expr::Continue)
}

/// True when a block's own statements bind a local with `let`, which then
/// goes out of scope at the block's end (see `check_branch`).
fn declares_local(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| matches!(s.expr, Expr::Let { .. }))
}

/// Best-effort constant folder for INTEGER expressions, used to catch a
/// divide-by-a-constant-zero (E0407). Returns `Some(n)` only when the expression
/// is a pure integer constant (literal, unary neg, or +/-/*/%/// over constants);
/// `None` for anything non-constant (a variable, a call, a float). A nested
/// division by zero folds to `None` (we don't panic the checker over it; the
/// outer check still fires on whatever it can fold).
fn const_eval_int(e: &Expr) -> Option<i64> {
    use crate::ast::{BinOp, Literal, UnaryOp};
    match e {
        Expr::Literal(Literal::Int(n)) => Some(*n),
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            operand,
        } => const_eval_int(operand)?.checked_neg(),
        Expr::BinOp { op, left, right } => {
            let l = const_eval_int(left)?;
            let r = const_eval_int(right)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                // A zero divisor here would itself be a div-by-zero; don't fold
                // (avoid a checker panic) — return None so we simply can't prove
                // the OUTER divisor's value through it.
                BinOp::Div if r != 0 => l.checked_div(r),
                BinOp::Rem if r != 0 => l.checked_rem(r),
                _ => None,
            }
        }
        // Pure, total integer bound builtins, so a CONSTANT refinement obligation
        // built from them (e.g. `let p: Pos = max_i64(a, 0)`) is discharged at
        // compile time (E1209/E1201) instead of deferring to the runtime gate.
        // Semantics match the interpreter EXACTLY: i64::min/max, and a CHECKED abs
        // (so `abs_i64(i64::MIN)` overflows → None → stays deferred to the runtime
        // panic, never a wrong fold). Keeps the SMT / comptime / checker constant
        // folders consistent on these builtins.
        Expr::Call { callee, args, .. } => {
            let Expr::Ident(name) = callee.as_ref() else {
                return None;
            };
            match (name.as_str(), args.as_slice()) {
                ("min_i64", [a, b]) => Some(const_eval_int(a)?.min(const_eval_int(b)?)),
                ("max_i64", [a, b]) => Some(const_eval_int(a)?.max(const_eval_int(b)?)),
                ("abs_i64", [x]) => {
                    let v = const_eval_int(x)?;
                    if v < 0 {
                        v.checked_neg()
                    } else {
                        Some(v)
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The free builtin a method-style call was probably reaching for.
///
/// `xs.len()` / `s.trim()` / `xs.push(3)` is the shape every other language the
/// reader knows uses, and Axon's builtins are free functions. The generic
/// fallback hint answered it with "define it with `impl SomeTrait for str …`" —
/// telling the reader to implement a function the language already ships.
///
/// Exact names first (`str_trim` for `s.trim()`, then a bare `len`). The
/// containment pass exists for `s.upper()` → `str_to_upper`, and fires ONLY when
/// exactly one builtin in the receiver's namespace matches: more than one and we
/// cannot tell which, and a hint is advice someone will act on. Everything it can
/// return is a real entry in `BUILTINS`, so the suggestion cannot name a function
/// that does not exist.
fn free_fn_for_method(key: &str, method: &str) -> Option<&'static str> {
    let exists = |n: &str| {
        crate::builtins::BUILTINS
            .iter()
            .find(|b| b.name == n)
            .map(|b| b.name)
    };
    let prefix = match key {
        "str" => Some("str_"),
        "[]" => Some("arr_"),
        "dict" => Some("dict_"),
        _ => None,
    };
    if let Some(p) = prefix {
        if let Some(n) = exists(&format!("{p}{method}")) {
            return Some(n);
        }
    }
    if let Some(n) = exists(method) {
        return Some(n);
    }
    if let Some(p) = prefix {
        let mut hits = crate::builtins::BUILTINS
            .iter()
            .filter(|b| b.name.starts_with(p) && b.name.contains(method));
        if let Some(b) = hits.next() {
            if hits.next().is_none() {
                return Some(b.name);
            }
        }
    }
    None
}

/// Whether an expression is a direct `char_at(…)` call.
///
/// Syntactic on purpose: the point is to recognise the shape the reader wrote,
/// not to track every value that could have come from a `char_at` somewhere.
fn is_char_at_call(e: &Expr) -> bool {
    matches!(e, Expr::Call { callee, .. }
        if matches!(callee.as_ref(), Expr::Ident(n) if n == "char_at"))
}

/// checker-soundness-2 CS2-7: in `stmts` (the statements after a
/// `let name = ..`), the calls `name(..)` that run that binding: every call
/// whose callee is `name` where no binder in between shadows
/// it. Conservative by construction - a form that may bind (`for`, `while
/// let`, handlers, `select`, ..) is not entered, and any assignment to `name`
/// anywhere in the rest of the block (`name = ..`, which a loop can make
/// reach an earlier call too) yields no call at all - so a call is collected
/// only when it provably runs that binding.
fn calls_of_binding<'e>(name: &str, stmts: &'e [Stmt], out: &mut Vec<&'e Expr>) {
    let assigned = format!("Assign {{ name: {name:?},");
    let assigned_to = format!("AssignTo {{ place: Ident({name:?})");
    if stmts.iter().any(|s| {
        let text = format!("{:?}", s.expr);
        text.contains(&assigned) || text.contains(&assigned_to)
    }) {
        return;
    }
    calls_in_stmts(name, stmts, out);
}

/// [`calls_of_binding`] over a statement list: a `let`/`own`/`ref` of
/// `name` ends the scan (its value still sees the outer binding).
fn calls_in_stmts<'e>(name: &str, stmts: &'e [Stmt], out: &mut Vec<&'e Expr>) {
    for s in stmts {
        if calls_in(name, &s.expr, out) {
            return;
        }
    }
}

/// [`calls_of_binding`] over one expression; `true` when `e` rebinds `name`
/// for the statements after it.
fn calls_in<'e>(name: &str, e: &'e Expr, out: &mut Vec<&'e Expr>) -> bool {
    let all = |es: &'e [Expr], out: &mut Vec<&'e Expr>| {
        for x in es {
            calls_in(name, x, out);
        }
    };
    match e {
        Expr::Let { name: n, value, .. }
        | Expr::Own { name: n, value, .. }
        | Expr::RefBind { name: n, value, .. } => {
            calls_in(name, value, out);
            return n == name;
        }
        Expr::Call { callee, args, .. } => {
            match callee.as_ref() {
                Expr::Ident(n) if n == name => out.push(e),
                other => {
                    calls_in(name, other, out);
                }
            }
            all(args, out);
        }
        Expr::Block(stmts) => calls_in_stmts(name, stmts, out),
        Expr::While { cond, body } => {
            calls_in(name, cond, out);
            calls_in_stmts(name, body, out);
        }
        Expr::Lambda { params, body, .. } => {
            if params.iter().all(|p| p.name != name) {
                calls_in(name, body, out);
            }
        }
        Expr::Match { subject, arms } => {
            calls_in(name, subject, out);
            for arm in arms {
                let mut bound = Vec::new();
                crate::resolver::collect_pattern_binding_names(&arm.pattern, &mut bound);
                if bound.iter().all(|b| b != name) {
                    if let Some(g) = &arm.guard {
                        calls_in(name, g, out);
                    }
                    calls_in(name, &arm.body, out);
                }
            }
        }
        Expr::If { cond, then, else_ } => {
            calls_in(name, cond, out);
            calls_in(name, then, out);
            if let Some(x) = else_ {
                calls_in(name, x, out);
            }
        }
        Expr::BinOp { left, right, .. } => {
            calls_in(name, left, out);
            calls_in(name, right, out);
        }
        Expr::MethodCall { receiver, args, .. } => {
            calls_in(name, receiver, out);
            all(args, out);
        }
        Expr::Index { receiver, index } => {
            calls_in(name, receiver, out);
            calls_in(name, index, out);
        }
        Expr::UnaryOp { operand: x, .. }
        | Expr::FieldAccess { receiver: x, .. }
        | Expr::Question(x)
        | Expr::Some(x)
        | Expr::Ok(x)
        | Expr::Err(x)
        | Expr::Return(Some(x)) => {
            calls_in(name, x, out);
        }
        Expr::Array(es) | Expr::Tuple(es) => all(es, out),
        Expr::StructLit { fields, .. } => {
            for (_, x) in fields {
                calls_in(name, x, out);
            }
        }
        Expr::FmtStr { parts } => {
            for p in parts {
                if let crate::ast::FmtPart::Expr(x) = p {
                    calls_in(name, x, out);
                }
            }
        }
        _ => {}
    }
    false
}

/// CS2-6: how a diagnostic names a callee that is not a name: `ops[..]`,
/// `mk(..)`, `h.f`, or `fn value`.
fn callee_label(callee: &Expr) -> String {
    match callee {
        Expr::Ident(n) => n.clone(),
        Expr::Index { receiver, .. } => format!("{}[..]", callee_label(receiver)),
        Expr::Call { callee, .. } => format!("{}(..)", callee_label(callee)),
        Expr::FieldAccess { receiver, field } => format!("{}.{field}", callee_label(receiver)),
        _ => "fn value".to_string(),
    }
}

fn method_lookup_key(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Struct(_) | Type::Enum(_) => None, // handled inline (needs the name)
        Type::I64 => Some("i64"),
        Type::I32 => Some("i32"),
        Type::F64 => Some("f64"),
        Type::Bool => Some("bool"),
        Type::Str => Some("str"),
        Type::Slice(_) => Some("[]"),
        Type::Tuple(_) => Some("tuple"),
        Type::Option(_) => Some("Option"),
        Type::Result(_, _) => Some("Result"),
        // `Dict` arrives as `Type::Deferred("Dict…")` because the string-keyed
        // map has no first-class generic surface yet. It was therefore lumped
        // in with the genuinely-unknown types and skipped — but it is not
        // unknown: it has a known free-function family (`dict_get`, `dict_set`,
        // `dict_keys`, …), so method-call syntax on it can be answered exactly
        // as it is for `str` and `[]`.
        //
        // Measured: `d.get("a", 0)` checked CLEAN and panicked at run time with
        // "no method `get` on type `()`" — the deferred-swallows-the-check
        // class this file already carries scars from, one more type down.
        //
        // Matched by NAME so the rest of `Deferred` keeps its false-positive
        // protection: an `Uncertain<T>` or a row-typed value is still skipped.
        Type::Deferred(n) if n == "Dict" || n.starts_with("Dict<") => Some("dict"),
        // `()` — what a call of a fn with no declared return type is. A method
        // on it needs an `impl … for ()`; without one the call is refused here,
        // not dispatched at runtime on whatever the body happened to produce
        // (C9 round 4c, amendment 72).
        Type::Unit => Some("()"),
        // Unknown / Var / other Deferred / Fn / Chan / DynTrait / Uncertain /
        // Temporal / Unit: don't risk a false positive.
        _ => None,
    }
}

pub(crate) fn axon_type_name(ty: &AxonType) -> String {
    match ty {
        AxonType::Named(n) => n.clone(),
        AxonType::Generic { base, args } => {
            if args.is_empty() {
                base.clone()
            } else {
                let args_str: Vec<String> = args.iter().map(axon_type_name).collect();
                format!("{}<{}>", base, args_str.join(", "))
            }
        }
        AxonType::Result { ok, err } => {
            format!("Result<{}, {}>", axon_type_name(ok), axon_type_name(err))
        }
        AxonType::Option(inner) => format!("Option<{}>", axon_type_name(inner)),
        AxonType::Chan(inner) => format!("Chan<{}>", axon_type_name(inner)),
        AxonType::Slice(inner) => format!("Slice<{}>", axon_type_name(inner)),
        AxonType::Fn { params, ret } => {
            let ps: Vec<String> = params.iter().map(axon_type_name).collect();
            format!("fn({}) -> {}", ps.join(", "), axon_type_name(ret))
        }
        AxonType::Ref(inner) => format!("&{}", axon_type_name(inner)),
        AxonType::RefMut(inner) => format!("&mut {}", axon_type_name(inner)),
        AxonType::DynTrait(n) => format!("dyn {n}"),
        AxonType::TypeParam(n) => n.clone(),
        AxonType::Tuple(elems) => {
            let parts: Vec<String> = elems.iter().map(axon_type_name).collect();
            format!("({})", parts.join(", "))
        }
        AxonType::Union(members) => {
            let parts: Vec<String> = members.iter().map(axon_type_name).collect();
            parts.join("|")
        }
        AxonType::RawPtr(inner) => format!("*{}", axon_type_name(inner)),
    }
}

/// Returns a display string for an `AxonType` suitable for error messages.
/// Identical to `axon_type_name` for now; separated so they can diverge.
/// Is `name` an **exfiltration sink** — a builtin that sends data off the
/// program boundary, where a `@[sensitive]` value must never go (E1206)?
/// Covers: AI calls (to a model), `write_file` (to disk — persisting PII), and
/// `exec` (to a spawned process — e.g. piping data to `curl`). Returns the
/// human-readable boundary name for the diagnostic.
/// Collect every expression in RETURN position of `body`: the STRUCTURAL TAIL of
/// a block (recursing through nested blocks / if-else branches / match arms),
/// plus every explicit `return <e>` reachable anywhere. Used by the R6
/// return-value taint analysis.
fn collect_return_exprs<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
    // Every explicit `return <e>` anywhere in the body is a return position.
    collect_explicit_returns(e, out);
    // Plus the structural tail.
    collect_tail_expr(e, out);
}

/// The structural tail expression(s) of `e` (the value a block "falls off" to),
/// recursing into block-last / if-branches / match-arm-bodies.
fn collect_tail_expr<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
    use crate::ast::Expr as E;
    match e {
        E::Block(stmts) => {
            if let Some(last) = stmts.last() {
                collect_tail_expr(&last.expr, out);
            }
        }
        E::If { then, else_, .. } => {
            collect_tail_expr(then, out);
            if let Some(els) = else_ {
                collect_tail_expr(els, out);
            }
        }
        E::Match { arms, .. } => {
            for arm in arms {
                collect_tail_expr(&arm.body, out);
            }
        }
        // A `return`/leaf/value expression is itself the tail (an explicit
        // return is also picked up by collect_explicit_returns; harmless dup).
        other => out.push(other),
    }
}

/// Collect every explicit `return <e>` expression nested anywhere under `e`.
/// (A direct match rather than via `each_subexpr`, whose callback lifetime can't
/// thread the collected references back out.)
fn collect_explicit_returns<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
    use crate::ast::Expr as E;
    match e {
        E::Return(Some(inner)) => {
            out.push(inner);
            collect_explicit_returns(inner, out);
        }
        E::Block(stmts) | E::While { body: stmts, .. } | E::WhileLet { body: stmts, .. } => {
            for s in stmts {
                collect_explicit_returns(&s.expr, out);
            }
        }
        E::WithHandler { handler, body } => {
            if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                for arm in arms.iter().chain(return_arm.as_deref()) {
                    collect_explicit_returns(&arm.body, out);
                }
            }
            collect_explicit_returns(body, out);
        }
        E::For {
            start, end, body, ..
        } => {
            collect_explicit_returns(start, out);
            collect_explicit_returns(end, out);
            for s in body {
                collect_explicit_returns(&s.expr, out);
            }
        }
        E::Let { value, .. } | E::Own { value, .. } | E::RefBind { value, .. } => {
            collect_explicit_returns(value, out)
        }
        E::Call { callee, args, .. } => {
            collect_explicit_returns(callee, out);
            for a in args {
                collect_explicit_returns(a, out);
            }
        }
        E::MethodCall { receiver, args, .. } => {
            collect_explicit_returns(receiver, out);
            for a in args {
                collect_explicit_returns(a, out);
            }
        }
        E::BinOp { left, right, .. } => {
            collect_explicit_returns(left, out);
            collect_explicit_returns(right, out);
        }
        E::UnaryOp { operand, .. } => collect_explicit_returns(operand, out),
        E::Question(inner) | E::Spawn(inner) | E::Comptime(inner) => {
            collect_explicit_returns(inner, out)
        }
        E::Match { subject, arms } => {
            collect_explicit_returns(subject, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_explicit_returns(g, out);
                }
                collect_explicit_returns(&arm.body, out);
            }
        }
        E::If { cond, then, else_ } => {
            collect_explicit_returns(cond, out);
            collect_explicit_returns(then, out);
            if let Some(els) = else_ {
                collect_explicit_returns(els, out);
            }
        }
        E::Select(arms) => {
            for arm in arms {
                collect_explicit_returns(&arm.recv, out);
                collect_explicit_returns(&arm.body, out);
            }
        }
        E::Lambda { body, .. } => collect_explicit_returns(body, out),
        E::FieldAccess { receiver, .. } => collect_explicit_returns(receiver, out),
        E::Index { receiver, index } => {
            collect_explicit_returns(receiver, out);
            collect_explicit_returns(index, out);
        }
        E::Tuple(elems) | E::Array(elems) => {
            for el in elems {
                collect_explicit_returns(el, out);
            }
        }
        E::FmtStr { parts } => {
            for p in parts {
                if let crate::ast::FmtPart::Expr(inner) = p {
                    collect_explicit_returns(inner, out);
                }
            }
        }
        E::Ok(inner) | E::Err(inner) | E::Some(inner) => collect_explicit_returns(inner, out),
        E::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_explicit_returns(v, out);
            }
        }
        E::Assign { value, .. } => collect_explicit_returns(value, out),
        E::AssignTo { place, value } => {
            collect_explicit_returns(place, out);
            collect_explicit_returns(value, out);
        }
        E::Return(None)
        | E::Ident(_)
        | E::Literal(_)
        | E::None
        | E::Break
        | E::Continue
        | E::InlineAsm { .. } => {}
    }
}

/// True when expression `e` carries the identifier `name` in a "this value is
/// the argument" sense: the bare identifier, a field access whose receiver
/// carries it (`u.email`), an index/cast of it, or a string interpolation that
/// mentions it. Conservative for taint: a match/call that merely contains the
/// name elsewhere is not counted (only flow-through forms).
fn arg_carries_ident(e: &Expr, name: &str) -> bool {
    match e {
        Expr::Ident(n) => n == name,
        Expr::FieldAccess { receiver, .. } => arg_carries_ident(receiver, name),
        Expr::Index { receiver, .. } => arg_carries_ident(receiver, name),
        Expr::FmtStr { parts } => parts.iter().any(|p| match p {
            crate::ast::FmtPart::Expr(inner) => arg_carries_ident(inner, name),
            _ => false,
        }),
        _ => false,
    }
}

/// Invoke `f` on each DIRECT sub-expression of `e` (one level). Used by the
/// taint walker to recurse uniformly without re-listing the AST per call site.
fn each_subexpr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    use crate::ast::Expr as E;
    match e {
        E::Block(stmts) | E::While { body: stmts, .. } | E::WhileLet { body: stmts, .. } => {
            for s in stmts {
                f(&s.expr);
            }
        }
        E::WithHandler { handler, body } => {
            if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                for arm in arms.iter().chain(return_arm.as_deref()) {
                    f(&arm.body);
                }
            }
            f(body);
        }
        E::Let { value, .. } | E::Own { value, .. } | E::RefBind { value, .. } => f(value),
        E::Call { callee, args, .. } => {
            f(callee);
            for a in args {
                f(a);
            }
        }
        E::MethodCall { receiver, args, .. } => {
            f(receiver);
            for a in args {
                f(a);
            }
        }
        E::BinOp { left, right, .. } => {
            f(left);
            f(right);
        }
        E::UnaryOp { operand, .. } => f(operand),
        E::Question(inner) | E::Spawn(inner) | E::Comptime(inner) => f(inner),
        E::Match { subject, arms } => {
            f(subject);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    f(g);
                }
                f(&arm.body);
            }
        }
        E::If { cond, then, else_ } => {
            f(cond);
            f(then);
            if let Some(e) = else_ {
                f(e);
            }
        }
        E::Select(arms) => {
            for arm in arms {
                f(&arm.recv);
                f(&arm.body);
            }
        }
        E::Lambda { body, .. } => f(body),
        E::Return(Some(inner)) => f(inner),
        E::FieldAccess { receiver, .. } => f(receiver),
        E::Index { receiver, index } => {
            f(receiver);
            f(index);
        }
        E::Tuple(elems) | E::Array(elems) => {
            for el in elems {
                f(el);
            }
        }
        E::FmtStr { parts } => {
            for p in parts {
                if let crate::ast::FmtPart::Expr(inner) = p {
                    f(inner);
                }
            }
        }
        E::Ok(inner) | E::Err(inner) | E::Some(inner) => f(inner),
        E::StructLit { fields, .. } => {
            for (_, v) in fields {
                f(v);
            }
        }
        E::Assign { value, .. } => f(value),
        E::AssignTo { place, value } => {
            f(place);
            f(value);
        }
        E::For {
            start, end, body, ..
        } => {
            f(start);
            f(end);
            for s in body {
                f(&s.expr);
            }
        }
        E::Ident(_)
        | E::Literal(_)
        | E::None
        | E::Return(None)
        | E::Break
        | E::Continue
        | E::InlineAsm { .. } => {}
    }
}

fn exfiltration_sink_kind(name: &str) -> Option<&'static str> {
    if name == "ai_complete" || name.starts_with("ai_extract") {
        Some("AI call")
    } else if name == "write_file" {
        Some("file write")
    } else if name == "exec" {
        Some("process exec")
    } else {
        None
    }
}

fn axon_type_display(ty: &AxonType) -> String {
    axon_type_name(ty)
}

/// Returns true if two `AxonType` annotations are compatible for signature
/// checking.  Named types must match exactly; generic containers recurse.
/// `TypeParam` matches anything (permissive for generic trait methods).
fn axon_types_compatible(a: &AxonType, b: &AxonType) -> bool {
    // A bare type parameter in the trait definition is compatible with anything.
    if matches!(a, AxonType::TypeParam(_)) || matches!(b, AxonType::TypeParam(_)) {
        return true;
    }
    // Union types are permissive (TS-style) — treated as compatible with anything
    // until the semantic type system supports proper union resolution.
    if matches!(a, AxonType::Union(_)) || matches!(b, AxonType::Union(_)) {
        return true;
    }
    // "Self" placeholder in trait signatures is compatible with any concrete type.
    if matches!(a, AxonType::Named(n) if n == "Self")
        || matches!(b, AxonType::Named(n) if n == "Self")
    {
        return true;
    }
    match (a, b) {
        (AxonType::Named(na), AxonType::Named(nb)) => na == nb,
        (AxonType::Generic { base: ba, args: aa }, AxonType::Generic { base: bb, args: ab }) => {
            ba == bb
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab.iter())
                    .all(|(x, y)| axon_types_compatible(x, y))
        }
        (AxonType::Result { ok: oa, err: ea }, AxonType::Result { ok: ob, err: eb }) => {
            axon_types_compatible(oa, ob) && axon_types_compatible(ea, eb)
        }
        (AxonType::Option(ia), AxonType::Option(ib)) => axon_types_compatible(ia, ib),
        (AxonType::Chan(ia), AxonType::Chan(ib)) => axon_types_compatible(ia, ib),
        (AxonType::Slice(ia), AxonType::Slice(ib)) => axon_types_compatible(ia, ib),
        (AxonType::Ref(ia), AxonType::Ref(ib)) => axon_types_compatible(ia, ib),
        (AxonType::RefMut(ia), AxonType::RefMut(ib)) => axon_types_compatible(ia, ib),
        (AxonType::RawPtr(ia), AxonType::RawPtr(ib)) => axon_types_compatible(ia, ib),
        (AxonType::DynTrait(na), AxonType::DynTrait(nb)) => na == nb,
        (
            AxonType::Fn {
                params: pa,
                ret: ra,
            },
            AxonType::Fn {
                params: pb,
                ret: rb,
            },
        ) => {
            pa.len() == pb.len()
                && pa
                    .iter()
                    .zip(pb.iter())
                    .all(|(x, y)| axon_types_compatible(x, y))
                && axon_types_compatible(ra, rb)
        }
        _ => false,
    }
}

// ── Levenshtein name suggestion (R08) ─────────────────────────────────────────

fn closest_name<'a>(name: &str, candidates: &'a [String]) -> Option<&'a str> {
    candidates
        .iter()
        .filter_map(|c| {
            let d = levenshtein(name, c);
            // Same length-scaled cutoff the resolver uses — a flat `<= 3` here
            // would suggest `pow` for `rows` exactly as it did there.
            if d <= crate::error::suggestion_cutoff(name) {
                Option::Some((d, c.as_str()))
            } else {
                Option::None
            }
        })
        .min_by_key(|(d, _)| *d)
        .map(|(_, s)| s)
}

// ── Phase 13 Slice 2: distribution moment + CDF helpers (checker-side) ────────

fn refine_val_to_f64(v: &RefineVal) -> Option<f64> {
    match v {
        RefineVal::Float(f) => Some(*f),
        RefineVal::Int(n) => Some(*n as f64),
        _ => None,
    }
}

/// Compute E[dist] or Var[dist] from a field-map of f64 values.
fn checker_dist_moment(tag: &str, fields: &HashMap<String, f64>) -> Option<f64> {
    // Gaussian: mu, sigma → E=mu, Var=sigma²
    if let (Some(&mu), Some(&sigma)) = (fields.get("mu"), fields.get("sigma")) {
        return match tag {
            "E" => Some(mu),
            "Var" => Some(sigma * sigma),
            _ => None,
        };
    }
    // Beta: alpha, beta_b → E=alpha/(alpha+beta_b), Var=...
    if let (Some(&alpha), Some(&beta_b)) = (fields.get("alpha"), fields.get("beta_b")) {
        let s = alpha + beta_b;
        return match tag {
            "E" => Some(alpha / s),
            "Var" => Some((alpha * beta_b) / (s * s * (s + 1.0))),
            _ => None,
        };
    }
    None
}

/// Compute CDF P(X <= k) from a field-map for known distributions.
fn checker_dist_cdf(fields: &HashMap<String, f64>, k: f64) -> Option<f64> {
    // Gaussian
    if let (Some(&mu), Some(&sigma)) = (fields.get("mu"), fields.get("sigma")) {
        if sigma > 0.0 {
            let z = (k - mu) / (sigma * std::f64::consts::SQRT_2);
            return Some(0.5 * (1.0 + checker_erf(z)));
        }
    }
    // Beta
    if let (Some(&alpha), Some(&beta_b)) = (fields.get("alpha"), fields.get("beta_b")) {
        if alpha > 0.0 && beta_b > 0.0 {
            // Reuse the same beta CDF implementation via a simpler approximation
            // for the checker-side (constant fold only): use the closed-form from
            // the spec §4.2 for constant parameters.
            // For k outside [0,1] the Beta CDF is 0 or 1:
            if k <= 0.0 {
                return Some(0.0);
            }
            if k >= 1.0 {
                return Some(1.0);
            }
            // Use regularized incomplete beta (Lentz CF), same algo as interp side
            return Some(checker_beta_cdf(alpha, beta_b, k));
        }
    }
    None
}

fn checker_erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    sign * (1.0 - poly * (-x * x).exp())
}

fn checker_beta_cdf(alpha: f64, beta_b: f64, x: f64) -> f64 {
    if x > (alpha + 1.0) / (alpha + beta_b + 2.0) {
        return 1.0 - checker_beta_cdf(beta_b, alpha, 1.0 - x);
    }
    let ln_beta =
        checker_ln_gamma(alpha) + checker_ln_gamma(beta_b) - checker_ln_gamma(alpha + beta_b);
    let front = (alpha * x.ln() + beta_b * (1.0 - x).ln() - ln_beta).exp() / alpha;
    front * checker_beta_cf(alpha, beta_b, x)
}

fn checker_beta_cf(alpha: f64, beta_b: f64, x: f64) -> f64 {
    let max_iter = 200;
    let eps = 1e-10;
    let mut c = 1.0_f64;
    let mut d = 1.0 - (alpha + beta_b) * x / (alpha + 1.0);
    d = 1.0
        / if d.abs() < f64::MIN_POSITIVE {
            f64::MIN_POSITIVE
        } else {
            d
        };
    let mut f = d;
    for m in 1..=max_iter {
        let m = m as f64;
        let num = m * (beta_b - m) * x / ((alpha + 2.0 * m - 1.0) * (alpha + 2.0 * m));
        d = 1.0 + num * d;
        c = 1.0 + num / c;
        d = 1.0
            / if d.abs() < f64::MIN_POSITIVE {
                f64::MIN_POSITIVE
            } else {
                d
            };
        c = if c.abs() < f64::MIN_POSITIVE {
            f64::MIN_POSITIVE
        } else {
            c
        };
        f *= d * c;
        let num =
            -(alpha + m) * (alpha + beta_b + m) * x / ((alpha + 2.0 * m) * (alpha + 2.0 * m + 1.0));
        d = 1.0 + num * d;
        c = 1.0 + num / c;
        d = 1.0
            / if d.abs() < f64::MIN_POSITIVE {
                f64::MIN_POSITIVE
            } else {
                d
            };
        c = if c.abs() < f64::MIN_POSITIVE {
            f64::MIN_POSITIVE
        } else {
            c
        };
        let delta = d * c;
        f *= delta;
        if (delta - 1.0).abs() < eps {
            break;
        }
    }
    f
}

fn checker_ln_gamma(x: f64) -> f64 {
    let p = [
        676.5203681218851_f64,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    let x = x - 1.0;
    let mut a = 0.999_999_999_999_809_9_f64;
    for (i, &p_i) in p.iter().enumerate() {
        a += p_i / (x + i as f64 + 1.0);
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

// ── Wave R3B: Rattle-inspired surface totality, panic-freedom & dialect checks ──

const RATTLE_IO_BUILTINS: &[&str] = &[
    "println",
    "print",
    "eprintln",
    "read_file",
    "write_file",
    "append_file",
    "delete_file",
    "http_get",
    "http_post",
    "shell",
    "os_axond_rpc",
    "exec",
    "env_get",
    "exit",
];

const RATTLE_PANIC_BUILTINS: &[&str] = &["panic", "assert", "unwrap", "expect"];

fn collect_called_names(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Call { callee, args, .. } => {
            if let Expr::Ident(name) = callee.as_ref() {
                out.push(name.clone());
            } else {
                collect_called_names(callee, out);
            }
            for a in args {
                collect_called_names(a, out);
            }
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
        } => {
            out.push(method.clone());
            collect_called_names(receiver, out);
            for a in args {
                collect_called_names(a, out);
            }
        }
        Expr::Block(stmts) => {
            for s in stmts {
                collect_called_names(&s.expr, out);
            }
        }
        Expr::Let { value, .. } | Expr::Own { value, .. } | Expr::RefBind { value, .. } => {
            collect_called_names(value, out);
        }
        Expr::Return(Some(e)) | Expr::Ok(e) | Expr::Err(e) | Expr::Some(e) | Expr::Question(e) => {
            collect_called_names(e, out);
        }
        Expr::If { cond, then, else_ } => {
            collect_called_names(cond, out);
            collect_called_names(then, out);
            if let Some(eb) = else_ {
                collect_called_names(eb, out);
            }
        }
        Expr::While { cond, body } => {
            collect_called_names(cond, out);
            for s in body {
                collect_called_names(&s.expr, out);
            }
        }
        Expr::WhileLet { expr, body, .. } => {
            collect_called_names(expr, out);
            for s in body {
                collect_called_names(&s.expr, out);
            }
        }
        Expr::For {
            start, end, body, ..
        } => {
            collect_called_names(start, out);
            collect_called_names(end, out);
            for s in body {
                collect_called_names(&s.expr, out);
            }
        }
        Expr::Lambda { body, .. } | Expr::WithHandler { body, .. } => {
            collect_called_names(body, out);
        }
        Expr::Assign { value, .. } => collect_called_names(value, out),
        Expr::AssignTo { place, value } => {
            collect_called_names(place, out);
            collect_called_names(value, out);
        }
        Expr::Spawn(e) | Expr::Comptime(e) => collect_called_names(e, out),
        Expr::BinOp { left, right, .. } => {
            collect_called_names(left, out);
            collect_called_names(right, out);
        }
        Expr::UnaryOp { operand, .. } => collect_called_names(operand, out),
        Expr::FieldAccess { receiver, .. } => collect_called_names(receiver, out),
        Expr::Index { receiver, index } => {
            collect_called_names(receiver, out);
            collect_called_names(index, out);
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_called_names(v, out);
            }
        }
        Expr::Array(items) | Expr::Tuple(items) => {
            for it in items {
                collect_called_names(it, out);
            }
        }
        Expr::Match { subject, arms } => {
            collect_called_names(subject, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_called_names(g, out);
                }
                collect_called_names(&arm.body, out);
            }
        }
        _ => {}
    }
}

impl CheckCtx {
    fn build_rattle_transitive_effects(&mut self, program: &Program) {
        self.rattle_fn_io_callee.clear();
        self.rattle_fn_panic_callee.clear();
        let mut edges: HashMap<String, Vec<String>> = HashMap::new();
        for item in &program.items {
            if let Item::FnDef(f) = item {
                let mut direct = Vec::new();
                collect_called_names(&f.body, &mut direct);
                for callee in &direct {
                    if RATTLE_IO_BUILTINS.contains(&callee.as_str()) {
                        self.rattle_fn_io_callee
                            .entry(f.name.clone())
                            .or_insert_with(|| callee.clone());
                    }
                    if RATTLE_PANIC_BUILTINS.contains(&callee.as_str()) {
                        self.rattle_fn_panic_callee
                            .entry(f.name.clone())
                            .or_insert_with(|| callee.clone());
                    }
                }
                edges.insert(f.name.clone(), direct);
            }
        }
        // Bounded fixed-point closure over user-fn call edges (terminates in <= |V| rounds).
        loop {
            let mut changed = false;
            for (fname, callees) in &edges {
                if !self.rattle_fn_io_callee.contains_key(fname) {
                    if let Some((callee, wit)) = callees.iter().find_map(|c| {
                        self.rattle_fn_io_callee
                            .get(c)
                            .map(|w| (c.clone(), w.clone()))
                    }) {
                        self.rattle_fn_io_callee
                            .insert(fname.clone(), format!("{callee} -> {wit}"));
                        changed = true;
                    }
                }
                if !self.rattle_fn_panic_callee.contains_key(fname) {
                    if let Some((callee, wit)) = callees.iter().find_map(|c| {
                        self.rattle_fn_panic_callee
                            .get(c)
                            .map(|w| (c.clone(), w.clone()))
                    }) {
                        self.rattle_fn_panic_callee
                            .insert(fname.clone(), format!("{callee} -> {wit}"));
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn check_rattle_surface_contracts(&mut self, f: &FnDef) {
        let has_total = f.attrs.iter().any(|a| a.name == "total");
        let has_never_panics = f.attrs.iter().any(|a| a.name == "never_panics");
        let has_unconfined = f.attrs.iter().any(|a| a.name == "unconfined");
        let has_verified = f.attrs.iter().any(|a| a.name == "verified");

        if !(has_total || has_never_panics || has_verified || !f.ensures.is_empty()) {
            return;
        }

        let mut called = Vec::new();
        collect_called_names(&f.body, &mut called);

        if has_total && has_unconfined {
            self.errors.push(
                CheckError::new(
                    crate::error::E1620,
                    format!(
                        "`{}` cannot be both `@[total]` and `@[unconfined]` (ambient IO may block or exit)",
                        f.name
                    ),
                )
                .with_span(f.span),
            );
        }

        if has_total {
            for callee in &called {
                let witness = if RATTLE_IO_BUILTINS.contains(&callee.as_str())
                    || RATTLE_PANIC_BUILTINS.contains(&callee.as_str())
                {
                    Some(callee.clone())
                } else if let Some(w) = self.rattle_fn_io_callee.get(callee) {
                    Some(format!("{callee} -> {w}"))
                } else if let Some(w) = self.rattle_fn_panic_callee.get(callee) {
                    Some(format!("{callee} -> {w}"))
                } else {
                    None
                };
                if let Some(wit) = witness {
                    self.errors.push(
                        CheckError::new(
                            crate::error::E1620,
                            format!(
                                "`@[total]` fn `{}` cannot call IO or panicking primitive `{wit}`",
                                f.name
                            ),
                        )
                        .with_span(f.span),
                    );
                    break;
                }
            }
        }

        if has_never_panics {
            for callee in &called {
                let witness = if RATTLE_PANIC_BUILTINS.contains(&callee.as_str()) {
                    Some(callee.clone())
                } else if let Some(w) = self.rattle_fn_panic_callee.get(callee) {
                    Some(format!("{callee} -> {w}"))
                } else {
                    None
                };
                if let Some(wit) = witness {
                    self.errors.push(
                        CheckError::new(
                            crate::error::E1621,
                            format!(
                                "`@[never_panics]` fn `{}` cannot call panicking primitive `{wit}`",
                                f.name
                            ),
                        )
                        .with_span(f.span),
                    );
                    break;
                }
            }
        }

        if has_verified && !has_unconfined {
            for callee in &called {
                let witness = if RATTLE_IO_BUILTINS.contains(&callee.as_str()) {
                    Some(callee.clone())
                } else if let Some(w) = self.rattle_fn_io_callee.get(callee) {
                    Some(format!("{callee} -> {w}"))
                } else {
                    None
                };
                if let Some(wit) = witness {
                    self.errors.push(
                        CheckError::new(
                            crate::error::E1622,
                            format!(
                                "`@[verified]` fn `{}` performs ambient IO `{wit}` without `@[unconfined]`",
                                f.name
                            ),
                        )
                        .with_span(f.span),
                    );
                    break;
                }
            }
        }

        // Anti-vacuity check: reject trivial `ensures { true }` under `@[verified]` (or any ensures)
        for ens in &f.ensures {
            if matches!(ens.expr.as_ref(), Expr::Literal(crate::ast::Literal::Bool(true))) {
                self.errors.push(
                    CheckError::new(
                        crate::error::E1622,
                        format!(
                            "vacuous `ensures {{ true }}` contract in `{}` provides zero guarantee",
                            f.name
                        ),
                    )
                    .with_span(ens.span),
                );
            }
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{
        AxonType, BinOp, EnumDef, EnumVariant, Expr, FnDef, Item, Literal, MatchArm, Pattern,
        Program, Stmt,
    };

    // ── Helpers ───────────────────────────────────────────────────────────────

    fn make_program(items: Vec<Item>) -> Program {
        Program { items }
    }

    fn simple_fn(
        name: &str,
        params: Vec<crate::ast::Param>,
        return_type: Option<AxonType>,
        body: Expr,
    ) -> Item {
        Item::FnDef(FnDef {
            public: false,
            name: name.to_string(),
            generic_params: vec![],
            generic_bounds: vec![],
            params,
            return_type,
            body,
            attrs: vec![],
            contained: None,
            verify: None,
            effect_row: None,
            requires: vec![],
            ensures: vec![],
            span: crate::span::Span::dummy(),
        })
    }

    fn param(name: &str, ty: AxonType) -> crate::ast::Param {
        crate::ast::Param {
            name: name.to_string(),
            ty,
            span: crate::span::Span::dummy(),
        }
    }

    fn lit_int(n: i64) -> Expr {
        Expr::Literal(Literal::Int(n))
    }

    fn lit_str(s: &str) -> Expr {
        Expr::Literal(Literal::Str(s.to_string()))
    }

    fn ident(s: &str) -> Expr {
        Expr::Ident(s.to_string())
    }

    fn block(stmts: Vec<Expr>) -> Expr {
        Expr::Block(stmts.into_iter().map(Stmt::simple).collect())
    }

    fn mk_ctx(fn_sigs: HashMap<String, FnSig>) -> CheckCtx {
        CheckCtx::new("test.ax", fn_sigs, HashMap::new())
    }

    fn run(ctx: &mut CheckCtx, program: &Program) -> Vec<CheckError> {
        ctx.check_program(program, HashMap::new())
    }

    fn run_with_types(
        ctx: &mut CheckCtx,
        program: &Program,
        expr_types: HashMap<String, Type>,
    ) -> Vec<CheckError> {
        ctx.check_program(program, expr_types)
    }

    // ── R01: Option<i32> passed to fn expecting i32 → E0301 ──────────────────

    #[test]
    fn r01_option_used_as_value() {
        // fn add_one(x: i32) -> i32 { x }
        // fn caller(opt_val: Option<i32>) -> i32 { add_one(opt_val) }
        let mut sigs = HashMap::new();
        sigs.insert(
            "add_one".to_string(),
            FnSig {
                params: vec![Type::I32],
                ret: Type::I32,
            },
        );

        let mut ctx = mk_ctx(sigs);

        let program = make_program(vec![simple_fn(
            "caller",
            vec![param(
                "opt_val",
                AxonType::Option(Box::new(AxonType::Named("i32".into()))),
            )],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::Call {
                callee: Box::new(ident("add_one")),
                args: vec![ident("opt_val")],
                tier: None,
            }]),
        )]);

        // Seed the arg node with Option<i32> so the checker sees it.
        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_caller.body.stmt_0.arg_0".to_string(),
            Type::Option(Box::new(Type::I32)),
        );
        // Return value matches i32 — suppress spurious R07.
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::I32);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors.iter().any(|e| e.code == E0301),
            "expected E0301, got: {errors:?}"
        );
    }

    // ── R02: fn returning Result called, result not used → E0302 ─────────────

    #[test]
    fn r02_result_ignored() {
        // fn may_fail() -> Result<i32, str> { ... }
        // fn caller() -> () { may_fail(); 0 }  ← result ignored
        let mut sigs = HashMap::new();
        sigs.insert(
            "may_fail".to_string(),
            FnSig {
                params: vec![],
                ret: Type::Result(Box::new(Type::I32), Box::new(Type::Str)),
            },
        );

        let mut ctx = mk_ctx(sigs);

        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("()".into())),
            // Block: stmt 0 (non-final) = may_fail(); stmt 1 (final) = 0
            block(vec![
                Expr::Call {
                    callee: Box::new(ident("may_fail")),
                    args: vec![],
                    tier: None,
                },
                lit_int(0),
            ]),
        )]);

        let errors = run(&mut ctx, &program);
        assert!(
            errors.iter().any(|e| e.code == E0302),
            "expected E0302, got: {errors:?}"
        );
    }

    // ── R03: ? operator in fn returning () → E0303 ────────────────────────────

    #[test]
    fn r03_question_in_unit_fn() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn caller() -> () { x? }
        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("()".into())),
            block(vec![Expr::Question(Box::new(ident("x")))]),
        )]);

        let errors = run(&mut ctx, &program);
        assert!(
            errors.iter().any(|e| e.code == E0303),
            "expected E0303, got: {errors:?}"
        );
    }

    // ── R04: match on Option missing None arm → E0304 ─────────────────────────

    #[test]
    fn r04_match_option_missing_none() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f(x: Option<i32>) -> i32 {
        //   match x { Some(v) => v }   ← missing None arm
        // }
        let program = make_program(vec![simple_fn(
            "f",
            vec![param(
                "x",
                AxonType::Option(Box::new(AxonType::Named("i32".into()))),
            )],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::Match {
                subject: Box::new(ident("x")),
                arms: vec![MatchArm {
                    pattern: Pattern::Some(Box::new(Pattern::Ident("v".into()))),
                    guard: Option::None,
                    body: ident("v"),
                }],
            }]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_f.body.stmt_0.subject".to_string(),
            Type::Option(Box::new(Type::I32)),
        );
        // Suppress R07 for the match expression result.
        expr_types.insert("#fn_f.body.stmt_0".to_string(), Type::I32);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors
                .iter()
                .any(|e| e.code == E0304 && e.message.contains("None")),
            "expected E0304 (missing None), got: {errors:?}"
        );
    }

    // ── R05: fn called with wrong number of args → E0305 ─────────────────────

    #[test]
    fn r05_wrong_arg_count() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "two_arg".to_string(),
            FnSig {
                params: vec![Type::I32, Type::I32],
                ret: Type::I32,
            },
        );
        let mut ctx = mk_ctx(sigs);

        // fn caller() -> i32 { two_arg(1) }  ← 1 arg, expects 2
        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::Call {
                callee: Box::new(ident("two_arg")),
                args: vec![lit_int(1)],
                tier: None,
            }]),
        )]);

        let errors = run(&mut ctx, &program);
        assert!(
            errors.iter().any(|e| e.code == E0305),
            "expected E0305, got: {errors:?}"
        );
    }

    // ── R06: fn called with wrong arg type → E0306 ────────────────────────────

    #[test]
    fn r06_wrong_arg_type() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "wants_bool".to_string(),
            FnSig {
                params: vec![Type::Bool],
                ret: Type::Unit,
            },
        );
        let mut ctx = mk_ctx(sigs);

        // fn caller() -> () { wants_bool(42); true }
        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("()".into())),
            block(vec![
                // non-final: wants_bool(42)
                Expr::Call {
                    callee: Box::new(ident("wants_bool")),
                    args: vec![lit_int(42)], // i64 ≠ bool → E0306
                    tier: None,
                },
                // final: bool to keep R07 happy with () return type
                Expr::Literal(Literal::Bool(true)),
            ]),
        )]);

        let mut expr_types = HashMap::new();
        // Stamp non-final call as Unit so R02 doesn't fire.
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::Unit);
        // Final bool → () for R07.
        expr_types.insert("#fn_caller.body.stmt_1".to_string(), Type::Unit);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors.iter().any(|e| e.code == E0306),
            "expected E0306, got: {errors:?}"
        );
    }

    // ── R07: fn declares ->i32 but returns str → E0307 ───────────────────────

    #[test]
    fn r07_return_type_mismatch() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f() -> i32 { "hello" }
        let program = make_program(vec![simple_fn(
            "f",
            vec![],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![lit_str("hello")]),
        )]);

        let errors = run(&mut ctx, &program);
        assert!(
            errors.iter().any(|e| e.code == E0307),
            "expected E0307, got: {errors:?}"
        );
    }

    // ── R08: type annotation uses unknown type name → E0308 ──────────────────

    #[test]
    fn r08_unknown_type() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f(x: Flibbertigibbet) -> i32 { 0 }
        let program = make_program(vec![simple_fn(
            "f",
            vec![param("x", AxonType::Named("Flibbertigibbet".into()))],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![lit_int(0)]),
        )]);

        let errors = run(&mut ctx, &program);
        assert!(
            errors.iter().any(|e| e.code == E0308),
            "expected E0308, got: {errors:?}"
        );
    }

    // ── R11: field access on i32 → E0309 ─────────────────────────────────────

    #[test]
    fn r11_field_access_on_non_struct() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f() -> i32 { let x = 42; x.foo }
        let program = make_program(vec![simple_fn(
            "f",
            vec![],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![
                Expr::Let {
                    ty: None,
                    name: "x".into(),
                    value: Box::new(lit_int(42)),
                },
                Expr::FieldAccess {
                    receiver: Box::new(ident("x")),
                    field: "foo".into(),
                },
            ]),
        )]);

        // Tell the checker the receiver has type i32.
        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_f.body.stmt_1.receiver".to_string(), Type::I32);
        // Suppress R07: stamp the field access result as i32.
        expr_types.insert("#fn_f.body.stmt_1".to_string(), Type::I32);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors.iter().any(|e| e.code == E0401 || e.code == E0309),
            "expected E0401 (or E0309), got: {errors:?}"
        );
    }

    // ── R12: Deferred type passes silently → no E0306 / E0301 ────────────────

    #[test]
    fn r12_deferred_type_silent() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "takes_i32".to_string(),
            FnSig {
                params: vec![Type::I32],
                ret: Type::Unit,
            },
        );
        let mut ctx = mk_ctx(sigs);

        // fn f(x: Uncertain<i32>) -> () { takes_i32(x); true }
        let program = make_program(vec![simple_fn(
            "f",
            vec![param("x", AxonType::Named("Uncertain<i32>".into()))],
            Option::Some(AxonType::Named("()".into())),
            block(vec![
                Expr::Call {
                    callee: Box::new(ident("takes_i32")),
                    args: vec![ident("x")],
                    tier: None,
                },
                Expr::Literal(Literal::Bool(true)),
            ]),
        )]);

        let mut expr_types = HashMap::new();
        // Stamp the arg as Deferred — checker must skip R06/R01.
        expr_types.insert(
            "#fn_f.body.stmt_0.arg_0".to_string(),
            Type::Deferred("Uncertain<i32>".into()),
        );
        expr_types.insert("#fn_f.body.stmt_0".to_string(), Type::Unit);
        // Suppress R07: the final bool maps to ().
        expr_types.insert("#fn_f.body.stmt_1".to_string(), Type::Unit);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let type_errors: Vec<_> = errors
            .iter()
            .filter(|e| e.code == E0306 || e.code == E0301)
            .collect();
        assert!(
            type_errors.is_empty(),
            "expected no E0306/E0301 for Deferred arg, got: {type_errors:?}"
        );
    }

    // ── R04 extra: match on Result missing Err arm → E0304 ───────────────────

    #[test]
    fn r04_match_result_missing_err() {
        let mut ctx = mk_ctx(HashMap::new());

        let program = make_program(vec![simple_fn(
            "f",
            vec![param(
                "r",
                AxonType::Result {
                    ok: Box::new(AxonType::Named("i32".into())),
                    err: Box::new(AxonType::Named("str".into())),
                },
            )],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::Match {
                subject: Box::new(ident("r")),
                arms: vec![MatchArm {
                    pattern: Pattern::Ok(Box::new(Pattern::Ident("v".into()))),
                    guard: Option::None,
                    body: ident("v"),
                }],
            }]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_f.body.stmt_0.subject".to_string(),
            Type::Result(Box::new(Type::I32), Box::new(Type::Str)),
        );
        expr_types.insert("#fn_f.body.stmt_0".to_string(), Type::I32);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors
                .iter()
                .any(|e| e.code == E0304 && e.message.contains("Err")),
            "expected E0304 (missing Err), got: {errors:?}"
        );
    }

    // ── R03 extra: ? inside Result-returning fn is fine ───────────────────────

    #[test]
    fn r03_question_in_result_fn_ok() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f() -> Result<i32, str> { x? }
        let program = make_program(vec![simple_fn(
            "f",
            vec![],
            Option::Some(AxonType::Result {
                ok: Box::new(AxonType::Named("i32".into())),
                err: Box::new(AxonType::Named("str".into())),
            }),
            block(vec![Expr::Question(Box::new(ident("x")))]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_f.body.stmt_0".to_string(),
            Type::Result(Box::new(Type::I32), Box::new(Type::Str)),
        );

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let r03_errors: Vec<_> = errors.iter().filter(|e| e.code == E0303).collect();
        assert!(
            r03_errors.is_empty(),
            "expected no E0303 in Result-returning fn, got: {r03_errors:?}"
        );
    }

    // ── R02 extra: assigned Result is not ignored ─────────────────────────────

    #[test]
    fn r02_assigned_result_not_ignored() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "may_fail".to_string(),
            FnSig {
                params: vec![],
                ret: Type::Result(Box::new(Type::I32), Box::new(Type::Str)),
            },
        );
        let mut ctx = mk_ctx(sigs);

        // fn f() -> () { let r = may_fail(); }
        let program = make_program(vec![simple_fn(
            "f",
            vec![],
            Option::Some(AxonType::Named("()".into())),
            block(vec![Expr::Let {
                ty: None,
                name: "r".into(),
                value: Box::new(Expr::Call {
                    callee: Box::new(ident("may_fail")),
                    args: vec![],
                    tier: None,
                }),
            }]),
        )]);

        let errors = run(&mut ctx, &program);
        let r02: Vec<_> = errors.iter().filter(|e| e.code == E0302).collect();
        assert!(
            r02.is_empty(),
            "E0302 should not fire for assigned Result, got: {r02:?}"
        );
    }

    // ── R01 via BinOp: Option<i32> + i32 ─────────────────────────────────────

    #[test]
    fn r01_option_in_binop() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f(x: Option<i32>) -> i32 { x + 1 }
        let program = make_program(vec![simple_fn(
            "f",
            vec![param(
                "x",
                AxonType::Option(Box::new(AxonType::Named("i32".into()))),
            )],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::BinOp {
                op: BinOp::Add,
                left: Box::new(ident("x")),
                right: Box::new(lit_int(1)),
            }]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_f.body.stmt_0.left".to_string(),
            Type::Option(Box::new(Type::I32)),
        );
        // Result of binop is i32 — matches return type.
        expr_types.insert("#fn_f.body.stmt_0".to_string(), Type::I32);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors.iter().any(|e| e.code == E0301),
            "expected E0301 for Option in BinOp, got: {errors:?}"
        );
    }

    // ── Fix #4: arithmetic on non-numeric type emits error ────────────────────

    #[test]
    fn fix4_arithmetic_on_str_errors() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f(s: str) -> i64 { s + 1 }
        let program = make_program(vec![simple_fn(
            "f",
            vec![param("s", AxonType::Named("str".into()))],
            Option::Some(AxonType::Named("i64".into())),
            block(vec![Expr::BinOp {
                op: BinOp::Add,
                left: Box::new(ident("s")),
                right: Box::new(lit_int(1)),
            }]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_f.body.stmt_0.left".to_string(), Type::Str);
        expr_types.insert("#fn_f.body.stmt_0.right".to_string(), Type::I64);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            !errors.is_empty(),
            "expected error for str + i64 arithmetic, got none"
        );
    }

    #[test]
    fn fix4_arithmetic_on_numeric_ok() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f(x: i64) -> i64 { x + 1 }
        let program = make_program(vec![simple_fn(
            "f",
            vec![param("x", AxonType::Named("i64".into()))],
            Option::Some(AxonType::Named("i64".into())),
            block(vec![Expr::BinOp {
                op: BinOp::Add,
                left: Box::new(ident("x")),
                right: Box::new(lit_int(1)),
            }]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_f.body.stmt_0.left".to_string(), Type::I64);
        expr_types.insert("#fn_f.body.stmt_0.right".to_string(), Type::I64);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let arith_errors: Vec<_> = errors
            .iter()
            .filter(|e| e.message.contains("non-numeric"))
            .collect();
        assert!(
            arith_errors.is_empty(),
            "i64 arithmetic should be error-free, got: {arith_errors:?}"
        );
    }

    #[test]
    fn fix4_modulo_on_bool_errors() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f(b: bool) -> i64 { b % 2 }
        let program = make_program(vec![simple_fn(
            "f",
            vec![param("b", AxonType::Named("bool".into()))],
            Option::Some(AxonType::Named("i64".into())),
            block(vec![Expr::BinOp {
                op: BinOp::Rem,
                left: Box::new(ident("b")),
                right: Box::new(lit_int(2)),
            }]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_f.body.stmt_0.left".to_string(), Type::Bool);
        expr_types.insert("#fn_f.body.stmt_0.right".to_string(), Type::I64);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            !errors.is_empty(),
            "expected error for bool % i64, got none"
        );
    }

    // ── Integer widening at call sites: i32 arg to i64 param is OK ───────────

    #[test]
    fn r06_i32_to_i64_widening_is_ok() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "wants_i64".to_string(),
            FnSig {
                params: vec![Type::I64],
                ret: Type::Unit,
            },
        );
        let mut ctx = mk_ctx(sigs);

        // fn caller() -> () { wants_i64(x_i32) }
        // where x_i32 has type i32 — should NOT produce E0306
        let program = make_program(vec![simple_fn(
            "caller",
            vec![param("x", AxonType::Named("i32".into()))],
            Option::Some(AxonType::Named("()".into())),
            block(vec![
                Expr::Call {
                    callee: Box::new(ident("wants_i64")),
                    args: vec![ident("x")],
                    tier: None,
                },
                Expr::Literal(Literal::Bool(true)),
            ]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_caller.body.stmt_0.arg_0".to_string(), Type::I32);
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::Unit);
        expr_types.insert("#fn_caller.body.stmt_1".to_string(), Type::Unit);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let r06_errors: Vec<_> = errors.iter().filter(|e| e.code == E0306).collect();
        assert!(
            r06_errors.is_empty(),
            "i32→i64 widening should not produce E0306, got: {r06_errors:?}"
        );
    }

    #[test]
    fn r06_bool_to_i64_no_widening() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "wants_i64".to_string(),
            FnSig {
                params: vec![Type::I64],
                ret: Type::Unit,
            },
        );
        let mut ctx = mk_ctx(sigs);

        // fn caller() -> () { wants_i64(true) } — bool→i64 is not widening
        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("()".into())),
            block(vec![
                Expr::Call {
                    callee: Box::new(ident("wants_i64")),
                    args: vec![Expr::Literal(Literal::Bool(true))],
                    tier: None,
                },
                Expr::Literal(Literal::Bool(false)),
            ]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_caller.body.stmt_0.arg_0".to_string(), Type::Bool);
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::Unit);
        expr_types.insert("#fn_caller.body.stmt_1".to_string(), Type::Unit);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors.iter().any(|e| e.code == E0306),
            "bool→i64 should produce E0306 (not a widening), got: {errors:?}"
        );
    }

    // ── Generic functions ────────────────────────────────────────────────────

    #[test]
    fn generic_fn_type_param_not_flagged_as_unknown() {
        // `fn identity<T>(x: T) -> T { x }` — `T` must not produce E0308.
        use crate::ast::{AxonType, Expr};
        let body = Expr::Ident("x".into());
        let fndef = Item::FnDef(FnDef {
            public: false,
            name: "identity".into(),
            generic_params: vec!["T".into()],
            generic_bounds: vec![],
            params: vec![param("x", AxonType::Named("T".into()))],
            return_type: Some(AxonType::Named("T".into())),
            body,
            attrs: vec![],
            contained: None,
            verify: None,
            effect_row: None,
            requires: vec![],
            ensures: vec![],
            span: crate::span::Span::dummy(),
        });
        let program = make_program(vec![fndef]);
        let mut ctx = mk_ctx(HashMap::new());
        let errors = run_with_types(&mut ctx, &program, HashMap::new());
        let r08: Vec<_> = errors.iter().filter(|e| e.code == E0308).collect();
        assert!(
            r08.is_empty(),
            "generic param T should not produce E0308: {r08:?}"
        );
    }

    // ── Trait validation (E0501 / E0502 / E0503) ─────────────────────────────

    fn make_trait_def(name: &str, methods: Vec<crate::ast::TraitMethod>) -> Item {
        Item::TraitDef(crate::ast::TraitDef {
            name: name.to_string(),
            generic_params: vec![],
            methods,
            span: crate::span::Span::dummy(),
        })
    }

    fn make_trait_method(
        name: &str,
        params: Vec<crate::ast::Param>,
        return_type: Option<AxonType>,
    ) -> crate::ast::TraitMethod {
        crate::ast::TraitMethod {
            name: name.to_string(),
            params,
            return_type,
            span: crate::span::Span::dummy(),
        }
    }

    fn make_impl_block(trait_name: &str, for_type: AxonType, methods: Vec<FnDef>) -> Item {
        Item::ImplBlock(crate::ast::ImplBlock {
            trait_name: trait_name.to_string(),
            for_type,
            methods,
            generic_params: vec![],
            generic_bounds: vec![],
            span: crate::span::Span::dummy(),
        })
    }

    fn make_fndef(name: &str, params: Vec<crate::ast::Param>, ret: Option<AxonType>) -> FnDef {
        FnDef {
            public: false,
            name: name.to_string(),
            generic_params: vec![],
            generic_bounds: vec![],
            params,
            return_type: ret,
            body: lit_int(0),
            attrs: vec![],
            contained: None,
            verify: None,
            effect_row: None,
            requires: vec![],
            ensures: vec![],
            span: crate::span::Span::dummy(),
        }
    }

    // ── E0504: trait bound not satisfied ─────────────────────────────────────

    #[test]
    fn e0504_bound_not_satisfied() {
        // fn show<T: Display>(x: T) — call with Qux which does NOT impl Display.
        // We need: (1) FnDef with bounds, (2) fn_sig with TypeParam param, (3) a call.
        use crate::types::Type;

        // Build fn show<T: Display>(x: T) signature in fn_sigs.
        let mut sigs = HashMap::new();
        sigs.insert(
            "show".to_string(),
            FnSig {
                params: vec![Type::TypeParam("T".into())],
                ret: Type::Unit,
            },
        );
        let mut ctx = mk_ctx(sigs);

        // Register the bound on "show".
        ctx.fn_bounds
            .insert("show".into(), vec![("T".into(), vec!["Display".into()])]);
        // Qux does NOT implement Display (no impl entry).

        // fn caller() { show(qux_val) } where qux_val: Qux
        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            None,
            block(vec![
                Expr::Call {
                    callee: Box::new(ident("show")),
                    args: vec![ident("qux_val")],
                    tier: None,
                },
                lit_int(0),
            ]),
        )]);

        // Inject arg type into expr_types so resolve_expr_type returns Struct("Qux").
        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_caller.body.stmt_0.arg_0".to_string(),
            Type::Struct("Qux".into()),
        );
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::Unit);
        expr_types.insert("#fn_caller.body.stmt_1".to_string(), Type::I64);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        assert!(
            errors.iter().any(|e| e.code == E0504),
            "expected E0504 when type doesn't satisfy bound, got: {errors:?}"
        );
    }

    #[test]
    fn e0504_bound_satisfied_no_error() {
        // Same setup but Qux DOES implement Display.
        use crate::types::Type;

        let mut sigs = HashMap::new();
        sigs.insert(
            "show".to_string(),
            FnSig {
                params: vec![Type::TypeParam("T".into())],
                ret: Type::Unit,
            },
        );
        let mut ctx = mk_ctx(sigs);
        ctx.fn_bounds
            .insert("show".into(), vec![("T".into(), vec!["Display".into()])]);
        // Register Qux as implementing Display.
        ctx.impl_table
            .entry("Qux".into())
            .or_default()
            .insert("Display".into());

        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            None,
            block(vec![
                Expr::Call {
                    callee: Box::new(ident("show")),
                    args: vec![ident("qux_val")],
                    tier: None,
                },
                lit_int(0),
            ]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_caller.body.stmt_0.arg_0".to_string(),
            Type::Struct("Qux".into()),
        );
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::Unit);
        expr_types.insert("#fn_caller.body.stmt_1".to_string(), Type::I64);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let e504: Vec<_> = errors.iter().filter(|e| e.code == E0504).collect();
        assert!(
            e504.is_empty(),
            "Qux implements Display, should not produce E0504: {e504:?}"
        );
    }

    #[test]
    fn e0501_unknown_trait() {
        // impl of a trait that doesn't exist in the program.
        let program = make_program(vec![make_impl_block(
            "NonExistent",
            AxonType::Named("Foo".into()),
            vec![make_fndef("hello", vec![], None)],
        )]);
        let mut ctx = mk_ctx(HashMap::new());
        let errors = run_with_types(&mut ctx, &program, HashMap::new());
        assert!(
            errors.iter().any(|e| e.code == E0501),
            "expected E0501 for unknown trait, got: {errors:?}"
        );
    }

    #[test]
    fn e0502_missing_method() {
        // impl block omits `farewell` which the trait requires.
        let trait_def = make_trait_def(
            "Greet",
            vec![
                make_trait_method(
                    "hello",
                    vec![param("name", AxonType::Named("str".into()))],
                    Some(AxonType::Named("str".into())),
                ),
                make_trait_method("farewell", vec![], Some(AxonType::Named("str".into()))),
            ],
        );
        let impl_block = make_impl_block(
            "Greet",
            AxonType::Named("Bar".into()),
            vec![make_fndef(
                "hello",
                vec![param("name", AxonType::Named("str".into()))],
                Some(AxonType::Named("str".into())),
            )],
        );
        let program = make_program(vec![trait_def, impl_block]);
        let mut ctx = mk_ctx(HashMap::new());
        let errors = run_with_types(&mut ctx, &program, HashMap::new());
        assert!(
            errors
                .iter()
                .any(|e| e.code == E0502 && e.message.contains("farewell")),
            "expected E0502 for missing 'farewell', got: {errors:?}"
        );
    }

    #[test]
    fn e0503_param_count_mismatch() {
        // impl method has 0 params; trait declares 1 param.
        let trait_def = make_trait_def(
            "Greet",
            vec![make_trait_method(
                "hello",
                vec![param("name", AxonType::Named("str".into()))],
                Some(AxonType::Named("str".into())),
            )],
        );
        let impl_block = make_impl_block(
            "Greet",
            AxonType::Named("Baz".into()),
            vec![make_fndef(
                "hello",
                vec![],
                Some(AxonType::Named("str".into())),
            )],
        );
        let program = make_program(vec![trait_def, impl_block]);
        let mut ctx = mk_ctx(HashMap::new());
        let errors = run_with_types(&mut ctx, &program, HashMap::new());
        assert!(
            errors.iter().any(|e| e.code == E0503),
            "expected E0503 for param count mismatch, got: {errors:?}"
        );
    }

    #[test]
    fn valid_impl_produces_no_trait_errors() {
        // A complete, correct impl produces no E0501/E0502/E0503.
        let trait_def = make_trait_def(
            "Greet",
            vec![make_trait_method(
                "hello",
                vec![param("name", AxonType::Named("str".into()))],
                Some(AxonType::Named("str".into())),
            )],
        );
        let impl_block = make_impl_block(
            "Greet",
            AxonType::Named("Qux".into()),
            vec![make_fndef(
                "hello",
                vec![param("name", AxonType::Named("str".into()))],
                Some(AxonType::Named("str".into())),
            )],
        );
        let program = make_program(vec![trait_def, impl_block]);
        let mut ctx = mk_ctx(HashMap::new());
        let errors = run_with_types(&mut ctx, &program, HashMap::new());
        let trait_errors: Vec<_> = errors
            .iter()
            .filter(|e| e.code == E0501 || e.code == E0502 || e.code == E0503)
            .collect();
        assert!(
            trait_errors.is_empty(),
            "valid impl should not produce trait errors, got: {trait_errors:?}"
        );
    }

    // ── Diagnostic-quality tests (improved messages) ─────────────────────────
    //
    // These tests pin the substrings of the rewritten user-facing messages so
    // future refactors don't silently regress diagnostic clarity.

    /// Helper: build a `Stmt` with a non-dummy span so the checker can attach
    /// source location info to errors raised inside it.
    fn stmt_with_span(expr: Expr, span: crate::span::Span) -> Stmt {
        Stmt { expr, span }
    }

    #[test]
    fn e0305_message_names_function_and_signature() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "two_arg".to_string(),
            FnSig {
                params: vec![Type::I32, Type::Bool],
                ret: Type::I32,
            },
        );
        let mut ctx = mk_ctx(sigs);

        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::Call {
                callee: Box::new(ident("two_arg")),
                args: vec![lit_int(1)],
                tier: None,
            }]),
        )]);

        let errors = run(&mut ctx, &program);
        let e0305 = errors
            .iter()
            .find(|e| e.code == E0305)
            .expect("expected E0305");
        // New message: "function `two_arg` takes 2 arguments but 1 was supplied"
        assert!(
            e0305.message.contains("`two_arg`"),
            "E0305 message should name the function: {}",
            e0305.message
        );
        assert!(
            e0305.message.contains("2 arguments"),
            "E0305 message should state expected arity: {}",
            e0305.message
        );
        assert!(
            e0305.message.contains("1 was supplied"),
            "E0305 message should state observed arity: {}",
            e0305.message
        );
        // Fix should spell out the signature.
        let fix = e0305.fix.as_deref().unwrap_or("");
        assert!(
            fix.contains("two_arg") && fix.contains("i32") && fix.contains("bool"),
            "E0305 fix should render the expected signature: {fix}"
        );
    }

    #[test]
    fn e0306_message_names_arg_index_and_types() {
        let mut sigs = HashMap::new();
        sigs.insert(
            "wants_bool".to_string(),
            FnSig {
                params: vec![Type::Bool],
                ret: Type::Unit,
            },
        );
        let mut ctx = mk_ctx(sigs);

        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("()".into())),
            block(vec![
                Expr::Call {
                    callee: Box::new(ident("wants_bool")),
                    args: vec![lit_int(42)],
                    tier: None,
                },
                Expr::Literal(Literal::Bool(true)),
            ]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::Unit);
        expr_types.insert("#fn_caller.body.stmt_1".to_string(), Type::Unit);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let e0306 = errors
            .iter()
            .find(|e| e.code == E0306)
            .expect("expected E0306");
        assert!(
            e0306.message.contains("argument 0"),
            "E0306 message should pinpoint argument index: {}",
            e0306.message
        );
        assert!(
            e0306.message.contains("`wants_bool`"),
            "E0306 message should name the function: {}",
            e0306.message
        );
        // Expected/found ride the structured fields, not the message text —
        // the driver re-appends them, so embedding them too would double-print
        // (cf. E0307). Assert the fields carry the pair.
        assert_eq!(
            e0306.expected.as_deref(),
            Option::Some("bool"),
            "E0306 should carry expected in its structured field"
        );
        assert_eq!(
            e0306.found.as_deref(),
            Option::Some("i64"),
            "E0306 should carry found in its structured field"
        );
        assert!(
            !e0306.message.contains("expected `bool`"),
            "E0306 message must NOT embed expected/found (driver appends it): {}",
            e0306.message
        );
    }

    #[test]
    fn e0307_return_mismatch_suggests_ok_wrap() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f() -> Result<i32, str> { 42 } — should suggest `Ok(...)`.
        let program = make_program(vec![simple_fn(
            "f",
            vec![],
            Option::Some(AxonType::Result {
                ok: Box::new(AxonType::Named("i32".into())),
                err: Box::new(AxonType::Named("str".into())),
            }),
            block(vec![lit_int(0)]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_f.body.stmt_0".to_string(), Type::I32);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let e0307 = errors
            .iter()
            .find(|e| e.code == E0307)
            .expect("expected E0307");
        assert!(
            e0307.message.contains("return type mismatch"),
            "E0307 should phrase the message clearly: {}",
            e0307.message
        );
        let fix = e0307.fix.as_deref().unwrap_or("");
        assert!(
            fix.contains("Ok("),
            "E0307 fix should suggest `Ok(...)` wrapping: {fix}"
        );
    }

    #[test]
    fn e0303_message_mentions_result_and_actual_return_type() {
        let mut ctx = mk_ctx(HashMap::new());

        // fn f() -> i32 { x? }
        let program = make_program(vec![simple_fn(
            "f",
            vec![],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::Question(Box::new(ident("x")))]),
        )]);

        let errors = run(&mut ctx, &program);
        let e0303 = errors
            .iter()
            .find(|e| e.code == E0303)
            .expect("expected E0303");
        assert!(
            e0303.message.contains("`?`"),
            "E0303 should mention the `?` operator: {}",
            e0303.message
        );
        assert!(
            e0303.message.contains("Result"),
            "E0303 should mention Result: {}",
            e0303.message
        );
        let fix = e0303.fix.as_deref().unwrap_or("");
        assert!(
            fix.contains("Result") || fix.contains("match"),
            "E0303 fix should guide the user: {fix}"
        );
    }

    #[test]
    fn e0301_message_names_inner_type() {
        // R01 via BinOp: Option<i32> + i32 — checker emits E0301 with the
        // wrapped type spelt out.
        let mut ctx = mk_ctx(HashMap::new());

        let program = make_program(vec![simple_fn(
            "f",
            vec![param(
                "x",
                AxonType::Option(Box::new(AxonType::Named("i32".into()))),
            )],
            Option::Some(AxonType::Named("i32".into())),
            block(vec![Expr::BinOp {
                op: BinOp::Add,
                left: Box::new(ident("x")),
                right: Box::new(lit_int(1)),
            }]),
        )]);

        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_f.body.stmt_0.left".to_string(),
            Type::Option(Box::new(Type::I32)),
        );
        expr_types.insert("#fn_f.body.stmt_0".to_string(), Type::I32);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let e0301 = errors
            .iter()
            .find(|e| e.code == E0301)
            .expect("expected E0301");
        assert!(
            e0301.message.contains("Option<i32>"),
            "E0301 should spell out Option<inner>: {}",
            e0301.message
        );
        let fix = e0301.fix.as_deref().unwrap_or("");
        assert!(
            fix.contains("unwrap_or") || fix.contains("match"),
            "E0301 fix should suggest unwrap or match: {fix}"
        );
    }

    /// AX-41: `enumify` listed containers by hand and skipped `Tuple` (and
    /// `Fn`), so a declared `-> (A, i64)` kept `Struct("A")` while the body's
    /// inferred type had `Enum("A")`. Every depth must be rewritten.
    #[test]
    fn enumify_reaches_enums_at_every_nesting_depth() {
        let enums = vec!["A".to_string()];
        let s = || Type::Struct("A".into());
        let e = || Type::Enum("A".into());
        let cases = [
            (
                Type::Tuple(vec![s(), Type::I64]),
                Type::Tuple(vec![e(), Type::I64]),
            ),
            (
                Type::Tuple(vec![s(), Type::Tuple(vec![s(), Type::I64])]),
                Type::Tuple(vec![e(), Type::Tuple(vec![e(), Type::I64])]),
            ),
            (
                Type::Option(Box::new(Type::Tuple(vec![s(), Type::I64]))),
                Type::Option(Box::new(Type::Tuple(vec![e(), Type::I64]))),
            ),
            (
                Type::Slice(Box::new(Type::Tuple(vec![s(), Type::I64]))),
                Type::Slice(Box::new(Type::Tuple(vec![e(), Type::I64]))),
            ),
            (
                Type::Fn(vec![s()], Box::new(Type::Tuple(vec![s()]))),
                Type::Fn(vec![e()], Box::new(Type::Tuple(vec![e()]))),
            ),
            (
                Type::Tuple(vec![Type::Struct("P".into()), Type::I64]),
                Type::Tuple(vec![Type::Struct("P".into()), Type::I64]),
            ),
        ];
        for (input, want) in cases {
            assert_eq!(enumify(input.clone(), &enums), want, "enumify({input:?})");
        }
    }

    /// AX-41: E0307 printed `expected (A, i64), found (A, i64)`. When the two
    /// types differ but print alike, the message must say where and how.
    #[test]
    fn e0307_names_the_difference_when_both_types_print_alike() {
        let mut ctx = mk_ctx(HashMap::new());
        // `A` is not declared, so the annotation stays `Struct("A")`; the body
        // is stamped `Enum("A")` — the exact pair the AX-41 repro produced.
        let program = make_program(vec![simple_fn(
            "f",
            vec![],
            Option::Some(AxonType::Tuple(vec![
                AxonType::Named("A".into()),
                AxonType::Named("i64".into()),
            ])),
            block(vec![lit_int(0)]),
        )]);
        let mut expr_types = HashMap::new();
        expr_types.insert(
            "#fn_f.body.stmt_0".to_string(),
            Type::Tuple(vec![Type::Enum("A".into()), Type::I64]),
        );
        let errors = run_with_types(&mut ctx, &program, expr_types);
        let e0307 = errors
            .iter()
            .find(|e| e.code == E0307)
            .expect("expected E0307");
        assert_eq!(
            e0307.message,
            "return type mismatch: the two types print alike, but at tuple element 0 \
             the declared type is struct `A` and the body's is enum `A`"
        );
    }

    #[test]
    fn hidden_type_difference_is_silent_when_the_printed_types_differ() {
        let a = Type::Tuple(vec![Type::Enum("A".into()), Type::I64]);
        let b = Type::Tuple(vec![Type::I64, Type::I64]);
        assert_eq!(hidden_type_difference(&a, &b), None);
        assert_eq!(hidden_type_difference(&a, &a), None);
        let nested_a = Type::Option(Box::new(Type::Tuple(vec![
            Type::I64,
            Type::Slice(Box::new(Type::TypeParam("T".into()))),
        ])));
        let nested_b = Type::Option(Box::new(Type::Tuple(vec![
            Type::I64,
            Type::Slice(Box::new(Type::Struct("T".into()))),
        ])));
        assert_eq!(
            hidden_type_difference(&nested_a, &nested_b).as_deref(),
            Some(
                "at the Option payload → tuple element 1 → the array element the declared \
                 type is type parameter `T` and the body's is struct `T`"
            )
        );
    }

    #[test]
    fn span_propagates_to_e0305_when_stmt_has_span() {
        // When the enclosing Stmt carries a non-dummy span, the checker should
        // attach it to the diagnostic so lib.rs can render `file:line:col`.
        let mut sigs = HashMap::new();
        sigs.insert(
            "two_arg".to_string(),
            FnSig {
                params: vec![Type::I32, Type::I32],
                ret: Type::I32,
            },
        );
        let mut ctx = mk_ctx(sigs);

        // Build a block where the call statement has a real span.
        let call_expr = Expr::Call {
            callee: Box::new(ident("two_arg")),
            args: vec![lit_int(1)],
            tier: None,
        };
        let body = Expr::Block(vec![stmt_with_span(
            call_expr,
            crate::span::Span::new(15, 28),
        )]);

        let program = make_program(vec![simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("i32".into())),
            body,
        )]);

        let errors = run(&mut ctx, &program);
        let e0305 = errors
            .iter()
            .find(|e| e.code == E0305)
            .expect("expected E0305");
        assert!(
            !e0305.span.is_dummy(),
            "E0305 should carry the statement's span (was dummy)"
        );
        assert_eq!(
            e0305.span.start, 15,
            "E0305 span should match the surrounding statement's start"
        );
    }

    // ── R06: enum variant struct literal passed to enum-typed param → no E0306 ─

    /// Passing `EnumName::Variant { field: val }` to a function that expects
    /// `EnumName` must NOT produce a spurious E0306.
    ///
    /// Root cause: `resolve_expr_type` for `Expr::StructLit` must return
    /// `Type::Enum(enum_name)` (not `Type::Unknown` or `Type::Struct(...)`)
    /// when the literal name contains "::" and the prefix is a known enum.
    #[test]
    fn r06_enum_variant_struct_lit_no_false_positive() {
        // Build a CheckCtx that knows about `eval(e: Expr) -> i64` and the
        // enum `Expr` with variant `Lit`.
        let mut sigs = HashMap::new();
        sigs.insert(
            "eval".to_string(),
            FnSig {
                params: vec![Type::Enum("Expr".into())],
                ret: Type::I64,
            },
        );
        // CheckCtx needs no struct_fields for this test (Expr is an enum).
        let mut ctx = mk_ctx(sigs); // mut needed by run_with_types

        // Program:
        //   enum Expr { Lit { value: i64 } }
        //   fn caller() -> i64 { eval(Expr::Lit { value: 42 }) }
        let enum_item = Item::EnumDef(EnumDef {
            name: "Expr".into(),
            generic_params: vec![],
            variants: vec![EnumVariant {
                name: "Lit".into(),
                fields: vec![crate::ast::TypeField {
                    name: "value".into(),
                    ty: AxonType::Named("i64".into()),
                }],
            }],
            span: crate::span::Span::dummy(),
        });
        let caller_fn = simple_fn(
            "caller",
            vec![],
            Option::Some(AxonType::Named("i64".into())),
            block(vec![
                // eval(Expr::Lit { value: 42 })
                Expr::Call {
                    callee: Box::new(ident("eval")),
                    args: vec![Expr::StructLit {
                        name: "Expr::Lit".into(),
                        fields: vec![("value".into(), lit_int(42))],
                    }],
                    tier: None,
                },
            ]),
        );
        let program = make_program(vec![enum_item, caller_fn]);

        // Stamp the call expression as i64 so R02/R07 don't interfere.
        let mut expr_types = HashMap::new();
        expr_types.insert("#fn_caller.body.stmt_0".to_string(), Type::I64);

        let errors = run_with_types(&mut ctx, &program, expr_types);
        let e0306_errors: Vec<_> = errors.iter().filter(|e| e.code == E0306).collect();
        assert!(
            e0306_errors.is_empty(),
            "enum variant struct literal passed to enum-typed param should not produce E0306, \
             got: {e0306_errors:?}"
        );
    }

    #[test]
    fn test_wave_r3b_rattle_surface_ghost_contracts_total_and_verified() {
        use crate::interp::run_program_capturing;
        use crate::lexer::Lexer;
        use crate::parser::Parser;

        let ok_src = r#"
type Even = {
    n: i64,
    ghost is_even: _.n % 2 == 0,
}

@[verified]
@[total]
fn double_it(x: i64) -> i64
    requires non_neg { x >= 0 }
    ensures doubled { result == old(x) * 2 }
{
    x + x
}

@[verified]
@[never_panics]
fn mk_even(k: i64) -> Even {
    Even { n: double_it(k) }
}

@[checked]
fn add_checked(a: i64, b: i64) -> i64 { a + b }

@[verified]
@[unconfined]
fn main() {
    let e = mk_even(7)
    println(to_str(add_checked(e.n, 1)))
}
"#;
        let parse_src = |src: &str| {
            let tokens: Vec<_> = Lexer::tokenize(src).unwrap().into_iter().map(|s| s.0).collect();
            Parser::new(tokens).parse_program().unwrap()
        };
        let prog = parse_src(ok_src);
        let td = prog.items.iter().find_map(|i| match i {
            Item::TypeDef(t) if t.name == "Even" => Some(t),
            _ => None,
        }).unwrap();
        assert_eq!(td.fields.len(), 1);
        assert!(td.refinement.is_some());

        let mut tc = CheckCtx::new("ok.ax", HashMap::new(), HashMap::new());
        let errs = tc.check_program(&prog, HashMap::new());
        let rattle_errs: Vec<_> = errs
            .iter()
            .filter(|e| matches!(e.code, "E1620" | "E1621" | "E1622"))
            .collect();
        assert!(rattle_errs.is_empty(), "unexpected rattle errors: {rattle_errs:?}");

        let (code, out) = run_program_capturing(&prog);
        assert_eq!(code, 0, "expected exit 0, out={out}");
        assert_eq!(out.trim(), "15");

        let bad_req = r#"
fn double_it(x: i64) -> i64
    requires non_neg { x >= 0 }
{ x + x }
fn main() { println(to_str(double_it(-3))) }
"#;
        let p_bad_req = parse_src(bad_req);
        let (rc_req, _) = run_program_capturing(&p_bad_req);
        assert_ne!(rc_req, 0, "failing requires must reject at runtime");

        let bad_ghost = r#"
type Even = { n: i64, ghost is_even: _.n % 2 == 0 }
fn main() {
    let e = Even { n: 3 }
    println(to_str(e.n))
}
"#;
        let p_bad_ghost = parse_src(bad_ghost);
        let (rc_gh, _) = run_program_capturing(&p_bad_ghost);
        assert_ne!(rc_gh, 0, "failing ghost invariant must reject at runtime");

        let bad_attrs = r#"
@[total]
fn bad_total(x: i64) -> i64 { println("no"); x }

@[never_panics]
fn bad_np(x: i64) -> i64 { panic("boom"); x }

@[verified]
fn bad_ver(x: i64) -> i64
    ensures vac { true }
{ println("leak"); x }
"#;
        let p_bad = parse_src(bad_attrs);
        let mut tc2 = CheckCtx::new("bad.ax", HashMap::new(), HashMap::new());
        let errs2 = tc2.check_program(&p_bad, HashMap::new());
        assert!(errs2.iter().any(|e| e.code == crate::error::E1620));
        assert!(errs2.iter().any(|e| e.code == crate::error::E1621));
        assert!(errs2.iter().filter(|e| e.code == crate::error::E1622).count() >= 2);
    }

    #[test]
    fn test_wave_a4_transitive_total_never_panics_verified_and_for_loop() {
        let src = r#"
fn do_io(n: i64) -> i64 {
    for i in 0..n {
        println(to_str(i))
    }
    n
}

fn do_boom(x: i64) -> i64 {
    let f = |v: i64| {
        if v < 0 { panic("neg") }
        v
    }
    f(x)
}

fn pure_helper(x: i64) -> i64 {
    let mut s = 0
    for i in 0..x {
        s = s + i
    }
    s
}

@[total]
fn bad_transitive_total(x: i64) -> i64 { do_io(x) }

@[never_panics]
fn bad_transitive_np(x: i64) -> i64 { do_boom(x) }

@[verified]
fn bad_transitive_ver(x: i64) -> i64 { do_io(x) }

@[verified]
@[total]
@[never_panics]
fn good_transitive(x: i64) -> i64 { pure_helper(x) }
"#;
        let tokens: Vec<_> = crate::lexer::Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|s| s.0)
            .collect();
        let prog = crate::parser::Parser::new(tokens).parse_program().unwrap();
        let mut tc = CheckCtx::new("transitive.ax", HashMap::new(), HashMap::new());
        let errs = tc.check_program(&prog, HashMap::new());
        assert!(
            errs.iter().any(|e| e.code == crate::error::E1620 && e.message.contains("bad_transitive_total")),
            "expected transitive E1620 on bad_transitive_total: {errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.code == crate::error::E1621 && e.message.contains("bad_transitive_np")),
            "expected transitive E1621 on bad_transitive_np: {errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.code == crate::error::E1622 && e.message.contains("bad_transitive_ver")),
            "expected transitive E1622 on bad_transitive_ver: {errs:?}"
        );
        assert!(
            !errs.iter().any(|e| matches!(e.code, "E1620" | "E1621" | "E1622") && e.message.contains("good_transitive")),
            "good_transitive must have zero E1620/E1621/E1622 errors: {errs:?}"
        );
    }
}
