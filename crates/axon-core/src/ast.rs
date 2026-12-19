use crate::span::Span;
#[cfg(feature = "serde-json")]
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct Program {
    pub items: Vec<Item>,
}

// ── Top-level items ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
// AST JSON enums are ADJACENTLY tagged, `{"kind": "<Variant>", "value": ...}`
// (unit variants carry no "value"). Internally tagged (`tag = "kind"` alone)
// was two defects in one (AX-10): serde serializes an internally-tagged newtype
// variant's payload through a `TaggedSerializer<S>` wrapper, so a variant
// holding the same enum (`Expr::Spawn(Box<Expr>)`) asks for
// `Expr::serialize::<TaggedSerializer<TaggedSerializer<S>>>` and so on without
// end - rustc's monomorphization collector never finished any build that
// instantiated `program_to_json` (`axon parse`); and a payload that is not a
// map (`Expr::Ident(String)`) cannot be internally tagged at all, so the
// JSON could not be produced for any program with an identifier in it.
#[cfg_attr(feature = "serde-json", serde(tag = "kind", content = "value"))]
// Boxing FnDef would change this enum's layout; the codegen path matches on it
// by value, so keep the variants inline and accept the size difference.
#[allow(clippy::large_enum_variant)]
pub enum Item {
    FnDef(FnDef),
    TypeDef(TypeDef),
    EnumDef(EnumDef),
    ModDecl(ModDecl),
    UseDecl(UseDecl),
    // Phase 3
    TraitDef(TraitDef),
    ImplBlock(ImplBlock),
    /// Module-level comptime constant: `let NAME = comptime { expr }`
    LetDef {
        name: String,
        value: Box<Expr>,
        span: Span,
    },
    /// Phase 5: a named refinement type `type Name = BaseType where <pred>`.
    /// The predicate's implicit binder `_` refers to the value of the base type.
    RefineDef(RefineDef),
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct RefineDef {
    pub name: String,
    /// The underlying (erased-at-runtime) base type.
    pub base: AxonType,
    /// The refinement predicate; `_` is the implicit binder for the value.
    pub predicate: Box<Expr>,
    pub attrs: Vec<Attr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct FnDef {
    pub public: bool,
    pub name: String,
    /// Phase 3: type parameter names for generic functions (e.g. `fn id<T>` → `["T"]`).
    pub generic_params: Vec<String>,
    /// Phase 4: trait bounds per type parameter.
    /// Each entry is `(param_name, bound_trait_names)`.
    /// Example: `fn show<T: Display + Clone>` → `[("T", ["Display", "Clone"])]`.
    pub generic_bounds: Vec<(String, Vec<String>)>,
    pub params: Vec<Param>,
    pub return_type: Option<AxonType>,
    pub body: Expr,
    pub attrs: Vec<Attr>,
    /// Phase 4 capability: parsed `@[contained(...)]` spec, if present.
    pub contained: Option<ContainedSpec>,
    /// ASI Layer-2: parsed `@[verify(expr)]` predicate, if present.
    pub verify: Option<VerifySpec>,
    /// Phase 6: declared effect row (`| {IO, Net}`). `None` means no clause was
    /// written, which is the empty/pure row `{}` (semantic rule E01). Parsed and
    /// preserved here; enforcement (E1300–E1308) lands in later Phase-6 slices.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub effect_row: Option<EffectRow>,
    /// Wave R3B (Rattle-inspired): named `requires` preconditions checked at call entry.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub requires: Vec<FnContract>,
    /// Wave R3B (Rattle-inspired): named `ensures` postconditions checked on return
    /// (with `result` bound and `old(param)` snapshots available as `__old_<param>`).
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub ensures: Vec<FnContract>,
    pub span: Span,
}

/// Wave R3B: a named `requires` or `ensures` contract clause attached to a function.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct FnContract {
    pub name: Option<String>,
    pub expr: Box<Expr>,
    pub span: Span,
}

/// Phase 6: a row-polymorphic effect set on a function signature — the concrete
/// effects it may perform plus an optional trailing row variable for
/// polymorphism (`| {IO, ...e}`). An absent clause is the empty row (pure).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct EffectRow {
    /// Concrete effect names in declaration order (e.g. `["IO", "Net"]`).
    pub effects: Vec<String>,
    /// Trailing row variable from `...e`, if the row is open (e.g. `Some("e")`).
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub row_var: Option<String>,
    pub span: Span,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct Param {
    pub name: String,
    pub ty: AxonType,
    pub span: Span,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct TypeDef {
    pub name: String,
    /// Phase 3: type parameters for generic structs.
    pub generic_params: Vec<String>,
    pub fields: Vec<TypeField>,
    /// Attributes on the type, e.g. `@[sensitive(pii)]` — the privacy/data-
    /// sovereignty tag the checker uses to forbid the type from flowing into an
    /// external AI call (PRD §4 "Sensitivity at the Type Level"). Empty for an
    /// ordinary type.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub attrs: Vec<Attr>,
    /// Phase 5: a whole-struct refinement predicate — `type Range = { lo, hi }
    /// where _.lo <= _.hi`. The implicit binder `_` is the struct instance and
    /// `_.field` projects a field. `None` for an ordinary struct.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub refinement: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct TypeField {
    pub name: String,
    pub ty: AxonType,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct EnumDef {
    pub name: String,
    /// Phase 3: type parameters for generic enums.
    pub generic_params: Vec<String>,
    pub variants: Vec<EnumVariant>,
    pub span: Span,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct EnumVariant {
    pub name: String,
    pub fields: Vec<TypeField>,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct ModDecl {
    pub name: String,
    /// CS3-7: the `mod` line, so a module-load error (E0901) can name it.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub span: Span,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct UseDecl {
    pub path: Vec<String>,
    pub items: Vec<String>,
    /// CS3-7: the `use` line, so a module-load error (E0901) can name it.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub span: Span,
}

// ── Phase 3: Traits and impl blocks ──────────────────────────────────────────

/// `trait Foo { fn method(self) -> str }`
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct TraitDef {
    pub name: String,
    pub generic_params: Vec<String>,
    pub methods: Vec<TraitMethod>,
    pub span: Span,
}

/// A method signature inside a trait definition (no body).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct TraitMethod {
    pub name: String,
    pub params: Vec<Param>,
    pub return_type: Option<AxonType>,
    pub span: Span,
}

/// `impl Displayable for Point { fn display(self) -> str { ... } }`
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct ImplBlock {
    /// The trait being implemented.
    pub trait_name: String,
    /// The concrete type the trait is implemented for.
    pub for_type: AxonType,
    pub methods: Vec<FnDef>,
    /// Phase 4: type parameters introduced by the impl block,
    /// e.g. `impl<T> Display for Box<T>` → `["T"]`.
    /// Empty for non-generic impls.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub generic_params: Vec<String>,
    /// Phase 4: trait bounds on the impl's type parameters,
    /// e.g. `impl<T: Clone> Display for Box<T>` → `[("T", ["Clone"])]`.
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub generic_bounds: Vec<(String, Vec<String>)>,
    pub span: Span,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct Attr {
    pub name: String,
    pub args: Vec<String>,
}

// ── Types ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-json", serde(tag = "kind", content = "value"))]
pub enum AxonType {
    Named(String),
    Result {
        ok: Box<AxonType>,
        err: Box<AxonType>,
    },
    Option(Box<AxonType>),
    Chan(Box<AxonType>),
    Slice(Box<AxonType>),
    Generic {
        base: String,
        args: Vec<AxonType>,
    },
    Fn {
        params: Vec<AxonType>,
        ret: Box<AxonType>,
    },
    Ref(Box<AxonType>),
    /// `&mut T` — a mutable borrow. Only legal as a top-level fn parameter
    /// type; the callee's writes reach the caller's binding (`&mut a`).
    RefMut(Box<AxonType>),
    /// Phase 3: trait object type — `dyn Displayable`
    DynTrait(String),
    /// Phase 3: bare type parameter name inside a generic definition — `T`, `A`, `B`
    TypeParam(String),
    /// Anonymous tuple type — `(T1, T2, T3)`.
    /// The unit type `()` is represented as `AxonType::Named("()")` to avoid
    /// ambiguity; `Tuple` always has at least two elements.
    Tuple(Vec<AxonType>),
    /// TypeScript-style union type — `A|B|C`.
    /// Always has at least two members; a single type is represented directly.
    Union(Vec<AxonType>),
    /// R17 HAL: raw pointer type `*T` — substrate-only; rejected in surface files (E1700).
    RawPtr(Box<AxonType>),
}

// ── Expressions ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-json", serde(tag = "kind", content = "value"))]
pub enum Expr {
    Block(Vec<Stmt>),
    /// `let name (: ty)? = value` — `ty` is an optional explicit type annotation.
    Let {
        name: String,
        ty: Option<AxonType>,
        value: Box<Expr>,
    },
    Own {
        name: String,
        ty: Option<AxonType>,
        value: Box<Expr>,
    },
    RefBind {
        name: String,
        ty: Option<AxonType>,
        value: Box<Expr>,
    },
    /// A call. `tier` is an optional per-call AI routing tier from a trailing
    /// `tier:` named arg (R3b) — `None` for every ordinary call; only `ai_*`
    /// builtins read it. Additive: the default keeps existing call sites valid.
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
        #[cfg_attr(feature = "serde-json", serde(default))]
        tier: Option<String>,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    BinOp {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    UnaryOp {
        op: UnaryOp,
        operand: Box<Expr>,
    },
    Question(Box<Expr>), // expr?
    Match {
        subject: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    If {
        cond: Box<Expr>,
        then: Box<Expr>,
        else_: Option<Box<Expr>>,
    },
    Spawn(Box<Expr>),
    Select(Vec<SelectArm>),
    Comptime(Box<Expr>),
    /// R17 Slice 1 — inline assembly: `asm("template" ::: "clobbers")`.
    /// Substrate/HAL-only; E0910 in the interpreter (no hardware target).
    /// `outputs` / `inputs` are constraint strings (AT&T syntax, e.g. `"=r"`);
    /// `clobbers` is a comma-separated list of register names + `"memory"`.
    InlineAsm {
        template: String,
        outputs: String,
        inputs: String,
        clobbers: String,
    },
    /// Phase 3: lambda params carry optional type annotations and a capture list.
    /// `captures` is filled in by the resolver; source syntax is unchanged: `|x, y| body`.
    Lambda {
        params: Vec<LambdaParam>,
        body: Box<Expr>,
        /// Resolved capture list (name + type). Empty until resolver populates it.
        captures: Vec<(String, Option<crate::types::Type>)>,
    },
    Return(Option<Box<Expr>>),
    FieldAccess {
        receiver: Box<Expr>,
        field: String,
    },
    Index {
        receiver: Box<Expr>,
        index: Box<Expr>,
    },
    /// Tuple literal: `(a, b, …)` (≥2 elements). A 1-elem paren is grouping and
    /// `()` is the unit literal — neither becomes a Tuple. Tuple elements are
    /// accessed with `t.0`, `t.1`, … (parsed as `FieldAccess` with a numeric
    /// field name; the interpreter reads it as a tuple index).
    Tuple(Vec<Expr>),
    Ident(String),
    Literal(Literal),
    /// String interpolation: `"hello {name}!"` lowered to a series of
    /// `axon_concat` calls.  Parts alternate between literal text and
    /// sub-expressions that evaluate to `str`.
    FmtStr {
        parts: Vec<FmtPart>,
    },
    Ok(Box<Expr>),
    Err(Box<Expr>),
    Some(Box<Expr>),
    None,
    Array(Vec<Expr>),
    StructLit {
        name: String,
        fields: Vec<(String, Expr)>,
    },
    While {
        cond: Box<Expr>,
        body: Vec<Stmt>,
    },
    /// `while let <pattern> = <expr> { body }` — loop until pattern fails to match.
    WhileLet {
        pattern: Pattern,
        expr: Box<Expr>,
        body: Vec<Stmt>,
    },
    Assign {
        name: String,
        value: Box<Expr>,
    },
    /// Phase 6: `with <handler> { body }` — run `body` under an effect handler.
    /// The handler is either a named reference or an inline `handler { … }`. In
    /// this surface slice the node is parsed and preserved but evaluates to its
    /// body unchanged (no effect discharge / `resume` yet — later slices).
    WithHandler {
        handler: Box<HandlerExpr>,
        body: Box<Expr>,
    },
    /// Place assignment: `<place> = <value>`, where `place` is an `Index` or
    /// `FieldAccess` (e.g. `xs[i] = v`, `s.field = v`). Bare `ident = v` uses
    /// `Assign` instead.
    AssignTo {
        place: Box<Expr>,
        value: Box<Expr>,
    },
    /// Exit the nearest enclosing `while` loop.
    Break,
    /// Jump to the condition-check of the nearest enclosing `while` loop.
    Continue,
    /// `for <var> in <start>..<end> { body }` — integer range loop.
    /// `inclusive` is true when the syntax is `start..=end` (closed range).
    For {
        var: String,
        start: Box<Expr>,
        end: Box<Expr>,
        /// `false` → `start..end` (exclusive), `true` → `start..=end` (inclusive).
        inclusive: bool,
        body: Vec<Stmt>,
    },
}

/// A parameter in a lambda expression — name plus optional type annotation.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct LambdaParam {
    pub name: String,
    pub ty: Option<AxonType>,
}

impl LambdaParam {
    pub fn untyped(name: impl Into<String>) -> Self {
        LambdaParam {
            name: name.into(),
            ty: None,
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct Stmt {
    pub expr: Expr,
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub span: Span,
}

impl Stmt {
    /// Construct a statement with no source-span information (for synthesised AST nodes).
    pub fn simple(expr: Expr) -> Self {
        Stmt {
            expr,
            span: Span::dummy(),
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct MatchArm {
    pub pattern: Pattern,
    pub guard: Option<Expr>,
    pub body: Expr,
}

/// LF-2: the name prefix of the catch-all arm `if let` desugars to:
/// `if let P = e { A } else B` is `match e { P => { A }, __iflet_N => B }`.
pub const IF_LET_CATCH_ALL: &str = "__iflet_";

/// The arms of a `match` that is an `if let` desugar: exactly two, the second
/// an unguarded `__iflet_N` binding (no user can write that name by accident;
/// a user's `match .. _ =>` stays a `match`).
pub fn is_if_let_desugar(arms: &[MatchArm]) -> bool {
    matches!(
        arms,
        [_, MatchArm { pattern: Pattern::Ident(n), guard: None, .. }]
            if n.starts_with(IF_LET_CATCH_ALL)
    )
}

/// Phase 6: the handler in a `with <handler> { … }` expression — either a named
/// reference (`with retry_on_net { … }`) or an inline structural handler
/// (`with handler { on Net(r) => … }`). This surface slice captures the syntax;
/// effect discharge and `resume` semantics arrive in later slices.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub enum HandlerExpr {
    /// `with <name> { … }` — a handler defined elsewhere, resolved by name.
    Named(String),
    /// `with handler { <arms> } { … }` — an inline structural handler.
    Inline {
        arms: Vec<HandlerArm>,
        /// The optional `return(v) => e` final-value rewrite.
        return_arm: Option<Box<HandlerArm>>,
    },
}

/// One arm of an inline handler: `on <Effect>(<binding>) => <body>`, or the
/// `return(<binding>) => <body>` final-value rewrite (where `effect` is empty).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct HandlerArm {
    /// The effect name this arm intercepts (e.g. `"Net"`). Empty for a
    /// `return(...)` arm.
    pub effect: String,
    /// The pattern bound to the intercepted operation's payload / final value.
    pub binding: Pattern,
    pub body: Expr,
}

impl HandlerExpr {
    /// Rebuild this handler with each arm body rewritten by `f`. A `Named`
    /// handler has no inline bodies and is returned unchanged. Used by AST
    /// transforms (monomorphization, renaming) so handler arm bodies are
    /// transformed consistently with the rest of the tree.
    pub fn map_arm_bodies(&self, mut f: impl FnMut(&Expr) -> Expr) -> HandlerExpr {
        match self {
            HandlerExpr::Named(n) => HandlerExpr::Named(n.clone()),
            HandlerExpr::Inline { arms, return_arm } => {
                let map_arm = |a: &HandlerArm, f: &mut dyn FnMut(&Expr) -> Expr| HandlerArm {
                    effect: a.effect.clone(),
                    binding: a.binding.clone(),
                    body: f(&a.body),
                };
                HandlerExpr::Inline {
                    arms: arms.iter().map(|a| map_arm(a, &mut f)).collect(),
                    return_arm: return_arm.as_ref().map(|a| Box::new(map_arm(a, &mut f))),
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct SelectArm {
    pub recv: Expr,
    pub body: Expr,
}

// ── Patterns ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-json", serde(tag = "kind", content = "value"))]
pub enum Pattern {
    Wildcard,
    Ident(String),
    Literal(Literal),
    Some(Box<Pattern>),
    None,
    Ok(Box<Pattern>),
    Err(Box<Pattern>),
    Struct {
        name: String,
        fields: Vec<(String, Pattern)>,
    },
    Tuple(Vec<Pattern>),
}

// ── Format-string parts ───────────────────────────────────────────────────────

/// A single segment in a format-string expression.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-json", serde(tag = "kind", content = "value"))]
pub enum FmtPart {
    /// A literal text fragment (no interpolation).
    Lit(String),
    /// An interpolated sub-expression that must evaluate to `str`.
    Expr(Box<Expr>),
}

// ── Literals ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-json", serde(tag = "kind", content = "value"))]
pub enum Literal {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    /// R21 — exact fixed-point decimal literal (`1.50d`). The i128 is the
    /// mantissa at the global `decimal::SCALE` (9 dp); it is fully exact and
    /// never round-trips through f64.
    Decimal(i128),
}

// ── Capability permissions (Phase 4: @[contained]) ────────────────────────────

/// A single `never:` clause item inside `@[contained(...)]`.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub enum NeverClause {
    /// `read("<path>")` inside `never:`
    Read(String),
    /// `write("<path>")` inside `never:`
    Write(String),
    /// `net("<host>")` inside `never:`
    Net(String),
    /// bare `exec` inside `never:`
    Exec,
    /// bare `spawn` inside `never:`
    Spawn,
}

/// The parsed content of `@[contained(...)]` on a function.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct ContainedSpec {
    /// Path prefixes allowed for `read_file` calls.
    pub fs_read: Vec<String>,
    /// Path prefixes allowed for `write_file` calls.
    pub fs_write: Vec<String>,
    /// Host globs allowed for network calls.
    pub net_allow: Vec<String>,
    /// Whether `exec` / subprocess calls are permitted.
    pub exec_allowed: bool,
    /// Hard-deny rules that override the allowlists above.
    pub never: Vec<NeverClause>,
    /// R13 native FFI: names of native modules this fn is granted to call
    /// (`@[contained(gfx: any)]` → `["gfx"]`). A `gfx::*` call without a
    /// matching grant here is E1004 (capability acquisition, fail-closed).
    #[cfg_attr(feature = "serde-json", serde(default))]
    pub native_grants: Vec<String>,
    pub span: Span,
}

/// ASI Layer-2: the parsed content of `@[verify(expr)]` on a function.
///
/// v1 supports the form `@[verify(confidence OP literal_f64)]` where `confidence`
/// is a magic identifier referring to the minimum confidence reachable at any
/// return site of the annotated function's body.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub struct VerifySpec {
    /// The parsed predicate expression (e.g. `confidence >= 0.8`).
    pub predicate: Box<Expr>,
    /// Source location of the `@[verify(...)]` annotation, used to point E1101.
    pub span: Span,
}

// ── Operators ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    NotEq,
    Lt,
    Gt,
    LtEq,
    GtEq,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde-json", derive(Serialize, Deserialize))]
pub enum UnaryOp {
    Neg,
    Not,
    Ref,
    /// `&mut place` — only legal as a call argument for a `&mut` parameter.
    RefMut,
    BitNot,
}

// ── The one expression walker ────────────────────────────────────────────────

/// Visit `e` and EVERY sub-expression, calling `f` on each.
///
/// AUDIT T46/T48. Before this existed, each scan in this file rolled its own
/// ~70-line recursion (`expr_calls`), and that recursion ended in a `_ => false`
/// catch-all — so `Select`, `WithHandler` and `InlineAsm` bodies were silently
/// never walked. A check is only as good as the walk beneath it, and this file
/// is where the sound-by-refusal E0910 scans live: a missed arm there is a
/// program compiled instead of refused.
///
/// The match below is **exhaustive on purpose** — there is no `_` arm. Adding a
/// variant to `Expr` is therefore a compile error here, which is the only
/// mechanism that reliably keeps a walker complete. Leaf variants are listed
/// explicitly rather than swept up, so "has no children" is a decision on the
/// record instead of an omission.
/// (The callback is a `dyn` trait object, not a generic: the walker recurses
/// through nested closures, and a generic callback would re-wrap its own type at
/// every level — an infinite monomorphization that segfaults rustc rather than
/// producing a diagnostic. Learned the hard way.)
///
/// Iterative, on a heap stack, in the same pre-order a recursion would give:
/// a left-associative chain (`a + b + c …`, built by the parser in a loop)
/// can be thousands of nodes deep, and the walk runs wherever its caller
/// does, including at the bottom of a deep interpreter recursion on wasm32,
/// where a native-stack recursion per node would trap (AX-56). A node with
/// no sub-expressions never allocates.
pub fn walk_expr<'a>(root: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    let mut stack: Vec<&'a Expr> = Vec::new();
    let mut kids: Vec<&'a Expr> = Vec::new();
    let mut next = Some(root);
    while let Some(e) = next {
        f(e);
        children(e, &mut kids);
        // Visit the first child next and the rest after its subtree.
        stack.extend(kids.drain(..).rev());
        next = stack.pop();
    }
}

/// Whether `root`'s height (nodes on its longest root-to-leaf path) exceeds
/// `limit`. Iterative like [`walk_expr`]: the parser's AX-60 bound on wasm32
/// checks each root with it.
pub fn expr_height_exceeds(root: &Expr, limit: usize) -> bool {
    expr_height(root, limit) > limit
}

/// `root`'s height, or `cap + 1` once it is known to exceed `cap` (the walk
/// stops there). Iterative like [`walk_expr`].
pub fn expr_height(root: &Expr, cap: usize) -> usize {
    let mut stack: Vec<(&Expr, usize)> = Vec::new();
    let mut kids: Vec<&Expr> = Vec::new();
    let mut next = Some((root, 1));
    let mut height = 0;
    while let Some((e, d)) = next {
        if d > cap {
            return d;
        }
        height = height.max(d);
        children(e, &mut kids);
        stack.extend(kids.drain(..).map(|k| (k, d + 1)));
        next = stack.pop();
    }
    height
}

/// `e`'s direct sub-expressions, in [`walk_expr`]'s visit order.
pub(crate) fn children<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    let ss = |ss: &'a [Stmt]| ss.iter().map(|s| &s.expr);
    match e {
        Expr::BinOp { left, right, .. } => out.extend([&**left, &**right]),
        Expr::UnaryOp { operand, .. } => out.push(operand),
        Expr::Let { value, .. } | Expr::Own { value, .. } | Expr::RefBind { value, .. } => {
            out.push(value)
        }
        Expr::Call { callee, args, .. } => {
            out.push(callee);
            out.extend(args);
        }
        Expr::MethodCall { receiver, args, .. } => {
            out.push(receiver);
            out.extend(args);
        }
        Expr::Question(b) | Expr::Spawn(b) | Expr::Comptime(b) | Expr::Lambda { body: b, .. } => {
            out.push(b)
        }
        Expr::Return(inner) => out.extend(inner.as_deref()),
        Expr::FieldAccess { receiver, .. } => out.push(receiver),
        Expr::Index { receiver, index } => out.extend([&**receiver, &**index]),
        Expr::If { cond, then, else_ } => {
            out.extend([&**cond, &**then]);
            out.extend(else_.as_deref());
        }
        Expr::Match { subject, arms } => {
            out.push(subject);
            for a in arms {
                // The GUARD is a sub-expression too. It was skipped, so every
                // walker (the PCI sealing check among them) missed code in
                // `x if …` (PCI candidate-3 review, executed).
                out.extend(a.guard.as_ref());
                out.push(&a.body);
            }
        }
        Expr::Tuple(xs) | Expr::Array(xs) => out.extend(xs),
        Expr::Block(stmts) => out.extend(ss(stmts)),
        Expr::While { cond, body } => {
            out.push(cond);
            out.extend(ss(body));
        }
        Expr::WhileLet { expr, body, .. } => {
            out.push(expr);
            out.extend(ss(body));
        }
        Expr::For {
            start, end, body, ..
        } => {
            out.extend([&**start, &**end]);
            out.extend(ss(body));
        }
        Expr::Ok(b) | Expr::Err(b) | Expr::Some(b) => out.push(b),
        Expr::StructLit { fields, .. } => out.extend(fields.iter().map(|(_, v)| v)),
        Expr::Assign { value, .. } => out.push(value),
        Expr::AssignTo { place, value } => out.extend([&**place, &**value]),
        Expr::FmtStr { parts } => out.extend(parts.iter().filter_map(|p| match p {
            FmtPart::Expr(inner) => Some(&**inner),
            _ => None,
        })),
        // ── Arms the old `_ => false` catch-all silently dropped (T46) ───────
        Expr::Select(arms) => {
            for a in arms {
                out.extend([&a.recv, &a.body]);
            }
        }
        Expr::WithHandler { handler, body } => {
            if let HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                out.extend(arms.iter().map(|a| &a.body));
                out.extend(return_arm.iter().map(|ra| &ra.body));
            }
            out.push(body);
        }
        // Leaves — no sub-expressions. Listed rather than swept into a `_` arm
        // so the exhaustiveness check above keeps doing its job.
        Expr::Ident(_)
        | Expr::Literal(_)
        | Expr::None
        | Expr::Break
        | Expr::Continue
        | Expr::InlineAsm { .. } => {}
    }
}

/// Drops `e`'s sub-expressions without recursing once per level of them,
/// leaving `e` a node of height 1 of the same kind: each node's direct
/// sub-expressions are moved onto a work list (a leaf left in their place)
/// before the node itself is dropped. `Expr`'s drop glue recurses per level,
/// and the parser on wasm32 drops each AST it refuses for height (AX-60).
pub fn clear_children(e: &mut Expr) {
    let mut work = Vec::new();
    take_children(e, &mut work);
    while let Some(mut k) = work.pop() {
        take_children(&mut k, &mut work);
    }
}

/// Moves `e`'s direct sub-expressions (those [`children`] lists) onto `out`.
fn take_children(e: &mut Expr, out: &mut Vec<Expr>) {
    fn take(x: &mut Expr, out: &mut Vec<Expr>) {
        out.push(std::mem::replace(x, Expr::None));
    }
    fn take_stmts(ss: &mut Vec<Stmt>, out: &mut Vec<Expr>) {
        out.extend(std::mem::take(ss).into_iter().map(|s| s.expr));
    }
    match e {
        Expr::BinOp { left, right, .. } => {
            take(left, out);
            take(right, out);
        }
        Expr::UnaryOp { operand: b, .. }
        | Expr::Let { value: b, .. }
        | Expr::Own { value: b, .. }
        | Expr::RefBind { value: b, .. }
        | Expr::Question(b)
        | Expr::Spawn(b)
        | Expr::Comptime(b)
        | Expr::Lambda { body: b, .. }
        | Expr::FieldAccess { receiver: b, .. }
        | Expr::Ok(b)
        | Expr::Err(b)
        | Expr::Some(b)
        | Expr::Assign { value: b, .. } => take(b, out),
        Expr::Call {
            callee: b, args, ..
        }
        | Expr::MethodCall {
            receiver: b, args, ..
        } => {
            take(b, out);
            out.append(args);
        }
        Expr::Return(inner) => out.extend(inner.take().map(|b| *b)),
        Expr::Index {
            receiver: a,
            index: b,
        }
        | Expr::AssignTo { place: a, value: b } => {
            take(a, out);
            take(b, out);
        }
        Expr::If { cond, then, else_ } => {
            take(cond, out);
            take(then, out);
            out.extend(else_.take().map(|b| *b));
        }
        Expr::Match { subject, arms } => {
            take(subject, out);
            for a in arms {
                out.extend(a.guard.take());
                take(&mut a.body, out);
            }
        }
        Expr::Tuple(xs) | Expr::Array(xs) => out.append(xs),
        Expr::Block(body) => take_stmts(body, out),
        Expr::While { cond: b, body } | Expr::WhileLet { expr: b, body, .. } => {
            take(b, out);
            take_stmts(body, out);
        }
        Expr::For {
            start, end, body, ..
        } => {
            take(start, out);
            take(end, out);
            take_stmts(body, out);
        }
        Expr::StructLit { fields, .. } => {
            out.extend(std::mem::take(fields).into_iter().map(|(_, v)| v))
        }
        Expr::FmtStr { parts } => {
            for p in parts {
                if let FmtPart::Expr(inner) = p {
                    take(inner, out);
                }
            }
        }
        Expr::Select(arms) => {
            for a in arms {
                take(&mut a.recv, out);
                take(&mut a.body, out);
            }
        }
        Expr::WithHandler { handler, body } => {
            if let HandlerExpr::Inline { arms, return_arm } = handler.as_mut() {
                for a in arms.iter_mut().chain(return_arm.as_deref_mut()) {
                    take(&mut a.body, out);
                }
            }
            take(body, out);
        }
        Expr::Ident(_)
        | Expr::Literal(_)
        | Expr::None
        | Expr::Break
        | Expr::Continue
        | Expr::InlineAsm { .. } => {}
    }
}

/// Every type or trait NAME a type mentions (`Named`, a generic's base,
/// `dyn Trait`, a type parameter), outermost first.
///
/// Iterative on a heap stack, like [`walk_expr`] and for the same reason
/// (AX-56): the walk must not spend native stack per nesting level. The visit
/// order is the pre-order a recursion would give.
pub fn walk_type_names<'a>(root: &'a AxonType, f: &mut dyn FnMut(&'a str)) {
    let mut stack: Vec<&'a AxonType> = vec![root];
    while let Some(t) = stack.pop() {
        match t {
            AxonType::Named(n) | AxonType::DynTrait(n) | AxonType::TypeParam(n) => f(n),
            AxonType::Generic { base, args } => {
                f(base);
                stack.extend(args.iter().rev());
            }
            AxonType::Result { ok, err } => stack.extend([&**err, &**ok]),
            AxonType::Option(x)
            | AxonType::Chan(x)
            | AxonType::Slice(x)
            | AxonType::Ref(x)
            | AxonType::RefMut(x)
            | AxonType::RawPtr(x) => stack.push(x),
            AxonType::Fn { params, ret } => {
                stack.push(ret);
                stack.extend(params.iter().rev());
            }
            AxonType::Tuple(xs) | AxonType::Union(xs) => stack.extend(xs.iter().rev()),
        }
    }
}
/// Every identifier in `e` used in VALUE position — i.e. every `Expr::Ident`
/// except the plain-ident callee of a `Call` (`f` in `f(x)`). AX-25: a top-level
/// fn named in value position is a first-class closure that may be called through
/// that value anywhere, so call-graph scans (purity, totality, allocation) treat
/// such a reference as a call. Names are returned as written; the caller decides
/// which of them are fns (a local can share a fn's name — over-approximating).
pub fn value_position_idents(e: &Expr) -> Vec<String> {
    // Two passes over the one exhaustive walker: first the addresses of every
    // plain-ident CALLEE, then every `Ident` that is not one of them.
    let mut callees: std::collections::HashSet<*const Expr> = std::collections::HashSet::new();
    walk_expr(e, &mut |x| {
        if let Expr::Call { callee, .. } = x {
            if matches!(callee.as_ref(), Expr::Ident(_)) {
                callees.insert(callee.as_ref() as *const Expr);
            }
        }
    });
    let mut out = Vec::new();
    walk_expr(e, &mut |x| {
        if let Expr::Ident(n) = x {
            if !callees.contains(&(x as *const Expr)) {
                out.push(n.clone());
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(n: &str) -> AxonType {
        AxonType::Named(n.to_string())
    }

    #[test]
    fn walk_type_names_visits_outermost_first_in_source_order() {
        let t = AxonType::Fn {
            params: vec![
                AxonType::Generic {
                    base: "Vec".to_string(),
                    args: vec![named("A")],
                },
                AxonType::Result {
                    ok: Box::new(AxonType::TypeParam("T".to_string())),
                    err: Box::new(AxonType::DynTrait("E".to_string())),
                },
            ],
            ret: Box::new(AxonType::Option(Box::new(AxonType::Tuple(vec![
                named("B"),
                AxonType::Union(vec![named("C"), named("D")]),
            ])))),
        };
        let mut seen = Vec::new();
        walk_type_names(&t, &mut |n| seen.push(n));
        assert_eq!(seen, ["Vec", "A", "T", "E", "B", "C", "D"]);
    }

    /// AX-56: the walk spends no native stack per nesting level, so a type far
    /// deeper than any small stack can hold is walked on one.
    #[test]
    fn walk_type_names_walks_a_deep_type_on_a_small_stack_ax56() {
        const DEPTH: usize = 100_000;
        let mut t = named("Leaf");
        for i in 0..DEPTH {
            t = if i % 2 == 0 {
                AxonType::Option(Box::new(t))
            } else {
                AxonType::Ref(Box::new(t))
            };
        }
        let t = std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(move || {
                let mut seen = Vec::new();
                walk_type_names(&t, &mut |n| seen.push(n.to_string()));
                assert_eq!(seen, ["Leaf"]);
                t
            })
            .expect("spawn")
            .join()
            .expect("the walk must not overflow a 64 KiB stack");
        // Tear the chain down level by level: the derived drop recurses.
        let mut cur = t;
        while let AxonType::Option(inner) | AxonType::Ref(inner) = cur {
            cur = *inner;
        }
    }
}
