//! ASI Layer-2: `@[verify(expr)]` predicate checker.
//!
//! For each `FnDef` that has a `VerifySpec`, this pass:
//!   1. Computes the **minimum reachable confidence** at any return site of the
//!      function body via a simple lattice analysis over `Uncertain<T>` value
//!      sources (`uncertain_new`, `uncertain_deterministic`, calls to other
//!      verify-annotated functions, BinOps, branches).
//!   2. Evaluates the verify predicate against that minimum.
//!   3. Emits `E1101` if the predicate cannot hold for the computed minimum.
//!
//! v1 scope is intentionally narrow: only the form
//!
//! ```axon
//! @[verify(confidence OP literal_f64)]
//! fn foo(...) -> Uncertain<T> { ... }
//! ```
//!
//! where `OP` is one of `>=`, `>`, `<=`, `<`, `==`, `!=`, and `confidence` is
//! the magic identifier referring to the per-return-site minimum.
//!
//! Other predicate shapes are accepted by the parser but evaluated trivially
//! (treated as a no-op) and emit no diagnostic — they are *out of scope* for
//! v1 but reserved for future extension (refinement types, comptime).
//!
//! ## Error codes
//! E1101 — verify bound not satisfied
//!
//! ## Conservative analysis
//! The lattice is intentionally simple. Unknown sources resolve to confidence
//! `0.0` (the bottom element), making the analysis sound but conservative. If
//! Track A's `Uncertain<T>` arithmetic propagation has not yet landed, this
//! pass may compute a lower bound than the runtime would actually see — which
//! is acceptable for v1.

use std::collections::HashMap;

use crate::ast::{BinOp, Expr, FnDef, Item, Literal, Program, Stmt, VerifySpec};
use crate::span::Span;

// ── Error codes ───────────────────────────────────────────────────────────────

pub const E1101: &str = "E1101";

// ── Phase 5 §4: statically-discharged obligations ────────────────────────────

/// The set of runtime obligations an SMT prover has discharged for ALL inputs,
/// so both execution engines may safely ELIDE their runtime check.
///
/// Soundness rule (why only these two obligation kinds qualify): a runtime check
/// may be skipped only if it has been proven it could never fire. The SMT
/// backend's two `∀ inputs. P` provers — `prove_verify_bounds` (a scalar
/// `@[verify(value OP K)]` postcondition) and `prove_refinement_returns`
/// (a `-> T where P` postcondition) — establish exactly that: the predicate
/// holds at *every* return for *every* input, so the guarded panic is dead code.
/// Eliding it is therefore observably a no-op and the two-engine invariant (I-2)
/// is preserved *by construction* (the interpreter and native binary still
/// agree, they just both stop emitting a check that can't trigger).
///
/// PRECONDITIONS, let-bindings, and struct-field obligations are deliberately
/// NOT represented here: their safety depends on the *caller* / binding site,
/// not on a callee-side ∀-inputs proof, so they remain runtime-enforced. The
/// arg-forwarding prover discharges a *call-site* subtyping obligation (E1209,
/// already a static diagnostic), not a runtime entry check, so it likewise has
/// no entry here.
///
/// Default is empty — when the `smt` feature is off (or no obligation proved),
/// every runtime check is emitted exactly as before, so the default build is
/// byte-identical to pre-discharge behaviour.
#[derive(Debug, Clone, Default)]
pub struct Discharged {
    /// Function names whose scalar `@[verify]` postcondition is proven ∀-inputs.
    pub verify_fns: std::collections::HashSet<String>,
    /// Function names whose refinement-RETURN postcondition is proven ∀-inputs.
    pub refine_return_fns: std::collections::HashSet<String>,
    /// Wave B2 (Option B): Function names whose `ensures` postconditions are
    /// statically discharged ∀-inputs (enabling zero-overhead runtime erasure).
    pub ensures_fns: std::collections::HashSet<String>,
    /// R20: the kernel capability-mint obligation (O1 attenuation + O2 budget
    /// carve) is SMT-proven ∀-inputs. A TCB-level lemma about the fixed
    /// `PrincipalRegistry::mint` primitive — not a per-user-fn obligation — so
    /// it is tracked separately from the two sets above.
    pub mint_obligations_proven: bool,
}

impl Discharged {
    /// True iff `fn_name`'s scalar `@[verify]` postcondition was statically proven.
    pub fn verify_proven(&self, fn_name: &str) -> bool {
        self.verify_fns.contains(fn_name)
    }
    /// True iff `fn_name`'s refinement-return postcondition was statically proven.
    pub fn refine_return_proven(&self, fn_name: &str) -> bool {
        self.refine_return_fns.contains(fn_name)
    }
    /// True iff all `ensures` clauses of `fn_name` were statically discharged (Wave B2).
    pub fn ensures_proven(&self, fn_name: &str) -> bool {
        self.ensures_fns.contains(fn_name)
    }
    /// True iff the kernel mint obligation (R20 O1∧O2) was SMT-proven this build.
    pub fn mint_proven(&self) -> bool {
        self.mint_obligations_proven
    }
    /// Count of discharged PER-PROGRAM obligations (for the user-facing summary
    /// line). Excludes the global kernel mint lemma — that is a TCB-level
    /// invariant, not a per-program obligation, surfaced via `mint_proven()`.
    pub fn total(&self) -> usize {
        self.verify_fns.len() + self.refine_return_fns.len() + self.ensures_fns.len()
    }
}

// ── Diagnostic ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct VerifyError {
    pub code: &'static str,
    pub message: String,
    pub span: Span,
}

impl VerifyError {
    fn new(code: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            message: message.into(),
            span,
        }
    }
}

// ── Confidence lattice ───────────────────────────────────────────────────────

/// A confidence-lattice value attached to an expression.
///
/// `Known(c)` means the analysis proved confidence is at least `c` (a lower
/// bound — we can be more confident than this, but never less). `Runtime`
/// means the value comes from a source with a runtime confidence check
/// (e.g. `ai_extract_uncertain_*`); the static checker defers to the
/// runtime gate (`__axon_verify_panic`, Layer 3.5). `Unknown` means we
/// couldn't track the value and treat it as `0.0` for soundness.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Confidence {
    /// Lower bound on the confidence in `[0.0, 1.0]`.
    Known(f64),
    /// Confidence is checked at runtime — static analysis stays silent.
    Runtime,
    /// Cannot prove any bound — soundly treated as 0.0.
    Unknown,
}

impl Confidence {
    /// Minimum of two confidences. The bottom element propagates.
    ///
    /// Lattice ordering (worst → best for the caller):
    ///   Unknown  <  Runtime  <  Known(c)
    ///
    /// `Unknown` is strictly worse than `Runtime` because `Runtime` carries
    /// a guarantee (the runtime check will fire), whereas `Unknown` carries
    /// no guarantee at all.
    fn min(self, other: Confidence) -> Confidence {
        match (self, other) {
            (Confidence::Known(a), Confidence::Known(b)) => Confidence::Known(a.min(b)),
            // Unknown dominates anything (it is the bottom element).
            (Confidence::Unknown, _) | (_, Confidence::Unknown) => Confidence::Unknown,
            // Runtime dominates Known — defer to the runtime check.
            (Confidence::Runtime, Confidence::Known(_))
            | (Confidence::Known(_), Confidence::Runtime)
            | (Confidence::Runtime, Confidence::Runtime) => Confidence::Runtime,
        }
    }

    /// Concrete numeric value — Unknown maps to 0.0, Runtime is not numeric
    /// but is treated as 0.0 here for any caller that still needs a value
    /// (the predicate evaluator short-circuits on `Runtime` before reaching
    /// this).
    fn as_f64(self) -> f64 {
        match self {
            Confidence::Known(c) => c,
            Confidence::Runtime => 0.0,
            Confidence::Unknown => 0.0,
        }
    }
}

// ── Pre-computed table of verify bounds for inter-procedural lookup ──────────

/// For each user fn with `@[verify(confidence OP K)]` returning `Uncertain<_>`,
/// records the lower-bound confidence the verify clause guarantees.
///
/// Entries are keyed by function name. Only `>=` and `>` predicates contribute
/// (those are the ones that *establish* a lower bound). For `>=` the bound is
/// `K`; for `>` we use `K` as a conservative lower bound (the runtime value is
/// strictly greater, but using `K` is sound).
fn build_fn_bounds(program: &Program) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    for item in &program.items {
        if let Item::FnDef(fndef) = item {
            if let Some(spec) = &fndef.verify {
                if let Some((op, lit)) = match_confidence_predicate(&spec.predicate) {
                    let bound = match op {
                        BinOp::GtEq | BinOp::Gt => Some(lit),
                        _ => None,
                    };
                    if let Some(b) = bound {
                        out.insert(fndef.name.clone(), b);
                    }
                }
            }
        }
    }
    out
}

// ── Predicate matching ───────────────────────────────────────────────────────

/// Public re-export for codegen: decode an `@[verify(...)]` predicate of the
/// form `confidence OP literal_f64` (or its symmetric `literal OP confidence`).
/// Returns `(op, literal)` with `op` normalised so that `confidence` is always
/// the left-hand side.  Any other predicate shape returns `None`.
///
/// The runtime verify-check codegen path uses this to extract the operator
/// and bound at every return site of a `@[verify]`-annotated fn.  The static
/// checker uses the same helper to decide whether to evaluate the predicate.
/// Single source of truth for predicate decoding — the operator-string
/// rendering for runtime panic messages comes from [`op_to_str`] (also pub).
pub fn decode_verify_predicate(expr: &Expr) -> Option<(BinOp, f64)> {
    match_confidence_predicate(expr)
}

/// Decoded `@[verify(<ident> OP literal)]` predicate. `ident` is the name on
/// the LHS (so the user can write `value OP K` or `confidence OP K`); `op` is
/// already normalised with `ident` on the left. `None` for any other shape.
///
/// Two-step API: existing codegen / static check that only know about
/// `confidence` keep using [`decode_verify_predicate`]; the interpreter's
/// runtime gate uses this richer decoder to also enforce `value OP K`
/// (closes ROADMAP §9.5 F6 for numeric-comparison shape).
pub fn decode_verify_predicate_with_ident(expr: &Expr) -> Option<(String, BinOp, f64)> {
    if let Expr::BinOp { op, left, right } = expr {
        if let Expr::Ident(name) = left.as_ref() {
            if let Some(lit) = as_float_literal(right) {
                return Some((name.clone(), op.clone(), lit));
            }
        }
        if let Expr::Ident(name) = right.as_ref() {
            if let Some(lit) = as_float_literal(left) {
                return Some((name.clone(), flip_op(op.clone()), lit));
            }
        }
    }
    None
}

/// Decode a `@[verify]` predicate that is a **conjunction** of `ident OP K`
/// atoms — `value > 0 && value < 100 && confidence >= 0.8` flattens to the list
/// `[(value,Gt,0),(value,Lt,100),(confidence,GtEq,0.8)]`. A single atom returns
/// a one-element list. Returns `None` if any leaf is not an `ident OP literal`
/// comparison (so the caller falls back to Unsupported / the runtime gate).
///
/// Only `&&` is flattened: a conjunction is provable atom-by-atom (each must
/// hold for all inputs). `||` is NOT decoded here — proving a disjunction needs
/// a different VC (at least one atom holds) and stays runtime-only in this slice.
pub fn decode_verify_conjunction(expr: &Expr) -> Option<Vec<(String, BinOp, f64)>> {
    fn collect(expr: &Expr, out: &mut Vec<(String, BinOp, f64)>) -> bool {
        if let Expr::BinOp {
            op: BinOp::And,
            left,
            right,
        } = expr
        {
            return collect(left, out) && collect(right, out);
        }
        if let Some(atom) = decode_verify_predicate_with_ident(expr) {
            out.push(atom);
            true
        } else {
            false
        }
    }
    let mut atoms = Vec::new();
    if collect(expr, &mut atoms) && !atoms.is_empty() {
        Some(atoms)
    } else {
        None
    }
}

/// Public re-export of the internal `op_to_str` so codegen can format the
/// operator into runtime-panic messages identically to compile-time messages.
pub fn binop_to_verify_str(op: &BinOp) -> &'static str {
    op_to_str(op)
}

/// Match an expression of the shape `confidence OP literal_f64` and return
/// `(op, literal)`. Returns `None` for any other shape.
fn match_confidence_predicate(expr: &Expr) -> Option<(BinOp, f64)> {
    if let Expr::BinOp { op, left, right } = expr {
        // Accept `confidence OP lit` and `lit OP confidence` (with op flipped).
        if is_confidence_ident(left) {
            if let Some(lit) = as_float_literal(right) {
                return Some((op.clone(), lit));
            }
        }
        if is_confidence_ident(right) {
            if let Some(lit) = as_float_literal(left) {
                return Some((flip_op(op.clone()), lit));
            }
        }
    }
    None
}

fn is_confidence_ident(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(name) if name == "confidence")
}

fn as_float_literal(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Literal(Literal::Float(f)) => Some(*f),
        Expr::Literal(Literal::Int(i)) => Some(*i as f64),
        _ => None,
    }
}

fn flip_op(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Gt,
        BinOp::Gt => BinOp::Lt,
        BinOp::LtEq => BinOp::GtEq,
        BinOp::GtEq => BinOp::LtEq,
        // Symmetric ops stay the same.
        other => other,
    }
}

/// Decide whether `op c lit` holds for a *lower-bound* confidence `c`.
///
/// Returns:
///   - `Some(true)`  — predicate provably holds for the computed min.
///   - `Some(false)` — predicate provably fails for the computed min.
///   - `None`        — cannot decide statically (e.g. predicate uses an
///     equality that depends on the exact value).
fn evaluate_predicate(op: &BinOp, min_conf: f64, lit: f64) -> Option<bool> {
    match op {
        // `c >= lit` — sound iff min_conf >= lit.
        BinOp::GtEq => Some(min_conf >= lit),
        // `c > lit`  — sound iff min_conf > lit.
        BinOp::Gt => Some(min_conf > lit),
        // `c <= lit` — sound iff *every* possible c <= lit. We only have a
        // lower bound, so this is undecidable unless lit >= 1.0.
        BinOp::LtEq => {
            if lit >= 1.0 {
                Some(true)
            } else {
                None
            }
        }
        // `c < lit`  — sound iff every possible c < lit; undecidable unless lit > 1.0.
        BinOp::Lt => {
            if lit > 1.0 {
                Some(true)
            } else {
                None
            }
        }
        // Equality / inequality with a single literal can't be decided from a
        // lower bound alone unless lit < min_conf (then `==` provably fails).
        BinOp::Eq => {
            if lit < min_conf {
                Some(false)
            } else {
                None
            }
        }
        BinOp::NotEq => {
            if lit < min_conf {
                Some(true)
            } else {
                None
            }
        }
        _ => None,
    }
}

// ── Public entry point ───────────────────────────────────────────────────────

/// Run the verify check on all functions in `program`.
pub fn check_verify(program: &Program) -> Vec<VerifyError> {
    let mut errors = Vec::new();
    let fn_bounds = build_fn_bounds(program);
    for item in &program.items {
        if let Item::FnDef(fndef) = item {
            if let Some(spec) = &fndef.verify {
                check_fn(fndef, spec, &fn_bounds, &mut errors);
            }
        }
    }
    errors
}

fn check_fn(
    fndef: &FnDef,
    spec: &VerifySpec,
    fn_bounds: &HashMap<String, f64>,
    errors: &mut Vec<VerifyError>,
) {
    // Decode predicate. If we can't decode it as `confidence OP literal`,
    // treat the verify clause as unsupported and skip silently for v1.
    let (op, lit) = match match_confidence_predicate(&spec.predicate) {
        Some(p) => p,
        None => return,
    };

    // Compute the minimum reachable confidence at the function's "result"
    // expression (the body). The body lattice value represents the confidence
    // of the value the function produces.
    let analyzer = Analyzer { fn_bounds };
    let min_conf = analyzer.confidence_of(&fndef.body, &HashMap::new());

    // `Runtime` means a runtime-checked source dominates the lattice — the
    // static checker defers entirely to `__axon_verify_panic` (Layer 3.5).
    if matches!(min_conf, Confidence::Runtime) {
        return;
    }

    let min = min_conf.as_f64();
    match evaluate_predicate(&op, min, lit) {
        Some(true) => { /* predicate holds — clean */ }
        Some(false) => {
            errors.push(VerifyError::new(
                E1101,
                format!(
                    "@[verify(confidence {} {})] not satisfied: minimum reachable confidence \
                     in `{}` is {} (must be {} {})",
                    op_to_str(&op),
                    lit,
                    fndef.name,
                    min,
                    op_to_str(&op),
                    lit,
                ),
                spec.span,
            ));
        }
        None => { /* undecidable — be silent rather than noisy in v1 */ }
    }
}

fn op_to_str(op: &BinOp) -> &'static str {
    match op {
        BinOp::Lt => "<",
        BinOp::Gt => ">",
        BinOp::LtEq => "<=",
        BinOp::GtEq => ">=",
        BinOp::Eq => "==",
        BinOp::NotEq => "!=",
        _ => "?",
    }
}

// ── Lattice analysis ─────────────────────────────────────────────────────────

struct Analyzer<'a> {
    fn_bounds: &'a HashMap<String, f64>,
}

/// Local environment mapping variable name → confidence at the binding point.
type Env = HashMap<String, Confidence>;

impl<'a> Analyzer<'a> {
    /// Compute the lattice value for an expression. The returned confidence is
    /// a lower bound on the confidence of the value `expr` evaluates to,
    /// considering *only* `Uncertain<T>` provenance — non-Uncertain values
    /// resolve to `Unknown` (the spec says verify only applies to functions
    /// returning `Uncertain<T>`).
    fn confidence_of(&self, expr: &Expr, env: &Env) -> Confidence {
        match expr {
            Expr::Block(stmts) => self.confidence_of_block(stmts, env),

            Expr::Call { callee, args, .. } => {
                match callee.as_ref() {
                    Expr::Ident(name) => self.confidence_of_call(name, args, env),
                    // Generic builtin lowering: `ai_extract::<T>(prompt)` parses
                    // to `Call { callee: StructLit { name: "ai_extract::<T>", … }, … }`.
                    // Route through the same classifier so the synthetic name
                    // is recognised as a Runtime source for `@[verify]`.
                    Expr::StructLit { name, fields } if fields.is_empty() => {
                        self.confidence_of_call(name, args, env)
                    }
                    _ => Confidence::Unknown,
                }
            }

            Expr::If { then, else_, .. } => {
                let t = self.confidence_of(then, env);
                let e = match else_ {
                    Some(e) => self.confidence_of(e, env),
                    // No else — the value is `()` from the missing branch,
                    // so soundness requires Unknown there.
                    None => Confidence::Unknown,
                };
                t.min(e)
            }

            Expr::Match { arms, .. } => {
                if arms.is_empty() {
                    return Confidence::Unknown;
                }
                let mut acc: Option<Confidence> = None;
                for arm in arms {
                    let c = self.confidence_of(&arm.body, env);
                    acc = Some(match acc {
                        Some(prev) => prev.min(c),
                        None => c,
                    });
                }
                acc.unwrap_or(Confidence::Unknown)
            }

            Expr::Return(Some(e)) => self.confidence_of(e, env),
            Expr::Return(None) => Confidence::Unknown,

            Expr::BinOp { left, right, .. } => {
                // For Uncertain arithmetic the runtime takes the min of the
                // operand confidences. We mirror that here.
                let l = self.confidence_of(left, env);
                let r = self.confidence_of(right, env);
                l.min(r)
            }

            Expr::UnaryOp { operand, .. } => self.confidence_of(operand, env),

            Expr::Ident(name) => env.get(name).copied().unwrap_or(Confidence::Unknown),

            // Pass-through for transparent wrappers.
            Expr::Comptime(inner) => self.confidence_of(inner, env),
            Expr::Question(inner) => self.confidence_of(inner, env),
            Expr::Ok(inner) | Expr::Err(inner) | Expr::Some(inner) => {
                self.confidence_of(inner, env)
            }

            // Anything else: unknown.
            _ => Confidence::Unknown,
        }
    }

    fn confidence_of_block(&self, stmts: &[Stmt], env: &Env) -> Confidence {
        // Walk statements in order, threading let-bindings through the env.
        // The block's lattice value is the confidence of its final expression
        // (or any explicit `return` within).
        let mut local = env.clone();
        let mut last = Confidence::Unknown;
        let mut return_min: Option<Confidence> = None;

        for (i, stmt) in stmts.iter().enumerate() {
            // Track explicit `return` sites — they all flow into the function
            // result and we take the min across them.
            if let Some(ret_c) = self.scan_returns(&stmt.expr, &local) {
                return_min = Some(match return_min {
                    Some(prev) => prev.min(ret_c),
                    None => ret_c,
                });
            }

            match &stmt.expr {
                Expr::Let { name, value, .. }
                | Expr::Own { name, value, .. }
                | Expr::RefBind { name, value, .. } => {
                    let c = self.confidence_of(value, &local);
                    local.insert(name.clone(), c);
                    last = Confidence::Unknown; // not the tail expr
                }
                _ => {
                    let c = self.confidence_of(&stmt.expr, &local);
                    if i == stmts.len() - 1 {
                        last = c;
                    }
                }
            }
        }

        match return_min {
            Some(r) => r.min(last),
            None => last,
        }
    }

    /// Recursively scan an expression for `return e` sites and return the min
    /// confidence among them, or `None` if none found.
    fn scan_returns(&self, expr: &Expr, env: &Env) -> Option<Confidence> {
        match expr {
            Expr::Return(Some(e)) => Some(self.confidence_of(e, env)),
            Expr::Return(None) => Some(Confidence::Unknown),
            Expr::Block(stmts) => {
                let mut acc: Option<Confidence> = None;
                for s in stmts {
                    if let Some(c) = self.scan_returns(&s.expr, env) {
                        acc = Some(match acc {
                            Some(prev) => prev.min(c),
                            None => c,
                        });
                    }
                }
                acc
            }
            Expr::If { cond, then, else_ } => {
                let mut acc = self.scan_returns(cond, env);
                if let Some(c) = self.scan_returns(then, env) {
                    acc = Some(match acc {
                        Some(prev) => prev.min(c),
                        None => c,
                    });
                }
                if let Some(e) = else_ {
                    if let Some(c) = self.scan_returns(e, env) {
                        acc = Some(match acc {
                            Some(prev) => prev.min(c),
                            None => c,
                        });
                    }
                }
                acc
            }
            Expr::Match { subject, arms } => {
                let mut acc = self.scan_returns(subject, env);
                for arm in arms {
                    if let Some(c) = self.scan_returns(&arm.body, env) {
                        acc = Some(match acc {
                            Some(prev) => prev.min(c),
                            None => c,
                        });
                    }
                }
                acc
            }
            Expr::While { body, .. } | Expr::WhileLet { body, .. } => {
                let mut acc: Option<Confidence> = None;
                for s in body {
                    if let Some(c) = self.scan_returns(&s.expr, env) {
                        acc = Some(match acc {
                            Some(prev) => prev.min(c),
                            None => c,
                        });
                    }
                }
                acc
            }
            Expr::For { body, .. } => {
                let mut acc: Option<Confidence> = None;
                for s in body {
                    if let Some(c) = self.scan_returns(&s.expr, env) {
                        acc = Some(match acc {
                            Some(prev) => prev.min(c),
                            None => c,
                        });
                    }
                }
                acc
            }
            // Other compound exprs don't typically host `return` in v1 — be
            // silent. The body-tail traversal handles the common cases.
            _ => None,
        }
    }

    fn confidence_of_call(&self, name: &str, args: &[Expr], env: &Env) -> Confidence {
        match name {
            // `uncertain_new(value, confidence)` — second arg is the literal.
            "uncertain_new" => {
                if args.len() == 2 {
                    if let Some(c) = as_float_literal(&args[1]) {
                        return Confidence::Known(c);
                    }
                }
                Confidence::Unknown
            }
            // `uncertain_deterministic(value)` — confidence is exactly 1.0.
            "uncertain_deterministic" => Confidence::Known(1.0),
            // `temporal_new(value, horizon, decay)` — a Temporal's confidence is
            // exactly 1.0 AT CREATION (it decays only as `temporal_at` projects it
            // forward in time, which is a runtime concern). A fn returning a fresh
            // Temporal therefore has Known(1.0) present confidence — so
            // `@[verify(confidence >= K)]` on a Temporal-returning fn is no longer
            // wrongly rejected as "min confidence 0" (the classifier didn't know
            // temporal_new and fell through to Unknown → 0).
            "temporal_new" => Confidence::Known(1.0),
            // `temporal_at(t, offset)` decays confidence by a RUNTIME offset —
            // defer to the runtime gate, like the other runtime sources.
            "temporal_at" => Confidence::Runtime,
            // Runtime sources: the LLM reports a confidence at runtime that
            // `__axon_verify_panic` (Layer 3.5) will gate.  Static analysis
            // stays silent and defers to the runtime check.
            //
            // `uncertain_dyn_{i64,f64}` (Layer 3.6) are user-visible
            // constructors that mirror `uncertain_new`, but classify as
            // Runtime so that callers building Uncertains from non-literal
            // confidence (sensors, configs, computations) get the same
            // defer-to-runtime treatment AI sources do.
            "ai_extract_uncertain_i64"
            | "ai_extract_uncertain_f64"
            | "uncertain_dyn_i64"
            | "uncertain_dyn_f64" => Confidence::Runtime,
            // Layer-3 generic surface: `ai_extract::<Uncertain<T>>` returns an
            // `Uncertain<T>` whose confidence is reported by the LLM at
            // runtime.  Mirror the legacy `ai_extract_uncertain_*` aliases so
            // `@[verify]` defers to the runtime check.  The flat-T variants
            // (`ai_extract::<i64>` etc.) return non-Uncertain types and so
            // never reach this classifier (no Uncertain to inspect).
            "ai_extract::<Uncertain<i64>>" | "ai_extract::<Uncertain<f64>>" => Confidence::Runtime,
            // Inter-procedural: another verify-annotated function.
            other => match self.fn_bounds.get(other) {
                Some(b) => Confidence::Known(*b),
                None => {
                    // Unknown user fn: take the conservative min of arg
                    // confidences if any of them are tracked Uncertains.
                    // This catches helpers that just forward an Uncertain
                    // arg through. Otherwise Unknown.
                    let mut acc: Option<Confidence> = None;
                    for a in args {
                        let c = self.confidence_of(a, env);
                        if matches!(c, Confidence::Known(_)) {
                            acc = Some(match acc {
                                Some(prev) => prev.min(c),
                                None => c,
                            });
                        }
                    }
                    acc.unwrap_or(Confidence::Unknown)
                }
            },
        }
    }
}

// ── Wave B2 (Option B): Static Contract Discharge + Counterexample FixHint JSON ─

/// Verification outcome for a single `ensures` clause (Wave B2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractStatus {
    /// Statically proved for all inputs satisfying `requires` (runtime check erased).
    ProvedErased,
    /// Concrete input satisfying `requires` violates `ensures` (with witness + FixHint).
    CounterexampleFound,
    /// Sound fail-closed fallback: keep the runtime `ensures` guard.
    RuntimeFallback,
}

impl ContractStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            ContractStatus::ProvedErased => "proved_erased",
            ContractStatus::CounterexampleFound => "counterexample_found",
            ContractStatus::RuntimeFallback => "runtime_fallback",
        }
    }
}

/// Machine-actionable repair suggestion for AI coding agents & IDE tooling (`axon.diag/1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractFixHint {
    pub kind: String,
    pub suggestion: String,
}

/// Structured contract-discharge diagnostic entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractCheckEntry {
    pub fn_name: String,
    pub clause_name: String,
    pub status: ContractStatus,
    pub counterexample: Option<String>,
    pub fix_hint: Option<ContractFixHint>,
    pub reason: String,
}

/// Aggregated result of `discharge_requires_ensures`.
#[derive(Debug, Clone, Default)]
pub struct ContractDischargeReport {
    pub discharged: Discharged,
    pub entries: Vec<ContractCheckEntry>,
}

fn escape_diag_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

impl ContractDischargeReport {
    /// Render a deterministic `axon.diag/1` JSON report (zero external deps).
    pub fn to_diag_json(&self) -> String {
        let mut s = String::from("{\"schema\":\"axon.diag/1\",\"discharged_ensures_count\":");
        s.push_str(&self.discharged.ensures_fns.len().to_string());
        s.push_str(",\"entries\":[");
        for (idx, e) in self.entries.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"fn\":\"{}\",\"clause\":\"{}\",\"status\":\"{}\",\"reason\":\"{}\"",
                escape_diag_json(&e.fn_name),
                escape_diag_json(&e.clause_name),
                e.status.as_str(),
                escape_diag_json(&e.reason),
            ));
            if let Some(ref cx) = e.counterexample {
                s.push_str(&format!(",\"counterexample\":\"{}\"", escape_diag_json(cx)));
            } else {
                s.push_str(",\"counterexample\":null");
            }
            if let Some(ref fh) = e.fix_hint {
                s.push_str(&format!(
                    ",\"fix_hint\":{{\"kind\":\"{}\",\"suggestion\":\"{}\"}}",
                    escape_diag_json(&fh.kind),
                    escape_diag_json(&fh.suggestion),
                ));
            } else {
                s.push_str(",\"fix_hint\":null");
            }
            s.push('}');
        }
        s.push_str("]}");
        s
    }
}

#[derive(Debug, Clone)]
struct AbsInt {
    lo: i128,
    hi: i128,
    /// When `Some((param, delta))`, this expression is provably `param + delta` (overflow-free).
    affine: Option<(String, i128)>,
}

impl AbsInt {
    fn const_val(k: i128) -> Option<Self> {
        Self::checked(k, k, None)
    }

    fn checked(lo: i128, hi: i128, affine: Option<(String, i128)>) -> Option<Self> {
        if lo > hi || lo < i64::MIN as i128 || hi > i64::MAX as i128 {
            return None;
        }
        Some(Self { lo, hi, affine })
    }

    fn join(&self, other: &Self) -> Option<Self> {
        let aff = if self.affine == other.affine {
            self.affine.clone()
        } else {
            None
        };
        Self::checked(self.lo.min(other.lo), self.hi.max(other.hi), aff)
    }
}

fn extract_int_lit_i128(e: &Expr) -> Option<i128> {
    match e {
        Expr::Literal(Literal::Int(k)) => Some(*k as i128),
        Expr::UnaryOp {
            op: crate::ast::UnaryOp::Neg,
            operand,
        } => extract_int_lit_i128(operand).and_then(|k| k.checked_neg()),
        _ => None,
    }
}

fn refine_interval_from_pred(expr: &Expr, env: &mut HashMap<String, AbsInt>, negate: bool) {
    match expr {
        Expr::BinOp {
            op: BinOp::And,
            left,
            right,
        } if !negate => {
            refine_interval_from_pred(left, env, false);
            refine_interval_from_pred(right, env, false);
        }
        Expr::BinOp { op, left, right } => {
            let eff_op = if !negate {
                op.clone()
            } else {
                match op {
                    BinOp::GtEq => BinOp::Lt,
                    BinOp::Gt => BinOp::LtEq,
                    BinOp::LtEq => BinOp::Gt,
                    BinOp::Lt => BinOp::GtEq,
                    BinOp::Eq => BinOp::NotEq,
                    BinOp::NotEq => BinOp::Eq,
                    _ => return,
                }
            };
            let (name, norm_op, k) = if let (Expr::Ident(n), Some(k)) =
                (left.as_ref(), extract_int_lit_i128(right))
            {
                (n.clone(), eff_op, k)
            } else if let (Some(k), Expr::Ident(n)) =
                (extract_int_lit_i128(left), right.as_ref())
            {
                let flipped = match eff_op {
                    BinOp::GtEq => BinOp::LtEq,
                    BinOp::Gt => BinOp::Lt,
                    BinOp::LtEq => BinOp::GtEq,
                    BinOp::Lt => BinOp::Gt,
                    BinOp::Eq => BinOp::Eq,
                    BinOp::NotEq => BinOp::NotEq,
                    _ => return,
                };
                (n.clone(), flipped, k)
            } else {
                return;
            };
            if let Some(slot) = env.get_mut(&name) {
                match norm_op {
                    BinOp::GtEq => slot.lo = slot.lo.max(k),
                    BinOp::Gt => slot.lo = slot.lo.max(k + 1),
                    BinOp::LtEq => slot.hi = slot.hi.min(k),
                    BinOp::Lt => slot.hi = slot.hi.min(k - 1),
                    BinOp::Eq => {
                        slot.lo = slot.lo.max(k);
                        slot.hi = slot.hi.min(k);
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn is_i64_type(ty: &crate::ast::AxonType) -> bool {
    matches!(ty, crate::ast::AxonType::Named(n) if n == "i64")
}

fn eval_abs_int(expr: &Expr, env: &mut HashMap<String, AbsInt>, is_tail: bool) -> Option<AbsInt> {
    match expr {
        Expr::Literal(Literal::Int(k)) => AbsInt::const_val(*k as i128),
        Expr::Ident(n) => env.get(n).cloned(),
        Expr::UnaryOp {
            op: crate::ast::UnaryOp::Neg,
            operand,
        } => {
            let v = eval_abs_int(operand, env, false)?;
            AbsInt::checked(-v.hi, -v.lo, None)
        }
        Expr::BinOp { op, left, right } => {
            let l = eval_abs_int(left, env, false)?;
            let r = eval_abs_int(right, env, false)?;
            match op {
                BinOp::Add => {
                    let aff = match (&l.affine, &r.affine) {
                        (Some((p, d)), None) if r.lo == r.hi => Some((p.clone(), d + r.lo)),
                        (None, Some((p, d))) if l.lo == l.hi => Some((p.clone(), d + l.lo)),
                        _ => None,
                    };
                    AbsInt::checked(l.lo + r.lo, l.hi + r.hi, aff)
                }
                BinOp::Sub => {
                    let aff = match (&l.affine, &r.affine) {
                        (Some((p, d)), None) if r.lo == r.hi => Some((p.clone(), d - r.lo)),
                        _ => None,
                    };
                    AbsInt::checked(l.lo - r.hi, l.hi - r.lo, aff)
                }
                BinOp::Mul => {
                    let cands = [l.lo * r.lo, l.lo * r.hi, l.hi * r.lo, l.hi * r.hi];
                    let lo = *cands.iter().min()?;
                    let hi = *cands.iter().max()?;
                    AbsInt::checked(lo, hi, None)
                }
                _ => None,
            }
        }
        Expr::If { cond, then, else_ } => {
            let eb = else_.as_ref()?;
            let mut then_env = env.clone();
            refine_interval_from_pred(cond, &mut then_env, false);
            let mut else_env = env.clone();
            refine_interval_from_pred(cond, &mut else_env, true);
            let then_dead = then_env.values().any(|v| v.lo > v.hi);
            let else_dead = else_env.values().any(|v| v.lo > v.hi);
            match (then_dead, else_dead) {
                (true, true) => None,
                (false, true) => eval_abs_int(then, &mut then_env, is_tail),
                (true, false) => eval_abs_int(eb, &mut else_env, is_tail),
                (false, false) => {
                    let vt = eval_abs_int(then, &mut then_env, is_tail)?;
                    let ve = eval_abs_int(eb, &mut else_env, is_tail)?;
                    vt.join(&ve)
                }
            }
        }
        Expr::Block(stmts) => {
            let mut local = env.clone();
            let mut last = None;
            let n = stmts.len();
            for (idx, st) in stmts.iter().enumerate() {
                let stmt_is_tail = is_tail && idx + 1 == n;
                match &st.expr {
                    Expr::Let { name, value, .. } => {
                        let v = eval_abs_int(value, &mut local, false)?;
                        local.insert(name.clone(), v);
                        last = None;
                    }
                    // Soundness (fail-closed): mutation in nested scopes/branches is not
                    // tracked across cloned environments, so decline static discharge on Assign.
                    Expr::Assign { .. } | Expr::AssignTo { .. } => return None,
                    // Soundness (fail-closed): only allow Return in exact tail position so
                    // early returns inside nested branches can never be swallowed.
                    Expr::Return(Some(e)) if stmt_is_tail => {
                        return eval_abs_int(e, &mut local, false);
                    }
                    Expr::Return(_) => return None,
                    other => {
                        last = Some(eval_abs_int(other, &mut local, stmt_is_tail)?);
                    }
                }
            }
            last
        }
        _ => None,
    }
}

fn prove_ensures_pred(pred: &Expr, res: &AbsInt) -> bool {
    match pred {
        Expr::BinOp {
            op: BinOp::And,
            left,
            right,
        } => prove_ensures_pred(left, res) && prove_ensures_pred(right, res),
        Expr::BinOp { op, left, right } => {
            // 1. `result OP K`
            if matches!(left.as_ref(), Expr::Ident(n) if n == "result") {
                if let Some(k) = extract_int_lit_i128(right) {
                    return match op {
                        BinOp::GtEq => res.lo >= k,
                        BinOp::Gt => res.lo > k,
                        BinOp::LtEq => res.hi <= k,
                        BinOp::Lt => res.hi < k,
                        BinOp::Eq => res.lo == k && res.hi == k,
                        BinOp::NotEq => res.hi < k || res.lo > k,
                        _ => false,
                    };
                }
                // 2. `result OP __old_<p>` or `result OP (__old_<p> + K)`
                if let Some((ref aff_p, aff_d)) = res.affine {
                    if let Expr::Ident(rhs_n) = right.as_ref() {
                        if rhs_n.strip_prefix("__old_") == Some(aff_p.as_str()) {
                            return match op {
                                BinOp::GtEq => aff_d >= 0,
                                BinOp::Gt => aff_d > 0,
                                BinOp::LtEq => aff_d <= 0,
                                BinOp::Lt => aff_d < 0,
                                BinOp::Eq => aff_d == 0,
                                BinOp::NotEq => aff_d != 0,
                                _ => false,
                            };
                        }
                    }
                    if let Expr::BinOp {
                        op: BinOp::Add,
                        left: rl,
                        right: rr,
                    } = right.as_ref()
                    {
                        if let (Expr::Ident(rn), Some(k)) =
                            (rl.as_ref(), extract_int_lit_i128(rr))
                        {
                            if rn.strip_prefix("__old_") == Some(aff_p.as_str()) {
                                return match op {
                                    BinOp::Eq => aff_d == k,
                                    BinOp::GtEq => aff_d >= k,
                                    BinOp::Gt => aff_d > k,
                                    BinOp::LtEq => aff_d <= k,
                                    BinOp::Lt => aff_d < k,
                                    _ => false,
                                };
                            }
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn eval_concrete_int(expr: &Expr, env: &mut HashMap<String, i64>) -> Option<i64> {
    match expr {
        Expr::Literal(Literal::Int(k)) => Some(*k),
        Expr::Ident(n) => env.get(n).copied(),
        Expr::UnaryOp {
            op: crate::ast::UnaryOp::Neg,
            operand,
        } => eval_concrete_int(operand, env)?.checked_neg(),
        Expr::BinOp { op, left, right } => {
            let l = eval_concrete_int(left, env)?;
            let r = eval_concrete_int(right, env)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div => if r == 0 { None } else { l.checked_div(r) },
                BinOp::Rem => if r == 0 { None } else { l.checked_rem(r) },
                _ => None,
            }
        }
        Expr::If { cond, then, else_ } => {
            let c = eval_concrete_bool(cond, env)?;
            if c {
                eval_concrete_int(then, env)
            } else {
                eval_concrete_int(else_.as_ref()?, env)
            }
        }
        Expr::Block(stmts) => {
            let mut local = env.clone();
            let mut last = None;
            for st in stmts {
                match &st.expr {
                    Expr::Let { name, value, .. } => {
                        let v = eval_concrete_int(value, &mut local)?;
                        local.insert(name.clone(), v);
                        last = None;
                    }
                    Expr::Assign { .. } | Expr::AssignTo { .. } | Expr::Return(_) => return None,
                    other => last = Some(eval_concrete_int(other, &mut local)?),
                }
            }
            last
        }
        _ => None,
    }
}

fn eval_concrete_bool(expr: &Expr, env: &mut HashMap<String, i64>) -> Option<bool> {
    match expr {
        Expr::Literal(Literal::Bool(b)) => Some(*b),
        Expr::UnaryOp {
            op: crate::ast::UnaryOp::Not,
            operand,
        } => Some(!eval_concrete_bool(operand, env)?),
        Expr::BinOp { op, left, right } => match op {
            BinOp::And => Some(eval_concrete_bool(left, env)? && eval_concrete_bool(right, env)?),
            BinOp::Or => Some(eval_concrete_bool(left, env)? || eval_concrete_bool(right, env)?),
            BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                let l = eval_concrete_int(left, env)?;
                let r = eval_concrete_int(right, env)?;
                Some(match op {
                    BinOp::Eq => l == r,
                    BinOp::NotEq => l != r,
                    BinOp::Lt => l < r,
                    BinOp::LtEq => l <= r,
                    BinOp::Gt => l > r,
                    BinOp::GtEq => l >= r,
                    _ => unreachable!(),
                })
            }
            _ => None,
        },
        _ => None,
    }
}

fn search_counterexample(f: &FnDef, ens: &Expr) -> Option<(String, ContractFixHint)> {
    const PROBES: &[i64] = &[0, 1, -1, 2, -2, 7, -7, 100, -100];
    if f.params.is_empty() || f.params.len() > 2 {
        return None;
    }
    let check_point = |vals: &[i64]| -> Option<(String, ContractFixHint)> {
        let mut env = HashMap::new();
        for (p, &v) in f.params.iter().zip(vals.iter()) {
            env.insert(p.name.clone(), v);
            env.insert(format!("__old_{}", p.name), v);
        }
        for req in &f.requires {
            if eval_concrete_bool(&req.expr, &mut env) != Some(true) {
                return None;
            }
        }
        let res = eval_concrete_int(&f.body, &mut env)?;
        env.insert("result".into(), res);
        if eval_concrete_bool(ens, &mut env) == Some(false) {
            let args_str: String = f
                .params
                .iter()
                .zip(vals.iter())
                .map(|(p, v)| format!("{}={v}", p.name))
                .collect::<Vec<_>>()
                .join(", ");
            let witness = format!("{args_str} -> result={res}");
            let neg_param = f.params.iter().zip(vals.iter()).find(|(_, &v)| v < 0);
            let hint = if let Some((p, _)) = neg_param {
                ContractFixHint {
                    kind: "AddRequires".into(),
                    suggestion: format!("requires non_neg {{ {} >= 0 }}", p.name),
                }
            } else {
                ContractFixHint {
                    kind: "FixBodyOrEnsures".into(),
                    suggestion: format!(
                        "adjust `{}` body or tighten `requires` to exclude `{args_str}`",
                        f.name
                    ),
                }
            };
            return Some((witness, hint));
        }
        None
    };

    if f.params.len() == 1 {
        for &a in PROBES {
            if let Some(hit) = check_point(&[a]) {
                return Some(hit);
            }
        }
    } else {
        for &a in PROBES {
            for &b in PROBES {
                if let Some(hit) = check_point(&[a, b]) {
                    return Some(hit);
                }
            }
        }
    }
    None
}

/// Wave B2 (Option B): Statically discharge `.ax` `requires`/`ensures` contracts using
/// overflow-sound `i128` interval + symbolic affine analysis, with bounded concrete
/// counterexample search and machine-actionable `FixHint` diagnostics (`axon.diag/1`).
pub fn discharge_requires_ensures(program: &Program) -> ContractDischargeReport {
    let mut report = ContractDischargeReport::default();
    for item in &program.items {
        let Item::FnDef(f) = item else { continue };
        if f.ensures.is_empty() {
            continue;
        }
        // Soundness: only discharge pure integer functions (all params & return type `i64`);
        // float NaN/Inf or composite types fall back cleanly to runtime guards.
        let all_i64_sig = f.params.iter().all(|p| is_i64_type(&p.ty))
            && f.return_type.as_ref().map_or(false, is_i64_type);
        let abs_res = if all_i64_sig {
            let mut init_env: HashMap<String, AbsInt> = HashMap::new();
            for p in &f.params {
                init_env.insert(
                    p.name.clone(),
                    AbsInt {
                        lo: i64::MIN as i128,
                        hi: i64::MAX as i128,
                        affine: Some((p.name.clone(), 0)),
                    },
                );
            }
            for req in &f.requires {
                refine_interval_from_pred(&req.expr, &mut init_env, false);
            }
            if init_env.values().any(|v| v.lo > v.hi) {
                None
            } else {
                eval_abs_int(&f.body, &mut init_env, true)
            }
        } else {
            None
        };
        let mut all_proved = true;
        for (idx, ens) in f.ensures.iter().enumerate() {
            let clause_name = ens
                .name
                .clone()
                .unwrap_or_else(|| format!("clause_{idx}"));
            if let Some(ref res) = abs_res {
                if prove_ensures_pred(&ens.expr, res) {
                    report.entries.push(ContractCheckEntry {
                        fn_name: f.name.clone(),
                        clause_name,
                        status: ContractStatus::ProvedErased,
                        counterexample: None,
                        fix_hint: None,
                        reason: format!(
                            "interval/affine proof discharged: result in [{}, {}]",
                            res.lo, res.hi
                        ),
                    });
                    continue;
                }
            }
            all_proved = false;
            if let Some((cx, hint)) = if all_i64_sig {
                search_counterexample(f, &ens.expr)
            } else {
                None
            } {
                report.entries.push(ContractCheckEntry {
                    fn_name: f.name.clone(),
                    clause_name,
                    status: ContractStatus::CounterexampleFound,
                    counterexample: Some(cx),
                    fix_hint: Some(hint),
                    reason: "concrete input satisfying requires violates ensures".into(),
                });
            } else {
                report.entries.push(ContractCheckEntry {
                    fn_name: f.name.clone(),
                    clause_name,
                    status: ContractStatus::RuntimeFallback,
                    counterexample: None,
                    fix_hint: None,
                    reason: "undecided statically; retaining runtime ensures guard (OptFallback)".into(),
                });
            }
        }
        if all_proved {
            report.discharged.ensures_fns.insert(f.name.clone());
        }
    }
    report
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Expr, FnDef, Item, Literal, Program, Stmt, VerifySpec};
    use crate::span::Span;

    fn lit_f(f: f64) -> Expr {
        Expr::Literal(Literal::Float(f))
    }
    fn lit_i(i: i64) -> Expr {
        Expr::Literal(Literal::Int(i))
    }

    fn call(name: &str, args: Vec<Expr>) -> Expr {
        Expr::Call {
            callee: Box::new(Expr::Ident(name.into())),
            args,
            tier: None,
        }
    }

    fn make_fn(name: &str, body: Expr, predicate: Option<Expr>) -> FnDef {
        FnDef {
            public: false,
            name: name.into(),
            generic_params: vec![],
            generic_bounds: vec![],
            params: vec![],
            return_type: None,
            body,
            attrs: vec![],
            contained: None,
            verify: predicate.map(|p| VerifySpec {
                predicate: Box::new(p),
                span: Span::dummy(),
            }),
            effect_row: None,
            requires: vec![],
            ensures: vec![],
            span: Span::dummy(),
        }
    }

    fn binop(op: BinOp, l: Expr, r: Expr) -> Expr {
        Expr::BinOp {
            op,
            left: Box::new(l),
            right: Box::new(r),
        }
    }

    #[test]
    fn decode_conjunction_flattens_and_chain() {
        // value >= 0 && value <= 100 && confidence >= 0.8 → three atoms.
        let pred = binop(
            BinOp::And,
            binop(
                BinOp::And,
                binop(BinOp::GtEq, Expr::Ident("value".into()), lit_i(0)),
                binop(BinOp::LtEq, Expr::Ident("value".into()), lit_i(100)),
            ),
            binop(BinOp::GtEq, Expr::Ident("confidence".into()), lit_f(0.8)),
        );
        let atoms = decode_verify_conjunction(&pred).expect("decodes");
        assert_eq!(atoms.len(), 3);
        assert_eq!(atoms[0], ("value".to_string(), BinOp::GtEq, 0.0));
        assert_eq!(atoms[1], ("value".to_string(), BinOp::LtEq, 100.0));
        assert_eq!(atoms[2], ("confidence".to_string(), BinOp::GtEq, 0.8));
    }

    #[test]
    fn decode_conjunction_single_atom_is_one_element() {
        let pred = binop(BinOp::Gt, Expr::Ident("value".into()), lit_i(0));
        let atoms = decode_verify_conjunction(&pred).expect("decodes");
        assert_eq!(atoms.len(), 1);
    }

    #[test]
    fn decode_conjunction_rejects_disjunction_and_non_atoms() {
        // `||` is not flattened (a disjunction needs a different VC).
        let or_pred = binop(
            BinOp::Or,
            binop(BinOp::GtEq, Expr::Ident("value".into()), lit_i(100)),
            binop(BinOp::LtEq, Expr::Ident("value".into()), lit_i(0)),
        );
        assert!(
            decode_verify_conjunction(&or_pred).is_none(),
            "|| must not decode"
        );
        // A non-comparison leaf (a bare ident) fails the whole decode.
        let bad = binop(BinOp::And, Expr::Ident("value".into()), lit_i(0));
        assert!(decode_verify_conjunction(&bad).is_none());
    }

    #[test]
    fn pass_when_uncertain_new_meets_threshold() {
        let body = Expr::Block(vec![Stmt::simple(call(
            "uncertain_new",
            vec![lit_i(42), lit_f(0.9)],
        ))]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("safe", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
    }

    #[test]
    fn fail_when_uncertain_new_below_threshold() {
        let body = Expr::Block(vec![Stmt::simple(call(
            "uncertain_new",
            vec![lit_i(42), lit_f(0.5)],
        ))]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("risky", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].code, E1101);
    }

    #[test]
    fn deterministic_meets_any_threshold_below_one() {
        let body = Expr::Block(vec![Stmt::simple(call(
            "uncertain_deterministic",
            vec![lit_i(0)],
        ))]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.99)),
        };
        let fndef = make_fn("d", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
    }

    #[test]
    fn if_else_takes_min_of_branches() {
        // if true { uncertain_new(_, 0.9) } else { uncertain_new(_, 0.5) }
        // → min = 0.5  →  fails @[verify(confidence >= 0.8)]
        let body = Expr::Block(vec![Stmt::simple(Expr::If {
            cond: Box::new(Expr::Literal(Literal::Bool(true))),
            then: Box::new(call("uncertain_new", vec![lit_i(1), lit_f(0.9)])),
            else_: Some(Box::new(call("uncertain_new", vec![lit_i(2), lit_f(0.5)]))),
        })]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("cond", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].code, E1101);
    }

    #[test]
    fn unknown_predicate_form_is_silent() {
        // @[verify(some_other_thing())] — not the supported form, no diagnostic.
        let body = Expr::Block(vec![Stmt::simple(call(
            "uncertain_new",
            vec![lit_i(1), lit_f(0.5)],
        ))]);
        let pred = call("some_other_thing", vec![]);
        let fndef = make_fn("weird", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(
            errors.is_empty(),
            "unsupported predicate form should be silent"
        );
    }

    #[test]
    fn ai_source_is_runtime_silent() {
        // fn ai_query() @[verify(confidence >= 0.8)] { ai_extract_uncertain_i64("...") }
        // Lattice value at the body is `Runtime` — static checker stays silent
        // and defers to the runtime check (`__axon_verify_panic`).
        let body = Expr::Block(vec![Stmt::simple(call(
            "ai_extract_uncertain_i64",
            vec![Expr::Literal(Literal::Str("how many?".into()))],
        ))]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("ai_query", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(
            errors.is_empty(),
            "AI runtime source should be silent at compile time, got: {errors:?}",
        );
    }

    #[test]
    fn ai_extract_generic_uncertain_is_runtime_silent() {
        // The generic surface `ai_extract::<Uncertain<i64>>(prompt)` parses to
        // a `Call { callee: StructLit { name: "ai_extract::<Uncertain<i64>>" } }`.
        // Even though the predicate threshold is 0.8 and we have no static
        // confidence to check, the source must classify as Runtime so the
        // static checker stays silent and defers to `__axon_verify_panic`.
        let synthetic_call = Expr::Call {
            callee: Box::new(Expr::StructLit {
                name: "ai_extract::<Uncertain<i64>>".into(),
                fields: vec![],
            }),
            args: vec![Expr::Literal(Literal::Str("how many?".into()))],
            tier: None,
        };
        let body = Expr::Block(vec![Stmt::simple(synthetic_call)]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("ai_query_generic", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(
            errors.is_empty(),
            "ai_extract::<Uncertain<i64>> should classify Runtime → silent, got: {errors:?}",
        );
    }

    #[test]
    fn uncertain_dyn_i64_classifies_as_runtime() {
        // fn dyn_i64() @[verify(confidence >= 0.8)] { uncertain_dyn_i64(42, 0.5) }
        // Even though the literal 0.5 is below 0.8, the static checker MUST
        // stay silent: `uncertain_dyn_i64` is a Runtime source — predicate
        // decisions defer to `__axon_verify_panic`.
        let body = Expr::Block(vec![Stmt::simple(call(
            "uncertain_dyn_i64",
            vec![lit_i(42), lit_f(0.5)],
        ))]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("dyn_i64", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(
            errors.is_empty(),
            "uncertain_dyn_i64 should be Runtime → silent at compile time, got: {errors:?}",
        );
    }

    #[test]
    fn uncertain_dyn_f64_classifies_as_runtime() {
        // f64 variant — same lattice classification as the i64 form.
        let body = Expr::Block(vec![Stmt::simple(call(
            "uncertain_dyn_f64",
            vec![lit_f(2.5), lit_f(0.5)],
        ))]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("dyn_f64", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(
            errors.is_empty(),
            "uncertain_dyn_f64 should be Runtime → silent at compile time, got: {errors:?}",
        );
    }

    #[test]
    fn ai_source_combined_with_known_via_binop() {
        // ai_extract_uncertain_i64(...) + uncertain_new(0, 0.9)
        //   →  min(Runtime, Known(0.9)) = Runtime  →  silent
        let body = Expr::Block(vec![Stmt::simple(Expr::BinOp {
            op: BinOp::Add,
            left: Box::new(call(
                "ai_extract_uncertain_i64",
                vec![Expr::Literal(Literal::Str("q".into()))],
            )),
            right: Box::new(call("uncertain_new", vec![lit_i(0), lit_f(0.9)])),
        })]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("mixed", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let errors = check_verify(&prog);
        assert!(
            errors.is_empty(),
            "min(Runtime, Known) should be Runtime → silent, got: {errors:?}",
        );
    }

    #[test]
    fn ai_source_combined_with_unknown_is_unknown() {
        // ai_extract_uncertain_i64(...) + some_unknown_thing()
        //   →  min(Runtime, Unknown) = Unknown
        // Unknown maps to 0.0; predicate `confidence >= 0.8` fails for 0.0 →
        // the existing `Known(0.0)`-style behavior would emit, but Unknown
        // here is computed via the binop path. The point of this test is to
        // pin down that Runtime does NOT mask Unknown — Unknown remains the
        // bottom and dominates.
        let body = Expr::Block(vec![Stmt::simple(Expr::BinOp {
            op: BinOp::Add,
            left: Box::new(call(
                "ai_extract_uncertain_i64",
                vec![Expr::Literal(Literal::Str("q".into()))],
            )),
            // An unknown-classified call: not a known builtin, not a tracked
            // user fn. Its arg list contains no Uncertains, so the helper
            // resolves to Unknown.
            right: Box::new(call("totally_opaque_helper", vec![lit_i(7)])),
        })]);
        let pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let fndef = make_fn("opaque_mix", body, Some(pred));
        let prog = Program {
            items: vec![Item::FnDef(fndef)],
        };
        let _errors = check_verify(&prog);
        // We don't assert on emit/silence here — the spec instructs *not* to
        // change Unknown semantics. We only assert the lattice combinator
        // produced Unknown (via the direct-min unit test) and that nothing
        // panicked.  Behavior is whatever Layer 2 Track B already does.
    }

    #[test]
    fn lattice_min_rules() {
        let k_a = Confidence::Known(0.9);
        let k_b = Confidence::Known(0.5);
        let r = Confidence::Runtime;
        let u = Confidence::Unknown;

        // Known × Known
        assert_eq!(k_a.min(k_b), Confidence::Known(0.5));
        // Known × Runtime  →  Runtime  (both directions)
        assert_eq!(k_a.min(r), Confidence::Runtime);
        assert_eq!(r.min(k_a), Confidence::Runtime);
        // Runtime × Runtime  →  Runtime
        assert_eq!(r.min(r), Confidence::Runtime);
        // Known × Unknown  →  Unknown
        assert_eq!(k_a.min(u), Confidence::Unknown);
        // Runtime × Unknown  →  Unknown  (Unknown is bottom)
        assert_eq!(r.min(u), Confidence::Unknown);
        assert_eq!(u.min(r), Confidence::Unknown);
        // Unknown × Unknown  →  Unknown
        assert_eq!(u.min(u), Confidence::Unknown);
    }

    #[test]
    fn inter_procedural_verify_bound_propagates() {
        // fn safe() ... @[verify(confidence >= 0.9)]
        // fn caller() @[verify(confidence >= 0.8)] { safe() }   // pass
        let safe_body = Expr::Block(vec![Stmt::simple(call(
            "uncertain_new",
            vec![lit_i(1), lit_f(0.95)],
        ))]);
        let safe_pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.9)),
        };
        let safe_fn = make_fn("safe", safe_body, Some(safe_pred));

        let caller_body = Expr::Block(vec![Stmt::simple(call("safe", vec![]))]);
        let caller_pred = Expr::BinOp {
            op: BinOp::GtEq,
            left: Box::new(Expr::Ident("confidence".into())),
            right: Box::new(lit_f(0.8)),
        };
        let caller_fn = make_fn("caller", caller_body, Some(caller_pred));

        let prog = Program {
            items: vec![Item::FnDef(safe_fn), Item::FnDef(caller_fn)],
        };
        let errors = check_verify(&prog);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
    }

    #[test]
    fn test_wave_b2_static_ensures_discharge_counterexample_and_fixhint_json() {
        let src = r#"
fn abs_i64(x: i64) -> i64
    requires bounded { x >= -1000 && x <= 1000 }
    ensures non_neg { result >= 0 }
{
    if x >= 0 { x } else { -x }
}

fn inc_pos(x: i64) -> i64
    requires bounded { x >= 0 && x <= 1000000 }
    ensures grows { result > old(x) }
{
    x + 1
}

fn buggy_double(x: i64) -> i64
    ensures non_neg { result >= 0 }
{
    x + x
}
"#;
        let tokens: Vec<_> = crate::lexer::Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|s| s.0)
            .collect();
        let prog = crate::parser::Parser::new(tokens).parse_program().unwrap();
        let report = discharge_requires_ensures(&prog);

        assert!(report.discharged.ensures_proven("abs_i64"), "abs_i64 must be statically proved");
        assert!(report.discharged.ensures_proven("inc_pos"), "inc_pos must be statically proved");
        assert!(!report.discharged.ensures_proven("buggy_double"), "buggy_double must NOT be proved");

        let e_bug = report
            .entries
            .iter()
            .find(|e| e.fn_name == "buggy_double")
            .expect("buggy_double entry");
        assert_eq!(e_bug.status, ContractStatus::CounterexampleFound);
        assert!(
            e_bug.counterexample.as_deref().unwrap_or("").contains("x=-1"),
            "expected x=-1 witness: {:?}",
            e_bug.counterexample
        );
        let fh = e_bug.fix_hint.as_ref().expect("FixHint required");
        assert_eq!(fh.kind, "AddRequires");
        assert!(fh.suggestion.contains("x >= 0"));

        let json = report.to_diag_json();
        assert!(json.contains("\"schema\":\"axon.diag/1\""));
        assert!(json.contains("\"discharged_ensures_count\":2"));
        assert!(json.contains("\"status\":\"proved_erased\""));
        assert!(json.contains("\"status\":\"counterexample_found\""));
        assert!(json.contains("\"kind\":\"AddRequires\""));

        // Soundness adversarial regressions (must NEVER falsely discharge):
        let adv_src = r#"
fn nested_assign(x: i64) -> i64
    ensures non_neg { result >= 0 }
{
    let y = 1
    { y = -5 }
    y
}

fn early_ret(x: i64) -> i64
    ensures non_neg { result >= 0 }
{
    if x < 0 { return -1 } else { 0 }
    1
}

fn float_abs(x: f64) -> f64
    ensures non_neg { result >= 0 }
{
    if x >= 0 { x } else { -x }
}
"#;
        let adv_toks: Vec<_> = crate::lexer::Lexer::tokenize(adv_src)
            .unwrap()
            .into_iter()
            .map(|s| s.0)
            .collect();
        let adv_prog = crate::parser::Parser::new(adv_toks).parse_program().unwrap();
        let adv_rep = discharge_requires_ensures(&adv_prog);
        assert!(!adv_rep.discharged.ensures_proven("nested_assign"));
        assert!(!adv_rep.discharged.ensures_proven("early_ret"));
        assert!(!adv_rep.discharged.ensures_proven("float_abs"));
    }
}
