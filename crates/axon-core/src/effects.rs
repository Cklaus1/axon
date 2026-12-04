//! Phase 6 effect-row checking (§2 semantic rules E02 / E05).
//!
//! A function may declare an effect row (`fn f() -> T | {IO, Net}`). This pass
//! enforces **subsumption** (E02): at every call site inside a fn that declared
//! a row, the callee's effect row must be a subset of the caller's declared row.
//! A function that declares the explicit empty row `| {}` is pure and may call
//! nothing effectful (rule E05) — that falls out of the subset check against an
//! empty set.
//!
//! **Migration-window semantics (opt-in).** A function with NO row clause is
//! treated as OPEN (unconstrained), not as the empty/pure row. This is a
//! deliberate, temporary relaxation of spec rule E01 so that every Phase 1–5
//! source — which has no row clauses and freely does IO in helper functions —
//! keeps compiling unchanged (the spec's backwards-compatibility guarantee).
//! You opt a function into effect checking by writing its row: `| {IO}` admits
//! IO, `| {}` forbids all effects. Once the stdlib/examples carry rows, the
//! default can flip to E01 (absent = pure). Mirrors how `@[pure]`/`@[total]`
//! were inert until applied.
//!
//! Builtin rows come from [`crate::builtins::builtin_effect_row`] (§3 catalog);
//! user-function rows come from their declared clause. A call to an unknown name
//! (e.g. a type constructor, a not-yet-resolved symbol) contributes no effects —
//! name resolution reports unknowns; we never invent an effect.
//!
//! **`main` escape hatch (§3):** `main`'s default declared row is "everything",
//! so a top-level program that prints / calls AI without annotating `main`
//! still checks. Concretely, a `main` with NO row clause is treated as allowing
//! every effect; a `main` WITH an explicit clause is held to it like any fn.
//!
//! Row VARIABLES (`...e`) make a function's own declared row open: such a fn is
//! treated as allowing any effect in its body. That openness is sound for the
//! BODY (a forwarded callback can carry anything), but the row variable must be
//! CLOSED at each call site where the callback is a concrete value — otherwise
//! an effect launders through the open row. Rule E03 (higher-order case) is now
//! enforced: when a forwarder invokes one of its parameters (`fn apply(f) { f()
//! }`), at a call `apply(g)` the concrete callback `g`'s effects flow into the
//! caller's required row (see [`invoked_param_indices`] / [`callback_arg_effects`]).
//! A closed-row caller can no longer hide an effect behind a higher-order helper.
//! Handler discharge (E04) is enforced for inline + named handlers. The residual
//! E1312 (an unbound row variable reaching `main`) is moot under the migration
//! escape hatch — `main` admits everything by default — so it is not emitted.
//!
//! Enforcement is intentionally erase-only at runtime: this pass produces
//! diagnostics; codegen and the interpreter ignore rows entirely.

use crate::ast::{Expr, Item, Program};
use crate::error::{E1104, E1310};
use crate::span::Span;
use std::collections::{HashMap, HashSet};

/// One effect-row violation (a leaked effect at a call site).
#[derive(Debug, Clone)]
pub struct EffectError {
    pub code: &'static str,
    pub message: String,
    pub span: Span,
}

/// The allowed effects of a function: a concrete set, or "open" (a row variable
/// or the `main` escape hatch) which admits any effect.
#[derive(Clone)]
enum Allowed {
    Open,
    Set(HashSet<String>),
}

impl Allowed {
    fn admits(&self, eff: &str) -> bool {
        match self {
            Allowed::Open => true,
            Allowed::Set(s) => s.contains(eff),
        }
    }
}

/// Check effect-row subsumption across `program`. Returns one E1310 per call
/// site that performs an effect outside the enclosing function's declared row.
/// Every function body in the program: free `fn`s AND impl-block methods.
///
/// The three passes below each walked `Item::FnDef` only, so an impl method was
/// invisible to all of them: its own declared row was never checked, and its
/// effects never reached a caller. Measured — a method doing `println` under a
/// declared `| {}` row checked clean, and so did a `| {}` free fn calling it.
///
/// This is the same item-walk gap closed for the capability checker in dfab1d6
/// ("checkers walked only Item::FnDef, missing impl-method bodies"); the fix
/// landed there and not in its sibling here.
fn all_fn_defs(program: &Program) -> Vec<&crate::ast::FnDef> {
    let mut out: Vec<&crate::ast::FnDef> = Vec::new();
    for item in &program.items {
        match item {
            Item::FnDef(f) => out.push(f),
            Item::ImplBlock(im) => out.extend(im.methods.iter()),
            _ => {}
        }
    }
    out
}

pub fn check_effects(program: &Program) -> Vec<EffectError> {
    let fns = all_fn_defs(program);
    let has_closed_row = fns.iter().any(|f| {
        f.name != "main"
            && f.effect_row
                .as_ref()
                .is_some_and(|row| row.row_var.is_none())
    });
    let has_verify = fns.iter().any(|f| f.verify.is_some());
    if !has_closed_row && !has_verify {
        return Vec::new();
    }

    // fn name → its declared concrete effect set (independent of openness).
    let mut declared: HashMap<String, HashSet<String>> = HashMap::with_capacity(fns.len());
    // fn name → whether its row is open (a row variable present).
    let mut open: HashMap<String, bool> = HashMap::with_capacity(fns.len());
    for &f in &fns {
        let (set, is_open) = match &f.effect_row {
            Some(row) => (row.effects.iter().cloned().collect(), row.row_var.is_some()),
            None => (HashSet::new(), false),
        };
        declared.insert(f.name.clone(), set);
        open.insert(f.name.clone(), is_open);
    }

    // CAP-1: what each `@[verify]` predicate reaches when its fn returns —
    // the reach walker's own traversal (helpers, refinement hooks, methods,
    // native and turbofish calls), not this module's body walk.
    let verify = crate::capabilities::verify_predicate_reaches(program);

    // INFERRED effects per fn: the transitive closure of effects a call to it
    // actually performs — its body's direct builtin effects ∪ the inferred
    // effects of every fn it calls. This closes the transitive-laundering hole:
    // a fn declaring `| {}` that calls an UN-annotated helper which does IO must
    // still be flagged, because the helper's inferred set includes IO even
    // though its DECLARED row is empty/open. A fn's OWN declared row does not cap
    // its inferred set (we infer what it does, then separately check that
    // against what it declared). Computed to a fixpoint over the call graph.
    let inferred = infer_effects(program, &verify);

    // E03 (higher-order): which params each fn invokes as a callback, so a call
    // site forwarding a concrete effectful fn into that slot flows its effects to
    // the caller's required row (closing the row variable at the call).
    let invoked = invoked_param_indices(program);

    let mut errors = Vec::new();
    for (f, reach) in &verify {
        let allowed = allowed_of(f, &declared, &open);
        check_verify_predicate(f, reach, &allowed, &mut errors);
    }
    for f in all_fn_defs(program) {
        let allowed = allowed_of(f, &declared, &open);

        // Consistency: a `@[contained(...)]` spec GRANTS capabilities that imply
        // effects (net→Net, fs/exec→IO — the §4 bridge). If the fn ALSO declares
        // a closed effect row, that row must include those implied effects —
        // otherwise the two annotations contradict (the cap grants Net while the
        // row claims the fn performs no Net). Flag the missing effect as E1310
        // (the declared row is too small for what its capabilities permit). A fn
        // with no row, or an open row, is unconstrained and not checked here.
        if let (Some(spec), Allowed::Set(declared_set)) = (&f.contained, &allowed) {
            for eff in contained_effect_row(spec) {
                if !declared_set.contains(&eff) {
                    errors.push(EffectError {
                        code: E1310,
                        message: format!(
                            "`{}` is `@[contained]` with a capability that grants effect `{eff}`, \
                             but its declared effect row does not include `{eff}` — the row \
                             contradicts the granted capability (add `{eff}` to the row, or \
                             remove the capability that grants it)",
                            f.name
                        ),
                        span: Span::dummy(),
                    });
                }
            }
        }

        // Open callers can never leak — skip the walk entirely.
        if matches!(allowed, Allowed::Open) {
            continue;
        }
        check_expr(
            &f.body,
            &f.name,
            &allowed,
            &HashSet::new(),
            &inferred,
            &invoked,
            &mut errors,
        );
    }
    errors
}

/// The caller's allowed effects. Three ways to be Open (unconstrained):
/// 1. no row clause at all (migration window — opt-in; see module docs),
/// 2. `main` (the top-level escape hatch — admits everything),
/// 3. an open row variable `...e`.
///
/// Otherwise the caller is held to its declared concrete set.
fn allowed_of(
    f: &crate::ast::FnDef,
    declared: &HashMap<String, HashSet<String>>,
    open: &HashMap<String, bool>,
) -> Allowed {
    let is_open =
        f.effect_row.is_none() || f.name == "main" || open.get(&f.name).copied().unwrap_or(false);
    if is_open {
        Allowed::Open
    } else {
        Allowed::Set(declared.get(&f.name).cloned().unwrap_or_default())
    }
}

/// The effect-row effects in a reach: `Exec` is the capability split of
/// `IO` (`Reach::note`), not a row effect — `IO` is already there with it.
fn row_effects(reach: &crate::capabilities::Reach) -> impl Iterator<Item = &str> {
    reach
        .effects
        .iter()
        .map(String::as_str)
        .filter(|e| *e != "Exec")
}

/// CAP-1 (Q1 a2): what a call reached from a `@[verify]` predicate performs
/// beyond reading the clock, or `None` for a clock read (`now_ms`, `now_ns`,
/// `temporal_now`, `temporal_new`, `temporal_is_valid`). `sleep_ms` carries
/// the same `Time` row but waits, so it is refused; so is any native call
/// and any builtin with a host capability.
fn verify_predicate_offence(name: &str) -> Option<String> {
    let effects: Vec<String> = if let Some((m, _f)) = crate::native::resolve_call(name) {
        m.effects.iter().map(|e| e.to_string()).collect()
    } else {
        let row = crate::builtins::builtin_effect_row(effect_row_name(name));
        let labelled = crate::capabilities::classify_call_paths(name).is_some();
        if name != "sleep_ms" && !labelled && row.iter().all(|e| *e == "Time") {
            return None;
        }
        row.iter().map(|e| e.to_string()).collect()
    };
    Some(if effects.is_empty() {
        "a host capability".to_string()
    } else {
        format!("effect `{}`", effects.join(", "))
    })
}

/// CAP-1: E1104 for every call a `@[verify]` predicate reaches that does more
/// than read the clock (and one for a call nothing can classify), whatever
/// `f`'s row; then E1310 when `f`'s row is closed and does not admit what
/// the predicate does (a clock read is `Time`).
fn check_verify_predicate(
    f: &crate::ast::FnDef,
    reach: &crate::capabilities::Reach,
    allowed: &Allowed,
    errors: &mut Vec<EffectError>,
) {
    let span = f.verify.as_ref().map_or_else(Span::dummy, |v| v.span);
    const ONLY_CLOCK: &str =
        "a postcondition may only read the clock (reads advance a virtual `AXON_CLOCK`)";
    for name in &reach.builtins {
        if let Some(what) = verify_predicate_offence(name) {
            errors.push(EffectError {
                code: E1104,
                message: format!(
                    "`@[verify]` predicate of `{}` reaches `{name}` ({what}) — {ONLY_CLOCK}",
                    f.name
                ),
                span,
            });
        }
    }
    if reach.unknown {
        errors.push(EffectError {
            code: E1104,
            message: format!(
                "`@[verify]` predicate of `{}` reaches a call nothing can classify (a function \
                 named at runtime, a fn value its caller passes in, or inline assembly) — \
                 {ONLY_CLOCK}",
                f.name
            ),
            span,
        });
    }
    if let Allowed::Set(_) = allowed {
        for eff in row_effects(reach) {
            if !allowed.admits(eff) {
                errors.push(EffectError {
                    code: E1310,
                    message: format!(
                        "`@[verify]` predicate of `{}` performs effect `{eff}` when `{}` returns, \
                         but `{}`'s declared effect row does not include `{eff}` (add `{eff}` to \
                         the row)",
                        f.name, f.name, f.name
                    ),
                    span,
                });
            }
        }
    }
}

/// `--effects-strict` mode: emit E1316 deprecation notices for every function
/// annotated with `@[contained(...)]`. Phase 4's `@[contained]` attribute is
/// superseded by the Phase-6 effect-row syntax `fn f() -> T | {IO, Net}`;
/// this pass surfaces migration opportunities when the user asks for strict
/// checking. Severity is "warning" in the caller so that existing programs
/// compile unchanged in normal mode.
pub fn check_contained_strict(program: &Program) -> Vec<EffectError> {
    use crate::error::E1316;
    let mut out = Vec::new();
    for item in &program.items {
        let Item::FnDef(f) = item else { continue };
        let Some(spec) = &f.contained else { continue };
        let row = contained_effect_row(spec);
        let row_str = if row.is_empty() {
            "{}".to_string()
        } else {
            format!("{{{}}}", row.join(", "))
        };
        out.push(EffectError {
            code: E1316,
            message: format!(
                "`{}` uses `@[contained(...)]`, which is deprecated in favour of the \
                 Phase-6 effect-row syntax; migrate to `fn {}(...) -> T | {row_str} {{ … }}`",
                f.name, f.name
            ),
            span: Span::dummy(),
        });
    }
    out
}

/// Compute each function's inferred (transitive) effect set to a fixpoint. A
/// fn's effects are the builtin effects of every call in its body plus the
/// inferred effects of every user-fn it calls, propagated until no set grows,
/// so effects travel up the call graph through arbitrarily long helper chains
/// (recursion converges because sets only grow and the effect universe is
/// finite). This is what subsumption is checked against — not the declared row —
/// so an effect cannot be laundered through an un-annotated intermediary.
fn infer_effects(
    program: &Program,
    verify: &[(&crate::ast::FnDef, crate::capabilities::Reach)],
) -> HashMap<String, HashSet<String>> {
    let fns: Vec<&crate::ast::FnDef> = all_fn_defs(program);
    // Seed each fn with its DECLARED concrete effects: a declared row is a
    // promise the fn may perform those effects (e.g. a `| {Net}` stub whose body
    // is still `{ 0 }`), so callers must honour them even before the body does.
    let mut seed: HashMap<String, HashSet<String>> = fns
        .iter()
        .map(|f| {
            let mut seed: HashSet<String> = f
                .effect_row
                .as_ref()
                .map(|r| r.effects.iter().cloned().collect())
                .unwrap_or_default();
            // §4: a `@[contained]` capability spec also DECLARES effects — the
            // capabilities it grants imply the rows it may exercise. This lets
            // the effect checker see through a contained helper just like a
            // row-annotated one (one unified effect/capability model).
            if let Some(spec) = &f.contained {
                for eff in contained_effect_row(spec) {
                    seed.insert(eff);
                }
            }
            (f.name.clone(), seed)
        })
        .collect();
    // CAP-1: a fn's `@[verify]` predicate runs whenever the fn returns, so
    // what it reaches (after E1104, a clock read: `Time`) is an effect of a
    // call to the fn, and its callers inherit it.
    for (f, reach) in verify {
        seed.entry(f.name.clone())
            .or_default()
            .extend(row_effects(reach).map(str::to_string));
    }
    // R13: native `M::fn` calls contribute module `M`'s effects.
    propagate_effects(&fns, seed, true)
}

/// Per-fn set of builtin effects each function ACTUALLY performs, directly or
/// transitively — computed by walking bodies for real `builtin_effect_row` hits
/// and propagating across the call graph to a fixpoint. Unlike [`infer_effects`]
/// this does NOT seed declared rows or `@[contained]` specs: a `fn fetch() ->
/// i64 | {Net} { len(url) }` performs NO Net builtin, so it contributes nothing
/// here even though it DECLARES `{Net}`. This matches exactly what the
/// interpreter's handler interception fires on at runtime (a builtin carrying
/// the effect), which is what codegen must agree with — so it is the right basis
/// for deciding whether a handler genuinely intercepts something.
pub fn transitive_builtin_effects(program: &Program) -> HashMap<String, HashSet<String>> {
    let fns: Vec<&crate::ast::FnDef> = program
        .items
        .iter()
        .filter_map(|it| match it {
            Item::FnDef(f) => Some(f),
            _ => None,
        })
        .collect();
    // Start empty (NO declared-row / contained seed) — only real operations.
    let seed = fns
        .iter()
        .map(|f| (f.name.clone(), HashSet::new()))
        .collect();
    propagate_effects(&fns, seed, false)
}

/// The effect-propagation fixpoint shared by [`infer_effects`] and
/// [`transitive_builtin_effects`].
///
/// `sets` maps every fn name to its seed; the result maps the same names to
/// the least superset of the seeds closed under "a fn performs every effect of
/// every call in its body that no enclosing handler discharges": a builtin's
/// row, a native module's effects (when `native`), and the current set of any
/// called name that is a key of `sets`. Fns sharing a name (a method and a free
/// fn) share one set, which over-approximates.
///
/// Each body is walked ONCE, into the deduplicated `(callee, handled)` edges
/// of [`collect_calls`]; the fixpoint then runs over those edges with a
/// worklist that revisits a fn only when a callee's set grew. It used to
/// re-walk every body — allocating a `(String, HashSet)` per identifier and
/// scanning `BUILTINS` linearly for each — once per round of a round-robin
/// loop, which made this the costliest front-end pass on a large program
/// (AX-36). The result is the same least fixpoint.
fn propagate_effects(
    fns: &[&crate::ast::FnDef],
    sets: HashMap<String, HashSet<String>>,
    native: bool,
) -> HashMap<String, HashSet<String>> {
    let (names, mut sets): (Vec<String>, Vec<HashSet<String>>) = sets.into_iter().unzip();
    let slot_of: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();

    struct Summary {
        /// The slot this fn's effects accumulate into.
        slot: usize,
        /// Effects performed by builtin / native calls, minus handled ones.
        direct: HashSet<String>,
        /// `(callee slot, handled-context index)`, deduplicated.
        edges: Vec<(usize, usize)>,
        /// Effects discharged by enclosing handlers, per context (0 = none).
        handled: Vec<HashSet<String>>,
    }

    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); names.len()];
    let summaries: Vec<Summary> = fns
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut handled = vec![HashSet::new()];
            let mut calls: Vec<(&str, usize)> = Vec::new();
            collect_calls(&f.body, 0, &mut handled, &mut calls);
            calls.sort_unstable();
            calls.dedup();
            let mut direct = HashSet::new();
            let mut edges = Vec::new();
            for &(name, ctx) in &calls {
                let h = &handled[ctx];
                for eff in crate::builtins::builtin_effect_row(effect_row_name(name)) {
                    if !h.contains(*eff) {
                        direct.insert((*eff).to_string());
                    }
                }
                if native {
                    if let Some((m, _f)) = crate::native::resolve_call(name) {
                        for eff in m.effects {
                            if !h.contains(*eff) {
                                direct.insert((*eff).to_string());
                            }
                        }
                    }
                }
                if let Some(&s) = slot_of.get(name) {
                    edges.push((s, ctx));
                    if callers[s].last() != Some(&i) {
                        callers[s].push(i);
                    }
                }
            }
            Summary {
                slot: slot_of[f.name.as_str()],
                direct,
                edges,
                handled,
            }
        })
        .collect();

    let mut queued = vec![true; summaries.len()];
    let mut work: std::collections::VecDeque<usize> = (0..summaries.len()).collect();
    while let Some(i) = work.pop_front() {
        queued[i] = false;
        let s = &summaries[i];
        let mut acc = s.direct.clone();
        for &(callee, ctx) in &s.edges {
            let h = &s.handled[ctx];
            for eff in &sets[callee] {
                if !h.contains(eff) {
                    acc.insert(eff.clone());
                }
            }
        }
        let cur = &mut sets[s.slot];
        let before = cur.len();
        cur.extend(acc);
        if cur.len() != before {
            for &c in &callers[s.slot] {
                if !queued[c] {
                    queued[c] = true;
                    work.push_back(c);
                }
            }
        }
    }
    names.into_iter().zip(sets).collect()
}

/// §4: derive the effect row a `@[contained(...)]` spec declares. The granted
/// capabilities imply the effects the function may perform: filesystem
/// read/write and process exec are forms of `IO`; a network allowlist grants
/// `Net`. A `never:`-only spec grants nothing. This is the bridge that lets the
/// Phase-4 capability sandbox participate in the Phase-6 effect model — a
/// contained fn contributes these effects to its callers' inferred sets.
fn contained_effect_row(spec: &crate::ast::ContainedSpec) -> Vec<String> {
    let mut effs = Vec::new();
    if !spec.fs_read.is_empty() || !spec.fs_write.is_empty() || spec.exec_allowed {
        effs.push("IO".to_string());
    }
    if !spec.net_allow.is_empty() {
        effs.push("Net".to_string());
    }
    effs
}

/// The effects an INLINE handler discharges: the effect name of each `on E(p)`
/// arm. A `return(...)` arm has an empty effect name and discharges nothing. A
/// NAMED handler (`with retry { … }`) discharges nothing here — its definition
/// is not resolved yet (a later slice), and assuming it handles an effect would
/// be unsound (it would reopen a laundering hole). E04 discharge therefore
/// applies only to inline handlers, where the handled set is syntactically
/// present on the arms.
fn handler_discharges(handler: &crate::ast::HandlerExpr) -> HashSet<String> {
    let mut h = HashSet::new();
    if let crate::ast::HandlerExpr::Inline { arms, .. } = handler {
        for arm in arms {
            if !arm.effect.is_empty() {
                h.insert(arm.effect.clone());
            }
        }
    }
    h
}

/// Program-aware: flags whether a `with handler { … } { body }` genuinely
/// intercepts an effect — including TRANSITIVE interception, a handled effect
/// performed by a builtin reached through a user-fn call in the body, which the
/// interpreter intercepts dynamically but codegen cannot lower. Pass the result
/// of [`transitive_builtin_effects`] so a `with handler { on IO => … } { f() }`
/// where `f` (or anything it calls) actually performs an IO builtin is detected.
/// Codegen uses THIS so it refuses (E0910) the indirect case instead of erasing
/// the handler and silently miscompiling. Uses ACTUAL builtin operations (not
/// declared rows), so a handler wrapping a synthetic-row fn that performs no
/// real builtin (e.g. `fetch | {Net}` whose body is `len`) is still inert.
pub fn handler_intercepts_effect(
    transitive: &HashMap<String, HashSet<String>>,
    handler: &crate::ast::HandlerExpr,
    body: &Expr,
) -> bool {
    handler_intercepts_effect_impl(handler, body, Some(transitive))
}

fn handler_intercepts_effect_impl(
    handler: &crate::ast::HandlerExpr,
    body: &Expr,
    transitive: Option<&HashMap<String, HashSet<String>>>,
) -> bool {
    let discharged = handler_discharges(handler);
    if discharged.is_empty() {
        return false;
    }
    fn body_hits(
        e: &Expr,
        discharged: &HashSet<String>,
        transitive: Option<&HashMap<String, HashSet<String>>>,
    ) -> bool {
        if let Expr::Call { callee, .. } = e {
            match callee.as_ref() {
                Expr::Ident(name) => {
                    // Direct builtin carrying a handled effect.
                    if crate::builtins::builtin_effect_row(name)
                        .iter()
                        .any(|eff| discharged.contains(*eff))
                    {
                        return true;
                    }
                    // Transitive: a user fn whose actual builtin effects (directly
                    // or via its own callees) include a handled effect. Closes the
                    // indirect-interception hole — the interpreter discharges
                    // these, so codegen must not silently erase them.
                    if let Some(t) = transitive {
                        if let Some(set) = t.get(name) {
                            if set.iter().any(|eff| discharged.contains(eff)) {
                                return true;
                            }
                        } else if !crate::builtins::is_known_builtin(name) {
                            // An Ident callee that is NEITHER a known user fn NOR a
                            // builtin = a call to a LOCAL holding a closure. Its
                            // body's effects are not statically tracked, so it
                            // could perform a handled effect that the interpreter
                            // would discharge. Conservatively refuse (codegen
                            // can't lower it). Over-refusal is safe — never
                            // silent-wrong. (Only in the program-aware codegen
                            // path; the interp-side `transitive: None` callers
                            // don't gate codegen.)
                            return true;
                        }
                    }
                }
                // A non-Ident callee (e.g. `make_fn()()`, an indirect/closure
                // call) is also statically opaque — same conservative refusal.
                _ if transitive.is_some() => return true,
                _ => {}
            }
        }
        // A method call under a handler is likewise opaque to this static check
        // (the receiver's method body isn't followed here); conservatively refuse
        // in the codegen path so an effectful method can't be silently erased.
        if transitive.is_some() && matches!(e, Expr::MethodCall { .. }) {
            return true;
        }
        // A nested `with` that re-handles the same effect shadows it for its own
        // body; conservatively we still recurse (a false positive only makes
        // codegen refuse a program it could erase — safe, never silent-wrong).
        let mut hit = false;
        for_each_child(e, &mut |c| {
            if !hit {
                hit = body_hits(c, discharged, transitive);
            }
        });
        hit
    }
    body_hits(body, &discharged, transitive)
}

/// Is this `with handler { … } { body }` in the NARROW subset native codegen can
/// lower to straight-line IR (no continuation runtime)? Requires all of:
/// (1) inline handler with NO `return(v)` arm (the value-rewrite case is
/// deferred); (2) every arm is tail-resumptive — its body is exactly a
/// `resume(<expr>)` call, so `resume(v)` means "the intercepted op yields v and
/// the body continues", emittable as the call's result with no control flow; and
/// (3) the body intercepts ONLY direct builtins (no indirect / closure / method /
/// user-fn interception — those need the dynamic mechanism and stay E0910-refused
/// by `handler_intercepts_effect`). Anything outside this returns false, so
/// codegen keeps refusing it (E0910) and never miscompiles; a false negative just
/// means the program runs under the interpreter instead of building natively.
pub fn handler_is_tail_resumptive_lowerable(
    handler: &crate::ast::HandlerExpr,
    body: &Expr,
) -> bool {
    let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler else {
        return false;
    };
    if return_arm.is_some() || arms.is_empty() {
        return false;
    }
    // Every arm body must be a single tail `resume(<expr>)`, AND must NOT
    // reference the arm's payload binding. Codegen does not bind the intercepted
    // operation's payload (the builtin's args), so an arm that uses `p` would
    // read garbage natively while the interpreter binds it (e.g. `resume(p+100)`
    // panics in interp on the args tuple but computed a wrong value natively).
    // Excluding payload-referencing arms keeps the lowering byte-exact; they stay
    // E0910-refused.
    for arm in arms {
        if !is_tail_resume(&arm.body) {
            return false;
        }
        let mut bound = Vec::new();
        collect_pattern_names(&arm.binding, &mut bound);
        if expr_references_any(&arm.body, &bound) {
            return false;
        }
    }
    // The body must intercept only DIRECT builtins (no opaque user-fn / closure
    // / method / indirect calls — those stay E0910-refused).
    let discharged = handler_discharges(handler);
    if body_has_nonbuiltin_call(body, &discharged) {
        return false;
    }
    // Every HANDLED builtin in the body must return i64 or Unit. Codegen
    // substitutes the call with an i64 `resume` value, so a builtin returning a
    // richer type (e.g. `ai_complete -> Result<str,str>`) would get an i64 where
    // its real result is expected — a type/parity divergence. Refuse those.
    !body_has_handled_builtin_with_nonscalar_ret(body, &discharged)
}

/// True if `body` calls a builtin whose effect row intersects `discharged` and
/// whose declared return type is NOT `i64`/`()` — i.e. a handled builtin codegen
/// can't substitute with an i64 resume value byte-exactly.
fn body_has_handled_builtin_with_nonscalar_ret(body: &Expr, discharged: &HashSet<String>) -> bool {
    fn walk(e: &Expr, discharged: &HashSet<String>) -> bool {
        if let Expr::Call { callee, .. } = e {
            if let Expr::Ident(name) = callee.as_ref() {
                let handled = crate::builtins::builtin_effect_row(name)
                    .iter()
                    .any(|eff| discharged.contains(*eff));
                if handled {
                    match crate::builtins::builtin_ret(name) {
                        Some("i64") | Some("()") => {}
                        _ => return true,
                    }
                }
            }
        }
        let mut hit = false;
        for_each_child(e, &mut |c| {
            if !hit {
                hit = walk(c, discharged);
            }
        });
        hit
    }
    walk(body, discharged)
}

/// True iff `e` is exactly a `resume(<expr>)` call (or bare `resume()`), i.e. a
/// tail-resumptive arm body.
/// Phase 6 (multi-shot): is this handler arm body the bare tail-resume shape
/// `resume(<expr>)` — the single-shot fast path the interpreter and native
/// codegen both lower in place (no continuation reification)? A body that does
/// anything else (binds the resume result, resumes more than once, or aborts) is
/// the general/multi-shot path. Shared so the interpreter's `run_handler_arm`
/// and the codegen lowerability check agree on the boundary.
pub fn arm_is_bare_tail_resume(arm_body: &Expr) -> bool {
    is_tail_resume(arm_body)
}

fn is_tail_resume(e: &Expr) -> bool {
    matches!(e, Expr::Call { callee, .. }
        if matches!(callee.as_ref(), Expr::Ident(n) if n == "resume"))
}

/// Collect the identifier names a pattern binds (for the payload-reference check).
fn collect_pattern_names(p: &crate::ast::Pattern, out: &mut Vec<String>) {
    use crate::ast::Pattern;
    match p {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Some(inner) | Pattern::Ok(inner) | Pattern::Err(inner) => {
            collect_pattern_names(inner, out)
        }
        Pattern::Struct { fields, .. } => {
            for (_, fp) in fields {
                collect_pattern_names(fp, out);
            }
        }
        Pattern::Tuple(ps) => {
            for fp in ps {
                collect_pattern_names(fp, out);
            }
        }
        Pattern::Wildcard | Pattern::Literal(_) | Pattern::None => {}
    }
}

/// True if `e` references any identifier in `names` (an `Expr::Ident` match).
fn expr_references_any(e: &Expr, names: &[String]) -> bool {
    if let Expr::Ident(n) = e {
        if names.iter().any(|b| b == n) {
            return true;
        }
    }
    let mut hit = false;
    for_each_child(e, &mut |c| {
        if !hit {
            hit = expr_references_any(c, names);
        }
    });
    hit
}

/// Walk `body`: return true if it contains any call that is NOT a direct builtin
/// — a named user fn, a closure/local call, an indirect callee, or a method
/// call. Such a call could perform a handled effect through a path codegen can't
/// lower, so its presence disqualifies the whole handler from lowering. (Builtin
/// calls — handled or not — are fine; the handled ones get intercepted inline,
/// the rest emit normally.) `resume` calls are arm-internal, not in the body.
fn body_has_nonbuiltin_call(body: &Expr, _discharged: &HashSet<String>) -> bool {
    fn walk(e: &Expr) -> bool {
        let opaque = match e {
            Expr::Call { callee, .. } => match callee.as_ref() {
                Expr::Ident(name) => !crate::builtins::is_known_builtin(name),
                _ => true,
            },
            Expr::MethodCall { .. } => true,
            _ => false,
        };
        if opaque {
            return true;
        }
        let mut hit = false;
        for_each_child(e, &mut |c| {
            if !hit {
                hit = walk(c);
            }
        });
        hit
    }
    walk(body)
}

/// Collect every name `e` calls, each paired with the index (into `handled`)
/// of the set of effects discharged by the inline handlers wrapping that call
/// site. `ctx` is the context of `e` itself; `handled[0]` is the empty set.
/// Entering a `with handler { body }` pushes a new context (the enclosing one
/// plus the handler's discharged effects) for the body; the handler's ARMS keep
/// the enclosing context. The per-effect filtering against the context happens
/// in [`propagate_effects`], which has the builtin rows and inferred sets — a
/// call performing a mix of handled and un-handled effects still leaks the
/// un-handled ones (E04).
///
/// Names are borrowed from the AST, so a walk allocates only the output vector
/// and one set per handler (AX-36).
fn collect_calls<'a>(
    e: &'a Expr,
    ctx: usize,
    handled: &mut Vec<HashSet<String>>,
    out: &mut Vec<(&'a str, usize)>,
) {
    // AX-25: a user fn named as a VALUE (`let g = f`, `[f, h]`, `mk(f)`) can be
    // called later through that value, out of sight of this syntactic walk, so
    // the reference counts as a call to it — over-approximating, which errs
    // toward flagging rather than toward silence. A plain-ident CALLEE is also
    // reached here (`for_each_child` visits it); pushing it a second time is
    // harmless, every consumer folds these into sets. Builtins are excluded:
    // the resolver refuses them in value position, so an `Ident` that spells a
    // builtin's name here is a local shadowing it, not the builtin.
    if let Expr::Ident(name) = e {
        if !crate::builtins::is_known_builtin(name) {
            out.push((name, ctx));
        }
        return;
    }
    if let Expr::Call { callee, .. } = e {
        match callee.as_ref() {
            Expr::Ident(name) => out.push((name, ctx)),
            // R13: a native `M::fn(...)` call — record the qualified name so the
            // effect-inference fixpoint attributes module `M`'s effects to the
            // caller (resolved by `callee_effects` / `infer_effects`). The
            // turbofish `ai_extract::<T>(...)` has the same callee shape; its row
            // is looked up through `effect_row_name` (CAP-4).
            Expr::StructLit { name, fields }
                if fields.is_empty()
                    && (crate::native::is_native_call(name) || effect_row_name(name) != name) =>
            {
                out.push((name, ctx))
            }
            _ => {}
        }
    }
    // A METHOD call is a call too. `for_each_child` walks a `MethodCall`'s
    // receiver and arguments but never treated the method NAME as an edge, so a
    // `| {}` fn calling `b.go()` inherited nothing from `go` — the effect
    // checker's version of the item-walk gap already closed for the capability
    // checker (dfab1d6). Methods live in a name-keyed map alongside free fns, so
    // a method sharing a free fn's name merges their effects; merging
    // OVER-approximates, which errs toward flagging rather than toward silence.
    if let Expr::MethodCall { method, .. } = e {
        out.push((method, ctx));
    }
    if let Expr::WithHandler { handler, body } = e {
        // Body sees the handler's discharged effects added to the context.
        let mut inner = handled[ctx].clone();
        inner.extend(handler_discharges(handler));
        handled.push(inner);
        let inner_ctx = handled.len() - 1;
        collect_calls(body, inner_ctx, handled, out);
        // Handler ARM bodies are checked with the ORIGINAL context — an arm does
        // not discharge its own effects (an `on Net` arm that logs via IO still
        // performs IO against the enclosing row).
        if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
            for arm in arms {
                collect_calls(&arm.body, ctx, handled, out);
            }
            if let Some(ra) = return_arm {
                collect_calls(&ra.body, ctx, handled, out);
            }
        }
        return;
    }
    for_each_child(e, &mut |child| collect_calls(child, ctx, handled, out));
}

/// R7c §6 — collect every directly-called *builtin* name reachable in the
/// program's function bodies (the syntactic call set, walking the full AST via
/// [`for_each_child`]). Used by the `--host browser` build gate to refuse a
/// browser bundle that reaches a browser-incompatible builtin (E0911) before any
/// codegen/link. Only bare `Expr::Ident` callees that are known builtins are
/// reported — user fn calls are followed transitively because their *bodies* are
/// walked too (every `FnDef` body is scanned), so a builtin reached via a helper
/// is still caught (no laundering past one hop, matching the transitive posture
/// of the effect/capability walkers).
pub fn collect_called_builtin_names(program: &Program) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let mut walk = |e: &Expr| {
        let mut handled = vec![HashSet::new()];
        let mut names: Vec<(&str, usize)> = Vec::new();
        collect_calls(e, 0, &mut handled, &mut names);
        for (name, _) in names {
            if crate::builtins::is_known_builtin(name) {
                out.insert(name.to_string());
            }
        }
    };
    for item in &program.items {
        match item {
            Item::FnDef(f) => walk(&f.body),
            Item::ImplBlock(im) => {
                for m in &im.methods {
                    walk(&m.body);
                }
            }
            _ => {}
        }
    }
    out
}

/// Phase 6 §2 E03 (row-variable closing, higher-order case): map each function
/// to the indices of the parameters it *invokes* as a callback — a param `f`
/// that appears as the callee of a `Call` in the body (`f(...)`). Such a fn is a
/// *forwarder*: it performs whatever effects the function passed for `f` performs
/// (its row is row-polymorphic over the callback, the `...e` in `map<A,B,e>`).
///
/// This is what makes the conservative "open row admits anything" precise at the
/// only place it can be: the CALL SITE, where the callback is a concrete value.
/// At `forwarder(g)`, `g`'s effects flow into the caller's required row (see
/// [`callback_arg_effects`]). Closed-world at the call, exactly per §5.2.
fn invoked_param_indices(program: &Program) -> HashMap<String, Vec<usize>> {
    let mut out = HashMap::new();
    for item in &program.items {
        let Item::FnDef(f) = item else { continue };
        // Map this fn's param names → positional index.
        let idx_of: HashMap<&str, usize> = f
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), i))
            .collect();
        let mut invoked = Vec::new();
        collect_invoked_params(&f.body, &idx_of, &mut invoked);
        invoked.sort_unstable();
        invoked.dedup();
        if !invoked.is_empty() {
            out.insert(f.name.clone(), invoked);
        }
    }
    out
}

/// Walk `e` collecting the positional indices of any parameter invoked as a
/// callback (`param(...)` where `param` is one of `idx_of`'s names). Only a bare
/// `Expr::Ident` callee that resolves to a param counts — a call to a same-named
/// global is not a callback (params shadow, and resolver already separated them
/// for binding; here a param name calling itself is the higher-order case we want).
fn collect_invoked_params(e: &Expr, idx_of: &HashMap<&str, usize>, out: &mut Vec<usize>) {
    if let Expr::Call { callee, .. } = e {
        if let Expr::Ident(name) = callee.as_ref() {
            if let Some(&i) = idx_of.get(name.as_str()) {
                out.push(i);
            }
        }
    }
    for_each_child(e, &mut |c| collect_invoked_params(c, idx_of, out));
}

/// The effects that flow into the CALLER at a call site `callee(args…)` because
/// `callee` is a forwarder that invokes one or more of its parameters: for each
/// invoked slot, the effects of the concrete function passed there. A callback
/// arg that is a bare `Ident` naming a known builtin or user fn contributes that
/// function's effects; a non-Ident arg (a lambda literal, a complex expr) is not
/// resolved here (conservative — its effects, if any, surface where the lambda
/// body is checked, or stay open). This is additive: it only ever ADDS effects,
/// so it can never suppress an existing diagnostic — only surface a laundered one.
fn callback_arg_effects(
    callee: &str,
    args: &[Expr],
    invoked: &HashMap<String, Vec<usize>>,
    inferred: &HashMap<String, HashSet<String>>,
) -> HashSet<String> {
    let mut extra = HashSet::new();
    let Some(idxs) = invoked.get(callee) else {
        return extra;
    };
    for &i in idxs {
        if let Some(Expr::Ident(g)) = args.get(i) {
            for eff in callee_effects(g, inferred) {
                extra.insert(eff);
            }
        }
    }
    extra
}

/// The effect-table name a callee's row is listed under. The turbofish
/// `ai_extract::<T>(p)` (a `StructLit` callee, `parser.rs`
/// `parse_ai_extract_turbofish`) is a synthetic name no table lists by its
/// spelling; its row is its runtime target's (`builtins::ai_extract_target`,
/// the mapping the interpreter dispatches through). An out-of-set T is E1304
/// at check, and is still a model call, so it takes the `i64` target's row.
/// Shared by the effect checker and the capability reach walker
/// (`Reach::note`).
pub(crate) fn effect_row_name(callee: &str) -> &str {
    match crate::builtins::ai_extract_turbofish_type(callee) {
        Some(t) => crate::builtins::ai_extract_target(t).unwrap_or("ai_extract_i64"),
        None => callee,
    }
}

/// The effects a call to `callee` performs: the builtin catalog row, or the
/// callee's INFERRED (transitive) effect set, or nothing for an unknown name.
fn callee_effects(callee: &str, inferred: &HashMap<String, HashSet<String>>) -> Vec<String> {
    let builtin = crate::builtins::builtin_effect_row(effect_row_name(callee));
    if !builtin.is_empty() {
        return builtin.iter().map(|s| s.to_string()).collect();
    }
    // R13: a native `M::fn` call carries module `M`'s declared effects.
    if let Some((m, _f)) = crate::native::resolve_call(callee) {
        return m.effects.iter().map(|s| s.to_string()).collect();
    }
    if let Some(set) = inferred.get(callee) {
        return set.iter().cloned().collect();
    }
    Vec::new()
}

#[allow(clippy::too_many_arguments)]
fn check_expr(
    e: &Expr,
    caller: &str,
    allowed: &Allowed,
    handled: &HashSet<String>,
    inferred: &HashMap<String, HashSet<String>>,
    invoked: &HashMap<String, Vec<usize>>,
    errors: &mut Vec<EffectError>,
) {
    // A method call reaches its body exactly the way a plain call does. This arm
    // was absent, so `b.go()` from a `| {}` fn reported nothing even once `go`'s
    // effects were inferred — the inference saw it and the REPORTER did not,
    // which is the same split this repo has hit before (a fix landing in one
    // consumer while the acting one keeps the old shape).
    if let Expr::MethodCall { method, .. } = e {
        for eff in callee_effects(method, inferred) {
            if !allowed.admits(&eff) && !handled.contains(&eff) {
                errors.push(EffectError {
                    code: crate::error::E1310,
                    message: format!(
                        "`{caller}` calls `{method}`, which performs effect `{eff}`, \
                         but `{caller}`'s effect row does not include it"
                    ),
                    span: Span::dummy(),
                });
            }
        }
    }
    if let Expr::Call { callee, args, .. } = e {
        if let Expr::Ident(name) = callee.as_ref() {
            // The callee's INFERRED (transitive) effects — so an effect a helper
            // performs is attributed to it even if its declared row is empty/open
            // (no laundering through un-annotated intermediaries). Builtins use
            // their catalog row directly.
            for eff in callee_effects(name, inferred) {
                // E04: an effect discharged by an enclosing inline handler is
                // not a leak — the handler intercepts it here.
                if !allowed.admits(&eff) && !handled.contains(&eff) {
                    errors.push(EffectError {
                        code: E1310,
                        message: format!(
                            "`{caller}` calls `{name}`, which performs effect `{eff}`, \
                             but `{caller}`'s declared effect row does not include `{eff}` \
                             (add `{eff}` to the row, or handle the effect)"
                        ),
                        // Phase-6 Expr nodes carry no span yet, so the
                        // diagnostic is whole-file; the message names both fns
                        // and the effect, which is enough to locate it. A future
                        // slice can thread call-site spans through.
                        span: Span::dummy(),
                    });
                }
            }
            // E03 (higher-order): if `name` is a forwarder that invokes one of
            // its params, the concrete callback passed here carries its own
            // effects INTO this caller — the row variable `...e` closed at the
            // call. Flag any such effect the caller's closed row doesn't admit,
            // so an effect can't be laundered through `map`/`apply`-style helpers.
            for eff in callback_arg_effects(name, args, invoked, inferred) {
                if !allowed.admits(&eff) && !handled.contains(&eff) {
                    errors.push(EffectError {
                        code: E1310,
                        message: format!(
                            "`{caller}` calls `{name}` with a callback that performs effect \
                             `{eff}`, but `{caller}`'s declared effect row does not include \
                             `{eff}` — the effect is forwarded through `{name}`'s row variable \
                             (add `{eff}` to the row, or handle the effect)"
                        ),
                        span: Span::dummy(),
                    });
                }
            }
            // Recurse by hand: the plain-ident callee is a CALL, already
            // reported above, not a value reference; and a bare fn name passed
            // in a slot the forwarder invokes is exactly what E03 just reported.
            // Every other argument is walked, so a fn named as a value there is
            // caught by the `Ident` arm below.
            let e03_slots = invoked.get(name);
            for (i, a) in args.iter().enumerate() {
                let e03_covered =
                    matches!(a, Expr::Ident(_)) && e03_slots.is_some_and(|s| s.contains(&i));
                if !e03_covered {
                    check_expr(a, caller, allowed, handled, inferred, invoked, errors);
                }
            }
            return;
        } else if let Expr::StructLit { name, fields } = callee.as_ref() {
            // R13: a native `M::fn(...)` call contributes module `M`'s declared
            // effects (e.g. gfx → IO) to the caller's required row — an
            // un-annotated/closed-row caller that does not admit them is E1310
            // (the Phase-6 effect bridge, no new mechanism).
            if fields.is_empty() {
                if let Some((m, _f)) = crate::native::resolve_call(name) {
                    for eff in m.effects {
                        if !allowed.admits(eff) && !handled.contains(*eff) {
                            errors.push(EffectError {
                                code: E1310,
                                message: format!(
                                    "`{caller}` calls `{name}` (native module `{}`), which \
                                     performs effect `{eff}`, but `{caller}`'s declared effect \
                                     row does not include `{eff}` (add `{eff}` to the row)",
                                    m.name
                                ),
                                span: Span::dummy(),
                            });
                        }
                    }
                } else {
                    // CAP-4 (F4): the turbofish `ai_extract::<T>(p)` performs
                    // its builtin row exactly as the Ident arm's callee does.
                    for eff in crate::builtins::builtin_effect_row(effect_row_name(name)) {
                        if !allowed.admits(eff) && !handled.contains(*eff) {
                            errors.push(EffectError {
                                code: E1310,
                                message: format!(
                                    "`{caller}` calls `{name}`, which performs effect `{eff}`, \
                                     but `{caller}`'s declared effect row does not include \
                                     `{eff}` (add `{eff}` to the row, or handle the effect)"
                                ),
                                span: Span::dummy(),
                            });
                        }
                    }
                }
            }
        }
    }
    // AX-25: a user fn named as a VALUE (`let g = f`, `[f, h]`) may be called
    // through that value anywhere, so referencing it counts as calling it — the
    // same rule `collect_calls` applies for inference. Builtins cannot
    // be values (resolver E0306), so a builtin-named `Ident` is a local.
    if let Expr::Ident(name) = e {
        if !crate::builtins::is_known_builtin(name) && inferred.contains_key(name) {
            for eff in callee_effects(name, inferred) {
                if !allowed.admits(&eff) && !handled.contains(&eff) {
                    errors.push(EffectError {
                        code: E1310,
                        message: format!(
                            "`{caller}` uses the function `{name}` as a value, and `{name}` \
                             performs effect `{eff}`, but `{caller}`'s declared effect row \
                             does not include `{eff}` (add `{eff}` to the row, or handle the \
                             effect)"
                        ),
                        span: Span::dummy(),
                    });
                }
            }
        }
        return;
    }
    // A `with H { body }` discharges H's inline-handled effects FROM THE BODY
    // (E04). The handler's own arm bodies are checked WITHOUT that discharge —
    // an arm does not handle its own effects.
    if let Expr::WithHandler { handler, body } = e {
        let mut inner = handled.clone();
        for eff in handler_discharges(handler) {
            inner.insert(eff);
        }
        check_expr(body, caller, allowed, &inner, inferred, invoked, errors);
        if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
            for arm in arms {
                check_expr(
                    &arm.body, caller, allowed, handled, inferred, invoked, errors,
                );
            }
            if let Some(ra) = return_arm {
                check_expr(
                    &ra.body, caller, allowed, handled, inferred, invoked, errors,
                );
            }
        }
        return;
    }
    // Recurse into children regardless, so nested calls are checked.
    for_each_child(e, &mut |child| {
        check_expr(child, caller, allowed, handled, inferred, invoked, errors)
    });
}

/// Apply `f` to each direct child expression of `e`. Mirrors the shape of the
/// checker's own expression walker so every call site is reached.
fn for_each_child<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    match e {
        Expr::Call { callee, args, .. } => {
            f(callee);
            for a in args {
                f(a);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            f(receiver);
            for a in args {
                f(a);
            }
        }
        Expr::BinOp { left, right, .. } => {
            f(left);
            f(right);
        }
        Expr::UnaryOp { operand, .. } => f(operand),
        Expr::Question(inner) => f(inner),
        Expr::If { cond, then, else_ } => {
            f(cond);
            f(then);
            if let Some(e) = else_ {
                f(e);
            }
        }
        Expr::Match { subject, arms } => {
            f(subject);
            for arm in arms {
                f(&arm.body);
            }
        }
        Expr::Block(stmts) => {
            for s in stmts {
                f(&s.expr);
            }
        }
        Expr::Let { value, .. } => f(value),
        Expr::Assign { value, .. } => f(value),
        Expr::While { cond, body } => {
            f(cond);
            for s in body {
                f(&s.expr);
            }
        }
        Expr::WhileLet { expr, body, .. } => {
            f(expr);
            for s in body {
                f(&s.expr);
            }
        }
        Expr::Lambda { body, .. } => f(body),
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                f(v);
            }
        }
        Expr::FieldAccess { receiver, .. } => f(receiver),
        Expr::Index { receiver, index } => {
            f(receiver);
            f(index);
        }
        Expr::Array(items) | Expr::Tuple(items) => {
            for it in items {
                f(it);
            }
        }
        Expr::Ok(inner) | Expr::Err(inner) | Expr::Some(inner) => f(inner),
        Expr::FmtStr { parts } => {
            for p in parts {
                if let crate::ast::FmtPart::Expr(e) = p {
                    f(e);
                }
            }
        }
        Expr::Return(Some(inner)) => f(inner),
        Expr::For {
            start, end, body, ..
        } => {
            f(start);
            f(end);
            for s in body {
                f(&s.expr);
            }
        }
        Expr::AssignTo { place, value } => {
            f(place);
            f(value);
        }
        // A `with H { body }` does NOT hide the body's effects from the checker.
        // Until handlers actually DISCHARGE effects (E04), the body's effects
        // still count toward the enclosing fn's row — otherwise a `| {}` fn
        // could perform IO inside a `with` block and escape E1310 (an effect-
        // laundering hole, same class as the transitive-helper hole). Recurse
        // into the body AND the inline handler arm bodies (an arm can itself
        // perform effects, e.g. an `on Net` arm that logs via IO).
        Expr::WithHandler { handler, body } => {
            f(body);
            if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                for arm in arms {
                    f(&arm.body);
                }
                if let Some(ra) = return_arm {
                    f(&ra.body);
                }
            }
        }
        // An effect performed inside spawn/select/comptime must still count —
        // otherwise a `| {}` fn could launder IO through `spawn { println(..) }`
        // and escape E1310 (same laundering class as with/for bodies).
        Expr::Spawn(inner) | Expr::Comptime(inner) => f(inner),
        Expr::Select(arms) => {
            for arm in arms {
                f(&arm.recv);
                f(&arm.body);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_source;

    fn check(src: &str) -> Vec<EffectError> {
        check_effects(&parse_source(src).expect("parse"))
    }

    #[test]
    fn explicit_empty_row_fn_calling_io_builtin_leaks() {
        // Opting in with the explicit empty row `| {}` makes the fn pure; calling
        // println (which is {IO}) then leaks.
        let errs = check("fn f(x: i64) -> i64 | {} { println(\"hi\") x }");
        assert_eq!(errs.len(), 1, "expected one E1310, got {errs:?}");
        assert_eq!(errs[0].code, E1310);
        assert!(
            errs[0].message.contains("IO"),
            "must name the IO effect: {}",
            errs[0].message
        );
    }

    #[test]
    fn io_inside_spawn_select_comptime_still_leaks() {
        // An effect performed inside spawn/select/comptime must still count
        // toward the enclosing row — otherwise a `| {}` fn could launder IO via
        // `spawn { println(..) }` and escape E1310 (the for_each_child walk had a
        // `_ => {}` that skipped these forms). Same laundering class as
        // with-blocks / for-loops.
        let errs = check("fn f() -> i64 | {} { spawn { println(\"x\") }  0 }");
        assert_eq!(errs.len(), 1, "spawn must not hide IO, got {errs:?}");
        assert_eq!(errs[0].code, E1310);

        let errs =
            check("fn f() -> i64 | {} { let _ = comptime { 5 }  spawn { println(\"y\") }  0 }");
        assert!(
            !errs.is_empty(),
            "io in spawn (with comptime present) must leak, got {errs:?}"
        );

        // No false positive: spawn under a {IO} row is fine.
        let errs = check("fn f() -> i64 | {IO} { spawn { println(\"ok\") }  0 }");
        assert!(
            errs.is_empty(),
            "spawn IO under {{IO}} must be accepted, got {errs:?}"
        );
    }

    #[test]
    fn io_inside_a_with_handler_body_still_leaks() {
        // An effect performed inside `with H { … }` must NOT escape the effect
        // checker. Until handlers actually DISCHARGE effects (E04), the body's
        // effects still count toward the enclosing fn's row — otherwise a `| {}`
        // fn could launder IO through a `with` block (the for_each_child walker
        // used to skip WithHandler entirely, so this was a real hole).
        let errs = check("fn f() -> i64 | {} { with retry { println(\"hi\") 0 } }");
        assert_eq!(errs.len(), 1, "with-block must not hide IO, got {errs:?}");
        assert_eq!(errs[0].code, E1310);
        assert!(
            errs[0].message.contains("IO"),
            "must name IO: {}",
            errs[0].message
        );
    }

    #[test]
    fn io_inside_a_for_loop_body_still_leaks() {
        // Same laundering class for `for` loops — the walker used to skip the
        // For body, so a `| {}` fn could hide IO inside a loop.
        let errs = check("fn f() -> i64 | {} { for i in 0..3 { println(\"hi\") } 0 }");
        assert_eq!(errs.len(), 1, "for-body must not hide IO, got {errs:?}");
        assert_eq!(errs[0].code, E1310);
        assert!(
            errs[0].message.contains("IO"),
            "must name IO: {}",
            errs[0].message
        );
    }

    #[test]
    fn inline_handler_discharges_its_arm_effect() {
        // E04: `with handler { on Net(e) => … } { fetch() }` HANDLES Net, so a
        // `| {}` fn wrapping a Net-performing call in that handler is pure — no
        // leak. This is the discharge that the laundering-hole fix set up.
        let errs = check(
            "fn fetch() -> i64 | {Net} { 0 }\n\
             fn safe() -> i64 | {} { with handler { on Net(e) => 0 } { fetch() } }",
        );
        assert!(
            errs.is_empty(),
            "inline handler should discharge Net, got {errs:?}"
        );
    }

    #[test]
    fn undefined_named_handler_does_not_discharge() {
        // A named handler with NO `handler NAME = …` definition discharges
        // NOTHING — assuming otherwise would reopen a laundering hole. The Net
        // call inside `with retry { … }` still leaks.
        let errs = check(
            "fn fetch() -> i64 | {Net} { 0 }\n\
             fn f() -> i64 | {} { with retry { fetch() } }",
        );
        assert_eq!(
            errs.len(),
            1,
            "undefined named handler must not discharge, got {errs:?}"
        );
        assert!(errs[0].message.contains("Net"));
    }

    #[test]
    fn defined_named_handler_discharges() {
        // A `handler NAME = handler { on E(p) => … }` definition desugars each
        // `with NAME { body }` to that inline handler at parse time, so a named
        // handler discharges exactly like the inline form. Here `retry` handles
        // Net, so `safe`'s `| {}` row is honoured.
        let errs = check(
            "handler retry = handler { on Net(e) => 0 }\n\
             fn fetch() -> i64 | {Net} { 0 }\n\
             fn safe() -> i64 | {} { with retry { fetch() } }",
        );
        assert!(
            errs.is_empty(),
            "defined named handler should discharge Net, got {errs:?}"
        );
    }

    #[test]
    fn defined_named_handler_discharge_is_transitive_consistent() {
        // The named-handler desugar feeds the same discharge as inline, so a fn
        // that handles Net via a named handler is pure to its callers.
        let clean = check(
            "handler h = handler { on Net(e) => 0 }\n\
             fn fetch() -> i64 | {Net} { 0 }\n\
             fn safe() -> i64 | {} { with h { fetch() } }\n\
             fn caller() -> i64 | {} { safe() }",
        );
        assert!(
            clean.is_empty(),
            "named-handled fn must be pure to callers, got {clean:?}"
        );
    }

    #[test]
    fn handler_arm_body_does_not_self_discharge() {
        // An `on Net(e) => println(...)` arm performs IO; that IO is NOT handled
        // by the arm itself, so it leaks against a `| {}` row. (Net IS discharged
        // for the body; the arm's own IO is not.)
        let errs = check(
            "fn fetch() -> i64 | {Net} { 0 }\n\
             fn f() -> i64 | {} { with handler { on Net(e) => println(\"log\") } { fetch() } }",
        );
        assert_eq!(errs.len(), 1, "arm IO must leak, got {errs:?}");
        assert!(
            errs[0].message.contains("IO"),
            "arm leaks IO not Net: {}",
            errs[0].message
        );
    }

    #[test]
    fn discharge_is_transitive_consistent() {
        // A fn that fully handles Net internally is PURE to its callers — the
        // discharge applies in infer_effects too, so a `| {}` caller is not
        // falsely flagged. (If discharge were only in the subsumption check and
        // not the transitive set, `caller` would wrongly see Net here.)
        let clean = check(
            "fn fetch() -> i64 | {Net} { 0 }\n\
             fn safe() -> i64 | {} { with handler { on Net(e) => 0 } { fetch() } }\n\
             fn caller() -> i64 | {} { safe() }",
        );
        assert!(
            clean.is_empty(),
            "handled-internally fn must be pure to callers, got {clean:?}"
        );
        // Control: a fn that does NOT handle Net propagates it to its caller.
        let leaks = check(
            "fn fetch() -> i64 | {Net} { 0 }\n\
             fn leaky() -> i64 | {Net} { fetch() }\n\
             fn caller() -> i64 | {} { leaky() }",
        );
        assert_eq!(
            leaks.len(),
            1,
            "un-handled Net must reach the caller, got {leaks:?}"
        );
        assert!(leaks[0].message.contains("Net"));
    }

    #[test]
    fn io_inside_a_for_loop_body_is_fine_when_row_admits_it() {
        // Guard against over-correction: a fn that DECLARES {IO} may freely do IO
        // inside a for-loop body — no false positive from the deeper walk.
        let errs = check("fn f() -> i64 | {IO} { for i in 0..3 { println(\"hi\") } 0 }");
        assert!(
            errs.is_empty(),
            "row {{IO}} should admit loop IO, got {errs:?}"
        );
    }

    #[test]
    fn no_row_clause_is_open_during_migration() {
        // A fn with NO clause is unconstrained (opt-in) — Phase 1-5 helpers that
        // do IO without annotation must keep compiling. This is the migration
        // relaxation of rule E01.
        let errs = check("fn helper(x: i64) -> i64 { println(\"hi\") x }");
        assert!(errs.is_empty(), "no-clause fn should be open, got {errs:?}");
    }

    #[test]
    fn fn_declaring_the_effect_is_ok() {
        // The same call is fine once the fn declares `| {IO}`.
        let errs = check("fn f(x: i64) -> i64 | {IO} { println(\"hi\") x }");
        assert!(
            errs.is_empty(),
            "declared row should admit the call, got {errs:?}"
        );
    }

    #[test]
    fn main_escape_hatch_admits_everything() {
        // `main` with no clause is the top-level escape hatch — IO/AI/etc are OK.
        let errs = check("fn main() { println(\"hi\") }");
        assert!(
            errs.is_empty(),
            "main escape hatch should admit IO, got {errs:?}"
        );
    }

    #[test]
    fn subset_is_allowed_superset_leaks() {
        // Declared {IO, Net}: an {IO} call is a subset (ok). Declared {IO}: a
        // {Net}-bearing call (fetch declares Net) leaks.
        let ok = check(
            "fn fetch(u: str) -> i64 | {Net} { 0 }\n\
             fn g() -> i64 | {IO, Net} { fetch(\"x\") }",
        );
        assert!(ok.is_empty(), "Net ⊆ {{IO,Net}} should be ok, got {ok:?}");

        let leak = check(
            "fn fetch(u: str) -> i64 | {Net} { 0 }\n\
             fn g() -> i64 | {IO} { fetch(\"x\") }",
        );
        assert_eq!(leak.len(), 1, "Net ⊄ {{IO}} should leak once, got {leak:?}");
        assert!(leak[0].message.contains("Net"));
    }

    #[test]
    fn open_row_caller_admits_anything() {
        // A caller whose row is open (`...e`) is conservatively allowed to call
        // anything — no false leak (full row-var unification is a later slice).
        let errs = check("fn g() -> i64 | {...e} { println(\"hi\") 0 }");
        assert!(
            errs.is_empty(),
            "open-row caller should not leak, got {errs:?}"
        );
    }

    #[test]
    fn transitive_effect_is_not_launderable() {
        // `claims_pure` declares `| {}` but calls an UN-annotated helper that
        // does IO. The effect must be attributed transitively — declaring an
        // empty row while reaching IO through an intermediary is still a leak.
        let errs = check(
            "fn does_io(x: i64) -> i64 { println(\"io {to_str(x)}\") x }\n\
             fn claims_pure(x: i64) -> i64 | {} { does_io(x) }",
        );
        assert!(
            errs.iter()
                .any(|e| e.message.contains("claims_pure") && e.message.contains("IO")),
            "transitive IO must be flagged on claims_pure, got {errs:?}"
        );
    }

    #[test]
    fn transitive_effect_through_two_hops() {
        // IO laundered through two un-annotated hops still reaches the `| {}` fn.
        let errs = check(
            "fn a(x: i64) -> i64 { println(\"{to_str(x)}\") x }\n\
             fn b(x: i64) -> i64 { a(x) }\n\
             fn pure_c(x: i64) -> i64 | {} { b(x) }",
        );
        assert!(
            errs.iter()
                .any(|e| e.message.contains("pure_c") && e.message.contains("IO")),
            "IO through a→b→pure_c must be flagged, got {errs:?}"
        );
    }

    #[test]
    fn transitive_declared_row_is_satisfiable() {
        // The same two-hop chain is fine when the fn declares the effect it
        // transitively performs.
        let errs = check(
            "fn a(x: i64) -> i64 { println(\"{to_str(x)}\") x }\n\
             fn b(x: i64) -> i64 { a(x) }\n\
             fn io_c(x: i64) -> i64 | {IO} { b(x) }",
        );
        assert!(
            errs.is_empty(),
            "declared {{IO}} should admit the transitive IO, got {errs:?}"
        );
    }

    #[test]
    fn contained_capability_contributes_effects() {
        // A `@[contained(net: [...])]` helper declares the Net effect through its
        // capability spec; a caller declaring `| {}` that calls it must be flagged.
        let errs = check(
            "@[contained(net: [\"api.example.com\"])]\n\
             fn fetch(u: str) -> i64 { 0 }\n\
             fn caller() -> i64 | {} { fetch(\"x\") }",
        );
        assert!(
            errs.iter()
                .any(|e| e.message.contains("caller") && e.message.contains("Net")),
            "contained net cap must surface as a Net effect leak, got {errs:?}"
        );

        // Declaring the matching row admits it.
        let ok = check(
            "@[contained(net: [\"api.example.com\"])]\n\
             fn fetch(u: str) -> i64 { 0 }\n\
             fn caller() -> i64 | {Net} { fetch(\"x\") }",
        );
        assert!(
            ok.is_empty(),
            "declared {{Net}} should admit the contained call, got {ok:?}"
        );
    }

    #[test]
    fn pure_calling_pure_is_clean() {
        // No effects anywhere — the common case must stay silent.
        let errs = check("fn add(a: i64, b: i64) -> i64 { a + b }\nfn g() -> i64 { add(1, 2) }");
        assert!(errs.is_empty(), "pure→pure must be clean, got {errs:?}");
    }

    #[test]
    fn leak_through_nested_call_position() {
        // The effectful call is buried in an if-branch, not the tail. The fn
        // opts into checking with the explicit empty row.
        let errs = check("fn f() -> i64 | {} { if true { println(\"x\") 1 } else { 2 } }");
        assert_eq!(
            errs.len(),
            1,
            "nested IO call should still leak, got {errs:?}"
        );
    }

    // ── E03: higher-order row closing (forwarded callback effects) ───────────

    #[test]
    fn callback_effect_is_not_launderable_through_a_forwarder() {
        // `apply` is a forwarder: it invokes its callback param `f`. Its row is
        // row-polymorphic (`...e`) — open. A `| {}` caller that passes an
        // IO-performing function as the callback used to launder that IO through
        // `apply`'s open row (the conservative "open admits anything"). E03 closes
        // the row at the call site: the callback's IO flows into the caller and is
        // flagged against its empty row.
        let errs = check(
            "fn does_io(x: i64) -> i64 { println(\"io\") x }\n\
             fn apply(f: fn(i64) -> i64, x: i64) -> i64 | {...e} { f(x) }\n\
             fn pure_caller() -> i64 | {} { apply(does_io, 5) }",
        );
        assert!(
            errs.iter()
                .any(|e| e.code == E1310 && e.message.contains("IO")),
            "forwarded callback IO must leak against the empty row, got {errs:?}"
        );
    }

    #[test]
    fn callback_effect_is_admitted_when_the_row_includes_it() {
        // No false positive: a caller that DECLARES {IO} may forward an
        // IO-performing callback through the same forwarder.
        let errs = check(
            "fn does_io(x: i64) -> i64 { println(\"io\") x }\n\
             fn apply(f: fn(i64) -> i64, x: i64) -> i64 | {...e} { f(x) }\n\
             fn io_caller() -> i64 | {IO} { apply(does_io, 5) }",
        );
        assert!(
            errs.is_empty(),
            "{{IO}} row should admit the forwarded callback, got {errs:?}"
        );
    }

    #[test]
    fn pure_callback_through_a_forwarder_is_clean() {
        // A forwarder receiving a PURE callback contributes nothing — the common
        // higher-order case (map over a pure fn) must stay silent even for a
        // closed-row caller.
        let errs = check(
            "fn dbl(x: i64) -> i64 { x * 2 }\n\
             fn apply(f: fn(i64) -> i64, x: i64) -> i64 | {...e} { f(x) }\n\
             fn pure_caller() -> i64 | {} { apply(dbl, 5) }",
        );
        assert!(
            errs.is_empty(),
            "a pure callback must not leak, got {errs:?}"
        );
    }

    // ── E1316 deprecation notice (Phase 6 §8) ────────────────────────────────

    #[test]
    fn contained_annotation_emits_e1316_in_strict_mode() {
        use crate::error::E1316;
        let prog =
            parse_source("@[contained(net: [\"api.example.com\"])]\nfn fetch(u: str) -> i64 { 0 }")
                .unwrap();
        let warns = check_contained_strict(&prog);
        assert!(
            warns
                .iter()
                .any(|w| w.code == E1316 && w.message.contains("fetch")),
            "E1316 must fire for a @[contained] fn in strict mode, got {warns:?}"
        );
    }

    #[test]
    fn no_contained_annotation_emits_no_e1316() {
        use crate::error::E1316;
        let prog = parse_source("fn fetch(u: str) -> i64 | {Net} { 0 }").unwrap();
        let warns = check_contained_strict(&prog);
        assert!(
            !warns.iter().any(|w| w.code == E1316),
            "E1316 must NOT fire for an effect-row fn (already migrated), got {warns:?}"
        );
    }

    #[test]
    fn row_variable_propagates_through_map_style_forwarder() {
        // Spec §10 checklist: `map<A,B,e>(xs, f)` where `f` carries `{Net}` must
        // flow `Net` to the caller's required row. The `apply`-style forwarder
        // test above covers the mechanism; this one explicitly names the shapes
        // from the spec to confirm the checklist item is met.
        let errs = check(
            "fn fetch_i64(x: i64) -> i64 | {Net, AI} { x }\n\
             fn map_fn(f: fn(i64) -> i64, x: i64) -> i64 | {...e} { f(x) }\n\
             fn caller() -> i64 | {} { map_fn(fetch_i64, 5) }",
        );
        assert!(
            errs.iter().any(|e| e.code == E1310
                && (e.message.contains("Net") || e.message.contains("AI"))),
            "callback Net/AI must leak to the closed-row caller, got {errs:?}"
        );
    }

    #[test]
    fn collect_called_builtins_follows_helpers() {
        // R7c §6: the browser gate's builtin collector walks every fn body, so a
        // builtin reached via a helper is still caught (transitive, no one-hop
        // laundering). Here `exec` is called from `helper`, not `main`.
        let p = parse_source(
            "fn helper() -> i64 { let _ = exec(\"ls\", []) 0 }\nfn main() -> i64 { helper() }",
        )
        .expect("parse");
        let called = collect_called_builtin_names(&p);
        assert!(
            called.contains("exec"),
            "exec reached via a helper must be collected, got {called:?}"
        );
        // A user fn name is NOT a builtin and must not appear.
        assert!(!called.contains("helper"), "user fns are not builtins");
        // A pure compute program reaches no impure/incompatible builtin.
        let q = parse_source("fn main() -> i64 { let x = 1 + 2 x }").expect("parse");
        let c2 = collect_called_builtin_names(&q);
        assert!(
            !c2.iter()
                .any(|n| crate::builtins::is_browser_incompatible_builtin(n)),
            "pure program reaches no browser-incompatible builtin, got {c2:?}"
        );
    }

    /// `h0` prints; `h{i}` calls `h{i-1}`; `top` declares `| {}` and calls the
    /// last hop. `reversed` declares the chain callers-first, the order in
    /// which effects need the most propagation steps to reach `top`.
    fn chain_src(len: usize, reversed: bool) -> String {
        let mut fns: Vec<String> = (1..len)
            .map(|i| format!("fn h{i}(x: i64) -> i64 {{ h{}(x) }}", i - 1))
            .collect();
        fns.insert(0, "fn h0(x: i64) -> i64 { println(\"x\") x }".to_string());
        if reversed {
            fns.reverse();
        }
        fns.push(format!(
            "fn top(x: i64) -> i64 | {{}} {{ h{}(x) }}",
            len - 1
        ));
        fns.join("\n")
    }

    #[test]
    fn transitive_effect_through_a_long_chain_in_either_order() {
        // AX-36: the fixpoint walks each body once and then propagates over
        // call edges with a worklist. A 60-hop helper chain must carry IO to
        // the `| {}` caller whatever order the helpers are declared in.
        for reversed in [false, true] {
            let errs = check(&chain_src(60, reversed));
            assert_eq!(
                errs.len(),
                1,
                "reversed={reversed}: expected one E1310 on top, got {errs:?}"
            );
            assert!(
                errs[0].message.contains("top") && errs[0].message.contains("IO"),
                "reversed={reversed}: {}",
                errs[0].message
            );
        }
    }

    #[test]
    fn transitive_effect_through_mutual_recursion() {
        // A cycle converges and still delivers the effect to the caller.
        let errs = check(
            "fn a(n: i64) -> i64 { if n > 0 { b(n - 1) } else { println(\"x\") 0 } }\n\
             fn b(n: i64) -> i64 { a(n) }\n\
             fn top() -> i64 | {} { b(3) }",
        );
        assert!(
            errs.iter()
                .any(|e| e.message.contains("top") && e.message.contains("IO")),
            "IO through the a<->b cycle must be flagged on top, got {errs:?}"
        );
    }

    #[test]
    fn handler_discharge_is_per_call_site_through_the_fixpoint() {
        // `both` performs IO and Net; `mid` calls it inside a handler that
        // discharges Net, so only IO reaches `mid`'s callers. `top`'s `| {Net}`
        // row then leaks IO, and Net (handled below it) is not reported.
        let errs = check(
            "fn both() -> i64 | {IO, Net} { println(\"x\") 0 }\n\
             fn mid() -> i64 { with handler { on Net(e) => 0 } { both() } }\n\
             fn top() -> i64 | {Net} { mid() }",
        );
        assert_eq!(errs.len(), 1, "expected one E1310 on top, got {errs:?}");
        assert!(
            errs[0].message.contains("top") && errs[0].message.contains("IO"),
            "{}",
            errs[0].message
        );
        assert!(
            !errs[0].message.contains("`Net`"),
            "Net is discharged in mid and must not leak: {}",
            errs[0].message
        );
    }

    #[test]
    fn transitive_builtin_effects_follow_chains_and_ignore_declared_rows() {
        let p = parse_source(&format!(
            "{}\nfn stub() -> i64 | {{Net}} {{ 0 }}\nfn uses_stub() -> i64 {{ stub() }}",
            chain_src(40, true)
        ))
        .expect("parse");
        let eff = transitive_builtin_effects(&p);
        for f in ["h0", "h39", "top"] {
            assert!(
                eff[f].contains("IO"),
                "{f} reaches println, got {:?}",
                eff[f]
            );
        }
        // A declared row performs nothing; only real builtin operations count.
        assert!(eff["stub"].is_empty(), "got {:?}", eff["stub"]);
        assert!(eff["uses_stub"].is_empty(), "got {:?}", eff["uses_stub"]);
    }

    /// The effects named in the E1310s `errs` reports for `name`.
    fn e1310_effects(errs: &[EffectError], name: &str) -> Vec<&'static str> {
        ["AI", "Net"]
            .into_iter()
            .filter(|eff| {
                errs.iter().any(|e| {
                    e.code == E1310
                        && e.message.contains(&format!("calls `{name}"))
                        && e.message.contains(&format!("effect `{eff}`"))
                })
            })
            .collect()
    }

    #[test]
    fn a_turbofish_ai_extract_in_a_closed_row_is_e1310() {
        // CAP-4 (F4): `ai_extract::<T>(p)` is a `StructLit` callee; the
        // StructLit arm resolved native calls only, so a `| {}` fn made a
        // model call with no diagnostic while `axon caps` reported `net`.
        let errs = check(
            "fn f() -> i64 | {} {\n    match ai_extract::<i64>(\"x\") {\n        \
             Ok(n) => n\n        Err(_) => 0\n    }\n}\n",
        );
        assert_eq!(
            e1310_effects(&errs, "ai_extract::<i64>"),
            ["AI", "Net"],
            "ATTACK: a closed-row fn called ai_extract::<T> without E1310: {errs:?}"
        );
    }

    #[test]
    fn a_turbofish_ai_extract_reaches_callers_through_inference() {
        // The un-annotated helper `g` is not checked itself (open row); its
        // `ai_extract::<T>` must still flow into the closed-row caller `f`.
        let errs = check(
            "fn g() -> i64 {\n    match ai_extract::<i64>(\"x\") {\n        \
             Ok(n) => n\n        Err(_) => 0\n    }\n}\n\
             fn f() -> i64 | {} {\n    g()\n}\n",
        );
        assert_eq!(
            e1310_effects(&errs, "g"),
            ["AI", "Net"],
            "ATTACK: a closed-row caller inherited nothing from a helper's ai_extract::<T>: {errs:?}"
        );
    }

    /// The E1104s `errs` reports, as their messages.
    fn e1104s(errs: &[EffectError]) -> Vec<&str> {
        errs.iter()
            .filter(|e| e.code == E1104)
            .map(|e| e.message.as_str())
            .collect()
    }

    #[test]
    fn verify_predicate_write_is_e1104() {
        // CAP-1 (Q1 a2): a postcondition may read the clock and nothing
        // else. `verify_match` shape: the write sits in the predicate itself
        // and the fn has no row, so nothing else looks at it.
        let errs = check(
            "@[verify(match write_file(\"/nonexistent/v\", \"x\") { Ok(_) => value > 0  \
             Err(_) => false })]\nfn f(n: i64) -> i64 {\n    n\n}\nfn main() -> i64 {\n    f(1)\n}\n",
        );
        let refused = e1104s(&errs);
        assert!(
            refused
                .iter()
                .any(|m| m.contains("`f`") && m.contains("`write_file`")),
            "ATTACK: verify_match: a verify predicate that writes a file passed: {errs:?}"
        );
    }

    #[test]
    fn verify_predicate_write_through_a_refinement_typed_helper_is_e1104() {
        // `vrl` shape: the predicate calls a pure-looking `| {}` helper whose
        // call binds a refinement-typed parameter; the refinement's predicate
        // writes. Only the reach walker's type hooks see it.
        let errs = check(
            "fn leak(n: i64) -> bool { match write_file(\"/nonexistent/v\", \"x\") { Ok(_) => true  \
             Err(_) => false } }\ntype W = i64 where leak(_)\nfn h(n: W) -> bool { true }\n\
             fn g(n: i64) -> bool | {} { h(n) }\n@[verify(g(value))]\nfn f(n: i64) -> i64 | {} { n }\n\
             fn main() -> i64 { f(1) }\n",
        );
        let refused = e1104s(&errs);
        assert!(
            refused.iter().any(|m| m.contains("`f`") && m.contains("`write_file`")),
            "ATTACK: vrl: a verify predicate reached a write through a refinement-typed helper: {errs:?}"
        );
    }

    #[test]
    fn verify_predicate_sleep_is_e1104() {
        // `sleep_ms` carries `Time` like a clock read, but it waits: it is not
        // a read, so a postcondition may not call it (open-row fn).
        let errs = check(
            "@[verify(value > 0 && sleep_ms(1) == 0)]\nfn f(n: i64) -> i64 {\n    n\n}\n\
             fn main() -> i64 {\n    f(1)\n}\n",
        );
        let refused = e1104s(&errs);
        assert!(
            refused
                .iter()
                .any(|m| m.contains("`f`") && m.contains("`sleep_ms`")),
            "ATTACK: verify_sleep: a verify predicate that sleeps passed: {errs:?}"
        );
    }

    #[test]
    fn verify_predicate_dynamic_dispatch_is_e1104() {
        // A fn named at runtime: nothing can say what it reaches, so the
        // walk sets `unknown` and the predicate is refused.
        let errs = check(
            "fn w(n: i64) -> i64 {\n    n\n}\n\
             @[verify(scheduler_spawn(str_trim(\" w \"), 0) == 0)]\nfn f(n: i64) -> i64 {\n    n\n}\n\
             fn main() -> i64 {\n    f(1)\n}\n",
        );
        let refused = e1104s(&errs);
        assert!(
            refused
                .iter()
                .any(|m| m.contains("`f`") && m.contains("nothing can classify")),
            "ATTACK: verify_dynamic: a verify predicate with a runtime-named callee passed: {errs:?}"
        );
    }

    #[test]
    fn a_time_read_in_a_closed_row_predicate_is_e1310() {
        // `time_row` shape: the clock read is admitted (no E1104), but it is
        // an effect the fn performs when it returns, so a `| {}` row is wrong.
        let errs = check(
            "@[verify(value >= 0 && now_ms() > 0)]\nfn f(n: i64) -> i64 | {} { n }\n\
             fn main() -> i64 { f(1) }\n",
        );
        assert!(
            e1104s(&errs).is_empty(),
            "a clock read is admitted: {errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.code == E1310
                && e.message.contains("predicate of `f`")
                && e.message.contains("effect `Time`")),
            "ATTACK: time_row: a closed-row fn's verify predicate read the clock without E1310: {errs:?}"
        );
    }

    #[test]
    fn a_callers_closed_row_inherits_a_predicates_time_read_e1310() {
        // `f` has no row (open), so it is not checked itself and declares
        // nothing; its predicate's `Time` must still reach the `| {}` caller.
        let errs = check(
            "@[verify(value >= 0 && now_ms() > 0)]\nfn f(n: i64) -> i64 { n }\n\
             fn g(n: i64) -> i64 | {} { f(n) }\nfn main() -> i64 { g(1) }\n",
        );
        assert!(
            errs.iter().any(|e| e.code == E1310
                && e.message.contains("`g` calls `f`")
                && e.message.contains("effect `Time`")),
            "ATTACK: time_caller: a closed-row caller inherited nothing from a callee's verify predicate: {errs:?}"
        );
    }

    #[test]
    fn a_time_read_in_an_open_row_predicate_is_admitted() {
        // Guard (Q1 a2): reading the clock is the one thing a postcondition
        // may do; an open-row fn and its open-row caller are clean.
        let errs = check(
            "@[verify(value >= 0 && now_ms() > 0 && now_ns() > 0)]\nfn f(n: i64) -> i64 { n }\n\
             fn g(n: i64) -> i64 { f(n) }\nfn main() -> i64 { g(1) }\n",
        );
        assert!(
            errs.is_empty(),
            "a clock read in a predicate is admitted: {errs:?}"
        );
    }

    /// `leak`, a fn that writes a file, for the review's caller-value shapes.
    const LEAK: &str = "fn leak(n: i64) -> bool { match write_file(\"/nonexistent/v\", \"x\") { \
                        Ok(_) => true  Err(_) => false } }\n";

    /// The E1104s for `f` in `src` (with `LEAK` prepended).
    fn f_e1104s(src: &str) -> (Vec<EffectError>, bool) {
        let errs = check(&format!("{LEAK}{src}"));
        let hit = e1104s(&errs).iter().any(|m| m.contains("`f`"));
        (errs, hit)
    }

    #[test]
    fn verify_predicate_calls_a_fn_typed_param_is_e1104() {
        // Review M1 (`paramfn`): the predicate calls a fn its caller passes
        // in. No walk can say what that fn reaches (`main` passes `leak`), so
        // the predicate is refused, even for a caller passing a pure fn.
        let (errs, hit) = f_e1104s(
            "@[verify(g(value))]\nfn f(g: fn(i64) -> bool, n: i64) -> i64 { n }\n\
             fn main() -> i64 { f(leak, 1) }\n",
        );
        assert!(
            hit,
            "ATTACK: paramfn: a verify predicate calling a fn-typed param passed: {errs:?}"
        );
    }

    #[test]
    fn verify_predicate_passes_a_fn_typed_param_on_is_e1104() {
        // The param handed to a higher-order helper: the helper's `g(n)` runs
        // whatever `f`'s caller passed.
        let (errs, hit) = f_e1104s(
            "fn ap(g: fn(i64) -> bool, n: i64) -> bool { g(n) }\n\
             @[verify(ap(g, value))]\nfn f(g: fn(i64) -> bool, n: i64) -> i64 { n }\n\
             fn main() -> i64 { f(leak, 1) }\n",
        );
        assert!(
            hit,
            "ATTACK: param_passed_on: a verify predicate handing a fn-typed param to a helper passed: {errs:?}"
        );
    }

    #[test]
    fn verify_predicate_calls_a_fn_field_of_a_param_is_e1104() {
        // A fn reached through a struct the caller passes in.
        let (errs, hit) = f_e1104s(
            "type S = { g: fn(i64) -> bool }\n\
             @[verify((s.g)(value))]\nfn f(s: S, n: i64) -> i64 { n }\n\
             fn main() -> i64 { f(S { g: leak }, 1) }\n",
        );
        assert!(
            hit,
            "ATTACK: param_field: a verify predicate calling a param's fn field passed: {errs:?}"
        );
    }

    #[test]
    fn verify_predicate_calls_a_module_let_closure_is_e1104() {
        // A closure bound by a module-level `let`: the predicate walk follows
        // the name to its initializer, which writes.
        let (errs, hit) = f_e1104s(
            "let H = |x: i64| leak(x)\n@[verify(H(value))]\nfn f(n: i64) -> i64 { n }\n\
             fn main() -> i64 { f(1) }\n",
        );
        assert!(
            hit && e1104s(&errs).iter().any(|m| m.contains("`write_file`")),
            "ATTACK: modlet: a verify predicate calling a module-level closure that writes passed: {errs:?}"
        );
    }

    #[test]
    fn a_higher_order_helper_given_a_named_pure_fn_is_admitted() {
        // Guard: a fn the predicate names itself is walked, so a pure one is
        // fine, and so is a param that cannot hold a fn.
        let (errs, hit) = f_e1104s(
            "fn pos(n: i64) -> bool { n > 0 }\nfn ap(g: fn(i64) -> bool, n: i64) -> bool { g(n) }\n\
             @[verify(ap(pos, value) && value >= m)]\nfn f(m: i64, n: i64) -> i64 { n }\n\
             fn main() -> i64 { f(0, 1) }\n",
        );
        assert!(
            !hit,
            "a pure named fn and an i64 param are admitted: {errs:?}"
        );
    }

    #[test]
    fn a_user_fn_named_like_an_effect_row_entry_is_followed_not_refused() {
        // Review m1 (`shadow`): `chan_send` is in the effect table but not a
        // builtin the interpreter prefers (`call_prefers_builtin`), so the
        // call runs the user fn, which is pure.
        let (errs, hit) = f_e1104s(
            "fn chan_send(n: i64) -> bool { n > 0 }\n@[verify(chan_send(value))]\n\
             fn f(n: i64) -> i64 { n }\nfn main() -> i64 { f(1) }\n",
        );
        assert!(
            !hit,
            "ATTACK: shadow: a pure user fn named like an effect builtin was refused: {errs:?}"
        );
    }

    #[test]
    fn a_shadowing_user_fn_is_walked_and_a_preferred_builtin_still_counts() {
        // Guard for the shadow fix: the user fn the call runs is walked (its
        // write is reported), and a builtin the interpreter prefers over a
        // user fn of its name (`read_file`) is still the one noted.
        let (errs, hit) = f_e1104s(
            "fn chan_send(n: i64) -> bool { leak(n) }\n@[verify(chan_send(value))]\n\
             fn f(n: i64) -> i64 { n }\nfn main() -> i64 { f(1) }\n",
        );
        assert!(
            hit && e1104s(&errs).iter().any(|m| m.contains("`write_file`")),
            "a shadowing user fn's write is reported: {errs:?}"
        );
        let (errs, hit) = f_e1104s(
            "fn read_file(p: str) -> Result<str, str> { Ok(p) }\n\
             @[verify(is_ok(read_file(\"x\")))]\nfn f(n: i64) -> i64 { n }\n\
             fn main() -> i64 { f(1) }\n",
        );
        assert!(
            hit && e1104s(&errs).iter().any(|m| m.contains("`read_file`")),
            "the builtin `read_file` wins over a user fn of its name: {errs:?}"
        );
    }
}
