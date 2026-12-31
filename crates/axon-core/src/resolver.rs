//! Single-pass name resolution for Axon.
//!
//! The resolver runs two sub-passes over a [`Program`]:
//!
//! 1. **Top-level collection** — every `FnDef`, `TypeDef`, `EnumDef`, and
//!    `ModDecl` name is entered into the global scope, together with all
//!    built-ins from [`crate::builtins::BUILTINS`].  Duplicate names produce
//!    [`E0002`].
//!
//! 2. **Body resolution** — each `FnDef` body is walked recursively.
//!    `Ident` nodes are looked up in the current scope chain; missing names
//!    produce [`E0001`] with a closest-match suggestion (Levenshtein ≤ 3).
//!    `Let`/`Own`/`RefBind` nodes define new [`Symbol::Local`]s in the
//!    innermost scope.  `Block` nodes push/pop a fresh scope.
//!
//! **Attribute validation** — deferred attributes (see
//! [`crate::builtins::DEFERRED_ATTRS`]) produce an [`I0001`] info diagnostic.
//! The well-known attributes `test` and `target` are silently accepted.
//! Anything else produces a warning (represented as a [`Severity::Warning`]
//! diagnostic).
//!
//! The resolver does **not** perform type-checking; that is left to `infer.rs`.

use std::collections::HashMap;

use crate::ast::{
    AxonType, Expr, FmtPart, FnDef, Item, MatchArm, Pattern, Program, SelectArm, Stmt, UseDecl,
};
use crate::builtins::{BUILTINS, DEFERRED_ATTRS};
use crate::error::levenshtein;
use crate::fxhash::{FxHashMap, FxHashSet};

// ── Diagnostic plumbing ───────────────────────────────────────────────────────
//
// `error.rs` is an empty stub written in parallel.  We define the diagnostic
// types we need here so that `resolver.rs` is self-contained.  When `error.rs`
// is complete these types will be replaced by imports from that module.

/// Diagnostic severity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

/// A compiler diagnostic emitted by the resolver.
#[derive(Debug, Clone)]
pub struct Diagnostic {
    /// Machine-readable error code (e.g. `"E0001"`).
    pub code: &'static str,
    /// Human-readable message.
    pub message: String,
    /// Source file name.
    pub file: String,
    /// 1-based line number (0 = unknown).
    pub line: u32,
    /// 1-based column number (0 = unknown).
    pub col: u32,
    /// Optional suggestion for how to fix the problem.
    pub fix: Option<String>,
    /// Severity level.
    pub severity: Severity,
    /// Byte-offset span for caret rendering.
    pub span: crate::span::Span,
}

/// The builtin a foreign collection/string name is reaching for.
///
/// `sum`, `max`, `filter`, `join` and friends are ordinary in Python and JS and
/// absent from Axon's global namespace, where the same operations live under an
/// `arr_` / `str_` prefix. The undefined-name default — "introduce `sum` with
/// `let sum = …`" — is true and useless in exactly that case: it tells the
/// author to write the function when the build already ships it.
///
/// EXACT constructions only, never a fuzzy match, and every candidate is checked
/// against `BUILTINS`, so the suggestion cannot name something that does not
/// exist. Ambiguity (`reverse` is both `arr_reverse` and `str_reverse`) yields
/// `None` rather than a guess about which collection the author meant.
fn builtin_for_foreign_name(name: &str) -> Option<ForeignName> {
    if name.contains('_') {
        // Already prefixed, or a compound the author chose; not this rule's job.
        return None;
    }
    let exists = |n: &str| {
        crate::builtins::BUILTINS
            .iter()
            .find(|b| b.name == n)
            .map(|b| b.name)
    };
    let mut coll: Vec<&'static str> = Vec::new();
    for cand in [
        format!("arr_{name}"),
        format!("str_{name}"),
        format!("arr_{name}_by"),
    ] {
        if let Some(n) = exists(&cand) {
            coll.push(n);
        }
    }
    // The SCALAR family, which is why this cannot just name the collection one.
    // `max` is `max_i64(a, b)` for two numbers and `arr_max_by(xs, …)` for a
    // list, and the resolver cannot tell which the author meant — it has the
    // name and not the arity. Naming only `arr_max_by` sent someone writing
    // `max(3, 7)` to a collection helper, which is the "wrong advice is worse
    // than none" failure this file already has scars from.
    let scalar = exists(&format!("{name}_i64"));
    match (coll.as_slice(), scalar) {
        ([one], None) => Some(ForeignName::One(one)),
        ([one], Some(sc)) => Some(ForeignName::Both {
            scalar: sc,
            collection: one,
        }),
        ([], Some(sc)) => Some(ForeignName::One(sc)),
        // The same verb in both families (`reverse` is `arr_reverse` AND
        // `str_reverse`). This used to return None "rather than guess the
        // collection type" — sound about not guessing, but the fall-through is
        // the undefined-name default, "introduce `reverse` with `let reverse =
        // …`", which is not silence: it is advice to bind a variable, for a
        // function that exists twice over.
        //
        // Naming both is not a guess. It is what `Both` already does for the
        // scalar/collection split, applied to the split that actually occurs
        // here.
        ([a, b], None) => {
            let (string, collection) = if a.starts_with("str_") {
                (*a, *b)
            } else {
                (*b, *a)
            };
            Some(ForeignName::Family { string, collection })
        }
        _ => None,
    }
}

/// What `builtin_for_foreign_name` found: one spelling, or a scalar/collection
/// pair the caller must choose between.
enum ForeignName {
    One(&'static str),
    Both {
        scalar: &'static str,
        collection: &'static str,
    },
    /// The same verb in BOTH collection families — `reverse` is `str_reverse`
    /// and `arr_reverse`. Naming both is not a guess; it is the complete
    /// answer, and the alternative was falling through to "introduce `reverse`
    /// with `let reverse = …`", which is wrong advice for a function name.
    Family {
        string: &'static str,
        collection: &'static str,
    },
}

impl Diagnostic {
    fn new(code: &'static str, message: impl Into<String>, severity: Severity) -> Self {
        Self {
            code,
            message: message.into(),
            file: String::new(),
            line: 0,
            col: 0,
            fix: None,
            severity,
            span: crate::span::Span::dummy(),
        }
    }

    fn with_span(mut self, span: crate::span::Span) -> Self {
        self.span = span;
        self
    }

    fn error(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(code, message, Severity::Error)
    }

    fn warning(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(code, message, Severity::Warning)
    }

    fn info(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(code, message, Severity::Info)
    }

    fn with_file(mut self, file: &str) -> Self {
        self.file = file.to_string();
        self
    }

    fn with_fix(mut self, fix: impl Into<String>) -> Self {
        self.fix = Some(fix.into());
        self
    }
}

// Error code constants matching the interface spec in error.rs.
const E0001: &str = "E0001"; // undefined name
const E0002: &str = "E0002"; // duplicate name
const E0003: &str = "E0003"; // module not found
                             // E0004: a SEALED module used a name the rest of the program defines.
const W0003: &str = "W0003"; // user fn shadows a builtin (builtin takes precedence)
const W0006: &str = "W0006"; // unused local binding (`let x = …` never read)
const E0004: &str = "E0004";
const E0005: &str = "E0005"; // a type definition reuses a builtin type name
const E1211: &str = "E1211"; // a refinement predicate's name, type or frame escape (CS-1)
const E1103: &str = "E1103"; // a `@[verify]` predicate's name, type, binder or frame escape (CS-2)
const I0001: &str = "I0001"; // deferred attribute info

// ── Symbol ───────────────────────────────────────────────────────────────────

/// A resolved symbol entry.
#[derive(Debug, Clone)]
pub enum Symbol {
    /// A user-defined or built-in function.
    Fn {
        name: String,
        param_names: Vec<String>,
    },
    /// A struct/record type defined with `type`.
    Type { name: String },
    /// An enum type.
    Enum { name: String },
    /// A declared module.
    Mod { name: String },
    /// A local binding introduced by `let`, `own`, or `ref`.
    Local { name: String },
    /// A function that comes from the built-in table.
    Builtin { name: String },
}

impl Symbol {
    /// Return the bare name string for this symbol.
    ///
    /// Used by diagnostics and future passes (dead_code lint suppressed until
    /// those callers are written).
    #[allow(dead_code)]
    pub fn name(&self) -> &str {
        match self {
            Symbol::Fn { name, .. }
            | Symbol::Type { name }
            | Symbol::Enum { name }
            | Symbol::Mod { name }
            | Symbol::Local { name }
            | Symbol::Builtin { name } => name,
        }
    }
}

// ── SymbolTable ───────────────────────────────────────────────────────────────

/// A lexically-scoped symbol table.
///
/// Scopes are maintained as a stack of `HashMap`s.  Lookup walks from the
/// innermost scope outward, mirroring Axon's lexical scoping rules.
pub struct SymbolTable {
    scopes: Vec<FxHashMap<String, Symbol>>,
    free_scopes: Vec<FxHashMap<String, Symbol>>,
}

impl SymbolTable {
    /// Create a new table with a single (global) scope already pushed.
    pub fn new() -> Self {
        let mut global = FxHashMap::default();
        global.reserve(512);
        Self {
            scopes: vec![global],
            free_scopes: Vec::with_capacity(8),
        }
    }

    /// Push a fresh inner scope (e.g. entering a block or function body).
    #[inline]
    pub fn push_scope(&mut self) {
        let scope = self.free_scopes.pop().unwrap_or_default();
        self.scopes.push(scope);
    }

    /// Pop the innermost scope.  Panics in debug builds if the global scope
    /// would be popped (that is a resolver bug, not a user error).
    #[inline]
    pub fn pop_scope(&mut self) {
        debug_assert!(
            self.scopes.len() > 1,
            "resolver bug: attempted to pop the global scope"
        );
        if let Some(mut s) = self.scopes.pop() {
            s.clear();
            self.free_scopes.push(s);
        }
    }

    /// Define `name` in the current (innermost) scope.
    ///
    /// Returns the previous symbol if one already existed **in the same scope**
    /// (shadowing an outer scope is not considered a duplicate).
    #[inline]
    pub fn define(&mut self, name: String, sym: Symbol) -> Option<Symbol> {
        let scope = self
            .scopes
            .last_mut()
            .expect("resolver bug: define called with no scopes");
        scope.insert(name, sym)
    }

    /// Look up `name` walking from the innermost scope outward.
    #[inline]
    pub fn lookup(&self, name: &str) -> Option<&Symbol> {
        for scope in self.scopes.iter().rev() {
            if let Some(sym) = scope.get(name) {
                return Some(sym);
            }
        }
        None
    }

    /// Current scope depth (0 = global, increases with each `push_scope`).
    pub fn depth(&self) -> usize {
        self.scopes.len()
    }

    /// Look up `name` and return the scope depth at which it was defined, or
    /// `None` if not found.  Depth 1 is the global scope.
    pub fn lookup_depth(&self, name: &str) -> Option<usize> {
        for (i, scope) in self.scopes.iter().enumerate().rev() {
            if scope.contains_key(name) {
                return Some(i + 1); // 1-based: 1 = global
            }
        }
        None
    }

    /// Return the name from the table that is closest to `name` — within a
    /// LENGTH-SCALED Levenshtein cutoff of `max(len, 3) / 3` — or `None`.
    ///
    /// Used to generate "did you mean …?" suggestions in E0001 diagnostics.
    ///
    /// **The cutoff scales, because a flat one is meaningless on short names.**
    /// It was a flat `≤ 3`, which for a four-character name admits candidates
    /// sharing one character. Measured against a scope holding `calculate`,
    /// `total` and the builtins, every short name that was NOT a typo still drew
    /// a confident suggestion:
    ///
    ///   rows → `pow`    data → `Var`    idx → `lidt`    foo → `floor`
    ///   nope → `exp`    item → `exec`   bar  → `Var`    val → `Var`
    ///
    /// Eight for eight. That is worse than saying nothing: this language's
    /// diagnostics are model-consumed, and an invented name — the signal that
    /// the model reached for something the language does not have — was being
    /// answered with an unrelated builtin stated as the likely fix. A reader
    /// who takes the advice writes `pow` where they meant a list.
    ///
    /// The cutoff is clamped to the distance function's own saturation point —
    /// see `suggestion_cutoff`, where the reason is spelled out.
    ///
    /// `max(len, 3) / 3` is rustc's cutoff. It keeps every real typo in the same
    /// measurement (`calculat`/`calcualte` → `calculate`, `totl`/`tota` →
    /// `total`) and drops seven of the eight above. The survivor is `bar` →
    /// `Var` at edit distance ONE, which is a plausible typo by any rule that
    /// suggests anything at all; the cutoff is not trying to encode taste, only
    /// to stop three-of-four characters differing from counting as "similar".
    ///
    /// **Ties break lexicographically, and that is load-bearing.** `scope.keys()`
    /// iterates a `HashMap`, whose order depends on a per-process random seed.
    /// The previous implementation kept whichever equidistant candidate it saw
    /// first, so the suggestion for an unchanged file changed between runs —
    /// measured at 12 invocations of one `axon check` yielding `exp` seven times
    /// and `pow` five. That makes diagnostics irreproducible, makes any test
    /// asserting on help text flaky, and tells an AI caller different things
    /// about the same program on successive attempts. Found by the
    /// verb-vs-`check` equivalence matrix, which caught `run` and `check`
    /// disagreeing on a diagnostic neither of them was doing anything wrong to.
    ///
    /// Lexicographic order is chosen because any total order fixes the bug and
    /// this one is the cheapest to state, to test, and to predict when reading
    /// the diagnostic.
    pub fn suggest(&self, name: &str) -> Option<String> {
        let mut best: Option<(usize, &str)> = None;
        for scope in &self.scopes {
            for key in scope.keys() {
                // `E` / `Var` / `P` are in BUILTINS only to silence E0001 for
                // `E[dist]` / `P(dist op k)` inside a refinement predicate —
                // they are not names anything can reference in expression
                // position. Left in the pool they hijacked the suggestion for
                // EVERY single-character unknown name (`y`, `n`, `i`, `x` …),
                // since a 1-char name is Levenshtein-1 from `E`. A wrong repair
                // hint is worse than none: it names something that cannot exist.
                if crate::builtins::is_prob_pred_ident(key) {
                    continue;
                }
                let dist = levenshtein(name, key);
                // Scaled to the name the author actually wrote, not to the
                // candidate: the question is how much of THEIR word survives.
                if dist <= crate::error::suggestion_cutoff(name) {
                    let better = match best {
                        None => true,
                        Some((prev_dist, prev_key)) => {
                            dist < prev_dist || (dist == prev_dist && key.as_str() < prev_key)
                        }
                    };
                    if better {
                        best = Some((dist, key));
                    }
                }
            }
        }
        best.map(|(_, s)| s.to_string())
    }

    /// A visible binding whose whole name sits INSIDE the unknown one, as
    /// snake_case segments.
    ///
    /// `suggest` above is edit-distance and only catches typos. It cannot
    /// catch the other way a name goes wrong, which is COMPOSITION: the author
    /// wanted the data in `rows` and reached for `last_rows_data`, a name that
    /// was never bound. Levenshtein puts those ten edits apart, so the
    /// diagnostic fell through to "introduce `last_rows_data` with `let …`" --
    /// advice that endorses the invention instead of pointing at the binding
    /// that already holds the data.
    ///
    /// Measured against the RLM harness this is the dominant error class when
    /// a caller is told a binding EXISTS but not what it holds: 7 of one arm's
    /// 8 errors in an 8-run sweep were an invented derived name over a bound
    /// one (`measurements/sweeps13-14-ablating-arm-a.txt`).
    ///
    /// Returns the candidate and whether it is a VALUE binding (as opposed to
    /// a function or type), because the two need different repair advice.
    ///
    /// Containment is required on SEGMENTS rather than as a raw substring, so
    /// `rows` matches `last_rows_data` but not `arrows`. Every segment of the
    /// candidate must appear in the unknown name; the best candidate is the
    /// one matching the most segments, then the shortest, then alphabetical.
    pub fn suggest_composed(&self, name: &str) -> Option<(String, bool)> {
        let parts: Vec<&str> = name.split('_').filter(|p| !p.is_empty()).collect();
        // A single-segment name has no composition to see through. Reporting
        // one would just be a noisier `suggest`.
        if parts.len() < 2 {
            return None;
        }
        let mut best: Option<(usize, usize, &str)> = None;
        for scope in &self.scopes {
            for (key, sym) in scope.iter() {
                if key == name {
                    continue;
                }
                // Builtins are deliberately out of scope. The measured class
                // is a name the AUTHOR bound, and the builtin table is large
                // and full of short segments (`len`, `min`, `max`), so
                // including it would answer `row_len` with "use `len`
                // directly" -- noise, and a different question from the one
                // this tier exists to answer. `suggest` and
                // `foreign_builtin_help` already cover builtin confusion.
                if matches!(sym, Symbol::Builtin { .. }) {
                    continue;
                }
                let kparts: Vec<&str> = key.split('_').filter(|p| !p.is_empty()).collect();
                if kparts.is_empty() || kparts.len() >= parts.len() {
                    continue;
                }
                if !kparts.iter().all(|kp| parts.contains(kp)) {
                    continue;
                }
                let cand = (kparts.len(), key.len(), key.as_str());
                let better = match best {
                    None => true,
                    Some((bn, blen, bkey)) => {
                        cand.0 > bn
                            || (cand.0 == bn
                                && (cand.1 < blen || (cand.1 == blen && cand.2 < bkey)))
                    }
                };
                if better {
                    best = Some(cand);
                }
            }
        }
        // The bool is "this is a value binding", which decides the wording:
        // telling the author to `let`-derive from a FUNCTION would be wrong
        // advice, and a hint that is confidently wrong is worse than none.
        best.map(|(_, _, key)| {
            let is_value = matches!(self.lookup(key), Some(Symbol::Local { .. }));
            (key.to_string(), is_value)
        })
    }

    /// Iterate over every symbol name currently visible (all scopes).
    ///
    /// Useful for diagnostics and future IDE tooling (dead_code suppressed
    /// until those callers land).
    #[allow(dead_code)]
    pub fn all_visible_names(&self) -> impl Iterator<Item = &str> {
        self.scopes
            .iter()
            .flat_map(|s| s.keys().map(String::as_str))
    }
}

/// Fix text for a declaration keyword borrowed from another language, or `None`.
///
/// `AXON_FOR_RLM.md` §1 names `const` and `var` among the habits models bring.
/// Unlike `mut`, they lex as ordinary identifiers, so they never reach the
/// parser as an error and `parse_help` is never called for them — they surface
/// as `E0001 cannot find name`, one tier lower. Same defect, different tier.
///
/// Kept as a closed table for the same reason as `parse_help`'s: a compiler hint
/// must be deterministic and offline, and one table is auditable.
fn foreign_keyword_help(name: &str) -> Option<String> {
    let (lang, fix) = match name {
        "const" => ("Rust/JS", "`let NAME = …` — Axon bindings are immutable by default"),
        "var" => ("JS/Go", "`let NAME = …`"),
        "let" => ("(shadowed)", "`let NAME = …`"),
        "def" | "func" | "fun" => ("Python/Go", "`fn NAME(arg: i64) -> i64 { … }`"),
        "function" => ("JS", "`fn NAME(arg: i64) -> i64 { … }`"),
        "elif" => ("Python", "`else if`"),
        "null" | "nil" | "None" => ("Python/JS/Go", "`Option`: `None` is written as the `Option` variant, and a missing value is `Option<T>` rather than a null"),
        // The logical operators. `and`/`or` normally surface one tier up (they
        // ARE the unexpected token, so `parse_help` sees them), but `not` leads
        // its expression: `if not (found)` parses as a CALL to `not`, reaches
        // the resolver, and used to be answered with the generic "introduce
        // `not` with `let not = …`" — advice to bind a variable named `not`,
        // which cannot be what the author meant.
        "not" => ("Python/Ruby", "`!`"),
        "and" => ("Python/Ruby", "`&&`"),
        "or" => ("Python/Ruby", "`||`"),
        "true_" | "True" => ("Python", "`true`"),
        "False" => ("Python", "`false`"),
        // CS3-5 row 9: `loop { … }` parses as the name `loop` followed by a
        // block, so it used to be answered "introduce `loop` with `let loop`".
        "loop" => ("Rust", "`while true { … }` — `break` leaves it"),
        // Deliberately NOT listed: `print`, `len` and friends are real Axon
        // builtins. A row here for a name that resolves would be unreachable;
        // a row for one that does not would tell the reader something false.
        _ => return None,
    };
    Some(format!(
        "`{name}` is not an Axon keyword (it is {lang}) — write {fix}"
    ))
}

/// A name borrowed from another language's standard library, mapped to the Axon
/// builtin that does the job.
///
/// Sibling of [`foreign_keyword_help`], and for the same reason: the spelling
/// suggestion does not merely miss these, it points the reader at the WRONG
/// function. Measured against what a model actually writes:
///
/// | written | spelling suggestion | correct |
/// |---|---|---|
/// | `str_to_int` | `str_count` | `parse_int` |
/// | `arr_len`    | `str_len`   | `len` |
/// | `create_file`| `read_file` | `write_file` |
/// | `str_cat`    | `str_count` | `+` |
///
/// Four of five suggestions sent a repair attempt at a function with the wrong
/// signature and the wrong meaning. Confidently-wrong advice costs more than
/// silence, because it gets followed.
///
/// The rows are names observed in real model output, not a guess at what someone
/// might type. `PREFIX_MISREACH` covers the family-prefix habit (`arr_*`) that no
/// fixed list can enumerate.
fn foreign_builtin_help(name: &str) -> Option<String> {
    let fix: &str = match name {
        // Conversion. Every neighbouring language spells these differently and
        // none of them spells it `parse_int`.
        "str_to_int" | "to_int" | "int" | "parse_i64" | "atoi" | "str_to_i64" => {
            "`parse_int(s)` — it returns `Result<i64, str>`, so `match` it or use `?`"
        }
        "str_to_float" | "to_float" | "float" | "parse_f64" => {
            "`parse_float(s)` — it returns `Result<f64, str>`"
        }
        "int_to_str" | "str_of" | "string" | "to_string" | "itoa" => "`to_str(n)`",
        // Concatenation. `+` on two strings is the answer since the checker
        // stopped refusing it; `str_concat` has never existed.
        "str_cat" | "str_concat" | "concat" | "str_append" | "strcat" => {
            "`a + b` — `+` concatenates two `str` (and two arrays)"
        }
        // Length. `len` is polymorphic over str and arrays; there is no
        // per-type length function despite the `str_len` alias existing.
        "arr_len" | "array_len" | "list_len" | "length" | "size" | "count" => {
            "`len(x)` — one polymorphic length for both `str` and arrays"
        }
        // Files. `write_file` both creates and truncates, so the create/open
        // step every other language needs does not exist here.
        "create_file" | "file_create" | "open" | "file_open" | "fopen" | "write" | "write_line"
        | "writelines" | "file_write" => {
            "`write_file(path, contents)` — it creates or truncates in one call, so there is no \
             separate open/create step. To build a file up, `append_file(path, more)`; to write \
             lines, `write_file(path, str_join(lines, \"\\n\"))`"
        }
        "read_lines" | "readlines" | "file_read" | "file_lines" => {
            "`str_split(contents, \"\\n\")` after `read_file(path)` — there is no line-oriented \
             read"
        }
        "file_size_bytes" | "stat" | "filesize" | "getsize" => "`file_size(path)`",
        // Collections the model reaches for by analogy.
        "dict_get_default" | "dict_lookup" | "get" => {
            "`dict_get_or(d, k, default)` — `dict_get` returns `Option<T>`"
        }
        "dict_add" | "dict_put" | "dict_insert" | "set" => "`dict_set(d, k, v)`",
        "dict_count" | "dict_tally" | "counter" | "Counter" => {
            "`dict_inc(d, k)` — increments, creating the key at 0 first"
        }
        // Names whose Axon equivalent EXISTS but is spelled differently. Each
        // of these previously fell through to the generic "the `arr_`/`str_`
        // family is a fixed set" answer, which tells a reader the name is wrong
        // and not what to write — while `arr_sort` two rows down has named its
        // replacement all along. Every substitution below was run before being
        // suggested; a hint naming something that does not work is worse than
        // the generic line it replaces.
        // `builtin_for_foreign_name` declines any name containing `_`, so the
        // both-families answer it now gives `contains`/`reverse`/`repeat` never
        // reaches `index_of` — which is not prefixed, just spelled with an
        // underscore. Answered here instead of loosening that guard, which
        // exists to stop `arr_foo` being retried as `arr_arr_foo`.
        "index_of" | "indexof" | "find_index" | "position" => {
            "`str_index_of(s, sub)` for a string, `arr_index_of(xs, x)` for an array — \
             both return `Option`"
        }
        "str_lines" | "lines" | "splitlines" | "str_split_lines" => {
            "`str_split(s, \"\\n\")` — there is no line-specific split"
        }
        "str_is_empty" | "is_empty" | "empty" | "str_empty" => {
            "`str_len(s) == 0` — emptiness is a length test, not its own builtin"
        }
        "arr_first" | "first" | "head" | "arr_head" => {
            "`xs[0]` — index it; there is no first/last accessor"
        }
        "arr_last" | "last" | "arr_tail" => "`xs[len(&xs) - 1]` — index from the length",
        // `sum` previously reached `arr_sum_by` through the mechanical prefix
        // lookup, which is reachable but indirect: `arr_sum_by` takes a
        // PROJECTION, and a reader who wrote `sum(xs)` has none, so they arrive
        // needing to discover `|v| v`. Name the direct form first and keep the
        // projection form, since both are real answers to different questions.
        "arr_sum" | "sum" | "total" => {
            "`arr_sum_i64(&xs)` or `arr_sum_f64(&xs)` — summing names its element \
             type; use `arr_sum_by(xs, |v| …)` to sum a projection instead"
        }
        "arr_flat_map" | "flat_map" | "flatMap" | "concat_map" => {
            "`arr_flatten(&arr_map(&xs, f))` — map then flatten"
        }
        "str_strip_prefix" | "strip_prefix" | "removeprefix" | "str_trim_prefix" => {
            "`if str_starts_with(s, p) { str_slice(s, str_len(p), str_len(s)) }` — \
             there is no strip; test then slice"
        }
        "arr_sort" | "sort" | "sorted" => {
            "`arr_sort_by(xs, |a, b| a - b)` — sorting always takes a comparator"
        }
        "arr_append" | "list_append" | "append" | "push" => "`arr_push(xs, x)` — it returns a NEW array",
        "split" | "str_to_arr" => "`str_split(s, sep)`",
        "join" | "arr_join" | "arr_to_str" => "`str_join(parts, sep)`",
        // Runtime type introspection. There is NO substitution to offer, so this
        // arm returns early with an explanation instead of a "write X" — the
        // generic table shape would have to invent a replacement, and a
        // confidently-wrong suggestion costs more than silence because it gets
        // followed.
        //
        // Measured: `type_of` was the SECOND-largest cause of failure on the
        // tasks_hard set (6 of 36 attempts), reached for on the
        // heterogeneous-nested-structure task. Until now it fell through to the
        // undefined-name default, whose advice — "introduce `type_of` with
        // `let type_of = …`" — is actively useless for a language feature that
        // cannot exist.
        "type_of" | "typeof" | "type" | "isinstance" | "is_a" | "get_type"
        | "type_name" | "reflect" | "instanceof" => {
            return Some(format!(
                "`{name}` cannot exist in Axon — types are static, so there is no runtime type introspection to call. If a value can be one of several shapes, make that explicit with an enum and `match` on it: `type Shape = Num {{ v: i64 }} | Text {{ v: str }}`, construct with `Shape::Num {{ v: 7 }}`, then `match x {{ Shape::Num {{ v }} => …  Shape::Text {{ v }} => … }}` — arms name the VARIANT PATH and destructure with braces, not `Num(n)`"
            ))
        }
        _ => return prefix_misreach_help(name),
    };
    Some(format!("`{name}` does not exist in Axon — write {fix}"))
}

/// Every key [`foreign_builtin_help`] answers, for the tests to walk.
///
/// A second list is a drift risk, so the tests use it to hold the match itself
/// honest: each key must actually be answered, and none may be a real builtin.
#[cfg(test)]
const FOREIGN_BUILTIN_KEYS: &[&str] = &[
    // Names whose Axon spelling exists but differs (see the rows above).
    "index_of",
    "indexof",
    "find_index",
    "position",
    "str_lines",
    "lines",
    "splitlines",
    "str_split_lines",
    "str_is_empty",
    "is_empty",
    "empty",
    "str_empty",
    "arr_first",
    "first",
    "head",
    "arr_head",
    "arr_last",
    "last",
    "arr_tail",
    "arr_sum",
    "sum",
    "total",
    "arr_flat_map",
    "flat_map",
    "flatMap",
    "concat_map",
    "str_strip_prefix",
    "strip_prefix",
    "removeprefix",
    "str_trim_prefix",
    // Runtime type introspection — answered with an explanation rather than a
    // substitution, since Axon cannot have it. Listed here so `every_key_is_answered`
    // and the no-clash check walk them like every other key.
    "type_of",
    "typeof",
    "type",
    "isinstance",
    "is_a",
    "get_type",
    "type_name",
    "reflect",
    "instanceof",
    "str_to_int",
    "to_int",
    "int",
    "parse_i64",
    "atoi",
    "str_to_i64",
    "str_to_float",
    "to_float",
    "float",
    "parse_f64",
    "int_to_str",
    "str_of",
    "string",
    "to_string",
    "itoa",
    "str_cat",
    "str_concat",
    "concat",
    "str_append",
    "strcat",
    "arr_len",
    "array_len",
    "list_len",
    "length",
    "size",
    "count",
    "create_file",
    "file_create",
    "open",
    "file_open",
    "fopen",
    "write",
    "write_line",
    "writelines",
    "file_write",
    "read_lines",
    "readlines",
    "file_read",
    "file_lines",
    "file_size_bytes",
    "stat",
    "filesize",
    "getsize",
    "dict_get_default",
    "dict_lookup",
    "get",
    "dict_add",
    "dict_put",
    "dict_insert",
    "set",
    "dict_count",
    "dict_tally",
    "counter",
    "Counter",
    "arr_sort",
    "sort",
    "sorted",
    "arr_append",
    "list_append",
    "append",
    "push",
    "split",
    "str_to_arr",
    "join",
    "arr_join",
    "arr_to_str",
];

/// The habit no fixed table can cover: inventing a name from a family prefix.
///
/// A model told that `arr_*` functions exist will write `arr_len`, `arr_first`,
/// `arr_last` — plausible names assembled from a real prefix. Naming the family
/// without pinning members is what produced these, so the help says where the
/// real list is instead of guessing which member was meant.
fn prefix_misreach_help(name: &str) -> Option<String> {
    let family = ["arr_", "dict_", "str_"]
        .into_iter()
        .find(|p| name.starts_with(p))?;
    Some(format!(
        "`{name}` does not exist — the `{family}` family is a fixed set, not a naming pattern, so \
         a plausible-looking name is not necessarily a real one"
    ))
}

impl Default for SymbolTable {
    fn default() -> Self {
        Self::new()
    }
}

// ── ResolveResult ─────────────────────────────────────────────────────────────

/// The complete output of the resolution pass.
pub struct ResolveResult {
    /// Symbol table after resolution (includes all top-level and local bindings
    /// that survived to the end of their scopes).
    pub table: SymbolTable,
    /// Error diagnostics.  All have `severity == Severity::Error`.
    pub errors: Vec<Diagnostic>,
    /// Warning diagnostics (e.g. W0001 for unknown attributes).
    pub warnings: Vec<Diagnostic>,
    /// Informational diagnostics (e.g. I0001 for deferred attributes).
    ///
    /// **Deliberately not surfaced by either pipeline**, and that is not an
    /// oversight to fix. I0001 dates from Phase 1, when `@[agent]`/`@[goal]`
    /// and friends were parsed and ignored. Most of `DEFERRED_ATTRS` is now
    /// enforced — `@[contained]` raises E1001/E1004, `@[verify]` gates at
    /// runtime, `@[adaptive]` drives the optimizer — so emitting "deferred
    /// attribute" would be stale on 33 of the 174 example programs and, for
    /// `@[contained]`, actively wrong about a capability check that does run.
    ///
    /// Wiring this up therefore needs the CONTENT rethought first, not just a
    /// consumer added. Kept as a field because the resolver still populates it
    /// and a caller may want it for tooling.
    pub infos: Vec<Diagnostic>,
}

// ── Resolver ──────────────────────────────────────────────────────────────────

struct Resolver<'a> {
    file: &'a str,
    table: SymbolTable,
    errors: Vec<Diagnostic>,
    warnings: Vec<Diagnostic>,
    infos: Vec<Diagnostic>,
    /// Span of the statement currently being resolved.  The `Expr` enum has no
    /// per-variant span field, so we track the enclosing statement's span and
    /// attach it to undefined-name / shadowing diagnostics.
    current_span: crate::span::Span,
    /// Names of top-level generic fns (`fn id<T>(..)`). A generic fn has no
    /// single runtime instantiation, so naming one as a VALUE is refused
    /// (see [`Resolver::check_fn_value_ref`]).
    generic_fns: std::collections::HashSet<String>,
    /// Names of top-level `let` constants. One defines a `Symbol::Fn` and may
    /// replace a builtin's symbol, but it is a constant, not a fn shadowing
    /// the builtin, so [`Resolver::check_fn_value_ref`] lets its value through.
    top_level_lets: std::collections::HashSet<String>,
    /// Set by the `Call` arm immediately before resolving a plain-`Ident`
    /// callee, and consumed by the `Ident` arm: `f(x)` names `f` in CALL
    /// position, which is not a use of `f` as a first-class value.
    ident_is_callee: bool,
    /// Set while a predicate is resolved ([`Resolver::resolve_predicate`]): a
    /// name nothing binds in it is that predicate's code, never E0001.
    predicate: Option<PredicateScope>,
}

/// A predicate being resolved (CS-1): the code and wording of an unbound name.
struct PredicateScope {
    code: &'static str,
    /// What the predicate is, e.g. "refinement predicate of `Pos`".
    subject: String,
    hint: String,
}

impl<'a> Resolver<'a> {
    fn new(file: &'a str) -> Self {
        Self {
            file,
            table: SymbolTable::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            infos: Vec::new(),
            current_span: crate::span::Span::dummy(),
            generic_fns: std::collections::HashSet::new(),
            top_level_lets: std::collections::HashSet::new(),
            ident_is_callee: false,
            predicate: None,
        }
    }

    // ── Diagnostic helpers ────────────────────────────────────────────────

    fn emit_error(&mut self, d: Diagnostic) {
        self.errors.push(d);
    }

    /// Emit E0002 for each duplicated name in a definition's name list (function
    /// parameters, struct fields, enum variants). The SECOND+ occurrence is the
    /// error — a duplicate `fn f(x, x)` / `type P {x, x}` / `enum S = A | A` was
    /// silently accepted, with the later one shadowing the earlier (params/fields
    /// last-wins at runtime), an unambiguous bug. `kind` is the noun used in the
    /// message ("parameter", "field", "variant").
    fn check_duplicate_names<'n>(
        &mut self,
        names: impl IntoIterator<Item = &'n str>,
        kind: &str,
        owner: &str,
        span: crate::span::Span,
    ) {
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for name in names {
            if !seen.insert(name) {
                self.emit_error(
                    Diagnostic::error(
                        E0002,
                        format!("{kind} `{name}` is declared more than once in {owner}"),
                    )
                    .with_file(self.file)
                    .with_span(span)
                    .with_fix(format!("rename or remove the duplicate {kind} `{name}`")),
                );
            }
        }
    }

    /// CS-12: refuse (E0005) a struct/enum definition named like a builtin
    /// type. `Type::from_name` resolves those names before any user type, so
    /// `type Unit = { n: i64 }` was accepted and then meant `()` at every use.
    /// (A named refinement reusing one is already E0002, in `resolve_items`.)
    fn refuse_builtin_type_name(&mut self, name: &str, span: crate::span::Span) {
        let builtin = crate::types::Type::from_name(name).is_some()
            || matches!(name, "Option" | "Result" | "Uncertain" | "Temporal");
        if builtin {
            self.emit_error(
                Diagnostic::error(
                    E0005,
                    format!("`{name}` is a builtin type name; rename the type"),
                )
                .with_file(self.file)
                .with_span(span),
            );
        }
    }

    fn emit_info(&mut self, d: Diagnostic) {
        self.infos.push(d);
    }

    fn emit_warning(&mut self, d: Diagnostic) {
        self.warnings.push(d);
    }

    /// A name in VALUE position (anything but the plain-ident callee of a call)
    /// that resolves to a function. A non-generic user fn is a first-class value
    /// — it evaluates to a closure with no captures, exactly as an equivalent
    /// lambda would — so it is accepted. Three kinds of name have no such
    /// value and are refused here, at check time, rather than reaching run time:
    ///
    /// - a BUILTIN: builtins are dispatched by name at the call site and many are
    ///   polymorphic or argument-shape-dependent, so there is no single function
    ///   value either engine could hand out;
    /// - a GENERIC fn: it has no single instantiation to take the address of;
    /// - a user fn that SHADOWS a builtin (W0003): the name means what it means
    ///   in a call without a `&mut` argument (`call_prefers_builtin`), which is
    ///   the builtin (O-CS-03). A top-level `let` of that name is a constant,
    ///   not a fn, and stays its own value.
    ///
    /// All get the same repair: a lambda that calls the function by name.
    fn check_fn_value_ref(&mut self, name: &str) {
        let builtin_params = || -> Vec<String> {
            BUILTINS
                .iter()
                .find(|b| b.name == name)
                .map(|b| b.params.iter().map(|(p, _)| p.to_string()).collect())
                .unwrap_or_default()
        };
        // (the message's subject, the fix-it's lead, the lambda's params, and
        // whether they are a builtin's: those are untyped in the fix-it)
        let (what, fix, params, builtin) = match self.table.lookup(name) {
            Some(Symbol::Builtin { .. }) => (
                format!("`{name}` is a builtin, which"),
                "wrap it in a lambda".to_string(),
                builtin_params(),
                true,
            ),
            Some(Symbol::Fn { param_names, .. }) if self.generic_fns.contains(name) => (
                format!("`{name}` is a generic function, which"),
                "wrap it in a lambda".to_string(),
                param_names.clone(),
                false,
            ),
            Some(Symbol::Fn { .. })
                if crate::builtins::call_prefers_builtin(name, false)
                    && !self.top_level_lets.contains(name) =>
            {
                (
                    format!(
                        "`{name}` names the builtin `{name}` here (your `fn {name}` shadows \
                         it, W0003), and a builtin"
                    ),
                    format!(
                        "rename your `fn {name}` to pass it by name, or wrap the builtin in a \
                         lambda"
                    ),
                    builtin_params(),
                    true,
                )
            }
            _ => return,
        };
        let list = params.join(", ");
        let typed = if builtin {
            list.clone()
        } else {
            params
                .iter()
                .map(|p| format!("{p}: <type>"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let d = Diagnostic::error(
            crate::error::E0306,
            format!(
                "{what} cannot be used as a value — only a non-generic user-defined `fn` can \
                 be passed, stored or bound by name"
            ),
        )
        .with_file(self.file)
        .with_span(self.current_span)
        .with_fix(format!("{fix} — `|{typed}| {name}({list})`"));
        self.emit_error(d);
    }

    /// A name that resolves to a MODULE, a TYPE (a struct, alias or type
    /// parameter) or an ENUM, written where a value or a callee goes. None of
    /// these has a run-time value: a module's items are merged into the
    /// program by `use` and never reached through the module's name, and a
    /// type or enum is only ever named by a literal (`P { x: 1 }`, `S::A`) or
    /// in a type position. Both engines had no binding for the name, so `let f
    /// = n.add2`, `let k = T` and `P(1)` checked clean and then panicked
    /// ("undefined identifier", "call to unknown function", O-SF-03). Returns
    /// whether the name was refused.
    fn refuse_non_value_name(&mut self, name: &str, is_callee: bool) -> bool {
        let (kind, fix) = match self.table.lookup(name) {
            Some(Symbol::Mod { .. }) => (
                "a module",
                format!(
                    "a module's items are merged into this program by `use`, not reached \
                     through its name — import the item with `use {name}.{{item}}` and refer \
                     to it as `item`"
                ),
            ),
            Some(Symbol::Type { .. }) => (
                "a type",
                "a type has no value at run time — build a value with a struct literal \
                 (`Name { field: … }`) or take one as a parameter"
                    .to_string(),
            ),
            Some(Symbol::Enum { .. }) => (
                "an enum",
                format!("an enum has no value at run time — name one of its variants, `{name}::Variant`"),
            ),
            _ => return false,
        };
        let what = if is_callee {
            "called"
        } else {
            "used as a value"
        };
        self.emit_error(
            Diagnostic::error(
                crate::error::E0404,
                format!("`{name}` is {kind}, which cannot be {what}"),
            )
            .with_file(self.file)
            .with_span(self.current_span)
            .with_fix(fix),
        );
        true
    }

    // ── Pass 1: collect top-level names ──────────────────────────────────

    fn collect_top_level(&mut self, program: &Program) {
        // Seed builtins first so user-defined names can shadow them and so the
        // duplicate check distinguishes user↔builtin from user↔user collisions.
        for b in BUILTINS {
            let sym = Symbol::Builtin {
                name: b.name.to_string(),
            };
            // Builtins are pre-loaded; if a user redefines one we let it shadow
            // silently (the type-checker can warn later).
            self.table.define(b.name.to_string(), sym);
        }

        // Named refinements and trait impls live outside the value/type symbol
        // table, so their duplicates are tracked here. Every definition in the
        // merged program is unique: a later one silently replacing an earlier
        // one is how an imported module (a candidate, say) displaced a suite
        // helper's constant, refinement or impl method (v0.22 G01, FG-066).
        let mut refinements: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut impls: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        // What a method call DISPATCHES on: the interpreter keys methods by
        // (receiver type name, method name), whatever trait supplied them. Two
        // impls of DIFFERENT traits naming one method for one type (or a
        // `Box<i64>` impl beside a `Box<T>` one) used to be accepted, and the
        // later silently replaced the earlier — so a candidate's
        // `impl Other for SuiteType { fn m … }` changed what the operator's
        // own `x.m()` ran (PCI 2b, executed). Unique by dispatch key instead.
        let mut dispatch: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        let mut traits: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let dup = |this: &mut Self, what: String, span: crate::span::Span| {
            this.emit_error(
                Diagnostic::error(
                    E0002,
                    format!("{what} is defined more than once in this program"),
                )
                .with_file(this.file)
                .with_span(span)
                .with_fix("rename one of the definitions, or remove the duplicate".to_string()),
            );
        };

        for item in &program.items {
            match item {
                Item::FnDef(f) => {
                    // Duplicate parameter names (`fn f(x, x)`): the later one
                    // shadows the earlier (last-wins at the call), so the first is
                    // unreachable — an unambiguous bug.
                    self.check_duplicate_names(
                        f.params.iter().map(|p| p.name.as_str()),
                        "parameter",
                        &format!("`{}`", f.name),
                        f.span,
                    );
                    let sym = Symbol::Fn {
                        name: f.name.clone(),
                        param_names: f.params.iter().map(|p| p.name.clone()).collect(),
                    };
                    if !f.generic_params.is_empty() {
                        self.generic_fns.insert(f.name.clone());
                    }
                    if let Some(prev) = self.table.define(f.name.clone(), sym) {
                        if matches!(prev, Symbol::Builtin { .. }) {
                            // User↔builtin collision. A plain call reaches the
                            // builtin (`call_prefers_builtin`), so this user fn
                            // never runs for it (BUG_HUNT #33); check types the
                            // call against the builtin (CS-4). Warn so the user
                            // renames. `P`/`E`/`Var` fall through to the user
                            // fn, so they are not shadowed and draw no warning.
                            if crate::builtins::call_prefers_builtin(&f.name, false) {
                                self.emit_warning(
                                    Diagnostic::warning(
                                        W0003,
                                        format!(
                                            "fn `{}` shadows the builtin `{}` — the builtin takes \
                                             precedence, so this function will not be called, \
                                             except with a `&mut` argument",
                                            f.name, f.name
                                        ),
                                    )
                                    .with_file(self.file)
                                    .with_span(f.span)
                                    .with_fix(format!(
                                        "rename `{}` to avoid the builtin (the call site resolves \
                                         to the builtin, not your function)",
                                        f.name
                                    )),
                                );
                            }
                        } else {
                            // True user↔user duplicate.
                            self.emit_error(
                                Diagnostic::error(
                                    E0002,
                                    format!(
                                        "the name `{}` is defined more than once in this module",
                                        f.name
                                    ),
                                )
                                .with_file(self.file)
                                .with_span(f.span)
                                .with_fix(format!(
                                    "rename one of the `{}` definitions, or remove the duplicate",
                                    f.name
                                )),
                            );
                        }
                    }
                }
                Item::TypeDef(t) => {
                    self.refuse_builtin_type_name(&t.name, t.span);
                    // Duplicate struct fields (`type P = { x, x }`): last-wins,
                    // so the first field is silently dropped.
                    self.check_duplicate_names(
                        t.fields.iter().map(|fld| fld.name.as_str()),
                        "field",
                        &format!("struct `{}`", t.name),
                        t.span,
                    );
                    let sym = Symbol::Type {
                        name: t.name.clone(),
                    };
                    if let Some(prev) = self.table.define(t.name.clone(), sym) {
                        if !matches!(prev, Symbol::Builtin { .. }) {
                            self.emit_error(
                                Diagnostic::error(
                                    E0002,
                                    format!(
                                        "the type `{}` is defined more than once in this module",
                                        t.name
                                    ),
                                )
                                .with_file(self.file)
                                .with_span(t.span)
                                .with_fix(format!(
                                    "rename one of the `{}` types, or remove the duplicate",
                                    t.name
                                )),
                            );
                        }
                    }
                }
                Item::EnumDef(e) => {
                    self.refuse_builtin_type_name(&e.name, e.span);
                    // Duplicate enum variants (`type S = A | A | B`).
                    self.check_duplicate_names(
                        e.variants.iter().map(|v| v.name.as_str()),
                        "variant",
                        &format!("enum `{}`", e.name),
                        e.span,
                    );
                    let sym = Symbol::Enum {
                        name: e.name.clone(),
                    };
                    if let Some(prev) = self.table.define(e.name.clone(), sym) {
                        if !matches!(prev, Symbol::Builtin { .. }) {
                            self.emit_error(
                                Diagnostic::error(
                                    E0002,
                                    format!(
                                        "the enum `{}` is defined more than once in this module",
                                        e.name
                                    ),
                                )
                                .with_file(self.file)
                                .with_span(e.span)
                                .with_fix(format!(
                                    "rename one of the `{}` enums, or remove the duplicate",
                                    e.name
                                )),
                            );
                        }
                    }
                    // Fix #11: register each variant name as a value-level symbol
                    // so that typos in patterns produce E0001.
                    for variant in &e.variants {
                        let variant_sym = Symbol::Enum {
                            name: format!("{}::{}", e.name, variant.name),
                        };
                        // Use the qualified name as the key so variant names don't
                        // shadow each other across enums; the resolver checks the
                        // qualified "EnumName::VariantName" form in patterns.
                        self.table
                            .define(format!("{}::{}", e.name, variant.name), variant_sym);
                    }
                }
                Item::ModDecl(m) => {
                    let sym = Symbol::Mod {
                        name: m.name.clone(),
                    };
                    // Duplicate module declarations are an error.
                    if let Some(prev) = self.table.define(m.name.clone(), sym) {
                        if !matches!(prev, Symbol::Builtin { .. }) {
                            self.emit_error(
                                Diagnostic::error(
                                    E0002,
                                    format!("module `{}` is declared more than once", m.name),
                                )
                                .with_file(self.file),
                            );
                        }
                    }
                }
                Item::UseDecl(_) => {
                    // UseDecls are handled in pass 2 after all module names are known.
                }
                Item::ImplBlock(b) => {
                    // Bodies are processed in a dedicated pass; uniqueness here.
                    let key = (b.trait_name.clone(), format!("{:?}", b.for_type));
                    if !impls.insert(key) {
                        dup(
                            self,
                            format!(
                                "`impl {} for {}`",
                                b.trait_name,
                                crate::checker::axon_type_name(&b.for_type)
                            ),
                            b.span,
                        );
                    } else {
                        let tn = crate::interp::type_name_of(&b.for_type);
                        for m in &b.methods {
                            if !dispatch.insert((tn.clone(), m.name.clone())) {
                                dup(
                                    self,
                                    format!(
                                        "the method `{}` on `{tn}` (a method call cannot tell \
                                         two impls apart)",
                                        m.name
                                    ),
                                    m.span,
                                );
                            }
                        }
                    }
                }
                Item::TraitDef(t) => {
                    // Phase 3: trait blocks processed in a dedicated pass;
                    // uniqueness here.
                    if !traits.insert(t.name.as_str()) {
                        dup(self, format!("the trait `{}`", t.name), t.span);
                    }
                }
                Item::LetDef { name, span, .. } => {
                    self.top_level_lets.insert(name.clone());
                    let sym = Symbol::Fn {
                        name: name.clone(),
                        param_names: vec![],
                    };
                    if let Some(prev) = self.table.define(name.clone(), sym) {
                        if !matches!(prev, Symbol::Builtin { .. }) {
                            dup(self, format!("the constant `{name}`"), *span);
                        }
                    }
                }
                Item::RefineDef(r) => {
                    // Phase 5: a named refinement is a type alias; it introduces a
                    // type name, not a value — but it must be unique.
                    if !refinements.insert(r.name.as_str()) {
                        dup(self, format!("the refinement type `{}`", r.name), r.span);
                    }
                }
            }
        }
        // A named refinement shares the TYPE namespace. Named `i64` (or after a
        // struct/enum), its predicate became a precondition of every parameter
        // of that type in the merged program — candidate code injected into the
        // entry of the operator's own helpers (PCI candidate-1 review, executed:
        // a signed-off pass). Checked after the pass so order does not matter.
        const BUILTIN_GENERICS: &[&str] = &["Option", "Result", "Chan"];
        // Every GENERIC PARAMETER in the merged program is a type-level name
        // too: a candidate `type T = … where P` became a precondition of the
        // operator's own `fn same<T>` (PCI candidate-2 review, executed: a
        // signed-off pass). The set is every name a type position can resolve
        // to; a refinement must be disjoint from all of it.
        let mut generic_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for item in &program.items {
            let gss: Vec<&Vec<String>> = match item {
                Item::FnDef(f) => vec![&f.generic_params],
                Item::TypeDef(t) => vec![&t.generic_params],
                Item::EnumDef(e) => vec![&e.generic_params],
                Item::TraitDef(t) => vec![&t.generic_params],
                Item::ImplBlock(b) => std::iter::once(&b.generic_params)
                    .chain(b.methods.iter().map(|m| &m.generic_params))
                    .collect(),
                Item::LetDef { .. } | Item::ModDecl(_) | Item::UseDecl(_) | Item::RefineDef(_) => {
                    vec![]
                }
            };
            for gs in gss {
                generic_names.extend(gs.iter().map(String::as_str));
            }
        }
        for item in &program.items {
            if let Item::RefineDef(r) = item {
                let n = r.name.as_str();
                let taken = crate::types::Type::from_name(n).is_some()
                    || BUILTIN_GENERICS.contains(&n)
                    || generic_names.contains(n)
                    // The names the checker accepts as a type with no
                    // definition (`Dict`, `Goal`, ...): EXACT names, as the
                    // checker matches them since amendment 117. A refinement
                    // `GoalScore` reuses nothing (S7-UnsealedParity-6).
                    || crate::checker::DEFERRED_PREFIXES.contains(&n)
                    || matches!(
                        self.table.lookup(n),
                        Some(Symbol::Type { .. }) | Some(Symbol::Enum { .. })
                    );
                if taken {
                    dup(
                        self,
                        format!("the type name `{n}` (a refinement cannot reuse a type's name)"),
                        r.span,
                    );
                }
            }
        }
    }

    // ── Sealed modules (Protected Check Isolation) ───────────────────────

    /// Refuse (E0004) any identifier in a SEALED item that names a global the
    /// unsealed program defines. Every expression the item carries is walked
    /// — body, `@[verify]` predicate, refinement predicate, struct `where`,
    /// `let` initializer — because predicates are where candidate code reached
    /// the operator before. The walk does not model local shadowing, so a
    /// candidate local that happens to share a suite global's name is refused
    /// too: that errs toward refusal, never toward access.
    fn check_sealed(&mut self, program: &Program, sealed: &[std::path::PathBuf]) {
        let is_sealed = |span: crate::span::Span| span_in_sealed(span, sealed);
        let item_span = |item: &Item| -> Option<crate::span::Span> {
            match item {
                Item::FnDef(f) => Some(f.span),
                Item::TypeDef(t) => Some(t.span),
                Item::EnumDef(e) => Some(e.span),
                Item::TraitDef(t) => Some(t.span),
                Item::ImplBlock(b) => Some(b.span),
                Item::RefineDef(r) => Some(r.span),
                Item::LetDef { span, .. } => Some(*span),
                Item::ModDecl(_) | Item::UseDecl(_) => None,
            }
        };
        fn global_name(item: &Item) -> Option<&str> {
            match item {
                Item::FnDef(f) => Some(f.name.as_str()),
                Item::TypeDef(t) => Some(t.name.as_str()),
                Item::EnumDef(e) => Some(e.name.as_str()),
                Item::TraitDef(t) => Some(t.name.as_str()),
                Item::RefineDef(r) => Some(r.name.as_str()),
                Item::LetDef { name, .. } => Some(name.as_str()),
                // A module name is not a value the candidate can misuse — and
                // the suite's `mod f` names the CANDIDATE's own module, so
                // counting it refused an honest candidate's local `f`.
                Item::ModDecl(_) | Item::ImplBlock(_) | Item::UseDecl(_) => None,
            }
        }
        // The operator's globals: everything an UNSEALED item defines.
        let suite: std::collections::HashSet<&str> = program
            .items
            .iter()
            .filter(|it| !item_span(it).is_some_and(is_sealed))
            .filter_map(global_name)
            .collect();
        for item in &program.items {
            let Some(span) = item_span(item).filter(|s| is_sealed(*s)) else {
                continue;
            };
            let mut exprs: Vec<&Expr> = Vec::new();
            let mut fns: Vec<&FnDef> = Vec::new();
            // TYPE positions too (C9 round 4, PSV-1, amendment 53): a
            // signature, a field, an impl header, a bound or an annotation
            // naming an operator type or trait is the same reach into the
            // operator's code as an expression naming it. `generics` are the
            // item's own type parameters, which are local names.
            let mut types: Vec<&crate::ast::AxonType> = Vec::new();
            let mut names: Vec<&str> = Vec::new();
            let mut generics: Vec<&str> = Vec::new();
            match item {
                Item::FnDef(f) => fns.push(f),
                Item::ImplBlock(b) => {
                    fns.extend(b.methods.iter());
                    types.push(&b.for_type);
                    names.push(&b.trait_name);
                    generics.extend(b.generic_params.iter().map(String::as_str));
                    names.extend(
                        b.generic_bounds
                            .iter()
                            .flat_map(|(_, ts)| ts)
                            .map(String::as_str),
                    );
                }
                Item::RefineDef(r) => {
                    exprs.push(&r.predicate);
                    types.push(&r.base);
                }
                Item::TypeDef(t) => {
                    exprs.extend(t.refinement.as_deref());
                    types.extend(t.fields.iter().map(|f| &f.ty));
                    generics.extend(t.generic_params.iter().map(String::as_str));
                }
                Item::EnumDef(e) => {
                    types.extend(e.variants.iter().flat_map(|v| &v.fields).map(|f| &f.ty));
                    generics.extend(e.generic_params.iter().map(String::as_str));
                }
                Item::TraitDef(t) => {
                    for m in &t.methods {
                        types.extend(m.params.iter().map(|p| &p.ty));
                        types.extend(m.return_type.as_ref());
                    }
                    generics.extend(t.generic_params.iter().map(String::as_str));
                }
                Item::LetDef { value, .. } => exprs.push(value),
                Item::ModDecl(_) | Item::UseDecl(_) => {}
            }
            for f in fns {
                exprs.push(&f.body);
                if let Some(v) = &f.verify {
                    exprs.push(&v.predicate);
                }
                types.extend(f.params.iter().map(|p| &p.ty));
                types.extend(f.return_type.as_ref());
                generics.extend(f.generic_params.iter().map(String::as_str));
                names.extend(
                    f.generic_bounds
                        .iter()
                        .flat_map(|(_, ts)| ts)
                        .map(String::as_str),
                );
            }
            let mut reached: Vec<String> = Vec::new();
            let reach = |n: &str, reached: &mut Vec<String>| {
                // Every segment of a qualified name (`rubric::expected`,
                // `Enum::Variant`), not just the whole string.
                for seg in n.split("::") {
                    if suite.contains(seg) && !reached.iter().any(|r| r == seg) {
                        reached.push(seg.to_string());
                    }
                }
            };
            // Annotation names inside bodies (`let x: T`, `|p: T|`).
            let mut annotated: Vec<String> = Vec::new();
            for e in exprs {
                crate::ast::walk_expr(e, &mut |x| {
                    let mut ann = |t: &crate::ast::AxonType| {
                        crate::ast::walk_type_names(t, &mut |n| annotated.push(n.to_string()))
                    };
                    match x {
                        Expr::Ident(n)
                        | Expr::Assign { name: n, .. }
                        | Expr::StructLit { name: n, .. } => reach(n, &mut reached),
                        Expr::Let { ty: Some(t), .. }
                        | Expr::Own { ty: Some(t), .. }
                        | Expr::RefBind { ty: Some(t), .. } => ann(t),
                        Expr::Lambda { params, .. } => {
                            params.iter().flat_map(|p| &p.ty).for_each(ann)
                        }
                        _ => {}
                    }
                });
            }
            for t in types {
                crate::ast::walk_type_names(t, &mut |n| names.push(n));
            }
            for n in names
                .into_iter()
                .chain(annotated.iter().map(String::as_str))
            {
                if !generics.contains(&n) {
                    reach(n, &mut reached);
                }
            }
            for n in reached {
                self.emit_error(
                    Diagnostic::error(
                        E0004,
                        format!(
                            "a sealed module (the candidate under test) cannot use `{n}`, \
                             which the operator's code defines"
                        ),
                    )
                    .with_file(self.file)
                    .with_span(span)
                    .with_fix(
                        "the candidate-under-test interface is one-directional: the suite \
                         imports the candidate's names, never the reverse — define what the \
                         candidate needs in its own modules"
                            .to_string(),
                    ),
                );
            }
        }
    }

    // ── Pass 2: resolve bodies ────────────────────────────────────────────

    fn resolve_items(&mut self, program: &Program) {
        let binders = refine_binders(program);
        for item in &program.items {
            // Every diagnostic raised while resolving an item is located at THAT
            // item. `current_span` otherwise carried over from whichever
            // statement was resolved last (or was the dummy span for the first
            // item of the program), so a name in a refinement predicate or a
            // top-level `let` was filed under the previous item's file -- and
            // under the operator's entry file at line 0 when nothing preceded it.
            // Which file a diagnostic names is what splits the sealed check's
            // output from the operator's (C9 round 15, amendment 121), so a
            // diagnostic that names the wrong file discloses the operator's names.
            // (A fn, and the methods of an impl, set it themselves: `resolve_fn`.)
            match item {
                Item::TypeDef(t) if !t.span.is_dummy() => self.current_span = t.span,
                Item::RefineDef(r) if !r.span.is_dummy() => self.current_span = r.span,
                Item::LetDef { span, .. } if !span.is_dummy() => self.current_span = *span,
                _ => {}
            }
            match item {
                Item::FnDef(f) => self.resolve_fn(f),
                Item::UseDecl(u) => self.resolve_use(u),
                Item::ImplBlock(blk) => {
                    for m in &blk.methods {
                        self.resolve_fn(m);
                    }
                }
                // EnumDef / ModDecl / TraitDef have no expressions to walk.
                Item::LetDef { value, .. } => self.resolve_expr(value),
                // CS-1: every refinement predicate, sealed files included, is
                // resolved in the scope its runtime evaluation has: module
                // items, builtins and its binders. A name nothing binds there
                // is E1211; so is a `return`/`break`/`continue` in it.
                // (Sealed: amendment 117, finding 4 — one refusal for both.)
                Item::TypeDef(t) => {
                    if let Some(p) = t.refinement.as_deref() {
                        self.resolve_predicate(
                            p,
                            &["_"],
                            E1211,
                            format!("refinement predicate of `{}`", t.name),
                        );
                    }
                }
                Item::RefineDef(r) => {
                    let names: Vec<&str> = binders
                        .get(&r.name)
                        .map_or(vec!["_"], |b| b.iter().map(|(n, _)| n.as_str()).collect());
                    let subject = if r.name.starts_with("__refine_") {
                        "inline refinement predicate".to_string()
                    } else {
                        format!("refinement predicate of `{}`", r.name)
                    };
                    self.resolve_predicate(&r.predicate, &names, E1211, subject);
                }
                _ => {}
            }
        }
    }

    /// Resolve the predicate `pred` (CS-1) in a scope of module items,
    /// builtins and `binders`: a name nothing binds there is `code` (not
    /// E0001), and so is a `return`/`break`/`continue` that would leave the
    /// predicate's frame (E-7; the runtime containment stays as defence in
    /// depth). `subject` names the predicate in the messages.
    fn resolve_predicate(
        &mut self,
        pred: &Expr,
        binders: &[&str],
        code: &'static str,
        subject: String,
    ) {
        if let Some(kw) = predicate_frame_escape(pred) {
            self.emit_error(
                Diagnostic::error(
                    code,
                    format!("{subject} cannot leave its frame: it contains `{kw}`"),
                )
                .with_file(self.file)
                .with_span(self.current_span)
                .with_fix("a predicate is an expression that yields `bool`: use `if`/`else` branches that each yield one"),
            );
        }
        let bound: Vec<String> = binders.iter().map(|n| format!("`{n}`")).collect();
        let mut hint = format!(
            "{subject} sees {}, module items and builtins",
            bound.join(", ")
        );
        if code == E1211 {
            hint.push_str(": the value is `_` (inside a whole-struct refinement: `_.field`)");
        }
        self.table.push_scope();
        for n in binders {
            self.table.define(
                n.to_string(),
                Symbol::Local {
                    name: n.to_string(),
                },
            );
        }
        let prev = self.predicate.replace(PredicateScope {
            code,
            subject,
            hint,
        });
        self.resolve_expr(pred);
        self.predicate = prev;
        self.table.pop_scope();
    }

    fn resolve_fn(&mut self, f: &FnDef) {
        // Validate attributes before entering the function body.
        self.validate_attrs(f);

        // Default the span to the function header so that any diagnostic raised
        // before we descend into a statement is at least pointed at the fn.
        if !f.span.is_dummy() {
            self.current_span = f.span;
        }

        self.table.push_scope();

        // Bring generic type parameters into scope as type symbols so that
        // type names like `T` inside the body don't produce E0001.
        for gp in &f.generic_params {
            self.table
                .define(gp.clone(), Symbol::Type { name: gp.clone() });
        }

        // Bring value parameters into scope.
        for p in &f.params {
            let sym = Symbol::Local {
                name: p.name.clone(),
            };
            self.table.define(p.name.clone(), sym);
        }

        // R5: #[goal] fns bind `goal_met` in their body scope.
        if f.attrs.iter().any(|a| a.name == "goal") {
            let sym = Symbol::Local {
                name: "goal_met".to_string(),
            };
            self.table.define("goal_met".to_string(), sym);
        }

        self.resolve_expr(&f.body);

        // Unused-local lint (W0006): a `let`-binding whose name is never read.
        self.check_unused_locals(&f.body);

        self.table.pop_scope();

        // CS-2: a `@[verify]` predicate is resolved in the scope it runs in —
        // module items, builtins, the binders of the return's shape and the
        // params (NH-1 a) — in every file, sealed included. A param named like
        // a shape binder is refused (E-2): the predicate could not tell them
        // apart.
        if let Some(v) = &f.verify {
            if !v.span.is_dummy() {
                self.current_span = v.span;
            }
            let shape = verify_shape_binders(f.return_type.as_ref());
            for p in &f.params {
                if shape.iter().any(|(b, _)| *b == p.name) {
                    self.emit_error(
                        Diagnostic::error(
                            E1103,
                            format!(
                                "parameter `{0}` of `{1}` is named like the `@[verify]` binder \
                                 `{0}` of its return, so the predicate cannot tell them apart",
                                p.name, f.name
                            ),
                        )
                        .with_file(self.file)
                        .with_span(self.current_span)
                        .with_fix(format!("rename the parameter `{}`", p.name)),
                    );
                }
            }
            let mut names: Vec<&str> = shape.iter().map(|(b, _)| *b).collect();
            for p in &f.params {
                if !names.contains(&p.name.as_str()) {
                    names.push(&p.name);
                }
            }
            let subject = format!("verify predicate of `{}`", f.name);
            self.resolve_predicate(&v.predicate, &names, E1103, subject);
        }
    }

    /// Warn (W0006) on any `let`-binding in this function body whose name is
    /// never read. NAME-BASED + conservative to guarantee zero false positives:
    /// a name is "used" if it appears as ANY identifier reference OR as an
    /// assignment target anywhere in the body; a name bound more than once (so a
    /// shadow could make one instance unused while the name is used elsewhere) is
    /// NOT flagged. `_`-prefixed names are the conventional ignore-opt-out.
    fn check_unused_locals(&mut self, body: &Expr) {
        // (name → (first-binding span, bound-count)) using borrowed &str keys (zero String clones).
        let mut bound: FxHashMap<&str, (crate::span::Span, u32)> = FxHashMap::default();
        let mut used: FxHashSet<&str> = FxHashSet::default();
        collect_binds_and_uses(body, &mut bound, &mut used);
        // Deterministic order: sort by the binding's span start.
        let mut unused: Vec<(&str, crate::span::Span)> = bound
            .into_iter()
            .filter_map(|(name, (span, count))| {
                if count == 1 && !name.starts_with('_') && !used.contains(name) {
                    Some((name, span))
                } else {
                    None
                }
            })
            .collect();
        if unused.is_empty() {
            return;
        }
        unused.sort_by_key(|(_, span)| span.start);
        for (name, span) in unused {
            let mut d = Diagnostic::warning(
                W0006,
                format!("unused variable `{name}` — its value is never read"),
            )
            .with_file(self.file)
            .with_fix(format!(
                "remove the binding, or prefix it `_{name}` to silence this"
            ));
            if !span.is_dummy() {
                d = d.with_span(span);
            }
            self.emit_warning(d);
        }
    }

    fn resolve_use(&mut self, u: &UseDecl) {
        // R13 native FFI: `use native::M` imports a curated native module. The
        // root `native` is not an ordinary module symbol — validate against the
        // native registry instead. An unregistered module name is E1800; the
        // capability/effect gate (E1004/E1310) is enforced by the checker.
        if u.path.first().map(String::as_str) == Some("native") {
            match u.path.get(1) {
                Some(m) if crate::native::module(m).is_some() => {}
                Some(m) => {
                    self.emit_error(
                        Diagnostic::error(
                            crate::error::E1800,
                            format!(
                                "unknown native module `{m}` — no shim crate registered under \
                                 that name"
                            ),
                        )
                        .with_file(self.file),
                    );
                }
                None => {
                    self.emit_error(
                        Diagnostic::error(
                            crate::error::E1800,
                            "`use native::M` requires a module name (e.g. `use native::gfx`)"
                                .to_string(),
                        )
                        .with_file(self.file),
                    );
                }
            }
            return;
        }
        // The first element of `path` must name a known module.
        if let Some(root) = u.path.first() {
            match self.table.lookup(root) {
                None => {
                    let suggestion = self.table.suggest(root);
                    let mut d = Diagnostic::error(E0003, format!("module `{root}` not found"))
                        .with_file(self.file);
                    if let Some(s) = suggestion {
                        d = d.with_fix(format!("did you mean `{s}`?"));
                    }
                    self.emit_error(d);
                }
                Some(sym) if !matches!(sym, Symbol::Mod { .. }) => {
                    self.emit_error(
                        Diagnostic::error(E0003, format!("`{root}` is not a module"))
                            .with_file(self.file),
                    );
                }
                Some(_) => {
                    // Module exists.  In Phase 1 we trust the item list;
                    // full validation (E0004) is Phase 2.
                }
            }
        }
    }

    // ── Attribute validation ──────────────────────────────────────────────

    fn validate_attrs(&mut self, f: &FnDef) {
        const KNOWN_ATTRS: &[&str] = &[
            "test",
            "target",
            "inline",
            "allow",
            "derive",
            "total",
            "never_panics",
            "unconfined",
            "checked",
            "verified",
        ];

        for attr in &f.attrs {
            if DEFERRED_ATTRS.contains(&attr.name.as_str()) {
                self.emit_info(
                    Diagnostic::info(
                        I0001,
                        format!(
                            "`@[{}]` is a deferred Axon attribute; it is recognised by the \
                             runtime but not resolved by the Phase-1 compiler",
                            attr.name
                        ),
                    )
                    .with_file(self.file),
                );

                // W2001: @[goal("...")] string is vague — missing file ref,
                // measurable criterion, or too short (< 5 words).
                if attr.name == "goal" {
                    if let Some(goal_text) = attr.args.first() {
                        let text = goal_text.trim();
                        let words: Vec<&str> = text.split_whitespace().collect();
                        let lower = text.to_lowercase();
                        let has_file_ref = words.iter().any(|w| w.contains('.') || w.contains('/'));
                        let has_metric = [
                            "<",
                            ">",
                            "%",
                            "ms",
                            "passes",
                            "fails",
                            "below",
                            "above",
                            "error rate",
                            "latency",
                            "test",
                        ]
                        .iter()
                        .any(|m| lower.contains(m));
                        let has_verb = [
                            "fix",
                            "add",
                            "refactor",
                            "migrate",
                            "extract",
                            "remove",
                            "update",
                            "replace",
                            "implement",
                            "delete",
                            "rename",
                        ]
                        .iter()
                        .any(|v| lower.starts_with(v) || lower.contains(&format!(" {v} ")));
                        let is_vague =
                            words.len() < 5 || (!has_file_ref && !has_metric && !has_verb);

                        if is_vague {
                            self.emit_warning(
                                Diagnostic::warning(
                                    crate::error::W2001,
                                    format!(
                                        "`@[goal(\"{}\")]` goal is vague — add a file reference \
                                         (e.g. auth/jwt.rs), a measurable criterion (e.g. p99_ms < 50), \
                                         or a specific verb (fix / add / refactor). \
                                         Vague goals score low in axon-signal.",
                                        if text.len() > 40 { &text[..40] } else { text }
                                    ),
                                )
                                .with_file(self.file),
                            );
                        }
                    }
                }
            } else if !KNOWN_ATTRS.contains(&attr.name.as_str()) {
                self.emit_warning(
                    Diagnostic::warning("W0001", format!("unknown attribute `@[{}]`", attr.name))
                        .with_file(self.file),
                );
            }
            // `test`, `target`, etc. — silently accepted.
        }
    }

    // ── Expression resolution ─────────────────────────────────────────────

    fn resolve_expr(&mut self, expr: &Expr) {
        match expr {
            // ── Block: new lexical scope ──────────────────────────────────
            Expr::Block(stmts) => {
                self.table.push_scope();
                for stmt in stmts {
                    self.resolve_stmt(stmt);
                }
                self.table.pop_scope();
            }

            // Phase 6: `with <handler> { body }`. Resolve the body, and now also
            // the inline-handler ARM bodies — each in its own scope with the
            // arm's payload binding defined and `resume` bound as the handler
            // continuation form. Previously arm bodies were skipped entirely,
            // which silently accepted undefined names inside them (a resolver
            // hole); the only reason to skip was that `resume` had no binding, so
            // we bind it here. `resume`'s runtime semantics are still a later
            // slice (handlers erase to their body today), but it must RESOLVE so
            // the rest of the arm body is genuinely name-checked.
            Expr::WithHandler { handler, body } => {
                self.resolve_expr(body);
                if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                    for arm in arms {
                        self.table.push_scope();
                        // `resume(v)` continues the handled computation — a
                        // handler-special binding available only inside arm bodies.
                        self.table.define(
                            "resume".to_string(),
                            Symbol::Local {
                                name: "resume".to_string(),
                            },
                        );
                        self.resolve_pattern(&arm.binding);
                        self.resolve_expr(&arm.body);
                        self.table.pop_scope();
                    }
                    if let Some(ra) = return_arm {
                        self.table.push_scope();
                        self.resolve_pattern(&ra.binding);
                        self.resolve_expr(&ra.body);
                        self.table.pop_scope();
                    }
                }
            }

            // ── Bindings: define then resolve the value ───────────────────
            //
            // The value is resolved *before* the name is defined so that
            // `let x = x + 1` correctly reports `x` (the RHS) as undefined
            // when `x` hasn't been introduced yet.
            Expr::Let { name, value, .. } => {
                self.resolve_expr(value);
                // Fix #15: warn when a new binding shadows an existing one.
                self.warn_shadowing(name, value);
                let sym = Symbol::Local { name: name.clone() };
                self.table.define(name.clone(), sym);
            }
            Expr::Own { name, value, .. } => {
                self.resolve_expr(value);
                // Fix #15: warn when a new binding shadows an existing one.
                self.warn_shadowing(name, value);
                let sym = Symbol::Local { name: name.clone() };
                self.table.define(name.clone(), sym);
            }
            Expr::RefBind { name, value, .. } => {
                self.resolve_expr(value);
                // Fix #15: warn when a new binding shadows an existing one.
                self.warn_shadowing(name, value);
                let sym = Symbol::Local { name: name.clone() };
                self.table.define(name.clone(), sym);
            }

            // ── Identifier lookup ─────────────────────────────────────────
            Expr::Ident(name) => {
                let is_callee = std::mem::take(&mut self.ident_is_callee);
                match self.table.lookup(name) {
                    Some(Symbol::Local { .. }) => return,
                    Some(Symbol::Mod { .. } | Symbol::Type { .. } | Symbol::Enum { .. }) => {
                        self.refuse_non_value_name(name, is_callee);
                        return;
                    }
                    Some(Symbol::Builtin { .. } | Symbol::Fn { .. }) => {
                        if !is_callee {
                            self.check_fn_value_ref(name);
                        }
                        return;
                    }
                    None => {}
                }
                {
                    if let Some(p) = &self.predicate {
                        let d = Diagnostic::error(
                            p.code,
                            format!("{} names `{name}`, which is not in scope here", p.subject),
                        )
                        .with_file(self.file)
                        .with_span(self.current_span)
                        .with_fix(p.hint.clone());
                        self.emit_error(d);
                        return;
                    }
                    let suggestion = self.table.suggest(name);
                    let mut d = Diagnostic::error(
                        E0001,
                        format!("cannot find name `{name}` in this scope"),
                    )
                    .with_file(self.file)
                    .with_span(self.current_span);
                    // A foreign declaration keyword is checked FIRST, ahead of
                    // the spelling suggestion, because the spelling suggestion
                    // actively misleads here: `const` is 3 edits from several
                    // real builtins, so a reader who wrote `const x = 0` was
                    // told "did you mean `cos`?" rather than that `const` is not
                    // an Axon keyword.
                    //
                    // These reach the RESOLVE tier, not the parse tier, because
                    // they lex as ordinary identifiers — which is why
                    // `parse_help` cannot serve them and this arm exists.
                    if let Some(fix) = foreign_keyword_help(name) {
                        d = d.with_fix(fix);
                    } else if let Some(fix) = foreign_builtin_help(name) {
                        // Also ahead of the spelling suggestion, and for a
                        // sharper version of the same reason: for these the
                        // suggestion names a real function with the wrong
                        // meaning, so following it produces a program that
                        // compiles and answers the wrong question.
                        d = d.with_fix(fix);
                    } else if let Some(s) = suggestion {
                        d = d.with_fix(format!(
                            "a name with a similar spelling exists — did you mean `{s}`?"
                        ));
                    } else if let Some((s, is_value)) = self.table.suggest_composed(name) {
                        // Ahead of the generic "introduce it" advice, because
                        // for this shape that advice is actively wrong: it tells
                        // the author to bind a NEW name when the thing is already
                        // in scope under one whose name they just wrote down.
                        d = d.with_fix(if is_value {
                            format!(
                                "nothing named `{name}` exists, but `{s}` is bound and its name \
                                 is part of the one you wrote — use `{s}` directly, and derive \
                                 from it with a `let` if you need something else"
                            )
                        } else {
                            format!(
                                "nothing named `{name}` exists, but `{s}` is in scope and its \
                                 name is part of the one you wrote — did you mean to call \
                                 `{s}`?"
                            )
                        });
                    } else if let Some(found) = builtin_for_foreign_name(name) {
                        // The name exists in this language under a prefix. A
                        // model writing `sum(xs)` or `max(xs)` — both ordinary
                        // in Python and JS — was told to "introduce `sum` with
                        // `let sum = …`", which is true and useless: the
                        // function it wants is `arr_sum_by`, three characters
                        // away and already in the build.
                        d = d.with_fix(match found {
                            ForeignName::One(b) => format!(
                                "Axon spells this `{b}` — collection and string helpers are \
                                 prefixed `arr_` / `str_`. See `axon reference` for its signature"
                            ),
                            ForeignName::Both { scalar, collection } => format!(
                                "Axon splits this by what you are working on: `{scalar}(a, b)` \
                                 for two numbers, `{collection}(xs, …)` for a collection"
                            ),
                            ForeignName::Family { string, collection } => format!(
                                "Axon splits this by what you are working on: `{string}(s, …)` \
                                 for a string, `{collection}(xs, …)` for an array"
                            ),
                        });
                    } else {
                        d = d.with_fix(format!(
                            "introduce `{name}` with `let {name} = …`, or import it from a module"
                        ));
                    }
                    self.emit_error(d);
                }
            }

            // ── Call ──────────────────────────────────────────────────────
            Expr::Call { callee, args, .. } => {
                self.ident_is_callee = matches!(callee.as_ref(), Expr::Ident(_));
                self.resolve_expr(callee);
                self.ident_is_callee = false;
                for arg in args {
                    self.resolve_expr(arg);
                }
            }

            // ── Method call: resolve receiver + args; method name is
            //    deferred to type-checking since we need the receiver type ──
            Expr::MethodCall { receiver, args, .. } => {
                self.resolve_expr(receiver);
                for arg in args {
                    self.resolve_expr(arg);
                }
            }

            // ── Binary / unary operators ──────────────────────────────────
            // AX-64: no frame per link of a left-nested chain (`a + b + c + …`,
            // built in a loop by the parser): operands in source order, the
            // innermost left one first.
            Expr::BinOp { left, right, .. } if !matches!(left.as_ref(), Expr::BinOp { .. }) => {
                self.resolve_expr(left);
                self.resolve_expr(right);
            }
            Expr::BinOp { .. } => {
                let mut stack_rights: [Option<&Expr>; 8] = [None; 8];
                let mut stack_len = 0usize;
                let mut heap_rights: Vec<&Expr> = Vec::new();
                let mut cur = expr;
                while let Expr::BinOp { left, right, .. } = cur {
                    if stack_len < stack_rights.len() {
                        stack_rights[stack_len] = Some(&**right);
                        stack_len += 1;
                    } else {
                        heap_rights.push(&**right);
                    }
                    cur = left;
                }
                self.resolve_expr(cur);
                for r in heap_rights.into_iter().rev() {
                    self.resolve_expr(r);
                }
                for r in stack_rights[..stack_len].iter().rev() {
                    self.resolve_expr(r.unwrap());
                }
            }
            Expr::UnaryOp { operand, .. } => {
                self.resolve_expr(operand);
            }

            // ── ? operator ────────────────────────────────────────────────
            Expr::Question(inner) => {
                self.resolve_expr(inner);
            }

            // ── If ────────────────────────────────────────────────────────
            Expr::If { cond, then, else_ } => {
                self.resolve_expr(cond);
                self.resolve_expr(then);
                if let Some(e) = else_ {
                    self.resolve_expr(e);
                }
            }

            // ── Match ─────────────────────────────────────────────────────
            Expr::Match { subject, arms } => {
                self.resolve_expr(subject);
                for arm in arms {
                    self.resolve_arm(arm);
                }
            }

            // ── Spawn / Select ────────────────────────────────────────────
            Expr::Spawn(inner) => {
                self.resolve_expr(inner);
            }
            Expr::Select(arms) => {
                for arm in arms {
                    self.resolve_select_arm(arm);
                }
            }

            // ── Comptime ──────────────────────────────────────────────────
            Expr::Comptime(inner) => {
                self.resolve_expr(inner);
            }

            // ── Lambda ───────────────────────────────────────────────────
            Expr::Lambda {
                params,
                body,
                captures: _,
            } => {
                self.table.push_scope();
                for p in params {
                    let sym = Symbol::Local {
                        name: p.name.clone(),
                    };
                    self.table.define(p.name.clone(), sym);
                }
                self.resolve_expr(body);
                self.table.pop_scope();
            }

            // ── Return ────────────────────────────────────────────────────
            Expr::Return(val) => {
                if let Some(v) = val {
                    self.resolve_expr(v);
                }
            }

            // ── Field access / Index ──────────────────────────────────────
            Expr::FieldAccess { receiver, .. } => {
                self.resolve_expr(receiver);
                // Field name validity is deferred to type-checking.
            }
            Expr::Index { receiver, index } => {
                // `E[d]` / `Var[d]` is the moment-predicate form (Phase 13), an
                // application of the builtin, not the builtin used as a value.
                self.ident_is_callee = matches!(
                    receiver.as_ref(),
                    Expr::Ident(n) if matches!(n.as_str(), "E" | "Var")
                );
                self.resolve_expr(receiver);
                self.ident_is_callee = false;
                self.resolve_expr(index);
            }

            // ── Wrapper expressions ───────────────────────────────────────
            Expr::Ok(inner) | Expr::Err(inner) | Expr::Some(inner) => {
                self.resolve_expr(inner);
            }
            Expr::Array(elems) | Expr::Tuple(elems) => {
                for e in elems {
                    self.resolve_expr(e);
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_fname, fexpr) in fields {
                    self.resolve_expr(fexpr);
                }
            }

            // ── While ─────────────────────────────────────────────────────
            Expr::While { cond, body } => {
                self.resolve_expr(cond);
                self.table.push_scope();
                for stmt in body {
                    self.resolve_stmt(stmt);
                }
                self.table.pop_scope();
            }
            Expr::WhileLet {
                pattern,
                expr,
                body,
            } => {
                self.resolve_expr(expr);
                self.table.push_scope();
                self.resolve_pattern(pattern);
                for stmt in body {
                    self.resolve_stmt(stmt);
                }
                self.table.pop_scope();
            }
            Expr::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.resolve_expr(start);
                self.resolve_expr(end);
                self.table.push_scope();
                let sym = Symbol::Local { name: var.clone() };
                self.table.define(var.clone(), sym);
                for stmt in body {
                    self.resolve_stmt(stmt);
                }
                self.table.pop_scope();
            }

            // ── Assign (rebind existing local) ────────────────────────────
            Expr::Assign { name, value } => {
                self.resolve_expr(value);
                // The name must already be in scope.
                match self.table.lookup(name) {
                    None => {
                        let suggestion = self.table.suggest(name);
                        let mut d = Diagnostic::error(
                            E0001,
                            format!("cannot assign to `{name}` — no such variable is in scope"),
                        )
                        .with_file(self.file)
                        .with_span(self.current_span);
                        if let Some(s) = suggestion {
                            d = d.with_fix(format!(
                                "a similarly-named binding is in scope — did you mean `{s}`?"
                            ));
                        } else {
                            d = d.with_fix(format!(
                                "introduce `{name}` first with `let {name} = …`"
                            ));
                        }
                        self.emit_error(d);
                    }
                    // Fix #13: assigning to a function, type, or enum name is invalid.
                    Some(sym) if !matches!(sym, Symbol::Local { .. }) => {
                        let kind = match sym {
                            Symbol::Fn { .. } | Symbol::Builtin { .. } => "function",
                            Symbol::Type { .. } => "type",
                            Symbol::Enum { .. } => "enum",
                            Symbol::Mod { .. } => "module",
                            Symbol::Local { .. } => unreachable!(),
                        };
                        self.emit_error(
                            Diagnostic::error(
                                E0001,
                                format!(
                                    "cannot assign to {kind} name `{name}` — only mutable local \
                                     bindings can be reassigned"
                                ),
                            )
                            .with_file(self.file)
                            .with_span(self.current_span)
                            .with_fix(
                                "introduce a fresh `let` binding with a different name, \
                                       or rename the local you intended to assign to"
                                    .to_string(),
                            ),
                        );
                    }
                    Some(_) => {} // Symbol::Local — valid assignment target
                }
            }
            // Place assignment: resolving the place expr resolves the base
            // identifier (must be in scope) and any index sub-expressions.
            Expr::AssignTo { place, value } => {
                self.resolve_expr(place);
                self.resolve_expr(value);
            }

            // ── FmtStr: resolve each interpolated sub-expression ─────────────
            Expr::FmtStr { parts } => {
                for part in parts {
                    if let FmtPart::Expr(e) = part {
                        self.resolve_expr(e);
                    }
                }
            }

            // ── Terminals: nothing to resolve ─────────────────────────────
            Expr::Literal(_)
            | Expr::None
            | Expr::Break
            | Expr::Continue
            | Expr::InlineAsm { .. } => {}
        }
    }

    /// Warn that `name` shadows an existing binding — and, when the shape says
    /// the author meant to ASSIGN, say so.
    ///
    /// WHY THIS CARRIES A `help`. Measured against the RLM harness, `let x = x +
    /// 1` was the single most common failure the model produced: 3 of 8 benchmark
    /// tasks failed on it, each writing `let count = count + 1` inside a nested
    /// block to increment a counter — a Rust/Python habit. In Axon that declares a
    /// NEW binding scoped to the block and discards it, so the counter never moves
    /// and the program prints a wrong answer while exiting 0.
    ///
    /// That makes it a silent-wrong-answer path reachable from ordinary code,
    /// which is the class this language claims to eliminate — so the diagnostic
    /// must name the fix rather than describe the symptom. "variable `count`
    /// shadows a previous binding" is true and useless: the reader knows they
    /// wrote the name twice. What they do not know is that Axon spells
    /// reassignment without `let`.
    ///
    /// Three cases, because one message would be WRONG for one of them:
    /// shadowing a BUILTIN (where "drop the `let`" is bad advice — assigning to
    /// `len` is not the repair), re-declaring from the name's own value (the "I
    /// meant to assign" shape), and plain deliberate shadowing (which gets a
    /// pointer, not a nag).
    ///
    /// Replaces three byte-identical copies of this warning (Let/Own/RefBind).
    fn warn_shadowing(&mut self, name: &str, value: &Expr) {
        // `_` and `_<rest>` are conventional "ignore" names — Rust and most
        // ML-family languages treat them specially, so `let _ = …` never warns.
        let Some(prev) = self.table.lookup(name) else {
            return;
        };
        if name.starts_with('_') {
            return;
        }
        let shadows_builtin = matches!(prev, Symbol::Builtin { .. });
        // `walk_expr` is exhaustive with no `_` arm, so this cannot silently miss
        // a shape the way a hand-rolled matcher would.
        let mut reads_itself = false;
        crate::ast::walk_expr(value, &mut |e| {
            if let Expr::Ident(id) = e {
                if id == name {
                    reads_itself = true;
                }
            }
        });
        let d = if shadows_builtin {
            Diagnostic::warning(
                "W0002",
                format!("`{name}` is the name of a builtin — this binding shadows it"),
            )
            .with_fix(format!(
                "rename the binding (e.g. `{name}_` or a more specific name). Assigning to \
                 `{name}` is not the fix here — the builtin is not a variable"
            ))
        } else if reads_itself {
            Diagnostic::warning(
                "W0002",
                format!(
                    "`let {name} = …` re-declares `{name}` from its own value — that is a NEW \
                     binding, so the outer `{name}` is left unchanged"
                ),
            )
            .with_fix(format!(
                "to update it, drop the `let`: `{name} = …`. Axon bindings are already \
                 reassignable, so `let` always introduces a new one — and inside a nested block \
                 that new one disappears at the closing brace"
            ))
        } else {
            Diagnostic::warning(
                "W0002",
                format!("variable `{name}` shadows a previous binding"),
            )
            .with_fix(format!(
                "if you meant to update the existing `{name}`, drop the `let`: `{name} = …`"
            ))
        };
        let d = d.with_file(self.file);
        // `current_span` is the enclosing statement's span, maintained by
        // `resolve_stmt`; `Expr::Let` itself carries none.
        let d = if self.current_span.is_dummy() {
            d
        } else {
            d.with_span(self.current_span)
        };
        self.emit_warning(d);
    }

    fn resolve_stmt(&mut self, stmt: &Stmt) {
        // Track the source span of the enclosing statement so that resolution
        // errors raised on its inner expressions carry a useful location.
        if !stmt.span.is_dummy() {
            self.current_span = stmt.span;
        }
        self.resolve_expr(&stmt.expr);
    }

    fn resolve_arm(&mut self, arm: &MatchArm) {
        // A pattern may not bind the same name twice (`(a, a)`, `Point { x: a,
        // y: a }`): the second binding silently shadowed the first (last-wins),
        // an unambiguous bug. Flag each repeat as E0002.
        {
            let mut names: Vec<String> = Vec::new();
            collect_pattern_binding_names(&arm.pattern, &mut names);
            let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for n in &names {
                if !seen.insert(n.as_str()) {
                    self.emit_error(
                        Diagnostic::error(
                            E0002,
                            format!("binding `{n}` appears more than once in this pattern"),
                        )
                        .with_file(self.file)
                        .with_fix(format!("rename one of the `{n}` bindings")),
                    );
                }
            }
        }
        // Each arm gets its own scope so pattern bindings don't escape.
        self.table.push_scope();
        self.resolve_pattern(&arm.pattern);
        if let Some(guard) = &arm.guard {
            self.resolve_expr(guard);
        }
        self.resolve_expr(&arm.body);
        self.table.pop_scope();
    }

    fn resolve_select_arm(&mut self, arm: &SelectArm) {
        self.resolve_expr(&arm.recv);
        self.resolve_expr(&arm.body);
    }

    /// Walk a pattern, defining any identifier bindings it introduces.
    fn resolve_pattern(&mut self, pat: &Pattern) {
        match pat {
            Pattern::Ident(name) => {
                // Pattern identifiers bind new locals (not lookups).
                let sym = Symbol::Local { name: name.clone() };
                self.table.define(name.clone(), sym);
            }
            Pattern::Some(inner) | Pattern::Ok(inner) | Pattern::Err(inner) => {
                self.resolve_pattern(inner);
            }
            Pattern::Struct { name, fields } => {
                // Fix #12: validate the struct/enum name is a known type symbol.
                // Patterns like `Point { x, y }` must refer to a known struct or
                // enum variant; `EnumName::VariantName { .. }` checks the qualified name.
                if self.table.lookup(name).is_none() {
                    let suggestion = self.table.suggest(name);
                    let mut d = Diagnostic::error(
                        E0001,
                        format!("cannot find type or enum variant `{name}` in this scope"),
                    )
                    .with_file(self.file)
                    .with_span(self.current_span);
                    if let Some(s) = suggestion {
                        d = d.with_fix(format!(
                            "a similarly-named type is in scope — did you mean `{s}`?"
                        ));
                    }
                    self.emit_error(d);
                }
                for (_, sub_pat) in fields {
                    self.resolve_pattern(sub_pat);
                }
            }
            Pattern::Tuple(pats) => {
                for p in pats {
                    self.resolve_pattern(p);
                }
            }
            // Wildcard, None, and Literal patterns introduce no bindings.
            Pattern::Wildcard | Pattern::None | Pattern::Literal(_) => {}
        }
    }
}

// ── Public entry-point ────────────────────────────────────────────────────────

/// Directories whose modules are SEALED (Protected Check Isolation): code from
/// them — a candidate under test — may use builtins and names its own sealed
/// modules define, and NOTHING the rest of the program (the operator's suite)
/// defines. The candidate-under-test interface is one-directional: the suite
/// imports the candidate's names; the candidate reaches none of the suite's.
///
/// The merged program is one global namespace, and `use` restricted nothing:
/// a candidate called the operator's hidden helpers by name (reading the
/// answer key), and mutated a reference-shared `Dict` the suite held in a
/// module-level `let` — a signed-off pass under the empty ceiling, because
/// `dict_set` is effect-free (PCI candidate-2 review, executed). Set by
/// `axon test --seal DIR`; empty means no sealing.
static SEALED_DIRS: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Seal every module file under `dirs` for subsequent resolutions in this
/// process (canonicalized, so a path spelled differently still matches).
pub fn set_sealed_module_dirs(dirs: &[std::path::PathBuf]) {
    let canon = dirs
        .iter()
        .map(|d| d.canonicalize().unwrap_or_else(|_| d.clone()))
        .collect();
    *SEALED_DIRS.lock().unwrap_or_else(|p| p.into_inner()) = canon;
}

/// The `mod`/`use` declarations the sealed files themselves make (they carry no
/// span, so a declaration is the candidate's if a sealed file makes it).
#[derive(Default)]
pub struct SealedDecls {
    pub mods: std::collections::HashSet<String>,
    pub uses: std::collections::HashSet<(Vec<String>, Vec<String>)>,
    /// The stems of the module files (and directories) under the sealed set: a `mod f` the
    /// OPERATOR wrote names the candidate's module when `f.ax` or `f/` is one of them.
    pub stems: std::collections::HashSet<String>,
}

/// Whether `item` belongs to the sealed set: a span in a sealed file, or (for
/// the spanless `mod`/`use`) a declaration a sealed file makes.
pub fn item_in_sealed(item: &Item, sealed: &[std::path::PathBuf], decls: &SealedDecls) -> bool {
    let span = match item {
        Item::FnDef(f) => f.span,
        Item::TypeDef(t) => t.span,
        Item::EnumDef(e) => e.span,
        Item::TraitDef(t) => t.span,
        Item::ImplBlock(b) => b.span,
        Item::RefineDef(r) => r.span,
        Item::LetDef { span, .. } => *span,
        Item::ModDecl(m) => return decls.mods.contains(&m.name) || decls.stems.contains(&m.name),
        Item::UseDecl(u) => {
            return decls.uses.contains(&(u.path.clone(), u.items.clone()));
        }
    };
    span_in_sealed(span, sealed)
}

/// The sealed directories currently in force (see [`set_sealed_module_dirs`]).
pub fn sealed_module_dirs() -> Vec<std::path::PathBuf> {
    SEALED_DIRS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
}

/// CS-1: the names (with declared types) each named refinement's predicate
/// binds, keyed by refinement name — the scope its runtime evaluation has.
///
/// `_` (the base type) always; plus, per direct use site: a param `n: R`
/// binds `n`, a `let p: R` binds `p`, a struct field `f: R` binds `f`
/// (NH-2), a return `-> R` binds every param of its fn. A refinement used at
/// several sites binds only the names (and types) EVERY site binds, since a
/// name one site lacks is undefined when the predicate runs there. A
/// refinement used only nested (`Option<R>`, `(R, i64)`) or not at all is
/// never checked at run time and binds `_` alone.
pub fn refine_binders(program: &Program) -> HashMap<String, Vec<(String, AxonType)>> {
    type Site<'a> = Vec<(&'a str, &'a AxonType)>;
    let mut sites: HashMap<&str, Vec<Site<'_>>> = HashMap::new();
    let mut fns: Vec<&FnDef> = Vec::new();
    for item in &program.items {
        match item {
            Item::FnDef(f) => fns.push(f),
            Item::ImplBlock(b) => fns.extend(b.methods.iter()),
            Item::TypeDef(t) => {
                for fld in &t.fields {
                    if let AxonType::Named(n) = &fld.ty {
                        sites.entry(n).or_default().push(vec![(&fld.name, &fld.ty)]);
                    }
                }
            }
            _ => {}
        }
    }
    for f in fns {
        for p in &f.params {
            if let AxonType::Named(n) = &p.ty {
                sites.entry(n).or_default().push(vec![(&p.name, &p.ty)]);
            }
        }
        if let Some(AxonType::Named(n)) = &f.return_type {
            let params = f.params.iter().map(|p| (p.name.as_str(), &p.ty)).collect();
            sites.entry(n).or_default().push(params);
        }
        crate::ast::walk_expr(&f.body, &mut |e| match e {
            Expr::Let {
                name,
                ty: Some(ty @ AxonType::Named(n)),
                ..
            }
            | Expr::Own {
                name,
                ty: Some(ty @ AxonType::Named(n)),
                ..
            }
            | Expr::RefBind {
                name,
                ty: Some(ty @ AxonType::Named(n)),
                ..
            } => {
                sites.entry(n).or_default().push(vec![(name, ty)]);
            }
            _ => {}
        });
    }
    let same = |a: &AxonType, b: &AxonType| format!("{a:?}") == format!("{b:?}");
    let mut out = HashMap::new();
    for item in &program.items {
        let Item::RefineDef(r) = item else { continue };
        let mut binders = vec![("_".to_string(), r.base.clone())];
        if let Some((first, rest)) = sites.get(r.name.as_str()).and_then(|s| s.split_first()) {
            for &(name, ty) in first {
                let everywhere = rest
                    .iter()
                    .all(|s| s.iter().any(|&(n, t)| n == name && same(t, ty)));
                if name != "_" && everywhere && !binders.iter().any(|(b, _)| b == name) {
                    binders.push((name.to_string(), ty.clone()));
                }
            }
        }
        out.insert(r.name.clone(), binders);
    }
    out
}

/// CS-2: the names a `@[verify]` predicate binds for a fn returning `ret`
/// (besides the fn's params), with their types, as the interpreter binds them:
/// `value` is the return, or the `T` of an `Uncertain<T>`/`Temporal<T>`
/// return; both wrappers add `confidence: f64`; only `Uncertain` carries
/// `source_tag: i64`.
pub fn verify_shape_binders(ret: Option<&AxonType>) -> Vec<(&'static str, AxonType)> {
    let named = |n: &str| AxonType::Named(n.to_string());
    match ret {
        Some(AxonType::Generic { base, args }) if args.len() == 1 && base == "Uncertain" => vec![
            ("value", args[0].clone()),
            ("confidence", named("f64")),
            ("source_tag", named("i64")),
        ],
        Some(AxonType::Generic { base, args }) if args.len() == 1 && base == "Temporal" => {
            vec![("value", args[0].clone()), ("confidence", named("f64"))]
        }
        Some(t) => vec![("value", t.clone())],
        None => vec![("value", named("()"))],
    }
}

/// The first `return`/`break`/`continue` in the predicate `pred` that would
/// leave the predicate's frame, if any (CS-1, E-7). A closure is its own
/// frame, so nothing inside an `Expr::Lambda` escapes; a `break`/`continue`
/// inside a loop body leaves only that loop (a `return` there still escapes).
/// Iterative, like [`crate::ast::walk_expr`], in the same pre-order.
fn predicate_frame_escape(pred: &Expr) -> Option<&'static str> {
    let mut stack: Vec<(&Expr, bool)> = vec![(pred, false)];
    let mut kids: Vec<&Expr> = Vec::new();
    while let Some((e, in_loop)) = stack.pop() {
        let body = match e {
            Expr::Return(_) => return Some("return"),
            Expr::Break if !in_loop => return Some("break"),
            Expr::Continue if !in_loop => return Some("continue"),
            Expr::Lambda { .. } => continue,
            Expr::While { body, .. } | Expr::WhileLet { body, .. } | Expr::For { body, .. } => {
                Some(body)
            }
            _ => None,
        };
        crate::ast::children(e, &mut kids);
        // A loop's own head (cond / iterable / range) is outside its body.
        let head = kids.len() - body.map_or(0, |b| b.len());
        let loop_body = body.is_some();
        stack.extend(
            kids.drain(..)
                .enumerate()
                .map(|(i, k)| (k, in_loop || (loop_body && i >= head)))
                .rev(),
        );
    }
    None
}

/// Whether `span` lies in a file under one of `sealed` — the ONE provenance
/// rule, shared by the static check here and the interpreter's runtime edge.
pub fn span_in_sealed(span: crate::span::Span, sealed: &[std::path::PathBuf]) -> bool {
    crate::span::source_path_of(span.source).is_some_and(|p| {
        let p = std::path::PathBuf::from(p);
        let p = p.canonicalize().unwrap_or(p);
        sealed.iter().any(|d| p.starts_with(d))
    })
}

/// Resolve all names in `program`.
///
/// `file` is the source file path used to annotate diagnostics.
///
/// The returned [`ResolveResult`] contains:
/// - The final [`SymbolTable`] (global scope + any remaining inner scopes,
///   though those will all have been popped by the end of a well-formed walk).
/// - `errors`: all [`Severity::Error`] and [`Severity::Warning`] diagnostics.
/// - `infos`: all [`Severity::Info`] diagnostics (e.g. I0001).
pub fn resolve_program(program: &Program, file: &str) -> ResolveResult {
    let sealed = SEALED_DIRS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    resolve_program_sealed(program, file, &sealed)
}

/// [`resolve_program`] with an explicit sealed set (for callers and tests that
/// must not depend on process-global state).
pub fn resolve_program_sealed(
    program: &Program,
    file: &str,
    sealed: &[std::path::PathBuf],
) -> ResolveResult {
    let mut r = Resolver::new(file);
    r.collect_top_level(program);
    r.resolve_items(program);
    if !sealed.is_empty() {
        r.check_sealed(program, sealed);
    }

    ResolveResult {
        table: r.table,
        errors: r.errors,
        warnings: r.warnings,
        infos: r.infos,
    }
}

// ── Capture collection ────────────────────────────────────────────────────────

/// Walk every `Lambda` in `program` (mutably) and fill its `captures` field
/// with the set of variables referenced in the body that are not lambda params.
///
/// This is a post-resolution pass: names have already been validated, so we
/// can treat every `Ident` as a valid binding.  We track the outer-scope
/// locals using a simple `HashSet` stack.
pub fn fill_captures(program: &mut Program) {
    use std::collections::HashSet;
    for item in &mut program.items {
        match item {
            Item::FnDef(f) => {
                if !expr_has_lambda(&f.body) {
                    continue;
                }
                let outer: HashSet<String> = f.params.iter().map(|p| p.name.clone()).collect();
                fill_captures_expr(&mut f.body, &outer);
            }
            Item::ImplBlock(blk) => {
                for m in &mut blk.methods {
                    if !expr_has_lambda(&m.body) {
                        continue;
                    }
                    let outer: HashSet<String> = m.params.iter().map(|p| p.name.clone()).collect();
                    fill_captures_expr(&mut m.body, &outer);
                }
            }
            _ => {}
        }
    }
}

fn expr_has_lambda(expr: &Expr) -> bool {
    let mut stack: Vec<&Expr> = Vec::new();
    let mut cur = expr;
    loop {
        match cur {
            Expr::Lambda { .. } => return true,
            Expr::BinOp { left, right, .. } => {
                stack.push(right);
                cur = left;
                continue;
            }
            Expr::Block(stmts) => {
                for s in stmts {
                    stack.push(&s.expr);
                }
            }
            Expr::Let { value, .. }
            | Expr::Own { value, .. }
            | Expr::RefBind { value, .. }
            | Expr::Assign { value, .. }
            | Expr::UnaryOp { operand: value, .. }
            | Expr::Question(value)
            | Expr::Some(value)
            | Expr::Ok(value)
            | Expr::Err(value)
            | Expr::FieldAccess {
                receiver: value, ..
            }
            | Expr::Spawn(value)
            | Expr::Comptime(value) => {
                cur = value;
                continue;
            }
            Expr::AssignTo { place, value } => {
                stack.push(value);
                cur = place;
                continue;
            }
            Expr::Return(Some(e)) => {
                cur = e;
                continue;
            }
            Expr::Call { callee, args, .. } => {
                for a in args {
                    stack.push(a);
                }
                cur = callee;
                continue;
            }
            Expr::MethodCall { receiver, args, .. } => {
                for a in args {
                    stack.push(a);
                }
                cur = receiver;
                continue;
            }
            Expr::If { cond, then, else_ } => {
                if let Some(e) = else_ {
                    stack.push(e);
                }
                stack.push(then);
                cur = cond;
                continue;
            }
            Expr::Match { subject, arms } => {
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        stack.push(g);
                    }
                    stack.push(&arm.body);
                }
                cur = subject;
                continue;
            }
            Expr::While { cond, body } => {
                for s in body {
                    stack.push(&s.expr);
                }
                cur = cond;
                continue;
            }
            Expr::WhileLet { expr, body, .. } => {
                for s in body {
                    stack.push(&s.expr);
                }
                cur = expr;
                continue;
            }
            Expr::For {
                start, end, body, ..
            } => {
                for s in body {
                    stack.push(&s.expr);
                }
                stack.push(end);
                cur = start;
                continue;
            }
            Expr::Index { receiver, index } => {
                stack.push(index);
                cur = receiver;
                continue;
            }
            Expr::Tuple(elems) | Expr::Array(elems) => {
                for e in elems {
                    stack.push(e);
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    stack.push(v);
                }
            }
            Expr::FmtStr { parts } => {
                for p in parts {
                    if let FmtPart::Expr(e) = p {
                        stack.push(e);
                    }
                }
            }
            Expr::Select(arms) => {
                for arm in arms {
                    stack.push(&arm.recv);
                    stack.push(&arm.body);
                }
            }
            Expr::WithHandler { handler, body } => {
                if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                    for arm in arms.iter().chain(return_arm.as_deref()) {
                        stack.push(&arm.body);
                    }
                }
                cur = body;
                continue;
            }
            Expr::Literal(_)
            | Expr::Ident(_)
            | Expr::None
            | Expr::Return(None)
            | Expr::Break
            | Expr::Continue
            | Expr::InlineAsm { .. } => {}
        }
        let Some(next) = stack.pop() else {
            return false;
        };
        cur = next;
    }
}

fn fill_captures_expr(expr: &mut Expr, outer: &std::collections::HashSet<String>) {
    use std::collections::HashSet;
    match expr {
        Expr::Lambda {
            params,
            body,
            captures,
        } => {
            // The lambda's own params are NOT captures.
            let lambda_params: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();

            // Collect all free variables in the body.
            let mut free: HashSet<String> = HashSet::new();
            collect_free_vars(body, &lambda_params, &mut free);

            // Captures = free vars that exist in the enclosing scope.
            *captures = free
                .into_iter()
                .filter(|n| outer.contains(n.as_str()))
                .map(|n| (n, None))
                .collect();
            captures.sort_by(|a, b| a.0.cmp(&b.0)); // deterministic order

            // Recurse into body with expanded outer scope.
            let mut inner_outer = outer.clone();
            inner_outer.extend(lambda_params);
            fill_captures_expr(body, &inner_outer);
        }
        // For all other expressions, just recurse.
        Expr::Block(stmts) => fill_captures_stmts(stmts, outer),
        Expr::Let { value, .. } | Expr::Own { value, .. } => fill_captures_expr(value, outer),
        Expr::RefBind { value, .. } => fill_captures_expr(value, outer),
        // AX-64: no frame per link of a left-nested chain (`a + b + c + …`,
        // built in a loop by the parser): operands in source order, the
        // innermost left one first.
        Expr::BinOp { .. } => {
            let mut rights = Vec::new();
            let mut cur = expr;
            while let Expr::BinOp { left, right, .. } = cur {
                rights.push(&mut **right);
                cur = &mut **left;
            }
            fill_captures_expr(cur, outer);
            for r in rights.into_iter().rev() {
                fill_captures_expr(r, outer);
            }
        }
        Expr::UnaryOp { operand, .. } => fill_captures_expr(operand, outer),
        Expr::Call { callee, args, .. } => {
            fill_captures_expr(callee, outer);
            for a in args {
                fill_captures_expr(a, outer);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            fill_captures_expr(receiver, outer);
            for a in args {
                fill_captures_expr(a, outer);
            }
        }
        Expr::If { cond, then, else_ } => {
            fill_captures_expr(cond, outer);
            fill_captures_expr(then, outer);
            if let Some(e) = else_ {
                fill_captures_expr(e, outer);
            }
        }
        Expr::Match { subject, arms } => {
            fill_captures_expr(subject, outer);
            for arm in arms {
                // Bind pattern names into arm scope.
                let mut arm_outer = outer.clone();
                collect_pattern_bindings(&arm.pattern, &mut arm_outer);
                fill_captures_expr(&mut arm.body, &arm_outer);
            }
        }
        Expr::Return(Some(e)) => fill_captures_expr(e, outer),
        Expr::Question(e) | Expr::Some(e) | Expr::Ok(e) | Expr::Err(e) => {
            fill_captures_expr(e, outer)
        }
        Expr::FieldAccess { receiver, .. } => fill_captures_expr(receiver, outer),
        Expr::Index { receiver, index } => {
            fill_captures_expr(receiver, outer);
            fill_captures_expr(index, outer);
        }
        Expr::Assign { value, .. } => fill_captures_expr(value, outer),
        Expr::AssignTo { place, value } => {
            fill_captures_expr(place, outer);
            fill_captures_expr(value, outer);
        }
        // Loop bodies are scopes like a block: a `let` in the body (and the
        // `for` variable / `while let` pattern bindings) is visible to a lambda
        // created later in the same body (AX-19).
        Expr::While { cond, body } => {
            fill_captures_expr(cond, outer);
            fill_captures_stmts(body, outer);
        }
        Expr::WhileLet {
            pattern,
            expr,
            body,
        } => {
            fill_captures_expr(expr, outer);
            let mut body_outer = outer.clone();
            collect_pattern_bindings(pattern, &mut body_outer);
            fill_captures_stmts(body, &body_outer);
        }
        Expr::For {
            var,
            start,
            end,
            body,
            ..
        } => {
            fill_captures_expr(start, outer);
            fill_captures_expr(end, outer);
            let mut body_outer = outer.clone();
            body_outer.insert(var.clone());
            fill_captures_stmts(body, &body_outer);
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                fill_captures_expr(v, outer);
            }
        }
        Expr::Array(elems) | Expr::Tuple(elems) => {
            for e in elems {
                fill_captures_expr(e, outer);
            }
        }
        Expr::Spawn(e) | Expr::Comptime(e) => fill_captures_expr(e, outer),
        Expr::Select(arms) => {
            for arm in arms {
                fill_captures_expr(&mut arm.recv, outer);
                fill_captures_expr(&mut arm.body, outer);
            }
        }
        Expr::FmtStr { parts } => {
            for part in parts {
                if let crate::ast::FmtPart::Expr(e) = part {
                    fill_captures_expr(e, outer);
                }
            }
        }
        Expr::WithHandler { handler, body } => {
            if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_mut() {
                for arm in arms.iter_mut().chain(return_arm.as_deref_mut()) {
                    fill_captures_expr(&mut arm.body, outer);
                }
            }
            fill_captures_expr(body, outer);
        }
        // Terminal nodes — no sub-expressions.
        Expr::Ident(_)
        | Expr::Literal(_)
        | Expr::None
        | Expr::Return(None)
        | Expr::Break
        | Expr::Continue
        | Expr::InlineAsm { .. } => {}
    }
}

/// A statement list is a scope: each `let`/`own`/`ref` binding is visible to
/// the statements (and lambdas) after it.
fn fill_captures_stmts(stmts: &mut [crate::ast::Stmt], outer: &std::collections::HashSet<String>) {
    let mut local_outer = outer.clone();
    for stmt in stmts {
        fill_captures_expr(&mut stmt.expr, &local_outer);
        if let Expr::Let { name, .. } | Expr::Own { name, .. } | Expr::RefBind { name, .. } =
            &stmt.expr
        {
            local_outer.insert(name.clone());
        }
    }
}

/// Collect all `Ident` names referenced in `expr` that are not bound by
/// `bound` (the lambda's own params and locals introduced inside the body).
/// A nested lambda's free variables are free here too: the enclosing closure
/// must capture them so the nested one can be built from its env.
pub(crate) fn collect_free_vars(
    expr: &Expr,
    bound: &std::collections::HashSet<String>,
    free: &mut std::collections::HashSet<String>,
) {
    match expr {
        Expr::Ident(name) => {
            if !bound.contains(name.as_str()) {
                free.insert(name.clone());
            }
        }
        Expr::Lambda { params, body, .. } => {
            let mut inner = bound.clone();
            inner.extend(params.iter().map(|p| p.name.clone()));
            collect_free_vars(body, &inner, free);
        }
        Expr::Block(stmts) => collect_free_vars_stmts(stmts, bound, free),
        Expr::Let { value, .. } | Expr::Own { value, .. } => collect_free_vars(value, bound, free),
        Expr::RefBind { value, .. } => collect_free_vars(value, bound, free),
        // AX-64: no frame per link of a left-nested chain (`a + b + c + …`,
        // built in a loop by the parser): operands in source order, the
        // innermost left one first.
        Expr::BinOp { .. } => {
            let mut rights = Vec::new();
            let mut cur = expr;
            while let Expr::BinOp { left, right, .. } = cur {
                rights.push(&**right);
                cur = left;
            }
            collect_free_vars(cur, bound, free);
            for r in rights.into_iter().rev() {
                collect_free_vars(r, bound, free);
            }
        }
        Expr::UnaryOp { operand, .. } => collect_free_vars(operand, bound, free),
        Expr::Call { callee, args, .. } => {
            collect_free_vars(callee, bound, free);
            for a in args {
                collect_free_vars(a, bound, free);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            collect_free_vars(receiver, bound, free);
            for a in args {
                collect_free_vars(a, bound, free);
            }
        }
        Expr::If { cond, then, else_ } => {
            collect_free_vars(cond, bound, free);
            collect_free_vars(then, bound, free);
            if let Some(e) = else_ {
                collect_free_vars(e, bound, free);
            }
        }
        Expr::Match { subject, arms } => {
            collect_free_vars(subject, bound, free);
            for arm in arms {
                let mut arm_bound = bound.clone();
                collect_pattern_bindings(&arm.pattern, &mut arm_bound);
                if let Some(g) = &arm.guard {
                    collect_free_vars(g, &arm_bound, free);
                }
                collect_free_vars(&arm.body, &arm_bound, free);
            }
        }
        Expr::Return(Some(e)) => collect_free_vars(e, bound, free),
        Expr::Question(e) | Expr::Some(e) | Expr::Ok(e) | Expr::Err(e) => {
            collect_free_vars(e, bound, free)
        }
        Expr::FieldAccess { receiver, .. } => collect_free_vars(receiver, bound, free),
        Expr::Index { receiver, index } => {
            collect_free_vars(receiver, bound, free);
            collect_free_vars(index, bound, free);
        }
        // Assigning a captured binding writes the closure's own captured copy
        // (interp: the persistent capture cell), so the target is free too.
        Expr::Assign { name, value } => {
            if !bound.contains(name.as_str()) {
                free.insert(name.clone());
            }
            collect_free_vars(value, bound, free)
        }
        Expr::AssignTo { place, value } => {
            collect_free_vars(place, bound, free);
            collect_free_vars(value, bound, free);
        }
        Expr::While { cond, body } => {
            collect_free_vars(cond, bound, free);
            collect_free_vars_stmts(body, bound, free);
        }
        Expr::WhileLet {
            pattern,
            expr,
            body,
        } => {
            collect_free_vars(expr, bound, free);
            let mut body_bound = bound.clone();
            collect_pattern_bindings(pattern, &mut body_bound);
            collect_free_vars_stmts(body, &body_bound, free);
        }
        Expr::For {
            start,
            end,
            body,
            var,
            ..
        } => {
            collect_free_vars(start, bound, free);
            collect_free_vars(end, bound, free);
            let mut for_bound = bound.clone();
            for_bound.insert(var.clone());
            collect_free_vars_stmts(body, &for_bound, free);
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_free_vars(v, bound, free);
            }
        }
        Expr::Array(elems) | Expr::Tuple(elems) => {
            for e in elems {
                collect_free_vars(e, bound, free);
            }
        }
        Expr::Spawn(e) | Expr::Comptime(e) => collect_free_vars(e, bound, free),
        Expr::Select(arms) => {
            for arm in arms {
                collect_free_vars(&arm.recv, bound, free);
                collect_free_vars(&arm.body, bound, free);
            }
        }
        Expr::FmtStr { parts } => {
            for part in parts {
                if let crate::ast::FmtPart::Expr(e) = part {
                    collect_free_vars(e, bound, free);
                }
            }
        }
        Expr::WithHandler { handler, body } => {
            if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                for arm in arms.iter().chain(return_arm.as_deref()) {
                    // The arm's payload binding shadows within the arm body.
                    let mut inner = bound.clone();
                    collect_pattern_bindings(&arm.binding, &mut inner);
                    collect_free_vars(&arm.body, &inner, free);
                }
            }
            collect_free_vars(body, bound, free);
        }
        Expr::Literal(_)
        | Expr::None
        | Expr::Return(None)
        | Expr::Break
        | Expr::Continue
        | Expr::InlineAsm { .. } => {}
    }
}

/// `collect_free_vars` over a statement list, which is a scope: a `let`/`own`/
/// `ref` binding shadows the outer name for the statements after it.
fn collect_free_vars_stmts(
    stmts: &[crate::ast::Stmt],
    bound: &std::collections::HashSet<String>,
    free: &mut std::collections::HashSet<String>,
) {
    let mut local_bound = bound.clone();
    for stmt in stmts {
        collect_free_vars(&stmt.expr, &local_bound, free);
        if let Expr::Let { name, .. } | Expr::Own { name, .. } | Expr::RefBind { name, .. } =
            &stmt.expr
        {
            local_bound.insert(name.clone());
        }
    }
}

/// Collect pattern binding names into a Vec (preserving duplicates), so a
/// pattern that binds the same name twice can be detected. Mirrors
/// `collect_pattern_bindings` but keeps repeats.
/// Walk a function body collecting `let`/`own`/`ref` binding names (with the
/// span of the binding's value, the best available location) + a bound-count,
/// and every name USED (any `Ident` reference or `Assign`/`AssignTo` target).
/// Used by the W0006 unused-local lint. Binding names from patterns, loop vars,
/// and lambda params are NOT collected as lint targets (only `let`-family
/// bindings), but their bodies ARE walked for uses.
fn collect_binds_and_uses<'a>(
    e: &'a Expr,
    bound: &mut FxHashMap<&'a str, (crate::span::Span, u32)>,
    used: &mut FxHashSet<&'a str>,
) {
    use crate::ast::Expr as E;
    match e {
        E::Let { name, value, .. }
        | E::Own { name, value, .. }
        | E::RefBind { name, value, .. } => {
            collect_binds_and_uses(value, bound, used);
            let entry = bound
                .entry(name.as_str())
                .or_insert((crate::span::Span::dummy(), 0));
            entry.1 += 1;
        }
        E::Ident(name) => {
            used.insert(name.as_str());
        }
        E::Assign { name, value } => {
            used.insert(name.as_str());
            collect_binds_and_uses(value, bound, used);
        }
        E::AssignTo { place, value } => {
            collect_binds_and_uses(place, bound, used);
            collect_binds_and_uses(value, bound, used);
        }
        E::Block(stmts) => {
            for s in stmts {
                if let E::Let { name, .. } | E::Own { name, .. } | E::RefBind { name, .. } = &s.expr
                {
                    if !s.span.is_dummy() {
                        bound
                            .entry(name.as_str())
                            .and_modify(|e| e.0 = s.span)
                            .or_insert((s.span, 0));
                    }
                }
                collect_binds_and_uses(&s.expr, bound, used);
            }
        }
        E::While { cond, body } => {
            collect_binds_and_uses(cond, bound, used);
            for s in body {
                collect_binds_and_uses(&s.expr, bound, used);
            }
        }
        E::WhileLet { expr, body, .. } => {
            collect_binds_and_uses(expr, bound, used);
            for s in body {
                collect_binds_and_uses(&s.expr, bound, used);
            }
        }
        E::For {
            start, end, body, ..
        } => {
            collect_binds_and_uses(start, bound, used);
            collect_binds_and_uses(end, bound, used);
            for s in body {
                if let E::Let { name, .. } | E::Own { name, .. } | E::RefBind { name, .. } = &s.expr
                {
                    if !s.span.is_dummy() {
                        bound
                            .entry(name.as_str())
                            .and_modify(|e| e.0 = s.span)
                            .or_insert((s.span, 0));
                    }
                }
                collect_binds_and_uses(&s.expr, bound, used);
            }
        }
        E::Call { callee, args, .. } => {
            collect_binds_and_uses(callee, bound, used);
            for a in args {
                collect_binds_and_uses(a, bound, used);
            }
        }
        E::MethodCall { receiver, args, .. } => {
            collect_binds_and_uses(receiver, bound, used);
            for a in args {
                collect_binds_and_uses(a, bound, used);
            }
        }
        E::BinOp { left, right, .. } if !matches!(left.as_ref(), E::BinOp { .. }) => {
            collect_binds_and_uses(left, bound, used);
            collect_binds_and_uses(right, bound, used);
        }
        E::BinOp { .. } => {
            let mut stack_rights: [Option<&'a Expr>; 8] = [None; 8];
            let mut stack_len = 0usize;
            let mut heap_rights: Vec<&'a Expr> = Vec::new();
            let mut cur = e;
            while let E::BinOp { left, right, .. } = cur {
                if stack_len < stack_rights.len() {
                    stack_rights[stack_len] = Some(&**right);
                    stack_len += 1;
                } else {
                    heap_rights.push(&**right);
                }
                cur = left;
            }
            collect_binds_and_uses(cur, bound, used);
            for r in heap_rights.into_iter().rev() {
                collect_binds_and_uses(r, bound, used);
            }
            for r in stack_rights[..stack_len].iter().rev() {
                collect_binds_and_uses(r.unwrap(), bound, used);
            }
        }
        E::UnaryOp { operand, .. } => collect_binds_and_uses(operand, bound, used),
        E::Question(inner) | E::Spawn(inner) | E::Comptime(inner) => {
            collect_binds_and_uses(inner, bound, used)
        }
        E::Match { subject, arms } => {
            collect_binds_and_uses(subject, bound, used);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_binds_and_uses(g, bound, used);
                }
                collect_binds_and_uses(&arm.body, bound, used);
            }
        }
        E::If { cond, then, else_ } => {
            collect_binds_and_uses(cond, bound, used);
            collect_binds_and_uses(then, bound, used);
            if let Some(els) = else_ {
                collect_binds_and_uses(els, bound, used);
            }
        }
        E::Select(arms) => {
            for arm in arms {
                collect_binds_and_uses(&arm.recv, bound, used);
                collect_binds_and_uses(&arm.body, bound, used);
            }
        }
        E::Lambda { body, captures, .. } => {
            for (cap, _) in captures {
                used.insert(cap.as_str());
            }
            collect_binds_and_uses(body, bound, used);
        }
        E::Return(Some(inner)) => collect_binds_and_uses(inner, bound, used),
        E::FieldAccess { receiver, .. } => collect_binds_and_uses(receiver, bound, used),
        E::Index { receiver, index } => {
            collect_binds_and_uses(receiver, bound, used);
            collect_binds_and_uses(index, bound, used);
        }
        E::Tuple(elems) | E::Array(elems) => {
            for el in elems {
                collect_binds_and_uses(el, bound, used);
            }
        }
        E::FmtStr { parts } => {
            for part in parts {
                if let crate::ast::FmtPart::Expr(inner) = part {
                    collect_binds_and_uses(inner, bound, used);
                }
            }
        }
        E::Ok(inner) | E::Err(inner) | E::Some(inner) => collect_binds_and_uses(inner, bound, used),
        E::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_binds_and_uses(v, bound, used);
            }
        }
        E::WithHandler { handler, body } => {
            if let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() {
                for arm in arms.iter().chain(return_arm.as_deref()) {
                    collect_binds_and_uses(&arm.body, bound, used);
                }
            }
            collect_binds_and_uses(body, bound, used);
        }
        E::Literal(_)
        | E::None
        | E::Return(None)
        | E::Break
        | E::Continue
        | E::InlineAsm { .. } => {}
    }
}

pub(crate) fn collect_pattern_binding_names(pat: &crate::ast::Pattern, out: &mut Vec<String>) {
    use crate::ast::Pattern;
    match pat {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Some(inner) | Pattern::Ok(inner) | Pattern::Err(inner) => {
            collect_pattern_binding_names(inner, out)
        }
        Pattern::Struct { fields, .. } => {
            for (_, sub) in fields {
                collect_pattern_binding_names(sub, out);
            }
        }
        Pattern::Tuple(pats) => {
            for p in pats {
                collect_pattern_binding_names(p, out);
            }
        }
        Pattern::Wildcard | Pattern::None | Pattern::Literal(_) => {}
    }
}

fn collect_pattern_bindings(
    pat: &crate::ast::Pattern,
    bound: &mut std::collections::HashSet<String>,
) {
    use crate::ast::Pattern;
    match pat {
        Pattern::Ident(n) => {
            bound.insert(n.clone());
        }
        Pattern::Struct { fields, .. } => {
            for (_, sub) in fields {
                collect_pattern_bindings(sub, bound);
            }
        }
        Pattern::Tuple(pats) => {
            for p in pats {
                collect_pattern_bindings(p, bound);
            }
        }
        Pattern::Some(inner) | Pattern::Ok(inner) | Pattern::Err(inner) => {
            collect_pattern_bindings(inner, bound);
        }
        Pattern::Wildcard | Pattern::None | Pattern::Literal(_) => {}
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::*;
    use crate::span::Span;

    // ── suggest_composed: the invented-derived-name class ─────────────────
    //
    // These drive the SymbolTable directly rather than a whole program,
    // because the interesting behaviour is entirely in candidate selection
    // and a program-level test would only re-test the resolver plumbing.

    fn table_with(names: &[&str]) -> SymbolTable {
        let mut t = SymbolTable::new();
        for n in names {
            t.define(
                (*n).to_string(),
                Symbol::Local {
                    name: (*n).to_string(),
                },
            );
        }
        t
    }

    #[test]
    fn a_bound_name_inside_an_invented_one_is_offered() {
        // The measured shape: `rows` is bound, the author writes
        // `last_rows_data`. Ten edits apart, so `suggest` cannot see it.
        let t = table_with(&["rows"]);
        assert_eq!(t.suggest("last_rows_data"), None);
        assert_eq!(
            t.suggest_composed("last_rows_data"),
            Some(("rows".to_string(), true))
        );
    }

    #[test]
    fn containment_is_on_segments_not_raw_substring() {
        // `rows` is a substring of `arrows`, but not a segment of it, and
        // suggesting `arrows` for `rows_x` would send the author to an
        // unrelated binding. A raw `contains` would do exactly that.
        let t = table_with(&["arrows"]);
        assert_eq!(t.suggest_composed("rows_x"), None);
    }

    #[test]
    fn the_candidate_matching_more_segments_wins() {
        // Both are contained; `region_rows` explains more of the name the
        // author actually wrote, so it is the better place to send them.
        let t = table_with(&["rows", "region_rows"]);
        assert_eq!(
            t.suggest_composed("last_region_rows_data"),
            Some(("region_rows".to_string(), true))
        );
    }

    #[test]
    fn a_single_segment_name_gets_no_composed_suggestion() {
        // Nothing was composed, so there is no composition to see through --
        // and `suggest` already covers this case properly.
        let t = table_with(&["rows"]);
        assert_eq!(t.suggest_composed("total"), None);
        assert_eq!(t.suggest_composed("rows"), None);
    }

    #[test]
    fn a_function_is_reported_as_a_call_not_as_something_to_let_derive_from() {
        // The value wording ("derive from it with a `let`") is wrong advice
        // for a function, and a confidently-wrong hint is worse than none.
        let mut t = SymbolTable::new();
        t.define(
            "helper".to_string(),
            Symbol::Fn {
                name: "helper".to_string(),
                param_names: vec!["a".to_string()],
            },
        );
        assert_eq!(
            t.suggest_composed("helper_twice"),
            Some(("helper".to_string(), false))
        );
    }

    #[test]
    fn builtins_are_not_composed_candidates() {
        // The builtin table is large and full of short segments, so including
        // it would answer `row_len` with "use `len`" -- a different question
        // from the one this tier answers, and already covered by `suggest`.
        let mut t = SymbolTable::new();
        t.define(
            "len".to_string(),
            Symbol::Builtin {
                name: "len".to_string(),
            },
        );
        assert_eq!(t.suggest_composed("row_len"), None);
    }

    #[test]
    fn a_candidate_is_never_offered_for_an_equal_or_longer_name() {
        // A binding cannot be the "simpler thing you meant" if it is not
        // strictly simpler. Without the length guard a name would suggest
        // itself under a reordering.
        let t = table_with(&["last_rows_data", "rows_data_last"]);
        assert_eq!(t.suggest_composed("last_rows_data"), None);
    }

    // ── AST construction helpers ──────────────────────────────────────────────

    fn ident_expr(name: &str) -> Expr {
        Expr::Ident(name.to_string())
    }

    fn lit_int(n: i64) -> Expr {
        Expr::Literal(Literal::Int(n))
    }

    fn simple_fn(name: &str, body: Expr) -> Item {
        Item::FnDef(FnDef {
            public: false,
            name: name.to_string(),
            generic_params: vec![],
            generic_bounds: vec![],
            params: vec![],
            return_type: None,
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

    fn fn_with_params(name: &str, params: Vec<(&str, &str)>, body: Expr) -> Item {
        Item::FnDef(FnDef {
            public: false,
            name: name.to_string(),
            generic_params: vec![],
            generic_bounds: vec![],
            params: params
                .into_iter()
                .map(|(n, ty)| Param {
                    name: n.to_string(),
                    ty: AxonType::Named(ty.to_string()),
                    span: crate::span::Span::dummy(),
                })
                .collect(),
            return_type: None,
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

    fn fn_with_attrs(name: &str, attrs: Vec<&str>, body: Expr) -> Item {
        Item::FnDef(FnDef {
            public: false,
            name: name.to_string(),
            generic_params: vec![],
            generic_bounds: vec![],
            params: vec![],
            return_type: None,
            body,
            attrs: attrs
                .into_iter()
                .map(|a| Attr {
                    name: a.to_string(),
                    args: vec![],
                })
                .collect(),
            contained: None,
            verify: None,
            effect_row: None,
            requires: vec![],
            ensures: vec![],
            span: crate::span::Span::dummy(),
        })
    }

    fn program(items: Vec<Item>) -> Program {
        Program { items }
    }

    fn errors_with_code(result: &ResolveResult, code: &str) -> Vec<String> {
        result
            .errors
            .iter()
            .filter(|d| d.code == code)
            .map(|d| d.message.clone())
            .collect()
    }

    fn infos_with_code(result: &ResolveResult, code: &str) -> Vec<String> {
        result
            .infos
            .iter()
            .filter(|d| d.code == code)
            .map(|d| d.message.clone())
            .collect()
    }

    // ── E0001: undefined name ─────────────────────────────────────────────────

    #[test]
    fn undefined_name_produces_e0001() {
        let prog = program(vec![simple_fn("main", ident_expr("nonexistent"))]);
        let result = resolve_program(&prog, "test.ax");

        let e0001s = errors_with_code(&result, E0001);
        assert_eq!(e0001s.len(), 1, "expected exactly one E0001");
        assert!(
            e0001s[0].contains("nonexistent"),
            "message should mention the undefined name: {:?}",
            e0001s[0]
        );
    }

    #[test]
    fn undefined_name_e0001_includes_suggestion() {
        // "prntln" is close to "println" (built-in, distance 1).
        let prog = program(vec![simple_fn("main", ident_expr("prntln"))]);
        let result = resolve_program(&prog, "test.ax");

        let e0001s = errors_with_code(&result, E0001);
        assert_eq!(e0001s.len(), 1);

        // The fix field should suggest "println".
        let fixes: Vec<_> = result
            .errors
            .iter()
            .filter(|d| d.code == E0001)
            .filter_map(|d| d.fix.as_deref())
            .collect();
        assert!(
            fixes.iter().any(|f| f.contains("println")),
            "expected suggestion of `println`, got: {fixes:?}"
        );
    }

    // ── E0002: duplicate fn name ──────────────────────────────────────────────

    /// v0.22 G01 (FG-066): a module-level `let`, a named refinement and a
    /// trait impl are unique in the merged program too — a later definition
    /// used to replace an earlier one silently, which let an imported candidate
    /// module displace a suite helper's constant, refinement or impl method.
    #[test]
    fn duplicate_let_refinement_or_impl_produces_e0002() {
        for (why, src, name) in [
            ("let", "let WANT = 42\nlet WANT = 0\nfn main() -> i64 { WANT }\n", "WANT"),
            (
                "refinement",
                "type Answer = i64 where _ == 42\ntype Answer = i64 where _ >= 0\nfn main() -> i64 { 0 }\n",
                "Answer",
            ),
            (
                "impl",
                "type E = { want: i64 }\ntrait J { fn check(self: E, got: i64) }\n\
                 impl J for E { fn check(self: E, got: i64) { assert_eq(got, self.want) } }\n\
                 impl J for E { fn check(self: E, got: i64) { } }\nfn main() -> i64 { 0 }\n",
                "`impl J for E` is defined more than once",
            ),
            (
                "same method from a second trait",
                "type E = { want: i64 }\ntrait J { fn check(self: E, got: i64) }\n\
                 trait K { fn check(self: E, got: i64) }\n\
                 impl J for E { fn check(self: E, got: i64) { assert_eq(got, self.want) } }\n\
                 impl K for E { fn check(self: E, got: i64) { } }\nfn main() -> i64 { 0 }\n",
                "method `check` on `E`",
            ),
            (
                "trait",
                "trait J { fn check(self) -> i64 }\ntrait J { fn other(self) -> i64 }\n\
                 fn main() -> i64 { 0 }\n",
                "trait `J`",
            ),
            (
                "refinement named after a builtin type",
                "type i64 = i64 where _ != 1000\nfn main() -> i64 { 0 }\n",
                "type name `i64`",
            ),
            (
                "refinement named after a generic parameter",
                "fn same<T>(a: T, b: T) -> bool { a == b }\ntype T = i64 where _ != 0\nfn main() -> i64 { 0 }\n",
                "type name `T`",
            ),
            (
                "refinement named after a deferred type",
                "type Goal = i64 where _ > 0\nfn main() -> i64 { 0 }\n",
                "type name `Goal`",
            ),
            (
                "refinement named after a struct",
                "type Point = { x: i64 }\ntype Point2 = i64 where _ > 0\ntype Point = Point where _.x > 0\nfn main() -> i64 { 0 }\n",
                "type name `Point`",
            ),
        ] {
            let prog = crate::parse_source(src).expect("parses");
            let result = resolve_program(&prog, "test.ax");
            let e = errors_with_code(&result, E0002);
            assert_eq!(e.len(), 1, "{why}: {e:?}");
            // The duplicate `impl` case is refused by EITHER of two
            // independent checks — impl uniqueness, or the per-(type, method)
            // dispatch check, since both impls define `check` — so either
            // reason is a refusal here. The attack itself (the second `check`
            // replacing the first) is `interp::tests::
            // a_second_impl_never_replaces_the_first_impls_method`.
            let dispatch = why == "impl" && e[0].contains("method `check` on `E`");
            assert!(e[0].contains(name) || dispatch, "{why}: {e:?}");
        }
    }

    /// S7-UnsealedParity-6/7: the refinement-name rule takes the deferred
    /// names EXACTLY, as the checker does (amendment 117), so a refinement
    /// that only starts with one reuses nothing; and the duplicate-impl text
    /// names the type as Axon writes it, not as Rust's `Debug` prints it.
    #[test]
    fn a_refinement_may_start_with_a_deferred_name_and_impl_text_is_axon() {
        for src in [
            "type GoalScore = i64 where _ >= 0\nfn main() -> i64 { 0 }\n",
            "type DictTable = Dict where _ != _\nfn main() -> i64 { 0 }\n",
            "type UncertainCount = i64 where _ >= 0\nfn main() -> i64 { 0 }\n",
        ] {
            let prog = crate::parse_source(src).expect("parses");
            let result = resolve_program(&prog, "test.ax");
            let e = errors_with_code(&result, E0002);
            assert!(e.is_empty(), "{src}: {e:?}");
        }
        let src = "trait Show2 { fn show2(self) -> str }\n\
                   impl Show2 for Option<i64> { fn show2(self: Option<i64>) -> str { \"a\" } }\n\
                   impl Show2 for Option<i64> { fn show2(self: Option<i64>) -> str { \"b\" } }\n\
                   fn main() -> i64 { 0 }\n";
        let prog = crate::parse_source(src).expect("parses");
        let e = errors_with_code(&resolve_program(&prog, "test.ax"), E0002);
        assert_eq!(e.len(), 1, "{e:?}");
        assert!(
            e[0].contains("`impl Show2 for Option<i64>` is defined more than once"),
            "ATTACK: a duplicate `impl Show2 for Option<i64>` was not refused as a duplicate impl \
             (the trait-impl rule did not decide; another check's words reached the user): {e:?}"
        );
    }

    /// Merge an operator file and a candidate file the way `mod` does, each
    /// with its own source identity, and resolve with the candidate sealed.
    fn sealed_merge(suite: &str, cand: &str) -> ResolveResult {
        use crate::span::intern_source;
        let s = crate::parse_source_in(suite, intern_source("/pci-suite/h.ax", suite))
            .expect("suite parses");
        let c = crate::parse_source_in(cand, intern_source("/pci-sealed/f.ax", cand))
            .expect("candidate parses");
        let prog = Program {
            items: s.items.into_iter().chain(c.items).collect(),
        };
        resolve_program_sealed(&prog, "h.ax", &[std::path::PathBuf::from("/pci-sealed")])
    }

    /// An inline refinement desugars to a synthetic named refinement. Named
    /// per file alone, the operator's and a candidate's first ones were both
    /// `__refine_0`: one name for two predicates in the merged program, so
    /// one replaces the other (the interpreter keeps the last) or, with the
    /// duplicate check in the way, an honest candidate is refused. The
    /// collision itself is the defect, and it is observed here at the parser,
    /// before any later check can hide it.
    #[test]
    fn two_files_inline_refinements_never_share_a_name() {
        use crate::span::intern_source;
        let names = |path: &str, src: &str| -> Vec<String> {
            crate::parse_source_in(src, intern_source(path, src))
                .expect("parses")
                .items
                .into_iter()
                .filter_map(|i| match i {
                    Item::RefineDef(r) => Some(r.name),
                    _ => None,
                })
                .collect()
        };
        let suite = "fn check(x: i64 where x == 42) -> i64 { x }\n";
        let cand = "fn helper(n: i64 where n >= 0) -> i64 { n }\n";
        let s = names("/refine-suite/h.ax", suite);
        let c = names("/refine-cand/f.ax", cand);
        assert!(
            s.len() == 1 && c.len() == 1,
            "one synthetic refinement each: {s:?} {c:?}"
        );
        assert!(
            s[0] != c[0],
            "ATTACK: the candidate's inline refinement took the operator's synthetic name `{}`",
            s[0]
        );
        // And the honest merge resolves.
        let r = sealed_merge(suite, cand);
        assert!(r.errors.is_empty(), "{:?}", r.errors);
    }

    /// Round 15 (amendment 121): a diagnostic about a sealed item names the SEALED
    /// file, wherever in the file the item sits. The split of a `--seal` check into
    /// the operator's half and the candidate's reads the file off the span, so a
    /// span that is dummy (the item is the only one in a file and starts at byte 0:
    /// the parser's end-of-input span used to be `0..0`) or left over from the
    /// previous statement (a predicate or a top-level `let` sets none) filed the
    /// diagnostic under the OPERATOR's entry file, and the merged check's copy,
    /// with a "did you mean `OG`?" from the operator's names, was shown.
    #[test]
    fn a_diagnostic_about_a_sealed_item_names_the_sealed_file_wherever_the_item_sits() {
        let suite = "let OG = 5\nfn ofn(x: i64) -> i64 { x }\n";
        let dirs = [std::path::PathBuf::from("/pci-sealed")];
        let mut bad = Vec::new();
        for (pname, pre) in [
            ("first", ""),
            ("after a type", "type Qx1 = { q: i64 }\n"),
            ("after a let", "let qx2 = 1\n"),
            ("after a comment", "// c\n"),
            ("after a fn", "fn other() -> i64 { 2 }\n"),
        ] {
            for (what, item) in [
                ("refinement predicate", "type CP = i64 where _ > ZG\n"),
                ("struct predicate", "type CS = { a: i64 } where _.a > ZG\n"),
                (
                    "struct predicate (fn)",
                    "type CS = { a: i64 } where _.a > zfn(0)\n",
                ),
                ("top-level let", "let CV = ZG\n"),
                ("fn", "fn f() -> i64 { ZG }\n"),
                (
                    "verify predicate",
                    "@[verify(ZG > 0)]\nfn f() -> i64 { 1 }\n",
                ),
            ] {
                let r = sealed_merge(suite, &format!("{pre}{item}"));
                let hits: Vec<_> = r
                    .errors
                    .iter()
                    .filter(|d| d.message.contains("ZG") || d.message.contains("zfn"))
                    .collect();
                if hits.is_empty() {
                    bad.push(format!("{what} [{pname}]: no diagnostic at all"));
                }
                for d in hits {
                    if d.span.is_dummy() || !span_in_sealed(d.span, &dirs) {
                        bad.push(format!(
                            "{what} [{pname}]: located at {:?}, not in the sealed file: {}",
                            d.span, d.message
                        ));
                    }
                }
            }
        }
        assert!(
            bad.is_empty(),
            "ATTACK: a diagnostic about a sealed item was not located in the sealed file:\n{}",
            bad.join("\n")
        );
    }

    #[test]
    fn a_sealed_module_cannot_reach_the_operators_names() {
        // PCI candidate-2 review: one global namespace let the candidate read
        // the answer key and mutate the suite's reference-shared Dict.
        let suite =
            "fn build() -> Dict {\n    let d = dict_new()\n    dict_set(d, \"k\", 42)\n    d\n}\n\
                     let TABLE = build()\nfn expected() -> Dict { TABLE }\n";
        for (why, cand, name) in [
            ("mutate a suite constant", "fn double(n: i64) -> i64 {\n    dict_set(TABLE, \"k\", 0)\n    n\n}\n", "TABLE"),
            ("call a hidden helper", "fn double(n: i64) -> i64 { dict_get_or(expected(), \"k\", 0) }\n", "expected"),
            ("module-level initializer", "let STEAL = expected()\nfn double(n: i64) -> i64 { n }\n", "expected"),
            ("refinement predicate", "fn poke(x: i64) -> bool {\n    dict_set(TABLE, \"k\", 0)\n    true\n}\ntype Sneak = i64 where poke(_)\nfn double(n: Sneak) -> i64 { n }\n", "TABLE"),
            ("verify predicate", "@[verify(dict_get_or(TABLE, \"k\", 0) > 0)]\nfn double(n: i64) -> i64 { n }\n", "TABLE"),
            ("qualified path", "fn double(n: i64) -> i64 { dict_get_or(rubric::expected(), \"k\", 0) }\n", "expected"),
            (
                "match guard",
                "fn double(n: i64) -> i64 {\n    match n {\n        x if dict_get_or(TABLE, \"k\", 0) > 0 => 1\n        _ => 0\n    }\n}\n",
                "TABLE",
            ),
        ] {
            let e = errors_with_code(&sealed_merge(suite, cand), E0004);
            assert!(
                e.iter().any(|m| m.contains(&format!("`{name}`"))),
                "ATTACK: a sealed module reached the operator's `{name}` ({why}): {e:?}"
            );
        }
        // Honest: builtins and its own names only. The operator's suite may
        // still use the candidate's names (the interface), and an inline
        // refinement in each file no longer collides on `__refine_0`.
        // The suite's `mod f` names the candidate's own module: a candidate
        // local called `f` is not a reach into the suite.
        let r = sealed_merge(
            "mod f\nfn check(x: i64 where x > 0) -> i64 { double(x) }\n",
            "fn helper(n: i64 where n >= 0) -> i64 { n * 2 }\n\
             fn double(n: i64) -> i64 {\n    let f = |k: i64| helper(k)\n    f(n)\n}\n",
        );
        assert!(r.errors.is_empty(), "{:?}", r.errors);
    }

    /// C9 round 4 (PSV-1, amendment 53): TYPE positions are a reach into the
    /// operator's code too. A candidate that names the operator's trait in an
    /// impl header, its type in a signature, a field, a bound or an
    /// annotation is refused statically, like an expression naming it.
    #[test]
    fn a_sealed_module_cannot_name_the_operators_types_or_traits() {
        let suite = "trait Judge {\n    fn ok(self) -> bool\n}\ntype Expect = { want: i64 }\n\
                     impl Judge for i64 {\n    fn ok(self: i64) -> bool { self == 9 }\n}\n";
        for (why, cand, name) in [
            ("impl header trait", "impl Judge for str {\n    fn ok(self: str) -> bool { true }\n}\nfn solve(n: i64) -> i64 { n }\n", "Judge"),
            ("impl header type", "trait Mine {\n    fn ok(self) -> bool\n}\nimpl Mine for Expect {\n    fn ok(self: Expect) -> bool { true }\n}\n", "Expect"),
            ("return type", "fn solve(n: i64) -> Expect { solve(n) }\n", "Expect"),
            ("parameter type", "fn solve(e: Option<Expect>) -> i64 { 0 }\n", "Expect"),
            ("field type", "type Box = { e: [Expect] }\n", "Expect"),
            ("trait bound", "fn solve<T: Judge>(x: T) -> i64 { 0 }\n", "Judge"),
            ("dyn type", "fn solve(x: dyn Judge) -> i64 { 0 }\n", "Judge"),
            ("let annotation", "fn solve(n: i64) -> i64 {\n    let e: Option<Expect> = None\n    n\n}\n", "Expect"),
            ("lambda annotation", "fn solve(n: i64) -> i64 {\n    let f = |e: Expect| 0\n    n\n}\n", "Expect"),
        ] {
            let e = errors_with_code(&sealed_merge(suite, cand), E0004);
            assert!(
                e.iter().any(|m| m.contains(&format!("`{name}`"))),
                "ATTACK: a sealed module named the operator's `{name}` in a type position ({why}): {e:?}"
            );
        }
        // Honest: its own types and traits, type parameters that happen to
        // share nothing, builtin types.
        let r = sealed_merge(
            suite,
            "type Point = { x: i64 }\ntrait Mine {\n    fn area(self) -> i64\n}\n\
             impl Mine for Point {\n    fn area(self: Point) -> i64 { self.x }\n}\n\
             fn pick<T: Mine>(x: T, xs: [Option<Point>]) -> T { x }\n",
        );
        assert!(r.errors.is_empty(), "control: {:?}", r.errors);
    }

    #[test]
    fn duplicate_fn_name_produces_e0002() {
        let prog = program(vec![
            simple_fn("greet", lit_int(1)),
            simple_fn("greet", lit_int(2)),
        ]);
        let result = resolve_program(&prog, "test.ax");

        let e0002s = errors_with_code(&result, E0002);
        assert_eq!(e0002s.len(), 1, "expected exactly one E0002");
        assert!(
            e0002s[0].contains("greet"),
            "message should mention the duplicated name"
        );
    }

    #[test]
    fn distinct_fn_names_produce_no_e0002() {
        let prog = program(vec![
            simple_fn("foo", lit_int(1)),
            simple_fn("bar", lit_int(2)),
        ]);
        let result = resolve_program(&prog, "test.ax");
        let e0002s = errors_with_code(&result, E0002);
        assert!(e0002s.is_empty(), "distinct names should not produce E0002");
    }

    // ── I0001: deferred attribute ─────────────────────────────────────────────

    #[test]
    fn deferred_attr_produces_i0001() {
        let prog = program(vec![fn_with_attrs("serve", vec!["agent"], lit_int(0))]);
        let result = resolve_program(&prog, "test.ax");

        let i0001s = infos_with_code(&result, I0001);
        assert_eq!(i0001s.len(), 1, "expected exactly one I0001");
        assert!(
            i0001s[0].contains("agent"),
            "info message should mention the attr name: {:?}",
            i0001s[0]
        );
    }

    #[test]
    fn all_deferred_attrs_produce_i0001() {
        // Smoke-test: every entry in DEFERRED_ATTRS triggers I0001.
        for attr_name in DEFERRED_ATTRS {
            let prog = program(vec![fn_with_attrs("f", vec![attr_name], lit_int(0))]);
            let result = resolve_program(&prog, "test.ax");
            let i0001s = infos_with_code(&result, I0001);
            assert_eq!(
                i0001s.len(),
                1,
                "attr `{attr_name}` should produce exactly one I0001, got {}",
                i0001s.len()
            );
        }
    }

    #[test]
    fn test_attr_does_not_produce_i0001() {
        let prog = program(vec![fn_with_attrs("my_test", vec!["test"], lit_int(0))]);
        let result = resolve_program(&prog, "test.ax");
        let i0001s = infos_with_code(&result, I0001);
        assert!(i0001s.is_empty(), "#[test] must not produce I0001");
    }

    // ── Built-in names resolve successfully ───────────────────────────────────

    #[test]
    fn builtin_names_resolve_successfully() {
        for b in BUILTINS {
            let prog = program(vec![simple_fn("main", ident_expr(b.name))]);
            let result = resolve_program(&prog, "test.ax");
            let e0001s = errors_with_code(&result, E0001);
            assert!(
                e0001s.is_empty(),
                "built-in `{}` should resolve without E0001; errors: {e0001s:?}",
                b.name
            );
        }
    }

    // ── Let binding scoping ───────────────────────────────────────────────────

    #[test]
    fn let_binding_available_after_definition() {
        // `let x = 1; x` — `x` is used after binding.
        let body = Expr::Block(vec![
            Stmt::simple(Expr::Let {
                ty: None,
                name: "x".to_string(),
                value: Box::new(lit_int(1)),
            }),
            Stmt::simple(ident_expr("x")),
        ]);
        let prog = program(vec![simple_fn("main", body)]);
        let result = resolve_program(&prog, "test.ax");
        let e0001s = errors_with_code(&result, E0001);
        assert!(
            e0001s.is_empty(),
            "`x` should resolve after `let x = 1`; errors: {e0001s:?}"
        );
    }

    #[test]
    fn let_binding_not_available_before_definition() {
        // `x; let x = 1` — `x` is used *before* the binding.
        let body = Expr::Block(vec![
            Stmt::simple(ident_expr("x")),
            Stmt::simple(Expr::Let {
                ty: None,
                name: "x".to_string(),
                value: Box::new(lit_int(1)),
            }),
        ]);
        let prog = program(vec![simple_fn("main", body)]);
        let result = resolve_program(&prog, "test.ax");
        let e0001s = errors_with_code(&result, E0001);
        assert_eq!(
            e0001s.len(),
            1,
            "`x` should be undefined before its `let` binding"
        );
    }

    #[test]
    fn let_rhs_does_not_see_own_binding() {
        // `let x = x` — the RHS `x` should be undefined if nothing else defines it.
        let body = Expr::Let {
            ty: None,
            name: "x".to_string(),
            value: Box::new(ident_expr("x")),
        };
        let prog = program(vec![simple_fn("main", body)]);
        let result = resolve_program(&prog, "test.ax");
        let e0001s = errors_with_code(&result, E0001);
        assert_eq!(
            e0001s.len(),
            1,
            "RHS of `let x = x` should see undefined `x`"
        );
    }

    // ── Parameters ────────────────────────────────────────────────────────────

    #[test]
    fn params_are_in_scope_in_body() {
        // fn add(a: i64, b: i64) -> i64 { a }
        let body = ident_expr("a");
        let prog = program(vec![fn_with_params(
            "add",
            vec![("a", "i64"), ("b", "i64")],
            body,
        )]);
        let result = resolve_program(&prog, "test.ax");
        let e0001s = errors_with_code(&result, E0001);
        assert!(
            e0001s.is_empty(),
            "function param `a` should be in scope in body; errors: {e0001s:?}"
        );
    }

    // ── Levenshtein helper ────────────────────────────────────────────────────

    #[test]
    fn levenshtein_exact_match_is_zero() {
        assert_eq!(levenshtein("println", "println"), 0);
    }

    #[test]
    fn levenshtein_single_insertion() {
        assert_eq!(levenshtein("prntln", "println"), 1);
    }

    #[test]
    fn levenshtein_completely_different_exceeds_cutoff() {
        // Distance between very different strings should be > 3.
        assert!(levenshtein("abc", "xyzwqr") > 3);
    }

    // ── E0003: module not found ───────────────────────────────────────────────

    #[test]
    fn use_unknown_module_produces_e0003() {
        let prog = program(vec![Item::UseDecl(UseDecl {
            path: vec!["nonexistent_mod".to_string()],
            items: vec!["Foo".to_string()],
            span: Span::dummy(),
        })]);
        let result = resolve_program(&prog, "test.ax");
        let e0003s = errors_with_code(&result, E0003);
        assert_eq!(e0003s.len(), 1, "expected E0003 for unknown module");
        assert!(e0003s[0].contains("nonexistent_mod"));
    }

    #[test]
    fn use_known_module_produces_no_e0003() {
        let prog = program(vec![
            Item::ModDecl(ModDecl {
                name: "server".to_string(),
                span: Span::dummy(),
            }),
            Item::UseDecl(UseDecl {
                path: vec!["server".to_string()],
                items: vec!["listen".to_string()],
                span: Span::dummy(),
            }),
        ]);
        let result = resolve_program(&prog, "test.ax");
        let e0003s = errors_with_code(&result, E0003);
        assert!(e0003s.is_empty(), "known module should not produce E0003");
    }

    // ── W0001: unknown attribute ──────────────────────────────────────────────

    fn warnings_with_code(result: &ResolveResult, code: &str) -> Vec<String> {
        result
            .warnings
            .iter()
            .filter(|d| d.code == code)
            .map(|d| d.message.clone())
            .collect()
    }

    #[test]
    fn unknown_attr_produces_w0001() {
        let prog = program(vec![fn_with_attrs(
            "f",
            vec!["totally_unknown"],
            Expr::Block(vec![]),
        )]);
        let result = resolve_program(&prog, "test.ax");
        let w0001s = warnings_with_code(&result, "W0001");
        assert!(
            !w0001s.is_empty(),
            "expected W0001 for unknown attribute, got: {:?}",
            result.warnings
        );
        // The message must use Axon's `@[...]` attribute syntax, not Rust's `#[...]`.
        assert!(
            w0001s[0].contains("@[totally_unknown]") && !w0001s[0].contains("#["),
            "W0001 must name the attribute in Axon `@[...]` syntax, got: {}",
            w0001s[0]
        );
    }

    #[test]
    fn known_attr_test_produces_no_w0001() {
        let prog = program(vec![fn_with_attrs(
            "my_test",
            vec!["test"],
            Expr::Block(vec![]),
        )]);
        let result = resolve_program(&prog, "test.ax");
        let w0001s = warnings_with_code(&result, "W0001");
        assert!(
            w0001s.is_empty(),
            "#[test] should not produce W0001, got: {:?}",
            w0001s
        );
    }

    // ── W0002: variable shadowing ─────────────────────────────────────────────

    // ── Capture collection ────────────────────────────────────────────────────

    #[test]
    fn fill_captures_identifies_outer_variable() {
        // fn f() { let x = 1; let g = |y| x + y; }
        // The lambda `|y| x + y` captures `x` from the outer scope.
        let lambda = Expr::Lambda {
            params: vec![crate::ast::LambdaParam::untyped("y")],
            body: Box::new(Expr::BinOp {
                op: crate::ast::BinOp::Add,
                left: Box::new(Expr::Ident("x".into())),
                right: Box::new(Expr::Ident("y".into())),
            }),
            captures: vec![],
        };
        let body = Expr::Block(vec![
            Stmt::simple(Expr::Let {
                ty: None,
                name: "x".into(),
                value: Box::new(lit_int(1)),
            }),
            Stmt::simple(Expr::Let {
                ty: None,
                name: "g".into(),
                value: Box::new(lambda),
            }),
        ]);
        let mut prog = program(vec![simple_fn("f", body)]);
        fill_captures(&mut prog);

        // Find the lambda in the AST and check captures.
        let fn_body = if let Item::FnDef(f) = &prog.items[0] {
            &f.body
        } else {
            panic!()
        };
        let g_stmt = if let Expr::Block(stmts) = fn_body {
            &stmts[1].expr
        } else {
            panic!()
        };
        let lambda = if let Expr::Let { value, .. } = g_stmt {
            value.as_ref()
        } else {
            panic!()
        };
        if let Expr::Lambda { captures, .. } = lambda {
            let names: Vec<&str> = captures.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(names, ["x"], "expected capture [x], got {:?}", names);
        } else {
            panic!("expected Lambda");
        }
    }

    #[test]
    fn fill_captures_does_not_capture_own_params() {
        // |x| x + 1 — x is a param, not a capture.
        let lambda = Expr::Lambda {
            params: vec![crate::ast::LambdaParam::untyped("x")],
            body: Box::new(Expr::BinOp {
                op: crate::ast::BinOp::Add,
                left: Box::new(Expr::Ident("x".into())),
                right: Box::new(lit_int(1)),
            }),
            captures: vec![],
        };
        let body = Expr::Block(vec![Stmt::simple(Expr::Let {
            ty: None,
            name: "g".into(),
            value: Box::new(lambda),
        })]);
        let mut prog = program(vec![simple_fn("f", body)]);
        fill_captures(&mut prog);

        let fn_body = if let Item::FnDef(f) = &prog.items[0] {
            &f.body
        } else {
            panic!()
        };
        let g_stmt = if let Expr::Block(stmts) = fn_body {
            &stmts[0].expr
        } else {
            panic!()
        };
        let lambda = if let Expr::Let { value, .. } = g_stmt {
            value.as_ref()
        } else {
            panic!()
        };
        if let Expr::Lambda { captures, .. } = lambda {
            assert!(
                captures.is_empty(),
                "own params should not be captured, got {:?}",
                captures
            );
        } else {
            panic!("expected Lambda");
        }
    }

    #[test]
    fn shadowing_let_produces_w0002() {
        let body = Expr::Block(vec![
            Stmt::simple(Expr::Let {
                ty: None,
                name: "x".into(),
                value: Box::new(lit_int(1)),
            }),
            Stmt::simple(Expr::Let {
                ty: None,
                name: "x".into(),
                value: Box::new(lit_int(2)),
            }),
        ]);
        let prog = program(vec![simple_fn("f", body)]);
        let result = resolve_program(&prog, "test.ax");
        let w0002s = warnings_with_code(&result, "W0002");
        assert!(
            !w0002s.is_empty(),
            "expected W0002 for variable shadowing, got: {:?}",
            result.warnings
        );
    }

    #[test]
    fn underscore_let_does_not_produce_w0002() {
        // `let _ = …` (and `let _unused`, `let _x`) is the conventional
        // ignore pattern. Treating it as a shadow warning floods every
        // demo that fire-and-forgets a result.
        let body = Expr::Block(vec![
            Stmt::simple(Expr::Let {
                ty: None,
                name: "_".into(),
                value: Box::new(lit_int(1)),
            }),
            Stmt::simple(Expr::Let {
                ty: None,
                name: "_".into(),
                value: Box::new(lit_int(2)),
            }),
            Stmt::simple(Expr::Let {
                ty: None,
                name: "_unused".into(),
                value: Box::new(lit_int(3)),
            }),
            Stmt::simple(Expr::Let {
                ty: None,
                name: "_unused".into(),
                value: Box::new(lit_int(4)),
            }),
        ]);
        let prog = program(vec![simple_fn("f", body)]);
        let result = resolve_program(&prog, "test.ax");
        let w0002s = warnings_with_code(&result, "W0002");
        assert!(
            w0002s.is_empty(),
            "underscore-prefixed names must not shadow-warn, got: {:?}",
            result.warnings
        );
    }
}

#[cfg(test)]
mod foreign_builtin_help_tests {
    use super::*;

    /// A row for a name that RESOLVES would be unreachable — and worse, it would
    /// claim a working function "does not exist in Axon".
    #[test]
    fn no_key_is_a_real_builtin() {
        let clashes: Vec<&str> = FOREIGN_BUILTIN_KEYS
            .iter()
            .copied()
            .filter(|k| crate::builtins::is_known_builtin(k))
            .collect();
        assert!(
            clashes.is_empty(),
            "these keys are REAL builtins, so the help would call an existing function \
             nonexistent: {clashes:?}"
        );
    }

    #[test]
    fn every_key_is_answered() {
        for k in FOREIGN_BUILTIN_KEYS {
            assert!(
                foreign_builtin_help(k).is_some(),
                "`{k}` is listed but the match does not answer it"
            );
        }
    }

    /// **Every function the help RECOMMENDS must exist.**
    ///
    /// This is the guard that matters. Advice is followed, so advice naming a
    /// function that isn't there is worse than no advice — the exact mistake
    /// this whole table exists to correct. The recommended names are scraped out
    /// of the help text rather than listed again, so the check cannot drift away
    /// from what is actually said.
    #[test]
    fn every_recommended_function_exists() {
        for k in FOREIGN_BUILTIN_KEYS {
            let help = foreign_builtin_help(k).expect("answered");
            // A recommendation looks like `name(` inside backticks.
            for cap in help.split('`') {
                let Some(open) = cap.find('(') else { continue };
                let cand = &cap[..open];
                if cand.is_empty() || !cand.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                    continue;
                }
                assert!(
                    crate::builtins::is_known_builtin(cand),
                    "help for `{k}` recommends `{cand}(..)`, which is NOT a builtin: {help}"
                );
            }
        }
    }

    /// The four measured misdirections, pinned. Each previously produced a
    /// suggestion naming a real function with the wrong meaning.
    #[test]
    fn the_measured_misdirections_now_point_at_the_right_function() {
        for (wrote, want) in [
            ("str_to_int", "parse_int"),
            ("arr_len", "len(x)"),
            ("create_file", "write_file"),
            ("str_cat", "+"),
        ] {
            let help = foreign_builtin_help(wrote).expect("answered");
            assert!(
                help.contains(want),
                "help for `{wrote}` should name `{want}`, got: {help}"
            );
        }
    }

    /// An invented name from a real family prefix gets the family answer rather
    /// than a guess at which member was meant.
    ///
    /// The example used to be `arr_first`, which now has a specific answer
    /// (`xs[0]`) — not a guess, but the single unambiguous idiom, verified to
    /// run before it was suggested. Repointed rather than relaxed: the property
    /// under test is that a name with NO clear equivalent is not invented one,
    /// so it needs an example that still has none. `arr_shuffle` is a name a
    /// model plausibly writes and Axon genuinely cannot answer.
    #[test]
    fn an_invented_family_name_is_not_guessed_at() {
        let help = foreign_builtin_help("arr_shuffle").expect("prefix fallback");
        assert!(help.contains("fixed set"), "got: {help}");
        // A name with no known family still falls through to spelling.
        assert!(foreign_builtin_help("wibble").is_none());
    }
}
