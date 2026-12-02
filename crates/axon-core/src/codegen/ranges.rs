//! AX-77: which checked `+`/`-`/`*` in a function body provably cannot
//! overflow, from the value ranges of its locals.
//!
//! Each name bound in the body gets the interval hull of every value it can
//! hold: the hull of all `let`/assignment right-hand sides that bind or write
//! it, or `[lo, hi - 1]` for a `for` variable over `lo..hi`. A name the
//! analysis cannot see every write of is unbounded: parameters, pattern
//! bindings, a name borrowed (`&n`, `&mut n`), used as a method receiver or as
//! the root of a place assignment, a `for` variable the body assigns, and a
//! name that also names a module-level constant or function (a read before
//! the local binding sees that one). A body holding a closure, `spawn`,
//! `select`, an effect handler, `comptime`, `own`/`ref` bindings or inline asm
//! yields nothing at all.
//!
//! Intervals are computed in `i128` on the exact integer values: every
//! `+`/`-`/`*` on the way is checked (it faults rather than wrap), `x % k`
//! has `|x % k| < |k|` and the sign of `x`, `x / k` is monotone in `x`,
//! anything else is unbounded. The hulls are a fixpoint, reached by Kleene
//! iteration from the empty interval; a name still growing after
//! [`WIDEN_AFTER`] changes is widened to unbounded, so the iteration
//! terminates. A binding of any type joins the hull of its name: a union only
//! adds values, so every binding's values stay inside it, and the operands of
//! an i64 op are i64 expressions, which only i64 ops and i64 names build. An
//! op whose operand intervals keep the exact result inside i64 cannot
//! overflow; codegen lowers it to a plain `nsw` op instead of an overflow
//! intrinsic, a fault branch and a continuation block.

use std::collections::{HashMap, HashSet};

use crate::ast;

/// Changes of one name's hull before it is widened to unbounded.
const WIDEN_AFTER: u32 = 4;
/// Expression depth past which a sub-expression counts as unbounded, so a
/// deep generated expression cannot exhaust the stack here.
const MAX_DEPTH: u32 = 64;

const MIN: i128 = i64::MIN as i128;
const MAX: i128 = i64::MAX as i128;

/// The values an expression can take: none seen yet, an interval, or any.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Range {
    Empty,
    Iv(i128, i128),
    Top,
}

impl Range {
    fn hull(self, o: Range) -> Range {
        match (self, o) {
            (Range::Empty, x) | (x, Range::Empty) => x,
            (Range::Top, _) | (_, Range::Top) => Range::Top,
            (Range::Iv(a, b), Range::Iv(c, d)) => Range::Iv(a.min(c), b.max(d)),
        }
    }

    /// `Iv(lo, hi)` when it fits i64, else unbounded (the op faulted or the
    /// value is not an i64 at all).
    fn in_i64(lo: i128, hi: i128) -> Range {
        if lo >= MIN && hi <= MAX {
            Range::Iv(lo, hi)
        } else {
            Range::Top
        }
    }
}

/// How a name gets a value.
enum Def<'a> {
    Value(&'a ast::Expr),
    ForVar {
        start: &'a ast::Expr,
        end: &'a ast::Expr,
        inclusive: bool,
    },
}

struct Analysis<'a> {
    slots: HashMap<&'a str, usize>,
    env: Vec<Range>,
    top: Vec<bool>,
    defs: Vec<(usize, Def<'a>)>,
}

/// The `+`/`-`/`*` nodes of `body` whose result provably stays in i64.
/// `params` are the function's parameter names; `is_outer` says whether a
/// name also resolves outside the body (module constant, function).
pub(super) fn no_overflow_ops<'a>(
    params: impl IntoIterator<Item = &'a str>,
    body: &'a ast::Expr,
    is_outer: impl Fn(&str) -> bool,
) -> HashSet<*const ast::Expr> {
    let mut out = HashSet::new();
    let Some(mut a) = Analysis::collect(body) else {
        return out;
    };
    for p in params {
        a.force_top(p);
    }
    let outer: Vec<usize> = a
        .slots
        .iter()
        .filter(|(n, _)| is_outer(n))
        .map(|(_, &s)| s)
        .collect();
    for s in outer {
        a.top[s] = true;
    }
    a.solve();
    ast::walk_expr(body, &mut |e| {
        if let ast::Expr::BinOp {
            op: op @ (ast::BinOp::Add | ast::BinOp::Sub | ast::BinOp::Mul),
            left,
            right,
        } = e
        {
            let l = a.eval(left, 0);
            let r = a.eval(right, 0);
            if let (Range::Iv(..), Range::Iv(..), Range::Iv(..)) = (l, r, arith(op, l, r)) {
                out.insert(e as *const ast::Expr);
            }
        }
    });
    out
}

/// The exact result range of `l op r` for `+`/`-`/`*`.
fn arith(op: &ast::BinOp, l: Range, r: Range) -> Range {
    let (Range::Iv(a, b), Range::Iv(c, d)) = (l, r) else {
        return if l == Range::Empty || r == Range::Empty {
            Range::Empty
        } else {
            Range::Top
        };
    };
    match op {
        ast::BinOp::Add => Range::in_i64(a + c, b + d),
        ast::BinOp::Sub => Range::in_i64(a - d, b - c),
        _ => {
            // |operands| <= 2^63, so the products fit i128.
            let p = [a * c, a * d, b * c, b * d];
            Range::in_i64(*p.iter().min().unwrap(), *p.iter().max().unwrap())
        }
    }
}

impl<'a> Analysis<'a> {
    /// Gather every binding and write of `body`, or `None` when it holds a
    /// construct whose writes the analysis does not see.
    fn collect(body: &'a ast::Expr) -> Option<Self> {
        use ast::Expr as E;
        let mut a = Analysis {
            slots: HashMap::new(),
            env: Vec::new(),
            top: Vec::new(),
            defs: Vec::new(),
        };
        let mut opaque = false;
        let mut assigned: HashSet<&'a str> = HashSet::new();
        let mut for_vars: Vec<&'a str> = Vec::new();
        ast::walk_expr(body, &mut |e| match e {
            E::Lambda { .. }
            | E::Spawn(_)
            | E::Select(_)
            | E::WithHandler { .. }
            | E::Comptime(_)
            | E::Own { .. }
            | E::RefBind { .. }
            | E::InlineAsm { .. } => opaque = true,
            E::Let { name, value, .. } => {
                let s = a.slot(name);
                a.defs.push((s, Def::Value(value)));
            }
            E::Assign { name, value } => {
                let s = a.slot(name);
                a.defs.push((s, Def::Value(value)));
                assigned.insert(name);
            }
            E::For {
                var,
                start,
                end,
                inclusive,
                ..
            } => {
                let s = a.slot(var);
                a.defs.push((
                    s,
                    Def::ForVar {
                        start,
                        end,
                        inclusive: *inclusive,
                    },
                ));
                for_vars.push(var);
            }
            E::Match { arms, .. } => {
                for arm in arms {
                    a.pattern_top(&arm.pattern);
                }
            }
            E::WhileLet { pattern, .. } => a.pattern_top(pattern),
            E::UnaryOp {
                op: ast::UnaryOp::Ref | ast::UnaryOp::RefMut,
                operand,
            } => a.idents_top(operand),
            E::MethodCall { receiver, .. } => a.idents_top(receiver),
            E::AssignTo { place, .. } => a.idents_top(place),
            _ => {}
        });
        if opaque {
            return None;
        }
        // A `for` variable the body writes also takes those values and
        // their increments; the analysis does not follow that.
        for v in for_vars {
            if assigned.contains(v) {
                a.force_top(v);
            }
        }
        Some(a)
    }

    fn slot(&mut self, name: &'a str) -> usize {
        let next = self.env.len();
        let s = *self.slots.entry(name).or_insert(next);
        if s == next {
            self.env.push(Range::Empty);
            self.top.push(false);
        }
        s
    }

    fn force_top(&mut self, name: &'a str) {
        let s = self.slot(name);
        self.top[s] = true;
    }

    /// Every name a pattern binds (and every struct field name, in case a
    /// shorthand field binds it) is unbounded.
    fn pattern_top(&mut self, p: &'a ast::Pattern) {
        match p {
            ast::Pattern::Ident(n) => self.force_top(n),
            ast::Pattern::Some(p) | ast::Pattern::Ok(p) | ast::Pattern::Err(p) => {
                self.pattern_top(p)
            }
            ast::Pattern::Struct { fields, .. } => {
                for (f, p) in fields {
                    self.force_top(f);
                    self.pattern_top(p);
                }
            }
            ast::Pattern::Tuple(ps) => {
                for p in ps {
                    self.pattern_top(p);
                }
            }
            ast::Pattern::Wildcard | ast::Pattern::Literal(_) | ast::Pattern::None => {}
        }
    }

    /// Every name read inside `e` is unbounded.
    fn idents_top(&mut self, e: &'a ast::Expr) {
        let mut names = Vec::new();
        ast::walk_expr(e, &mut |x| {
            if let ast::Expr::Ident(n) = x {
                names.push(n.as_str());
            }
        });
        for n in names {
            self.force_top(n);
        }
    }

    /// Kleene iteration to the hulls' fixpoint, widening a name that keeps
    /// growing.
    fn solve(&mut self) {
        for (s, t) in self.top.iter().enumerate() {
            if *t {
                self.env[s] = Range::Top;
            }
        }
        let mut changes = vec![0u32; self.env.len()];
        loop {
            let mut changed = false;
            for i in 0..self.defs.len() {
                let s = self.defs[i].0;
                if self.env[s] == Range::Top {
                    continue;
                }
                let v = match self.defs[i].1 {
                    Def::Value(e) => self.eval(e, 0),
                    Def::ForVar {
                        start,
                        end,
                        inclusive,
                    } => self.for_var(start, end, inclusive),
                };
                let new = self.env[s].hull(v);
                if new != self.env[s] {
                    changes[s] += 1;
                    self.env[s] = if changes[s] > WIDEN_AFTER {
                        Range::Top
                    } else {
                        new
                    };
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// The values a `for` variable takes in the body: `start` up to the last
    /// value below (or, inclusive, at) `end`. An inclusive loop ending at
    /// `i64::MAX` wraps its counter, so it is unbounded.
    fn for_var(&self, start: &ast::Expr, end: &ast::Expr, inclusive: bool) -> Range {
        match (self.eval(start, 0), self.eval(end, 0)) {
            (Range::Empty, _) | (_, Range::Empty) => Range::Empty,
            (Range::Iv(lo, _), Range::Iv(_, hi)) => {
                let last = if inclusive {
                    if hi >= MAX {
                        return Range::Top;
                    }
                    hi
                } else {
                    hi - 1
                };
                Range::Iv(lo, last.max(lo))
            }
            _ => Range::Top,
        }
    }

    fn eval(&self, e: &ast::Expr, depth: u32) -> Range {
        use ast::Expr as E;
        if depth > MAX_DEPTH {
            return Range::Top;
        }
        let d = depth + 1;
        match e {
            E::Literal(ast::Literal::Int(k)) => Range::Iv(*k as i128, *k as i128),
            E::Ident(n) => match self.slots.get(n.as_str()) {
                Some(&s) => self.env[s],
                None => Range::Top,
            },
            E::BinOp { op, left, right } => match op {
                ast::BinOp::Add | ast::BinOp::Sub | ast::BinOp::Mul => {
                    arith(op, self.eval(left, d), self.eval(right, d))
                }
                ast::BinOp::Rem => rem(self.eval(left, d), self.eval(right, d)),
                ast::BinOp::Div => div(self.eval(left, d), self.eval(right, d)),
                _ => Range::Top,
            },
            E::UnaryOp {
                op: ast::UnaryOp::Neg,
                operand,
            } => match self.eval(operand, d) {
                // `-i64::MIN` wraps.
                Range::Iv(lo, hi) if lo > MIN => Range::Iv(-hi, -lo),
                Range::Empty => Range::Empty,
                _ => Range::Top,
            },
            E::Block(stmts) => match stmts.last() {
                Some(s) => self.eval(&s.expr, d),
                None => Range::Top,
            },
            E::If {
                then,
                else_: Some(else_),
                ..
            } => self.eval(then, d).hull(self.eval(else_, d)),
            _ => Range::Top,
        }
    }
}

/// `x % y`: `|x % y| < |y|` and `|x % y| <= |x|`, with the sign of `x`
/// (the fault on `y == 0` never yields a value).
fn rem(x: Range, y: Range) -> Range {
    if x == Range::Empty || y == Range::Empty {
        return Range::Empty;
    }
    let mag = |r: Range| match r {
        Range::Iv(lo, hi) => Some(lo.abs().max(hi.abs())),
        _ => None,
    };
    let m = match (mag(x), mag(y).map(|m| m - 1)) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return Range::Top,
    };
    match x {
        Range::Iv(lo, _) if lo >= 0 => Range::Iv(0, m),
        Range::Iv(_, hi) if hi <= 0 => Range::Iv(-m, 0),
        _ => Range::Iv(-m, m),
    }
}

/// `x / k` for a constant `k`: truncating division is monotone in `x`
/// (increasing for `k > 0`, decreasing for `k < 0`).
fn div(x: Range, y: Range) -> Range {
    match (x, y) {
        (Range::Empty, _) | (_, Range::Empty) => Range::Empty,
        (Range::Iv(lo, hi), Range::Iv(k, k2)) if k == k2 && k != 0 => {
            let (a, b) = (lo / k, hi / k);
            Range::in_i64(a.min(b), a.max(b))
        }
        _ => Range::Top,
    }
}

// ── AX-212: in-bounds proof for `arr[i]` in `for i in 0..arr.len()` ──────────

/// Methods that only read their receiver: calling one never resizes it.
const READ_ONLY_METHODS: &[&str] = &["len", "is_empty", "sum", "contains", "first", "last"];

fn strip_ref(mut e: &ast::Expr) -> &ast::Expr {
    while let ast::Expr::UnaryOp {
        op: ast::UnaryOp::Ref,
        operand,
    } = e
    {
        e = operand;
    }
    e
}

/// `arr.len()` / `len(arr)` (through `&`): the array's name.
fn len_of(e: &ast::Expr) -> Option<&str> {
    match e {
        ast::Expr::MethodCall {
            receiver,
            method,
            args,
        } if method == "len" && args.is_empty() => match strip_ref(receiver) {
            ast::Expr::Ident(a) => Some(a),
            _ => None,
        },
        ast::Expr::Call { callee, args, .. } if args.len() == 1 => match (&**callee, strip_ref(&args[0])) {
            (ast::Expr::Ident(f), ast::Expr::Ident(a)) if f == "len" => Some(a),
            _ => None,
        },
        _ => None,
    }
}

fn pattern_names<'a>(p: &'a ast::Pattern, out: &mut Vec<&'a str>) {
    match p {
        ast::Pattern::Ident(n) => out.push(n),
        ast::Pattern::Some(p) | ast::Pattern::Ok(p) | ast::Pattern::Err(p) => {
            pattern_names(p, out)
        }
        ast::Pattern::Struct { fields, .. } => {
            for (f, p) in fields {
                out.push(f);
                pattern_names(p, out);
            }
        }
        ast::Pattern::Tuple(ps) => ps.iter().for_each(|p| pattern_names(p, out)),
        ast::Pattern::Wildcard | ast::Pattern::Literal(_) | ast::Pattern::None => {}
    }
}

/// Every name `e` (a subtree) binds: `let`/`own`/`ref`, `for` variables and
/// pattern binders.
fn binders_in<'a>(e: &'a ast::Expr, out: &mut Vec<&'a str>) {
    use ast::Expr as E;
    ast::walk_expr(e, &mut |x| match x {
        E::Let { name, .. } | E::Own { name, .. } | E::RefBind { name, .. } => out.push(name),
        E::For { var, .. } => out.push(var),
        E::WhileLet { pattern, .. } => pattern_names(pattern, out),
        E::Match { arms, .. } => arms.iter().for_each(|a| pattern_names(&a.pattern, out)),
        _ => {}
    });
}

/// The `Expr::Index { receiver, index }` nodes (by address) of `body` that are
/// provably in bounds: `arr[i]` inside `for i in 0..arr.len()` (or
/// `0..n` with `let n = arr.len()`), where `i` is the loop's unmodified
/// induction variable, and neither `i`, `n` nor `arr` is rebound, assigned,
/// resized (`&mut arr`, a non-read-only method, passed to a call) or shadowed.
/// `i` counts from a non-negative literal below the length, so `0 <= i < len`.
///
/// A name must be bound exactly once in `body`, so a parameter array is only
/// accepted through [`bounds_safe_indices_with_params`], which counts it.
#[allow(dead_code)]
pub(super) fn bounds_safe_indices<'a>(body: &'a ast::Expr) -> HashSet<*const ast::Expr> {
    bounds_safe_indices_with_params(std::iter::empty(), body)
}

/// [`bounds_safe_indices`] for a function whose parameters are `params`.
pub(super) fn bounds_safe_indices_with_params<'a>(
    params: impl IntoIterator<Item = &'a str>,
    body: &'a ast::Expr,
) -> HashSet<*const ast::Expr> {
    use ast::Expr as E;
    let mut out = HashSet::new();
    let mut bind_count: HashMap<&str, u32> = HashMap::new();
    for p in params {
        *bind_count.entry(p).or_default() += 1;
    }
    let mut names = Vec::new();
    binders_in(body, &mut names);
    for n in names {
        *bind_count.entry(n).or_default() += 1;
    }
    // Names whose value or length may change behind the analysis' back.
    let mut mutated: HashSet<&str> = HashSet::new();
    let mut opaque = false;
    // `let n = arr.len()`: n -> arr, and the preorder position of the let.
    let mut len_lets: HashMap<&str, &str> = HashMap::new();
    let mut fors: Vec<(&'a E, &'a str, &'a E, &'a [ast::Stmt])> = Vec::new();
    ast::walk_expr(body, &mut |e| match e {
        E::Lambda { .. }
        | E::Spawn(_)
        | E::Select(_)
        | E::WithHandler { .. }
        | E::Comptime(_)
        | E::Own { .. }
        | E::RefBind { .. }
        | E::InlineAsm { .. } => opaque = true,
        E::Let { name, value, .. } => {
            if let Some(a) = len_of(value) {
                len_lets.insert(name, a);
            }
        }
        E::Assign { name, .. } => {
            mutated.insert(name);
        }
        E::UnaryOp {
            op: ast::UnaryOp::RefMut,
            operand,
        } => {
            ast::walk_expr(operand, &mut |x| {
                if let E::Ident(n) = x {
                    mutated.insert(n);
                }
            });
        }
        E::MethodCall {
            receiver, method, ..
        } if !READ_ONLY_METHODS.contains(&method.as_str()) => {
            ast::walk_expr(receiver, &mut |x| {
                if let E::Ident(n) = x {
                    mutated.insert(n);
                }
            });
        }
        E::Call { callee, args, .. } => {
            let is_len = matches!(&**callee, E::Ident(f) if f == "len");
            if !is_len {
                for a in args {
                    if let E::Ident(n) = strip_ref(a) {
                        mutated.insert(n);
                    }
                }
            }
        }
        E::For {
            var,
            start,
            end,
            inclusive: false,
            body,
        } if matches!(&**start, E::Literal(ast::Literal::Int(k)) if *k >= 0) => {
            fors.push((e, var, end, body));
        }
        _ => {}
    });
    if opaque {
        return out;
    }
    let once = |n: &str| bind_count.get(n).copied() == Some(1);
    for (_, var, end, loop_body) in fors {
        // The array the loop's bound is the length of.
        let arr = match end {
            E::Ident(n) if once(n) && !mutated.contains(n.as_str()) => match len_lets.get(n.as_str()) {
                Some(a) => *a,
                None => continue,
            },
            other => match len_of(other) {
                Some(a) => a,
                None => continue,
            },
        };
        if !once(arr) || mutated.contains(arr) || mutated.contains(var) {
            continue;
        }
        // No inner binder of the loop may shadow `i`, `arr` or the length.
        let mut inner = Vec::new();
        for s in loop_body {
            binders_in(&s.expr, &mut inner);
        }
        let len_name = match end {
            E::Ident(n) => Some(n.as_str()),
            _ => None,
        };
        if inner
            .iter()
            .any(|n| *n == var || *n == arr || Some(*n) == len_name)
        {
            continue;
        }
        for s in loop_body {
            ast::walk_expr(&s.expr, &mut |x| {
                if let E::Index { receiver, index } = x {
                    if matches!((&**receiver, &**index), (E::Ident(a), E::Ident(i)) if a == arr && i == var) {
                        out.insert(x as *const ast::Expr);
                    }
                }
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(src: &str) -> ast::Program {
        let tokens = crate::lexer::Lexer::tokenize(src)
            .expect("lexes")
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        crate::parser::Parser::new(tokens)
            .parse_program()
            .expect("parses")
    }

    /// The glyphs of the proven-safe ops of `fn f`, in walk order.
    fn proven(src: &str) -> Vec<String> {
        let prog = body(src);
        let f = prog
            .items
            .iter()
            .find_map(|i| match i {
                ast::Item::FnDef(f) if f.name == "f" => Some(f),
                _ => None,
            })
            .expect("fn f");
        let set = no_overflow_ops(f.params.iter().map(|p| p.name.as_str()), &f.body, |_| false);
        let mut out = Vec::new();
        ast::walk_expr(&f.body, &mut |e| {
            if let ast::Expr::BinOp { op, .. } = e {
                if set.contains(&(e as *const ast::Expr)) {
                    out.push(format!("{op:?}"));
                }
            }
        });
        out
    }

    #[test]
    fn remainder_bounds_the_next_ops() {
        // `a` is in (-1000003, 1000003); `a * 7 + 1` cannot overflow, the
        // ops on the unbounded parameter can.
        let src = "fn f(x: i64) -> i64 {\n    let a = (x * 3 + 1) % 1000003\n    a * 7 + 1\n}\n";
        assert_eq!(proven(src), vec!["Add", "Mul"]);
    }

    #[test]
    fn loop_variable_and_reassigned_locals_stay_bounded() {
        let src = "fn f(x: i64) -> i64 {\n    let c = x % 1000\n    for i in 0..7 {\n        c = (c * c + i) % 1000\n    }\n    c\n}\n";
        assert_eq!(proven(src), vec!["Add", "Mul"]);
    }

    #[test]
    fn a_growing_local_is_widened() {
        // `s` doubles every trip: no finite hull, so `s * 2` stays checked.
        let src = "fn f(n: i64) -> i64 {\n    let s = 1\n    for i in 0..n {\n        s = s * 2\n    }\n    s\n}\n";
        assert_eq!(proven(src), Vec::<String>::new());
    }

    #[test]
    fn borrowed_params_and_pattern_bindings_are_unbounded() {
        let src = "fn f(x: i64) -> i64 {\n    let a = 5\n    let r = match Some(x) {\n        Some(a) => a * 2,\n        None => 0,\n    }\n    r + a\n}\n";
        assert_eq!(proven(src), Vec::<String>::new());
    }

    #[test]
    fn a_closure_disables_the_analysis() {
        let src = "fn f(x: i64) -> i64 {\n    let a = 5\n    let g = || a + 1\n    a * 2\n}\n";
        assert_eq!(proven(src), Vec::<String>::new());
    }

    #[test]
    fn huge_products_stay_checked() {
        let src = "fn f(x: i64) -> i64 {\n    let a = x % 4000000000\n    a * a * 2\n}\n";
        // `a * a` < 1.6e19 does not fit i64 either.
        assert_eq!(proven(src), Vec::<String>::new());
    }
    /// How many `arr[..]` index nodes of `fn f` are proven, of how many.
    fn safe_indices(src: &str) -> (usize, usize) {
        let prog = body(src);
        let f = prog
            .items
            .iter()
            .find_map(|i| match i {
                ast::Item::FnDef(f) if f.name == "f" => Some(f),
                _ => None,
            })
            .expect("fn f");
        let set = bounds_safe_indices_with_params(f.params.iter().map(|p| p.name.as_str()), &f.body);
        let (mut hit, mut total) = (0, 0);
        ast::walk_expr(&f.body, &mut |e| {
            if let ast::Expr::Index { .. } = e {
                total += 1;
                if set.contains(&(e as *const ast::Expr)) {
                    hit += 1;
                }
            }
        });
        (hit, total)
    }

    #[test]
    fn index_by_loop_var_over_len_is_safe() {
        let src = "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    for i in 0..a.len() {\n        s = s + a[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (1, 1));
        let src = "fn f() -> i64 {\n    let a = [1, 2, 3]\n    let s = 0\n    for i in 0..len(a) {\n        s = s + a[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (1, 1));
    }

    #[test]
    fn index_through_a_len_variable_is_safe() {
        let src = "fn f(a: &[i64]) -> i64 {\n    let n = a.len()\n    let s = 0\n    for i in 0..n {\n        s = s + a[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (1, 1));
    }

    #[test]
    fn offsets_other_arrays_and_wrong_bounds_stay_checked() {
        // a[i + 1], b[i] (b is not the bounded array), inclusive and 1-based.
        let src = "fn f(a: &[i64], b: &[i64]) -> i64 {\n    let s = 0\n    for i in 0..a.len() {\n        s = s + a[i + 1] + b[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (0, 2));
        let src = "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    for i in 0..=a.len() {\n        s = s + a[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (0, 1));
        let src = "fn f(a: &[i64], k: i64) -> i64 {\n    let s = 0\n    for i in k..a.len() {\n        s = s + a[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (0, 1));
    }

    #[test]
    fn resizing_reassigning_or_shadowing_defeats_the_proof() {
        let cases = [
            // array resized in the loop
            "fn f(a: &mut [i64]) -> i64 {\n    let s = 0\n    for i in 0..a.len() {\n        a.push(1)\n        s = s + a[i]\n    }\n    s\n}\n",
            // array reassigned
            "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    for i in 0..a.len() {\n        a = [1]\n        s = s + a[i]\n    }\n    s\n}\n",
            // induction variable assigned
            "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    for i in 0..a.len() {\n        i = i + 5\n        s = s + a[i]\n    }\n    s\n}\n",
            // array shadowed inside the loop
            "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    for i in 0..a.len() {\n        let a = [1]\n        s = s + a[i]\n    }\n    s\n}\n",
            // length variable reassigned
            "fn f(a: &[i64]) -> i64 {\n    let n = a.len()\n    let s = 0\n    n = n + 1\n    for i in 0..n {\n        s = s + a[i]\n    }\n    s\n}\n",
            // array escapes to a callee that may resize it
            "fn f(a: &mut [i64]) -> i64 {\n    let s = 0\n    for i in 0..a.len() {\n        g(a)\n        s = s + a[i]\n    }\n    s\n}\n",
            // length variable of another array
            "fn f(a: &[i64], b: &[i64]) -> i64 {\n    let n = b.len()\n    let s = 0\n    for i in 0..n {\n        s = s + a[i]\n    }\n    s\n}\n",
        ];
        for src in cases {
            assert_eq!(safe_indices(src).0, 0, "{src}");
        }
    }

    #[test]
    fn a_closure_disables_the_index_proof() {
        let src = "fn f(a: &[i64]) -> i64 {\n    let g = || 1\n    let s = 0\n    for i in 0..a.len() {\n        s = s + a[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (0, 1));
    }
}
