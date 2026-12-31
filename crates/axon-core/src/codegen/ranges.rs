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
            E::AssignTo { place, .. } => a.place_root_top(place),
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

    /// Mark only the root container of a place assignment (`a[i * n + j] = v`, `s.f = v`)
    /// as unbounded — the index expression is only READ and never mutated by the store.
    fn place_root_top(&mut self, mut place: &'a ast::Expr) {
        loop {
            match place {
                ast::Expr::Index { receiver, .. } | ast::Expr::FieldAccess { receiver, .. } => {
                    place = receiver;
                }
                ast::Expr::Ident(n) => {
                    self.force_top(n);
                    return;
                }
                other => {
                    self.idents_top(other);
                    return;
                }
            }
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LenKey<'a> {
    ArrayLen(&'a str),
    Var(&'a str),
    VarPlusConst(&'a str, i64),
    Const(i64),
}

/// True iff `value` is `var + 1` (either side). Restricting the step to `+ 1`
/// ensures that whenever `var < len <= i64::MAX`, `var + 1` cannot overflow `i64`.
fn is_unit_step_assign(var: &str, value: &ast::Expr) -> bool {
    if let ast::Expr::BinOp {
        op: ast::BinOp::Add,
        left,
        right,
    } = value
    {
        matches!(
            (&**left, &**right),
            (ast::Expr::Ident(a), ast::Expr::Literal(ast::Literal::Int(1)))
            | (ast::Expr::Literal(ast::Literal::Int(1)), ast::Expr::Ident(a))
                if a == var
        )
    } else {
        false
    }
}

fn parse_len_key<'a>(
    e: &'a ast::Expr,
    once: &impl Fn(&str) -> bool,
    mutated: &HashSet<&str>,
) -> Option<LenKey<'a>> {
    use ast::Expr as E;
    if let Some(a) = len_of(e) {
        return Some(LenKey::ArrayLen(a));
    }
    match e {
        E::Ident(n) if once(n) && !mutated.contains(n.as_str()) => Some(LenKey::Var(n)),
        E::Literal(ast::Literal::Int(k)) if *k >= 0 => Some(LenKey::Const(*k)),
        E::BinOp {
            op: ast::BinOp::Add,
            left,
            right,
        } => match (&**left, &**right) {
            (E::Ident(n), E::Literal(ast::Literal::Int(k)))
            | (E::Literal(ast::Literal::Int(k)), E::Ident(n))
                if *k >= 0 && once(n) && !mutated.contains(n.as_str()) =>
            {
                Some(LenKey::VarPlusConst(n, *k))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Match `n * n` where `n` is a single-bound, unmutated identifier.
fn match_square_var<'a>(
    e: &'a ast::Expr,
    once: &impl Fn(&str) -> bool,
    mutated: &HashSet<&str>,
) -> Option<&'a str> {
    if let ast::Expr::BinOp {
        op: ast::BinOp::Mul,
        left,
        right,
    } = e
    {
        if let (ast::Expr::Ident(a), ast::Expr::Ident(b)) = (&**left, &**right) {
            if a == b && once(a) && !mutated.contains(a.as_str()) {
                return Some(a);
            }
        }
    }
    None
}

/// Match `a * b` where both are identifiers, returning `(a, b)`.
fn match_mul_idents<'a>(e: &'a ast::Expr) -> Option<(&'a str, &'a str)> {
    if let ast::Expr::BinOp {
        op: ast::BinOp::Mul,
        left,
        right,
    } = e
    {
        if let (ast::Expr::Ident(a), ast::Expr::Ident(b)) = (&**left, &**right) {
            return Some((a, b));
        }
    }
    None
}

/// Match `arr_repeat(_, len_expr)` or `arr_range(0, len_expr)` returning `len_expr`.
fn arr_ctor_len_expr(e: &ast::Expr) -> Option<&ast::Expr> {
    if let ast::Expr::Call { callee, args, .. } = e {
        if let ast::Expr::Ident(f) = &**callee {
            if f == "arr_repeat" && args.len() == 2 {
                return Some(&args[1]);
            }
            if f == "arr_range"
                && args.len() == 2
                && matches!(args[0], ast::Expr::Literal(ast::Literal::Int(0)))
            {
                return Some(&args[1]);
            }
        }
    }
    None
}

struct BoundsCtx<'a, 'b> {
    once: &'b dyn Fn(&str) -> bool,
    mutated: &'b HashSet<&'a str>,
    arr_lens: &'b HashMap<&'a str, Vec<LenKey<'a>>>,
    arr_sq_len: &'b HashMap<&'a str, &'a str>,
    active_bounds: Vec<(&'a str, LenKey<'a>)>,
    /// Names initialised to a non-negative literal that are never mutated outside
    /// a terminal positive step; usable as a monotonic `while var < len` counter.
    nonneg_monotonic: &'b HashSet<&'a str>,
    /// Active single-bound `let row = i * n` bindings inside an enclosing `for i in 0..n`.
    row_muls: Vec<(&'a str, &'a str, &'a str)>,
    out: HashSet<*const ast::Expr>,
}

impl<'a, 'b> BoundsCtx<'a, 'b> {
    fn var_has_bound(&self, var: &str, key: LenKey<'a>) -> bool {
        self.active_bounds
            .iter()
            .rev()
            .find(|(v, _)| *v == var)
            .is_some_and(|(_, k)| *k == key)
    }

    fn var_is_nonneg_bounded(&self, var: &str) -> bool {
        self.active_bounds.iter().any(|(v, _)| *v == var)
    }

    fn arr_matches_bound(&self, arr: &str, key: LenKey<'a>) -> bool {
        if key == LenKey::ArrayLen(arr) {
            return true;
        }
        if let LenKey::Var(n) = key {
            if let Some(keys) = self.arr_lens.get(arr) {
                if keys.iter().any(|k| matches!(k, LenKey::VarPlusConst(n2, c) if *n2 == n && *c >= 0)) {
                    return true;
                }
            }
        }
        self.arr_lens
            .get(arr)
            .is_some_and(|keys| keys.contains(&key))
    }

    fn check_index(&mut self, idx_node: &'a ast::Expr, receiver: &'a ast::Expr, index: &'a ast::Expr) {
        use ast::Expr as E;
        let E::Ident(arr) = receiver else {
            return;
        };
        if !(self.once)(arr) || self.mutated.contains(arr.as_str()) {
            return;
        }
        // 1D proof: `arr[v]` where active `for v in start..end` has `0 <= start <= v < end == arr.len()`.
        if let E::Ident(v) = index {
            if let Some((_, bound_key)) = self.active_bounds.iter().rev().find(|(bv, _)| *bv == v.as_str()) {
                if self.arr_matches_bound(arr, *bound_key) {
                    self.out.insert(idx_node as *const ast::Expr);
                    return;
                }
            }
        }
        // 1D stencil proof: `arr[v + off]` / `arr[off + v]` with `0 <= v < n` and `arr.len() == n + c`, `0 <= off <= c`.
        if let E::BinOp { op: ast::BinOp::Add, left, right } = index {
            let pair: Option<(&String, &i64)> = match (&**left, &**right) {
                (E::Ident(v), E::Literal(ast::Literal::Int(off))) => Some((v, off)),
                (E::Literal(ast::Literal::Int(off)), E::Ident(v)) => Some((v, off)),
                _ => None,
            };
            if let Some((v, off)) = pair {
            if *off >= 0 {
                if let Some((_, bound_key)) = self.active_bounds.iter().rev().find(|(bv, _)| *bv == v.as_str()) {
                    if let LenKey::Var(n) = bound_key {
                        if let Some(keys) = self.arr_lens.get(arr.as_str()) {
                            if keys.iter().any(|k| matches!(k, LenKey::VarPlusConst(n2, c) if *n2 == *n && *off <= *c)) {
                                self.out.insert(idx_node as *const ast::Expr);
                                return;
                            }
                        }
                    }
                }
            }
            }
        }
        // 2D flattened proof: `arr[i * n + j]` or `arr[row + j]` (with `let row = i * n`)
        // where `arr.len() == n * n` and both `0 <= i < n` and `0 <= j < n`.
        if let Some(&n) = self.arr_sq_len.get(arr.as_str()) {
            if let E::BinOp {
                op: ast::BinOp::Add,
                left,
                right,
            } = index
            {
                let check_pair = |mul_or_row: &E, col_e: &E| -> bool {
                    let E::Ident(j) = col_e else {
                        return false;
                    };
                    if !self.var_has_bound(j, LenKey::Var(n)) {
                        return false;
                    }
                    if let Some((a, b)) = match_mul_idents(mul_or_row) {
                        let i_var = if b == n {
                            Some(a)
                        } else if a == n {
                            Some(b)
                        } else {
                            None
                        };
                        if let Some(iv) = i_var {
                            return self.var_has_bound(iv, LenKey::Var(n));
                        }
                    }
                    if let E::Ident(row) = mul_or_row {
                        return self
                            .row_muls
                            .iter()
                            .rev()
                            .any(|(r, iv, rn)| *r == row.as_str() && *rn == n && self.var_has_bound(iv, LenKey::Var(n)));
                    }
                    false
                };
                if check_pair(left, right) || check_pair(right, left) {
                    self.out.insert(idx_node as *const ast::Expr);
                }
            }
        }
    }

    fn visit_stmts(&mut self, stmts: &'a [ast::Stmt]) {
        let saved_rows = self.row_muls.len();
        for s in stmts {
            self.visit_expr(&s.expr);
            if let ast::Expr::Let { name, value, .. } = &s.expr {
                if (self.once)(name) && !self.mutated.contains(name.as_str()) {
                    if let Some((a, b)) = match_mul_idents(value) {
                        if self.var_has_bound(a, LenKey::Var(b)) {
                            self.row_muls.push((name, a, b));
                        } else if self.var_has_bound(b, LenKey::Var(a)) {
                            self.row_muls.push((name, b, a));
                        }
                    }
                }
            }
        }
        self.row_muls.truncate(saved_rows);
    }

    fn visit_expr(&mut self, e: &'a ast::Expr) {
        use ast::Expr as E;
        match e {
            E::Index { receiver, index } => {
                self.check_index(e, receiver, index);
                self.visit_expr(receiver);
                self.visit_expr(index);
            }
            E::For {
                var,
                start,
                end,
                inclusive: false,
                body,
            } => {
                self.visit_expr(start);
                self.visit_expr(end);
                // Soundness: start must be provably >= 0 and overflow-free.
                let start_ok = match &**start {
                    E::Literal(ast::Literal::Int(k)) => *k >= 0,
                    E::Ident(prev) => self.var_is_nonneg_bounded(prev),
                    E::BinOp {
                        op: ast::BinOp::Add,
                        left,
                        right,
                    } => match (&**left, &**right) {
                        (E::Ident(prev), E::Literal(ast::Literal::Int(1)))
                        | (E::Literal(ast::Literal::Int(1)), E::Ident(prev)) => {
                            // `prev` is bounded `< end <= i64::MAX`, so `prev + 1` cannot overflow.
                            self.var_is_nonneg_bounded(prev)
                        }
                        _ => false,
                    },
                    _ => false,
                };
                let end_key = parse_len_key(end, &self.once, self.mutated);
                let mut pushed = false;
                if start_ok && !self.mutated.contains(var.as_str()) {
                    if let Some(key) = end_key {
                        let mut inner = Vec::new();
                        for s in body {
                            binders_in(&s.expr, &mut inner);
                        }
                        let end_var = match key {
                            LenKey::ArrayLen(a) | LenKey::Var(a) | LenKey::VarPlusConst(a, _) => Some(a),
                            LenKey::Const(_) => None,
                        };
                        let shadows = inner.iter().any(|n| *n == var.as_str() || Some(*n) == end_var);
                        if !shadows {
                            self.active_bounds.push((var, key));
                            pushed = true;
                        }
                    }
                }
                self.visit_stmts(body);
                if pushed {
                    self.active_bounds.pop();
                }
            }
            E::Block(stmts) => self.visit_stmts(stmts),
            E::If { cond, then, else_ } => {
                self.visit_expr(cond);
                self.visit_expr(then);
                if let Some(eb) = else_ {
                    self.visit_expr(eb);
                }
            }
            E::While { cond, body } => {
                // Monotonic `while var < len` with a terminal positive `var = var + c` step:
                // treat `var` as bounded `[0, len)` so `arr[var]` is proven safe.
                let mut elide = false;
                if let E::BinOp {
                    op: ast::BinOp::Lt,
                    left,
                    right,
                } = &**cond
                {
                    if let E::Ident(var) = &**left {
                        if self.nonneg_monotonic.contains(var.as_str()) {
                            if let Some(key) =
                                parse_len_key(right, &self.once, self.mutated)
                            {
                                if body.len() >= 2 {
                                    let last = &body[body.len() - 1].expr;
                                    let ok_last = matches!(last, E::Assign { name, value } if name == var && is_unit_step_assign(var, value));
                                    let no_earlier = !body[..body.len() - 1]
                                        .iter()
                                        .any(|s| {
                                            let mut hit = false;
                                            ast::walk_expr(&s.expr, &mut |e| {
                                                if let E::Assign { name, .. } = e {
                                                    if name == var {
                                                        hit = true;
                                                    }
                                                }
                                            });
                                            hit
                                        });
                                    let mut inner = Vec::new();
                                    for s in body {
                                        binders_in(&s.expr, &mut inner);
                                    }
                                    let end_var = match key {
                                        LenKey::ArrayLen(a) | LenKey::Var(a) | LenKey::VarPlusConst(a, _) => Some(a),
                                        LenKey::Const(_) => None,
                                    };
                                    let shadows =
                                        inner.iter().any(|n| *n == var.as_str() || Some(*n) == end_var);
                                    if ok_last && no_earlier && !shadows {
                                        self.visit_expr(cond);
                                        self.active_bounds.push((var, key));
                                        self.visit_stmts(&body[..body.len() - 1]);
                                        self.active_bounds.pop();
                                        self.visit_expr(last);
                                        elide = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if !elide {
                    self.visit_expr(cond);
                    self.visit_stmts(body);
                }
            }
            E::WhileLet { expr, body, .. } => {
                self.visit_expr(expr);
                self.visit_stmts(body);
            }
            E::Match { subject, arms } => {
                self.visit_expr(subject);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        self.visit_expr(g);
                    }
                    self.visit_expr(&arm.body);
                }
            }
            E::Let { value, .. } | E::Assign { value, .. } => self.visit_expr(value),
            E::AssignTo { place, value } => {
                self.visit_expr(place);
                self.visit_expr(value);
            }
            E::BinOp { left, right, .. } => {
                self.visit_expr(left);
                self.visit_expr(right);
            }
            E::UnaryOp { operand, .. } => self.visit_expr(operand),
            E::Call { callee, args, .. } => {
                self.visit_expr(callee);
                for a in args {
                    self.visit_expr(a);
                }
            }
            E::MethodCall { receiver, args, .. } => {
                self.visit_expr(receiver);
                for a in args {
                    self.visit_expr(a);
                }
            }
            E::FieldAccess { receiver, .. } => self.visit_expr(receiver),
            E::Return(Some(v)) | E::Ok(v) | E::Err(v) | E::Some(v) => self.visit_expr(v),
            E::Array(xs) | E::Tuple(xs) => {
                for x in xs {
                    self.visit_expr(x);
                }
            }
            E::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.visit_expr(v);
                }
            }
            E::FmtStr { parts } => {
                for p in parts {
                    if let ast::FmtPart::Expr(inner) = p {
                        self.visit_expr(inner);
                    }
                }
            }
            E::For {
                start, end, body, ..
            } => {
                self.visit_expr(start);
                self.visit_expr(end);
                self.visit_stmts(body);
            }
            _ => {}
        }
    }
}

/// [`bounds_safe_indices`] for a function whose parameters are `params`.
pub(super) fn bounds_safe_indices_with_params<'a>(
    params: impl IntoIterator<Item = &'a str>,
    body: &'a ast::Expr,
) -> HashSet<*const ast::Expr> {
    use ast::Expr as E;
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
    let mut non_inc_mutated: HashSet<&str> = HashSet::new();
    let mut assign_count: HashMap<&str, u32> = HashMap::new();
    let mut nonneg_inits: HashSet<&str> = HashSet::new();
    let mut opaque = false;
    let mut raw_len_lets: Vec<(&'a str, &'a str)> = Vec::new();
    let mut raw_ctor_lets: Vec<(&'a str, &'a E)> = Vec::new();
    let mut raw_sq_lets: Vec<(&'a str, &'a E)> = Vec::new();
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
                raw_len_lets.push((name, a));
            }
            if let Some(len_e) = arr_ctor_len_expr(value) {
                raw_ctor_lets.push((name, len_e));
            }
            if matches!(
                &**value,
                E::BinOp {
                    op: ast::BinOp::Mul,
                    ..
                }
            ) {
                raw_sq_lets.push((name, value));
            }
            if let E::Literal(ast::Literal::Int(k)) = &**value {
                if *k >= 0 && *k < i64::MAX {
                    nonneg_inits.insert(name);
                }
            }
        }
        E::Assign { name, value } => {
            mutated.insert(name);
            *assign_count.entry(name).or_default() += 1;
            if !is_unit_step_assign(name, value) {
                non_inc_mutated.insert(name);
            }
        }
        E::UnaryOp {
            op: ast::UnaryOp::RefMut,
            operand,
        } => {
            ast::walk_expr(operand, &mut |x| {
                if let E::Ident(n) = x {
                    mutated.insert(n);
                    non_inc_mutated.insert(n);
                }
            });
        }
        E::MethodCall {
            receiver, method, ..
        } if !READ_ONLY_METHODS.contains(&method.as_str()) => {
            ast::walk_expr(receiver, &mut |x| {
                if let E::Ident(n) = x {
                    mutated.insert(n);
                    non_inc_mutated.insert(n);
                }
            });
        }
        E::Call { callee, args, .. } => {
            let is_non_mutating = matches!(
                &**callee,
                E::Ident(f) if matches!(f.as_str(), "len" | "arr_repeat" | "arr_range")
            );
            if !is_non_mutating {
                for a in args {
                    if let E::Ident(n) = strip_ref(a) {
                        mutated.insert(n);
                        non_inc_mutated.insert(n);
                    }
                }
            }
        }
        _ => {}
    });
    if opaque {
        return HashSet::new();
    }
    let once = |n: &str| bind_count.get(n).copied() == Some(1);
    // `var` is monotonic iff it has a non-negative literal init `< i64::MAX`,
    // is bound once, is never mutated by address/call, and has at most one
    // assignment in the whole function (which must be `var = var + 1`).
    let nonneg_monotonic: HashSet<&'a str> = nonneg_inits
        .into_iter()
        .filter(|n| {
            once(n)
                && !non_inc_mutated.contains(n)
                && assign_count.get(n).copied().unwrap_or(0) == 1
        })
        .collect();

    let mut sq_vars: HashMap<&'a str, &'a str> = HashMap::new();
    for (nn, val) in raw_sq_lets {
        if once(nn) && !mutated.contains(nn) {
            if let Some(n) = match_square_var(val, &once, &mutated) {
                sq_vars.insert(nn, n);
            }
        }
    }

    let mut arr_lens: HashMap<&'a str, Vec<LenKey<'a>>> = HashMap::new();
    let mut arr_sq_len: HashMap<&'a str, &'a str> = HashMap::new();
    for (len_var, arr) in raw_len_lets {
        if once(len_var) && !mutated.contains(len_var) && once(arr) && !mutated.contains(arr) {
            arr_lens.entry(arr).or_default().push(LenKey::Var(len_var));
        }
    }
    for (arr, len_e) in raw_ctor_lets {
        if !once(arr) || mutated.contains(arr) {
            continue;
        }
        if let Some(key) = parse_len_key(len_e, &once, &mutated) {
            arr_lens.entry(arr).or_default().push(key);
            if let LenKey::Var(nn) = key {
                if let Some(&n) = sq_vars.get(nn) {
                    arr_sq_len.insert(arr, n);
                }
            }
        } else if let Some(n) = match_square_var(len_e, &once, &mutated) {
            arr_sq_len.insert(arr, n);
        }
    }

    let mut ctx = BoundsCtx {
        once: &once,
        mutated: &mutated,
        arr_lens: &arr_lens,
        arr_sq_len: &arr_sq_len,
        nonneg_monotonic: &nonneg_monotonic,
        active_bounds: Vec::new(),
        row_muls: Vec::new(),
        out: HashSet::new(),
    };
    ctx.visit_expr(body);
    ctx.out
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
    fn assign_to_array_element_does_not_widen_index_variables() {
        // Writing `a[i * n + j] = ...` mutates `a`, NOT `i`, `j`, or `n` — so arithmetic on
        // `i`, `j`, `n` stays proven overflow-free.
        let src = "fn f() -> i64 {\n    let n = 128\n    let a = arr_repeat(0, 16384)\n    for i in 0..n {\n        for j in 0..n {\n            a[i * n + j] = i + j\n        }\n    }\n    a[0]\n}\n";
        assert_eq!(proven(src), vec!["Add", "Mul", "Add"]);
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
    fn while_monotonic_elides_bounds() {
        let src = "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    let mut i = 0\n    while i < a.len() {\n        s = s + a[i]\n        i = i + 1\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (1, 1));
    }

    #[test]
    fn while_increment_before_index_is_not_elided() {
        let src = "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    let mut i = 0\n    while i < a.len() {\n        i = i + 1\n        s = s + a[i]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (0, 1));
    }

    #[test]
    fn while_negative_init_is_not_elided() {
        let src = "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    let mut i = -1\n    while i < a.len() {\n        s = s + a[i]\n        i = i + 1\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (0, 1));
    }

    #[test]
    fn while_large_step_or_extra_assign_is_not_elided() {
        let large_step = "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    let mut i = 1\n    while i < a.len() {\n        s = s + a[i]\n        i = i + 9223372036854775807\n    }\n    s\n}\n";
        assert_eq!(safe_indices(large_step), (0, 1));
        let pre_inc = "fn f(a: &[i64]) -> i64 {\n    let s = 0\n    let mut i = 0\n    i = i + 1\n    while i < a.len() {\n        s = s + a[i]\n        i = i + 1\n    }\n    s\n}\n";
        assert_eq!(safe_indices(pre_inc), (0, 1));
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

    #[test]
    fn arr_repeat_nested_triangular_and_2d_flattened_indices_are_safe() {
        // nbody pattern: multiple arrays created via arr_repeat(_, n) with nested `for j in i + 1..n`
        let nbody = "fn f(n: i64) -> f64 {\n    let x = arr_repeat(0.0, n)\n    let vx = arr_repeat(0.0, n)\n    for i in 0..n {\n        for j in i + 1..n {\n            let dx = x[j] - x[i]\n            vx[i] = vx[i] + dx\n            vx[j] = vx[j] - dx\n        }\n    }\n    vx[0]\n}\n";
        assert_eq!(safe_indices(nbody), (6, 7));

        // matmul pattern: `let nn = n * n`, `arr_repeat(0.0, nn)`, `let row_c = i * n`, `c[row_c + j]`
        let matmul = "fn f(n: i64) -> f64 {\n    let nn = n * n\n    let a = arr_repeat(0.0, nn)\n    let b = arr_repeat(0.0, nn)\n    let c = arr_repeat(0.0, nn)\n    for i in 0..n {\n        let row_c = i * n\n        for k in 0..n {\n            let aik = a[row_c + k]\n            let row_b = k * n\n            for j in 0..n {\n                c[row_c + j] = c[row_c + j] + aik * b[row_b + j]\n            }\n        }\n    }\n    let s = 0.0\n    for idx in 0..nn {\n        s = s + c[idx]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(matmul), (5, 5));

        // sieve tail pattern: `arr_repeat(true, limit + 1)` with `for k in 0..limit + 1`
        let sieve = "fn f(limit: i64) -> i64 {\n    let flags = arr_repeat(true, limit + 1)\n    let count = 0\n    for k in 0..limit + 1 {\n        if flags[k] { count = count + 1 }\n    }\n    count\n}\n";
        assert_eq!(safe_indices(sieve), (1, 1));
    }

    #[test]
    fn stencil_plus_one_elides_bounds() {
        let src = "fn f(n: i64) -> i64 {\n    let a = arr_repeat(0, n + 1)\n    let s = 0\n    for i in 0..n {\n        s = s + a[i] + a[i + 1]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (2, 2));
    }

    #[test]
    fn stencil_offset_exceeding_slack_is_not_elided() {
        let src = "fn f(n: i64) -> i64 {\n    let a = arr_repeat(0, n + 1)\n    let s = 0\n    for i in 0..n {\n        s = s + a[i + 2]\n    }\n    s\n}\n";
        assert_eq!(safe_indices(src), (0, 1));
    }

    #[test]
    fn unsafe_2d_and_triangular_offsets_stay_checked() {
        let cases = [
            // `i + 2` could overflow i64::MAX when i == i64::MAX - 1
            "fn f(n: i64) -> f64 {\n    let x = arr_repeat(0.0, n)\n    let s = 0.0\n    for i in 0..n {\n        for j in i + 2..n {\n            s = s + x[j]\n        }\n    }\n    s\n}\n",
            // array has length n (not n * n), so i * n + j is out of bounds
            "fn f(n: i64) -> f64 {\n    let a = arr_repeat(0.0, n)\n    let s = 0.0\n    for i in 0..n {\n        for j in 0..n {\n            s = s + a[i * n + j]\n        }\n    }\n    s\n}\n",
            // nn mutated before loop
            "fn f(n: i64) -> f64 {\n    let nn = n * n\n    let a = arr_repeat(0.0, nn)\n    nn = nn + 1\n    let s = 0.0\n    for i in 0..nn {\n        s = s + a[i]\n    }\n    s\n}\n",
        ];
        for src in cases {
            assert_eq!(safe_indices(src).0, 0, "{src}");
        }
    }
}
