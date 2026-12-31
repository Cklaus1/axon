//! E-graph rewrite: algebraic simplification with minimum-cost extraction
//! and differential equivalence verification.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

// ─── AST ───────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    Const(i64),
    Var(String),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Shl(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
}

impl Expr {
    /// Evaluate with wrapping arithmetic. Returns `None` on division by zero.
    pub fn eval(&self, env: &BTreeMap<String, i64>) -> Option<i64> {
        match self {
            Expr::Const(c) => Some(*c),
            Expr::Var(name) => env.get(name).copied(),
            Expr::Add(a, b) => {
                let av = a.eval(env)?;
                let bv = b.eval(env)?;
                Some(av.wrapping_add(bv))
            }
            Expr::Sub(a, b) => {
                let av = a.eval(env)?;
                let bv = b.eval(env)?;
                Some(av.wrapping_sub(bv))
            }
            Expr::Mul(a, b) => {
                let av = a.eval(env)?;
                let bv = b.eval(env)?;
                Some(av.wrapping_mul(bv))
            }
            Expr::Shl(a, b) => {
                let av = a.eval(env)?;
                let bv = b.eval(env)?;
                if bv < 0 || bv >= 64 {
                    return None;
                }
                Some(av.wrapping_shl(bv as u32))
            }
            Expr::Div(a, b) => {
                let av = a.eval(env)?;
                let bv = b.eval(env)?;
                if bv == 0 {
                    return None;
                }
                Some(av.wrapping_div(bv))
            }
        }
    }

    /// Cycle cost model: constants/vars = 0, add/sub/shl = 1, mul = 4, div = 12.
    pub fn cost(&self) -> u32 {
        match self {
            Expr::Const(_) | Expr::Var(_) => 0,
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Shl(a, b) => 1 + a.cost() + b.cost(),
            Expr::Mul(a, b) => 4 + a.cost() + b.cost(),
            Expr::Div(a, b) => 12 + a.cost() + b.cost(),
        }
    }
}

// ─── Helpers ───────────────────────────────────────────────────────────────────

fn is_zero(e: &Expr) -> bool {
    matches!(e, Expr::Const(0))
}

fn is_one(e: &Expr) -> bool {
    matches!(e, Expr::Const(1))
}

fn is_const(e: &Expr) -> Option<i64> {
    match e {
        Expr::Const(c) => Some(*c),
        _ => None,
    }
}

fn mk_add(a: Expr, b: Expr) -> Expr {
    Expr::Add(Box::new(a), Box::new(b))
}
fn mk_sub(a: Expr, b: Expr) -> Expr {
    Expr::Sub(Box::new(a), Box::new(b))
}
fn mk_mul(a: Expr, b: Expr) -> Expr {
    Expr::Mul(Box::new(a), Box::new(b))
}
fn mk_shl(a: Expr, b: Expr) -> Expr {
    Expr::Shl(Box::new(a), Box::new(b))
}
fn mk_div(a: Expr, b: Expr) -> Expr {
    Expr::Div(Box::new(a), Box::new(b))
}

// ─── Single-step rewrite ───────────────────────────────────────────────────────

/// Apply one round of algebraic rewrites bottom-up. Returns `None` if no change.
fn rewrite_once(expr: &Expr) -> Option<Expr> {
    // Recursively rewrite children first
    let (a, b) = match expr {
        Expr::Const(_) | Expr::Var(_) => return None,
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Shl(a, b) | Expr::Div(a, b) => {
            let ra = rewrite_once(a).unwrap_or_else(|| (**a).clone());
            let rb = rewrite_once(b).unwrap_or_else(|| (**b).clone());
            (ra, rb)
        }
    };

    // Now apply rules on (a, b)
    let result = match expr {
        Expr::Add(_, _) => {
            // x + 0 -> x
            if is_zero(&b) {
                return Some(a);
            }
            // 0 + x -> x
            if is_zero(&a) {
                return Some(b);
            }
            // constant folding
            if let (Some(ca), Some(cb)) = (is_const(&a), is_const(&b)) {
                return Some(Expr::Const(ca.wrapping_add(cb)));
            }
            // a*b + a*c -> a*(b+c)  (factor out common left operand)
            if let (Expr::Mul(ab, bb), Expr::Mul(ac, bc)) = (&a, &b) {
                if **ab == **ac {
                    let new_b = mk_add(*bb.clone(), *bc.clone());
                    return Some(mk_mul(*ab.clone(), new_b));
                }
            }
            // a*b + c*a -> a*(b+c) when a is on right of second
            if let (Expr::Mul(ab, bb), Expr::Mul(ca, cb)) = (&a, &b) {
                if **ab == **cb {
                    let new_b = mk_add(*bb.clone(), *ca.clone());
                    return Some(mk_mul(*ab.clone(), new_b));
                }
            }
            mk_add(a, b)
        }
        Expr::Sub(_, _) => {
            // x - 0 -> x
            if is_zero(&b) {
                return Some(a);
            }
            // constant folding
            if let (Some(ca), Some(cb)) = (is_const(&a), is_const(&b)) {
                return Some(Expr::Const(ca.wrapping_sub(cb)));
            }
            mk_sub(a, b)
        }
        Expr::Mul(_, _) => {
            // x * 0 -> 0
            if is_zero(&b) || is_zero(&a) {
                return Some(Expr::Const(0));
            }
            // x * 1 -> x
            if is_one(&b) {
                return Some(a);
            }
            // 1 * x -> x
            if is_one(&a) {
                return Some(b);
            }
            // constant folding
            if let (Some(ca), Some(cb)) = (is_const(&a), is_const(&b)) {
                return Some(Expr::Const(ca.wrapping_mul(cb)));
            }
            // x * 2 -> x << 1
            if is_const(&b) == Some(2) {
                return Some(mk_shl(a, Expr::Const(1)));
            }
            // x * 4 -> x << 2
            if is_const(&b) == Some(4) {
                return Some(mk_shl(a, Expr::Const(2)));
            }
            // 2 * x -> x << 1
            if is_const(&a) == Some(2) {
                return Some(mk_shl(b, Expr::Const(1)));
            }
            // 4 * x -> x << 2
            if is_const(&a) == Some(4) {
                return Some(mk_shl(b, Expr::Const(2)));
            }
            mk_mul(a, b)
        }
        Expr::Shl(_, _) => {
            // constant folding
            if let (Some(ca), Some(cb)) = (is_const(&a), is_const(&b)) {
                if cb >= 0 && cb < 64 {
                    return Some(Expr::Const(ca.wrapping_shl(cb as u32)));
                }
                return None; // out of range, leave as-is
            }
            mk_shl(a, b)
        }
        Expr::Div(_, _) => {
            // x / 1 -> x
            if is_one(&b) {
                return Some(a);
            }
            // constant folding
            if let (Some(ca), Some(cb)) = (is_const(&a), is_const(&b)) {
                if cb != 0 {
                    return Some(Expr::Const(ca.wrapping_div(cb)));
                }
            }
            mk_div(a, b)
        }
        Expr::Const(_) | Expr::Var(_) => unreachable!(),
    };

    // Only return Some if the result differs from original structure
    if result != *expr {
        Some(result)
    } else {
        None
    }
}

// ─── Saturate and extract ──────────────────────────────────────────────────────

/// Apply algebraic rewrites to saturation (fixed-point, bounded at 64 passes), then
/// return the minimum-cost equivalent expression.
pub fn saturate_and_extract(expr: &Expr) -> Expr {
    let mut current = expr.clone();
    let mut best = expr.clone();
    for _ in 0..64 {
        match rewrite_once(&current) {
            Some(next) => {
                if next.cost() < best.cost() {
                    best = next.clone();
                }
                current = next;
            }
            None => break,
        }
    }
    if current.cost() <= best.cost() {
        current
    } else {
        best
    }
}

// ─── Differential equivalence verification ─────────────────────────────────────

/// Deterministic xorshift64 PRNG for generating test inputs.
struct XorShift64(u64);

impl XorShift64 {
    /// Construct the PRNG state from an arbitrary u64 seed (canonicalized to non-zero
    /// so the xorshift64 recurrence cannot degenerate to an all-zero fixed point).
    pub fn new(seed: u64) -> Self {
        // NOTE: canonicalizing `seed | 1` breaks `seed == 0` round-trip, which is
        // intentional: the all-zero state is unreachable for this PRNG.
        XorShift64(seed | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn next_i64(&mut self) -> i64 {
        self.next() as i64
    }
}

/// Verify differential equivalence between `orig` and `opt` over `trials`
/// deterministic inputs. Returns `true` if all trials produce the same result
/// (or both return `None`).
pub fn verify_differential_equiv(orig: &Expr, opt: &Expr, vars: &[&str], trials: usize) -> bool {
    let mut rng = XorShift64::new(0xDEAD_BEEF_CAFE_1234);
    for _ in 0..trials {
        let mut env = BTreeMap::new();
        for &v in vars {
            env.insert(v.to_string(), rng.next_i64());
        }
        let r1 = orig.eval(&env);
        let r2 = opt.eval(&env);
        match (r1, r2) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                if a != b {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}


// ─── Utilities ─────────────────────────────────────────────────────────────────

/// Collect unique variable names appearing in `expr`, in first-encounter order.
pub fn free_vars(expr: &Expr) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    fn rec(e: &Expr, out: &mut Vec<String>) {
        match e {
            Expr::Const(_) => {}
            Expr::Var(name) => {
                if !out.iter().any(|n| n == name) {
                    out.push(name.clone());
                }
            }
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Shl(a, b) | Expr::Div(a, b) => {
                rec(a, out);
                rec(b, out);
            }
        }
    }
    rec(expr, &mut out);
    out
}

/// Stable canonical string rendering of `expr` (fully parenthesized, used for
/// structural equivalence checks and content-addressed caching).
#[allow(dead_code)]
pub fn to_canonical_str(expr: &Expr) -> String {
    let mut s = String::new();
    fn rec(e: &Expr, s: &mut String) {
        match e {
            Expr::Const(c) => s.push_str(&c.to_string()),
            Expr::Var(n) => s.push_str(n),
            Expr::Add(a, b) => { s.push('('); rec(a, s); s.push_str(" + "); rec(b, s); s.push(')'); }
            Expr::Sub(a, b) => { s.push('('); rec(a, s); s.push_str(" - "); rec(b, s); s.push(')'); }
            Expr::Mul(a, b) => { s.push('('); rec(a, s); s.push_str(" * "); rec(b, s); s.push(')'); }
            Expr::Shl(a, b) => { s.push('('); rec(a, s); s.push_str(" << "); rec(b, s); s.push(')'); }
            Expr::Div(a, b) => { s.push('('); rec(a, s); s.push_str(" / "); rec(b, s); s.push(')'); }
        }
    }
    rec(expr, &mut s);
    s
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn v(name: &str) -> Expr {
        Expr::Var(name.to_string())
    }
    fn c(n: i64) -> Expr {
        Expr::Const(n)
    }

    #[test]
    fn test_x_plus_zero() {
        let e = mk_add(v("x"), c(0));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, v("x"));
        assert!(opt.cost() < e.cost());
    }

    #[test]
    fn test_zero_plus_x() {
        let e = mk_add(c(0), v("x"));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, v("x"));
    }

    #[test]
    fn test_x_minus_zero() {
        let e = mk_sub(v("x"), c(0));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, v("x"));
    }

    #[test]
    fn test_x_times_zero() {
        let e = mk_mul(v("x"), c(0));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, c(0));
    }

    #[test]
    fn test_zero_times_x() {
        let e = mk_mul(c(0), v("x"));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, c(0));
    }

    #[test]
    fn test_x_times_one() {
        let e = mk_mul(v("x"), c(1));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, v("x"));
    }

    #[test]
    fn test_one_times_x() {
        let e = mk_mul(c(1), v("x"));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, v("x"));
    }

    #[test]
    fn test_x_times_two() {
        let e = mk_mul(v("x"), c(2));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, mk_shl(v("x"), c(1)));
    }

    #[test]
    fn test_x_times_four() {
        let e = mk_mul(v("x"), c(4));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, mk_shl(v("x"), c(2)));
    }

    #[test]
    fn test_x_div_one() {
        let e = mk_div(v("x"), c(1));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, v("x"));
    }

    #[test]
    fn test_constant_folding() {
        let e = mk_add(c(3), c(5));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, c(8));
    }

    #[test]
    fn test_factor_common() {
        // a*b + a*c -> a*(b+c)
        let e = mk_add(mk_mul(v("a"), v("b")), mk_mul(v("a"), v("c")));
        let opt = saturate_and_extract(&e);
        assert_eq!(opt, mk_mul(v("a"), mk_add(v("b"), v("c"))));
    }

    #[test]
    fn test_cost_reduction_at_least_50_percent() {
        // x*0 + x*1 + x/1 -> should reduce significantly
        let e = mk_add(mk_add(mk_mul(v("x"), c(0)), mk_mul(v("x"), c(1))), mk_div(v("x"), c(1)));
        let opt = saturate_and_extract(&e);
        let orig_cost = e.cost();
        let opt_cost = opt.cost();
        // x*0 -> 0, x*1 -> x, x/1 -> x, then 0+x+x -> x+x
        // orig cost: Add(Add(Mul(x,0), Mul(x,1)), Div(x,1)) = 1+1+(1+1+1)+(1+1+1) = 7
        // opt cost: Add(x, x) = 1+1+1 = 3
        assert!(
            opt_cost * 2 <= orig_cost,
            "Expected >=50% reduction: orig={}, opt={}",
            orig_cost,
            opt_cost
        );
    }

    #[test]
    fn test_differential_equiv_x_times_two() {
        let orig = mk_mul(v("x"), c(2));
        let opt = saturate_and_extract(&orig);
        assert!(verify_differential_equiv(&orig, &opt, &["x"], 256));
    }

    #[test]
    fn test_differential_equiv_factor() {
        let orig = mk_add(mk_mul(v("a"), v("b")), mk_mul(v("a"), v("c")));
        let opt = saturate_and_extract(&orig);
        assert!(verify_differential_equiv(&orig, &opt, &["a", "b", "c"], 256));
    }

    #[test]
    fn test_differential_equiv_complex() {
        // (x*4 + x*2) + x/1
        let orig = mk_add(mk_add(mk_mul(v("x"), c(4)), mk_mul(v("x"), c(2))), mk_div(v("x"), c(1)));
        let opt = saturate_and_extract(&orig);
        assert!(verify_differential_equiv(&orig, &opt, &["x"], 256));
    }

    #[test]
    fn test_differential_equiv_all_rules_256_inputs() {
        // Comprehensive test: multiple expressions, all must pass 256 inputs
        let cases: Vec<(Expr, &[&str])> = vec![
            (mk_add(v("x"), c(0)), &["x"]),
            (mk_sub(v("x"), c(0)), &["x"]),
            (mk_mul(v("x"), c(0)), &["x"]),
            (mk_mul(c(1), v("x")), &["x"]),
            (mk_mul(v("x"), c(2)), &["x"]),
            (mk_mul(v("x"), c(4)), &["x"]),
            (mk_div(v("x"), c(1)), &["x"]),
            (mk_add(mk_mul(v("a"), v("b")), mk_mul(v("a"), v("c"))), &["a", "b", "c"]),
            (mk_add(c(100), c(200)), &[]),
        ];
        for (orig, vars) in cases {
            let opt = saturate_and_extract(&orig);
            assert!(
                verify_differential_equiv(&orig, &opt, vars, 256),
                "Differential equiv failed for {:?} -> {:?}",
                orig,
                opt
            );
        }
    }

    #[test]
    fn test_eval_basic() {
        let mut env = BTreeMap::new();
        env.insert("x".to_string(), 7);
        let e = mk_mul(v("x"), c(3));
        assert_eq!(e.eval(&env), Some(21));
    }

    #[test]
    fn test_eval_div_zero() {
        let mut env = BTreeMap::new();
        env.insert("x".to_string(), 5);
        let e = mk_div(v("x"), c(0));
        assert_eq!(e.eval(&env), None);
    }

    #[test]
    fn test_cost_model() {
        assert_eq!(c(42).cost(), 0);
        assert_eq!(v("x").cost(), 0);
        assert_eq!(mk_add(v("x"), v("y")).cost(), 1);
        assert_eq!(mk_mul(v("x"), c(2)).cost(), 4);
        assert_eq!(mk_shl(v("x"), c(1)).cost(), 1);
    }
}