//! R50 S7: pure scalar regions (spec §4 S7). A *pure tree* is an expression
//! built only from identifiers that resolution binds to a local slot, `Int`,
//! `Float` and `Bool` literals, and binary operators (`&&`/`||` included)
//! over pure trees, so evaluating it has no effect besides its value or its
//! panic. Three users run pure trees without the operand stack:
//!
//! - [`Op::Pure`]: the value of a sink (an `x = ..` that is not AX-31-shaped,
//!   an untyped `let`, an `if`/`while` condition), placed before the
//!   expression's generic ops (its twin), which run instead whenever it
//!   declines. The reads are pure, so running them twice is unobservable.
//! - [`Op::PureLoop`] / [`Op::PureFor`]: a `while` or a `for` over an
//!   integer range whose body is pure statements (assignments to scalar
//!   locals, element writes to local arrays, `if`s over them, and `x = if
//!   c { a } else { b }` as such an `if`; spec §4 S10),
//!   run in registers, placed before the generic loop, which takes over on
//!   a decline. Inside a loop `xs[i]` on a local array is a leaf too.
//! - [`Interp::fold_leaf`]: `arr_fold` over a closure whose body is one pure
//!   tree.
//!
//! Every path declines (`None`, `false`, `0`) wherever the spec's rules say
//! so: a leaf that is unbound or holds anything but a plain `Int`, `Float`
//! or `Bool`; operands of different kinds; an int or float operation with no
//! [`int_fast`]/[`float_fast`] arm (overflow, a zero divisor, ...); `&&`/`||`
//! on a non-`Bool`; an operator other than `&&`, `||`, `==` and `!=` on two
//! `Bool`s. [`pure_eval`] is the reference for those rules. The register
//! code ([`Typed`], [`LoopCode`]) is specialised on the leaf kinds of its
//! first run and re-checks them on every later run, declining on a mismatch.

use super::*;
use std::cell::OnceCell;

/// A pure tree (module docs). `Local` reads with [`Env::get_var`].
pub(super) enum Pure<'p> {
    Local(Var<'p>),
    Int(i64),
    Float(f64),
    Bool(bool),
    /// Any operator but `&&`/`||`.
    Bin(BinOp, Box<[Pure<'p>; 2]>),
    And(Box<[Pure<'p>; 2]>),
    Or(Box<[Pure<'p>; 2]>),
    /// `xs[i]` on a local `xs` (loops only, spec §4 S10).
    Index(Var<'p>, Box<Pure<'p>>),
}

/// Where an [`Op::Pure`] delivers its value.
pub(super) enum Sink<'p> {
    /// `x = value` (not AX-31-shaped), as [`Op::Store`] stores it.
    Store(Var<'p>),
    /// An untyped `let`, as [`Op::Define`] binds it.
    Define(Var<'p>),
    /// An `if`/`while` condition: jump to `target` when it is `false`; when
    /// `true` and `push` (a `while`), `env.push()` for the iteration, as the
    /// twin's branch op does. Any other value declines, so the twin's
    /// `cond_bool` panics.
    Branch { target: u32, push: bool },
}

/// An [`Op::Pure`]: the tree, its sink, and the op after its twin.
pub(in crate::interp) struct PureOp<'p> {
    pub(super) e: PureExpr<'p>,
    pub(super) sink: Sink<'p>,
    /// The op after the twin (the generic ops of the same expression and
    /// sink), where a delivered value continues.
    pub(super) skip: u32,
}

impl PureOp<'_> {
    /// Deliver the tree's value to the sink: the op to continue at, or
    /// `None` (declined: the twin runs next, nothing was written).
    #[inline(always)]
    pub(super) fn run(&self, env: &mut Env, scopes: &mut u32) -> Option<u32> {
        let s = self.e.eval(env)?;
        match &self.sink {
            // As `store` writes: an int over an int and a float over a
            // float in place. An unbound local declines, so the twin
            // panics as the tree does.
            Sink::Store(var) => match (
                env.get_var_mut_t::<VM_SEALED>(var.s, var.slot, VM_TAINT)?,
                s,
            ) {
                (Value::Int(d), Scalar::Int(n)) => *d = n,
                (Value::Float(d), Scalar::Float(f)) => *d = f,
                (b, s) => *b = s.value(),
            },
            Sink::Define(var) => {
                env.define_var_t::<VM_SEALED>(var.s, var.slot, s.value(), VM_TAINT)
            }
            Sink::Branch { target, push } => match s {
                Scalar::Bool(false) => return Some(*target),
                Scalar::Bool(true) => {
                    if *push {
                        env.push();
                        *scopes += 1;
                    }
                }
                _ => return None,
            },
        }
        Some(self.skip)
    }
}

/// The kind of a register's bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    I,
    F,
    B,
}

/// The kind of a plain `Int`, `Float` or `Bool`; `None` for every other
/// value (`SizedInt`, `Uncertain`, `Temporal`, `Str`, ...).
#[inline(always)]
fn kind_of(v: &Value) -> Option<Kind> {
    match v {
        Value::Int(_) => Some(Kind::I),
        Value::Float(_) => Some(Kind::F),
        Value::Bool(_) => Some(Kind::B),
        _ => None,
    }
}

/// `v`'s bits when it is a plain value of kind `k`.
#[inline(always)]
fn bits(v: &Value, k: Kind) -> Option<u64> {
    match (v, k) {
        (Value::Int(n), Kind::I) => Some(*n as u64),
        (Value::Float(f), Kind::F) => Some(f.to_bits()),
        (Value::Bool(b), Kind::B) => Some(*b as u64),
        _ => None,
    }
}

/// The value register bits `x` of kind `k` stand for.
#[inline(always)]
fn scalar(x: u64, k: Kind) -> Scalar {
    match k {
        Kind::I => Scalar::Int(x as i64),
        Kind::F => Scalar::Float(f64::from_bits(x)),
        Kind::B => Scalar::Bool(x != 0),
    }
}

/// One register instruction's operation. The dedicated arms compute exactly
/// what [`int_fast`]/[`float_fast`] compute for their operator (the unit test
/// `pure_ops_agree_with_scalar_fast` pins them); `OtherI`/`OtherF` call them.
#[derive(Clone, Debug)]
pub(super) enum TOp {
    AddI,
    SubI,
    MulI,
    LtI,
    LeI,
    GtI,
    GeI,
    /// `==` on two ints or two bools: their bits compare equal.
    EqI,
    NeI,
    OtherI(BinOp),
    AddF,
    SubF,
    MulF,
    DivF,
    LtF,
    LeF,
    GtF,
    GeF,
    EqF,
    NeF,
    OtherF(BinOp),
    /// `dst = a`; when `a` is false (`And`) or true (`Or`), skip the next
    /// `n` instructions (the right side).
    And(u32),
    Or(u32),
    /// `dst = a`.
    Mov,
    /// `dst = xs[a]`, array `.0` of the loop, elements of kind `.1`.
    Load(u8, Kind),
    /// `xs[a] = b` (no `dst`).
    Store(u8, Kind),
    /// When `a` is false skip the next `n` instructions (no `dst`).
    Br(u32),
    /// Skip the next `n` instructions (no operand, no `dst`).
    Jmp(u32),
}

/// A register operand before allocation: a local of a kind, a literal's
/// bits, or temporary `d`.
#[derive(Clone, Copy)]
enum Src {
    L(Sym, u32, Kind),
    K(u64),
    R(u8),
}

/// Three-address code before register allocation.
struct TIns {
    op: TOp,
    a: Src,
    b: Src,
    dst: u8,
}

/// Compact 4-byte integer instruction for [`exec_int_linear`].
#[derive(Clone, Copy)]
struct IntIns {
    op: IntOp,
    a: u8,
    b: u8,
    dst: u8,
}

/// The integer/mov ops that fit in a compact 4-byte [`IntIns`].
#[repr(u8)]
#[derive(Clone, Copy)]
enum IntOp {
    AddI,
    SubI,
    MulI,
    LtI,
    LeI,
    GtI,
    GeI,
    EqI,
    NeI,
    Mov,
}

/// One register instruction: `r[dst] = r[a] op r[b]`.
pub(super) struct RIns {
    op: TOp,
    a: u8,
    b: u8,
    dst: u8,
}

/// The most operators a pure tree nests (`Compiler::pure_tree`): a deeper
/// expression is compiled the generic way. AX-56: this bounds every
/// recursion over a pure tree (building, [`specialize`], [`pure_eval`],
/// `pure_locals`, dropping it), which the wasm32 stack budget does not
/// charge.
pub(super) const PURE_DEPTH: u32 = 16;

/// Leaf registers of a [`Typed`] (locals and literals); temporaries follow.
const LEAVES: u8 = 8;
/// Temporaries (expression depth) of one expression.
const TEMPS: u8 = 8;

/// The kinds [`specialize`] types leaves by: a local's, and a loop array's
/// index and element kind.
struct Kinds<'a> {
    local: &'a dyn Fn(Sym, u32) -> Option<Kind>,
    elem: &'a dyn Fn(Sym, u32) -> Option<(u8, Kind)>,
}

/// No arrays: the leaf kinds of an [`Op::Pure`] or a fold leaf.
fn no_elem(_: Sym, _: u32) -> Option<(u8, Kind)> {
    None
}

/// Three-address code for `p` into `code`, its value in temporary `d` or a
/// leaf operand, typed by `kinds`. `None` where a first run would decline
/// on these kinds (or the depth passes [`TEMPS`]): then no register code
/// exists and [`pure_eval`] runs instead.
fn specialize(p: &Pure<'_>, kinds: &Kinds<'_>, code: &mut Vec<TIns>, d: u8) -> Option<(Src, Kind)> {
    if d >= TEMPS {
        return None;
    }
    Some(match p {
        Pure::Local(v) => {
            let k = (kinds.local)(v.s, v.slot)?;
            (Src::L(v.s, v.slot, k), k)
        }
        Pure::Index(v, i) => {
            let (arr, k) = (kinds.elem)(v.s, v.slot)?;
            let (x, kx) = specialize(i, kinds, code, d)?;
            if kx != Kind::I {
                return None;
            }
            code.push(TIns {
                op: TOp::Load(arr, k),
                a: x,
                b: Src::K(0),
                dst: d,
            });
            (Src::R(d), k)
        }
        Pure::Int(n) => (Src::K(*n as u64), Kind::I),
        Pure::Float(f) => (Src::K(f.to_bits()), Kind::F),
        Pure::Bool(b) => (Src::K(*b as u64), Kind::B),
        Pure::Bin(op, k) => {
            let (a, ka) = specialize(&k[0], kinds, code, d)?;
            let (b, kb) = specialize(&k[1], kinds, code, d + 1)?;
            use BinOp::*;
            let (top, out) = match (ka, kb) {
                (Kind::I, Kind::I) => match op {
                    Add => (TOp::AddI, Kind::I),
                    Sub => (TOp::SubI, Kind::I),
                    Mul => (TOp::MulI, Kind::I),
                    Lt => (TOp::LtI, Kind::B),
                    LtEq => (TOp::LeI, Kind::B),
                    Gt => (TOp::GtI, Kind::B),
                    GtEq => (TOp::GeI, Kind::B),
                    Eq => (TOp::EqI, Kind::B),
                    NotEq => (TOp::NeI, Kind::B),
                    Div | Rem | BitAnd | BitOr | BitXor | Shl | Shr => {
                        (TOp::OtherI(op.clone()), Kind::I)
                    }
                    And | Or => return None,
                },
                (Kind::F, Kind::F) => match op {
                    Add => (TOp::AddF, Kind::F),
                    Sub => (TOp::SubF, Kind::F),
                    Mul => (TOp::MulF, Kind::F),
                    Div => (TOp::DivF, Kind::F),
                    Rem => (TOp::OtherF(Rem), Kind::F),
                    Lt => (TOp::LtF, Kind::B),
                    LtEq => (TOp::LeF, Kind::B),
                    Gt => (TOp::GtF, Kind::B),
                    GtEq => (TOp::GeF, Kind::B),
                    Eq => (TOp::EqF, Kind::B),
                    NotEq => (TOp::NeF, Kind::B),
                    And | Or | BitAnd | BitOr | BitXor | Shl | Shr => return None,
                },
                (Kind::B, Kind::B) => match op {
                    Eq => (TOp::EqI, Kind::B),
                    NotEq => (TOp::NeI, Kind::B),
                    _ => return None,
                },
                _ => return None,
            };
            code.push(TIns {
                op: top,
                a,
                b,
                dst: d,
            });
            (Src::R(d), out)
        }
        Pure::And(k) | Pure::Or(k) => {
            let (a, ka) = specialize(&k[0], kinds, code, d)?;
            if ka != Kind::B {
                return None;
            }
            let at = code.len();
            code.push(TIns {
                op: TOp::Mov,
                a,
                b: Src::K(0),
                dst: d,
            });
            let (b, kb) = specialize(&k[1], kinds, code, d)?;
            if kb != Kind::B {
                return None;
            }
            if !matches!(b, Src::R(r) if r == d) {
                code.push(TIns {
                    op: TOp::Mov,
                    a: b,
                    b: Src::K(0),
                    dst: d,
                });
            }
            let n = (code.len() - at - 1) as u32;
            code[at].op = match p {
                Pure::And(_) => TOp::And(n),
                _ => TOp::Or(n),
            };
            (Src::R(d), Kind::B)
        }
    })
}

/// Whether `op` reads its `b` operand.
fn reads_b(op: &TOp) -> bool {
    !matches!(
        op,
        TOp::And(_) | TOp::Or(_) | TOp::Mov | TOp::Load(..) | TOp::Br(_) | TOp::Jmp(_)
    )
}

/// The arrays a [`TOp::Load`]/[`TOp::Store`] reads and writes.
trait Mem {
    /// Element `i` of array `arr` when it is in bounds and of kind `k`.
    fn load(&self, arr: u8, i: u64, k: Kind) -> Option<u64>;
    /// Write element `i` of array `arr`, in bounds and of kind `k` now.
    fn store(&mut self, arr: u8, i: u64, x: u64, k: Kind) -> Option<()>;
    /// The iteration's element writes stand.
    fn commit(&mut self) {}
    /// Undo the iteration's element writes, last first.
    fn rollback(&mut self) {}
}

/// No arrays (code without [`TOp::Load`]/[`TOp::Store`]).
struct NoMem;

impl Mem for NoMem {
    fn load(&self, _: u8, _: u64, _: Kind) -> Option<u64> {
        None
    }
    fn store(&mut self, _: u8, _: u64, _: u64, _: Kind) -> Option<()> {
        None
    }
}

/// Run register code over an `N`-register file (`N` a power of two, so the
/// masked indexes need no bounds checks). `None` where an instruction
/// declines.
#[inline(always)]
fn exec<const N: usize, M: Mem>(code: &[RIns], r: &mut [u64; N], mem: &mut M) -> Option<()> {
    let m = N - 1;
    let f = f64::from_bits;
    let mut i = 0;
    while let Some(ins) = code.get(i) {
        let a = r[ins.a as usize & m];
        let b = r[ins.b as usize & m];
        let (ai, bi) = (a as i64, b as i64);
        let v = match &ins.op {
            TOp::AddI => ai.checked_add(bi)? as u64,
            TOp::SubI => ai.checked_sub(bi)? as u64,
            TOp::MulI => ai.checked_mul(bi)? as u64,
            TOp::LtI => (ai < bi) as u64,
            TOp::LeI => (ai <= bi) as u64,
            TOp::GtI => (ai > bi) as u64,
            TOp::GeI => (ai >= bi) as u64,
            TOp::EqI => (a == b) as u64,
            TOp::NeI => (a != b) as u64,
            TOp::OtherI(op) => match int_fast(op, ai, bi)? {
                Scalar::Int(n) => n as u64,
                Scalar::Bool(x) => x as u64,
                Scalar::Float(_) => return None,
            },
            TOp::AddF => (f(a) + f(b)).to_bits(),
            TOp::SubF => (f(a) - f(b)).to_bits(),
            TOp::MulF => (f(a) * f(b)).to_bits(),
            TOp::DivF => (f(a) / f(b)).to_bits(),
            TOp::LtF => (f(a) < f(b)) as u64,
            TOp::LeF => (f(a) <= f(b)) as u64,
            TOp::GtF => (f(a) > f(b)) as u64,
            TOp::GeF => (f(a) >= f(b)) as u64,
            TOp::EqF => (f(a) == f(b)) as u64,
            TOp::NeF => (f(a) != f(b)) as u64,
            TOp::OtherF(op) => match float_fast(op, f(a), f(b))? {
                Scalar::Float(x) => x.to_bits(),
                _ => return None,
            },
            TOp::Load(arr, k) => mem.load(*arr, a, *k)?,
            TOp::Store(arr, k) => {
                mem.store(*arr, a, b, *k)?;
                i += 1;
                continue;
            }
            TOp::Br(n) => {
                i += if a == 0 { *n as usize + 1 } else { 1 };
                continue;
            }
            TOp::Jmp(n) => {
                i += *n as usize + 1;
                continue;
            }
            TOp::And(n) => {
                if a == 0 {
                    i += *n as usize;
                }
                a
            }
            TOp::Or(n) => {
                if a != 0 {
                    i += *n as usize;
                }
                a
            }
            TOp::Mov => a,
        };
        r[ins.dst as usize & m] = v;
        i += 1;
    }
    Some(())
}

/// A straight-line body of only the ten integer/mov ops ([`TOp::AddI`],
/// [`TOp::SubI`], [`TOp::MulI`], [`TOp::LtI`], [`TOp::LeI`], [`TOp::GtI`],
/// [`TOp::GeI`], [`TOp::EqI`], [`TOp::NeI`], [`TOp::Mov`]): no `mem`, no
/// branches, and the slice iterator needs no PC arithmetic or bounds
/// checks. `None` where one of the other ops slipped through (the loop
/// declines, as [`exec`] would).
#[inline(always)]
fn exec_int_linear<const N: usize>(code: &[IntIns], r: &mut [u64; N]) -> Option<()> {
    let m = N - 1;
    for ins in code {
        let a = r[ins.a as usize & m];
        let b = r[ins.b as usize & m];
        let (ai, bi) = (a as i64, b as i64);
        let v = match ins.op {
            IntOp::AddI => ai.checked_add(bi)? as u64,
            IntOp::SubI => ai.checked_sub(bi)? as u64,
            IntOp::MulI => ai.checked_mul(bi)? as u64,
            IntOp::LtI => (ai < bi) as u64,
            IntOp::LeI => (ai <= bi) as u64,
            IntOp::GtI => (ai > bi) as u64,
            IntOp::GeI => (ai >= bi) as u64,
            IntOp::EqI => (a == b) as u64,
            IntOp::NeI => (a != b) as u64,
            IntOp::Mov => a,
        };
        r[ins.dst as usize & m] = v;
    }
    Some(())
}

/// A straight-line body with no [`TOp::Br`]/[`TOp::Jmp`]/[`TOp::And`]/
/// [`TOp::Or`]: the slice iterator needs no PC arithmetic or bounds checks,
/// and the `mem` ops run in line. `None` where one of the other ops slipped
/// through (the loop declines, as [`exec`] would).
#[inline(always)]
fn exec_linear<const N: usize, M: Mem>(
    code: &[RIns],
    r: &mut [u64; N],
    mem: &mut M,
) -> Option<()> {
    let m = N - 1;
    let f = f64::from_bits;
    for ins in code {
        let a = r[ins.a as usize & m];
        let b = r[ins.b as usize & m];
        let (ai, bi) = (a as i64, b as i64);
        let v = match &ins.op {
            TOp::AddI => ai.checked_add(bi)? as u64,
            TOp::SubI => ai.checked_sub(bi)? as u64,
            TOp::MulI => ai.checked_mul(bi)? as u64,
            TOp::LtI => (ai < bi) as u64,
            TOp::LeI => (ai <= bi) as u64,
            TOp::GtI => (ai > bi) as u64,
            TOp::GeI => (ai >= bi) as u64,
            TOp::EqI => (a == b) as u64,
            TOp::NeI => (a != b) as u64,
            TOp::OtherI(op) => match int_fast(op, ai, bi)? {
                Scalar::Int(n) => n as u64,
                Scalar::Bool(x) => x as u64,
                Scalar::Float(_) => return None,
            },
            TOp::AddF => (f(a) + f(b)).to_bits(),
            TOp::SubF => (f(a) - f(b)).to_bits(),
            TOp::MulF => (f(a) * f(b)).to_bits(),
            TOp::DivF => (f(a) / f(b)).to_bits(),
            TOp::LtF => (f(a) < f(b)) as u64,
            TOp::LeF => (f(a) <= f(b)) as u64,
            TOp::GtF => (f(a) > f(b)) as u64,
            TOp::GeF => (f(a) >= f(b)) as u64,
            TOp::EqF => (f(a) == f(b)) as u64,
            TOp::NeF => (f(a) != f(b)) as u64,
            TOp::OtherF(op) => match float_fast(op, f(a), f(b))? {
                Scalar::Float(x) => x.to_bits(),
                _ => return None,
            },
            TOp::Load(arr, k) => mem.load(*arr, a, *k)?,
            TOp::Store(arr, k) => {
                mem.store(*arr, a, b, *k)?;
                continue;
            }
            TOp::Mov => a,
            _ => return None,
        };
        r[ins.dst as usize & m] = v;
    }
    Some(())
}

/// A local's register in [`Typed`]: read and kind-checked on every run.
struct Load {
    s: Sym,
    slot: u32,
    kind: Kind,
    reg: u8,
}

/// A pure tree's register code: locals and literals in registers
/// `0..LEAVES`, temporaries above.
pub(super) struct Typed {
    loads: Box<[Load]>,
    init: [u64; 16],
    code: Box<[RIns]>,
    res: u8,
    out: Kind,
}

impl Typed {
    /// Allocate `code`'s registers; `None` past [`LEAVES`] leaf registers.
    fn new(code: Vec<TIns>, res: Src, out: Kind) -> Option<Typed> {
        let mut loads: Vec<Load> = Vec::new();
        let mut init = [0u64; 16];
        let mut next = 0u8;
        let mut reg = |s: Src, loads: &mut Vec<Load>| -> Option<u8> {
            match s {
                Src::R(d) => return Some(LEAVES + d),
                Src::L(s, slot, kind) => {
                    if let Some(l) = loads.iter().find(|l| (l.s, l.slot) == (s, slot)) {
                        return Some(l.reg);
                    }
                    if next >= LEAVES {
                        return None;
                    }
                    loads.push(Load {
                        s,
                        slot,
                        kind,
                        reg: next,
                    });
                }
                Src::K(b) => {
                    if next >= LEAVES {
                        return None;
                    }
                    init[next as usize] = b;
                }
            }
            next += 1;
            Some(next - 1)
        };
        let mut rcode = Vec::with_capacity(code.len());
        for ins in code {
            let a = reg(ins.a, &mut loads)?;
            let b = if reads_b(&ins.op) {
                reg(ins.b, &mut loads)?
            } else {
                0
            };
            rcode.push(RIns {
                op: ins.op,
                a,
                b,
                dst: LEAVES + ins.dst,
            });
        }
        let res = reg(res, &mut loads)?;
        Some(Typed {
            loads: loads.into_boxed_slice(),
            init,
            code: rcode.into_boxed_slice(),
            res,
            out,
        })
    }

    /// Run against `env`'s locals; `None` on a decline (a local unbound or
    /// of another kind than the code was specialised on included).
    #[inline(always)]
    fn run(&self, env: &Env) -> Option<Scalar> {
        let mut r = self.init;
        for l in &self.loads[..] {
            r[l.reg as usize & 15] = bits(env.get_var(l.s, l.slot)?, l.kind)?;
        }
        exec(&self.code, &mut r, &mut NoMem)?;
        Some(scalar(r[self.res as usize & 15], self.out))
    }
}

/// A pure tree and its register code, built on the first run that asks for
/// it (`None` inside when those kinds do not fit it).
pub(in crate::interp) struct PureExpr<'p> {
    tree: Pure<'p>,
    typed: OnceCell<Option<Typed>>,
}

impl<'p> PureExpr<'p> {
    pub(super) fn new(tree: Pure<'p>) -> PureExpr<'p> {
        PureExpr {
            tree,
            typed: OnceCell::new(),
        }
    }

    /// The register code, specialised on `kinds` the first time.
    fn typed(&self, kinds: &dyn Fn(Sym, u32) -> Option<Kind>) -> Option<&Typed> {
        self.typed
            .get_or_init(|| {
                let mut code = Vec::new();
                let kinds = Kinds {
                    local: kinds,
                    elem: &no_elem,
                };
                let (res, out) = specialize(&self.tree, &kinds, &mut code, 0)?;
                Typed::new(code, res, out)
            })
            .as_ref()
    }

    /// The tree's value against `env`, or `None` (declined).
    #[inline(always)]
    pub(super) fn eval(&self, env: &Env) -> Option<Scalar> {
        match self.typed.get() {
            Some(Some(t)) => t.run(env),
            Some(None) => pure_eval(&self.tree, env),
            None => self.first_eval(env),
        }
    }

    #[cold]
    #[inline(never)]
    fn first_eval(&self, env: &Env) -> Option<Scalar> {
        self.typed(&|s, slot| env.get_var(s, slot).and_then(kind_of));
        pure_eval(&self.tree, env)
    }
}

/// `p`'s value against `env` by walking the tree, or `None` where the spec's
/// decline rules say so (module docs). The reference for those rules.
pub(super) fn pure_eval(p: &Pure<'_>, env: &Env) -> Option<Scalar> {
    Some(match p {
        Pure::Local(v) => match env.get_var(v.s, v.slot)? {
            Value::Int(n) => Scalar::Int(*n),
            Value::Float(f) => Scalar::Float(*f),
            Value::Bool(b) => Scalar::Bool(*b),
            _ => return None,
        },
        Pure::Int(n) => Scalar::Int(*n),
        Pure::Float(f) => Scalar::Float(*f),
        Pure::Bool(b) => Scalar::Bool(*b),
        Pure::Index(v, i) => {
            let Scalar::Int(i) = pure_eval(i, env)? else {
                return None;
            };
            let Value::Array(xs) = env.get_var(v.s, v.slot)? else {
                return None;
            };
            match xs.get(usize::try_from(i).ok()?)? {
                Value::Int(n) => Scalar::Int(n),
                Value::Float(f) => Scalar::Float(f),
                Value::Bool(b) => Scalar::Bool(b),
                _ => return None,
            }
        }
        Pure::Bin(op, k) => match (pure_eval(&k[0], env)?, pure_eval(&k[1], env)?) {
            (Scalar::Int(a), Scalar::Int(b)) => int_fast(op, a, b)?,
            (Scalar::Float(a), Scalar::Float(b)) => float_fast(op, a, b)?,
            // `eval_binop_vals` (value.rs:719-720); every other operator on
            // two bools panics on the tree.
            (Scalar::Bool(a), Scalar::Bool(b)) => match op {
                BinOp::Eq => Scalar::Bool(a == b),
                BinOp::NotEq => Scalar::Bool(a != b),
                _ => return None,
            },
            _ => return None,
        },
        Pure::And(k) => match pure_eval(&k[0], env)? {
            Scalar::Bool(false) => Scalar::Bool(false),
            Scalar::Bool(true) => Scalar::Bool(pure_bool(&k[1], env)?),
            _ => return None,
        },
        Pure::Or(k) => match pure_eval(&k[0], env)? {
            Scalar::Bool(true) => Scalar::Bool(true),
            Scalar::Bool(false) => Scalar::Bool(pure_bool(&k[1], env)?),
            _ => return None,
        },
    })
}

/// [`pure_eval`] of a `&&`/`||` right side, which must be a bool.
fn pure_bool(p: &Pure<'_>, env: &Env) -> Option<bool> {
    match pure_eval(p, env)? {
        Scalar::Bool(b) => Some(b),
        _ => None,
    }
}

/// The locals `p` reads, in tree order (repeats included); an `xs[i]`
/// reads `i`'s locals here and `xs` through [`pure_arrays`].
fn pure_locals(p: &Pure<'_>, out: &mut Vec<(Sym, u32)>) {
    match p {
        Pure::Local(v) => out.push((v.s, v.slot)),
        Pure::Int(_) | Pure::Float(_) | Pure::Bool(_) => {}
        Pure::Index(_, i) => pure_locals(i, out),
        Pure::Bin(_, k) | Pure::And(k) | Pure::Or(k) => {
            pure_locals(&k[0], out);
            pure_locals(&k[1], out);
        }
    }
}

/// The arrays `p` indexes, in tree order (repeats included).
fn pure_arrays(p: &Pure<'_>, out: &mut Vec<(Sym, u32)>) {
    match p {
        Pure::Local(_) | Pure::Int(_) | Pure::Float(_) | Pure::Bool(_) => {}
        Pure::Index(v, i) => {
            out.push((v.s, v.slot));
            pure_arrays(i, out);
        }
        Pure::Bin(_, k) | Pure::And(k) | Pure::Or(k) => {
            pure_arrays(&k[0], out);
            pure_arrays(&k[1], out);
        }
    }
}

/// One statement of a [`PureLoop`] body (`Compiler::pure_stmts`).
pub(super) enum PureStmt<'p> {
    /// `let var = value` (`is_let`: at the top level, or in both arms of the
    /// `if` a top-level `let var = if ..` lowers to) or `var = value`.
    Set {
        var: Var<'p>,
        is_let: bool,
        value: Pure<'p>,
    },
    /// `arr[idx] = value`.
    Store {
        arr: Var<'p>,
        idx: Pure<'p>,
        value: Pure<'p>,
    },
    /// `if cond { then } else { else_ }`, at most [`PURE_DEPTH`] deep.
    If {
        cond: Pure<'p>,
        then: Box<[PureStmt<'p>]>,
        else_: Box<[PureStmt<'p>]>,
    },
}

/// Every statement of `body`, branches included, in source order.
fn each_stmt<'a, 'p>(body: &'a [PureStmt<'p>], f: &mut dyn FnMut(&'a PureStmt<'p>)) {
    for st in body {
        f(st);
        if let PureStmt::If { then, else_, .. } = st {
            each_stmt(then, f);
            each_stmt(else_, f);
        }
    }
}

/// A `while` whose condition is a pure tree, or a `for` over an integer
/// range, whose body is pure statements, run in registers (spec §4 S7,
/// S10). On entry the env locals it reads or assigns (not the body's own
/// `let`s or the `for` variable) are read once with the kind check, and the
/// arrays it indexes are taken out of the env; each iteration runs the
/// condition (or the counter test), then the statements, in registers; a
/// body `let` and the `for` variable are registers only and the iteration's
/// scope is never pushed. An element write copies a shared array first, as
/// the tree's does. When the loop ends the assigned locals and the arrays
/// are written back once. When any step declines, the registers go back to
/// the iteration's start, its element writes are undone, everything is
/// written back, and the generic loop re-runs that iteration (its panic or
/// slow path exactly). Nothing in the region can see the `Env` between
/// those points.
pub(in crate::interp) struct PureLoop<'p> {
    /// The `while` condition; `None` for a `for`.
    cond: Option<Pure<'p>>,
    /// The `for` variable and whether its range is inclusive.
    for_: Option<(Var<'p>, bool)>,
    body: Box<[PureStmt<'p>]>,
    code: OnceCell<Option<LoopCode>>,
    /// The bulk path for a fill or a count shape (spec §4 S13).
    bulk: Option<Bulk<'p>>,
    /// Wave S1: optional native `axon-metal` `CountedLoop` JIT tier for scalar
    /// `i64` accumulator loops (`while` and `for`).
    #[cfg(feature = "metal-jit")]
    metal_acc: Option<MetalAccLoop<'p>>,
    #[cfg(feature = "metal-jit")]
    metal_tier: OnceCell<Option<super::metal_tier::MetalLoopTier>>,
}

#[cfg(feature = "metal-jit")]
struct MetalAccLoop<'p> {
    iv: Option<Var<'p>>,
    end: Option<Leaf<'p>>,
    acc: Var<'p>,
    mul_k: i64,
    add_c: i64,
    step: i64,
    is_sub: bool,
}

#[cfg(feature = "metal-jit")]
impl<'p> MetalAccLoop<'p> {
    /// Parse linear term in `iv`: `iv`, `const`, `iv * const`, `const * iv`,
    /// `iv * const + const`, `iv + const`, `const + iv`.
    fn parse_linear_term(p: &Pure<'p>, iv: &Var<'p>) -> Option<(i64, i64)> {
        match p {
            Pure::Int(c) => Some((0, *c)),
            Pure::Local(v) if (v.s, v.slot) == (iv.s, iv.slot) => Some((1, 0)),
            Pure::Bin(BinOp::Mul, args) => match (&args[0], &args[1]) {
                (Pure::Local(v), Pure::Int(k)) | (Pure::Int(k), Pure::Local(v))
                    if (v.s, v.slot) == (iv.s, iv.slot) =>
                {
                    Some((*k, 0))
                }
                _ => None,
            },
            Pure::Bin(BinOp::Add, args) => {
                if let (Some((m0, c0)), Pure::Int(c1)) = (Self::parse_linear_term(&args[0], iv), &args[1]) {
                    c0.checked_add(*c1).map(|c| (m0, c))
                } else if let (Pure::Int(c0), Some((m1, c1))) = (&args[0], Self::parse_linear_term(&args[1], iv)) {
                    c0.checked_add(c1).map(|c| (m1, c))
                } else {
                    None
                }
            }
            Pure::Bin(BinOp::Sub, args) => {
                if let (Some((m0, c0)), Pure::Int(c1)) = (Self::parse_linear_term(&args[0], iv), &args[1]) {
                    c0.checked_sub(*c1).map(|c| (m0, c))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn parse_acc_update(stmt: &PureStmt<'p>, iv: &Var<'p>) -> Option<(Var<'p>, i64, i64, bool)> {
        let PureStmt::Set { var: acc, is_let: false, value: Pure::Bin(op, args) } = stmt else {
            return None;
        };
        if (acc.s, acc.slot) == (iv.s, iv.slot) {
            return None;
        }
        let is_sub = match op {
            BinOp::Add => false,
            BinOp::Sub => true,
            _ => return None,
        };
        if is_local(&args[0], acc) {
            let (mul_k, add_c) = Self::parse_linear_term(&args[1], iv)?;
            return Some((*acc, mul_k, add_c, is_sub));
        }
        if !is_sub && is_local(&args[1], acc) {
            let (mul_k, add_c) = Self::parse_linear_term(&args[0], iv)?;
            return Some((*acc, mul_k, add_c, false));
        }
        None
    }

    fn recognise(
        cond: Option<&Pure<'p>>,
        for_: Option<(Var<'p>, bool)>,
        body: &[PureStmt<'p>],
    ) -> Option<Self> {
        match (cond, for_, body) {
            // `while iv < end { acc = acc +/- term; iv = iv + step }`
            (Some(Pure::Bin(BinOp::Lt, test)), None, [s0, s1]) => {
                let Pure::Local(iv) = &test[0] else {
                    return None;
                };
                let (acc, mul_k, add_c, is_sub) = Self::parse_acc_update(s0, iv)?;
                let PureStmt::Set { var: iv2, is_let: false, value: Pure::Bin(BinOp::Add, step_args) } = s1 else {
                    return None;
                };
                if (iv2.s, iv2.slot) != (iv.s, iv.slot) {
                    return None;
                }
                let step = match (&step_args[0], &step_args[1]) {
                    (Pure::Local(v), Pure::Int(k)) | (Pure::Int(k), Pure::Local(v))
                        if (v.s, v.slot) == (iv.s, iv.slot) && *k > 0 =>
                    {
                        *k
                    }
                    _ => return None,
                };
                let end = Leaf::of(&test[1], &[*iv, acc])?;
                if matches!(end, Leaf::Lit(Scalar::Float(_) | Scalar::Bool(_))) {
                    return None;
                }
                Some(Self { iv: Some(*iv), end: Some(end), acc, mul_k, add_c, step, is_sub })
            }
            // `for iv in lo..hi { acc = acc +/- term }` (non-inclusive)
            (None, Some((iv, false)), [s0]) => {
                let (acc, mul_k, add_c, is_sub) = Self::parse_acc_update(s0, &iv)?;
                Some(Self { iv: None, end: None, acc, mul_k, add_c, step: 1, is_sub })
            }
            _ => None,
        }
    }
}

/// R50 S13: a [`PureLoop`] shape with a bulk path, recognised when the op is
/// compiled and tried on each entry before the register code. It runs the
/// whole loop in one pass when the entry values allow it, else declines
/// having read only its locals and changed nothing.
enum Bulk<'p> {
    /// `while j < b { a[j] = c; j = j + s }` (`le`: `j <= b`).
    Fill {
        j: Var<'p>,
        a: Var<'p>,
        b: Leaf<'p>,
        c: Leaf<'p>,
        s: Leaf<'p>,
        le: bool,
    },
    /// `for v in lo..hi { if a[v] { n = n + c } }` (or `lo..=hi`).
    Count { a: Var<'p>, n: Var<'p>, c: Leaf<'p> },
}

/// An operand of a [`Bulk`] loop the body does not assign: a literal, or a
/// local other than the loop's own.
#[derive(Clone, Copy)]
enum Leaf<'p> {
    Lit(Scalar),
    Local(Var<'p>),
}

impl<'p> Leaf<'p> {
    /// `p` as a leaf: a literal, or a local named none of `not`.
    fn of(p: &Pure<'p>, not: &[Var<'p>]) -> Option<Leaf<'p>> {
        Some(match p {
            Pure::Int(n) => Leaf::Lit(Scalar::Int(*n)),
            Pure::Float(f) => Leaf::Lit(Scalar::Float(*f)),
            Pure::Bool(b) => Leaf::Lit(Scalar::Bool(*b)),
            Pure::Local(v) if !not.iter().any(|w| w.s == v.s) => Leaf::Local(*v),
            _ => return None,
        })
    }

    /// The plain scalar the leaf holds in `env` (`None` when unbound or
    /// anything else).
    #[inline(always)]
    fn get(&self, env: &Env) -> Option<Scalar> {
        match self {
            Leaf::Lit(x) => Some(*x),
            Leaf::Local(v) => local_scalar(env, v),
        }
    }

    /// The plain `Int` the leaf holds in `env`.
    #[inline(always)]
    fn int(&self, env: &Env) -> Option<i64> {
        match self.get(env)? {
            Scalar::Int(n) => Some(n),
            _ => None,
        }
    }
}

/// The plain scalar local `v` holds in `env`.
#[inline(always)]
fn local_scalar(env: &Env, v: &Var<'_>) -> Option<Scalar> {
    match env.get_var(v.s, v.slot)? {
        Value::Int(n) => Some(Scalar::Int(*n)),
        Value::Float(f) => Some(Scalar::Float(*f)),
        Value::Bool(b) => Some(Scalar::Bool(*b)),
        _ => None,
    }
}

/// The plain `Int` local `v` holds in `env`.
#[inline(always)]
fn local_int(env: &Env, v: &Var<'_>) -> Option<i64> {
    match env.get_var(v.s, v.slot)? {
        Value::Int(n) => Some(*n),
        _ => None,
    }
}

/// Overwrite the plain `Int` local `v` (read as one on this entry) with `x`.
#[inline(always)]
fn set_local_int(env: &mut Env, v: &Var<'_>, x: i64) {
    match env.get_var_mut_t::<VM_SEALED>(v.s, v.slot, VM_TAINT) {
        Some(Value::Int(d)) => *d = x,
        _ => unreachable!("vm: a bulk loop's local changed kind"),
    }
}

/// Whether `p` is local `v` (same binding).
fn is_local(p: &Pure<'_>, v: &Var<'_>) -> bool {
    matches!(p, Pure::Local(w) if (w.s, w.slot) == (v.s, v.slot))
}

impl<'p> Bulk<'p> {
    /// The bulk shape of a loop with this condition (a `while`), or this
    /// `for` variable, and body, if any (spec §4 S13).
    fn recognise(
        cond: Option<&Pure<'p>>,
        for_: Option<Var<'p>>,
        body: &[PureStmt<'p>],
    ) -> Option<Bulk<'p>> {
        match (cond, for_, body) {
            (
                Some(Pure::Bin(op @ (BinOp::Lt | BinOp::LtEq), test)),
                None,
                [PureStmt::Store {
                    arr: a,
                    idx: Pure::Local(j),
                    value: c,
                }, PureStmt::Set {
                    var: j2,
                    is_let: false,
                    value: Pure::Bin(BinOp::Add, step),
                }],
            ) => {
                if !is_local(&test[0], j) || !is_local(&step[0], j) {
                    return None;
                }
                if (j2.s, j2.slot) != (j.s, j.slot) || a.s == j.s {
                    return None;
                }
                let not = [*j, *a];
                Some(Bulk::Fill {
                    j: *j,
                    a: *a,
                    b: Leaf::of(&test[1], &not)?,
                    c: Leaf::of(c, &not)?,
                    s: Leaf::of(&step[1], &not)?,
                    le: matches!(op, BinOp::LtEq),
                })
            }
            (None, Some(v), [PureStmt::If { cond, then, else_ }]) if else_.is_empty() => {
                let Pure::Index(a, i) = cond else {
                    return None;
                };
                let [PureStmt::Set {
                    var: n,
                    is_let: false,
                    value: Pure::Bin(BinOp::Add, sum),
                }] = &then[..]
                else {
                    return None;
                };
                if !is_local(i, &v) || !is_local(&sum[0], n) || a.s == v.s || n.s == v.s {
                    return None;
                }
                let c = Leaf::of(&sum[1], &[v, *a, *n])?;
                if matches!(c, Leaf::Lit(Scalar::Float(_) | Scalar::Bool(_))) {
                    return None;
                }
                Some(Bulk::Count { a: *a, n: *n, c })
            }
            _ => None,
        }
    }

    /// Run the whole loop in bulk: `true` when it did (the loop is done),
    /// `false` when it declined, having changed nothing. `range` is a `for`
    /// loop's counter and bound, and whether the bound is inclusive.
    #[inline(always)]
    fn run(&self, env: &mut Env, range: Option<(i64, i64, bool)>) -> bool {
        match self {
            Bulk::Fill { j, a, b, c, s, le } => fill(env, j, a, b, c, s, *le).is_some(),
            Bulk::Count { a, n, c } => match range {
                Some((lo, hi, inclusive)) => count(env, a, n, c, lo, hi, inclusive).is_some(),
                None => false,
            },
        }
    }
}

/// [`Bulk::Fill`]: `Some` when it ran the loop (spec §4 S13's conditions).
#[inline(always)]
fn fill(
    env: &mut Env,
    j: &Var<'_>,
    a: &Var<'_>,
    b: &Leaf<'_>,
    c: &Leaf<'_>,
    s: &Leaf<'_>,
    le: bool,
) -> Option<()> {
    let j0 = local_int(env, j)?;
    let b0 = b.int(env)?;
    let s0 = s.int(env)?;
    if !(if le { j0 <= b0 } else { j0 < b0 }) {
        #[cfg(test)]
        if let Some(Value::Array(items)) = env.get_var(a.s, a.slot) {
            probe::note(true, items);
        }
        return Some(());
    }
    if s0 <= 0 || j0 < 0 {
        return None;
    }
    let c0 = c.get(env)?;
    // The tree's iteration count, its last index and its last `j = j + s`.
    let top = if le { b0 as i128 } else { b0 as i128 - 1 };
    let n = (top - j0 as i128) / s0 as i128 + 1;
    let last = j0 as i128 + (n - 1) * s0 as i128;
    let end = i64::try_from(j0 as i128 + n * s0 as i128).ok()?;
    let Some(Value::Array(items)) = env.get_var_mut_t::<VM_SEALED>(a.s, a.slot, VM_TAINT) else {
        return None;
    };
    let fits = match (items.view(), c0) {
        (ElemsRef::Bools(xs), Scalar::Bool(_)) => last < xs.len() as i128,
        (ElemsRef::Ints(xs), Scalar::Int(_)) => last < xs.len() as i128,
        (ElemsRef::Floats(xs), Scalar::Float(_)) => last < xs.len() as i128,
        _ => false,
    };
    if !fits {
        return None;
    }
    // `0 <= j0 <= last < len`, so both are `usize`; a stride past `usize`
    // only occurs with one iteration, which never adds it.
    let (j0, last) = (j0 as usize, last as usize);
    let s0 = usize::try_from(s0).unwrap_or(usize::MAX);
    match (Rc::make_mut(items).view_mut(), c0) {
        (ElemsMut::Bools(xs), Scalar::Bool(x)) => fill_strided(xs, j0, s0, last, x),
        (ElemsMut::Ints(xs), Scalar::Int(x)) => fill_strided(xs, j0, s0, last, x),
        (ElemsMut::Floats(xs), Scalar::Float(x)) => fill_strided(xs, j0, s0, last, x),
        _ => unreachable!("vm: checked above"),
    }
    #[cfg(test)]
    if let Some(Value::Array(items)) = env.get_var(a.s, a.slot) {
        probe::note(true, items);
    }
    set_local_int(env, j, end);
    Some(())
}

/// Write `x` at `j0`, `j0 + s`, ... up to and including `last`, which is
/// `j0` plus a multiple of `s`.
#[inline(always)]
fn fill_strided<T: Copy>(xs: &mut [T], j0: usize, s: usize, last: usize, x: T) {
    assert!(j0 <= last && last < xs.len() && (last - j0).is_multiple_of(s));
    let p = xs.as_mut_ptr();
    let mut k = j0;
    loop {
        // SAFETY: `j0 <= k <= last < xs.len()`: `k` starts at `j0` and
        // steps by `s` until it reaches `last`, which `fill` computed as
        // `j0 + (n - 1) * s` for the exact iteration count `n` and checked
        // against the length (asserted above), so every write is in bounds.
        unsafe { p.add(k).write(x) };
        if k == last {
            break;
        }
        k += s;
    }
}

/// [`Bulk::Count`]: `Some` when it ran the loop over `lo..hi` (or `lo..=hi`)
/// (spec §4 S13's conditions).
#[inline(always)]
fn count(
    env: &mut Env,
    a: &Var<'_>,
    n: &Var<'_>,
    c: &Leaf<'_>,
    lo: i64,
    hi: i64,
    inclusive: bool,
) -> Option<()> {
    let Some(Value::Array(items)) = env.get_var(a.s, a.slot) else {
        return None;
    };
    let ElemsRef::Bools(xs) = items.view() else {
        return None;
    };
    let n0 = local_int(env, n)?;
    let c0 = c.int(env)?;
    let last = if inclusive {
        hi as i128
    } else {
        hi as i128 - 1
    };
    if last < lo as i128 {
        #[cfg(test)]
        probe::note(false, items);
        return Some(());
    }
    if lo < 0 || last >= xs.len() as i128 {
        return None;
    }
    let t = count_true(&xs[lo as usize..=last as usize]);
    let sum = i64::try_from(n0 as i128 + c0 as i128 * t as i128).ok()?;
    #[cfg(test)]
    probe::note(false, items);
    set_local_int(env, n, sum);
    Some(())
}

/// The number of `true`s in `xs`: chunks of 64 elements, each summed in a
/// byte, then the tail element by element (spec §4 S13).
#[inline(always)]
fn count_true(xs: &[bool]) -> u64 {
    let (chunks, tail) = xs.as_chunks::<64>();
    let t: u64 = chunks
        .iter()
        .map(|ch| ch.iter().fold(0u8, |t, &b| t + b as u8) as u64)
        .sum();
    t + tail.iter().map(|&b| b as u64).sum::<u64>()
}

/// A local of the env a [`PureLoop`] holds in register `i` (its index).
struct LoopVar {
    s: Sym,
    slot: u32,
    kind: Kind,
    assigned: bool,
}

/// An array local a [`PureLoop`] indexes, its first element's kind the one
/// [`TOp::Load`] reads it as.
struct LoopArr {
    s: Sym,
    slot: u32,
    kind: Kind,
}

/// Env locals in registers `0..8`, body `let`s (the `for` variable first)
/// `8..16`, literals `16..24`, temporaries `24..32`.
const LOOP_LETS: u8 = 8;
const LOOP_LITS: u8 = 16;
const LOOP_TEMPS: u8 = 24;
/// The most arrays one loop indexes.
const LOOP_ARRS: usize = 4;

/// A [`PureLoop`]'s register code, specialised on the kinds of its first
/// entry.
struct LoopCode {
    vars: Box<[LoopVar]>,
    arrs: Box<[LoopArr]>,
    init: [u64; 32],
    cond: Box<[RIns]>,
    cres: u8,
    body: Box<[RIns]>,
    /// Compact 4-byte integer body, populated when `body_fast` is `IntLinear`.
    int_body: Box<[IntIns]>,
    /// Pre-computed fast dispatch for the `while` condition.
    cond_fast: CondFast,
    /// Pre-computed fast dispatch for the body executor.
    body_fast: BodyFast,
    /// True if any op in body or cond is `TOp::Store(..)`.
    has_stores: bool,
}

/// Pre-computed condition dispatch for `PureLoop::iterate`.
#[derive(Clone, Copy)]
enum CondFast {
    LtI(u8, u8),
    LeI(u8, u8),
    GtI(u8, u8),
    GeI(u8, u8),
    EqI(u8, u8),
    NeI(u8, u8),
    LtF(u8, u8),
    LeF(u8, u8),
    GtF(u8, u8),
    GeF(u8, u8),
    /// Single-register: `r[cres] != 0` means true.
    Reg(u8),
    Generic,
}

/// Pre-computed body classification for `PureLoop::iterate`.
#[derive(Clone, Copy)]
enum BodyFast {
    /// Only int/mov ops — use `exec_int_linear`.
    IntLinear,
    /// No branches/and/or — use `exec_linear`.
    Linear,
    /// Full dispatch via `exec`.
    General,
}

/// The arrays of a running [`PureLoop`], taken out of the env, and the
/// element writes of the current iteration (array, index, old element's
/// bits). A write needs the old element to be a scalar of the store's kind
/// (else it declines; R50 S13: a packed array's elements are all of its
/// packed kind), so undoing one is a write of the same kind.
struct LoopMem {
    arrs: [Option<Rc<Elems>>; LOOP_ARRS],
    undo: Vec<(u8, usize, u64)>,
}

/// Overwrite the scalar `v` (of kind `bits` accepted) with bits `x`.
#[inline(always)]
fn put_bits(v: &mut Value, x: u64) {
    match v {
        Value::Int(n) => *n = x as i64,
        Value::Float(f) => *f = f64::from_bits(x),
        Value::Bool(b) => *b = x != 0,
        _ => unreachable!("vm: a pure loop's element changed kind"),
    }
}

/// Element `i` of `items` as bits of kind `k`, read in place, when it is
/// in bounds and a plain scalar of kind `k`.
#[inline(always)]
fn elem_bits(items: &Elems, i: usize, k: Kind) -> Option<u64> {
    match (items.view(), k) {
        (ElemsRef::Vals(xs), k) => bits(xs.get(i)?, k),
        (ElemsRef::Ints(xs), Kind::I) => xs.get(i).map(|&n| n as u64),
        (ElemsRef::Floats(xs), Kind::F) => xs.get(i).map(|f| f.to_bits()),
        (ElemsRef::Bools(xs), Kind::B) => xs.get(i).map(|&b| b as u64),
        _ => None,
    }
}

/// Overwrite element `i` of `items`, in bounds and of the kind [`elem_bits`]
/// accepted, with bits `x`.
#[inline(always)]
fn put_elem_bits(items: &mut Elems, i: usize, x: u64) {
    match items.view_mut() {
        ElemsMut::Vals(xs) => put_bits(&mut xs[i], x),
        ElemsMut::Ints(xs) => xs[i] = x as i64,
        ElemsMut::Floats(xs) => xs[i] = f64::from_bits(x),
        ElemsMut::Bools(xs) => xs[i] = x != 0,
    }
}

impl LoopMem {
    /// Array `arr` for writing: unique (copied first when shared, as the
    /// tree's element write does).
    #[inline(always)]
    fn items_mut(&mut self, arr: u8) -> Option<&mut Elems> {
        let items = self.arrs[arr as usize % LOOP_ARRS].as_mut()?;
        Some(Rc::make_mut(items))
    }
}

impl Mem for LoopMem {
    #[inline(always)]
    fn load(&self, arr: u8, i: u64, k: Kind) -> Option<u64> {
        let items = self.arrs[arr as usize % LOOP_ARRS].as_ref()?;
        elem_bits(items, usize::try_from(i).ok()?, k)
    }

    #[inline(always)]
    fn store(&mut self, arr: u8, i: u64, x: u64, k: Kind) -> Option<()> {
        let i = usize::try_from(i).ok()?;
        let items = self.arrs[arr as usize % LOOP_ARRS].as_ref()?;
        let old = elem_bits(items, i, k)?;
        put_elem_bits(self.items_mut(arr)?, i, x);
        self.undo.push((arr, i, old));
        Some(())
    }

    #[inline(always)]
    fn commit(&mut self) {
        self.undo.clear();
    }

    fn rollback(&mut self) {
        while let Some((arr, i, old)) = self.undo.pop() {
            if let Some(items) = self.items_mut(arr) {
                put_elem_bits(items, i, old);
            }
        }
    }
}

impl<'p> PureLoop<'p> {
    pub(super) fn new(
        cond: Option<Pure<'p>>,
        for_: Option<(Var<'p>, bool)>,
        body: Vec<PureStmt<'p>>,
    ) -> PureLoop<'p> {
        let bulk = Bulk::recognise(cond.as_ref(), for_.map(|(v, _)| v), &body);
        #[cfg(feature = "metal-jit")]
        let metal_acc = MetalAccLoop::recognise(cond.as_ref(), for_, &body);
        PureLoop {
            cond,
            for_,
            body: body.into_boxed_slice(),
            code: OnceCell::new(),
            bulk,
            #[cfg(feature = "metal-jit")]
            metal_acc,
            #[cfg(feature = "metal-jit")]
            metal_tier: OnceCell::new(),
        }
    }

    /// The trace's `vm: bulk` counts for this loop: `(1, 0)` for a fill,
    /// `(0, 1)` for a count, else `(0, 0)` (spec §4 S13).
    pub(super) fn bulk_shape(&self) -> (usize, usize) {
        match self.bulk {
            Some(Bulk::Fill { .. }) => (1, 0),
            Some(Bulk::Count { .. }) => (0, 1),
            None => (0, 0),
        }
    }

    /// Test builds: whether a run built this loop's register code
    /// (`Some(false)`: it declined at build, `None`: never entered).
    #[cfg(test)]
    pub(super) fn has_code(&self) -> Option<bool> {
        self.code.get().map(Option::is_some)
    }

    /// Run the `while` loop against `env`: `true` when its condition went
    /// false (the loop is done), `false` when the generic loop must run from
    /// its condition (the env holds the current iteration's start).
    #[inline(never)]
    pub(super) fn run(&self, env: &mut Env) -> bool {
        if let Some(b) = &self.bulk {
            if b.run(env, None) {
                return true;
            }
        }
        #[cfg(feature = "metal-jit")]
        if let Some(m) = &self.metal_acc {
            if let (Some(iv), Some(end_leaf)) = (m.iv, m.end) {
                if let (Some(start), Some(end), Some(init_acc)) = (
                    local_int(env, &iv),
                    end_leaf.int(env),
                    local_int(env, &m.acc),
                ) {
                    if let Some(tier) = self
                        .metal_tier
                        .get_or_init(|| {
                            super::metal_tier::MetalLoopTier::try_compile_counted_acc(
                                m.mul_k, m.add_c, m.step, m.is_sub,
                            )
                        })
                        .as_ref()
                    {
                        if let Some((final_acc, final_iv)) = tier.run_checked(start, end, init_acc) {
                            if let Some(Value::Int(slot)) =
                                env.get_var_mut_t::<VM_SEALED>(m.acc.s, m.acc.slot, VM_TAINT)
                            {
                                *slot = final_acc;
                                if let Some(Value::Int(iv_slot)) =
                                    env.get_var_mut_t::<VM_SEALED>(iv.s, iv.slot, VM_TAINT)
                                {
                                    *iv_slot = final_iv;
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.drive(env, None)
    }

    /// Run the `for` loop from counter `i` to bound `e`: `true` when the
    /// counter passed the bound, `false` when the generic loop must run the
    /// iteration `i` now holds (the env holds that iteration's start).
    #[inline(never)]
    pub(super) fn run_for(&self, env: &mut Env, i: &mut i64, e: i64) -> bool {
        if let (Some(b), Some((_, inclusive))) = (&self.bulk, self.for_) {
            if b.run(env, Some((*i, e, inclusive))) {
                return true;
            }
        }
        #[cfg(feature = "metal-jit")]
        if let Some(m) = &self.metal_acc {
            if m.iv.is_none() {
                if let Some(init_acc) = local_int(env, &m.acc) {
                    if let Some(tier) = self
                        .metal_tier
                        .get_or_init(|| {
                            super::metal_tier::MetalLoopTier::try_compile_counted_acc(
                                m.mul_k, m.add_c, m.step, m.is_sub,
                            )
                        })
                        .as_ref()
                    {
                        if let Some((final_acc, final_iv)) = tier.run_checked(*i, e, init_acc) {
                            if let Some(Value::Int(slot)) =
                                env.get_var_mut_t::<VM_SEALED>(m.acc.s, m.acc.slot, VM_TAINT)
                            {
                                *slot = final_acc;
                                *i = final_iv;
                                return true;
                            }
                        }
                    }
                }
            }
        }
        self.drive(env, Some((i, e)))
    }

    #[inline(always)]
    fn drive(&self, env: &mut Env, ctr: Option<(&mut i64, i64)>) -> bool {
        let Some(t) = self.code.get_or_init(|| self.build(env)) else {
            return false;
        };
        let mut r = t.init;
        for (i, v) in t.vars.iter().enumerate() {
            match env.get_var(v.s, v.slot).and_then(|x| bits(x, v.kind)) {
                Some(b) => r[i & 31] = b,
                None => return false,
            }
        }
        let mut mem = LoopMem {
            arrs: Default::default(),
            undo: Vec::new(),
        };
        for (a, slot) in t.arrs.iter().zip(&mut mem.arrs) {
            match env.get_var_mut_t::<VM_SEALED>(a.s, a.slot, VM_TAINT) {
                Some(v @ Value::Array(_)) => {
                    let Value::Array(items) = std::mem::replace(v, Value::Unit) else {
                        unreachable!()
                    };
                    *slot = Some(items);
                }
                _ => {
                    put_arrays(env, &t.arrs, &mut mem);
                    return false;
                }
            }
        }
        // A loop that indexes no array runs without the undo log (`NoMem`).
        let done = if t.arrs.is_empty() {
            self.iterate(t, &mut r, ctr, &mut NoMem)
        } else {
            self.iterate(t, &mut r, ctr, &mut mem)
        };
        put_arrays(env, &t.arrs, &mut mem);
        for (i, v) in t.vars.iter().enumerate() {
            if !v.assigned {
                continue;
            }
            let x = r[i & 31];
            match env.get_var_mut_t::<VM_SEALED>(v.s, v.slot, VM_TAINT) {
                Some(Value::Int(d)) => *d = x as i64,
                Some(Value::Float(d)) => *d = f64::from_bits(x),
                Some(Value::Bool(d)) => *d = x != 0,
                // Entry read this binding with this kind, and nothing in
                // the region can rebind it.
                _ => unreachable!("vm: a pure loop's local changed kind"),
            }
        }
        done
    }

    /// Run iterations in registers until the loop ends (`true`) or a step
    /// declines (`false`, the registers and `mem` back at that iteration's
    /// start).
    #[inline(always)]
    fn iterate<M: Mem>(
        &self,
        t: &LoopCode,
        r: &mut [u64; 32],
        ctr: Option<(&mut i64, i64)>,
        mem: &mut M,
    ) -> bool {
        match ctr {
            // A `for` loop: the counter lives in a local register and the
            // body runs through the specialised executor.
            Some((i, e)) => {
                let inclusive = matches!(self.for_, Some((_, true)));
                iterate_for(t, r, i, e, inclusive, mem)
            }
            // A `while` loop: the condition's fast path is one register
            // comparison, the body the specialised executor.
            None => iterate_while(t, r, mem),
        }
    }

    /// The register code for the kinds `env`'s locals hold now; `None` when
    /// a first run would decline on them (a local unbound or not a plain
    /// scalar, an array local unbound, empty or of non-scalar elements, a
    /// statement whose kind differs from its register's, a body `let` read
    /// before it is bound, too many registers or arrays).
    #[cold]
    fn build(&self, env: &Env) -> Option<LoopCode> {
        let mut lets: Vec<(Sym, u32)> = Vec::new();
        if let Some((v, _)) = &self.for_ {
            lets.push((v.s, v.slot));
        }
        each_stmt(&self.body, &mut |st| {
            if let PureStmt::Set {
                var, is_let: true, ..
            } = st
            {
                if !lets.contains(&(var.s, var.slot)) {
                    lets.push((var.s, var.slot));
                }
            }
        });
        let mut reads = Vec::new();
        let mut arr_reads = Vec::new();
        let mut assigned = Vec::new();
        if let Some(c) = &self.cond {
            pure_locals(c, &mut reads);
            pure_arrays(c, &mut arr_reads);
        }
        each_stmt(&self.body, &mut |st| match st {
            PureStmt::Set { var, is_let, value } => {
                pure_locals(value, &mut reads);
                pure_arrays(value, &mut arr_reads);
                reads.push((var.s, var.slot));
                if !is_let {
                    assigned.push((var.s, var.slot));
                }
            }
            PureStmt::Store { arr, idx, value } => {
                for p in [idx, value] {
                    pure_locals(p, &mut reads);
                    pure_arrays(p, &mut arr_reads);
                }
                arr_reads.push((arr.s, arr.slot));
            }
            PureStmt::If { cond, .. } => {
                pure_locals(cond, &mut reads);
                pure_arrays(cond, &mut arr_reads);
            }
        });
        let mut vars: Vec<LoopVar> = Vec::new();
        for (s, slot) in reads {
            if lets.contains(&(s, slot)) || vars.iter().any(|v| (v.s, v.slot) == (s, slot)) {
                continue;
            }
            let kind = kind_of(env.get_var(s, slot)?)?;
            vars.push(LoopVar {
                s,
                slot,
                kind,
                assigned: assigned.contains(&(s, slot)),
            });
        }
        let mut arrs: Vec<LoopArr> = Vec::new();
        for (s, slot) in arr_reads {
            if arrs.iter().any(|a| (a.s, a.slot) == (s, slot)) {
                continue;
            }
            let Value::Array(items) = env.get_var(s, slot)? else {
                return None;
            };
            let kind = kind_of(&items.first()?)?;
            arrs.push(LoopArr { s, slot, kind });
        }
        // Two bindings of one name (a body `let` shadowing a local, say):
        // one name must stand for one register, since `get_var` falls back
        // to the name when the env is not laid out as resolution assumed.
        let mut names: Vec<Sym> = Vec::new();
        let all = vars.iter().map(|v| v.s);
        for s in all
            .chain(lets.iter().map(|l| l.0))
            .chain(arrs.iter().map(|a| a.s))
        {
            if names.contains(&s) {
                return None;
            }
            names.push(s);
        }
        if vars.len() > LOOP_LETS as usize
            || lets.len() > (LOOP_LITS - LOOP_LETS) as usize
            || arrs.len() > LOOP_ARRS
        {
            return None;
        }
        let mut b = LoopBuilder {
            vars: &vars,
            arrs: &arrs,
            lets: &lets,
            bound: Vec::new(),
            init: [0u64; 32],
            lits: 0,
        };
        if let Some((v, _)) = &self.for_ {
            b.bound.push(((v.s, v.slot), Kind::I));
        }
        let mut cond = Vec::new();
        let cres = match &self.cond {
            Some(c) => match b.lower_kind(c, &mut cond, 0)? {
                (r, Kind::B) => r,
                _ => return None,
            },
            None => 0,
        };
        let mut body = Vec::new();
        b.lower_stmts(&self.body, &mut body)?;
        let init = b.init;

        // Compute cond_fast
        let cond_fast = if cond.is_empty() {
            CondFast::Reg(cres)
        } else if cond.len() == 1
            && cond[0].dst == cres
            && cond[0].dst >= LOOP_TEMPS
            && cres >= LOOP_TEMPS
        {
            match cond[0].op {
                TOp::LtI => CondFast::LtI(cond[0].a, cond[0].b),
                TOp::LeI => CondFast::LeI(cond[0].a, cond[0].b),
                TOp::GtI => CondFast::GtI(cond[0].a, cond[0].b),
                TOp::GeI => CondFast::GeI(cond[0].a, cond[0].b),
                TOp::EqI => CondFast::EqI(cond[0].a, cond[0].b),
                TOp::NeI => CondFast::NeI(cond[0].a, cond[0].b),
                TOp::LtF => CondFast::LtF(cond[0].a, cond[0].b),
                TOp::LeF => CondFast::LeF(cond[0].a, cond[0].b),
                TOp::GtF => CondFast::GtF(cond[0].a, cond[0].b),
                TOp::GeF => CondFast::GeF(cond[0].a, cond[0].b),
                _ => CondFast::Generic,
            }
        } else {
            CondFast::Generic
        };

        // Compute body_fast
        let all_int_or_mov = body.iter().all(|ins| {
            matches!(
                ins.op,
                TOp::AddI | TOp::SubI | TOp::MulI | TOp::LtI | TOp::LeI
                | TOp::GtI | TOp::GeI | TOp::EqI | TOp::NeI | TOp::Mov
            )
        });
        let no_branches = body.iter().all(|ins| {
            !matches!(ins.op, TOp::Br(_) | TOp::Jmp(_) | TOp::And(_) | TOp::Or(_))
        });
        let body_fast = if all_int_or_mov {
            BodyFast::IntLinear
        } else if no_branches {
            BodyFast::Linear
        } else {
            BodyFast::General
        };

        // Populate compact int_body when body is IntLinear.
        let int_body: Box<[IntIns]> = if all_int_or_mov {
            body.iter()
                .map(|ins| {
                    let op = match ins.op {
                        TOp::AddI => IntOp::AddI,
                        TOp::SubI => IntOp::SubI,
                        TOp::MulI => IntOp::MulI,
                        TOp::LtI => IntOp::LtI,
                        TOp::LeI => IntOp::LeI,
                        TOp::GtI => IntOp::GtI,
                        TOp::GeI => IntOp::GeI,
                        TOp::EqI => IntOp::EqI,
                        TOp::NeI => IntOp::NeI,
                        TOp::Mov => IntOp::Mov,
                        _ => unreachable!("all_int_or_mov checked"),
                    };
                    IntIns { op, a: ins.a, b: ins.b, dst: ins.dst }
                })
                .collect::<Vec<_>>()
                .into_boxed_slice()
        } else {
            Box::default()
        };

        // Compute has_stores
        let has_stores = body.iter().any(|ins| matches!(ins.op, TOp::Store(..)))
            || cond.iter().any(|ins| matches!(ins.op, TOp::Store(..)));

        Some(LoopCode {
            vars: vars.into_boxed_slice(),
            arrs: arrs.into_boxed_slice(),
            init,
            cond: cond.into_boxed_slice(),
            cres,
            body: body.into_boxed_slice(),
            int_body,
            cond_fast,
            body_fast,
            has_stores,
        })
    }
}

/// Give the arrays [`PureLoop::drive`] took back to `env`.
fn put_arrays(env: &mut Env, arrs: &[LoopArr], mem: &mut LoopMem) {
    for (a, slot) in arrs.iter().zip(&mut mem.arrs) {
        if let Some(items) = slot.take() {
            match env.get_var_mut_t::<VM_SEALED>(a.s, a.slot, VM_TAINT) {
                Some(v) => *v = Value::Array(items),
                // Taken from this binding, and nothing in the region can
                // unbind it.
                None => unreachable!("vm: a pure loop's array lost its binding"),
            }
        }
    }
}

/// Run a `for` loop's iterations in registers until the counter passes
/// `e`, the body declines, or the counter would wrap.
#[inline(always)]
fn iterate_for<M: Mem>(
    t: &LoopCode,
    r: &mut [u64; 32],
    i: &mut i64,
    e: i64,
    inclusive: bool,
    mem: &mut M,
) -> bool {
    let mut iv = *i;
    loop {
        if !(if inclusive { iv <= e } else { iv < e }) {
            *i = iv;
            return true;
        }
        // The generic `ForNext` increments past it.
        if iv == i64::MAX {
            *i = iv;
            return false;
        }
        r[LOOP_LETS as usize] = iv as u64;
        let mut start = [0u64; LOOP_LETS as usize];
        start.copy_from_slice(&r[..LOOP_LETS as usize]);
        let step: Option<()> = match t.body_fast {
            BodyFast::IntLinear => exec_int_linear(&t.int_body, r),
            BodyFast::Linear => exec_linear(&t.body, r, mem),
            BodyFast::General => exec(&t.body, r, mem),
        };
        if step.is_none() {
            r[..LOOP_LETS as usize].copy_from_slice(&start);
            mem.rollback();
            *i = iv;
            return false;
        }
        if t.has_stores {
            mem.commit();
        }
        iv += 1;
    }
}

/// Run a `while` loop's iterations in registers until its condition goes
/// false or a step declines. The condition's fast path is one register
/// comparison (no `exec` call, no per-iteration enum dispatch).
#[inline(always)]
fn iterate_while<M: Mem>(t: &LoopCode, r: &mut [u64; 32], mem: &mut M) -> bool {
    loop {
        let cond: Option<bool> = match t.cond_fast {
            CondFast::LtI(a, b) => Some((r[a as usize & 31] as i64) < (r[b as usize & 31] as i64)),
            CondFast::LeI(a, b) => Some((r[a as usize & 31] as i64) <= (r[b as usize & 31] as i64)),
            CondFast::GtI(a, b) => Some((r[a as usize & 31] as i64) > (r[b as usize & 31] as i64)),
            CondFast::GeI(a, b) => Some((r[a as usize & 31] as i64) >= (r[b as usize & 31] as i64)),
            CondFast::EqI(a, b) => Some(r[a as usize & 31] == r[b as usize & 31]),
            CondFast::NeI(a, b) => Some(r[a as usize & 31] != r[b as usize & 31]),
            CondFast::LtF(a, b) => Some(f64::from_bits(r[a as usize & 31]) < f64::from_bits(r[b as usize & 31])),
            CondFast::LeF(a, b) => Some(f64::from_bits(r[a as usize & 31]) <= f64::from_bits(r[b as usize & 31])),
            CondFast::GtF(a, b) => Some(f64::from_bits(r[a as usize & 31]) > f64::from_bits(r[b as usize & 31])),
            CondFast::GeF(a, b) => Some(f64::from_bits(r[a as usize & 31]) >= f64::from_bits(r[b as usize & 31])),
            CondFast::Reg(c) => Some(r[c as usize & 31] != 0),
            CondFast::Generic => {
                if exec(&t.cond, r, mem).is_none() {
                    return false;
                }
                Some(r[t.cres as usize & 31] != 0)
            }
        };
        match cond {
            Some(true) => {}
            Some(false) => return true,
            None => return false,
        }
        let mut start = [0u64; LOOP_LETS as usize];
        start.copy_from_slice(&r[..LOOP_LETS as usize]);
        let step: Option<()> = match t.body_fast {
            BodyFast::IntLinear => exec_int_linear(&t.int_body, r),
            BodyFast::Linear => exec_linear(&t.body, r, mem),
            BodyFast::General => exec(&t.body, r, mem),
        };
        if step.is_none() {
            r[..LOOP_LETS as usize].copy_from_slice(&start);
            mem.rollback();
            return false;
        }
        if t.has_stores {
            mem.commit();
        }
    }
}

/// Register allocation for a [`LoopCode`]; `bound` lists the body `let`s
/// bound so far in statement order (the `for` variable first), with their
/// kinds.
struct LoopBuilder<'a> {
    vars: &'a [LoopVar],
    arrs: &'a [LoopArr],
    lets: &'a [(Sym, u32)],
    bound: Vec<((Sym, u32), Kind)>,
    init: [u64; 32],
    lits: u8,
}

impl LoopBuilder<'_> {
    fn let_reg(&self, key: (Sym, u32)) -> Option<u8> {
        let i = self.lets.iter().position(|l| *l == key)?;
        Some(LOOP_LETS + i as u8)
    }

    /// The kind of local `(s, slot)` at this point of the body: its entry
    /// kind, or the kind of the body `let` that bound it.
    fn kind(&self, s: Sym, slot: u32) -> Option<Kind> {
        if let Some(v) = self.vars.iter().find(|v| (v.s, v.slot) == (s, slot)) {
            return Some(v.kind);
        }
        self.bound.iter().find(|l| l.0 == (s, slot)).map(|l| l.1)
    }

    /// Lower `stmts` into `out`.
    fn lower_stmts(&mut self, stmts: &[PureStmt<'_>], out: &mut Vec<RIns>) -> Option<()> {
        for st in stmts {
            match st {
                PureStmt::Set { var, is_let, value } => {
                    self.lower_set((var.s, var.slot), *is_let, value, out)?
                }
                PureStmt::Store { arr, idx, value } => {
                    let a = self
                        .arrs
                        .iter()
                        .position(|a| (a.s, a.slot) == (arr.s, arr.slot))?;
                    let (ri, ki) = self.lower_kind(idx, out, 0)?;
                    if ki != Kind::I {
                        return None;
                    }
                    // Temporaries from 1: the index's stays live.
                    let (rv, kv) = self.lower_kind(value, out, 1)?;
                    out.push(RIns {
                        op: TOp::Store(a as u8, kv),
                        a: ri,
                        b: rv,
                        dst: 0,
                    });
                }
                PureStmt::If { cond, then, else_ } => {
                    let (rc, kc) = self.lower_kind(cond, out, 0)?;
                    if kc != Kind::B {
                        return None;
                    }
                    let br = out.len();
                    out.push(RIns {
                        op: TOp::Br(0),
                        a: rc,
                        b: 0,
                        dst: 0,
                    });
                    // A `let` bound in one arm is bound after the `if` only
                    // when the other arm binds it too, with the same kind;
                    // neither arm sees the other's.
                    let before = self.bound.len();
                    self.lower_stmts(then, out)?;
                    let in_then = self.bound.split_off(before);
                    if else_.is_empty() {
                        out[br].op = TOp::Br((out.len() - br - 1) as u32);
                    } else {
                        let jmp = out.len();
                        out.push(RIns {
                            op: TOp::Jmp(0),
                            a: 0,
                            b: 0,
                            dst: 0,
                        });
                        out[br].op = TOp::Br((jmp - br) as u32);
                        self.lower_stmts(else_, out)?;
                        let in_else = self.bound.split_off(before);
                        for l in in_then {
                            match in_else.iter().find(|x| x.0 == l.0) {
                                Some(x) if x.1 != l.1 => return None,
                                Some(_) => self.bound.push(l),
                                None => {}
                            }
                        }
                        out[jmp].op = TOp::Jmp((out.len() - jmp - 1) as u32);
                    }
                }
            }
        }
        Some(())
    }

    /// Lower `let key = value` (`is_let`) or `key = value` into `out`.
    fn lower_set(
        &mut self,
        key: (Sym, u32),
        is_let: bool,
        value: &Pure<'_>,
        out: &mut Vec<RIns>,
    ) -> Option<()> {
        let at = out.len();
        let (src, kind) = self.lower_kind(value, out, 0)?;
        let dst = if is_let {
            match self.bound.iter().find(|x| x.0 == key) {
                Some(x) if x.1 != kind => return None,
                Some(_) => {}
                None => self.bound.push((key, kind)),
            }
            self.let_reg(key)?
        } else if let Some(i) = self.vars.iter().position(|v| (v.s, v.slot) == key) {
            if self.vars[i].kind != kind {
                return None;
            }
            i as u8
        } else {
            // An assignment to a body `let` bound earlier, or to the `for`
            // variable.
            let x = self.bound.iter().find(|x| x.0 == key)?;
            if x.1 != kind {
                return None;
            }
            self.let_reg(key)?
        };
        // The value's last instruction can write the destination itself
        // (every read of the destination comes before it), unless a
        // `&&`/`||` may skip that instruction.
        let plain = out.len() > at
            && !out[at..]
                .iter()
                .any(|i: &RIns| matches!(i.op, TOp::And(_) | TOp::Or(_)));
        match out.last_mut() {
            Some(last) if plain && last.dst == src => last.dst = dst,
            _ => out.push(RIns {
                op: TOp::Mov,
                a: src,
                b: 0,
                dst,
            }),
        }
        Some(())
    }

    /// Lower `p` into `out`, its temporaries from `d`; its value's register
    /// and kind.
    fn lower_kind(&mut self, p: &Pure<'_>, out: &mut Vec<RIns>, d: u8) -> Option<(u8, Kind)> {
        let mut code = Vec::new();
        let kinds = Kinds {
            local: &|s, slot| self.kind(s, slot),
            elem: &|s, slot| {
                let i = self.arrs.iter().position(|a| (a.s, a.slot) == (s, slot))?;
                Some((i as u8, self.arrs[i].kind))
            },
        };
        let (res, kind) = specialize(p, &kinds, &mut code, d)?;
        for ins in code {
            let a = self.reg(ins.a)?;
            let b = if reads_b(&ins.op) {
                self.reg(ins.b)?
            } else {
                0
            };
            out.push(RIns {
                op: ins.op,
                a,
                b,
                dst: LOOP_TEMPS + ins.dst,
            });
        }
        Some((self.reg(res)?, kind))
    }

    fn reg(&mut self, s: Src) -> Option<u8> {
        Some(match s {
            Src::R(d) => LOOP_TEMPS + d,
            Src::L(s, slot, _) => {
                if let Some(i) = self.vars.iter().position(|v| (v.s, v.slot) == (s, slot)) {
                    return Some(i as u8);
                }
                // A body `let`, readable once bound (a read before that is
                // of a binding the env holds: declined at entry).
                self.bound.iter().find(|l| l.0 == (s, slot))?;
                self.let_reg((s, slot))?
            }
            Src::K(b) => {
                let lits = &self.init[LOOP_LITS as usize..(LOOP_LITS + self.lits) as usize];
                if let Some(i) = lits.iter().position(|x| *x == b) {
                    return Some(LOOP_LITS + i as u8);
                }
                if self.lits >= LOOP_TEMPS - LOOP_LITS {
                    return None;
                }
                self.init[(LOOP_LITS + self.lits) as usize] = b;
                self.lits += 1;
                LOOP_LITS + self.lits - 1
            }
        })
    }
}

impl Interp<'_> {
    /// R50 S7 `fold_leaf` (spec §4 S7): `arr_fold`'s later elements, `xs`
    /// from index `from` (after the first or second, once a general call
    /// compiled the closure's body; 0 while it is not compiled) in
    /// registers, when the engine is `vm` and `f` is a closure of two
    /// parameters whose compiled body is one pure tree over them, its
    /// captures and literals. The captures are read once (a pure body cannot
    /// write them), the accumulator stays in a register, and each element
    /// gets the kind check (R50 S13: a packed array's elements are read in
    /// place). Returns how many elements from `from` it folded into `acc`;
    /// it stops before an element whose step declines, which with every
    /// later one the caller runs through the general call (its panic
    /// included). Skipping the closure frame is unobservable: a lambda call
    /// binds its parameters without coercion and has no depth guard, and a
    /// pure body neither writes its captures nor calls out.
    pub(in crate::interp) fn fold_leaf(
        &self,
        f: &Value,
        xs: &Elems,
        from: usize,
        acc: &mut Value,
    ) -> usize {
        // ceilings CE-5 / ICE-1: each element's call is a lambda-body entry,
        // a step; under a step or wall ceiling every call takes the frame.
        if !self.seal_pin_vm() || self.meter.on {
            return 0;
        }
        let Some(x0) = xs.get(from) else {
            return 0;
        };
        let Value::Closure(cv) = f else {
            return 0;
        };
        let code = &*cv.code;
        // A refined parameter is checked at the call (checker-soundness-2
        // CS2-7), which this path skips: decline, so the general call runs.
        if code.param_refines.is_some() {
            return 0;
        }
        let (Some(lb), Some(pb), [p0, p1]) = (&code.compiled, code.param_base, &code.params[..])
        else {
            return 0;
        };
        let Some(leaf) = lb.compiled().and_then(|b| b.leaf.as_deref()) else {
            return 0;
        };
        let (p0, p1) = (*p0, *p1);
        let cell = cv.captured.borrow();
        if cell.len() != pb as usize {
            return 0;
        }
        // The frame a general call builds: the captures at slots `0..pb`,
        // then the parameters.
        let value_at = |s: Sym, slot: u32| -> Option<&Value> {
            match slot.checked_sub(pb) {
                Some(0) => (s == p0).then_some(&*acc),
                Some(1) => (s == p1).then_some(&x0),
                Some(_) => None,
                None => cell.get(slot as usize).filter(|c| c.0 == s).map(|c| &c.1),
            }
        };
        let Some(t) = leaf.typed(&|s, slot| value_at(s, slot).and_then(kind_of)) else {
            return 0;
        };
        let mut r = t.init;
        let (mut ra, mut rx) = (None, None);
        let mut kx = Kind::I;
        for l in &t.loads[..] {
            match l.slot.checked_sub(pb) {
                Some(0) if l.s == p0 && l.kind == t.out => ra = Some(l.reg as usize & 15),
                Some(1) if l.s == p1 => (rx, kx) = (Some(l.reg as usize & 15), l.kind),
                None => match value_at(l.s, l.slot).and_then(|v| bits(v, l.kind)) {
                    Some(b) => r[l.reg as usize & 15] = b,
                    None => return 0,
                },
                _ => return 0,
            }
        }
        drop(cell);
        let Some(a) = bits(acc, t.out) else {
            return 0;
        };
        if self.vm_trace && !lb.fold_traced.replace(true) {
            eprintln!("vm: fold-leaf {}", lb.name);
        }
        let run = FoldRun { t, r, ra, rx, a };
        let (n, a) = match xs.view() {
            ElemsRef::Vals(v) => run.fold(v[from..].iter().map(|x| bits(x, kx))),
            ElemsRef::Ints(v) => run.fold(
                v[from..]
                    .iter()
                    .map(|&x| (kx == Kind::I).then_some(x as u64)),
            ),
            ElemsRef::Floats(v) => run.fold(
                v[from..]
                    .iter()
                    .map(|x| (kx == Kind::F).then_some(x.to_bits())),
            ),
            ElemsRef::Bools(v) => run.fold(
                v[from..]
                    .iter()
                    .map(|&x| (kx == Kind::B).then_some(x as u64)),
            ),
        };
        if n > 0 {
            *acc = scalar(a, t.out).value();
        }
        n
    }
}

/// The register state of a [`Interp::fold_leaf`] run.
struct FoldRun<'t> {
    t: &'t Typed,
    r: [u64; 16],
    ra: Option<usize>,
    rx: Option<usize>,
    a: u64,
}

impl FoldRun<'_> {
    /// Fold the elements' bits (`None` for an element not of the parameter's
    /// kind) into the accumulator, up to the first step that declines:
    /// how many were folded, and the accumulator's bits.
    #[inline(always)]
    fn fold(mut self, xs: impl Iterator<Item = Option<u64>>) -> (usize, u64) {
        let t = self.t;
        let mut n = 0;
        for x in xs {
            if let Some(rx) = self.rx {
                match x {
                    Some(b) => self.r[rx] = b,
                    None => break,
                }
            }
            if let Some(ra) = self.ra {
                self.r[ra] = self.a;
            }
            if exec(&t.code, &mut self.r, &mut NoMem).is_none() {
                break;
            }
            self.a = self.r[t.res as usize & 15];
            n += 1;
        }
        (n, self.a)
    }
}

/// R50 S13 test probes (spec §4 S13 "Test probes"): per-thread counters of
/// the bulk fills and counts that ran, by the packed kind of their array.
/// Test builds only; nothing else reads them.
#[cfg(test)]
pub(in crate::interp) mod probe {
    use super::Elems;
    use std::cell::Cell;

    /// Bulk runs on this thread, each indexed `[Bools, Ints, Floats]`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(in crate::interp) struct BulkRuns {
        pub(in crate::interp) fills: [u32; 3],
        pub(in crate::interp) counts: [u32; 3],
    }

    thread_local! {
        static RUNS: Cell<BulkRuns> = const {
            Cell::new(BulkRuns { fills: [0; 3], counts: [0; 3] })
        };
    }

    /// The counters so far on this thread.
    pub(in crate::interp) fn bulk_runs() -> BulkRuns {
        RUNS.get()
    }

    /// Record a bulk fill (`fill`) or count that ran over `items`, by its
    /// packed kind (nothing for a `Vals` array).
    pub(super) fn note(fill: bool, items: &Elems) {
        let k = match items.form() {
            "Bools" => 0,
            "Ints" => 1,
            "Floats" => 2,
            _ => return,
        };
        let mut r = RUNS.get();
        if fill {
            r.fills[k] += 1;
        } else {
            r.counts[k] += 1;
        }
        RUNS.set(r);
    }
}
