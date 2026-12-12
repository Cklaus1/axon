//! Wave F7: Optional `axon-metal` in-process `VerifiedSandbox` JIT tier for
//! straight-line leaf `PureFn` kernels (`#[cfg(feature = "metal-jit")]`).
//!
//! Preserves exact interpreter reference semantics (I-2):
//! - Uses conservative `i128` interval abstract interpretation at compile time
//!   to derive a mathematically sound `safe_abs_bound: i64` such that every
//!   intermediate `Add`/`Sub`/`Mul` is guaranteed never to overflow `i64`.
//! - Any call whose arguments fall outside `[-safe_abs_bound, safe_abs_bound]`
//!   (or any `PureFn` containing loops/branches/calls/div) returns `None` and
//!   bails out transparently to `purefn::run`, which handles exact checked
//!   overflow traps and recursion budgets identically to the tree-walker.

use axon_metal::ir::{
    MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, MetalType, PinSpec,
    RegClass, ScalarType, TargetArch,
};
use axon_metal::sandbox::{SandboxPolicy, VerifiedSandbox};

use super::purefn::{FIns, FOp};

#[allow(dead_code)]
pub(super) struct MetalPureTier {
    sandbox: VerifiedSandbox,
    fn_name: String,
    nparams: usize,
    safe_abs_bound: i64,
}

#[allow(dead_code)]
impl MetalPureTier {
    /// Attempt to lower a straight-line leaf `PureFn` (`1..=3` `i64` params)
    /// into a V1-V15 verified `VerifiedSandbox` native x86_64 kernel.
    pub(super) fn try_compile(name: &str, nparams: usize, code: &[FIns]) -> Option<Self> {
        if !(1..=3).contains(&nparams) || code.is_empty() {
            return None;
        }
        // Validate instruction set: straight-line arithmetic ending in `Ret`.
        for (idx, ins) in code.iter().enumerate() {
            let is_last = idx + 1 == code.len();
            match ins.op {
                FOp::LoadK
                | FOp::Mov
                | FOp::AddK
                | FOp::SubK
                | FOp::MulK
                | FOp::AddR
                | FOp::SubR
                | FOp::MulR => {
                    if is_last {
                        return None;
                    }
                }
                FOp::Ret => {
                    if !is_last {
                        return None;
                    }
                }
                _ => return None,
            }
        }

        let safe_abs_bound = compute_safe_bound(nparams, code)?;
        let module = lower_purefn_to_metal(name, nparams, code)?;
        let sandbox = VerifiedSandbox::compile(&module, &SandboxPolicy::default()).ok()?;

        Some(Self {
            sandbox,
            fn_name: name.to_string(),
            nparams,
            safe_abs_bound,
        })
    }

    /// Execute the compiled kernel when all arguments are statically proven
    /// overflow-free; otherwise return `None` to bail out to `purefn::run`.
    pub(super) fn call_checked(&self, args: &[i64]) -> Option<i64> {
        if args.len() != self.nparams {
            return None;
        }
        let bound = self.safe_abs_bound;
        if args.iter().any(|&a| a < -bound || a > bound) {
            return None;
        }
        match self.nparams {
            1 => self.sandbox.call_i64(&self.fn_name, args[0]).ok(),
            2 => self.sandbox.call_i64_2(&self.fn_name, args[0], args[1]).ok(),
            3 => self.sandbox.call_i64_3(&self.fn_name, args[0], args[1], args[2]).ok(),
            _ => None,
        }
    }

    pub(super) fn safe_abs_bound(&self) -> i64 {
        self.safe_abs_bound
    }

    pub(super) fn external_tools_invoked(&self) -> &[String] {
        &self.sandbox.emission.artifact.external_tools_invoked
    }
}

fn in_i64_range(lo: i128, hi: i128) -> bool {
    lo >= (i64::MIN as i128) && hi <= (i64::MAX as i128)
}

fn max_reg_index(nparams: usize, code: &[FIns]) -> usize {
    let mut max_r = nparams;
    for ins in code {
        max_r = max_r.max(ins.d as usize + 1).max(ins.a as usize + 1);
        if matches!(ins.op, FOp::AddR | FOp::SubR | FOp::MulR) {
            max_r = max_r.max(ins.b as usize + 1);
        }
    }
    max_r
}

/// Conservative `i128` interval abstract interpretation over candidate bounds.
/// Returns the largest symmetric input bound `B` for which every intermediate
/// `Add`/`Sub`/`Mul` result is guaranteed to fit strictly inside `[i64::MIN, i64::MAX]`.
fn compute_safe_bound(nparams: usize, code: &[FIns]) -> Option<i64> {
    const CANDIDATES: [i64; 6] = [1i64 << 30, 1i64 << 20, 1i64 << 14, 1i64 << 10, 1i64 << 6, 16];
    let nregs = max_reg_index(nparams, code);

    'cand: for &bound in &CANDIDATES {
        let mut intervals: Vec<Option<(i128, i128)>> = vec![None; nregs];
        for slot in intervals.iter_mut().take(nparams) {
            *slot = Some((-(bound as i128), bound as i128));
        }

        for ins in code {
            match ins.op {
                FOp::LoadK => {
                    let k = ins.k as i128;
                    intervals[ins.d as usize] = Some((k, k));
                }
                FOp::Mov => {
                    let Some(v) = intervals[ins.a as usize] else {
                        continue 'cand;
                    };
                    intervals[ins.d as usize] = Some(v);
                }
                FOp::AddK => {
                    let Some((lo, hi)) = intervals[ins.a as usize] else {
                        continue 'cand;
                    };
                    let k = ins.k as i128;
                    let (nlo, nhi) = (lo + k, hi + k);
                    if !in_i64_range(nlo, nhi) {
                        continue 'cand;
                    }
                    intervals[ins.d as usize] = Some((nlo, nhi));
                }
                FOp::SubK => {
                    let Some((lo, hi)) = intervals[ins.a as usize] else {
                        continue 'cand;
                    };
                    let k = ins.k as i128;
                    let (nlo, nhi) = (lo - k, hi - k);
                    if !in_i64_range(nlo, nhi) {
                        continue 'cand;
                    }
                    intervals[ins.d as usize] = Some((nlo, nhi));
                }
                FOp::MulK => {
                    let Some((lo, hi)) = intervals[ins.a as usize] else {
                        continue 'cand;
                    };
                    let k = ins.k as i128;
                    let p0 = lo.checked_mul(k);
                    let p1 = hi.checked_mul(k);
                    let (Some(p0), Some(p1)) = (p0, p1) else {
                        continue 'cand;
                    };
                    let (nlo, nhi) = (p0.min(p1), p0.max(p1));
                    if !in_i64_range(nlo, nhi) {
                        continue 'cand;
                    }
                    intervals[ins.d as usize] = Some((nlo, nhi));
                }
                FOp::AddR => {
                    let (Some((alo, ahi)), Some((blo, bhi))) =
                        (intervals[ins.a as usize], intervals[ins.b as usize])
                    else {
                        continue 'cand;
                    };
                    let (nlo, nhi) = (alo + blo, ahi + bhi);
                    if !in_i64_range(nlo, nhi) {
                        continue 'cand;
                    }
                    intervals[ins.d as usize] = Some((nlo, nhi));
                }
                FOp::SubR => {
                    let (Some((alo, ahi)), Some((blo, bhi))) =
                        (intervals[ins.a as usize], intervals[ins.b as usize])
                    else {
                        continue 'cand;
                    };
                    let (nlo, nhi) = (alo - bhi, ahi - blo);
                    if !in_i64_range(nlo, nhi) {
                        continue 'cand;
                    }
                    intervals[ins.d as usize] = Some((nlo, nhi));
                }
                FOp::MulR => {
                    let (Some((alo, ahi)), Some((blo, bhi))) =
                        (intervals[ins.a as usize], intervals[ins.b as usize])
                    else {
                        continue 'cand;
                    };
                    let corners = [
                        alo.checked_mul(blo),
                        alo.checked_mul(bhi),
                        ahi.checked_mul(blo),
                        ahi.checked_mul(bhi),
                    ];
                    let mut nlo = i128::MAX;
                    let mut nhi = i128::MIN;
                    for c in corners {
                        let Some(v) = c else {
                            continue 'cand;
                        };
                        nlo = nlo.min(v);
                        nhi = nhi.max(v);
                    }
                    if !in_i64_range(nlo, nhi) {
                        continue 'cand;
                    }
                    intervals[ins.d as usize] = Some((nlo, nhi));
                }
                FOp::Ret => {
                    if intervals[ins.a as usize].is_none() {
                        continue 'cand;
                    }
                }
                _ => return None,
            }
        }
        return Some(bound);
    }
    None
}

fn lower_purefn_to_metal(name: &str, nparams: usize, code: &[FIns]) -> Option<MetalModule> {
    const SYSV_REGS: [&str; 3] = ["rdi", "rsi", "rdx"];
    let i64_ty = MetalType::Scalar(ScalarType::I64);
    let nregs = max_reg_index(nparams, code);

    let mut params = Vec::with_capacity(nparams);
    let mut reg_ssa: Vec<Option<String>> = vec![None; nregs];
    for (idx, pin_reg) in SYSV_REGS.iter().take(nparams).enumerate() {
        let pname = format!("p{idx}");
        params.push(MetalParam {
            name: pname.clone(),
            ty: i64_ty.clone(),
            class: RegClass::Gp,
            pin: Some(PinSpec::Reg((*pin_reg).to_string())),
        });
        reg_ssa[idx] = Some(pname);
    }

    let mut body: Vec<MetalNode> = Vec::with_capacity(code.len() * 2);
    let mut seq = 0usize;
    let mut fresh = |prefix: &str| {
        let id = format!("{prefix}_{seq}");
        seq += 1;
        id
    };

    for ins in code {
        match ins.op {
            FOp::LoadK => {
                let id = fresh("k");
                body.push(
                    MetalNode::new(&id, MetalOp::IntConst { value: ins.k })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                reg_ssa[ins.d as usize] = Some(id);
            }
            FOp::Mov => {
                let src = reg_ssa[ins.a as usize].clone()?;
                reg_ssa[ins.d as usize] = Some(src);
            }
            FOp::AddK => {
                let lhs = reg_ssa[ins.a as usize].clone()?;
                let kid = fresh("k");
                body.push(
                    MetalNode::new(&kid, MetalOp::IntConst { value: ins.k })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                let out = fresh("v");
                body.push(
                    MetalNode::new(&out, MetalOp::Add { lhs, rhs: kid })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                reg_ssa[ins.d as usize] = Some(out);
            }
            FOp::SubK => {
                let lhs = reg_ssa[ins.a as usize].clone()?;
                let kid = fresh("k");
                body.push(
                    MetalNode::new(&kid, MetalOp::IntConst { value: ins.k })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                let out = fresh("v");
                body.push(
                    MetalNode::new(&out, MetalOp::Sub { lhs, rhs: kid })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                reg_ssa[ins.d as usize] = Some(out);
            }
            FOp::MulK => {
                let lhs = reg_ssa[ins.a as usize].clone()?;
                let kid = fresh("k");
                body.push(
                    MetalNode::new(&kid, MetalOp::IntConst { value: ins.k })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                let out = fresh("v");
                body.push(
                    MetalNode::new(&out, MetalOp::Mul { lhs, rhs: kid })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                reg_ssa[ins.d as usize] = Some(out);
            }
            FOp::AddR => {
                let lhs = reg_ssa[ins.a as usize].clone()?;
                let rhs = reg_ssa[ins.b as usize].clone()?;
                let out = fresh("v");
                body.push(
                    MetalNode::new(&out, MetalOp::Add { lhs, rhs })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                reg_ssa[ins.d as usize] = Some(out);
            }
            FOp::SubR => {
                let lhs = reg_ssa[ins.a as usize].clone()?;
                let rhs = reg_ssa[ins.b as usize].clone()?;
                let out = fresh("v");
                body.push(
                    MetalNode::new(&out, MetalOp::Sub { lhs, rhs })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                reg_ssa[ins.d as usize] = Some(out);
            }
            FOp::MulR => {
                let lhs = reg_ssa[ins.a as usize].clone()?;
                let rhs = reg_ssa[ins.b as usize].clone()?;
                let out = fresh("v");
                body.push(
                    MetalNode::new(&out, MetalOp::Mul { lhs, rhs })
                        .with_ty(i64_ty.clone(), RegClass::Gp),
                );
                reg_ssa[ins.d as usize] = Some(out);
            }
            FOp::Ret => {
                let ret_v = reg_ssa[ins.a as usize].clone()?;
                body.push(MetalNode::new("ret", MetalOp::Return { value: Some(ret_v) }));
            }
            _ => return None,
        }
    }

    let mut module = MetalModule::new(format!("axon_core_tier_{name}"));
    module.kernels.push(MetalKernel {
        name: name.to_string(),
        is_kernel: false,
        target: TargetArch::X86_64,
        abi: MetalAbi::SysV64,
        wave_size: 1,
        features: vec![],
        refines: None,
        fast_math: false,
        domain: None,
        constant_time: false,
        machine: None,
        no_frame: true,
        vgpr_limit: None,
        sgpr_limit: None,
        lds_bytes: 0,
        tmem_bytes: 0,
        params,
        ret_type: i64_ty,
        body,
    });
    Some(module)
}

/// Wave W2 (live auto-tiering): run `src`'s `main` on the VM engine and
/// return its value plus the interp (the test reads the promotion counters
/// off `interp.pure_slots` afterwards).
#[cfg(all(test, feature = "metal-jit"))]
fn run_main_live(src: &'static str) -> (crate::interp::Value, crate::interp::Interp<'static>) {
    let parsed = crate::parse_source(src).expect("parses");
    let prog: &'static crate::ast::Program = Box::leak(Box::new(parsed));
    let interp = crate::interp::Interp::build(prog).expect("unsealed build");
    let got = run_main_on(&interp);
    (got, interp)
}

#[cfg(all(test, feature = "metal-jit"))]
fn run_main_on(interp: &crate::interp::Interp<'_>) -> crate::interp::Value {
    let main = &interp.fn_table[interp
        .fn_table
        .iter()
        .position(|e| e.def.name == "main")
        .expect("main is in the fn table")];
    interp.call_fn_entry(main, Vec::new()).expect("main runs")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ins(op: FOp, d: u8, a: u8, b: u8, k: i64) -> FIns {
        FIns { op, d, a, b, t: 0, k }
    }

    #[test]
    fn test_wave_f7_metal_pure_tier_parity_and_overflow_bailout() {
        // f(a, b, c) = (a * b) + c - 7
        let code = [
            ins(FOp::MulR, 3, 0, 1, 0),
            ins(FOp::AddR, 4, 3, 2, 0),
            ins(FOp::SubK, 5, 4, 0, 7),
            ins(FOp::Ret, 0, 5, 0, 0),
        ];

        let tier = MetalPureTier::try_compile("fma_sub7", 3, &code)
            .expect("straight-line 3-arg PureFn must compile via VerifiedSandbox");
        assert!(tier.external_tools_invoked().is_empty());
        assert!(tier.safe_abs_bound() >= (1i64 << 20));

        // Exhaustive parity across 125 (a, b, c) triples -> WrongAcc == 0
        let samples = [-10_000i64, -7, 0, 13, 50_000];
        let mut wrong_acc = 0usize;
        for &a in &samples {
            for &b in &samples {
                for &c in &samples {
                    let want = a.checked_mul(b).unwrap().checked_add(c).unwrap().checked_sub(7).unwrap();
                    let got = tier.call_checked(&[a, b, c]).expect("in-range call must succeed");
                    if got != want {
                        wrong_acc += 1;
                    }
                }
            }
        }
        assert_eq!(wrong_acc, 0, "MetalPureTier must match checked i64 semantics with WrongAcc == 0");

        // Overflow-prone inputs must cleanly bail out (`None`) to interpreter `purefn::run`
        assert!(tier.call_checked(&[i64::MAX, 2, 0]).is_none());
        assert!(tier.call_checked(&[i64::MIN, 1, 0]).is_none());
        assert!(tier.call_checked(&[1, 2]).is_none(), "wrong arity must bail out");

        // Unsupported control-flow ops must decline compilation cleanly
        let looping = [
            ins(FOp::Jmp, 0, 0, 0, 0),
            ins(FOp::Ret, 0, 0, 0, 0),
        ];
        assert!(MetalPureTier::try_compile("looping", 1, &looping).is_none());
    }

    /// Wave W2: live `PureSlot` hot-call auto-tiering end-to-end through the
    /// real Axon interpreter — promotion fires past the 64-call threshold,
    /// `metal_hits` proves it, and an overflow-prone argument bails out to
    /// the tree-walker with the exact panic (never silent wraparound).
    #[test]
    #[cfg(feature = "metal-jit")]
    fn test_wave_w2_live_purefn_auto_tiering_parity_and_overflow_bailout() {
        let src = "\
fn fma_sub(a: i64, b: i64, c: i64) -> i64 { a * b + c - 7 }
fn main() -> i64 {
    let s = 0
    let i = 0
    while i < 100 {
        s = s + fma_sub(3, 4, 5)
        i = i + 1
    }
    s
}
";
        let (got, interp) = run_main_live(src);
        let crate::interp::Value::Int(sum) = got else {
            panic!("main returned {got:?}");
        };
        // Calls 1..=63 run on the tree-walker pure code (counter only); the
        // tier compiles on call 64 and answers 64..=100.
        assert_eq!(sum, 1000, "live tier sum must match exact math");

        let fma = interp
            .fn_table
            .iter()
            .position(|e| e.def.name == "fma_sub")
            .expect("fma_sub is in the fn table");
        let slot = &interp.pure_slots[fma];
        assert!(
            (98..=100).contains(&slot.metal_calls.get()),
            "expected ~100 counted pure calls, got {}",
            slot.metal_calls.get()
        );
        assert!(
            slot.metal_hits.get() > 0,
            "live auto-tier promotion never fired (metal_hits == 0)"
        );

        // Overflow-prone argument: the tier declines, `run` traps exactly.
        let src2 = "\
fn fma_sub(a: i64, b: i64, c: i64) -> i64 { a * b + c - 7 }
fn main() -> i64 {
    let s = 0
    let i = 0
    while i < 70 {
        s = s + fma_sub(3, 4, 5)
        i = i + 1
    }
    s + fma_sub(9223372036854775807, 2, 0)
}
";
        let prog = crate::parse_source(src2).expect("parses");
        let interp2 = crate::interp::Interp::build(&prog).expect("unsealed build");
        let main2 = &interp2.fn_table[interp2
            .fn_table
            .iter()
            .position(|e| e.def.name == "main")
            .expect("main")];
        let err = interp2
            .call_fn_entry(main2, Vec::new())
            .err()
            .map(|e| format!("{e:?}"))
            .unwrap_or_else(|| panic!("overflowing call must error, not wrap"));
        assert!(
            err.contains("overflow") || err.contains("arith"),
            "must be the exact checked-overflow panic, got {err}"
        );
    }
}
