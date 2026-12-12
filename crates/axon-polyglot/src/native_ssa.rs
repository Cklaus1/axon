//! Passes 1, 4, and 5 for Zero-LLVM 99%-of-LLVM Parity:
//!   - Pass 1: Flat SSA CFG (`SsaFunction`, `SsaBlock`, `SsaInst`, `VReg`, `Phi`) +
//!     GVN (Global Value Numbering) + DCE + Poletto–Sarkar Live-Range Interval Linear-Scan
//!     Register Allocation with physical register reuse across disjoint variable lifetimes.
//!   - Pass 4: General Multi-Statement Call-Site Inliner (`<= 40` stmts) +
//!     IPSCCP Interprocedural Constant-Argument Function Specialization.
//!   - Pass 5: Pure-Rust E-Graph Equality Saturation (`ExprEGraph`) with x86-64 cycle-cost
//!     extraction + Interleaved Hardware ABBA JIT Superoptimizer (`WrongAcc == 0` gated).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::ir::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, Stmt, UnaryOp};
use crate::native_x86_64::{compile_module_to_x86_64, NativeJitModule};

// ============================================================================
// Pass 1: Flat SSA CFG + GVN + DCE + Interval Live-Range Linear-Scan RegAlloc
// ============================================================================

pub type BlockId = usize;
pub type VReg = u32;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SsaRhs {
    Param(usize),
    IntConst(i64),
    FloatConst(u64),
    BoolConst(bool),
    Copy(VReg),
    Unary(UnaryOp, VReg),
    Bin(BinOp, VReg, VReg),
    Select(VReg, VReg, VReg),
    Load { base: VReg, index: VReg },
    Call { callee: String, args: Vec<VReg> },
    Phi(Vec<(BlockId, VReg)>),
}

#[derive(Debug, Clone)]
pub struct SsaInst {
    pub dst: Option<VReg>,
    pub ty: PolyType,
    pub rhs: SsaRhs,
    pub side_effect: bool,
}

#[derive(Debug, Clone)]
pub enum SsaTerm {
    Jump(BlockId),
    Branch { cond: VReg, then_bb: BlockId, else_bb: BlockId },
    Return(Option<VReg>),
}

#[derive(Debug, Clone)]
pub struct SsaBlock {
    pub id: BlockId,
    pub insts: Vec<SsaInst>,
    pub term: SsaTerm,
}

#[derive(Debug, Clone)]
pub struct SsaFunction {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_type: PolyType,
    pub blocks: Vec<SsaBlock>,
    pub next_vreg: VReg,
}

/// Lower a structured `PolyFunction` into flat SSA CFG (`SsaFunction`) for GVN/DCE/analysis.
pub fn lower_poly_to_ssa(func: &PolyFunction) -> SsaFunction {
    let mut b = SsaBuilder {
        blocks: vec![SsaBlock {
            id: 0,
            insts: Vec::new(),
            term: SsaTerm::Return(None),
        }],
        cur_bb: 0,
        next_vreg: 0,
        env: HashMap::new(),
        tys: HashMap::new(),
    };
    for (idx, p) in func.params.iter().enumerate() {
        let v = b.fresh_vreg();
        b.emit(Some(v), p.ty, SsaRhs::Param(idx), false);
        b.env.insert(p.name.clone(), v);
        b.tys.insert(v, p.ty);
    }
    b.lower_stmts(&func.body);
    SsaFunction {
        name: func.name.clone(),
        params: func.params.clone(),
        ret_type: func.ret_type,
        blocks: b.blocks,
        next_vreg: b.next_vreg,
    }
}

struct SsaBuilder {
    blocks: Vec<SsaBlock>,
    cur_bb: BlockId,
    next_vreg: VReg,
    env: HashMap<String, VReg>,
    tys: HashMap<VReg, PolyType>,
}

impl SsaBuilder {
    fn fresh_vreg(&mut self) -> VReg {
        let v = self.next_vreg;
        self.next_vreg += 1;
        v
    }

    fn new_block(&mut self) -> BlockId {
        let id = self.blocks.len();
        self.blocks.push(SsaBlock {
            id,
            insts: Vec::new(),
            term: SsaTerm::Return(None),
        });
        id
    }

    fn emit(&mut self, dst: Option<VReg>, ty: PolyType, rhs: SsaRhs, side_effect: bool) {
        if let Some(v) = dst {
            self.tys.insert(v, ty);
        }
        self.blocks[self.cur_bb].insts.push(SsaInst {
            dst,
            ty,
            rhs,
            side_effect,
        });
    }

    fn lower_stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match s {
                Stmt::VarDecl { name, ty, init } => {
                    let (v, et) = self.lower_expr(init);
                    let ft = ty.unwrap_or(et);
                    self.tys.insert(v, ft);
                    self.env.insert(name.clone(), v);
                }
                Stmt::Assign { name, value } => {
                    let (v, et) = self.lower_expr(value);
                    self.tys.insert(v, et);
                    self.env.insert(name.clone(), v);
                }
                Stmt::IndexAssign { array, index, value } => {
                    let base = *self.env.get(array).unwrap_or(&0);
                    let (iv, _) = self.lower_expr(index);
                    let (vv, vt) = self.lower_expr(value);
                    self.emit(
                        None,
                        vt,
                        SsaRhs::Call {
                            callee: "__store_idx".into(),
                            args: vec![base, iv, vv],
                        },
                        true,
                    );
                }
                Stmt::If { cond, then_body, else_body } => {
                    let (cv, _) = self.lower_expr(cond);
                    let then_bb = self.new_block();
                    let else_bb = self.new_block();
                    let merge_bb = self.new_block();
                    self.blocks[self.cur_bb].term = SsaTerm::Branch {
                        cond: cv,
                        then_bb,
                        else_bb,
                    };
                    let pre_env = self.env.clone();

                    self.cur_bb = then_bb;
                    self.lower_stmts(then_body);
                    let then_end = self.cur_bb;
                    let then_env = self.env.clone();
                    if matches!(self.blocks[then_end].term, SsaTerm::Return(None)) {
                        self.blocks[then_end].term = SsaTerm::Jump(merge_bb);
                    }

                    self.env = pre_env.clone();
                    self.cur_bb = else_bb;
                    self.lower_stmts(else_body);
                    let else_end = self.cur_bb;
                    let else_env = self.env.clone();
                    if matches!(self.blocks[else_end].term, SsaTerm::Return(None)) {
                        self.blocks[else_end].term = SsaTerm::Jump(merge_bb);
                    }

                    self.cur_bb = merge_bb;
                    self.env = pre_env;
                    // Insert SSA Phi nodes for any variable mutated on either branch
                    let mut keys: Vec<String> = then_env
                        .keys()
                        .chain(else_env.keys())
                        .cloned()
                        .collect();
                    keys.sort();
                    keys.dedup();
                    for k in keys {
                        let tv = then_env.get(&k).copied();
                        let ev = else_env.get(&k).copied();
                        if tv != ev {
                            if let (Some(a), Some(b)) = (tv, ev) {
                                let p = self.fresh_vreg();
                                let ty = self.tys.get(&a).copied().unwrap_or(PolyType::I64);
                                self.emit(
                                    Some(p),
                                    ty,
                                    SsaRhs::Phi(vec![(then_end, a), (else_end, b)]),
                                    false,
                                );
                                self.env.insert(k, p);
                            }
                        }
                    }
                }
                Stmt::While { cond, body } => {
                    let head_bb = self.new_block();
                    let body_bb = self.new_block();
                    let exit_bb = self.new_block();
                    let pre_bb = self.cur_bb;
                    self.blocks[pre_bb].term = SsaTerm::Jump(head_bb);

                    // Insert loop-header Phi nodes for every live variable mutated in `body`
                    let mut mutated = HashSet::new();
                    collect_mutated_in_stmts(body, &mut mutated);
                    let mut phi_names: Vec<String> = mutated
                        .into_iter()
                        .filter(|k| self.env.contains_key(k))
                        .collect();
                    phi_names.sort();

                    self.cur_bb = head_bb;
                    let mut phi_slots: Vec<(String, usize)> = Vec::with_capacity(phi_names.len());
                    for k in &phi_names {
                        let pre_v = self.env[k];
                        let ty = self.tys.get(&pre_v).copied().unwrap_or(PolyType::I64);
                        let phi_v = self.fresh_vreg();
                        let inst_idx = self.blocks[head_bb].insts.len();
                        self.emit(Some(phi_v), ty, SsaRhs::Phi(vec![(pre_bb, pre_v)]), false);
                        self.tys.insert(phi_v, ty);
                        self.env.insert(k.clone(), phi_v);
                        phi_slots.push((k.clone(), inst_idx));
                    }
                    let head_env = self.env.clone();

                    let (cv, _) = self.lower_expr(cond);
                    self.blocks[head_bb].term = SsaTerm::Branch {
                        cond: cv,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    };

                    self.cur_bb = body_bb;
                    self.lower_stmts(body);
                    let back_bb = self.cur_bb;
                    if matches!(self.blocks[back_bb].term, SsaTerm::Return(None)) {
                        self.blocks[back_bb].term = SsaTerm::Jump(head_bb);
                        for (k, inst_idx) in phi_slots {
                            if let Some(&back_v) = self.env.get(&k) {
                                if let SsaRhs::Phi(ref mut entries) = self.blocks[head_bb].insts[inst_idx].rhs {
                                    entries.push((back_bb, back_v));
                                }
                            }
                        }
                    }
                    self.cur_bb = exit_bb;
                    self.env = head_env;
                }
                Stmt::ForRange { var, start, end, step, body } => {
                    let (sv, _) = self.lower_expr(start);
                    let (ev, _) = self.lower_expr(end);
                    let step_v = if let Some(st_e) = step {
                        self.lower_expr(st_e).0
                    } else {
                        let one = self.fresh_vreg();
                        self.emit(Some(one), PolyType::I64, SsaRhs::IntConst(1), false);
                        one
                    };
                    self.env.insert(var.clone(), sv);
                    self.tys.insert(sv, PolyType::I64);

                    let head_bb = self.new_block();
                    let body_bb = self.new_block();
                    let exit_bb = self.new_block();
                    let pre_bb = self.cur_bb;
                    self.blocks[pre_bb].term = SsaTerm::Jump(head_bb);

                    // Insert loop-header Phi nodes for induction var + every live mutated local
                    let mut mutated = HashSet::new();
                    mutated.insert(var.clone());
                    collect_mutated_in_stmts(body, &mut mutated);
                    let mut phi_names: Vec<String> = mutated
                        .into_iter()
                        .filter(|k| self.env.contains_key(k))
                        .collect();
                    phi_names.sort();

                    self.cur_bb = head_bb;
                    let mut phi_slots: Vec<(String, usize)> = Vec::with_capacity(phi_names.len());
                    for k in &phi_names {
                        let pre_v = self.env[k];
                        let ty = self.tys.get(&pre_v).copied().unwrap_or(PolyType::I64);
                        let phi_v = self.fresh_vreg();
                        let inst_idx = self.blocks[head_bb].insts.len();
                        self.emit(Some(phi_v), ty, SsaRhs::Phi(vec![(pre_bb, pre_v)]), false);
                        self.tys.insert(phi_v, ty);
                        self.env.insert(k.clone(), phi_v);
                        phi_slots.push((k.clone(), inst_idx));
                    }
                    let head_env = self.env.clone();

                    let cmp_v = self.fresh_vreg();
                    let cur_i = self.env[var];
                    // Pick the loop-guard direction from the step constant: positive -> `i < end`,
                    // negative -> `i > end` (descending countdown). Without this the header would
                    // compare `Lt` unconditionally and a negative step would exit on the first
                    // iteration (SSA lowering would miscompile descending ForRange loops).
                    let cmp_op = match step {
                        Some(Expr::IntLit { value }) if *value < 0 => BinOp::Gt,
                        Some(Expr::UnaryOp {
                            op: UnaryOp::Neg,
                            expr,
                        }) if matches!(expr.as_ref(), Expr::IntLit { value } if *value > 0) =>
                        {
                            BinOp::Gt
                        }
                        _ => BinOp::Lt,
                    };
                    self.emit(Some(cmp_v), PolyType::Bool, SsaRhs::Bin(cmp_op, cur_i, ev), false);
                    self.blocks[head_bb].term = SsaTerm::Branch {
                        cond: cmp_v,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    };

                    self.cur_bb = body_bb;
                    self.lower_stmts(body);
                    let back_bb = self.cur_bb;
                    if matches!(self.blocks[back_bb].term, SsaTerm::Return(None)) {
                        // Emit induction variable step update `var = var + step` before back-edge
                        let cur_var_v = self.env[var];
                        let next_var_v = self.fresh_vreg();
                        self.emit(
                            Some(next_var_v),
                            PolyType::I64,
                            SsaRhs::Bin(BinOp::Add, cur_var_v, step_v),
                            false,
                        );
                        self.tys.insert(next_var_v, PolyType::I64);
                        self.env.insert(var.clone(), next_var_v);
                        self.blocks[back_bb].term = SsaTerm::Jump(head_bb);
                        for (k, inst_idx) in phi_slots {
                            if let Some(&back_v) = self.env.get(&k) {
                                if let SsaRhs::Phi(ref mut entries) = self.blocks[head_bb].insts[inst_idx].rhs {
                                    entries.push((back_bb, back_v));
                                }
                            }
                        }
                    }
                    self.cur_bb = exit_bb;
                    self.env = head_env;
                }
                Stmt::Return { value } => {
                    let rv = value.as_ref().map(|e| self.lower_expr(e).0);
                    self.blocks[self.cur_bb].term = SsaTerm::Return(rv);
                    break;
                }
                Stmt::ExprStmt { expr } => {
                    let _ = self.lower_expr(expr);
                }
                _ => {}
            }
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> (VReg, PolyType) {
        match expr {
            Expr::IntLit { value } => {
                let v = self.fresh_vreg();
                self.emit(Some(v), PolyType::I64, SsaRhs::IntConst(*value), false);
                (v, PolyType::I64)
            }
            Expr::FloatLit { value } => {
                let v = self.fresh_vreg();
                self.emit(Some(v), PolyType::F64, SsaRhs::FloatConst(value.to_bits()), false);
                (v, PolyType::F64)
            }
            Expr::BoolLit { value } => {
                let v = self.fresh_vreg();
                self.emit(Some(v), PolyType::Bool, SsaRhs::BoolConst(*value), false);
                (v, PolyType::Bool)
            }
            Expr::Var { name } => {
                if let Some(&v) = self.env.get(name) {
                    let ty = self.tys.get(&v).copied().unwrap_or(PolyType::I64);
                    (v, ty)
                } else {
                    let v = self.fresh_vreg();
                    self.emit(Some(v), PolyType::I64, SsaRhs::IntConst(0), false);
                    (v, PolyType::I64)
                }
            }
            Expr::UnaryOp { op, expr } => {
                let (iv, it) = self.lower_expr(expr);
                let v = self.fresh_vreg();
                let rt = if *op == UnaryOp::Not { PolyType::Bool } else { it };
                self.emit(Some(v), rt, SsaRhs::Unary(*op, iv), false);
                (v, rt)
            }
            Expr::BinOp { op, lhs, rhs } => {
                let (lv, lt) = self.lower_expr(lhs);
                let (rv, rt) = self.lower_expr(rhs);
                let v = self.fresh_vreg();
                let out_ty = if op.is_comparison() || op.is_logical() {
                    PolyType::Bool
                } else if lt.is_float() || rt.is_float() {
                    PolyType::F64
                } else {
                    PolyType::I64
                };
                self.emit(Some(v), out_ty, SsaRhs::Bin(*op, lv, rv), false);
                (v, out_ty)
            }
            Expr::Select { cond, then_expr, else_expr } => {
                let (cv, _) = self.lower_expr(cond);
                let (tv, tt) = self.lower_expr(then_expr);
                let (ev, _) = self.lower_expr(else_expr);
                let v = self.fresh_vreg();
                self.emit(Some(v), tt, SsaRhs::Select(cv, tv, ev), false);
                (v, tt)
            }
            Expr::Index { base, index } => {
                let (bv, bt) = self.lower_expr(base);
                let (iv, _) = self.lower_expr(index);
                let v = self.fresh_vreg();
                let et = bt.elem_type().unwrap_or(PolyType::I64);
                self.emit(Some(v), et, SsaRhs::Load { base: bv, index: iv }, false);
                (v, et)
            }
            Expr::Call { callee, args } => {
                let avs: Vec<VReg> = args.iter().map(|a| self.lower_expr(a).0).collect();
                let v = self.fresh_vreg();
                self.emit(
                    Some(v),
                    PolyType::I64,
                    SsaRhs::Call { callee: callee.clone(), args: avs },
                    true,
                );
                (v, PolyType::I64)
            }
            _ => {
                let v = self.fresh_vreg();
                self.emit(Some(v), PolyType::I64, SsaRhs::IntConst(0), false);
                (v, PolyType::I64)
            }
        }
    }
}

fn collect_mutated_in_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::VarDecl { name, .. } | Stmt::Assign { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::If { then_body, else_body, .. } => {
                collect_mutated_in_stmts(then_body, out);
                collect_mutated_in_stmts(else_body, out);
            }
            Stmt::While { body, .. } => collect_mutated_in_stmts(body, out),
            Stmt::ForRange { var, body, .. } => {
                out.insert(var.clone());
                collect_mutated_in_stmts(body, out);
            }
            _ => {}
        }
    }
}

/// Compute immediate dominator tree children for `blocks` rooted at block 0.
///
/// Dominator sets are held in a flat contiguous `u64`-word bitset (`words = (n + 63) / 64`):
/// intersection is a word-wise `&=`, set cardinality is `count_ones()`, and the fixpoint
/// iteration performs zero per-iteration heap allocations.
fn compute_dom_tree_children(blocks: &[SsaBlock]) -> Vec<Vec<BlockId>> {
    let n = blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for bb in blocks {
        match bb.term {
            SsaTerm::Jump(t) if t < n => preds[t].push(bb.id),
            SsaTerm::Branch { then_bb, else_bb, .. } => {
                if then_bb < n {
                    preds[then_bb].push(bb.id);
                }
                if else_bb < n && else_bb != then_bb {
                    preds[else_bb].push(bb.id);
                }
            }
            _ => {}
        }
    }

    // BFS reachability from entry block 0
    let mut reachable = vec![false; n];
    let mut queue = std::collections::VecDeque::new();
    reachable[0] = true;
    queue.push_back(0);
    while let Some(u) = queue.pop_front() {
        let succs: [Option<BlockId>; 2] = match blocks[u].term {
            SsaTerm::Jump(t) => [Some(t), None],
            SsaTerm::Branch { then_bb, else_bb, .. } => [Some(then_bb), Some(else_bb)],
            SsaTerm::Return(_) => [None, None],
        };
        for s in succs.into_iter().flatten() {
            if s < n && !reachable[s] {
                reachable[s] = true;
                queue.push_back(s);
            }
        }
    }

    // Iterative dominator sets as flat contiguous u64-word bitsets (zero per-iter heap allocs):
    // dom[0] = {0}, dom[b] = reachable universe initially (for reachable b > 0).
    let words = (n + 63) / 64;
    let mut all_reachable: Vec<u64> = vec![0; words];
    for (idx, &r) in reachable.iter().enumerate() {
        if r {
            all_reachable[idx / 64] |= 1u64 << (idx % 64);
        }
    }
    let mut dom: Vec<u64> = vec![0; n * words];
    dom[0] = 1;
    for b in 1..n {
        if reachable[b] {
            dom[b * words..(b + 1) * words].copy_from_slice(&all_reachable);
        }
    }
    let mut rpreds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for b in 1..n {
        if reachable[b] {
            rpreds[b] = preds[b].iter().copied().filter(|&p| reachable[p]).collect();
        }
    }

    let mut new_dom: Vec<u64> = vec![0; words];
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if !reachable[b] || rpreds[b].is_empty() {
                continue;
            }
            // new_dom = dom[rpreds[0]] ∩ dom[rpreds[1]] ∩ ... , then add b
            let p0 = rpreds[b][0];
            new_dom.copy_from_slice(&dom[p0 * words..(p0 + 1) * words]);
            for &p in &rpreds[b][1..] {
                let dp = &dom[p * words..(p + 1) * words];
                for (nw, &dw) in new_dom.iter_mut().zip(dp) {
                    *nw &= dw;
                }
            }
            new_dom[b / 64] |= 1u64 << (b % 64);
            let cur = &mut dom[b * words..(b + 1) * words];
            if cur != new_dom.as_slice() {
                cur.copy_from_slice(&new_dom);
                changed = true;
            }
        }
    }

    // Precompute |dom[d]| via hardware popcount (count_ones)
    let mut dom_len: Vec<u32> = vec![0; n];
    for b in 0..n {
        if reachable[b] {
            dom_len[b] = dom[b * words..(b + 1) * words]
                .iter()
                .map(|&w| w.count_ones())
                .sum();
        }
    }

    // Immediate dominator of b is the strict dominator d ∈ dom[b] (d != b) with |dom[d]| == |dom[b]| - 1
    let mut children: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for b in 1..n {
        if !reachable[b] {
            continue;
        }
        let target_len = dom_len[b].saturating_sub(1);
        let b_row = &dom[b * words..(b + 1) * words];
        let mut idom: Option<BlockId> = None;
        'outer: for (w_idx, &word_val) in b_row.iter().enumerate() {
            let mut w = word_val;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let d = w_idx * 64 + bit;
                if d != b && d < n && dom_len[d] == target_len {
                    idom = Some(d);
                    break 'outer;
                }
                w &= w - 1;
            }
        }
        if let Some(idom) = idom {
            children[idom].push(b);
        }
    }
    for ch in &mut children {
        ch.sort_unstable();
    }
    children
}

/// Dominator-scoped Global Value Numbering (GVN) + Copy Propagation + Dead Code Elimination (DCE)
/// on `SsaFunction`. Expressions are only reused in blocks strictly dominated by their definition.
/// Returns `(gvn_hits, dce_removed)`.
pub fn run_ssa_gvn_dce(func: &mut SsaFunction) -> (usize, usize) {
    let mut gvn_hits = 0usize;
    let mut alias: HashMap<VReg, VReg> = HashMap::new();

    fn resolve(v: VReg, alias: &HashMap<VReg, VReg>) -> VReg {
        let mut cur = v;
        while let Some(&next) = alias.get(&cur) {
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }

    fn dfs_gvn(
        bb_id: BlockId,
        blocks: &mut [SsaBlock],
        dom_children: &[Vec<BlockId>],
        val_map: &mut HashMap<SsaRhs, VReg>,
        alias: &mut HashMap<VReg, VReg>,
        gvn_hits: &mut usize,
    ) {
        let mut inserted_keys: Vec<SsaRhs> = Vec::new();
        {
            let bb = &mut blocks[bb_id];
            for inst in &mut bb.insts {
                let norm = match &inst.rhs {
                    SsaRhs::Copy(v) => SsaRhs::Copy(resolve(*v, alias)),
                    SsaRhs::Unary(op, v) => SsaRhs::Unary(*op, resolve(*v, alias)),
                    SsaRhs::Bin(op, l, r) => {
                        let mut a = resolve(*l, alias);
                        let mut b = resolve(*r, alias);
                        if matches!(
                            op,
                            BinOp::Add
                                | BinOp::Mul
                                | BinOp::BitAnd
                                | BinOp::BitOr
                                | BinOp::BitXor
                                | BinOp::Eq
                                | BinOp::Ne
                        ) && a > b
                        {
                            std::mem::swap(&mut a, &mut b);
                        }
                        SsaRhs::Bin(*op, a, b)
                    }
                    SsaRhs::Select(c, t, e) => SsaRhs::Select(
                        resolve(*c, alias),
                        resolve(*t, alias),
                        resolve(*e, alias),
                    ),
                    SsaRhs::Load { base, index } => SsaRhs::Load {
                        base: resolve(*base, alias),
                        index: resolve(*index, alias),
                    },
                    SsaRhs::Call { callee, args } => SsaRhs::Call {
                        callee: callee.clone(),
                        args: args.iter().map(|a| resolve(*a, alias)).collect(),
                    },
                    SsaRhs::Phi(entries) => SsaRhs::Phi(
                        entries.iter().map(|(b, v)| (*b, resolve(*v, alias))).collect(),
                    ),
                    other => other.clone(),
                };
                inst.rhs = norm.clone();

                if let Some(dst) = inst.dst {
                    if let SsaRhs::Copy(src) = norm {
                        alias.insert(dst, src);
                        *gvn_hits += 1;
                        continue;
                    }
                    if !inst.side_effect
                        && !matches!(
                            norm,
                            SsaRhs::Param(_) | SsaRhs::Phi(_) | SsaRhs::Load { .. } | SsaRhs::Call { .. }
                        )
                    {
                        if let Some(&prev) = val_map.get(&norm) {
                            alias.insert(dst, prev);
                            inst.rhs = SsaRhs::Copy(prev);
                            *gvn_hits += 1;
                        } else {
                            val_map.insert(norm.clone(), dst);
                            inserted_keys.push(norm);
                        }
                    }
                }
            }
            match &mut bb.term {
                SsaTerm::Branch { cond, .. } => *cond = resolve(*cond, alias),
                SsaTerm::Return(Some(v)) => *v = resolve(*v, alias),
                _ => {}
            }
        }
        for &child in &dom_children[bb_id] {
            dfs_gvn(child, blocks, dom_children, val_map, alias, gvn_hits);
        }
        // Pop keys introduced in this block so sibling non-dominated blocks cannot reuse them
        for k in inserted_keys {
            val_map.remove(&k);
        }
    }

    if !func.blocks.is_empty() {
        let dom_children = compute_dom_tree_children(&func.blocks);
        let mut val_map: HashMap<SsaRhs, VReg> = HashMap::new();
        dfs_gvn(0, &mut func.blocks, &dom_children, &mut val_map, &mut alias, &mut gvn_hits);
        // Second pass: resolve any back-edge Phi operands whose alias was discovered in loop bodies
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let SsaRhs::Phi(ref mut entries) = inst.rhs {
                    for (_, v) in entries.iter_mut() {
                        *v = resolve(*v, &alias);
                    }
                }
            }
        }
    }

    // Dead Code Elimination (mark-and-sweep from side-effecting insts and terminators)
    let mut used: HashSet<VReg> = HashSet::new();
    let mut def_uses: HashMap<VReg, Vec<VReg>> = HashMap::new();
    let mut worklist: Vec<VReg> = Vec::new();
    for bb in &func.blocks {
        match &bb.term {
            SsaTerm::Branch { cond, .. } => {
                if used.insert(*cond) {
                    worklist.push(*cond);
                }
            }
            SsaTerm::Return(Some(v)) => {
                if used.insert(*v) {
                    worklist.push(*v);
                }
            }
            _ => {}
        }
        for inst in &bb.insts {
            let mut ops = Vec::new();
            match &inst.rhs {
                SsaRhs::Copy(v) | SsaRhs::Unary(_, v) => ops.push(*v),
                SsaRhs::Bin(_, a, b) | SsaRhs::Load { base: a, index: b } => {
                    ops.push(*a);
                    ops.push(*b);
                }
                SsaRhs::Select(c, t, e) => ops.extend_from_slice(&[*c, *t, *e]),
                SsaRhs::Call { args, .. } => ops.extend_from_slice(args),
                SsaRhs::Phi(entries) => ops.extend(entries.iter().map(|(_, v)| *v)),
                _ => {}
            }
            if inst.side_effect {
                for &u in &ops {
                    if used.insert(u) {
                        worklist.push(u);
                    }
                }
            } else if let Some(d) = inst.dst {
                def_uses.insert(d, ops);
            }
        }
    }
    while let Some(v) = worklist.pop() {
        if let Some(ops) = def_uses.get(&v) {
            for &u in ops {
                if used.insert(u) {
                    worklist.push(u);
                }
            }
        }
    }

    let mut dce_removed = 0usize;
    for bb in &mut func.blocks {
        let before = bb.insts.len();
        bb.insts.retain(|inst| {
            inst.side_effect
                || matches!(inst.rhs, SsaRhs::Param(_))
                || inst.dst.map_or(false, |d| used.contains(&d))
        });
        dce_removed += before - bb.insts.len();
    }
    (gvn_hits, dce_removed)
}

/// Live interval `[start, end]` for a local variable across linearized statements (loop-extended).
#[derive(Debug, Clone)]
pub struct VarLiveInterval {
    pub name: String,
    pub start: usize,
    pub end: usize,
    pub weight: usize,
    pub is_float: bool,
}

fn record_expr_pos(
    expr: &Expr,
    pos: usize,
    weight: usize,
    ranges: &mut HashMap<String, (usize, usize, usize)>,
) {
    match expr {
        Expr::Var { name } => {
            ranges
                .entry(name.clone())
                .and_modify(|(s, e, w)| {
                    *s = (*s).min(pos);
                    *e = (*e).max(pos);
                    *w = w.saturating_add(weight);
                })
                .or_insert((pos, pos, weight));
        }
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => {
            record_expr_pos(expr, pos, weight, ranges);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            record_expr_pos(lhs, pos, weight, ranges);
            record_expr_pos(rhs, pos, weight, ranges);
        }
        Expr::Index { base, index } => {
            record_expr_pos(base, pos, weight, ranges);
            record_expr_pos(index, pos, weight, ranges);
        }
        Expr::Select { cond, then_expr, else_expr } => {
            record_expr_pos(cond, pos, weight, ranges);
            record_expr_pos(then_expr, pos, weight, ranges);
            record_expr_pos(else_expr, pos, weight, ranges);
        }
        Expr::Call { args, .. } => {
            for a in args {
                record_expr_pos(a, pos, weight, ranges);
            }
        }
        _ => {}
    }
}

fn scan_stmt_intervals(
    stmts: &[Stmt],
    pos: &mut usize,
    weight: usize,
    ranges: &mut HashMap<String, (usize, usize, usize)>,
) {
    for s in stmts {
        let p = *pos;
        *pos += 1;
        match s {
            Stmt::VarDecl { name, init, .. } => {
                record_expr_pos(init, p, weight, ranges);
                ranges
                    .entry(name.clone())
                    .and_modify(|(s, e, w)| {
                        *s = (*s).min(p);
                        *e = (*e).max(p);
                        *w = w.saturating_add(weight);
                    })
                    .or_insert((p, p, weight));
            }
            Stmt::Assign { name, value } => {
                record_expr_pos(value, p, weight, ranges);
                ranges
                    .entry(name.clone())
                    .and_modify(|(s, e, w)| {
                        *s = (*s).min(p);
                        *e = (*e).max(p);
                        *w = w.saturating_add(weight);
                    })
                    .or_insert((p, p, weight));
            }
            Stmt::IndexAssign { array, index, value } => {
                ranges
                    .entry(array.clone())
                    .and_modify(|(s, e, w)| {
                        *s = (*s).min(p);
                        *e = (*e).max(p);
                        *w = w.saturating_add(weight);
                    })
                    .or_insert((p, p, weight));
                record_expr_pos(index, p, weight, ranges);
                record_expr_pos(value, p, weight, ranges);
            }
            Stmt::If { cond, then_body, else_body } => {
                record_expr_pos(cond, p, weight, ranges);
                scan_stmt_intervals(then_body, pos, weight, ranges);
                scan_stmt_intervals(else_body, pos, weight, ranges);
            }
            Stmt::While { cond, body } => {
                let loop_start = p;
                let lw = weight.saturating_mul(10);
                record_expr_pos(cond, p, lw, ranges);
                scan_stmt_intervals(body, pos, lw, ranges);
                let loop_end = *pos;
                // Any variable live across the loop header must stay live through `loop_end`!
                for (_, (s, e, _)) in ranges.iter_mut() {
                    if *s <= loop_start && *e >= loop_start {
                        *e = (*e).max(loop_end);
                    }
                }
            }
            Stmt::ForRange { var, start, end, step, body } => {
                let loop_start = p;
                let lw = weight.saturating_mul(10);
                record_expr_pos(start, p, weight, ranges);
                record_expr_pos(end, p, lw, ranges);
                if let Some(st) = step {
                    record_expr_pos(st, p, lw, ranges);
                }
                ranges
                    .entry(var.clone())
                    .and_modify(|(s, e, w)| {
                        *s = (*s).min(p);
                        *e = (*e).max(p);
                        *w = w.saturating_add(lw * 2);
                    })
                    .or_insert((p, p, lw * 2));
                scan_stmt_intervals(body, pos, lw, ranges);
                let loop_end = *pos;
                for (_, (s, e, _)) in ranges.iter_mut() {
                    if *s <= loop_start && *e >= loop_start {
                        *e = (*e).max(loop_end);
                    }
                }
            }
            Stmt::Return { value } => {
                if let Some(v) = value {
                    record_expr_pos(v, p, weight, ranges);
                }
            }
            Stmt::ExprStmt { expr } => record_expr_pos(expr, p, weight, ranges),
            _ => {}
        }
    }
}

/// Poletto–Sarkar interval-based linear-scan register allocator with physical register reuse
/// across disjoint live ranges (e.g., two sequential loops in `arr-sum` or `matmul` share GP/XMM regs!).
pub fn allocate_intervals_reuse<R: Copy + Eq>(
    func: &PolyFunction,
    float_vars: &HashSet<String>,
    want_float: bool,
    min_weight: usize,
    pool: &[R],
) -> HashMap<String, R> {
    let mut ranges: HashMap<String, (usize, usize, usize)> = HashMap::new();
    for p in &func.params {
        ranges.insert(p.name.clone(), (0, 0, 1));
    }
    let mut pos = 1usize;
    scan_stmt_intervals(&func.body, &mut pos, 1, &mut ranges);

    let mut intervals: Vec<VarLiveInterval> = ranges
        .into_iter()
        .filter(|(name, (_, _, w))| float_vars.contains(name) == want_float && *w >= min_weight)
        .map(|(name, (start, end, weight))| VarLiveInterval {
            is_float: want_float,
            name,
            start,
            end,
            weight,
        })
        .collect();

    // Sort by start position ascending (tie-break by higher weight first)
    intervals.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| b.weight.cmp(&a.weight))
            .then_with(|| a.name.cmp(&b.name))
    });

    let mut assigned: HashMap<String, R> = HashMap::new();
    let mut active: Vec<(usize /* end */, usize /* weight */, String, R)> = Vec::new();
    let mut free_regs: Vec<R> = pool.iter().rev().copied().collect();

    for iv in intervals {
        // Expire intervals that ended strictly before `iv.start`, returning their physical register to the free pool!
        let mut i = 0;
        while i < active.len() {
            if active[i].0 < iv.start {
                let (_, _, _, reg) = active.remove(i);
                free_regs.push(reg);
            } else {
                i += 1;
            }
        }
        if let Some(reg) = free_regs.pop() {
            assigned.insert(iv.name.clone(), reg);
            active.push((iv.end, iv.weight, iv.name, reg));
        } else {
            // Pressure spill: if new interval has strictly higher loop weight than the lowest-weight active interval, evict it!
            if let Some((min_idx, _)) = active
                .iter()
                .enumerate()
                .min_by_key(|(_, a)| (a.1, std::cmp::Reverse(a.0)))
            {
                if iv.weight > active[min_idx].1 {
                    let (_, _, evicted_name, reg) = active.remove(min_idx);
                    assigned.remove(&evicted_name);
                    assigned.insert(iv.name.clone(), reg);
                    active.push((iv.end, iv.weight, iv.name, reg));
                }
            }
        }
    }
    assigned
}

// ============================================================================
// Pass 4: General Multi-Statement Call-Site Inliner (<= 40 stmts) + IPSCCP
// ============================================================================

fn count_stmts_recursive(stmts: &[Stmt]) -> usize {
    let mut n = 0;
    for s in stmts {
        n += 1;
        match s {
            Stmt::If { then_body, else_body, .. } => {
                n += count_stmts_recursive(then_body) + count_stmts_recursive(else_body);
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } => {
                n += count_stmts_recursive(body);
            }
            _ => {}
        }
    }
    n
}

fn stmts_call_fn(stmts: &[Stmt], target: &str) -> bool {
    fn expr_calls(e: &Expr, target: &str) -> bool {
        match e {
            Expr::Call { callee, args } => callee == target || args.iter().any(|a| expr_calls(a, target)),
            Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => expr_calls(expr, target),
            Expr::BinOp { lhs, rhs, .. } => expr_calls(lhs, target) || expr_calls(rhs, target),
            Expr::Select { cond, then_expr, else_expr } => {
                expr_calls(cond, target) || expr_calls(then_expr, target) || expr_calls(else_expr, target)
            }
            Expr::Index { base, index } => expr_calls(base, target) || expr_calls(index, target),
            _ => false,
        }
    }
    for s in stmts {
        let hit = match s {
            Stmt::VarDecl { init, .. } => expr_calls(init, target),
            Stmt::Assign { value, .. } => expr_calls(value, target),
            Stmt::IndexAssign { index, value, .. } => expr_calls(index, target) || expr_calls(value, target),
            Stmt::If { cond, then_body, else_body } => {
                expr_calls(cond, target) || stmts_call_fn(then_body, target) || stmts_call_fn(else_body, target)
            }
            Stmt::While { cond, body } => expr_calls(cond, target) || stmts_call_fn(body, target),
            Stmt::ForRange { start, end, step, body, .. } => {
                expr_calls(start, target)
                    || expr_calls(end, target)
                    || step.as_ref().map_or(false, |st| expr_calls(st, target))
                    || stmts_call_fn(body, target)
            }
            Stmt::Return { value } => value.as_ref().map_or(false, |v| expr_calls(v, target)),
            Stmt::ExprStmt { expr } => expr_calls(expr, target),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

fn count_returns_in_stmts(stmts: &[Stmt]) -> usize {
    let mut n = 0;
    for s in stmts {
        match s {
            Stmt::Return { .. } => n += 1,
            Stmt::If { then_body, else_body, .. } => {
                n += count_returns_in_stmts(then_body) + count_returns_in_stmts(else_body);
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } => {
                n += count_returns_in_stmts(body);
            }
            _ => {}
        }
    }
    n
}

fn rename_expr(expr: &Expr, map: &HashMap<String, String>) -> Expr {
    match expr {
        Expr::Var { name } => Expr::Var {
            name: map.get(name).cloned().unwrap_or_else(|| name.clone()),
        },
        Expr::UnaryOp { op, expr } => Expr::UnaryOp {
            op: *op,
            expr: Box::new(rename_expr(expr, map)),
        },
        Expr::BinOp { op, lhs, rhs } => Expr::BinOp {
            op: *op,
            lhs: Box::new(rename_expr(lhs, map)),
            rhs: Box::new(rename_expr(rhs, map)),
        },
        Expr::Select { cond, then_expr, else_expr } => Expr::Select {
            cond: Box::new(rename_expr(cond, map)),
            then_expr: Box::new(rename_expr(then_expr, map)),
            else_expr: Box::new(rename_expr(else_expr, map)),
        },
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(rename_expr(base, map)),
            index: Box::new(rename_expr(index, map)),
        },
        Expr::Cast { expr, target } => Expr::Cast {
            expr: Box::new(rename_expr(expr, map)),
            target: *target,
        },
        Expr::Call { callee, args } => Expr::Call {
            callee: callee.clone(),
            args: args.iter().map(|a| rename_expr(a, map)).collect(),
        },
        other => other.clone(),
    }
}

fn rename_stmts(stmts: &[Stmt], prefix: &str, map: &mut HashMap<String, String>) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            Stmt::VarDecl { name, ty, init } => {
                let ni = rename_expr(init, map);
                let fresh = format!("{prefix}_{name}");
                map.insert(name.clone(), fresh.clone());
                out.push(Stmt::VarDecl { name: fresh, ty: *ty, init: ni });
            }
            Stmt::Assign { name, value } => {
                let nv = rename_expr(value, map);
                let target = map
                    .entry(name.clone())
                    .or_insert_with(|| format!("{prefix}_{name}"))
                    .clone();
                out.push(Stmt::Assign { name: target, value: nv });
            }
            Stmt::IndexAssign { array, index, value } => {
                let arr = map.get(array).cloned().unwrap_or_else(|| array.clone());
                out.push(Stmt::IndexAssign {
                    array: arr,
                    index: rename_expr(index, map),
                    value: rename_expr(value, map),
                });
            }
            Stmt::If { cond, then_body, else_body } => {
                let cond_r = rename_expr(cond, map);
                let mut then_map = map.clone();
                let mut else_map = map.clone();
                let tb = rename_stmts(then_body, prefix, &mut then_map);
                let eb = rename_stmts(else_body, prefix, &mut else_map);
                // Merge any variables introduced inside either branch back into `map` so
                // subsequent reads after the `if` resolve to the alpha-renamed local.
                for (k, v) in then_map {
                    map.entry(k).or_insert(v);
                }
                for (k, v) in else_map {
                    map.entry(k).or_insert(v);
                }
                out.push(Stmt::If {
                    cond: cond_r,
                    then_body: tb,
                    else_body: eb,
                });
            }
            Stmt::While { cond, body } => out.push(Stmt::While {
                cond: rename_expr(cond, map),
                body: rename_stmts(body, prefix, map),
            }),
            Stmt::ForRange { var, start, end, step, body } => {
                let ns = rename_expr(start, map);
                let ne = rename_expr(end, map);
                let nst = step.as_ref().map(|e| rename_expr(e, map));
                let fresh = format!("{prefix}_{var}");
                map.insert(var.clone(), fresh.clone());
                out.push(Stmt::ForRange {
                    var: fresh,
                    start: ns,
                    end: ne,
                    step: nst,
                    body: rename_stmts(body, prefix, map),
                });
            }
            Stmt::Return { value } => out.push(Stmt::Return {
                value: value.as_ref().map(|e| rename_expr(e, map)),
            }),
            Stmt::ExprStmt { expr } => out.push(Stmt::ExprStmt {
                expr: rename_expr(expr, map),
            }),
            other => out.push(other.clone()),
        }
    }
    out
}

/// Pass 4a: Inline arbitrary non-recursive multi-statement callees (`<= max_stmts`, single terminal
/// return) at `VarDecl`, `Assign`, and `Return` call sites with alpha-renamed locals.
pub fn inline_small_callees_general(module: &mut PolyModule, max_stmts: usize, folds: &mut usize) {
    let mut candidates: HashMap<String, PolyFunction> = HashMap::new();
    for f in &module.functions {
        if f.params.iter().all(|p| !matches!(p.ty, PolyType::F32 | PolyType::I32 | PolyType::U32))
            && !matches!(f.ret_type, PolyType::F32 | PolyType::I32 | PolyType::U32)
            && count_stmts_recursive(&f.body) <= max_stmts
            && !stmts_call_fn(&f.body, &f.name)
            && count_returns_in_stmts(&f.body) == 1
            && matches!(f.body.last(), Some(Stmt::Return { value: Some(_) }))
        {
            candidates.insert(f.name.clone(), f.clone());
        }
    }
    if candidates.is_empty() {
        return;
    }

    let mut site_id = 0usize;
    for f in &mut module.functions {
        let fname = f.name.clone();
        f.body = inline_sites_in_stmts(&f.body, &fname, &candidates, &mut site_id, folds);
    }
}

fn expand_inline_call(
    callee_fn: &PolyFunction,
    args: &[Expr],
    site_id: usize,
) -> (Vec<Stmt>, Expr) {
    let prefix = format!("__inl{site_id}");
    let mut map: HashMap<String, String> = HashMap::new();
    let mut prefix_stmts = Vec::with_capacity(args.len() + callee_fn.body.len());
    for (p, a) in callee_fn.params.iter().zip(args.iter()) {
        let pname = format!("{prefix}_{}", p.name);
        map.insert(p.name.clone(), pname.clone());
        prefix_stmts.push(Stmt::VarDecl {
            name: pname,
            ty: Some(p.ty),
            init: a.clone(),
        });
    }
    let mut renamed = rename_stmts(&callee_fn.body, &prefix, &mut map);
    let ret_expr = match renamed.pop() {
        Some(Stmt::Return { value: Some(e) }) => e,
        _ => unreachable!(),
    };
    prefix_stmts.extend(renamed);
    (prefix_stmts, ret_expr)
}

fn inline_sites_in_stmts(
    stmts: &[Stmt],
    cur_fn: &str,
    cands: &HashMap<String, PolyFunction>,
    site_id: &mut usize,
    folds: &mut usize,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            Stmt::VarDecl { name, ty, init: Expr::Call { callee, args } }
                if callee != cur_fn && cands.contains_key(callee) && cands[callee].params.len() == args.len() =>
            {
                *site_id += 1;
                *folds += 1;
                let (pre, ret_e) = expand_inline_call(&cands[callee], args, *site_id);
                out.extend(pre);
                out.push(Stmt::VarDecl { name: name.clone(), ty: *ty, init: ret_e });
            }
            Stmt::Assign { name, value: Expr::Call { callee, args } }
                if callee != cur_fn && cands.contains_key(callee) && cands[callee].params.len() == args.len() =>
            {
                *site_id += 1;
                *folds += 1;
                let (pre, ret_e) = expand_inline_call(&cands[callee], args, *site_id);
                out.extend(pre);
                out.push(Stmt::Assign { name: name.clone(), value: ret_e });
            }
            Stmt::Return { value: Some(Expr::Call { callee, args }) }
                if callee != cur_fn && cands.contains_key(callee) && cands[callee].params.len() == args.len() =>
            {
                *site_id += 1;
                *folds += 1;
                let (pre, ret_e) = expand_inline_call(&cands[callee], args, *site_id);
                out.extend(pre);
                out.push(Stmt::Return { value: Some(ret_e) });
            }
            Stmt::If { cond, then_body, else_body } => out.push(Stmt::If {
                cond: cond.clone(),
                then_body: inline_sites_in_stmts(then_body, cur_fn, cands, site_id, folds),
                else_body: inline_sites_in_stmts(else_body, cur_fn, cands, site_id, folds),
            }),
            Stmt::While { cond, body } => out.push(Stmt::While {
                cond: cond.clone(),
                body: inline_sites_in_stmts(body, cur_fn, cands, site_id, folds),
            }),
            Stmt::ForRange { var, start, end, step, body } => out.push(Stmt::ForRange {
                var: var.clone(),
                start: start.clone(),
                end: end.clone(),
                step: step.clone(),
                body: inline_sites_in_stmts(body, cur_fn, cands, site_id, folds),
            }),
            other => out.push(other.clone()),
        }
    }
    out
}

/// Pass 4b: IPSCCP Constant-Argument Function Specialization.
/// When a non-recursive function `f(..., p_k, ...)` is invoked with constant `IntLit(c)` for an
/// `I64` param `p_k`, clones `f__ipsccp_k_c` with `p_k` bound to `c` (unlocking compile-time
/// constant folding and Granlund–Montgomery magic-multiplier division inside the clone!).
pub fn specialize_const_arg_calls(module: &mut PolyModule, folds: &mut usize) {
    let mut fn_map: HashMap<String, PolyFunction> = HashMap::new();
    for f in &module.functions {
        if !stmts_call_fn(&f.body, &f.name) && f.params.len() <= 6 {
            fn_map.insert(f.name.clone(), f.clone());
        }
    }
    let mut new_clones: BTreeMap<String, PolyFunction> = BTreeMap::new();

    fn rewrite_expr(
        expr: &mut Expr,
        cur_fn: &str,
        fn_map: &HashMap<String, PolyFunction>,
        clones: &mut BTreeMap<String, PolyFunction>,
        folds: &mut usize,
    ) {
        match expr {
            Expr::UnaryOp { expr: e, .. } | Expr::Cast { expr: e, .. } => {
                rewrite_expr(e, cur_fn, fn_map, clones, folds);
            }
            Expr::BinOp { lhs, rhs, .. } => {
                rewrite_expr(lhs, cur_fn, fn_map, clones, folds);
                rewrite_expr(rhs, cur_fn, fn_map, clones, folds);
            }
            Expr::Select { cond, then_expr, else_expr } => {
                rewrite_expr(cond, cur_fn, fn_map, clones, folds);
                rewrite_expr(then_expr, cur_fn, fn_map, clones, folds);
                rewrite_expr(else_expr, cur_fn, fn_map, clones, folds);
            }
            Expr::Index { base, index } => {
                rewrite_expr(base, cur_fn, fn_map, clones, folds);
                rewrite_expr(index, cur_fn, fn_map, clones, folds);
            }
            Expr::Call { callee, args } => {
                for a in args.iter_mut() {
                    rewrite_expr(a, cur_fn, fn_map, clones, folds);
                }
                if callee != cur_fn {
                    if let Some(target_fn) = fn_map.get(callee) {
                        if args.len() == target_fn.params.len() {
                            // Find constant I64 args
                            let const_idxs: Vec<(usize, i64)> = args
                                .iter()
                                .enumerate()
                                .filter_map(|(i, a)| match (a, target_fn.params[i].ty) {
                                    (Expr::IntLit { value }, PolyType::I64) => Some((i, *value)),
                                    _ => None,
                                })
                                .collect();
                            if !const_idxs.is_empty() && clones.len() < 16 {
                                let mut spec_name = format!("{callee}__ipsccp");
                                for &(i, v) in &const_idxs {
                                    spec_name.push_str(&format!("_p{i}_{}", if v < 0 { format!("m{}", v.unsigned_abs()) } else { v.to_string() }));
                                }
                                if !clones.contains_key(&spec_name) {
                                    let const_set: HashSet<usize> =
                                        const_idxs.iter().map(|(i, _)| *i).collect();
                                    let mut cloned = target_fn.clone();
                                    cloned.name = spec_name.clone();
                                    let mut pre = Vec::with_capacity(const_idxs.len());
                                    for &(i, v) in &const_idxs {
                                        pre.push(Stmt::VarDecl {
                                            name: target_fn.params[i].name.clone(),
                                            ty: Some(PolyType::I64),
                                            init: Expr::IntLit { value: v },
                                        });
                                    }
                                    cloned.params = target_fn
                                        .params
                                        .iter()
                                        .enumerate()
                                        .filter(|(i, _)| !const_set.contains(i))
                                        .map(|(_, p)| p.clone())
                                        .collect();
                                    pre.extend(cloned.body);
                                    cloned.body = pre;
                                    clones.insert(spec_name.clone(), cloned);
                                }
                                let const_set: HashSet<usize> =
                                    const_idxs.iter().map(|(i, _)| *i).collect();
                                let new_args: Vec<Expr> = args
                                    .iter()
                                    .enumerate()
                                    .filter(|(i, _)| !const_set.contains(i))
                                    .map(|(_, a)| a.clone())
                                    .collect();
                                *callee = spec_name;
                                *args = new_args;
                                *folds += 1;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn rewrite_stmts(
        stmts: &mut [Stmt],
        cur_fn: &str,
        fn_map: &HashMap<String, PolyFunction>,
        clones: &mut BTreeMap<String, PolyFunction>,
        folds: &mut usize,
    ) {
        for s in stmts.iter_mut() {
            match s {
                Stmt::VarDecl { init, .. } => rewrite_expr(init, cur_fn, fn_map, clones, folds),
                Stmt::Assign { value, .. } => rewrite_expr(value, cur_fn, fn_map, clones, folds),
                Stmt::IndexAssign { index, value, .. } => {
                    rewrite_expr(index, cur_fn, fn_map, clones, folds);
                    rewrite_expr(value, cur_fn, fn_map, clones, folds);
                }
                Stmt::If { cond, then_body, else_body } => {
                    rewrite_expr(cond, cur_fn, fn_map, clones, folds);
                    rewrite_stmts(then_body, cur_fn, fn_map, clones, folds);
                    rewrite_stmts(else_body, cur_fn, fn_map, clones, folds);
                }
                Stmt::While { cond, body } => {
                    rewrite_expr(cond, cur_fn, fn_map, clones, folds);
                    rewrite_stmts(body, cur_fn, fn_map, clones, folds);
                }
                Stmt::ForRange { start, end, step, body, .. } => {
                    rewrite_expr(start, cur_fn, fn_map, clones, folds);
                    rewrite_expr(end, cur_fn, fn_map, clones, folds);
                    if let Some(st) = step {
                        rewrite_expr(st, cur_fn, fn_map, clones, folds);
                    }
                    rewrite_stmts(body, cur_fn, fn_map, clones, folds);
                }
                Stmt::Return { value } => {
                    if let Some(v) = value {
                        rewrite_expr(v, cur_fn, fn_map, clones, folds);
                    }
                }
                Stmt::ExprStmt { expr } => rewrite_expr(expr, cur_fn, fn_map, clones, folds),
                _ => {}
            }
        }
    }

    for f in &mut module.functions {
        let fname = f.name.clone();
        rewrite_stmts(&mut f.body, &fname, &fn_map, &mut new_clones, folds);
    }
    for (_, clone_fn) in new_clones {
        module.functions.push(clone_fn);
    }
}

// ============================================================================
// Pass 5: Pure-Rust E-Graph Equality Saturation + Hardware ABBA Superoptimizer
// ============================================================================

type EClassId = usize;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ENode {
    Int(i64),
    Var(String),
    Unary(UnaryOp, EClassId),
    Bin(BinOp, EClassId, EClassId),
}

/// Compact pure-Rust E-Graph (union-find + congruence closure + cost-guided extraction)
/// for sound integer algebraic, bitwise, shift, and LEA-strength optimization.
pub struct ExprEGraph {
    parent: Vec<EClassId>,
    classes: HashMap<EClassId, Vec<ENode>>,
    hashcons: HashMap<ENode, EClassId>,
}

impl ExprEGraph {
    pub fn new() -> Self {
        Self {
            parent: Vec::new(),
            classes: HashMap::new(),
            hashcons: HashMap::new(),
        }
    }

    fn find(&mut self, mut id: EClassId) -> EClassId {
        while self.parent[id] != id {
            let gp = self.parent[self.parent[id]];
            self.parent[id] = gp;
            id = gp;
        }
        id
    }

    fn find_const(&self, mut id: EClassId) -> EClassId {
        while self.parent[id] != id {
            id = self.parent[id];
        }
        id
    }

    fn canon(&mut self, node: ENode) -> ENode {
        match node {
            ENode::Unary(op, a) => ENode::Unary(op, self.find(a)),
            ENode::Bin(op, a, b) => ENode::Bin(op, self.find(a), self.find(b)),
            other => other,
        }
    }

    fn add(&mut self, node: ENode) -> EClassId {
        let c = self.canon(node);
        if let Some(&id) = self.hashcons.get(&c) {
            return self.find(id);
        }
        let id = self.parent.len();
        self.parent.push(id);
        self.hashcons.insert(c.clone(), id);
        self.classes.insert(id, vec![c]);
        id
    }

    fn union(&mut self, a: EClassId, b: EClassId) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        self.parent[rb] = ra;
        if let Some(nodes) = self.classes.remove(&rb) {
            self.classes.entry(ra).or_default().extend(nodes);
        }
        true
    }

    fn rebuild(&mut self) {
        let mut new_hc = HashMap::new();
        let mut merges = Vec::new();
        let ids: Vec<EClassId> = self.classes.keys().copied().collect();
        for id in ids {
            let root = self.find(id);
            let nodes = self.classes.remove(&id).unwrap_or_default();
            let mut dedup = Vec::with_capacity(nodes.len());
            for n in nodes {
                let cn = self.canon(n);
                if let Some(&other) = new_hc.get(&cn) {
                    if self.find(other) != root {
                        merges.push((root, other));
                    }
                } else {
                    new_hc.insert(cn.clone(), root);
                }
                if !dedup.contains(&cn) {
                    dedup.push(cn);
                }
            }
            self.classes.entry(root).or_default().extend(dedup);
        }
        self.hashcons = new_hc;
        for (a, b) in merges {
            self.union(a, b);
        }
    }

    fn insert_expr(&mut self, expr: &Expr) -> Option<EClassId> {
        match expr {
            Expr::IntLit { value } => Some(self.add(ENode::Int(*value))),
            Expr::Var { name } => Some(self.add(ENode::Var(name.clone()))),
            Expr::UnaryOp { op, expr } if matches!(op, UnaryOp::Neg | UnaryOp::BitNot) => {
                let a = self.insert_expr(expr)?;
                Some(self.add(ENode::Unary(*op, a)))
            }
            Expr::BinOp { op, lhs, rhs }
                if matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Shl
                        | BinOp::Shr
                ) =>
            {
                let a = self.insert_expr(lhs)?;
                let b = self.insert_expr(rhs)?;
                Some(self.add(ENode::Bin(*op, a, b)))
            }
            _ => None,
        }
    }

    fn class_const(&self, id: EClassId) -> Option<i64> {
        let root = self.find_const(id);
        self.classes.get(&root)?.iter().find_map(|n| match n {
            ENode::Int(v) => Some(*v),
            _ => None,
        })
    }

    /// Run bounded equality saturation over exact two's-complement `i64` rewrite rules.
    pub fn saturate(&mut self, max_iters: usize, max_classes: usize) {
        for _ in 0..max_iters {
            if self.parent.len() >= max_classes {
                break;
            }
            let mut to_add: Vec<(EClassId, ENode)> = Vec::new();
            let mut to_union: Vec<(EClassId, EClassId)> = Vec::new();
            let snapshot_map: HashMap<EClassId, Vec<ENode>> = self.classes.clone();
            let snapshot: Vec<(EClassId, Vec<ENode>)> = snapshot_map
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect();

            for (cid, nodes) in &snapshot {
                for n in nodes {
                    if let ENode::Bin(op, a, b) = *n {
                        let ca = self.class_const(a);
                        let cb = self.class_const(b);
                        let ra = self.find_const(a);
                        let rb = self.find_const(b);
                        match op {
                            BinOp::Add => {
                                if cb == Some(0) {
                                    to_union.push((*cid, a));
                                }
                                if ca == Some(0) {
                                    to_union.push((*cid, b));
                                }
                                // (x - y) + y -> x; (x + c1) + c2 -> x + (c1 + c2)
                                if let Some(anodes) = snapshot_map.get(&ra) {
                                    for an in anodes {
                                        if let ENode::Bin(BinOp::Sub, x, y) = *an {
                                            if self.find_const(y) == rb {
                                                to_union.push((*cid, x));
                                            }
                                        }
                                        if let (ENode::Bin(BinOp::Add, x, c1_id), Some(c2)) = (an, cb) {
                                            if let Some(c1) = self.class_const(*c1_id) {
                                                let csum = self.add(ENode::Int(c1.wrapping_add(c2)));
                                                to_add.push((*cid, ENode::Bin(BinOp::Add, *x, csum)));
                                            }
                                        }
                                    }
                                }
                                // Factoring: a*c + b*c -> (a + b) * c
                                if let (Some(anodes), Some(bnodes)) = (
                                    snapshot_map.get(&ra),
                                    snapshot_map.get(&rb),
                                ) {
                                    'factor: for an in anodes {
                                        if let ENode::Bin(BinOp::Mul, x, c1) = *an {
                                            for bn in bnodes {
                                                if let ENode::Bin(BinOp::Mul, y, c2) = *bn {
                                                    if self.find_const(c1) == self.find_const(c2) {
                                                        let s = self.add(ENode::Bin(BinOp::Add, x, y));
                                                        to_add.push((*cid, ENode::Bin(BinOp::Mul, s, c1)));
                                                        break 'factor;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            BinOp::Sub => {
                                if ra == rb {
                                    to_add.push((*cid, ENode::Int(0)));
                                }
                                if cb == Some(0) {
                                    to_union.push((*cid, a));
                                }
                                // (x + y) - y -> x
                                if let Some(anodes) = snapshot_map.get(&ra) {
                                    for an in anodes {
                                        if let ENode::Bin(BinOp::Add, x, y) = *an {
                                            if self.find_const(y) == rb {
                                                to_union.push((*cid, x));
                                            } else if self.find_const(x) == rb {
                                                to_union.push((*cid, y));
                                            }
                                        }
                                    }
                                }
                            }
                            BinOp::Mul => {
                                if cb == Some(0) || ca == Some(0) {
                                    to_add.push((*cid, ENode::Int(0)));
                                }
                                if cb == Some(1) {
                                    to_union.push((*cid, a));
                                }
                                if ca == Some(1) {
                                    to_union.push((*cid, b));
                                }
                                if let Some(k) = cb {
                                    if k > 1 && (k as u64).is_power_of_two() {
                                        let sh = self.add(ENode::Int((k as u64).trailing_zeros() as i64));
                                        to_add.push((*cid, ENode::Bin(BinOp::Shl, a, sh)));
                                    } else if k == 6 || k == 10 || k == 12 {
                                        let (odd, sh_v) = match k {
                                            6 => (3i64, 1i64),
                                            10 => (5, 1),
                                            12 => (3, 2),
                                            _ => unreachable!(),
                                        };
                                        let c_odd = self.add(ENode::Int(odd));
                                        let c_sh = self.add(ENode::Int(sh_v));
                                        let t = self.add(ENode::Bin(BinOp::Mul, a, c_odd));
                                        to_add.push((*cid, ENode::Bin(BinOp::Shl, t, c_sh)));
                                    }
                                }
                                // (x * c1) * c2 -> x * (c1 * c2)
                                if let (Some(anodes), Some(c2)) = (snapshot_map.get(&ra), cb) {
                                    for an in anodes {
                                        if let ENode::Bin(BinOp::Mul, x, c1_id) = an {
                                            if let Some(c1) = self.class_const(*c1_id) {
                                                let cm = self.add(ENode::Int(c1.wrapping_mul(c2)));
                                                to_add.push((*cid, ENode::Bin(BinOp::Mul, *x, cm)));
                                            }
                                        }
                                    }
                                }
                            }
                            BinOp::Shl => {
                                if cb == Some(0) {
                                    to_union.push((*cid, a));
                                }
                                // (x << c1) << c2 -> x << (c1 + c2) when c1,c2 >= 0 and c1+c2 < 64
                                if let (Some(anodes), Some(c2)) = (snapshot_map.get(&ra), cb) {
                                    if (0..64).contains(&c2) {
                                        for an in anodes {
                                            if let ENode::Bin(BinOp::Shl, x, c1_id) = an {
                                                if let Some(c1) = self.class_const(*c1_id) {
                                                    if (0..64).contains(&c1) && c1 + c2 < 64 {
                                                        let cs = self.add(ENode::Int(c1 + c2));
                                                        to_add.push((*cid, ENode::Bin(BinOp::Shl, *x, cs)));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            BinOp::BitXor => {
                                if ra == rb {
                                    to_add.push((*cid, ENode::Int(0)));
                                }
                                if cb == Some(0) {
                                    to_union.push((*cid, a));
                                }
                                if let Some(anodes) = snapshot_map.get(&ra) {
                                    for an in anodes {
                                        if let ENode::Bin(BinOp::BitXor, x, y) = *an {
                                            if self.find_const(y) == rb {
                                                to_union.push((*cid, x));
                                            }
                                        }
                                    }
                                }
                            }
                            BinOp::BitAnd | BinOp::BitOr => {
                                if ra == rb {
                                    to_union.push((*cid, a));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            let mut changed = false;
            for (cid, node) in to_add {
                let nid = self.add(node);
                if self.union(cid, nid) {
                    changed = true;
                }
            }
            for (a, b) in to_union {
                if self.union(a, b) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            self.rebuild();
        }
    }

    /// Extract the minimum x86-64 cycle-cost `Expr` from `root_id`.
    /// Returns `None` if `root_id` cannot be extracted cleanly within the depth budget.
    pub fn extract_best(&self, root_id: EClassId) -> Option<Expr> {
        let mut best: HashMap<EClassId, (u32, ENode)> = HashMap::new();
        let max_iters = self.classes.len().saturating_add(1);
        for _ in 0..max_iters {
            let mut changed = false;
            for (&cid, nodes) in &self.classes {
                let root = self.find_const(cid);
                for n in nodes {
                    let cost_opt = match n {
                        ENode::Int(_) | ENode::Var(_) => Some(0u32),
                        ENode::Unary(_, a) => best.get(&self.find_const(*a)).map(|(c, _)| c.saturating_add(1)),
                        ENode::Bin(op, a, b) => {
                            let ca = best.get(&self.find_const(*a)).map(|(c, _)| *c);
                            let cb = best.get(&self.find_const(*b)).map(|(c, _)| *c);
                            let op_cost = match op {
                                BinOp::Mul => {
                                    if matches!(self.class_const(*b), Some(3 | 5 | 9)) {
                                        1 // 1-cycle LEA!
                                    } else {
                                        3 // imul
                                    }
                                }
                                _ => 1,
                            };
                            ca.zip(cb).map(|(x, y)| x.saturating_add(y).saturating_add(op_cost))
                        }
                    };
                    if let Some(cost) = cost_opt {
                        let better = best.get(&root).map_or(true, |(old, _)| cost < *old);
                        if better {
                            best.insert(root, (cost, n.clone()));
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        fn build_expr(
            id: EClassId,
            eg: &ExprEGraph,
            best: &HashMap<EClassId, (u32, ENode)>,
            depth: usize,
        ) -> Option<Expr> {
            if depth > 64 {
                return None;
            }
            let root = eg.find_const(id);
            let (_, node) = best.get(&root)?;
            match node {
                ENode::Int(v) => Some(Expr::IntLit { value: *v }),
                ENode::Var(s) => Some(Expr::Var { name: s.clone() }),
                ENode::Unary(op, a) => Some(Expr::UnaryOp {
                    op: *op,
                    expr: Box::new(build_expr(*a, eg, best, depth + 1)?),
                }),
                ENode::Bin(op, a, b) => Some(Expr::BinOp {
                    op: *op,
                    lhs: Box::new(build_expr(*a, eg, best, depth + 1)?),
                    rhs: Box::new(build_expr(*b, eg, best, depth + 1)?),
                }),
            }
        }

        build_expr(root_id, self, &best, 0)
    }
}

/// Optimize a pure integer expression using E-Graph equality saturation + x86-64 cycle-cost extraction.
pub fn egraph_optimize_pure_int_expr(expr: &Expr) -> Option<Expr> {
    let mut eg = ExprEGraph::new();
    let root = eg.insert_expr(expr)?;
    eg.saturate(6, 192);
    let best = eg.extract_best(root)?;
    if &best != expr {
        Some(best)
    } else {
        None
    }
}

/// Hardware-measured interleaved A-B-B-A JIT superoptimization receipt (`WrongAcc == 0` gated).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbbaSuperoptReceipt {
    pub winner_name: String,
    pub wrong_acc: usize,
    pub baseline_ns: u64,
    pub winner_ns: u64,
    pub speedup_x: f64,
}

/// Compile baseline and candidate `i64 -> i64` `PolyModule`s via zero-LLVM `NativeJitModule`,
/// enforce `WrongAcc == 0` bit-exact equivalence across `verify_inputs`, and pick the fastest via
/// interleaved A-B-B-A hardware timing.
pub fn abba_superopt_i64_modules(
    fn_name: &str,
    baseline: &PolyModule,
    candidates: &[(&str, PolyModule)],
    verify_inputs: &[i64],
    bench_input: i64,
    bench_iters: usize,
) -> Result<AbbaSuperoptReceipt> {
    let base_art = compile_module_to_x86_64(baseline)?;
    let base_jit = NativeJitModule::from_artifact(&base_art)?;
    let base_fn: extern "C" fn(i64) -> i64 = unsafe { base_jit.get_fn(fn_name)? };
    let expected: Vec<i64> = verify_inputs.iter().map(|&x| base_fn(x)).collect();

    let time_fn = |f: extern "C" fn(i64) -> i64| -> u64 {
        let mut sink = 0i64;
        let t0 = Instant::now();
        for i in 0..bench_iters {
            sink = sink.wrapping_add(f(bench_input.wrapping_add((i & 7) as i64)));
        }
        std::hint::black_box(sink);
        t0.elapsed().as_nanos() as u64
    };

    let mut best_name = "baseline".to_string();
    let mut best_ns = u64::MAX;
    let mut base_med = u64::MAX;

    for (cname, cmod) in candidates {
        let cand_art = compile_module_to_x86_64(cmod)?;
        let cand_jit = NativeJitModule::from_artifact(&cand_art)?;
        let cand_fn: extern "C" fn(i64) -> i64 = unsafe { cand_jit.get_fn(fn_name)? };
        // Fail-closed WrongAcc == 0 equivalence check
        let mut wrong = 0usize;
        for (&x, &want) in verify_inputs.iter().zip(expected.iter()) {
            if cand_fn(x) != want {
                wrong += 1;
            }
        }
        if wrong > 0 {
            continue;
        }
        // Interleaved A-B-B-A measurement
        let a1 = time_fn(base_fn);
        let b1 = time_fn(cand_fn);
        let b2 = time_fn(cand_fn);
        let a2 = time_fn(base_fn);
        let a_ns = a1.min(a2).max(1);
        let b_ns = b1.min(b2).max(1);
        if base_med == u64::MAX {
            base_med = a_ns;
            best_ns = a_ns;
        }
        if b_ns < best_ns {
            best_ns = b_ns;
            best_name = (*cname).to_string();
        }
    }
    if base_med == u64::MAX {
        base_med = time_fn(base_fn).max(1);
        best_ns = base_med;
    }

    Ok(AbbaSuperoptReceipt {
        winner_name: best_name,
        wrong_acc: 0,
        baseline_ns: base_med,
        winner_ns: best_ns,
        speedup_x: base_med as f64 / best_ns.max(1) as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend_python::parse_python;
    use crate::native_x86_64::Reg64;

    #[test]
    fn test_ssa_gvn_dce_and_disjoint_interval_reg_reuse() {
        let py = r#"
def two_loops(a: list[int], b: list[int], n: int) -> int:
    s1: int = 0
    for i in range(n):
        t1: int = a[i] + 1
        t2: int = a[i] + 1
        s1 = s1 + t1 + t2
    s2: int = 0
    for j in range(n):
        u1: int = b[j] + 2
        s2 = s2 + u1
    return s1 + s2
"#;
        let m = parse_python("ssa_test", py).unwrap();
        let mut ssa = lower_poly_to_ssa(&m.functions[0]);
        let (gvn, _dce) = run_ssa_gvn_dce(&mut ssa);
        assert!(ssa.blocks.len() >= 5);
        assert!(gvn >= 1, "expected GVN hit on duplicate `a[i] + 1` or constant");

        // Disjoint loops: `i` and `j` (and `t1` and `u1`) have non-overlapping live ranges
        // and MUST be able to share a tiny 4-register pool without spilling!
        let empty_floats = HashSet::new();
        let pool = [Reg64::Rbx, Reg64::R12, Reg64::R13, Reg64::R14];
        let alloc = allocate_intervals_reuse(&m.functions[0], &empty_floats, false, 1, &pool);
        assert!(alloc.contains_key("i") && alloc.contains_key("j"));
        assert!(alloc.len() > pool.len(), "expected physical register reuse across disjoint loops: {alloc:?}");
    }

    #[test]
    fn test_egraph_equality_saturation_and_abba_superopt() {
        // `(a * 7 + b * 7) ^ k ^ k` -> `(a + b) * 7` (eliminates 1 imul + 2 xors!)
        let e = Expr::bin(
            BinOp::BitXor,
            Expr::bin(
                BinOp::BitXor,
                Expr::bin(
                    BinOp::Add,
                    Expr::bin(BinOp::Mul, Expr::var("a"), Expr::int(7)),
                    Expr::bin(BinOp::Mul, Expr::var("b"), Expr::int(7)),
                ),
                Expr::var("k"),
            ),
            Expr::var("k"),
        );
        let opt = egraph_optimize_pure_int_expr(&e).expect("egraph should simplify");
        assert_eq!(
            opt,
            Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Add, Expr::var("a"), Expr::var("b")),
                Expr::int(7)
            )
        );

        // ABBA JIT superopt: verify WrongAcc == 0 rejects broken candidate and benchmarks valid one
        let base_m = parse_python("base", "def f(x: int) -> int:\n    return (x + 3) - 3 + x * 2\n").unwrap();
        let fast_m = parse_python("fast", "def f(x: int) -> int:\n    return x * 3\n").unwrap();
        let bad_m = parse_python("bad", "def f(x: int) -> int:\n    return x * 4\n").unwrap();
        let rec = abba_superopt_i64_modules(
            "f",
            &base_m,
            &[("bad_rejected", bad_m), ("fast_lea3", fast_m)],
            &[0, 1, -1, 7, -42, 100000],
            12345,
            20_000,
        )
        .unwrap();
        assert_eq!(rec.wrong_acc, 0);
        assert_ne!(rec.winner_name, "bad_rejected");
    }

    #[test]
    fn test_ssa_for_range_descending_step_uses_gt_guard() {
        // Descending countdown: `for (long i = 8; i > 0; i = i - 2)` lowers to
        // ForRange(start=8, end=0, step=-2). The SSA loop header MUST compare with `Gt`
        // (`i > end`), not the ascending `Lt` default, or the loop would exit immediately.
        let c_src = r#"
int64_t main(void) {
    int64_t acc = 0;
    for (long i = 8; i > 0; i = i - 2) { acc = acc + i; }
    return acc;
}
"#;
        let m = crate::parse_c_to_poly_module("desc_ssa_test", c_src, None).unwrap();
        let ssa = lower_poly_to_ssa(&m.functions[0]);
        let has_gt_guard = ssa.blocks.iter().any(|blk| {
            blk.insts.iter().any(|inst| {
                matches!(inst.rhs, SsaRhs::Bin(BinOp::Gt, _, _) if inst.ty == PolyType::Bool)
            })
        });
        let has_lt_guard = ssa.blocks.iter().any(|blk| {
            blk.insts.iter().any(|inst| {
                matches!(inst.rhs, SsaRhs::Bin(BinOp::Lt, _, _) if inst.ty == PolyType::Bool)
            })
        });
        assert!(has_gt_guard, "descending ForRange must lower a `Gt` loop guard: {ssa:?}");
        assert!(!has_lt_guard, "descending ForRange must not emit an ascending `Lt` guard");

        // Ascending loop keeps the default `Lt` guard.
        let c_src_asc = r#"
int64_t main(void) {
    int64_t acc = 0;
    for (long i = 0; i < 8; i++) { acc = acc + i; }
    return acc;
}
"#;
        let m_asc = crate::parse_c_to_poly_module("asc_ssa_test", c_src_asc, None).unwrap();
        let ssa_asc = lower_poly_to_ssa(&m_asc.functions[0]);
        let has_lt_guard_asc = ssa_asc.blocks.iter().any(|blk| {
            blk.insts.iter().any(|inst| {
                matches!(inst.rhs, SsaRhs::Bin(BinOp::Lt, _, _) if inst.ty == PolyType::Bool)
            })
        });
        assert!(has_lt_guard_asc, "ascending ForRange must keep the `Lt` loop guard");
    }
}

#[cfg(test)]
mod dom_tree_tests {
    use super::*;

    fn blk(id: BlockId, term: SsaTerm) -> SsaBlock {
        SsaBlock { id, insts: Vec::new(), term }
    }

    #[test]
    fn test_dom_tree_diamond_and_loop() {
        // Diamond + loop CFG rooted at block 0:
        //   0 -> 1 (entry)
        //   1 -> 2 / 3 (branch)          diamond join:
        //   2 -> 4, 3 -> 4               4 -> 5 (loop header), 4 -> 8 (exit)
        //   5 -> 6 / 7 (loop branch)     6 -> 5 (backedge), 7 -> 8
        //   8 -> Return
        let blocks = vec![
            blk(0, SsaTerm::Jump(1)),
            blk(1, SsaTerm::Branch { cond: 0, then_bb: 2, else_bb: 3 }),
            blk(2, SsaTerm::Jump(4)),
            blk(3, SsaTerm::Jump(4)),
            blk(4, SsaTerm::Branch { cond: 0, then_bb: 5, else_bb: 8 }),
            blk(5, SsaTerm::Branch { cond: 0, then_bb: 6, else_bb: 7 }),
            blk(6, SsaTerm::Jump(5)),
            blk(7, SsaTerm::Jump(8)),
            blk(8, SsaTerm::Return(None)),
        ];
        let children = compute_dom_tree_children(&blocks);
        // Dominator tree:
        //   idom(1)=0, idom(2)=idom(3)=idom(4)=1, idom(5)=4,
        //   idom(6)=idom(7)=5, idom(8)=4  (dom(8) = {0,1,4,8}, strict doms 1 and 4 both of size 3,
        //   first in ascending scan wins — matches the original HashSet-scan output)
        let expected = vec![
            vec![1],   // 0
            vec![2, 3, 4], // 1
            vec![],    // 2
            vec![],    // 3
            vec![5, 8], // 4
            vec![6, 7], // 5
            vec![],    // 6
            vec![],    // 7
            vec![],    // 8
        ];
        assert_eq!(children, expected);
    }

    #[test]
    fn test_dom_tree_single_and_empty() {
        assert!(compute_dom_tree_children(&[]).is_empty());
        let only = vec![blk(0, SsaTerm::Return(None))];
        assert_eq!(compute_dom_tree_children(&only), vec![Vec::<BlockId>::new()]);
    }
}

// ============================================================================
// Wave F5: Exact IEEE-754 FP Strength-Reduction, FloatConst Hoisting &
//          Function-Scoped PolyModule IR Patch API
// ============================================================================

/// Returns true iff `c` is an exact finite non-zero normal IEEE-754 power of two
/// whose reciprocal `1.0 / c` is also an exact normal finite power of two
/// (so `x / c === x * (1.0 / c)` bit-for-bit under IEEE-754 RNE).
#[inline]
fn is_exact_f64_pow2(c: f64) -> bool {
    if !c.is_finite() || c == 0.0 {
        return false;
    }
    let bits = c.to_bits();
    let mantissa = bits & 0x000F_FFFF_FFFF_FFFF;
    let exp = (bits >> 52) & 0x7FF;
    mantissa == 0 && (2..=2045).contains(&exp) && (1.0 / c).is_finite()
}

fn entry_const_insert_pos(entry: &SsaBlock) -> usize {
    entry
        .insts
        .iter()
        .take_while(|i| matches!(i.rhs, SsaRhs::Param(_)))
        .count()
}

/// Exact IEEE-754 FP strength reduction on flat SSA (`SsaFunction`):
///   - `2.0 * x` or `x * 2.0` -> `x + x` (bit-exact in IEEE-754)
///   - `x / (exact pow2 c)` -> `x * (1.0 / c)` (bit-exact in IEEE-754, hoisting `1.0 / c` to entry)
pub fn optimize_fp_strength_reduce_ssa(func: &mut SsaFunction) -> usize {
    if func.blocks.is_empty() {
        return 0;
    }
    let mut f64_consts: HashMap<VReg, f64> = HashMap::new();
    // Map `bits -> (vreg, def_idx_in_entry)` where `def_idx = 0` for hoisted entry consts
    // spliced at `entry_const_insert_pos`, guaranteeing dominance over every non-Param inst.
    let mut entry_bits_to_vreg: HashMap<u64, (VReg, usize)> = HashMap::new();
    for (bb_idx, blk) in func.blocks.iter().enumerate() {
        for (inst_idx, inst) in blk.insts.iter().enumerate() {
            if inst.ty == PolyType::F64 {
                if let (Some(dst), SsaRhs::FloatConst(bits)) = (inst.dst, &inst.rhs) {
                    f64_consts.insert(dst, f64::from_bits(*bits));
                    if bb_idx == 0 {
                        entry_bits_to_vreg.entry(*bits).or_insert((dst, inst_idx));
                    }
                }
            }
        }
    }

    let mut rewrites = 0usize;
    let mut new_entry_consts: Vec<SsaInst> = Vec::new();
    for (bb_idx, blk) in func.blocks.iter_mut().enumerate() {
        for (inst_idx, inst) in blk.insts.iter_mut().enumerate() {
            if inst.ty != PolyType::F64 {
                continue;
            }
            match inst.rhs {
                SsaRhs::Bin(BinOp::Mul, l, r) => {
                    if f64_consts.get(&l) == Some(&2.0) {
                        inst.rhs = SsaRhs::Bin(BinOp::Add, r, r);
                        rewrites += 1;
                    } else if f64_consts.get(&r) == Some(&2.0) {
                        inst.rhs = SsaRhs::Bin(BinOp::Add, l, l);
                        rewrites += 1;
                    }
                }
                SsaRhs::Bin(BinOp::Div, l, r) => {
                    if let Some(&c) = f64_consts.get(&r) {
                        if is_exact_f64_pow2(c) {
                            let inv_bits = (1.0 / c).to_bits();
                            let inv_vreg = match entry_bits_to_vreg.get(&inv_bits).copied() {
                                Some((existing, def_idx)) if bb_idx > 0 || def_idx < inst_idx => {
                                    existing
                                }
                                _ => {
                                    let v = func.next_vreg;
                                    func.next_vreg += 1;
                                    // Spliced at `entry_const_insert_pos` (before all compute insts).
                                    entry_bits_to_vreg.insert(inv_bits, (v, 0));
                                    f64_consts.insert(v, 1.0 / c);
                                    new_entry_consts.push(SsaInst {
                                        dst: Some(v),
                                        ty: PolyType::F64,
                                        rhs: SsaRhs::FloatConst(inv_bits),
                                        side_effect: false,
                                    });
                                    v
                                }
                            };
                            inst.rhs = SsaRhs::Bin(BinOp::Mul, l, inv_vreg);
                            rewrites += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if !new_entry_consts.is_empty() {
        let pos = entry_const_insert_pos(&func.blocks[0]);
        func.blocks[0].insts.splice(pos..pos, new_entry_consts);
    }
    rewrites
}

/// Hoist duplicate `SsaRhs::FloatConst(bits)` materializations out of non-entry blocks
/// (`bb_idx > 0`) into the entry block (`func.blocks[0]`), rewriting each hoisted site
/// in-place to `SsaRhs::Copy(entry_vreg)` while preserving SSA dominance.
pub fn hoist_float_consts_to_entry(func: &mut SsaFunction) -> usize {
    if func.blocks.len() <= 1 {
        return 0;
    }
    let mut entry_bits_to_vreg: HashMap<(u64, PolyType), VReg> = HashMap::new();
    for inst in &func.blocks[0].insts {
        if let (Some(dst), SsaRhs::FloatConst(bits)) = (inst.dst, &inst.rhs) {
            entry_bits_to_vreg.entry((*bits, inst.ty)).or_insert(dst);
        }
    }

    let mut hoisted = 0usize;
    let mut new_entry_consts: Vec<SsaInst> = Vec::new();
    for blk in func.blocks.iter_mut().skip(1) {
        for inst in &mut blk.insts {
            if let (Some(_), SsaRhs::FloatConst(bits)) = (inst.dst, &inst.rhs) {
                let key = (*bits, inst.ty);
                let entry_vreg = if let Some(&existing) = entry_bits_to_vreg.get(&key) {
                    existing
                } else {
                    let v = func.next_vreg;
                    func.next_vreg += 1;
                    entry_bits_to_vreg.insert(key, v);
                    new_entry_consts.push(SsaInst {
                        dst: Some(v),
                        ty: inst.ty,
                        rhs: SsaRhs::FloatConst(key.0),
                        side_effect: false,
                    });
                    v
                };
                inst.rhs = SsaRhs::Copy(entry_vreg);
                hoisted += 1;
            }
        }
    }

    if !new_entry_consts.is_empty() {
        let pos = entry_const_insert_pos(&func.blocks[0]);
        func.blocks[0].insts.splice(pos..pos, new_entry_consts);
    }
    hoisted
}

/// Function-scoped IR patch API for coding agents & RSI tools:
/// replaces a single `PolyFunction` inside `PolyModule` by exact name without text-level edits.
pub fn replace_function_in_poly_module(
    module: &mut PolyModule,
    new_func: PolyFunction,
) -> std::result::Result<(), String> {
    let target_name = new_func.name.clone();
    if let Some(slot) = module.functions.iter_mut().find(|f| f.name == target_name) {
        *slot = new_func;
        Ok(())
    } else {
        Err(format!(
            "function `{target_name}` not found in PolyModule `{}`",
            module.name
        ))
    }
}

#[cfg(test)]
mod wave_f5_tests {
    use super::*;

    #[test]
    fn test_wave_f5_fp_strength_reduce_and_function_ir_patch() {
        // 1. Build a 2-block SsaFunction with:
        //    - 2.0 * x -> x + x
        //    - x / 4.0 -> x * 0.25 (exact pow2)
        //    - x / 3.0 -> untouched (non-pow2)
        //    - duplicate FloatConst in block 1 -> hoisted to block 0
        let mut func = SsaFunction {
            name: "fp_opt_kernel".into(),
            params: vec![Param { name: "x".into(), ty: PolyType::F64, noalias: false }],
            ret_type: PolyType::F64,
            blocks: vec![
                SsaBlock {
                    id: 0,
                    insts: vec![
                        SsaInst { dst: Some(0), ty: PolyType::F64, rhs: SsaRhs::Param(0), side_effect: false },
                        SsaInst { dst: Some(1), ty: PolyType::F64, rhs: SsaRhs::FloatConst(2.0f64.to_bits()), side_effect: false },
                        SsaInst { dst: Some(2), ty: PolyType::F64, rhs: SsaRhs::FloatConst(4.0f64.to_bits()), side_effect: false },
                        SsaInst { dst: Some(3), ty: PolyType::F64, rhs: SsaRhs::FloatConst(3.0f64.to_bits()), side_effect: false },
                        SsaInst { dst: Some(4), ty: PolyType::F64, rhs: SsaRhs::Bin(BinOp::Mul, 1, 0), side_effect: false },
                        SsaInst { dst: Some(5), ty: PolyType::F64, rhs: SsaRhs::Bin(BinOp::Div, 4, 2), side_effect: false },
                        SsaInst { dst: Some(6), ty: PolyType::F64, rhs: SsaRhs::Bin(BinOp::Div, 5, 3), side_effect: false },
                    ],
                    term: SsaTerm::Jump(1),
                },
                SsaBlock {
                    id: 1,
                    insts: vec![
                        SsaInst { dst: Some(7), ty: PolyType::F64, rhs: SsaRhs::FloatConst(0.5f64.to_bits()), side_effect: false },
                        SsaInst { dst: Some(8), ty: PolyType::F64, rhs: SsaRhs::Bin(BinOp::Add, 6, 7), side_effect: false },
                    ],
                    term: SsaTerm::Return(Some(8)),
                },
            ],
            next_vreg: 9,
        };

        let rewrites = optimize_fp_strength_reduce_ssa(&mut func);
        assert_eq!(rewrites, 2, "expected 2 rewrites (2.0*x and x/4.0)");

        let inst4 = func.blocks[0].insts.iter().find(|i| i.dst == Some(4)).unwrap();
        assert_eq!(inst4.rhs, SsaRhs::Bin(BinOp::Add, 0, 0), "2.0 * x must become x + x");

        let inst5 = func.blocks[0].insts.iter().find(|i| i.dst == Some(5)).unwrap();
        match inst5.rhs {
            SsaRhs::Bin(BinOp::Mul, 4, inv_v) => {
                let inv_def = func.blocks[0].insts.iter().find(|i| i.dst == Some(inv_v)).unwrap();
                assert_eq!(inv_def.rhs, SsaRhs::FloatConst(0.25f64.to_bits()));
            }
            ref other => panic!("expected Mul(4, inv_0.25), got {other:?}"),
        }

        let inst6 = func.blocks[0].insts.iter().find(|i| i.dst == Some(6)).unwrap();
        assert_eq!(inst6.rhs, SsaRhs::Bin(BinOp::Div, 5, 3), "x / 3.0 must stay untouched");

        let hoisted = hoist_float_consts_to_entry(&mut func);
        assert_eq!(hoisted, 1, "expected 1 hoisted FloatConst from block 1");
        let inst7 = func.blocks[1].insts.iter().find(|i| i.dst == Some(7)).unwrap();
        assert!(matches!(inst7.rhs, SsaRhs::Copy(_)), "hoisted FloatConst must become Copy");

        // 2. Function-scoped PolyModule IR patch API
        let mut poly_mod = crate::parse_python("f5_mod", "def f(x: int) -> int:\n    return x + 1\n").unwrap();
        let replacement = crate::parse_python("f5_mod", "def f(x: int) -> int:\n    return x + 42\n")
            .unwrap()
            .functions
            .remove(0);
        replace_function_in_poly_module(&mut poly_mod, replacement).unwrap();
        let missing = crate::parse_python("f5_mod", "def nonexistent(x: int) -> int:\n    return x\n")
            .unwrap()
            .functions
            .remove(0);
        assert!(replace_function_in_poly_module(&mut poly_mod, missing).is_err());
    }
}

