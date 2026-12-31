//! Hash-consed CIC Term Arena (`TermId = u32`) & Content-Addressed `DeclHash` (`P-I7`).
//!
//! Structural equality of any two terms in the arena is a single `u32` compare.

use crate::bigint::BigNat;
use crate::level::{LevelArena, LevelId, LevelNode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
/// Zero-dependency deterministic FxHasher (rustc-hash algorithm).
#[derive(Default, Clone, Copy, Debug)]
pub struct FxHasher { hash: u64 }
impl FxHasher {
    #[inline] fn add_to_hash(&mut self, word: u64) { self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(0x517cc1b727220a95); }
}
impl Hasher for FxHasher {
    #[inline] fn finish(&self) -> u64 { self.hash }
    #[inline] fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks_exact(8) { self.add_to_hash(u64::from_le_bytes(chunk.try_into().unwrap())); }
        let rem = bytes.len() % 8;
        if rem>0 { let mut buf=[0u8;8]; buf[..rem].copy_from_slice(&bytes[bytes.len()-rem..]); self.add_to_hash(u64::from_le_bytes(buf)); }
    }
    #[inline] fn write_u8(&mut self, n: u8) { self.add_to_hash(n as u64); }
    #[inline] fn write_u16(&mut self, n: u16) { self.add_to_hash(n as u64); }
    #[inline] fn write_u32(&mut self, n: u32) { self.add_to_hash(n as u64); }
    #[inline] fn write_u64(&mut self, n: u64) { self.add_to_hash(n); }
    #[inline] fn write_usize(&mut self, n: usize) { self.add_to_hash(n as u64); }
    #[inline] fn write_i32(&mut self, n: i32) { self.add_to_hash(n as u64); }
    #[inline] fn write_i64(&mut self, n: i64) { self.add_to_hash(n as u64); }
}
pub type FxHashMap<K,V> = HashMap<K,V,BuildHasherDefault<FxHasher>>;
pub type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// Content-addressed 32-byte declaration hash (SHA-256 of canonical DAG + deps).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct DeclHash(pub [u8; 32]);

impl DeclHash {
    pub fn from_name_and_bytes(tag: &str, data: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(tag.as_bytes());
        h.update([0u8]);
        h.update(data);
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        DeclHash(arr)
    }

    pub fn from_name(name: &str) -> Self {
        Self::from_name_and_bytes("name", name.as_bytes())
    }

    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for b in self.0 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0xf) as usize] as char);
        }
        s
    }
}

impl std::fmt::Debug for DeclHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeclHash({}..)", &self.to_hex()[..12])
    }
}

/// Hash-consed term handle (`u32` index into `ExprArena`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct TermId(pub u32);

/// Free variable identifier in a local typing context.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct FVarId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum BinderInfo {
    Default,
    Implicit,
    StrictImplicit,
    InstImplicit,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ExprNode {
    BVar(u32),
    FVar(FVarId),
    Sort(LevelId),
    Const(String, Vec<LevelId>),
    App(TermId, TermId),
    Lam(String, TermId, TermId, BinderInfo),
    Pi(String, TermId, TermId, BinderInfo),
    Let(String, TermId, TermId, TermId),
    LitNat(BigNat),
    LitStr(String),
    Proj(String, u16, TermId),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExprArena {
    pub levels: LevelArena,
    nodes: Vec<ExprNode>,
    #[serde(skip)]
    intern: FxHashMap<ExprNode, TermId>,
    #[serde(skip)]
    loose_bvar_range: Vec<u32>,
    #[serde(skip)]
    has_fvar: Vec<bool>,
}

impl ExprArena {
    pub fn new() -> Self {
        Self {
            levels: LevelArena::new(),
            nodes: Vec::new(),
            intern: FxHashMap::default(),
            loose_bvar_range: Vec::new(),
            has_fvar: Vec::new(),
        }
    }

    pub fn rebuild_intern(&mut self) {
        self.levels.rebuild_intern();
        self.intern.clear();
        self.loose_bvar_range.clear();
        self.has_fvar.clear();
        for (i, n) in self.nodes.iter().enumerate() {
            self.intern.insert(n.clone(), TermId(i as u32));
            let node = n.clone();
            let (lbr, hf) = self.compute_node_meta(&node);
            self.loose_bvar_range.push(lbr);
            self.has_fvar.push(hf);
        }
    }

    #[inline]
    pub fn lbr(&self, id: TermId) -> u32 {
        self.loose_bvar_range.get(id.0 as usize).copied().unwrap_or(u32::MAX)
    }
    #[inline]
    pub fn node_has_fvar(&self, id: TermId) -> bool {
        self.has_fvar.get(id.0 as usize).copied().unwrap_or(true)
    }
    fn compute_node_meta(&self, node: &ExprNode) -> (u32, bool) {
        match node {
            ExprNode::BVar(i) => (*i + 1, false),
            ExprNode::FVar(_) => (0, true),
            ExprNode::Sort(_) | ExprNode::Const(_, _) | ExprNode::LitNat(_) | ExprNode::LitStr(_) => (0, false),
            ExprNode::App(f, a) => (self.lbr(*f).max(self.lbr(*a)), self.node_has_fvar(*f) || self.node_has_fvar(*a)),
            ExprNode::Lam(_, ty, b, _) | ExprNode::Pi(_, ty, b, _) => (
                self.lbr(*ty).max(self.lbr(*b).saturating_sub(1)),
                self.node_has_fvar(*ty) || self.node_has_fvar(*b),
            ),
            ExprNode::Let(_, ty, v, b) => (
                self.lbr(*ty).max(self.lbr(*v)).max(self.lbr(*b).saturating_sub(1)),
                self.node_has_fvar(*ty) || self.node_has_fvar(*v) || self.node_has_fvar(*b),
            ),
            ExprNode::Proj(_, _, t) => (self.lbr(*t), self.node_has_fvar(*t)),
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, id: TermId) -> &ExprNode {
        &self.nodes[id.0 as usize]
    }

    pub fn alloc(&mut self, node: ExprNode) -> TermId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = TermId(self.nodes.len() as u32);
        let (lbr, hf) = self.compute_node_meta(&node);
        self.nodes.push(node.clone());
        self.loose_bvar_range.push(lbr);
        self.has_fvar.push(hf);
        self.intern.insert(node, id);
        id
    }

    pub fn bvar(&mut self, idx: u32) -> TermId {
        self.alloc(ExprNode::BVar(idx))
    }
    pub fn fvar(&mut self, id: FVarId) -> TermId {
        self.alloc(ExprNode::FVar(id))
    }
    pub fn sort(&mut self, l: LevelId) -> TermId {
        self.alloc(ExprNode::Sort(l))
    }
    pub fn prop(&mut self) -> TermId {
        let z = self.levels.zero();
        self.sort(z)
    }
    pub fn type0(&mut self) -> TermId {
        let l = self.levels.from_offset(1);
        self.sort(l)
    }
    pub fn cnst(&mut self, name: impl Into<String>, levels: Vec<LevelId>) -> TermId {
        self.alloc(ExprNode::Const(name.into(), levels))
    }
    pub fn app(&mut self, f: TermId, a: TermId) -> TermId {
        self.alloc(ExprNode::App(f, a))
    }
    pub fn app_n(&mut self, mut f: TermId, args: &[TermId]) -> TermId {
        for &a in args {
            f = self.app(f, a);
        }
        f
    }
    pub fn lam(&mut self, name: impl Into<String>, ty: TermId, body: TermId, bi: BinderInfo) -> TermId {
        self.alloc(ExprNode::Lam(name.into(), ty, body, bi))
    }
    pub fn pi(&mut self, name: impl Into<String>, ty: TermId, body: TermId, bi: BinderInfo) -> TermId {
        self.alloc(ExprNode::Pi(name.into(), ty, body, bi))
    }
    pub fn arrow(&mut self, dom: TermId, cod: TermId) -> TermId {
        let lifted = self.lift(cod, 1, 0);
        self.pi("_", dom, lifted, BinderInfo::Default)
    }
    pub fn let_expr(&mut self, name: impl Into<String>, ty: TermId, val: TermId, body: TermId) -> TermId {
        self.alloc(ExprNode::Let(name.into(), ty, val, body))
    }
    pub fn lit_nat(&mut self, n: BigNat) -> TermId {
        self.alloc(ExprNode::LitNat(n))
    }
    pub fn lit_u64(&mut self, n: u64) -> TermId {
        self.lit_nat(BigNat::from_u64(n))
    }
    pub fn lit_str(&mut self, s: impl Into<String>) -> TermId {
        self.alloc(ExprNode::LitStr(s.into()))
    }
    pub fn proj(&mut self, struct_name: impl Into<String>, field_idx: u16, target: TermId) -> TermId {
        self.alloc(ExprNode::Proj(struct_name.into(), field_idx, target))
    }

    /// Unwrap nested `App` into `(head, args_in_order)`.
    pub fn unfold_apps(&self, mut e: TermId) -> (TermId, Vec<TermId>) {
        let mut args = Vec::new();
        while let ExprNode::App(f, a) = self.get(e) {
            args.push(*a);
            e = *f;
        }
        args.reverse();
        (e, args)
    }

    /// Shift free De Bruijn indices `>= cutoff` by `amount`.
    pub fn lift(&mut self, e: TermId, amount: u32, cutoff: u32) -> TermId {
        if amount == 0 { return e; }
        let mut memo: FxHashMap<(TermId, u32), TermId> = FxHashMap::default();
        self.lift_memo(e, amount, cutoff, &mut memo)
    }
    fn lift_memo(&mut self, e: TermId, amount: u32, cutoff: u32, memo: &mut FxHashMap<(TermId, u32), TermId>) -> TermId {
        if amount == 0 || self.lbr(e) <= cutoff { return e; }
        if let Some(&c) = memo.get(&(e, cutoff)) { return c; }
        let result = match self.get(e).clone() {
            ExprNode::BVar(i) => if i >= cutoff { self.bvar(i + amount) } else { e },
            ExprNode::FVar(_) | ExprNode::Sort(_) | ExprNode::Const(_, _) | ExprNode::LitNat(_) | ExprNode::LitStr(_) => e,
            ExprNode::App(f, a) => { let nf = self.lift_memo(f, amount, cutoff, memo); let na = self.lift_memo(a, amount, cutoff, memo); if nf == f && na == a { e } else { self.app(nf, na) } }
            ExprNode::Lam(n, ty, b, bi) => { let nty = self.lift_memo(ty, amount, cutoff, memo); let nb = self.lift_memo(b, amount, cutoff + 1, memo); if nty == ty && nb == b { e } else { self.lam(n, nty, nb, bi) } }
            ExprNode::Pi(n, ty, b, bi) => { let nty = self.lift_memo(ty, amount, cutoff, memo); let nb = self.lift_memo(b, amount, cutoff + 1, memo); if nty == ty && nb == b { e } else { self.pi(n, nty, nb, bi) } }
            ExprNode::Let(n, ty, v, b) => { let nty = self.lift_memo(ty, amount, cutoff, memo); let nv = self.lift_memo(v, amount, cutoff, memo); let nb = self.lift_memo(b, amount, cutoff + 1, memo); if nty == ty && nv == v && nb == b { e } else { self.let_expr(n, nty, nv, nb) } }
            ExprNode::Proj(s, idx, t) => { let nt = self.lift_memo(t, amount, cutoff, memo); if nt == t { e } else { self.proj(s, idx, nt) } }
        };
        memo.insert((e, cutoff), result);
        result
    }

    /// Substitute `BVar(0)` with `arg` and decrement outer BVars by 1.
    pub fn instantiate(&mut self, e: TermId, arg: TermId) -> TermId {
        let mut memo: FxHashMap<(TermId, u32), TermId> = FxHashMap::default();
        self.instantiate_memo(e, arg, 0, &mut memo)
    }
    fn instantiate_memo(&mut self, e: TermId, arg: TermId, depth: u32, memo: &mut FxHashMap<(TermId, u32), TermId>) -> TermId {
        if self.lbr(e) <= depth { return e; }
        if let Some(&c) = memo.get(&(e, depth)) { return c; }
        let result = match self.get(e).clone() {
            ExprNode::BVar(i) => if i == depth { self.lift(arg, depth, 0) } else if i > depth { self.bvar(i - 1) } else { e },
            ExprNode::FVar(_) | ExprNode::Sort(_) | ExprNode::Const(_, _) | ExprNode::LitNat(_) | ExprNode::LitStr(_) => e,
            ExprNode::App(f, a) => { let nf = self.instantiate_memo(f, arg, depth, memo); let na = self.instantiate_memo(a, arg, depth, memo); if nf == f && na == a { e } else { self.app(nf, na) } }
            ExprNode::Lam(n, ty, b, bi) => { let nty = self.instantiate_memo(ty, arg, depth, memo); let nb = self.instantiate_memo(b, arg, depth + 1, memo); if nty == ty && nb == b { e } else { self.lam(n, nty, nb, bi) } }
            ExprNode::Pi(n, ty, b, bi) => { let nty = self.instantiate_memo(ty, arg, depth, memo); let nb = self.instantiate_memo(b, arg, depth + 1, memo); if nty == ty && nb == b { e } else { self.pi(n, nty, nb, bi) } }
            ExprNode::Let(n, ty, v, b) => { let nty = self.instantiate_memo(ty, arg, depth, memo); let nv = self.instantiate_memo(v, arg, depth, memo); let nb = self.instantiate_memo(b, arg, depth + 1, memo); if nty == ty && nv == v && nb == b { e } else { self.let_expr(n, nty, nv, nb) } }
            ExprNode::Proj(s, idx, t) => { let nt = self.instantiate_memo(t, arg, depth, memo); if nt == t { e } else { self.proj(s, idx, nt) } }
        };
        memo.insert((e, depth), result);
        result
    }

    /// Replace `FVar(fv)` with `BVar(0)` (shifting existing BVars up by 1).
    pub fn abstract_fvar(&mut self, e: TermId, fv: FVarId) -> TermId {
        let mut memo: FxHashMap<(TermId, u32), TermId> = FxHashMap::default();
        self.abstract_fvar_memo(e, fv, 0, &mut memo)
    }
    fn abstract_fvar_memo(&mut self, e: TermId, fv: FVarId, depth: u32, memo: &mut FxHashMap<(TermId, u32), TermId>) -> TermId {
        if !self.node_has_fvar(e) && self.lbr(e) <= depth { return e; }
        if let Some(&c) = memo.get(&(e, depth)) { return c; }
        let result = match self.get(e).clone() {
            ExprNode::FVar(id) if id == fv => self.bvar(depth),
            ExprNode::BVar(i) if i >= depth => self.bvar(i + 1),
            ExprNode::BVar(_) | ExprNode::FVar(_) | ExprNode::Sort(_) | ExprNode::Const(_, _) | ExprNode::LitNat(_) | ExprNode::LitStr(_) => e,
            ExprNode::App(f, a) => { let nf = self.abstract_fvar_memo(f, fv, depth, memo); let na = self.abstract_fvar_memo(a, fv, depth, memo); if nf == f && na == a { e } else { self.app(nf, na) } }
            ExprNode::Lam(n, ty, b, bi) => { let nty = self.abstract_fvar_memo(ty, fv, depth, memo); let nb = self.abstract_fvar_memo(b, fv, depth + 1, memo); if nty == ty && nb == b { e } else { self.lam(n, nty, nb, bi) } }
            ExprNode::Pi(n, ty, b, bi) => { let nty = self.abstract_fvar_memo(ty, fv, depth, memo); let nb = self.abstract_fvar_memo(b, fv, depth + 1, memo); if nty == ty && nb == b { e } else { self.pi(n, nty, nb, bi) } }
            ExprNode::Let(n, ty, v, b) => { let nty = self.abstract_fvar_memo(ty, fv, depth, memo); let nv = self.abstract_fvar_memo(v, fv, depth, memo); let nb = self.abstract_fvar_memo(b, fv, depth + 1, memo); if nty == ty && nv == v && nb == b { e } else { self.let_expr(n, nty, nv, nb) } }
            ExprNode::Proj(s, idx, t) => { let nt = self.abstract_fvar_memo(t, fv, depth, memo); if nt == t { e } else { self.proj(s, idx, nt) } }
        };
        memo.insert((e, depth), result);
        result
    }

    pub fn instantiate_levels(&mut self, e: TermId, params: &[String], args: &[LevelId]) -> TermId {
        if params.is_empty() {
            return e;
        }
        let mut memo: FxHashMap<TermId, TermId> = FxHashMap::default();
        self.instantiate_levels_memo(e, params, args, &mut memo)
    }

    fn instantiate_levels_memo(
        &mut self,
        e: TermId,
        params: &[String],
        args: &[LevelId],
        memo: &mut FxHashMap<TermId, TermId>,
    ) -> TermId {
        if let Some(&cached) = memo.get(&e) {
            return cached;
        }
        let result = match self.get(e).clone() {
            ExprNode::BVar(_) | ExprNode::FVar(_) | ExprNode::LitNat(_) | ExprNode::LitStr(_) => e,
            ExprNode::Sort(l) => {
                let nl = self.levels.instantiate(l, params, args);
                self.sort(nl)
            }
            ExprNode::Const(n, ls) => {
                let nls = ls
                    .into_iter()
                    .map(|l| self.levels.instantiate(l, params, args))
                    .collect();
                self.cnst(n, nls)
            }
            ExprNode::App(f, a) => {
                let nf = self.instantiate_levels_memo(f, params, args, memo);
                let na = self.instantiate_levels_memo(a, params, args, memo);
                self.app(nf, na)
            }
            ExprNode::Lam(n, ty, b, bi) => {
                let nty = self.instantiate_levels_memo(ty, params, args, memo);
                let nb = self.instantiate_levels_memo(b, params, args, memo);
                self.lam(n, nty, nb, bi)
            }
            ExprNode::Pi(n, ty, b, bi) => {
                let nty = self.instantiate_levels_memo(ty, params, args, memo);
                let nb = self.instantiate_levels_memo(b, params, args, memo);
                self.pi(n, nty, nb, bi)
            }
            ExprNode::Let(n, ty, v, b) => {
                let nty = self.instantiate_levels_memo(ty, params, args, memo);
                let nv = self.instantiate_levels_memo(v, params, args, memo);
                let nb = self.instantiate_levels_memo(b, params, args, memo);
                self.let_expr(n, nty, nv, nb)
            }
            ExprNode::Proj(s, idx, t) => {
                let nt = self.instantiate_levels_memo(t, params, args, memo);
                self.proj(s, idx, nt)
            }
        };
        memo.insert(e, result);
        result
    }

    /// Check if `Const(name, _)` occurs anywhere in `e`.
    pub fn mentions_const(&self, e: TermId, name: &str) -> bool {
        let mut stack = vec![e];
        let mut seen = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            match self.get(cur) {
                ExprNode::Const(n, _) if n == name => return true,
                ExprNode::App(f, a) => {
                    stack.push(*f);
                    stack.push(*a);
                }
                ExprNode::Lam(_, ty, b, _) | ExprNode::Pi(_, ty, b, _) => {
                    stack.push(*ty);
                    stack.push(*b);
                }
                ExprNode::Let(_, ty, v, b) => {
                    stack.push(*ty);
                    stack.push(*v);
                    stack.push(*b);
                }
                ExprNode::Proj(s, _, t) => {
                    if s == name {
                        return true;
                    }
                    stack.push(*t);
                }
                _ => {}
            }
        }
        false
    }

    /// Collect all directly referenced constant names in `e`.
    pub fn used_constants(&self, e: TermId) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut stack = vec![e];
        let mut seen = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            match self.get(cur) {
                ExprNode::Const(n, _) => {
                    out.insert(n.clone());
                }
                ExprNode::App(f, a) => {
                    stack.push(*f);
                    stack.push(*a);
                }
                ExprNode::Lam(_, ty, b, _) | ExprNode::Pi(_, ty, b, _) => {
                    stack.push(*ty);
                    stack.push(*b);
                }
                ExprNode::Let(_, ty, v, b) => {
                    stack.push(*ty);
                    stack.push(*v);
                    stack.push(*b);
                }
                ExprNode::Proj(s, _, t) => {
                    out.insert(s.clone());
                    stack.push(*t);
                }
                _ => {}
            }
        }
        out
    }

    /// Canonical SHA-256 content hash of a term (alpha-invariant: binder names erased).
    pub fn content_hash(&self, e: TermId) -> DeclHash {
        let mut memo: FxHashMap<TermId, [u8; 32]> = FxHashMap::default();
        DeclHash(self.hash_term_merkle(e, &mut memo))
    }

    fn hash_level_bytes(&self, l: LevelId) -> [u8; 32] {
        let mut h = Sha256::new();
        self.hash_level(l, &mut h);
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        arr
    }

    fn hash_term_merkle(
        &self,
        e: TermId,
        memo: &mut FxHashMap<TermId, [u8; 32]>,
    ) -> [u8; 32] {
        if let Some(&cached) = memo.get(&e) {
            return cached;
        }
        let mut h = Sha256::new();
        match self.get(e) {
            ExprNode::BVar(i) => {
                h.update([0u8]);
                h.update(i.to_le_bytes());
            }
            ExprNode::FVar(fv) => {
                h.update([1u8]);
                h.update(fv.0.to_le_bytes());
            }
            ExprNode::Sort(l) => {
                h.update([2u8]);
                h.update(self.hash_level_bytes(*l));
            }
            ExprNode::Const(n, ls) => {
                h.update([3u8]);
                h.update((n.len() as u32).to_le_bytes());
                h.update(n.as_bytes());
                h.update((ls.len() as u32).to_le_bytes());
                for &l in ls {
                    h.update(self.hash_level_bytes(l));
                }
            }
            ExprNode::App(f, a) => {
                h.update([4u8]);
                h.update(self.hash_term_merkle(*f, memo));
                h.update(self.hash_term_merkle(*a, memo));
            }
            ExprNode::Lam(_, ty, b, _) => {
                h.update([5u8]);
                h.update(self.hash_term_merkle(*ty, memo));
                h.update(self.hash_term_merkle(*b, memo));
            }
            ExprNode::Pi(_, ty, b, _) => {
                h.update([6u8]);
                h.update(self.hash_term_merkle(*ty, memo));
                h.update(self.hash_term_merkle(*b, memo));
            }
            ExprNode::Let(_, ty, v, b) => {
                h.update([7u8]);
                h.update(self.hash_term_merkle(*ty, memo));
                h.update(self.hash_term_merkle(*v, memo));
                h.update(self.hash_term_merkle(*b, memo));
            }
            ExprNode::LitNat(n) => {
                h.update([8u8]);
                let dec = n.to_decimal_string();
                h.update((dec.len() as u32).to_le_bytes());
                h.update(dec.as_bytes());
            }
            ExprNode::LitStr(s) => {
                h.update([9u8]);
                h.update((s.len() as u32).to_le_bytes());
                h.update(s.as_bytes());
            }
            ExprNode::Proj(s, idx, t) => {
                h.update([10u8]);
                h.update((s.len() as u32).to_le_bytes());
                h.update(s.as_bytes());
                h.update(idx.to_le_bytes());
                h.update(self.hash_term_merkle(*t, memo));
            }
        }
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        memo.insert(e, arr);
        arr
    }

    fn hash_level(&self, l: LevelId, h: &mut Sha256) {
        match self.levels.get(l) {
            LevelNode::Zero => h.update([0u8]),
            LevelNode::Succ(inner) => {
                h.update([1u8]);
                self.hash_level(*inner, h);
            }
            LevelNode::Max(a, b) => {
                h.update([2u8]);
                self.hash_level(*a, h);
                self.hash_level(*b, h);
            }
            LevelNode::IMax(a, b) => {
                h.update([3u8]);
                self.hash_level(*a, h);
                self.hash_level(*b, h);
            }
            LevelNode::Param(p) => {
                h.update([4u8]);
                h.update((p.len() as u32).to_le_bytes());
                h.update(p.as_bytes());
            }
        }
    }

    /// Bounded diagnostic formatter for human-readable kernel error messages.
    pub fn fmt_short(&self, id: TermId, depth: usize) -> String {
        if depth == 0 {
            return "...".into();
        }
        match self.get(id) {
            ExprNode::BVar(i) => format!("#{i}"),
            ExprNode::FVar(fv) => format!("@fv{}", fv.0),
            ExprNode::Sort(l) => format!("Sort({l:?})"),
            ExprNode::Const(n, _) => n.clone(),
            ExprNode::LitNat(n) => n.to_decimal_string(),
            ExprNode::LitStr(s) => format!("{s:?}"),
            ExprNode::Proj(_s, i, t) => format!("({}.{i})", self.fmt_short(*t, depth - 1)),
            ExprNode::App(f, a) => {
                format!("({} {})", self.fmt_short(*f, depth - 1), self.fmt_short(*a, depth - 1))
            }
            ExprNode::Lam(n, d, b, _) => format!(
                "(fun {n} : {} => {})",
                self.fmt_short(*d, depth - 1),
                self.fmt_short(*b, depth - 1)
            ),
            ExprNode::Pi(n, d, b, _) => format!(
                "(∀ {n} : {}, {})",
                self.fmt_short(*d, depth - 1),
                self.fmt_short(*b, depth - 1)
            ),
            ExprNode::Let(n, _, v, b) => format!(
                "(let {n} := {} in {})",
                self.fmt_short(*v, depth - 1),
                self.fmt_short(*b, depth - 1)
            ),
        }
    }
}
