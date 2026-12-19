//! Lean 4 Universe Level Algebra (`P-I6`: Acyclic Universe Consistency).
//!
//! `Sort 0` = `Prop` (impredicative via `imax u 0 = 0`),
//! `Sort (u + 1)` = `Type u` (predicative, universe-polymorphic).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Hash-consed universe level index.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct LevelId(pub u32);

#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum LevelNode {
    Zero,
    Succ(LevelId),
    Max(LevelId, LevelId),
    IMax(LevelId, LevelId),
    Param(String),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LevelArena {
    nodes: Vec<LevelNode>,
    #[serde(skip)]
    intern: HashMap<LevelNode, LevelId>,
}

impl LevelArena {
    pub fn new() -> Self {
        let mut a = Self::default();
        a.zero();
        a
    }

    pub fn rebuild_intern(&mut self) {
        self.intern.clear();
        for (i, n) in self.nodes.iter().enumerate() {
            self.intern.insert(n.clone(), LevelId(i as u32));
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, id: LevelId) -> &LevelNode {
        &self.nodes[id.0 as usize]
    }

    fn alloc(&mut self, node: LevelNode) -> LevelId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = LevelId(self.nodes.len() as u32);
        self.nodes.push(node.clone());
        self.intern.insert(node, id);
        id
    }

    pub fn zero(&mut self) -> LevelId {
        self.alloc(LevelNode::Zero)
    }

    pub fn succ(&mut self, l: LevelId) -> LevelId {
        self.alloc(LevelNode::Succ(l))
    }

    pub fn param(&mut self, name: impl Into<String>) -> LevelId {
        self.alloc(LevelNode::Param(name.into()))
    }

    pub fn from_offset(&mut self, k: u32) -> LevelId {
        let mut l = self.zero();
        for _ in 0..k {
            l = self.succ(l);
        }
        l
    }

    pub fn is_zero(&self, l: LevelId) -> bool {
        matches!(self.get(l), LevelNode::Zero)
    }

    pub fn is_nonzero(&self, l: LevelId) -> bool {
        match self.get(l) {
            LevelNode::Zero | LevelNode::Param(_) => false,
            LevelNode::Succ(_) => true,
            LevelNode::Max(a, b) => self.is_nonzero(*a) || self.is_nonzero(*b),
            LevelNode::IMax(_, b) => self.is_nonzero(*b),
        }
    }

    /// Split `l` into `(base, offset)` where `l = base + offset`.
    pub fn to_offset(&self, mut l: LevelId) -> (LevelId, u32) {
        let mut off = 0;
        while let LevelNode::Succ(inner) = self.get(l) {
            l = *inner;
            off += 1;
        }
        (l, off)
    }

    pub fn max(&mut self, a: LevelId, b: LevelId) -> LevelId {
        if a == b {
            return a;
        }
        if self.is_zero(a) {
            return b;
        }
        if self.is_zero(b) {
            return a;
        }
        let (ba, oa) = self.to_offset(a);
        let (bb, ob) = self.to_offset(b);
        if ba == bb {
            return if oa >= ob { a } else { b };
        }
        if self.is_zero(ba) && oa <= ob {
            return b;
        }
        if self.is_zero(bb) && ob <= oa {
            return a;
        }
        if a.0 <= b.0 {
            self.alloc(LevelNode::Max(a, b))
        } else {
            self.alloc(LevelNode::Max(b, a))
        }
    }

    /// Impredicative max: `imax u 0 = 0`, `imax u (v + 1) = max u (v + 1)`.
    pub fn imax(&mut self, a: LevelId, b: LevelId) -> LevelId {
        if self.is_zero(b) {
            return self.zero();
        }
        if self.is_nonzero(b) {
            return self.max(a, b);
        }
        if self.is_zero(a) || a == b {
            return b;
        }
        self.alloc(LevelNode::IMax(a, b))
    }

    pub fn instantiate(&mut self, l: LevelId, params: &[String], args: &[LevelId]) -> LevelId {
        match self.get(l).clone() {
            LevelNode::Zero => l,
            LevelNode::Succ(inner) => {
                let i = self.instantiate(inner, params, args);
                self.succ(i)
            }
            LevelNode::Max(a, b) => {
                let na = self.instantiate(a, params, args);
                let nb = self.instantiate(b, params, args);
                self.max(na, nb)
            }
            LevelNode::IMax(a, b) => {
                let na = self.instantiate(a, params, args);
                let nb = self.instantiate(b, params, args);
                self.imax(na, nb)
            }
            LevelNode::Param(p) => {
                if let Some(pos) = params.iter().position(|x| x == &p) {
                    args.get(pos).copied().unwrap_or(l)
                } else {
                    l
                }
            }
        }
    }

    /// Semantic `l1 >= l2` for all universe parameter assignments.
    pub fn is_geq(&mut self, l1: LevelId, l2: LevelId) -> bool {
        self.is_geq_with_balance(l1, l2, 0)
    }

    fn is_geq_with_balance(&mut self, l1: LevelId, l2: LevelId, bal: i32) -> bool {
        if l1 == l2 && bal >= 0 {
            return true;
        }
        let (b1, o1) = self.to_offset(l1);
        let (b2, o2) = self.to_offset(l2);
        let bal = bal + (o1 as i32) - (o2 as i32);
        if b1 == b2 && bal >= 0 {
            return true;
        }
        if self.is_zero(b2) && bal >= 0 {
            return true;
        }
        match (self.get(b1).clone(), self.get(b2).clone()) {
            (_, LevelNode::Max(x, y)) => {
                self.is_geq_with_balance(b1, x, bal) && self.is_geq_with_balance(b1, y, bal)
            }
            (LevelNode::Max(x, y), _) => {
                self.is_geq_with_balance(x, b2, bal) || self.is_geq_with_balance(y, b2, bal)
            }
            (_, LevelNode::IMax(x, y)) => {
                // Sound: imax(x, y) <= max(x, y)
                self.is_geq_with_balance(b1, x, bal) && self.is_geq_with_balance(b1, y, bal)
            }
            (LevelNode::IMax(_, y), _) => self.is_geq_with_balance(y, b2, bal),
            _ => false,
        }
    }

    pub fn is_def_eq(&mut self, l1: LevelId, l2: LevelId) -> bool {
        l1 == l2 || (self.is_geq(l1, l2) && self.is_geq(l2, l1))
    }
}
