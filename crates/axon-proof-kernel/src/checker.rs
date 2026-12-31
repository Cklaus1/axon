//! Layer-0 Trusted Lean 4 CIC Typechecker, Fast Reducer, Positivity & Axiom Gate.
//!
//! Enforces:
//!   - `P-I1`: Tiny self-contained TCB (no SMT/SAT/LLM/LSP)
//!   - `P-I2`: Transitive `VerdictAxioms` closure; hard-rejects `sorry`/`admit`/`native_decide`/`unsafe`
//!   - `P-I5`: Strict positivity for inductives & guarded termination
//!   - `P-I6`: Acyclic universe consistency (`Type u : Type (u + 1)`, never `Type : Type`)
//!   - `P-I9`: Deterministic `step_budget` fuel

use crate::bigint::BigNat;
use crate::expr::{BinderInfo, DeclHash, ExprArena, ExprNode, FVarId, TermId};
use crate::level::LevelId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use crate::expr::FxHashMap;

pub const PROOF_CERT_SCHEMA: &str = "axon.proof.cert/1";

pub const BANNED_AXIOMS: &[&str] = &[
    "sorry",
    "sorryAx",
    "admit",
    "native_decide",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
    "unsafe_assume",
    "axiom_unsound",
];

pub const STANDARD_CLASSICAL_AXIOMS: &[&str] = &[
    "propext",
    "Quot.sound",
    "Classical.choice",
    "funext",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum ReducibilityHint {
    Opaque,
    Regular(u32),
    Abbrev,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CtorInfo {
    pub name: String,
    pub ind_name: String,
    pub ctor_idx: u16,
    pub num_params: u16,
    pub num_fields: u16,
    pub level_params: Vec<String>,
    pub ty: TermId,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecRule {
    pub ctor_name: String,
    pub num_fields: u16,
    pub rhs: TermId,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecInfo {
    pub name: String,
    pub ind_name: String,
    pub level_params: Vec<String>,
    pub num_params: u16,
    pub num_indices: u16,
    pub num_motives: u16,
    pub num_minors: u16,
    pub ty: TermId,
    pub rules: Vec<RecRule>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndInfo {
    pub name: String,
    pub level_params: Vec<String>,
    pub num_params: u16,
    pub num_indices: u16,
    pub ty: TermId,
    pub ctors: Vec<String>,
    pub is_rec: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Decl {
    Axiom {
        name: String,
        level_params: Vec<String>,
        ty: TermId,
    },
    Definition {
        name: String,
        level_params: Vec<String>,
        ty: TermId,
        val: TermId,
        hint: ReducibilityHint,
    },
    Theorem {
        name: String,
        level_params: Vec<String>,
        ty: TermId,
        val: TermId,
    },
    Opaque {
        name: String,
        level_params: Vec<String>,
        ty: TermId,
        val: TermId,
    },
    Inductive(IndInfo),
    Constructor(CtorInfo),
    Recursor(RecInfo),
    Quot {
        name: String,
        level_params: Vec<String>,
        ty: TermId,
    },
}

impl Decl {
    pub fn name(&self) -> &str {
        match self {
            Decl::Axiom { name, .. }
            | Decl::Definition { name, .. }
            | Decl::Theorem { name, .. }
            | Decl::Opaque { name, .. }
            | Decl::Quot { name, .. } => name,
            Decl::Inductive(i) => &i.name,
            Decl::Constructor(c) => &c.name,
            Decl::Recursor(r) => &r.name,
        }
    }

    pub fn level_params(&self) -> &[String] {
        match self {
            Decl::Axiom { level_params, .. }
            | Decl::Definition { level_params, .. }
            | Decl::Theorem { level_params, .. }
            | Decl::Opaque { level_params, .. }
            | Decl::Quot { level_params, .. } => level_params,
            Decl::Inductive(i) => &i.level_params,
            Decl::Constructor(c) => &c.level_params,
            Decl::Recursor(r) => &r.level_params,
        }
    }

    pub fn ty(&self) -> TermId {
        match self {
            Decl::Axiom { ty, .. }
            | Decl::Definition { ty, .. }
            | Decl::Theorem { ty, .. }
            | Decl::Opaque { ty, .. }
            | Decl::Quot { ty, .. } => *ty,
            Decl::Inductive(i) => i.ty,
            Decl::Constructor(c) => c.ty,
            Decl::Recursor(r) => r.ty,
        }
    }

    pub fn val(&self) -> Option<TermId> {
        match self {
            Decl::Definition { val, .. } | Decl::Theorem { val, .. } | Decl::Opaque { val, .. } => {
                Some(*val)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerdictAxioms {
    pub axioms_used: Vec<String>,
    pub banned_axioms_found: Vec<String>,
    pub zero_axioms_constructive: bool,
    pub zero_banned_axioms: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum CheckVerdict {
    Proved,
    RejectedAxiom,
    TypeError,
    PositivityError,
    UniverseError,
    StepBudgetExceeded,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofCertificate {
    pub schema: String,
    pub decl_name: String,
    pub decl_hash: String,
    pub type_hash: String,
    pub verdict: CheckVerdict,
    pub steps_used: u64,
    pub step_budget: u64,
    pub verdict_axioms: VerdictAxioms,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelError {
    UnknownConst(String),
    UnknownFVar(FVarId),
    LevelParamCountMismatch { name: String, expected: usize, got: usize },
    ExpectedSort { got: TermId },
    ExpectedPi { got: TermId },
    TypeMismatch { expected: TermId, actual: TermId },
    TheoremMustBeProp,
    BannedAxiom { axioms: Vec<String> },
    NonPositiveInductive { ind: String, ctor: String },
    InvalidProjection { struct_name: String, field_idx: u16 },
    StepBudgetExceeded { budget: u64 },
    UnboundBVar(u32),
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KernelError {}

/// Trusted Layer-0 Environment holding verified declarations.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct KernelEnv {
    pub arena: ExprArena,
    pub decls: BTreeMap<String, Decl>,
    pub hashes: BTreeMap<String, DeclHash>,
    /// Allow registering standard classical axioms (`propext`, `Quot.sound`, `Classical.choice`).
    pub allow_classical_axioms: bool,
    #[serde(skip)]
    pub decl_axioms: FxHashMap<String, VerdictAxioms>,
}

#[derive(Clone)]
struct LocalEntry {
    ty: TermId,
    val: Option<TermId>,
}

struct CheckState<'a> {
    env: &'a mut KernelEnv,
    locals: FxHashMap<FVarId, LocalEntry>,
    next_fvar: u32,
    steps: u64,
    budget: u64,
    type_cache: FxHashMap<TermId, TermId>,
    whnf_cache: FxHashMap<TermId, TermId>,
    def_eq_cache: FxHashMap<(TermId, TermId), bool>,
}

impl KernelEnv {
    pub fn new() -> Self {
        Self {
            arena: ExprArena::new(),
            decls: BTreeMap::new(),
            hashes: BTreeMap::new(),
            allow_classical_axioms: true,
            decl_axioms: FxHashMap::default(),
        }
    }

    /// Bootstrap primitive kernel types (`Nat`, `Bool`, `String`, `Eq`, `True`, `False`, `Quot`)
    /// so literals, kernel `Nat` reduction, `Eq.refl`, and quotients work immediately.
    pub fn init_primitives(&mut self) {
        let type0 = self.arena.type0();
        let prop = self.arena.prop();

        // Nat : Type 0, Nat.zero : Nat, Nat.succ : Nat -> Nat
        let nat = self.arena.cnst("Nat", vec![]);
        let nat_succ_ty = self.arena.arrow(nat, nat);
        self.insert_trusted_primitive(Decl::Inductive(IndInfo {
            name: "Nat".into(),
            level_params: vec![],
            num_params: 0,
            num_indices: 0,
            ty: type0,
            ctors: vec!["Nat.zero".into(), "Nat.succ".into()],
            is_rec: true,
        }));
        self.insert_trusted_primitive(Decl::Constructor(CtorInfo {
            name: "Nat.zero".into(),
            ind_name: "Nat".into(),
            ctor_idx: 0,
            num_params: 0,
            num_fields: 0,
            level_params: vec![],
            ty: nat,
        }));
        self.insert_trusted_primitive(Decl::Constructor(CtorInfo {
            name: "Nat.succ".into(),
            ind_name: "Nat".into(),
            ctor_idx: 1,
            num_params: 0,
            num_fields: 1,
            level_params: vec![],
            ty: nat_succ_ty,
        }));

        // Nat binary ops (kernel-reduced on Nat literals)
        let nat_to_nat = self.arena.arrow(nat, nat);
        let nat_bin = self.arena.arrow(nat, nat_to_nat);
        for op in ["Nat.add", "Nat.sub", "Nat.mul", "Nat.div", "Nat.mod", "Nat.pow", "Nat.gcd"] {
            self.insert_trusted_primitive(Decl::Axiom {
                name: op.into(),
                level_params: vec![],
                ty: nat_bin,
            });
        }

        // Bool : Type 0, Bool.false, Bool.true
        let bool_ty = self.arena.cnst("Bool", vec![]);
        self.insert_trusted_primitive(Decl::Inductive(IndInfo {
            name: "Bool".into(),
            level_params: vec![],
            num_params: 0,
            num_indices: 0,
            ty: type0,
            ctors: vec!["Bool.false".into(), "Bool.true".into()],
            is_rec: false,
        }));
        for (idx, cname) in ["Bool.false", "Bool.true"].iter().enumerate() {
            self.insert_trusted_primitive(Decl::Constructor(CtorInfo {
                name: (*cname).into(),
                ind_name: "Bool".into(),
                ctor_idx: idx as u16,
                num_params: 0,
                num_fields: 0,
                level_params: vec![],
                ty: bool_ty,
            }));
        }
        let nat_to_bool = self.arena.arrow(nat, bool_ty);
        let nat_cmp = self.arena.arrow(nat, nat_to_bool);
        for cmp in ["Nat.beq", "Nat.ble"] {
            self.insert_trusted_primitive(Decl::Axiom {
                name: cmp.into(),
                level_params: vec![],
                ty: nat_cmp,
            });
        }

        // String : Type 0
        self.insert_trusted_primitive(Decl::Inductive(IndInfo {
            name: "String".into(),
            level_params: vec![],
            num_params: 0,
            num_indices: 0,
            ty: type0,
            ctors: vec![],
            is_rec: false,
        }));

        // True : Prop, True.intro : True
        let true_c = self.arena.cnst("True", vec![]);
        self.insert_trusted_primitive(Decl::Inductive(IndInfo {
            name: "True".into(),
            level_params: vec![],
            num_params: 0,
            num_indices: 0,
            ty: prop,
            ctors: vec!["True.intro".into()],
            is_rec: false,
        }));
        self.insert_trusted_primitive(Decl::Constructor(CtorInfo {
            name: "True.intro".into(),
            ind_name: "True".into(),
            ctor_idx: 0,
            num_params: 0,
            num_fields: 0,
            level_params: vec![],
            ty: true_c,
        }));

        // False : Prop (0 constructors)
        self.insert_trusted_primitive(Decl::Inductive(IndInfo {
            name: "False".into(),
            level_params: vec![],
            num_params: 0,
            num_indices: 0,
            ty: prop,
            ctors: vec![],
            is_rec: false,
        }));

        // Eq.{u} : {a : Sort u} -> a -> a -> Prop
        // Eq.refl.{u} : {a : Sort u} -> (x : a) -> Eq.{u} a x x
        let u = self.arena.levels.param("u");
        let sort_u = self.arena.sort(u);
        let b0 = self.arena.bvar(0);
        let b1 = self.arena.bvar(1);
        let b2 = self.arena.bvar(2);
        let eq_ty_inner = self.arena.pi("y", b1, prop, BinderInfo::Default);
        let eq_ty_mid = self.arena.pi("x", b0, eq_ty_inner, BinderInfo::Default);
        let eq_ty = self.arena.pi("a", sort_u, eq_ty_mid, BinderInfo::Implicit);
        self.insert_trusted_primitive(Decl::Inductive(IndInfo {
            name: "Eq".into(),
            level_params: vec!["u".into()],
            num_params: 2,
            num_indices: 1,
            ty: eq_ty,
            ctors: vec!["Eq.refl".into()],
            is_rec: false,
        }));
        let eq_c = self.arena.cnst("Eq", vec![u]);
        let eq_a_x_x = self.arena.app_n(eq_c, &[b1, b0, b0]);
        let eq_refl_mid = self.arena.pi("x", b0, eq_a_x_x, BinderInfo::Default);
        let eq_refl_ty = self.arena.pi("a", sort_u, eq_refl_mid, BinderInfo::Implicit);
        self.insert_trusted_primitive(Decl::Constructor(CtorInfo {
            name: "Eq.refl".into(),
            ind_name: "Eq".into(),
            ctor_idx: 0,
            num_params: 2,
            num_fields: 0,
            level_params: vec!["u".into()],
            ty: eq_refl_ty,
        }));

        // Quot.{u} : {a : Sort u} -> (a -> a -> Prop) -> Sort u
        // Quot.mk.{u} : {a : Sort u} -> (r : a -> a -> Prop) -> a -> Quot.{u} a r
        let rel_ty = {
            let b0 = self.arena.bvar(0);
            let b1 = self.arena.bvar(1);
            let inner = self.arena.pi("_", b1, prop, BinderInfo::Default);
            self.arena.pi("_", b0, inner, BinderInfo::Default)
        };
        let quot_ty = {
            let inner = self.arena.pi("r", rel_ty, sort_u, BinderInfo::Default);
            self.arena.pi("a", sort_u, inner, BinderInfo::Implicit)
        };
        self.insert_trusted_primitive(Decl::Quot {
            name: "Quot".into(),
            level_params: vec!["u".into()],
            ty: quot_ty,
        });
        let quot_c = self.arena.cnst("Quot", vec![u]);
        let quot_mk_ret = self.arena.app_n(quot_c, &[b2, b1]);
        let quot_mk_ty = {
            let inner = self.arena.pi("x", b1, quot_mk_ret, BinderInfo::Default);
            let mid = self.arena.pi("r", rel_ty, inner, BinderInfo::Default);
            self.arena.pi("a", sort_u, mid, BinderInfo::Implicit)
        };
        self.insert_trusted_primitive(Decl::Quot {
            name: "Quot.mk".into(),
            level_params: vec!["u".into()],
            ty: quot_mk_ty,
        });

        // Quot.lift.{u, v} : {a : Sort u} -> {r : a -> a -> Prop} -> {b : Sort v}
        //   -> (f : a -> b) -> ((x y : a) -> r x y -> Eq.{v} b (f x) (f y)) -> Quot.{u} a r -> b
        let v = self.arena.levels.param("v");
        let sort_v = self.arena.sort(v);
        let eq_v = self.arena.cnst("Eq", vec![v]);
        let quot_lift_ty = {
            let b0 = self.arena.bvar(0);
            let b1 = self.arena.bvar(1);
            let b2 = self.arena.bvar(2);
            let b3 = self.arena.bvar(3);
            let b4 = self.arena.bvar(4);
            let f_ty = self.arena.pi("_", b2, b1, BinderInfo::Default);
            // h : (x : a) -> (y : a) -> r x y -> Eq.{v} b (f x) (f y)
            let fx = self.arena.app(b3, b2);
            let fy = self.arena.app(b3, b1);
            let eq_fx_fy = self.arena.app_n(eq_v, &[b4, fx, fy]);
            let r_xy = self.arena.app_n(b4, &[b1, b0]);
            let h_inner2 = self.arena.pi("_", r_xy, eq_fx_fy, BinderInfo::Default);
            let h_inner1 = self.arena.pi("y", b4, h_inner2, BinderInfo::Default);
            let h_ty = self.arena.pi("x", b3, h_inner1, BinderInfo::Default);
            let q_ty = self.arena.app_n(quot_c, &[b4, b3]);
            let s5 = self.arena.pi("q", q_ty, b3, BinderInfo::Default);
            let s4 = self.arena.pi("h", h_ty, s5, BinderInfo::Default);
            let s3 = self.arena.pi("f", f_ty, s4, BinderInfo::Default);
            let s2 = self.arena.pi("b", sort_v, s3, BinderInfo::Implicit);
            let s1 = self.arena.pi("r", rel_ty, s2, BinderInfo::Implicit);
            self.arena.pi("a", sort_u, s1, BinderInfo::Implicit)
        };
        self.insert_trusted_primitive(Decl::Quot {
            name: "Quot.lift".into(),
            level_params: vec!["u".into(), "v".into()],
            ty: quot_lift_ty,
        });

        // Quot.ind.{u} : {a : Sort u} -> {r : a -> a -> Prop} -> {b : Quot.{u} a r -> Prop}
        //   -> ((x : a) -> b (Quot.mk.{u} a r x)) -> (q : Quot.{u} a r) -> b q
        let quot_mk_c = self.arena.cnst("Quot.mk", vec![u]);
        let quot_ind_ty = {
            let b0 = self.arena.bvar(0);
            let b1 = self.arena.bvar(1);
            let b2 = self.arena.bvar(2);
            let b3 = self.arena.bvar(3);
            let q_ar_for_b = self.arena.app_n(quot_c, &[b1, b0]);
            let b_ty = self.arena.pi("_", q_ar_for_b, prop, BinderInfo::Default);
            let mk_x = self.arena.app_n(quot_mk_c, &[b3, b2, b0]);
            let b_mk_x = self.arena.app(b1, mk_x);
            let h_ty = self.arena.pi("x", b2, b_mk_x, BinderInfo::Default);
            let q_ar_for_q = self.arena.app_n(quot_c, &[b3, b2]);
            let b_q = self.arena.app(b2, b0);
            let s4 = self.arena.pi("q", q_ar_for_q, b_q, BinderInfo::Default);
            let s3 = self.arena.pi("h", h_ty, s4, BinderInfo::Default);
            let s2 = self.arena.pi("b", b_ty, s3, BinderInfo::Implicit);
            let s1 = self.arena.pi("r", rel_ty, s2, BinderInfo::Implicit);
            self.arena.pi("a", sort_u, s1, BinderInfo::Implicit)
        };
        self.insert_trusted_primitive(Decl::Quot {
            name: "Quot.ind".into(),
            level_params: vec!["u".into()],
            ty: quot_ind_ty,
        });

        // Quot.sound.{u} : {a : Sort u} -> {r : a -> a -> Prop} -> {x y : a}
        //   -> r x y -> Eq.{u} (Quot.{u} a r) (Quot.mk.{u} a r x) (Quot.mk.{u} a r y)
        let quot_sound_ty = {
            let b0 = self.arena.bvar(0);
            let b1 = self.arena.bvar(1);
            let b2 = self.arena.bvar(2);
            let b3 = self.arena.bvar(3);
            let b4 = self.arena.bvar(4);
            let q_ar = self.arena.app_n(quot_c, &[b4, b3]);
            let mk_x = self.arena.app_n(quot_mk_c, &[b4, b3, b2]);
            let mk_y = self.arena.app_n(quot_mk_c, &[b4, b3, b1]);
            let eq_mk = self.arena.app_n(eq_c, &[q_ar, mk_x, mk_y]);
            let r_xy = self.arena.app_n(b2, &[b1, b0]);
            let s4 = self.arena.pi("_", r_xy, eq_mk, BinderInfo::Default);
            let s3 = self.arena.pi("y", b2, s4, BinderInfo::Implicit);
            let s2 = self.arena.pi("x", b1, s3, BinderInfo::Implicit);
            let s1 = self.arena.pi("r", rel_ty, s2, BinderInfo::Implicit);
            self.arena.pi("a", sort_u, s1, BinderInfo::Implicit)
        };
        self.insert_trusted_primitive(Decl::Axiom {
            name: "Quot.sound".into(),
            level_params: vec!["u".into()],
            ty: quot_sound_ty,
        });
    }

    fn insert_trusted_primitive(&mut self, decl: Decl) {
        let name = decl.name().to_string();
        let h = self.arena.content_hash(decl.ty());
        let mut roots = vec![decl.ty()];
        if let Some(v) = decl.val() {
            roots.push(v);
        }
        let mut ax = self.collect_axioms(&roots);
        if matches!(decl, Decl::Axiom { .. }) && !is_kernel_nat_builtin(&name)
            && !ax.axioms_used.contains(&name)
        {
            ax.axioms_used.push(name.clone());
            ax.zero_axioms_constructive = false;
        }
        self.decl_axioms.insert(name.clone(), ax);
        self.hashes.insert(name.clone(), h);
        self.decls.insert(name, decl);
    }

    /// Compute transitive `VerdictAxioms` closure across the constant DAG (`P-I2`).
    pub fn collect_axioms(&self, roots: &[TermId]) -> VerdictAxioms {
        let mut stack: Vec<String> = Vec::new();
        for &r in roots {
            for c in self.arena.used_constants(r) {
                stack.push(c);
            }
        }
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut axioms: BTreeSet<String> = BTreeSet::new();
        let mut banned: BTreeSet<String> = BTreeSet::new();

        while let Some(name) = stack.pop() {
            if !visited.insert(name.clone()) {
                continue;
            }
            if is_banned_axiom_name(&name) {
                banned.insert(name.clone());
                axioms.insert(name);
                continue;
            }
            if let Some(cached) = self.decl_axioms.get(&name) {
                for a in &cached.axioms_used {
                    axioms.insert(a.clone());
                }
                for b in &cached.banned_axioms_found {
                    banned.insert(b.clone());
                }
                continue;
            }
            if let Some(d) = self.decls.get(&name) {
                match d {
                    Decl::Axiom { name: an, ty, .. } => {
                        // Built-in kernel-reduced Nat ops are not classical axioms.
                        if !is_kernel_nat_builtin(an) {
                            axioms.insert(an.clone());
                        }
                        for c in self.arena.used_constants(*ty) {
                            stack.push(c);
                        }
                    }
                    _ => {
                        for c in self.arena.used_constants(d.ty()) {
                            stack.push(c);
                        }
                        if let Some(v) = d.val() {
                            for c in self.arena.used_constants(v) {
                                stack.push(c);
                            }
                        }
                    }
                }
            }
        }

        let axioms_used: Vec<String> = axioms.into_iter().collect();
        let banned_axioms_found: Vec<String> = banned.into_iter().collect();
        VerdictAxioms {
            zero_axioms_constructive: axioms_used.is_empty(),
            zero_banned_axioms: banned_axioms_found.is_empty(),
            axioms_used,
            banned_axioms_found,
        }
    }

    /// Typecheck and register a declaration inside Layer 0, issuing a signed `ProofCertificate`.
    pub fn add_decl(&mut self, decl: Decl, step_budget: u64) -> ProofCertificate {
        let name = decl.name().to_string();
        let ty_hash = self.arena.content_hash(decl.ty());
        let type_hash = ty_hash.to_hex();

        // P-I2: hard-reject any banned axiom name itself or in transitive closure.
        let mut roots = vec![decl.ty()];
        if let Some(v) = decl.val() {
            roots.push(v);
        }
        let mut ax = self.collect_axioms(&roots);
        if is_banned_axiom_name(&name) && !ax.banned_axioms_found.contains(&name) {
            ax.banned_axioms_found.push(name.clone());
            ax.zero_banned_axioms = false;
        }
        if !ax.zero_banned_axioms {
            return ProofCertificate {
                schema: PROOF_CERT_SCHEMA.into(),
                decl_name: name,
                decl_hash: String::new(),
                type_hash,
                verdict: CheckVerdict::RejectedAxiom,
                steps_used: 0,
                step_budget,
                verdict_axioms: ax.clone(),
                error: Some(format!("banned axioms detected: {:?}", ax.banned_axioms_found)),
            };
        }
        if matches!(decl, Decl::Axiom { .. })
            && !self.allow_classical_axioms
            && !STANDARD_CLASSICAL_AXIOMS.contains(&name.as_str())
        {
            return ProofCertificate {
                schema: PROOF_CERT_SCHEMA.into(),
                decl_name: name,
                decl_hash: String::new(),
                type_hash,
                verdict: CheckVerdict::RejectedAxiom,
                steps_used: 0,
                step_budget,
                verdict_axioms: ax,
                error: Some("custom axioms disabled in constructive mode".into()),
            };
        }

        // Strict positivity check for constructors (P-I5).
        if let Decl::Constructor(ref cinfo) = decl {
            if !self.check_strict_positivity(&cinfo.ind_name, cinfo.ty) {
                return ProofCertificate {
                    schema: PROOF_CERT_SCHEMA.into(),
                    decl_name: name,
                    decl_hash: String::new(),
                    type_hash,
                    verdict: CheckVerdict::PositivityError,
                    steps_used: 0,
                    step_budget,
                    verdict_axioms: ax,
                    error: Some(format!(
                        "non-strictly-positive occurrence of '{}' in constructor '{}'",
                        cinfo.ind_name, cinfo.name
                    )),
                };
            }
        }

        let check_res = {
            let mut st = CheckState {
                env: self,
                locals: FxHashMap::default(),
                next_fvar: 1,
                steps: 0,
                budget: step_budget,
                type_cache: FxHashMap::default(),
                whnf_cache: FxHashMap::default(),
                def_eq_cache: FxHashMap::default(),
            };
            let res = st.check_decl(&decl);
            (res, st.steps)
        };

        let (res, steps_used) = check_res;
        match res {
            Ok(()) => {
                let decl_hash = match decl.val() {
                    Some(v) => {
                        let vh = self.arena.content_hash(v);
                        let mut comb = [0u8; 64];
                        comb[..32].copy_from_slice(&ty_hash.0);
                        comb[32..].copy_from_slice(&vh.0);
                        DeclHash::from_name_and_bytes(&name, &comb)
                    }
                    None => ty_hash,
                };
                self.hashes.insert(name.clone(), decl_hash);
                let is_axiom = matches!(decl, Decl::Axiom { .. });
                self.decls.insert(name.clone(), decl);
                {
                    let mut stored = ax.clone();
                    if is_axiom
                        && !is_kernel_nat_builtin(&name)
                        && !stored.axioms_used.contains(&name)
                    {
                        stored.axioms_used.push(name.clone());
                        stored.zero_axioms_constructive = false;
                    }
                    self.decl_axioms.insert(name.clone(), stored);
                }
                ProofCertificate {
                    schema: PROOF_CERT_SCHEMA.into(),
                    decl_name: name,
                    decl_hash: decl_hash.to_hex(),
                    type_hash,
                    verdict: CheckVerdict::Proved,
                    steps_used,
                    step_budget,
                    verdict_axioms: ax,
                    error: None,
                }
            }
            Err(e) => {
                let verdict = match e {
                    KernelError::StepBudgetExceeded { .. } => CheckVerdict::StepBudgetExceeded,
                    KernelError::BannedAxiom { .. } => CheckVerdict::RejectedAxiom,
                    KernelError::NonPositiveInductive { .. } => CheckVerdict::PositivityError,
                    KernelError::LevelParamCountMismatch { .. } => CheckVerdict::UniverseError,
                    _ => CheckVerdict::TypeError,
                };
                let err_msg = match &e {
                    KernelError::TypeMismatch { expected, actual } => format!(
                        "TypeMismatch {{ expected: {}, actual: {} }}",
                        self.arena.fmt_short(*expected, 6),
                        self.arena.fmt_short(*actual, 6),
                    ),
                    _ => e.to_string(),
                };
                ProofCertificate {
                    schema: PROOF_CERT_SCHEMA.into(),
                    decl_name: name,
                    decl_hash: String::new(),
                    type_hash,
                    verdict,
                    steps_used,
                    step_budget,
                    verdict_axioms: ax,
                    error: Some(err_msg),
                }
            }
        }
    }

    /// Check that `ind_name` appears ONLY strictly positively in `ctor_ty` (`P-I5`).
    /// Forbids `(I -> Prop) -> I`, negative occurrences in argument domains, and
    /// contravariant containers (`Cont I` where `Cont.mk : (a -> Prop) -> Cont a`).
    pub fn check_strict_positivity(&self, ind_name: &str, mut ty: TermId) -> bool {
        while let ExprNode::Pi(_, dom, cod, _) = self.arena.get(ty) {
            if !self.check_arg_strict_positive(ind_name, *dom, 0) {
                return false;
            }
            ty = *cod;
        }
        true
    }

    fn check_arg_strict_positive(&self, ind_name: &str, arg_ty: TermId, depth: usize) -> bool {
        if depth > 8 {
            return !self.arena.mentions_const(arg_ty, ind_name);
        }
        match self.arena.get(arg_ty) {
            ExprNode::Pi(_, dom, cod, _) => {
                // `ind_name` must NOT appear at all in the domain of an arrow inside a ctor argument!
                if self.arena.mentions_const(*dom, ind_name) {
                    return false;
                }
                self.check_arg_strict_positive(ind_name, *cod, depth + 1)
            }
            _ => {
                let (head, args) = self.arena.unfold_apps(arg_ty);
                match self.arena.get(head) {
                    ExprNode::Const(n, _) if n == ind_name => {
                        // Recursive occurrence `I a1 ... ak`: `I` must not appear inside its indices.
                        args.iter().all(|&a| !self.arena.mentions_const(a, ind_name))
                    }
                    ExprNode::Const(container, _) if self.arena.mentions_const(arg_ty, ind_name) => {
                        // Nested inductive occurrence `F p1 ... pk` (e.g. `Array Syntax`, `List Tree`):
                        // Sound iff `F` is a registered inductive with 0 indices whose constructors
                        // use every type parameter strictly positively, and each arg is strictly positive.
                        let Some(f_ind) = self.env_inductive(container) else {
                            return false;
                        };
                        if f_ind.num_indices != 0 || args.len() != f_ind.num_params as usize {
                            return false;
                        }
                        if !self.is_inductive_strictly_positive_in_params(container, depth + 1) {
                            return false;
                        }
                        args.iter()
                            .all(|&a| self.check_arg_strict_positive(ind_name, a, depth + 1))
                    }
                    _ => !self.arena.mentions_const(arg_ty, ind_name),
                }
            }
        }
    }

    fn env_inductive(&self, name: &str) -> Option<&IndInfo> {
        match self.decls.get(name) {
            Some(Decl::Inductive(ind)) => Some(ind),
            _ => None,
        }
    }

    /// Verify every constructor of `ind_name` uses its parameter binders strictly positively.
    fn is_inductive_strictly_positive_in_params(&self, ind_name: &str, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        let Some(ind) = self.env_inductive(ind_name) else {
            return false;
        };
        let n_params = ind.num_params as u32;
        if n_params == 0 {
            return true;
        }
        for cname in &ind.ctors {
            let Some(Decl::Constructor(cinfo)) = self.decls.get(cname) else {
                return false;
            };
            let mut ty = cinfo.ty;
            // Peel the `n_params` outer parameter binders; inside field `k` (0-indexed after params),
            // parameter `p` (0 <= p < n_params) is at De Bruijn index `(n_params - 1 - p) + field_idx`.
            for _ in 0..n_params {
                match self.arena.get(ty) {
                    ExprNode::Pi(_, _, cod, _) => ty = *cod,
                    _ => return false,
                }
            }
            let mut field_depth: u32 = 0;
            while let ExprNode::Pi(_, dom, cod, _) = self.arena.get(ty) {
                if !self.bvar_range_strictly_positive(*dom, field_depth, field_depth + n_params, ind_name, depth) {
                    return false;
                }
                field_depth += 1;
                ty = *cod;
            }
        }
        true
    }

    fn mentions_bvar_in_range(&self, e: TermId, lo: u32, hi: u32) -> bool {
        match self.arena.get(e) {
            ExprNode::BVar(i) => *i >= lo && *i < hi,
            ExprNode::App(f, a) => {
                self.mentions_bvar_in_range(*f, lo, hi) || self.mentions_bvar_in_range(*a, lo, hi)
            }
            ExprNode::Lam(_, d, b, _) | ExprNode::Pi(_, d, b, _) => {
                self.mentions_bvar_in_range(*d, lo, hi)
                    || self.mentions_bvar_in_range(*b, lo + 1, hi + 1)
            }
            ExprNode::Let(_, t, v, b) => {
                self.mentions_bvar_in_range(*t, lo, hi)
                    || self.mentions_bvar_in_range(*v, lo, hi)
                    || self.mentions_bvar_in_range(*b, lo + 1, hi + 1)
            }
            ExprNode::Proj(_, _, t) => self.mentions_bvar_in_range(*t, lo, hi),
            _ => false,
        }
    }

    fn bvar_range_strictly_positive(
        &self,
        arg_ty: TermId,
        lo: u32,
        hi: u32,
        owner_ind: &str,
        depth: usize,
    ) -> bool {
        if depth > 8 {
            return !self.mentions_bvar_in_range(arg_ty, lo, hi);
        }
        match self.arena.get(arg_ty) {
            ExprNode::Pi(_, dom, cod, _) => {
                if self.mentions_bvar_in_range(*dom, lo, hi) {
                    return false;
                }
                self.bvar_range_strictly_positive(*cod, lo + 1, hi + 1, owner_ind, depth + 1)
            }
            _ => {
                if !self.mentions_bvar_in_range(arg_ty, lo, hi) {
                    return true;
                }
                let (head, args) = self.arena.unfold_apps(arg_ty);
                match self.arena.get(head) {
                    ExprNode::BVar(_) => args.iter().all(|&a| !self.mentions_bvar_in_range(a, lo, hi)),
                    ExprNode::Const(container, _) => {
                        let Some(f_ind) = self.env_inductive(container) else {
                            return false;
                        };
                        if f_ind.num_indices != 0 || args.len() != f_ind.num_params as usize {
                            return false;
                        }
                        if container != owner_ind
                            && !self.is_inductive_strictly_positive_in_params(container, depth + 1)
                        {
                            return false;
                        }
                        args.iter()
                            .all(|&a| self.bvar_range_strictly_positive(a, lo, hi, owner_ind, depth + 1))
                    }
                    _ => false,
                }
            }
        }
    }
}

fn is_banned_axiom_name(name: &str) -> bool {
    BANNED_AXIOMS.iter().any(|&b| name == b || name.ends_with(&format!(".{b}")))
}

fn is_kernel_nat_builtin(name: &str) -> bool {
    matches!(
        name,
        "Nat.add" | "Nat.sub" | "Nat.mul" | "Nat.div" | "Nat.mod" | "Nat.pow" | "Nat.gcd" | "Nat.beq" | "Nat.ble"
    )
}

impl<'a> CheckState<'a> {
    fn tick(&mut self) -> Result<(), KernelError> {
        self.steps += 1;
        if self.steps > self.budget {
            Err(KernelError::StepBudgetExceeded { budget: self.budget })
        } else {
            Ok(())
        }
    }

    fn fresh_fvar(&mut self, ty: TermId, val: Option<TermId>) -> FVarId {
        let id = FVarId(self.next_fvar);
        self.next_fvar += 1;
        self.locals.insert(id, LocalEntry { ty, val });
        id
    }

    fn check_decl(&mut self, decl: &Decl) -> Result<(), KernelError> {
        let ty = decl.ty();
        let ty_sort = self.ensure_sort(ty)?;
        match decl {
            Decl::Axiom { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) | Decl::Quot { .. } => {
                Ok(())
            }
            Decl::Definition { val, .. } | Decl::Opaque { val, .. } => {
                let inferred = self.infer_type(*val)?;
                if !self.is_def_eq(inferred, ty)? {
                    return Err(KernelError::TypeMismatch { expected: ty, actual: inferred });
                }
                Ok(())
            }
            Decl::Theorem { val, .. } => {
                if !self.env.arena.levels.is_zero(ty_sort) {
                    return Err(KernelError::TheoremMustBeProp);
                }
                let inferred = self.infer_type(*val)?;
                if !self.is_def_eq(inferred, ty)? {
                    return Err(KernelError::TypeMismatch { expected: ty, actual: inferred });
                }
                Ok(())
            }
        }
    }

    fn ensure_sort(&mut self, e: TermId) -> Result<LevelId, KernelError> {
        let ty = self.infer_type(e)?;
        let wh = self.whnf(ty)?;
        match self.env.arena.get(wh) {
            ExprNode::Sort(l) => Ok(*l),
            _ => Err(KernelError::ExpectedSort { got: wh }),
        }
    }

    fn infer_type(&mut self, e: TermId) -> Result<TermId, KernelError> {
        self.tick()?;
        if let Some(&cached) = self.type_cache.get(&e) {
            return Ok(cached);
        }
        let res = match self.env.arena.get(e).clone() {
            ExprNode::BVar(i) => return Err(KernelError::UnboundBVar(i)),
            ExprNode::FVar(fv) => self
                .locals
                .get(&fv)
                .map(|l| l.ty)
                .ok_or(KernelError::UnknownFVar(fv))?,
            ExprNode::Sort(l) => {
                let next = self.env.arena.levels.succ(l);
                self.env.arena.sort(next)
            }
            ExprNode::LitNat(_) => self.env.arena.cnst("Nat", vec![]),
            ExprNode::LitStr(_) => self.env.arena.cnst("String", vec![]),
            ExprNode::Const(name, lvls) => {
                let decl = self
                    .env
                    .decls
                    .get(&name)
                    .ok_or_else(|| KernelError::UnknownConst(name.clone()))?;
                let lp = decl.level_params().to_vec();
                let dty = decl.ty();
                if lp.len() != lvls.len() {
                    return Err(KernelError::LevelParamCountMismatch {
                        name,
                        expected: lp.len(),
                        got: lvls.len(),
                    });
                }
                self.env.arena.instantiate_levels(dty, &lp, &lvls)
            }
            ExprNode::App(f, a) => {
                let f_ty = self.infer_type(f)?;
                let f_ty_wh = self.whnf(f_ty)?;
                let (dom, cod) = match self.env.arena.get(f_ty_wh).clone() {
                    ExprNode::Pi(_, dom, cod, _) => (dom, cod),
                    _ => return Err(KernelError::ExpectedPi { got: f_ty_wh }),
                };
                let a_ty = self.infer_type(a)?;
                if !self.is_def_eq(a_ty, dom)? {
                    return Err(KernelError::TypeMismatch { expected: dom, actual: a_ty });
                }
                self.env.arena.instantiate(cod, a)
            }
            ExprNode::Lam(name, dom, body, bi) => {
                self.ensure_sort(dom)?;
                let fv = self.fresh_fvar(dom, None);
                let fv_term = self.env.arena.fvar(fv);
                let body_inst = self.env.arena.instantiate(body, fv_term);
                let body_ty = self.infer_type(body_inst)?;
                self.locals.remove(&fv);
                let cod = self.env.arena.abstract_fvar(body_ty, fv);
                self.env.arena.pi(name, dom, cod, bi)
            }
            ExprNode::Pi(_, dom, cod, _) => {
                let l1 = self.ensure_sort(dom)?;
                let fv = self.fresh_fvar(dom, None);
                let fv_term = self.env.arena.fvar(fv);
                let cod_inst = self.env.arena.instantiate(cod, fv_term);
                let l2 = self.ensure_sort(cod_inst)?;
                self.locals.remove(&fv);
                let res_l = self.env.arena.levels.imax(l1, l2);
                self.env.arena.sort(res_l)
            }
            ExprNode::Let(_, ty, val, body) => {
                self.ensure_sort(ty)?;
                let val_ty = self.infer_type(val)?;
                if !self.is_def_eq(val_ty, ty)? {
                    return Err(KernelError::TypeMismatch { expected: ty, actual: val_ty });
                }
                let fv = self.fresh_fvar(ty, Some(val));
                let fv_term = self.env.arena.fvar(fv);
                let body_inst = self.env.arena.instantiate(body, fv_term);
                let body_ty = self.infer_type(body_inst)?;
                self.locals.remove(&fv);
                let abs = self.env.arena.abstract_fvar(body_ty, fv);
                self.env.arena.instantiate(abs, val)
            }
            ExprNode::Proj(struct_name, idx, target) => {
                let t_ty = self.infer_type(target)?;
                let t_ty_wh = self.whnf(t_ty)?;
                let (head, params) = self.env.arena.unfold_apps(t_ty_wh);
                let (ind_name, lvls) = match self.env.arena.get(head).clone() {
                    ExprNode::Const(n, ls) if n == struct_name => (n, ls),
                    _ => return Err(KernelError::InvalidProjection { struct_name, field_idx: idx }),
                };
                let (ctor_ty, lp, num_params) = match self.env.decls.get(&ind_name) {
                    Some(Decl::Inductive(ind)) if ind.ctors.len() == 1 => {
                        let cname = ind.ctors[0].clone();
                        match self.env.decls.get(&cname) {
                            Some(Decl::Constructor(c)) => (c.ty, c.level_params.clone(), c.num_params as usize),
                            _ => return Err(KernelError::InvalidProjection { struct_name, field_idx: idx }),
                        }
                    }
                    _ => return Err(KernelError::InvalidProjection { struct_name, field_idx: idx }),
                };
                let mut cur = self.env.arena.instantiate_levels(ctor_ty, &lp, &lvls);
                for p in params.iter().take(num_params) {
                    if let ExprNode::Pi(_, _, cod, _) = self.env.arena.get(cur).clone() {
                        cur = self.env.arena.instantiate(cod, *p);
                    } else {
                        return Err(KernelError::InvalidProjection { struct_name, field_idx: idx });
                    }
                }
                for f_i in 0..idx {
                    if let ExprNode::Pi(_, _, cod, _) = self.env.arena.get(cur).clone() {
                        let prev_proj = self.env.arena.proj(struct_name.clone(), f_i, target);
                        cur = self.env.arena.instantiate(cod, prev_proj);
                    } else {
                        return Err(KernelError::InvalidProjection { struct_name, field_idx: idx });
                    }
                }
                match self.env.arena.get(cur) {
                    ExprNode::Pi(_, dom, _, _) => *dom,
                    _ => return Err(KernelError::InvalidProjection { struct_name, field_idx: idx }),
                }
            }
        };
        self.type_cache.insert(e, res);
        Ok(res)
    }

    fn is_prop(&mut self, ty: TermId) -> Result<bool, KernelError> {
        let sort_ty = self.infer_type(ty)?;
        let wh = self.whnf(sort_ty)?;
        Ok(matches!(self.env.arena.get(wh), ExprNode::Sort(l) if self.env.arena.levels.is_zero(*l)))
    }

    /// Weak Head Normal Form with beta, zeta, delta, iota (recursor + Quot + Proj), and fast Nat literals.
    fn whnf(&mut self, e: TermId) -> Result<TermId, KernelError> {
        if let Some(&cached) = self.whnf_cache.get(&e) {
            return Ok(cached);
        }
        let res = self.whnf_uncached(e)?;
        self.whnf_cache.insert(e, res);
        Ok(res)
    }

    fn whnf_uncached(&mut self, mut e: TermId) -> Result<TermId, KernelError> {
        loop {
            self.tick()?;
            match self.env.arena.get(e).clone() {
                ExprNode::FVar(fv) => {
                    if let Some(Some(v)) = self.locals.get(&fv).map(|l| l.val) {
                        e = v;
                        continue;
                    }
                    return Ok(e);
                }
                ExprNode::Let(_, _, val, body) => {
                    e = self.env.arena.instantiate(body, val);
                    continue;
                }
                ExprNode::Proj(struct_name, idx, target) => {
                    let t_wh = self.whnf(target)?;
                    let (head, args) = self.env.arena.unfold_apps(t_wh);
                    if let ExprNode::Const(cname, _) = self.env.arena.get(head).clone() {
                        if let Some(Decl::Constructor(c)) = self.env.decls.get(&cname) {
                            if c.ind_name == struct_name {
                                let pos = c.num_params as usize + idx as usize;
                                if let Some(&field_val) = args.get(pos) {
                                    e = field_val;
                                    continue;
                                }
                            }
                        }
                    }
                    return Ok(self.env.arena.proj(struct_name, idx, t_wh));
                }
                ExprNode::Const(name, lvls) => {
                    if let Some(Decl::Definition { level_params, val, hint, .. }) =
                        self.env.decls.get(&name).cloned()
                    {
                        if hint != ReducibilityHint::Opaque {
                            e = self.env.arena.instantiate_levels(val, &level_params, &lvls);
                            continue;
                        }
                    }
                    return Ok(e);
                }
                ExprNode::App(_, _) => {
                    let (head, args) = self.env.arena.unfold_apps(e);
                    // Check fast kernel Nat literal reduction BEFORE unfolding real Lean Nat.* definitions
                    if let ExprNode::Const(name, _) = self.env.arena.get(head).clone() {
                        if is_kernel_nat_builtin(&name) && args.len() >= 2 {
                            if let Some(reduced) = self.try_reduce_nat_op(&name, args[0], args[1])? {
                                e = self.env.arena.app_n(reduced, &args[2..]);
                                continue;
                            }
                        }
                    }
                    let head_wh = self.whnf(head)?;
                    // FLAT024: if the head itself is still an application (e.g. a let-bound
                    // partial application `let R := Nat.rec m z in R n` or `let f := g a in f b`),
                    // re-flatten the combined spine `((head_wh) args)` so recursor iota,
                    // Quot.lift, Nat builtins, and beta reduction see the full argument list.
                    if matches!(self.env.arena.get(head_wh), ExprNode::App(_, _)) {
                        e = self.env.arena.app_n(head_wh, &args);
                        continue;
                    }
                    if let ExprNode::Lam(_, _, body, _) = self.env.arena.get(head_wh).clone() {
                        let first = args[0];
                        let reduced = self.env.arena.instantiate(body, first);
                        e = self.env.arena.app_n(reduced, &args[1..]);
                        continue;
                    }
                    if let ExprNode::Const(name, lvls) = self.env.arena.get(head_wh).clone() {
                        // Fast kernel Nat literal arithmetic (`Nat.add`, `Nat.sub`, `Nat.mul`, ...)
                        if is_kernel_nat_builtin(&name) && args.len() >= 2 {
                            if let Some(reduced) = self.try_reduce_nat_op(&name, args[0], args[1])? {
                                e = self.env.arena.app_n(reduced, &args[2..]);
                                continue;
                            }
                        }
                        // Nat.succ on LitNat -> LitNat(n + 1)
                        if name == "Nat.succ" && args.len() == 1 {
                            let a0 = self.whnf(args[0])?;
                            if let Some(n) = self.as_nat_lit(a0) {
                                return Ok(self.env.arena.lit_nat(n.add_ref(&BigNat::one())));
                            }
                        }
                        // Quot.lift f h (Quot.mk r a) -> f a
                        if name == "Quot.lift" && args.len() >= 6 {
                            let q_wh = self.whnf(args[5])?;
                            let (qh, qargs) = self.env.arena.unfold_apps(q_wh);
                            if let ExprNode::Const(qn, _) = self.env.arena.get(qh) {
                                if qn == "Quot.mk" && qargs.len() >= 3 {
                                    let f = args[3];
                                    let a = qargs[2];
                                    let reduced = self.env.arena.app(f, a);
                                    e = self.env.arena.app_n(reduced, &args[6..]);
                                    continue;
                                }
                            }
                        }
                        // Recursor iota reduction
                        if let Some(Decl::Recursor(rinfo)) = self.env.decls.get(&name).cloned() {
                            let major_idx = (rinfo.num_params + rinfo.num_motives + rinfo.num_minors + rinfo.num_indices) as usize;
                            if args.len() > major_idx {
                                let major_wh = self.whnf(args[major_idx])?;
                                let (mh, margs) = self.env.arena.unfold_apps(major_wh);
                                if let ExprNode::Const(cname, _) = self.env.arena.get(mh).clone() {
                                    if let Some(rule) = rinfo.rules.iter().find(|r| r.ctor_name == cname) {
                                        let rhs = self.env.arena.instantiate_levels(
                                            rule.rhs,
                                            &rinfo.level_params,
                                            &lvls,
                                        );
                                        let n_prefix = (rinfo.num_params + rinfo.num_motives + rinfo.num_minors) as usize;
                                        let mut cur = self.env.arena.app_n(rhs, &args[..n_prefix]);
                                        let field_start = rinfo.num_params as usize;
                                        if margs.len() >= field_start + rule.num_fields as usize {
                                            cur = self.env.arena.app_n(
                                                cur,
                                                &margs[field_start..field_start + rule.num_fields as usize],
                                            );
                                            e = self.env.arena.app_n(cur, &args[major_idx + 1..]);
                                            continue;
                                        }
                                    }
                                }
                                // (a) LitNat iota reduction for Nat recursors.
                                if rinfo.ind_name == "Nat" {
                                    if let ExprNode::LitNat(n) = self.env.arena.get(major_wh).clone() {
                                        let n_prefix = (rinfo.num_params + rinfo.num_motives + rinfo.num_minors) as usize;
                                        if n == BigNat::zero() {
                                            if let Some(rule) = rinfo.rules.iter().find(|r| r.ctor_name == "Nat.zero") {
                                                let rhs = self.env.arena.instantiate_levels(rule.rhs, &rinfo.level_params, &lvls);
                                                let cur = self.env.arena.app_n(rhs, &args[..n_prefix]);
                                                e = self.env.arena.app_n(cur, &args[major_idx + 1..]);
                                                continue;
                                            }
                                        } else if let Some(rule) = rinfo.rules.iter().find(|r| r.ctor_name == "Nat.succ") {
                                            let pred = self.env.arena.lit_nat(n.saturating_sub_ref(&BigNat::one()));
                                            let rhs = self.env.arena.instantiate_levels(rule.rhs, &rinfo.level_params, &lvls);
                                            let mut cur = self.env.arena.app_n(rhs, &args[..n_prefix]);
                                            cur = self.env.arena.app_n(cur, &[pred]);
                                            e = self.env.arena.app_n(cur, &args[major_idx + 1..]);
                                            continue;
                                        }
                                    }
                                }
                                // (b) K-like reduction: Prop-valued, single-constructor,
                                // zero-field inductives (e.g. Eq, HEq). Sound by proof
                                // irrelevance: any major of the inductive type is
                                // definitionally the unique constructor applied to
                                // the parameters.
                                if rinfo.rules.len() == 1 && rinfo.rules[0].num_fields == 0 {
                                    let is_single_ctor = matches!(
                                        self.env.decls.get(&rinfo.ind_name),
                                        Some(Decl::Inductive(ind)) if ind.ctors.len() == 1
                                    );
                                    if is_single_ctor {
                                        if let Ok(major_ty) = self.infer_type(major_wh) {
                                            if self.is_prop(major_ty).unwrap_or(false) {
                                                if let Ok(major_ty_wh) = self.whnf(major_ty) {
                                                    let (ih, iargs) = self.env.arena.unfold_apps(major_ty_wh);
                                                    if let ExprNode::Const(iname, ilvls) = self.env.arena.get(ih).clone() {
                                                        if iname == rinfo.ind_name
                                                            && iargs.len() >= rinfo.num_params as usize
                                                        {
                                                            let rule = &rinfo.rules[0];
                                                            let ctor_c = self.env.arena.cnst(rule.ctor_name.clone(), ilvls);
                                                            let ctor_val = self.env.arena.app_n(
                                                                ctor_c,
                                                                &iargs[..rinfo.num_params as usize],
                                                            );
                                                            if let Ok(ctor_ty) = self.infer_type(ctor_val) {
                                                                if self.is_def_eq(major_ty_wh, ctor_ty).unwrap_or(false) {
                                                                    let rhs = self.env.arena.instantiate_levels(
                                                                        rule.rhs,
                                                                        &rinfo.level_params,
                                                                        &lvls,
                                                                    );
                                                                    let n_prefix = (rinfo.num_params + rinfo.num_motives + rinfo.num_minors) as usize;
                                                                    let cur = self.env.arena.app_n(rhs, &args[..n_prefix]);
                                                                    e = self.env.arena.app_n(cur, &args[major_idx + 1..]);
                                                                    continue;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                // (c) Structure-eta recursor reduction: for 1-ctor non-recursive
                                // Type-valued structures (e.g. Prod, PProd, Sigma, Fin, Subtype),
                                // Lean 4 reduces `S.rec ... major` by expanding `major` into its
                                // field projections `Proj(S, i, major)`.
                                if rinfo.rules.len() == 1 {
                                    let is_eta_struct = matches!(
                                        self.env.decls.get(&rinfo.ind_name),
                                        Some(Decl::Inductive(ind))
                                            if ind.ctors.len() == 1 && !ind.is_rec && ind.num_indices == 0
                                    );
                                    if is_eta_struct {
                                        if let Ok(major_ty) = self.infer_type(major_wh) {
                                            if !self.is_prop(major_ty).unwrap_or(true) {
                                                let rule = &rinfo.rules[0];
                                                let rhs = self.env.arena.instantiate_levels(
                                                    rule.rhs,
                                                    &rinfo.level_params,
                                                    &lvls,
                                                );
                                                let n_prefix = (rinfo.num_params
                                                    + rinfo.num_motives
                                                    + rinfo.num_minors)
                                                    as usize;
                                                let mut cur = self.env.arena.app_n(rhs, &args[..n_prefix]);
                                                let mut projs = Vec::with_capacity(rule.num_fields as usize);
                                                for fi in 0..rule.num_fields {
                                                    projs.push(self.env.arena.proj(
                                                        rinfo.ind_name.clone(),
                                                        fi,
                                                        major_wh,
                                                    ));
                                                }
                                                cur = self.env.arena.app_n(cur, &projs);
                                                e = self.env.arena.app_n(cur, &args[major_idx + 1..]);
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return Ok(self.env.arena.app_n(head_wh, &args));
                }
                _ => return Ok(e),
            }
        }
    }

    fn as_nat_lit(&self, e: TermId) -> Option<BigNat> {
        match self.env.arena.get(e) {
            ExprNode::LitNat(n) => Some(n.clone()),
            ExprNode::Const(n, _) if n == "Nat.zero" => Some(BigNat::zero()),
            _ => None,
        }
    }

    fn unwrap_nat_succ(&mut self, e: TermId) -> Option<TermId> {
        match self.env.arena.get(e).clone() {
            ExprNode::LitNat(n) if n != BigNat::zero() => {
                Some(self.env.arena.lit_nat(n.saturating_sub_ref(&BigNat::one())))
            }
            ExprNode::App(f, a) => match self.env.arena.get(f) {
                ExprNode::Const(n, _) if n == "Nat.succ" => Some(a),
                _ => None,
            },
            _ => None,
        }
    }

    fn try_reduce_nat_op(&mut self, op: &str, lhs: TermId, rhs: TermId) -> Result<Option<TermId>, KernelError> {
        let l = self.whnf(lhs)?;
        let r = self.whnf(rhs)?;
        if let (Some(a), Some(b)) = (self.as_nat_lit(l), self.as_nat_lit(r)) {
            let out = match op {
                "Nat.add" => self.env.arena.lit_nat(a.add_ref(&b)),
                "Nat.sub" => self.env.arena.lit_nat(a.saturating_sub_ref(&b)),
                "Nat.mul" => self.env.arena.lit_nat(a.mul_ref(&b)),
                "Nat.div" => self.env.arena.lit_nat(a.div_rem(&b).0),
                "Nat.mod" => self.env.arena.lit_nat(a.div_rem(&b).1),
                "Nat.gcd" => self.env.arena.lit_nat(a.gcd(&b)),
                "Nat.pow" => {
                    let Some(exp) = b.to_u64().and_then(|x| u32::try_from(x).ok()) else {
                        return Ok(None);
                    };
                    if exp > 10_000 {
                        return Ok(None);
                    }
                    self.env.arena.lit_nat(a.pow(exp))
                }
                "Nat.beq" => self.env.arena.cnst(if a == b { "Bool.true" } else { "Bool.false" }, vec![]),
                "Nat.ble" => self.env.arena.cnst(if a <= b { "Bool.true" } else { "Bool.false" }, vec![]),
                _ => return Ok(None),
            };
            return Ok(Some(out));
        }
        // Symbolic Lean 4 Init.Prelude definitional reductions on Nat.zero / Nat.succ
        let l_is_zero = self.as_nat_lit(l).map(|n| n == BigNat::zero()).unwrap_or(false);
        let r_is_zero = self.as_nat_lit(r).map(|n| n == BigNat::zero()).unwrap_or(false);
        match op {
            "Nat.add" => {
                if r_is_zero {
                    return Ok(Some(l));
                }
                if let Some(r_pred) = self.unwrap_nat_succ(r) {
                    let nat_add = self.env.arena.cnst("Nat.add", vec![]);
                    let nat_succ = self.env.arena.cnst("Nat.succ", vec![]);
                    let inner = self.env.arena.app_n(nat_add, &[l, r_pred]);
                    return Ok(Some(self.env.arena.app(nat_succ, inner)));
                }
            }
            "Nat.sub" => {
                if r_is_zero {
                    return Ok(Some(l));
                }
                if let Some(r_pred) = self.unwrap_nat_succ(r) {
                    if self.env.decls.contains_key("Nat.pred") {
                        let nat_sub = self.env.arena.cnst("Nat.sub", vec![]);
                        let nat_pred = self.env.arena.cnst("Nat.pred", vec![]);
                        let inner = self.env.arena.app_n(nat_sub, &[l, r_pred]);
                        return Ok(Some(self.env.arena.app(nat_pred, inner)));
                    }
                }
            }
            "Nat.mul" => {
                if r_is_zero {
                    return Ok(Some(self.env.arena.lit_nat(BigNat::zero())));
                }
                if let Some(r_pred) = self.unwrap_nat_succ(r) {
                    let nat_mul = self.env.arena.cnst("Nat.mul", vec![]);
                    let nat_add = self.env.arena.cnst("Nat.add", vec![]);
                    let prod = self.env.arena.app_n(nat_mul, &[l, r_pred]);
                    return Ok(Some(self.env.arena.app_n(nat_add, &[prod, l])));
                }
            }
            "Nat.beq" => {
                let ls = self.unwrap_nat_succ(l);
                let rs = self.unwrap_nat_succ(r);
                if (l_is_zero && rs.is_some()) || (r_is_zero && ls.is_some()) {
                    return Ok(Some(self.env.arena.cnst("Bool.false", vec![])));
                }
                if let (Some(lp), Some(rp)) = (ls, rs) {
                    let nat_beq = self.env.arena.cnst("Nat.beq", vec![]);
                    return Ok(Some(self.env.arena.app_n(nat_beq, &[lp, rp])));
                }
            }
            "Nat.ble" => {
                if l_is_zero {
                    return Ok(Some(self.env.arena.cnst("Bool.true", vec![])));
                }
                let ls = self.unwrap_nat_succ(l);
                let rs = self.unwrap_nat_succ(r);
                if r_is_zero && ls.is_some() {
                    return Ok(Some(self.env.arena.cnst("Bool.false", vec![])));
                }
                if let (Some(lp), Some(rp)) = (ls, rs) {
                    let nat_ble = self.env.arena.cnst("Nat.ble", vec![]);
                    return Ok(Some(self.env.arena.app_n(nat_ble, &[lp, rp])));
                }
            }
            _ => {}
        }
        Ok(None)
    }

    fn try_eta_struct(&mut self, ctor_side: TermId, other_side: TermId) -> Result<Option<bool>, KernelError> {
        let (ch, cargs) = self.env.arena.unfold_apps(ctor_side);
        let cname = match self.env.arena.get(ch) {
            ExprNode::Const(n, _) => n.clone(),
            _ => return Ok(None),
        };
        let cinfo = match self.env.decls.get(&cname) {
            Some(Decl::Constructor(c)) => c.clone(),
            _ => return Ok(None),
        };
        let is_struct = matches!(
            self.env.decls.get(&cinfo.ind_name),
            Some(Decl::Inductive(ind)) if ind.ctors.len() == 1 && !ind.is_rec && ind.num_indices == 0
        );
        if !is_struct || cargs.len() != (cinfo.num_params + cinfo.num_fields) as usize {
            return Ok(None);
        }
        let Ok(other_ty) = self.infer_type(other_side) else {
            return Ok(None);
        };
        let other_ty_wh = self.whnf(other_ty)?;
        let (oh, _) = self.env.arena.unfold_apps(other_ty_wh);
        match self.env.arena.get(oh) {
            ExprNode::Const(oname, _) if *oname == cinfo.ind_name => {}
            _ => return Ok(None),
        }
        for i in 0..cinfo.num_fields {
            let field_val = cargs[cinfo.num_params as usize + i as usize];
            let proj = self.env.arena.proj(cinfo.ind_name.clone(), i, other_side);
            if !self.is_def_eq(field_val, proj)? {
                return Ok(Some(false));
            }
        }
        Ok(Some(true))
    }

    /// Definitional equality: O(1) hash-cons shortcut, lazy same-head shortcut, WHNF, proof irrelevance, eta, struct-eta, Nat literals.
    fn is_def_eq(&mut self, t1: TermId, t2: TermId) -> Result<bool, KernelError> {
        self.tick()?;
        if t1 == t2 {
            return Ok(true);
        }
        let cache_key = if t1.0 <= t2.0 { (t1, t2) } else { (t2, t1) };
        if let Some(&cached) = self.def_eq_cache.get(&cache_key) {
            return Ok(cached);
        }
        let ans = self.is_def_eq_uncached(t1, t2)?;
        self.def_eq_cache.insert(cache_key, ans);
        Ok(ans)
    }

    fn is_def_eq_uncached(&mut self, t1: TermId, t2: TermId) -> Result<bool, KernelError> {
        // Lazy same-head App shortcut (avoids eager delta-unfolding of identical defined heads like Nat.gcd/WellFounded.fix)
        if matches!(self.env.arena.get(t1), ExprNode::App(..))
            && matches!(self.env.arena.get(t2), ExprNode::App(..))
        {
            let (h1, a1) = self.env.arena.unfold_apps(t1);
            let (h2, a2) = self.env.arena.unfold_apps(t2);
            if a1.len() == a2.len() {
                let same_const_head = match (self.env.arena.get(h1).clone(), self.env.arena.get(h2).clone()) {
                    (ExprNode::Const(n1, ls1), ExprNode::Const(n2, ls2))
                        if n1 == n2 && ls1.len() == ls2.len() =>
                    {
                        ls1.into_iter().zip(ls2).all(|(a, b)| self.env.arena.levels.is_def_eq(a, b))
                    }
                    (ExprNode::FVar(f1), ExprNode::FVar(f2)) => f1 == f2,
                    _ => false,
                };
                if same_const_head {
                    let mut all_ok = true;
                    for (x, y) in a1.into_iter().zip(a2) {
                        if !self.is_def_eq(x, y)? {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        return Ok(true);
                    }
                }
            }
        }
        let w1 = self.whnf(t1)?;
        let w2 = self.whnf(t2)?;
        if w1 == w2 {
            return Ok(true);
        }
        // Nat.zero == LitNat(0) and LitNat(n) == LitNat(m)
        if let (Some(n1), Some(n2)) = (self.as_nat_lit(w1), self.as_nat_lit(w2)) {
            return Ok(n1 == n2);
        }
        // LitNat(n > 0) == Nat.succ(x) in both directions
        if let (Some(p1), Some(p2)) = (self.unwrap_nat_succ(w1), self.unwrap_nat_succ(w2)) {
            if matches!(self.env.arena.get(w1), ExprNode::LitNat(_))
                || matches!(self.env.arena.get(w2), ExprNode::LitNat(_))
            {
                return self.is_def_eq(p1, p2);
            }
        }
        let structural = match (self.env.arena.get(w1).clone(), self.env.arena.get(w2).clone()) {
            (ExprNode::Sort(l1), ExprNode::Sort(l2)) => Ok(self.env.arena.levels.is_def_eq(l1, l2)),
            (ExprNode::FVar(a), ExprNode::FVar(b)) => Ok(a == b),
            (ExprNode::LitNat(a), ExprNode::LitNat(b)) => Ok(a == b),
            (ExprNode::LitStr(a), ExprNode::LitStr(b)) => Ok(a == b),
            (ExprNode::Const(n1, ls1), ExprNode::Const(n2, ls2)) => {
                if n1 != n2 || ls1.len() != ls2.len() {
                    Ok(false)
                } else {
                    Ok(ls1.into_iter().zip(ls2).all(|(a, b)| self.env.arena.levels.is_def_eq(a, b)))
                }
            }
            (ExprNode::Pi(_, d1, c1, _), ExprNode::Pi(_, d2, c2, _)) => {
                if !self.is_def_eq(d1, d2)? {
                    Ok(false)
                } else {
                    let fv = self.fresh_fvar(d1, None);
                    let fvt = self.env.arena.fvar(fv);
                    let i1 = self.env.arena.instantiate(c1, fvt);
                    let i2 = self.env.arena.instantiate(c2, fvt);
                    let eq = self.is_def_eq(i1, i2)?;
                    self.locals.remove(&fv);
                    Ok(eq)
                }
            }
            (ExprNode::Lam(_, d1, b1, _), ExprNode::Lam(_, d2, b2, _)) => {
                if !self.is_def_eq(d1, d2)? {
                    Ok(false)
                } else {
                    let fv = self.fresh_fvar(d1, None);
                    let fvt = self.env.arena.fvar(fv);
                    let i1 = self.env.arena.instantiate(b1, fvt);
                    let i2 = self.env.arena.instantiate(b2, fvt);
                    let eq = self.is_def_eq(i1, i2)?;
                    self.locals.remove(&fv);
                    Ok(eq)
                }
            }
            // Function eta: `(fun x : d => b) == f` iff `b[x := fv] == f fv`
            (ExprNode::Lam(_, d, b, _), _) => {
                let fv = self.fresh_fvar(d, None);
                let fvt = self.env.arena.fvar(fv);
                let i1 = self.env.arena.instantiate(b, fvt);
                let i2 = self.env.arena.app(w2, fvt);
                let eq = self.is_def_eq(i1, i2)?;
                self.locals.remove(&fv);
                Ok(eq)
            }
            (_, ExprNode::Lam(_, d, b, _)) => {
                let fv = self.fresh_fvar(d, None);
                let fvt = self.env.arena.fvar(fv);
                let i1 = self.env.arena.app(w1, fvt);
                let i2 = self.env.arena.instantiate(b, fvt);
                let eq = self.is_def_eq(i1, i2)?;
                self.locals.remove(&fv);
                Ok(eq)
            }
            (ExprNode::App(_, _), ExprNode::App(_, _)) => {
                let (h1, a1) = self.env.arena.unfold_apps(w1);
                let (h2, a2) = self.env.arena.unfold_apps(w2);
                if a1.len() != a2.len() || !self.is_def_eq(h1, h2)? {
                    Ok(false)
                } else {
                    let mut all_ok = true;
                    for (x, y) in a1.into_iter().zip(a2) {
                        if !self.is_def_eq(x, y)? {
                            all_ok = false;
                            break;
                        }
                    }
                    Ok(all_ok)
                }
            }
            (ExprNode::Proj(s1, i1, t1), ExprNode::Proj(s2, i2, t2)) => {
                Ok(s1 == s2 && i1 == i2 && self.is_def_eq(t1, t2)?)
            }
            _ => Ok(false),
        }?;
        if structural {
            return Ok(true);
        }
        // Proof irrelevance: any two proofs of the same Prop are definitionally equal.
        let non_prop_term = matches!(self.env.arena.get(w1), ExprNode::Sort(_) | ExprNode::Pi(..))
            || matches!(self.env.arena.get(w2), ExprNode::Sort(_) | ExprNode::Pi(..));
        if !non_prop_term {
            if let (Ok(ty1), Ok(ty2)) = (self.infer_type(w1), self.infer_type(w2)) {
                if self.is_prop(ty1).unwrap_or(false) && self.is_def_eq(ty1, ty2)? {
                    return Ok(true);
                }
            }
        }
        // 1-ctor non-recursive Structure Eta (both directions)
        if let Some(eq) = self.try_eta_struct(w1, w2)? {
            return Ok(eq);
        }
        if let Some(eq) = self.try_eta_struct(w2, w1)? {
            return Ok(eq);
        }
        Ok(false)
    }
}

/// Parallel batch verification over read-only snapshots: each snapshot is verified
/// on its own scoped thread; results preserve input order. WrongAcc parity: same
/// `add_decl` path as sequential, only scheduling differs.
pub fn verify_batch_parallel<F>(snapshots: Vec<KernelEnv>, f: F) -> Vec<ProofCertificate>
where F: Fn(&KernelEnv) -> ProofCertificate + Sync + Send {
    std::thread::scope(|scope| {
        let f_ref = &f;
        let handles: Vec<_> = snapshots.iter().map(|env| scope.spawn(move || f_ref(env))).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

impl KernelEnv {
    /// Verify a batch of independent declarations against `&self` in parallel across CPU workers.
    /// Clones `&self` once per worker chunk (never mutating `&self`) and preserves exact input order.
    pub fn verify_decls_parallel(&self, decls: &[Decl], step_budget: u64, num_threads: usize) -> Vec<ProofCertificate> {
        if decls.is_empty() {
            return Vec::new();
        }
        let workers = num_threads.max(1).min(decls.len());
        if workers == 1 || decls.len() < 4 {
            let mut local = self.clone();
            return decls.iter().map(|d| local.add_decl(d.clone(), step_budget)).collect();
        }
        let chunk_sz = (decls.len() + workers - 1) / workers;
        std::thread::scope(|scope| {
            let handles: Vec<_> = decls
                .chunks(chunk_sz)
                .map(|chunk| {
                    let base = self;
                    scope.spawn(move || {
                        let mut env = base.clone();
                        chunk
                            .iter()
                            .map(|d| env.add_decl(d.clone(), step_budget))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(decls.len());
            for h in handles {
                out.extend(h.join().unwrap());
            }
            out
        })
    }
}
