//! T1 bridge: `LeanDeclsWire` JSON -> `axon_polyglot::PolyModule`.
//!
//! Same architecture as `axon-polyglot/src/meta_bridge.rs`: two passes over the
//! wire (register names, then lower bodies), producing LLVM-compilable
//! `PolyFunction`s with `SourceLang::PolyIr`. Lean-specific semantics are
//! preserved: `Nat`/`Int` map to `I64` with `Div` = floor division and `Mod` =
//! remainder; `Bool` compares lower to `I64` 0/1 for Tier-1 compatibility.

use axon_polyglot::error::{PolyglotError, Result};
use axon_polyglot::ir::{
    BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt,
};

use crate::wire::{LeanDeclsWire, LeanOpWire, LeanTypeWire, LeanValueWire};

/// Sanitize a Lean kernel name (`Modult.double`) into a C-ABI symbol (`Modult_double`).
pub fn lean_name_to_cabi(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("axon_lean");
    }
    out
}

fn lower_ty(ty: LeanTypeWire) -> PolyType {
    match ty {
        LeanTypeWire::Unit => PolyType::Void,
        LeanTypeWire::Bool => PolyType::Bool,
        LeanTypeWire::I64 => PolyType::I64,
        LeanTypeWire::F64 => PolyType::F64,
    }
}

fn lower_value(v: &LeanValueWire) -> Result<Expr> {
    match v {
        LeanValueWire::Unit => Ok(Expr::int(0)),
        LeanValueWire::Bool(b) => Ok(Expr::bool(*b)),
        LeanValueWire::I64(i) => Ok(Expr::int(*i)),
        LeanValueWire::F64(f) => Ok(Expr::float(*f)),
        LeanValueWire::Var(name) => Ok(Expr::var(name.clone())),
    }
}

/// Report returned by [`lower_lean_decls_json`].
#[derive(Debug, Clone, Default)]
pub struct LeanLowerReport {
    /// Declarations lowered into the module.
    pub lowered: Vec<String>,
    /// Declarations hard-rejected by the soundness gate (sorry/banned axioms).
    pub rejected_unsound: Vec<String>,
    /// Declarations skipped because they are not Tier-1 lowerable (e.g. plain theorems).
    pub skipped: Vec<String>,
}

/// Lower a Lean plugin JSON export into a `PolyModule`.
///
/// # Soundness gate
/// Any declaration with `sound == false` or a non-empty `banned_axioms` list is
/// rejected (recorded in the report and *not* lowered), mirroring the banned-axiom
/// policy of the CERE proof tools. An empty module is returned when nothing
/// lowers, so callers can decide whether that is an error.
pub fn lower_lean_decls_json(json: &str) -> Result<(PolyModule, LeanLowerReport)> {
    let wire: LeanDeclsWire = serde_json::from_str(json)
        .map_err(|e| PolyglotError::CodegenError(format!("invalid LeanDeclsWire JSON: {e}")))?;
    let mut module = PolyModule::new(format!("lean_{}", wire.module));
    let mut report = LeanLowerReport::default();

    for decl in &wire.decls {
        if !decl.sound || !decl.banned_axioms.is_empty() {
            report
                .rejected_unsound
                .push(format!("{}: banned={:?}", decl.name, decl.banned_axioms));
            continue;
        }
        // Plain theorems (Prop-valued, no computation) carry no executable body.
        if decl.kind == "theorem" && decl.ret_ty == LeanTypeWire::Unit {
            report.skipped.push(decl.name.clone());
            continue;
        }
        let cabi = lean_name_to_cabi(&decl.name);
        let params: Vec<Param> = decl
            .params
            .iter()
            .map(|p| Param { name: p.name.clone(), ty: lower_ty(p.ty), noalias: false })
            .collect();
        let ret = lower_ty(decl.ret_ty);

        let mut body = Vec::with_capacity(decl.ops.len());
        for op in &decl.ops {
            match op {
                LeanOpWire::Const { dst, ty, value } => {
                    let init = match value {
                        Some(v) => lower_value(v)?,
                        None => Expr::int(0),
                    };
                    body.push(Stmt::VarDecl {
                        name: dst.clone(),
                        ty: Some(lower_ty(*ty)),
                        init,
                    });
                }
                LeanOpWire::Add { dst, lhs, rhs } => body.push(bin_stmt(BinOp::Add, dst, lhs, rhs)),
                LeanOpWire::Sub { dst, lhs, rhs } => body.push(bin_stmt(BinOp::Sub, dst, lhs, rhs)),
                LeanOpWire::Mul { dst, lhs, rhs } => body.push(bin_stmt(BinOp::Mul, dst, lhs, rhs)),
                LeanOpWire::Div { dst, lhs, rhs } => body.push(bin_stmt(BinOp::FloorDiv, dst, lhs, rhs)),
                LeanOpWire::Mod { dst, lhs, rhs } => body.push(bin_stmt(BinOp::Mod, dst, lhs, rhs)),
                LeanOpWire::Eq { dst, lhs, rhs } => body.push(cmp_stmt(BinOp::Eq, dst, lhs, rhs)),
                LeanOpWire::Lt { dst, lhs, rhs } => body.push(cmp_stmt(BinOp::Lt, dst, lhs, rhs)),
                LeanOpWire::Le { dst, lhs, rhs } => body.push(cmp_stmt(BinOp::Le, dst, lhs, rhs)),
                LeanOpWire::Gt { dst, lhs, rhs } => body.push(cmp_stmt(BinOp::Gt, dst, lhs, rhs)),
                LeanOpWire::Ge { dst, lhs, rhs } => body.push(cmp_stmt(BinOp::Ge, dst, lhs, rhs)),
                LeanOpWire::And { dst, lhs, rhs } => body.push(logic_stmt(BinOp::And, dst, lhs, rhs)),
                LeanOpWire::Or { dst, lhs, rhs } => body.push(logic_stmt(BinOp::Or, dst, lhs, rhs)),
                LeanOpWire::Not { dst, operand } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::unary(axon_polyglot::ir::UnaryOp::Not, Expr::var(operand)),
                }),
                LeanOpWire::Select { dst, cond, then_val, else_val } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::Select {
                        cond: Box::new(Expr::var(cond)),
                        then_expr: Box::new(Expr::var(then_val)),
                        else_expr: Box::new(Expr::var(else_val)),
                    },
                }),
                LeanOpWire::Call { dst, callee, args } => {
                    let cabi_callee = lean_name_to_cabi(callee);
                    body.push(Stmt::VarDecl {
                        name: dst.clone(),
                        ty: None,
                        init: Expr::Call {
                            callee: cabi_callee,
                            args: args.iter().map(|a| Expr::var(a)).collect(),
                        },
                    });
                }
                LeanOpWire::Return { value } => match value {
                    Some(v) => body.push(Stmt::Return { value: Some(Expr::var(v.clone())) }),
                    None => body.push(Stmt::Return { value: None }),
                },
            }
        }

        module.functions.push(PolyFunction {
            name: cabi,
            source_lang: SourceLang::PolyIr,
            params,
            ret_type: ret,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body,
        });
        report.lowered.push(decl.name.clone());
    }

    Ok((module, report))
}

fn bin_stmt(op: BinOp, dst: &str, lhs: &str, rhs: &str) -> Stmt {
    Stmt::VarDecl {
        name: dst.to_string(),
        ty: None,
        init: Expr::bin(op, Expr::var(lhs), Expr::var(rhs)),
    }
}

fn cmp_stmt(op: BinOp, dst: &str, lhs: &str, rhs: &str) -> Stmt {
    // Lean comparisons are `Prop`; for Tier-1 lowering we materialize them as
    // I64 0/1 so the result is usable in arithmetic/select contexts.
    bin_stmt(op, dst, lhs, rhs)
}

fn logic_stmt(op: BinOp, dst: &str, lhs: &str, rhs: &str) -> Stmt {
    bin_stmt(op, dst, lhs, rhs)
}
