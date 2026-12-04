use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

/// Emit valid, mem2reg-friendly LLVM 21 IR (`.ll`) for a `PolyModule`.
pub fn emit_llvm_ir(module: &PolyModule) -> Result<String> {
    let sigs = module.signature_map();
    let mut out = String::with_capacity(4096);

    writeln!(out, "; ModuleID = '{}'", module.name).unwrap();
    writeln!(out, "source_filename = \"{}\"", module.name).unwrap();
    writeln!(
        out,
        "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
    )
    .unwrap();
    writeln!(out, "target triple = \"x86_64-pc-linux-gnu\"").unwrap();
    writeln!(out).unwrap();

    // Emit external declarations (C, Rust, or other polyglot units)
    for ext in &module.externs {
        let params_str: Vec<String> = ext
            .params
            .iter()
            .map(|p| {
                if p.ty.is_ptr() && p.noalias {
                    format!("{} noalias", p.ty.llvm_type())
                } else {
                    p.ty.llvm_type().to_string()
                }
            })
            .collect();
        writeln!(
            out,
            "declare dso_local {} @{}({}) #0",
            ext.ret_type.llvm_type(),
            ext.name,
            params_str.join(", ")
        )
        .unwrap();
    }
    if !module.externs.is_empty() {
        writeln!(out).unwrap();
    }

    let mut used_intrinsics: BTreeSet<&'static str> = BTreeSet::new();

    for func in &module.functions {
        let mut emitter = FnEmitter::new(func, &sigs, &mut used_intrinsics);
        let ir = emitter.emit()?;
        out.push_str(&ir);
        out.push('\n');
    }

    // Emit LLVM intrinsics used by any function in the module
    for intr in &used_intrinsics {
        writeln!(out, "{intr}").unwrap();
    }
    if !used_intrinsics.is_empty() {
        writeln!(out).unwrap();
    }

    writeln!(
        out,
        "attributes #0 = {{ nounwind uwtable \"frame-pointer\"=\"none\" }}"
    )
    .unwrap();
    writeln!(
        out,
        "attributes #1 = {{ mustprogress nofree norecurse nosync nounwind willreturn memory(none) uwtable \"frame-pointer\"=\"none\" }}"
    )
    .unwrap();

    Ok(out)
}

fn format_llvm_f64(v: f64) -> String {
    format!("0x{:016X}", v.to_bits())
}

struct FnEmitter<'a> {
    func: &'a PolyFunction,
    sigs: &'a HashMap<String, (Vec<PolyType>, PolyType)>,
    used_intrinsics: &'a mut BTreeSet<&'static str>,
    var_types: BTreeMap<String, PolyType>,
    var_ptrs: HashMap<String, String>,
    reg_counter: usize,
    lbl_counter: usize,
    cur_label: String,
    terminated: bool,
    body: String,
    loop_stack: Vec<(String, String)>, // (continue_lbl, break_lbl)
}

impl<'a> FnEmitter<'a> {
    fn new(
        func: &'a PolyFunction,
        sigs: &'a HashMap<String, (Vec<PolyType>, PolyType)>,
        used_intrinsics: &'a mut BTreeSet<&'static str>,
    ) -> Self {
        Self {
            func,
            sigs,
            used_intrinsics,
            var_types: BTreeMap::new(),
            var_ptrs: HashMap::new(),
            reg_counter: 0,
            lbl_counter: 0,
            cur_label: "entry".into(),
            terminated: false,
            body: String::with_capacity(1024),
            loop_stack: Vec::new(),
        }
    }

    fn fresh_reg(&mut self) -> String {
        let id = self.reg_counter;
        self.reg_counter += 1;
        format!("%r{id}")
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        format!("{prefix}.{id}")
    }

    fn start_block(&mut self, label: &str) {
        writeln!(self.body, "{label}:").unwrap();
        self.cur_label = label.to_string();
        self.terminated = false;
    }

    fn emit_line(&mut self, line: &str) {
        writeln!(self.body, "  {line}").unwrap();
    }

    fn fmf(&self) -> &'static str {
        if self.func.fast_math {
            "fast "
        } else {
            ""
        }
    }

    fn emit(&mut self) -> Result<String> {
        // 1. Seed parameter types
        for p in &self.func.params {
            self.var_types.insert(p.name.clone(), p.ty);
        }

        // 2. Pre-pass: discover all local variables and infer their types (fixpoint for forward deps)
        for _ in 0..4 {
            let mut changed = false;
            self.collect_vars(&self.func.body, &mut changed);
            if !changed {
                break;
            }
        }

        // 3. Emit function header
        let mut header = String::new();
        let params_llvm: Vec<String> = self
            .func
            .params
            .iter()
            .map(|p| {
                let noalias = if p.ty.is_ptr() && (p.noalias || self.func.noalias) {
                    " noalias"
                } else {
                    ""
                };
                format!("{}{} %arg.{}", p.ty.llvm_type(), noalias, p.name)
            })
            .collect();

        let has_ptr_param = self.func.params.iter().any(|p| p.ty.is_ptr());
        let attr_idx = if self.func.pure && !has_ptr_param {
            1
        } else {
            0
        };

        writeln!(
            header,
            "define dso_local {} @{}({}) #{} {{",
            self.func.ret_type.llvm_type(),
            self.func.name,
            params_llvm.join(", "),
            attr_idx
        )
        .unwrap();

        // 4. Entry block: allocate all params & locals at top for optimal LLVM mem2reg/SROA
        self.start_block("entry");
        let param_names: HashMap<String, PolyType> = self
            .func
            .params
            .iter()
            .map(|p| (p.name.clone(), p.ty))
            .collect();

        let all_vars: Vec<(String, PolyType)> =
            self.var_types.iter().map(|(k, v)| (k.clone(), *v)).collect();

        for (name, ty) in &all_vars {
            let ptr = format!("%var.{name}");
            self.var_ptrs.insert(name.clone(), ptr.clone());
            self.emit_line(&format!("{ptr} = alloca {}", ty.llvm_type()));
        }

        for (name, ty) in &all_vars {
            let ptr = self.var_ptrs[name].clone();
            if param_names.contains_key(name) {
                self.emit_line(&format!(
                    "store {} %arg.{name}, ptr {ptr}",
                    ty.llvm_type()
                ));
            } else {
                let zero = match ty {
                    PolyType::I64 => "0",
                    PolyType::F64 => "0.0",
                    PolyType::Bool => "false",
                    PolyType::PtrI64 | PolyType::PtrF64 | PolyType::PtrU8 => "null",
                    PolyType::Void => continue,
                };
                self.emit_line(&format!("store {} {zero}, ptr {ptr}", ty.llvm_type()));
            }
        }

        // 5. Emit body statements
        for stmt in &self.func.body {
            if self.terminated {
                break;
            }
            self.emit_stmt(stmt)?;
        }

        // 6. Implicit fallthrough return if block is not terminated
        if !self.terminated {
            match self.func.ret_type {
                PolyType::Void => self.emit_line("ret void"),
                PolyType::I64 => self.emit_line("ret i64 0"),
                PolyType::F64 => self.emit_line("ret double 0.0"),
                PolyType::Bool => self.emit_line("ret i1 false"),
                PolyType::PtrI64 | PolyType::PtrF64 | PolyType::PtrU8 => {
                    self.emit_line("ret ptr null")
                }
            }
            self.terminated = true;
        }

        header.push_str(&self.body);
        header.push_str("}\n");
        Ok(header)
    }

    fn collect_vars(&mut self, stmts: &[Stmt], changed: &mut bool) {
        for stmt in stmts {
            match stmt {
                Stmt::VarDecl { name, ty, init } => {
                    let inferred = ty.unwrap_or_else(|| self.infer_expr_type(init));
                    if self.var_types.get(name) != Some(&inferred) {
                        self.var_types.insert(name.clone(), inferred);
                        *changed = true;
                    }
                }
                Stmt::Assign { name, value } => {
                    if !self.var_types.contains_key(name) {
                        let inferred = self.infer_expr_type(value);
                        self.var_types.insert(name.clone(), inferred);
                        *changed = true;
                    }
                }
                Stmt::ForRange { var, body, .. } => {
                    if self.var_types.get(var) != Some(&PolyType::I64) {
                        self.var_types.insert(var.clone(), PolyType::I64);
                        *changed = true;
                    }
                    self.collect_vars(body, changed);
                }
                Stmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.collect_vars(then_body, changed);
                    self.collect_vars(else_body, changed);
                }
                Stmt::While { body, .. } => {
                    self.collect_vars(body, changed);
                }
                Stmt::IndexAssign { .. }
                | Stmt::Return { .. }
                | Stmt::ExprStmt { .. }
                | Stmt::Break
                | Stmt::Continue => {}
            }
        }
    }

    fn infer_expr_type(&self, expr: &Expr) -> PolyType {
        match expr {
            Expr::IntLit { .. } => PolyType::I64,
            Expr::FloatLit { .. } => PolyType::F64,
            Expr::BoolLit { .. } => PolyType::Bool,
            Expr::Var { name } => self.var_types.get(name).copied().unwrap_or(PolyType::I64),
            Expr::Cast { target, .. } => *target,
            Expr::Index { base, .. } => self
                .infer_expr_type(base)
                .elem_type()
                .unwrap_or(PolyType::I64),
            Expr::UnaryOp { op, expr } => match op {
                UnaryOp::Not => PolyType::Bool,
                UnaryOp::BitNot => PolyType::I64,
                UnaryOp::Neg => self.infer_expr_type(expr),
            },
            Expr::BinOp { op, lhs, rhs } => {
                if op.is_comparison() || op.is_logical() {
                    return PolyType::Bool;
                }
                if op.is_bitwise() || matches!(op, BinOp::FloorDiv | BinOp::PyMod) {
                    return PolyType::I64;
                }
                let lt = self.infer_expr_type(lhs);
                let rt = self.infer_expr_type(rhs);
                if *op == BinOp::Div && self.func.source_lang == SourceLang::Python {
                    return PolyType::F64;
                }
                if lt == PolyType::F64 || rt == PolyType::F64 {
                    PolyType::F64
                } else {
                    PolyType::I64
                }
            }
            Expr::Select {
                then_expr,
                else_expr,
                ..
            } => {
                let tt = self.infer_expr_type(then_expr);
                let et = self.infer_expr_type(else_expr);
                if tt == PolyType::F64 || et == PolyType::F64 {
                    PolyType::F64
                } else {
                    tt
                }
            }
            Expr::Call { callee, args } => match callee.as_str() {
                "abs" => args
                    .first()
                    .map(|a| self.infer_expr_type(a))
                    .unwrap_or(PolyType::I64),
                "min" | "max" => {
                    if args.iter().any(|a| self.infer_expr_type(a) == PolyType::F64) {
                        PolyType::F64
                    } else {
                        PolyType::I64
                    }
                }
                "sqrt" | "floor" | "trunc" | "__py_pow" => PolyType::F64,
                _ => self
                    .sigs
                    .get(callee)
                    .map(|(_, ret)| *ret)
                    .unwrap_or(PolyType::I64),
            },
        }
    }

    fn coerce(&mut self, val: String, from: PolyType, to: PolyType) -> Result<String> {
        if from == to {
            return Ok(val);
        }
        let r = self.fresh_reg();
        match (from, to) {
            (PolyType::I64, PolyType::F64) => {
                self.emit_line(&format!("{r} = sitofp i64 {val} to double"));
                Ok(r)
            }
            (PolyType::F64, PolyType::I64) => {
                self.emit_line(&format!("{r} = fptosi double {val} to i64"));
                Ok(r)
            }
            (PolyType::Bool, PolyType::I64) => {
                self.emit_line(&format!("{r} = zext i1 {val} to i64"));
                Ok(r)
            }
            (PolyType::Bool, PolyType::F64) => {
                self.emit_line(&format!("{r} = uitofp i1 {val} to double"));
                Ok(r)
            }
            (PolyType::I64, PolyType::Bool) => {
                self.emit_line(&format!("{r} = icmp ne i64 {val}, 0"));
                Ok(r)
            }
            (PolyType::F64, PolyType::Bool) => {
                self.emit_line(&format!("{r} = fcmp one double {val}, 0.0"));
                Ok(r)
            }
            _ => Err(PolyglotError::TypeError {
                function: self.func.name.clone(),
                msg: format!("cannot coerce {from:?} to {to:?}"),
            }),
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        if self.terminated {
            return Ok(());
        }
        match stmt {
            Stmt::VarDecl { name, init, .. } => {
                let target_ty = self.var_types[name];
                let (val, val_ty) = self.emit_expr(init)?;
                let coerced = self.coerce(val, val_ty, target_ty)?;
                let ptr = self.var_ptrs[name].clone();
                self.emit_line(&format!(
                    "store {} {coerced}, ptr {ptr}",
                    target_ty.llvm_type()
                ));
            }
            Stmt::Assign { name, value } => {
                let target_ty = *self.var_types.get(name).ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("undeclared variable '{name}'"),
                    }
                })?;
                let (val, val_ty) = self.emit_expr(value)?;
                let coerced = self.coerce(val, val_ty, target_ty)?;
                let ptr = self.var_ptrs[name].clone();
                self.emit_line(&format!(
                    "store {} {coerced}, ptr {ptr}",
                    target_ty.llvm_type()
                ));
            }
            Stmt::IndexAssign {
                array,
                index,
                value,
            } => {
                let arr_ty = *self.var_types.get(array).ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("undeclared array '{array}'"),
                    }
                })?;
                let pointee = arr_ty.llvm_pointee_type().ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("cannot index into non-pointer '{array}' of type {arr_ty:?}"),
                    }
                })?;
                let elem_ty = arr_ty.elem_type().unwrap();

                let arr_ptr_slot = self.var_ptrs[array].clone();
                let base_ptr = self.fresh_reg();
                self.emit_line(&format!("{base_ptr} = load ptr, ptr {arr_ptr_slot}"));

                let (idx_val, idx_ty) = self.emit_expr(index)?;
                let idx_i64 = self.coerce(idx_val, idx_ty, PolyType::I64)?;

                let (rhs_val, rhs_ty) = self.emit_expr(value)?;
                let rhs_coerced = self.coerce(rhs_val, rhs_ty, elem_ty)?;

                let gep = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds {pointee}, ptr {base_ptr}, i64 {idx_i64}"
                ));

                if arr_ty == PolyType::PtrU8 {
                    let trunc = self.fresh_reg();
                    self.emit_line(&format!("{trunc} = trunc i64 {rhs_coerced} to i8"));
                    self.emit_line(&format!("store i8 {trunc}, ptr {gep}"));
                } else {
                    self.emit_line(&format!("store {pointee} {rhs_coerced}, ptr {gep}"));
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                // Fast-path for constant `if (true)` wrapper blocks
                if matches!(cond, Expr::BoolLit { value: true }) && else_body.is_empty() {
                    for s in then_body {
                        if self.terminated {
                            break;
                        }
                        self.emit_stmt(s)?;
                    }
                    return Ok(());
                }

                let (cval, cty) = self.emit_expr(cond)?;
                let cbool = self.coerce(cval, cty, PolyType::Bool)?;

                let then_lbl = self.fresh_lbl("if.then");
                let else_lbl = self.fresh_lbl("if.else");
                let end_lbl = self.fresh_lbl("if.end");

                if else_body.is_empty() {
                    self.emit_line(&format!(
                        "br i1 {cbool}, label %{then_lbl}, label %{end_lbl}"
                    ));
                    self.terminated = true;

                    self.start_block(&then_lbl);
                    for s in then_body {
                        if self.terminated {
                            break;
                        }
                        self.emit_stmt(s)?;
                    }
                    if !self.terminated {
                        self.emit_line(&format!("br label %{end_lbl}"));
                        self.terminated = true;
                    }

                    self.start_block(&end_lbl);
                } else {
                    self.emit_line(&format!(
                        "br i1 {cbool}, label %{then_lbl}, label %{else_lbl}"
                    ));
                    self.terminated = true;

                    self.start_block(&then_lbl);
                    for s in then_body {
                        if self.terminated {
                            break;
                        }
                        self.emit_stmt(s)?;
                    }
                    let then_term = self.terminated;
                    if !then_term {
                        self.emit_line(&format!("br label %{end_lbl}"));
                        self.terminated = true;
                    }

                    self.start_block(&else_lbl);
                    for s in else_body {
                        if self.terminated {
                            break;
                        }
                        self.emit_stmt(s)?;
                    }
                    let else_term = self.terminated;
                    if !else_term {
                        self.emit_line(&format!("br label %{end_lbl}"));
                        self.terminated = true;
                    }

                    if !(then_term && else_term) {
                        self.start_block(&end_lbl);
                    }
                }
            }
            Stmt::While { cond, body } => {
                let cond_lbl = self.fresh_lbl("while.cond");
                let body_lbl = self.fresh_lbl("while.body");
                let end_lbl = self.fresh_lbl("while.end");

                self.emit_line(&format!("br label %{cond_lbl}"));
                self.terminated = true;

                self.start_block(&cond_lbl);
                let (cval, cty) = self.emit_expr(cond)?;
                let cbool = self.coerce(cval, cty, PolyType::Bool)?;
                self.emit_line(&format!(
                    "br i1 {cbool}, label %{body_lbl}, label %{end_lbl}"
                ));
                self.terminated = true;

                self.start_block(&body_lbl);
                self.loop_stack.push((cond_lbl.clone(), end_lbl.clone()));
                for s in body {
                    if self.terminated {
                        break;
                    }
                    self.emit_stmt(s)?;
                }
                self.loop_stack.pop();
                if !self.terminated {
                    self.emit_line(&format!("br label %{cond_lbl}"));
                    self.terminated = true;
                }

                self.start_block(&end_lbl);
            }
            Stmt::ForRange {
                var,
                start,
                end,
                step,
                body,
            } => {
                let var_ptr = self.var_ptrs[var].clone();

                let (s_val, s_ty) = self.emit_expr(start)?;
                let s_i64 = self.coerce(s_val, s_ty, PolyType::I64)?;
                let (e_val, e_ty) = self.emit_expr(end)?;
                let e_i64 = self.coerce(e_val, e_ty, PolyType::I64)?;

                let (step_i64, const_step_sign): (String, Option<i8>) = match step {
                    None => ("1".to_string(), Some(1)),
                    Some(Expr::IntLit { value }) => {
                        let sign = if *value >= 0 { 1 } else { -1 };
                        (value.to_string(), Some(sign))
                    }
                    Some(Expr::UnaryOp {
                        op: UnaryOp::Neg,
                        expr,
                    }) if matches!(expr.as_ref(), Expr::IntLit { .. }) => {
                        if let Expr::IntLit { value } = expr.as_ref() {
                            let neg = value.wrapping_neg();
                            let sign = if neg >= 0 { 1 } else { -1 };
                            (neg.to_string(), Some(sign))
                        } else {
                            unreachable!()
                        }
                    }
                    Some(step_expr) => {
                        let (st_v, st_ty) = self.emit_expr(step_expr)?;
                        let st_i64 = self.coerce(st_v, st_ty, PolyType::I64)?;
                        (st_i64, None)
                    }
                };

                self.emit_line(&format!("store i64 {s_i64}, ptr {var_ptr}"));

                let cond_lbl = self.fresh_lbl("for.cond");
                let body_lbl = self.fresh_lbl("for.body");
                let inc_lbl = self.fresh_lbl("for.inc");
                let end_lbl = self.fresh_lbl("for.end");

                self.emit_line(&format!("br label %{cond_lbl}"));
                self.terminated = true;

                self.start_block(&cond_lbl);
                let cur = self.fresh_reg();
                self.emit_line(&format!("{cur} = load i64, ptr {var_ptr}"));

                let cmp = match const_step_sign {
                    Some(1) => {
                        let c = self.fresh_reg();
                        self.emit_line(&format!("{c} = icmp slt i64 {cur}, {e_i64}"));
                        c
                    }
                    Some(-1) => {
                        let c = self.fresh_reg();
                        self.emit_line(&format!("{c} = icmp sgt i64 {cur}, {e_i64}"));
                        c
                    }
                    _ => {
                        let pos = self.fresh_reg();
                        let lt = self.fresh_reg();
                        let gt = self.fresh_reg();
                        let sel = self.fresh_reg();
                        self.emit_line(&format!("{pos} = icmp sgt i64 {step_i64}, 0"));
                        self.emit_line(&format!("{lt} = icmp slt i64 {cur}, {e_i64}"));
                        self.emit_line(&format!("{gt} = icmp sgt i64 {cur}, {e_i64}"));
                        self.emit_line(&format!("{sel} = select i1 {pos}, i1 {lt}, i1 {gt}"));
                        sel
                    }
                };
                self.emit_line(&format!(
                    "br i1 {cmp}, label %{body_lbl}, label %{end_lbl}"
                ));
                self.terminated = true;

                self.start_block(&body_lbl);
                self.loop_stack.push((inc_lbl.clone(), end_lbl.clone()));
                for s in body {
                    if self.terminated {
                        break;
                    }
                    self.emit_stmt(s)?;
                }
                self.loop_stack.pop();
                if !self.terminated {
                    self.emit_line(&format!("br label %{inc_lbl}"));
                    self.terminated = true;
                }

                self.start_block(&inc_lbl);
                let cur2 = self.fresh_reg();
                let next = self.fresh_reg();
                self.emit_line(&format!("{cur2} = load i64, ptr {var_ptr}"));
                self.emit_line(&format!("{next} = add nsw i64 {cur2}, {step_i64}"));
                self.emit_line(&format!("store i64 {next}, ptr {var_ptr}"));
                self.emit_line(&format!("br label %{cond_lbl}"));
                self.terminated = true;

                self.start_block(&end_lbl);
            }
            Stmt::Return { value } => {
                match (value, self.func.ret_type) {
                    (None, PolyType::Void) => {
                        self.emit_line("ret void");
                    }
                    (Some(expr), PolyType::Void) => {
                        let _ = self.emit_expr(expr)?;
                        self.emit_line("ret void");
                    }
                    (Some(expr), ret_ty) => {
                        let (val, val_ty) = self.emit_expr(expr)?;
                        let coerced = self.coerce(val, val_ty, ret_ty)?;
                        self.emit_line(&format!("ret {} {coerced}", ret_ty.llvm_type()));
                    }
                    (None, ret_ty) => {
                        let zero = match ret_ty {
                            PolyType::I64 => "0",
                            PolyType::F64 => "0.0",
                            PolyType::Bool => "false",
                            _ => "null",
                        };
                        self.emit_line(&format!("ret {} {zero}", ret_ty.llvm_type()));
                    }
                }
                self.terminated = true;
            }
            Stmt::ExprStmt { expr } => {
                let _ = self.emit_expr(expr)?;
            }
            Stmt::Break => {
                let (_, brk) = self.loop_stack.last().cloned().ok_or_else(|| {
                    PolyglotError::CodegenError(format!(
                        "'break' outside loop in function '{}'",
                        self.func.name
                    ))
                })?;
                self.emit_line(&format!("br label %{brk}"));
                self.terminated = true;
            }
            Stmt::Continue => {
                let (cont, _) = self.loop_stack.last().cloned().ok_or_else(|| {
                    PolyglotError::CodegenError(format!(
                        "'continue' outside loop in function '{}'",
                        self.func.name
                    ))
                })?;
                self.emit_line(&format!("br label %{cont}"));
                self.terminated = true;
            }
        }
        Ok(())
    }

    fn emit_expr(&mut self, expr: &Expr) -> Result<(String, PolyType)> {
        match expr {
            Expr::IntLit { value } => Ok((value.to_string(), PolyType::I64)),
            Expr::FloatLit { value } => Ok((format_llvm_f64(*value), PolyType::F64)),
            Expr::BoolLit { value } => Ok((
                if *value { "true" } else { "false" }.to_string(),
                PolyType::Bool,
            )),
            Expr::Var { name } => {
                let ty = *self.var_types.get(name).ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("use of undeclared variable '{name}'"),
                    }
                })?;
                let ptr = self.var_ptrs[name].clone();
                let r = self.fresh_reg();
                self.emit_line(&format!("{r} = load {}, ptr {ptr}", ty.llvm_type()));
                Ok((r, ty))
            }
            Expr::Cast { expr, target } => {
                let (v, ty) = self.emit_expr(expr)?;
                let c = self.coerce(v, ty, *target)?;
                Ok((c, *target))
            }
            Expr::UnaryOp { op, expr } => {
                let (v, ty) = self.emit_expr(expr)?;
                match op {
                    UnaryOp::Neg => {
                        let r = self.fresh_reg();
                        if ty == PolyType::F64 {
                            self.emit_line(&format!("{r} = fneg {}double {v}", self.fmf()));
                            Ok((r, PolyType::F64))
                        } else {
                            let vi = self.coerce(v, ty, PolyType::I64)?;
                            self.emit_line(&format!("{r} = sub i64 0, {vi}"));
                            Ok((r, PolyType::I64))
                        }
                    }
                    UnaryOp::Not => {
                        let vb = self.coerce(v, ty, PolyType::Bool)?;
                        let r = self.fresh_reg();
                        self.emit_line(&format!("{r} = xor i1 {vb}, true"));
                        Ok((r, PolyType::Bool))
                    }
                    UnaryOp::BitNot => {
                        let vi = self.coerce(v, ty, PolyType::I64)?;
                        let r = self.fresh_reg();
                        self.emit_line(&format!("{r} = xor i64 {vi}, -1"));
                        Ok((r, PolyType::I64))
                    }
                }
            }
            Expr::Index { base, index } => {
                let (base_ptr, base_ty) = self.emit_expr(base)?;
                let pointee = base_ty.llvm_pointee_type().ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("cannot index into non-pointer type {base_ty:?}"),
                    }
                })?;
                let elem_ty = base_ty.elem_type().unwrap();

                let (idx_v, idx_ty) = self.emit_expr(index)?;
                let idx_i64 = self.coerce(idx_v, idx_ty, PolyType::I64)?;

                let gep = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds {pointee}, ptr {base_ptr}, i64 {idx_i64}"
                ));

                if base_ty == PolyType::PtrU8 {
                    let b = self.fresh_reg();
                    let w = self.fresh_reg();
                    self.emit_line(&format!("{b} = load i8, ptr {gep}"));
                    self.emit_line(&format!("{w} = zext i8 {b} to i64"));
                    Ok((w, PolyType::I64))
                } else {
                    let r = self.fresh_reg();
                    self.emit_line(&format!("{r} = load {pointee}, ptr {gep}"));
                    Ok((r, elem_ty))
                }
            }
            Expr::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                let (cv, ct) = self.emit_expr(cond)?;
                let cb = self.coerce(cv, ct, PolyType::Bool)?;
                let (tv, tt) = self.emit_expr(then_expr)?;
                let (ev, et) = self.emit_expr(else_expr)?;
                let res_ty = if tt == PolyType::F64 || et == PolyType::F64 {
                    PolyType::F64
                } else {
                    tt
                };
                let tv2 = self.coerce(tv, tt, res_ty)?;
                let ev2 = self.coerce(ev, et, res_ty)?;
                let r = self.fresh_reg();
                self.emit_line(&format!(
                    "{r} = select i1 {cb}, {} {tv2}, {} {ev2}",
                    res_ty.llvm_type(),
                    res_ty.llvm_type()
                ));
                Ok((r, res_ty))
            }
            Expr::BinOp {
                op: BinOp::And,
                lhs,
                rhs,
            } => {
                // Short-circuiting `lhs && rhs`
                let (lv, lt) = self.emit_expr(lhs)?;
                let lb = self.coerce(lv, lt, PolyType::Bool)?;
                let lhs_end = self.cur_label.clone();
                let rhs_lbl = self.fresh_lbl("and.rhs");
                let merge_lbl = self.fresh_lbl("and.end");

                self.emit_line(&format!(
                    "br i1 {lb}, label %{rhs_lbl}, label %{merge_lbl}"
                ));
                self.terminated = true;

                self.start_block(&rhs_lbl);
                let (rv, rt) = self.emit_expr(rhs)?;
                let rb = self.coerce(rv, rt, PolyType::Bool)?;
                let rhs_end = self.cur_label.clone();
                self.emit_line(&format!("br label %{merge_lbl}"));
                self.terminated = true;

                self.start_block(&merge_lbl);
                let phi = self.fresh_reg();
                self.emit_line(&format!(
                    "{phi} = phi i1 [ false, %{lhs_end} ], [ {rb}, %{rhs_end} ]"
                ));
                Ok((phi, PolyType::Bool))
            }
            Expr::BinOp {
                op: BinOp::Or,
                lhs,
                rhs,
            } => {
                // Short-circuiting `lhs || rhs`
                let (lv, lt) = self.emit_expr(lhs)?;
                let lb = self.coerce(lv, lt, PolyType::Bool)?;
                let lhs_end = self.cur_label.clone();
                let rhs_lbl = self.fresh_lbl("or.rhs");
                let merge_lbl = self.fresh_lbl("or.end");

                self.emit_line(&format!(
                    "br i1 {lb}, label %{merge_lbl}, label %{rhs_lbl}"
                ));
                self.terminated = true;

                self.start_block(&rhs_lbl);
                let (rv, rt) = self.emit_expr(rhs)?;
                let rb = self.coerce(rv, rt, PolyType::Bool)?;
                let rhs_end = self.cur_label.clone();
                self.emit_line(&format!("br label %{merge_lbl}"));
                self.terminated = true;

                self.start_block(&merge_lbl);
                let phi = self.fresh_reg();
                self.emit_line(&format!(
                    "{phi} = phi i1 [ true, %{lhs_end} ], [ {rb}, %{rhs_end} ]"
                ));
                Ok((phi, PolyType::Bool))
            }
            Expr::BinOp { op, lhs, rhs } => self.emit_binop(*op, lhs, rhs),
            Expr::Call { callee, args } => self.emit_call(callee, args),
        }
    }

    fn emit_binop(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr) -> Result<(String, PolyType)> {
        let (lv, lt) = self.emit_expr(lhs)?;
        let (rv, rt) = self.emit_expr(rhs)?;

        // Bitwise & integer floor/mod operations
        if op.is_bitwise() || matches!(op, BinOp::FloorDiv | BinOp::PyMod) {
            let l = self.coerce(lv, lt, PolyType::I64)?;
            let r = self.coerce(rv, rt, PolyType::I64)?;
            match op {
                BinOp::BitAnd => {
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{res} = and i64 {l}, {r}"));
                    return Ok((res, PolyType::I64));
                }
                BinOp::BitOr => {
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{res} = or i64 {l}, {r}"));
                    return Ok((res, PolyType::I64));
                }
                BinOp::BitXor => {
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{res} = xor i64 {l}, {r}"));
                    return Ok((res, PolyType::I64));
                }
                BinOp::Shl => {
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{res} = shl i64 {l}, {r}"));
                    return Ok((res, PolyType::I64));
                }
                BinOp::Shr => {
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{res} = ashr i64 {l}, {r}"));
                    return Ok((res, PolyType::I64));
                }
                BinOp::UShr => {
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{res} = lshr i64 {l}, {r}"));
                    return Ok((res, PolyType::I64));
                }
                BinOp::FloorDiv => {
                    // Branchless exact Python floor division:
                    // q = sdiv(l, r); rem = srem(l, r);
                    // if rem != 0 && (rem ^ r) < 0 { q -= 1 }
                    let q = self.fresh_reg();
                    let rem = self.fresh_reg();
                    let rem_nz = self.fresh_reg();
                    let xr = self.fresh_reg();
                    let diff_sign = self.fresh_reg();
                    let need_adj = self.fresh_reg();
                    let adj = self.fresh_reg();
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{q} = sdiv i64 {l}, {r}"));
                    self.emit_line(&format!("{rem} = srem i64 {l}, {r}"));
                    self.emit_line(&format!("{rem_nz} = icmp ne i64 {rem}, 0"));
                    self.emit_line(&format!("{xr} = xor i64 {rem}, {r}"));
                    self.emit_line(&format!("{diff_sign} = icmp slt i64 {xr}, 0"));
                    self.emit_line(&format!("{need_adj} = and i1 {rem_nz}, {diff_sign}"));
                    self.emit_line(&format!("{adj} = zext i1 {need_adj} to i64"));
                    self.emit_line(&format!("{res} = sub i64 {q}, {adj}"));
                    return Ok((res, PolyType::I64));
                }
                BinOp::PyMod => {
                    // Branchless exact Python modulo:
                    // rem = srem(l, r);
                    // if rem != 0 && (rem ^ r) < 0 { rem += r }
                    let rem = self.fresh_reg();
                    let rem_nz = self.fresh_reg();
                    let xr = self.fresh_reg();
                    let diff_sign = self.fresh_reg();
                    let need_adj = self.fresh_reg();
                    let rem_adj = self.fresh_reg();
                    let res = self.fresh_reg();
                    self.emit_line(&format!("{rem} = srem i64 {l}, {r}"));
                    self.emit_line(&format!("{rem_nz} = icmp ne i64 {rem}, 0"));
                    self.emit_line(&format!("{xr} = xor i64 {rem}, {r}"));
                    self.emit_line(&format!("{diff_sign} = icmp slt i64 {xr}, 0"));
                    self.emit_line(&format!("{need_adj} = and i1 {rem_nz}, {diff_sign}"));
                    self.emit_line(&format!("{rem_adj} = add i64 {rem}, {r}"));
                    self.emit_line(&format!(
                        "{res} = select i1 {need_adj}, i64 {rem_adj}, i64 {rem}"
                    ));
                    return Ok((res, PolyType::I64));
                }
                _ => unreachable!(),
            }
        }

        // Comparisons
        if op.is_comparison() {
            let res = self.fresh_reg();
            if lt == PolyType::F64 || rt == PolyType::F64 {
                let l = self.coerce(lv, lt, PolyType::F64)?;
                let r = self.coerce(rv, rt, PolyType::F64)?;
                let pred = match op {
                    BinOp::Eq => "oeq",
                    BinOp::Ne => "une",
                    BinOp::Lt => "olt",
                    BinOp::Le => "ole",
                    BinOp::Gt => "ogt",
                    BinOp::Ge => "oge",
                    _ => unreachable!(),
                };
                self.emit_line(&format!("{res} = fcmp {}{pred} double {l}, {r}", self.fmf()));
            } else if lt == PolyType::Bool && rt == PolyType::Bool {
                let pred = match op {
                    BinOp::Eq => "eq",
                    BinOp::Ne => "ne",
                    BinOp::Lt => "ult",
                    BinOp::Le => "ule",
                    BinOp::Gt => "ugt",
                    BinOp::Ge => "uge",
                    _ => unreachable!(),
                };
                self.emit_line(&format!("{res} = icmp {pred} i1 {lv}, {rv}"));
            } else {
                let l = self.coerce(lv, lt, PolyType::I64)?;
                let r = self.coerce(rv, rt, PolyType::I64)?;
                let pred = match op {
                    BinOp::Eq => "eq",
                    BinOp::Ne => "ne",
                    BinOp::Lt => "slt",
                    BinOp::Le => "sle",
                    BinOp::Gt => "sgt",
                    BinOp::Ge => "sge",
                    _ => unreachable!(),
                };
                self.emit_line(&format!("{res} = icmp {pred} i64 {l}, {r}"));
            }
            return Ok((res, PolyType::Bool));
        }

        // Arithmetic (+, -, *, /, %)
        let use_float = lt == PolyType::F64
            || rt == PolyType::F64
            || (op == BinOp::Div && self.func.source_lang == SourceLang::Python);

        let res = self.fresh_reg();
        if use_float {
            let l = self.coerce(lv, lt, PolyType::F64)?;
            let r = self.coerce(rv, rt, PolyType::F64)?;
            let fmf = self.fmf();
            let inst = match op {
                BinOp::Add => "fadd",
                BinOp::Sub => "fsub",
                BinOp::Mul => "fmul",
                BinOp::Div => "fdiv",
                BinOp::Mod => "frem",
                _ => unreachable!(),
            };
            self.emit_line(&format!("{res} = {inst} {fmf}double {l}, {r}"));
            Ok((res, PolyType::F64))
        } else {
            let l = self.coerce(lv, lt, PolyType::I64)?;
            let r = self.coerce(rv, rt, PolyType::I64)?;
            let inst = match op {
                BinOp::Add => "add",
                BinOp::Sub => "sub",
                BinOp::Mul => "mul",
                BinOp::Div => "sdiv",
                BinOp::Mod => "srem",
                _ => unreachable!(),
            };
            self.emit_line(&format!("{res} = {inst} i64 {l}, {r}"));
            Ok((res, PolyType::I64))
        }
    }

    fn emit_call(&mut self, callee: &str, args: &[Expr]) -> Result<(String, PolyType)> {
        // Builtin math intrinsics
        match callee {
            "abs" if args.len() == 1 => {
                let (v, ty) = self.emit_expr(&args[0])?;
                let r = self.fresh_reg();
                if ty == PolyType::F64 {
                    self.used_intrinsics
                        .insert("declare double @llvm.fabs.f64(double)");
                    self.emit_line(&format!("{r} = call double @llvm.fabs.f64(double {v})"));
                    return Ok((r, PolyType::F64));
                } else {
                    let vi = self.coerce(v, ty, PolyType::I64)?;
                    self.used_intrinsics
                        .insert("declare i64 @llvm.abs.i64(i64, i1 immarg)");
                    self.emit_line(&format!(
                        "{r} = call i64 @llvm.abs.i64(i64 {vi}, i1 false)"
                    ));
                    return Ok((r, PolyType::I64));
                }
            }
            "min" | "max" if args.len() == 2 => {
                let (av, at) = self.emit_expr(&args[0])?;
                let (bv, bt) = self.emit_expr(&args[1])?;
                let r = self.fresh_reg();
                if at == PolyType::F64 || bt == PolyType::F64 {
                    let a = self.coerce(av, at, PolyType::F64)?;
                    let b = self.coerce(bv, bt, PolyType::F64)?;
                    let (decl, name) = if callee == "min" {
                        (
                            "declare double @llvm.minnum.f64(double, double)",
                            "@llvm.minnum.f64",
                        )
                    } else {
                        (
                            "declare double @llvm.maxnum.f64(double, double)",
                            "@llvm.maxnum.f64",
                        )
                    };
                    self.used_intrinsics.insert(decl);
                    self.emit_line(&format!("{r} = call double {name}(double {a}, double {b})"));
                    return Ok((r, PolyType::F64));
                } else {
                    let a = self.coerce(av, at, PolyType::I64)?;
                    let b = self.coerce(bv, bt, PolyType::I64)?;
                    let (decl, name) = if callee == "min" {
                        ("declare i64 @llvm.smin.i64(i64, i64)", "@llvm.smin.i64")
                    } else {
                        ("declare i64 @llvm.smax.i64(i64, i64)", "@llvm.smax.i64")
                    };
                    self.used_intrinsics.insert(decl);
                    self.emit_line(&format!("{r} = call i64 {name}(i64 {a}, i64 {b})"));
                    return Ok((r, PolyType::I64));
                }
            }
            "sqrt" | "floor" | "trunc" if args.len() == 1 => {
                let (v, ty) = self.emit_expr(&args[0])?;
                let vf = self.coerce(v, ty, PolyType::F64)?;
                let r = self.fresh_reg();
                let (decl, name) = match callee {
                    "sqrt" => ("declare double @llvm.sqrt.f64(double)", "@llvm.sqrt.f64"),
                    "floor" => ("declare double @llvm.floor.f64(double)", "@llvm.floor.f64"),
                    "trunc" => ("declare double @llvm.trunc.f64(double)", "@llvm.trunc.f64"),
                    _ => unreachable!(),
                };
                self.used_intrinsics.insert(decl);
                self.emit_line(&format!("{r} = call double {name}(double {vf})"));
                return Ok((r, PolyType::F64));
            }
            "__py_pow" if args.len() == 2 => {
                let (av, at) = self.emit_expr(&args[0])?;
                let (bv, bt) = self.emit_expr(&args[1])?;
                let a = self.coerce(av, at, PolyType::F64)?;
                let b = self.coerce(bv, bt, PolyType::F64)?;
                let r = self.fresh_reg();
                self.used_intrinsics
                    .insert("declare double @llvm.pow.f64(double, double)");
                self.emit_line(&format!(
                    "{r} = call double @llvm.pow.f64(double {a}, double {b})"
                ));
                return Ok((r, PolyType::F64));
            }
            _ => {}
        }

        // Direct cross-language C-ABI function call (Python / TS / C / Rust)
        let (param_tys, ret_ty) = self
            .sigs
            .get(callee)
            .cloned()
            .ok_or_else(|| PolyglotError::TypeError {
                function: self.func.name.clone(),
                msg: format!("call to unknown function '{callee}'"),
            })?;

        if param_tys.len() != args.len() {
            return Err(PolyglotError::TypeError {
                function: self.func.name.clone(),
                msg: format!(
                    "function '{callee}' expects {} arguments, got {}",
                    param_tys.len(),
                    args.len()
                ),
            });
        }

        let mut llvm_args = Vec::with_capacity(args.len());
        for (arg_expr, expected_ty) in args.iter().zip(param_tys.iter()) {
            let (av, at) = self.emit_expr(arg_expr)?;
            let coerced = self.coerce(av, at, *expected_ty)?;
            llvm_args.push(format!("{} {coerced}", expected_ty.llvm_type()));
        }

        if ret_ty == PolyType::Void {
            self.emit_line(&format!("call void @{callee}({})", llvm_args.join(", ")));
            Ok(("0".to_string(), PolyType::Void))
        } else {
            let r = self.fresh_reg();
            self.emit_line(&format!(
                "{r} = call {} @{callee}({})",
                ret_ty.llvm_type(),
                llvm_args.join(", ")
            ));
            Ok((r, ret_ty))
        }
    }
}
