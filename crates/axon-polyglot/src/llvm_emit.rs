use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, StructDef, UnaryOp,
};

const AXON_ARENA_ALLOC_HELPER: &str = r#"define internal ptr @__axon_arena_alloc(ptr %arena, i64 %bytes) #0 {
entry:
  %aligned_tmp = add i64 %bytes, 7
  %aligned = and i64 %aligned_tmp, -8
  %base_gep = getelementptr inbounds %axon.arena, ptr %arena, i32 0, i32 0
  %off_gep = getelementptr inbounds %axon.arena, ptr %arena, i32 0, i32 1
  %cap_gep = getelementptr inbounds %axon.arena, ptr %arena, i32 0, i32 2
  %base = load ptr, ptr %base_gep
  %off = load i64, ptr %off_gep
  %cap = load i64, ptr %cap_gep
  %new_off = add i64 %off, %aligned
  %ok = icmp ule i64 %new_off, %cap
  br i1 %ok, label %alloc.ok, label %alloc.oom
alloc.ok:
  store i64 %new_off, ptr %off_gep
  %out = getelementptr inbounds i8, ptr %base, i64 %off
  ret ptr %out
alloc.oom:
  ret ptr null
}"#;

/// Emit valid, mem2reg-friendly LLVM 21 IR (`.ll`) for a `PolyModule` (Tier 0 + Tier 1 + Tier 2).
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

    // Tier 1 + Tier 2 + Tier 3A/3B standard ABI struct layouts
    writeln!(out, "%axon.slice = type {{ ptr, i64 }}").unwrap();
    writeln!(out, "%axon.opt.i64 = type {{ i1, i64 }}").unwrap();
    writeln!(out, "%axon.opt.f64 = type {{ i1, double }}").unwrap();
    writeln!(out, "%axon.res.i64 = type {{ i1, i64, i64 }}").unwrap();
    writeln!(out, "%axon.arena = type {{ ptr, i64, i64 }}").unwrap();
    writeln!(out, "%axon.vec = type {{ ptr, i64, i64 }}").unwrap();
    writeln!(out, "%axon.deopt.i64 = type {{ i64, i64 }}").unwrap();
    writeln!(out, "%axon.deopt.f64 = type {{ i64, double }}").unwrap();
    writeln!(out, "%axon.enum = type {{ i32, i64 }}").unwrap();
    for sdef in &module.structs {
        let fields_llvm: Vec<String> = sdef
            .fields
            .iter()
            .map(|f| f.ty.llvm_type_in_module(&module.structs))
            .collect();
        writeln!(
            out,
            "%struct.{} = type {{ {} }}",
            sdef.name,
            fields_llvm.join(", ")
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    // Emit external declarations (C, Rust, or other polyglot units)
    for ext in &module.externs {
        let params_str: Vec<String> = ext
            .params
            .iter()
            .map(|p| {
                let ty_str = p.ty.llvm_type_in_module(&module.structs);
                if p.ty.is_ptr() && p.noalias {
                    format!("{ty_str} noalias")
                } else {
                    ty_str
                }
            })
            .collect();
        writeln!(
            out,
            "declare dso_local {} @{}({}) #0",
            ext.ret_type.llvm_type_in_module(&module.structs),
            ext.name,
            params_str.join(", ")
        )
        .unwrap();
    }
    if !module.externs.is_empty() {
        writeln!(out).unwrap();
    }

    let mut used_intrinsics: BTreeSet<&'static str> = BTreeSet::new();
    let mut needs_arena_helper = false;

    for func in &module.functions {
        let mut emitter = FnEmitter::new(
            func,
            &sigs,
            &module.structs,
            &mut used_intrinsics,
            &mut needs_arena_helper,
        );
        let ir = emitter.emit()?;
        out.push_str(&ir);
        out.push('\n');
    }

    if needs_arena_helper {
        writeln!(out, "{AXON_ARENA_ALLOC_HELPER}").unwrap();
        writeln!(out).unwrap();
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

fn zero_literal_for_type(ty: PolyType) -> &'static str {
    match ty {
        PolyType::I64 | PolyType::I32 | PolyType::U32 => "0",
        PolyType::F64 | PolyType::F32 => "0.0",
        PolyType::Bool => "false",
        PolyType::PtrI64
        | PolyType::PtrF64
        | PolyType::PtrU8
        | PolyType::PtrI32
        | PolyType::PtrF32
        | PolyType::PtrStruct(_)
        | PolyType::PtrArena
        | PolyType::FnPtr => "null",
        PolyType::SliceI64
        | PolyType::SliceF64
        | PolyType::SliceF32
        | PolyType::SliceI32
        | PolyType::SliceU8
        | PolyType::StrSlice
        | PolyType::Struct(_)
        | PolyType::OptionI64
        | PolyType::OptionF64
        | PolyType::ResultI64
        | PolyType::ArenaVecI64
        | PolyType::ArenaVecF64
        | PolyType::ArenaVecF32
        | PolyType::ArenaVecU8
        | PolyType::DeoptI64
        | PolyType::DeoptF64
        | PolyType::Enum(_) => "zeroinitializer",
        PolyType::Void => "0",
    }
}

struct FnEmitter<'a> {
    func: &'a PolyFunction,
    sigs: &'a HashMap<String, (Vec<PolyType>, PolyType)>,
    structs: &'a [StructDef],
    used_intrinsics: &'a mut BTreeSet<&'static str>,
    needs_arena_helper: &'a mut bool,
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
        structs: &'a [StructDef],
        used_intrinsics: &'a mut BTreeSet<&'static str>,
        needs_arena_helper: &'a mut bool,
    ) -> Self {
        Self {
            func,
            sigs,
            structs,
            used_intrinsics,
            needs_arena_helper,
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

    fn llvm_ty(&self, ty: PolyType) -> String {
        ty.llvm_type_in_module(self.structs)
    }

    fn encode_enum_payload(&mut self, val: String, ty: PolyType) -> Result<String> {
        let r = self.fresh_reg();
        match ty {
            PolyType::I64 => Ok(val),
            PolyType::I32 => {
                self.emit_line(&format!("{r} = sext i32 {val} to i64"));
                Ok(r)
            }
            PolyType::U32 => {
                self.emit_line(&format!("{r} = zext i32 {val} to i64"));
                Ok(r)
            }
            PolyType::Bool => {
                self.emit_line(&format!("{r} = zext i1 {val} to i64"));
                Ok(r)
            }
            PolyType::F64 => {
                self.emit_line(&format!("{r} = bitcast double {val} to i64"));
                Ok(r)
            }
            PolyType::F32 => {
                let bits = self.fresh_reg();
                self.emit_line(&format!("{bits} = bitcast float {val} to i32"));
                self.emit_line(&format!("{r} = zext i32 {bits} to i64"));
                Ok(r)
            }
            t if t.is_ptr() => {
                self.emit_line(&format!("{r} = ptrtoint ptr {val} to i64"));
                Ok(r)
            }
            other => Err(PolyglotError::TypeError {
                function: self.func.name.clone(),
                msg: format!("unsupported enum payload type {other:?}"),
            }),
        }
    }

    fn decode_enum_payload(&mut self, raw_i64: &str, ty: PolyType) -> Result<String> {
        let r = self.fresh_reg();
        match ty {
            PolyType::I64 => Ok(raw_i64.to_string()),
            PolyType::I32 | PolyType::U32 => {
                self.emit_line(&format!("{r} = trunc i64 {raw_i64} to i32"));
                Ok(r)
            }
            PolyType::Bool => {
                self.emit_line(&format!("{r} = icmp ne i64 {raw_i64}, 0"));
                Ok(r)
            }
            PolyType::F64 => {
                self.emit_line(&format!("{r} = bitcast i64 {raw_i64} to double"));
                Ok(r)
            }
            PolyType::F32 => {
                let bits = self.fresh_reg();
                self.emit_line(&format!("{bits} = trunc i64 {raw_i64} to i32"));
                self.emit_line(&format!("{r} = bitcast i32 {bits} to float"));
                Ok(r)
            }
            t if t.is_ptr() => {
                self.emit_line(&format!("{r} = inttoptr i64 {raw_i64} to ptr"));
                Ok(r)
            }
            other => Err(PolyglotError::TypeError {
                function: self.func.name.clone(),
                msg: format!("unsupported enum payload decode type {other:?}"),
            }),
        }
    }

    fn resolve_struct_field(&self, struct_id: u32, field: &str) -> Result<(usize, String, PolyType)> {
        let sdef = self
            .structs
            .get(struct_id as usize)
            .ok_or_else(|| PolyglotError::TypeError {
                function: self.func.name.clone(),
                msg: format!("unknown struct id {struct_id}"),
            })?;
        for (idx, f) in sdef.fields.iter().enumerate() {
            if f.name == field {
                return Ok((idx, format!("%struct.{}", sdef.name), f.ty));
            }
        }
        Err(PolyglotError::TypeError {
            function: self.func.name.clone(),
            msg: format!("struct '{}' has no field '{}'", sdef.name, field),
        })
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
                format!("{}{} %arg.{}", self.llvm_ty(p.ty), noalias, p.name)
            })
            .collect();

        let has_mem_param = self
            .func
            .params
            .iter()
            .any(|p| p.ty.is_ptr() || p.ty.is_slice() || p.ty.is_arena_vec());
        let attr_idx = if self.func.pure && !has_mem_param {
            1
        } else {
            0
        };

        writeln!(
            header,
            "define dso_local {} @{}({}) #{} {{",
            self.llvm_ty(self.func.ret_type),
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
            if *ty == PolyType::Void {
                continue;
            }
            let ptr = format!("%var.{name}");
            self.var_ptrs.insert(name.clone(), ptr.clone());
            self.emit_line(&format!("{ptr} = alloca {}", self.llvm_ty(*ty)));
        }

        for (name, ty) in &all_vars {
            if *ty == PolyType::Void {
                continue;
            }
            let ptr = self.var_ptrs[name].clone();
            let lty = self.llvm_ty(*ty);
            if param_names.contains_key(name) {
                self.emit_line(&format!("store {lty} %arg.{name}, ptr {ptr}"));
            } else {
                let zero = zero_literal_for_type(*ty);
                self.emit_line(&format!("store {lty} {zero}, ptr {ptr}"));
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
            if self.func.ret_type == PolyType::Void {
                self.emit_line("ret void");
            } else {
                let lty = self.llvm_ty(self.func.ret_type);
                let zero = zero_literal_for_type(self.func.ret_type);
                self.emit_line(&format!("ret {lty} {zero}"));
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
                Stmt::MatchEnum {
                    arms,
                    default_body,
                    ..
                } => {
                    for arm in arms {
                        if let Some((bname, bty)) = &arm.binding {
                            if self.var_types.get(bname) != Some(bty) {
                                self.var_types.insert(bname.clone(), *bty);
                                *changed = true;
                            }
                        }
                        self.collect_vars(&arm.body, changed);
                    }
                    self.collect_vars(default_body, changed);
                }
                Stmt::IndexAssign { .. }
                | Stmt::FieldAssign { .. }
                | Stmt::VecPush { .. }
                | Stmt::DeoptGuard { .. }
                | Stmt::Return { .. }
                | Stmt::ExprStmt { .. }
                | Stmt::Break
                | Stmt::Continue => {}
            }
        }
    }

    fn infer_expr_type(&self, expr: &Expr) -> PolyType {
        match expr {
            Expr::StrLit { .. } => PolyType::I64,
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
                } else if lt == PolyType::F32 || rt == PolyType::F32 {
                    PolyType::F32
                } else if lt == PolyType::I32 && rt == PolyType::I32 {
                    PolyType::I32
                } else if lt == PolyType::U32 && rt == PolyType::U32 {
                    PolyType::U32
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
                } else if tt == PolyType::F32 || et == PolyType::F32 {
                    PolyType::F32
                } else {
                    tt
                }
            }
            Expr::Len { .. } => PolyType::I64,
            Expr::Field { base, field } => {
                let bt = self.infer_expr_type(base);
                match bt {
                    PolyType::Struct(id) | PolyType::PtrStruct(id) => self
                        .structs
                        .get(id as usize)
                        .and_then(|s| s.fields.iter().find(|f| f.name == *field))
                        .map(|f| f.ty)
                        .unwrap_or(PolyType::I64),
                    _ if field == "len" || field == "length" => PolyType::I64,
                    _ => PolyType::I64,
                }
            }
            Expr::SliceMake { slice_ty, .. } => *slice_ty,
            Expr::SliceSub { base, .. } => self.infer_expr_type(base),
            Expr::OptionSome { opt_ty, .. } | Expr::OptionNone { opt_ty } => *opt_ty,
            Expr::ResultOk { .. } | Expr::ResultErr { .. } => PolyType::ResultI64,
            Expr::IsSome { .. } => PolyType::Bool,
            Expr::UnwrapOr { expr, default } => match self.infer_expr_type(expr) {
                PolyType::OptionI64 | PolyType::ResultI64 => PolyType::I64,
                PolyType::OptionF64 => PolyType::F64,
                _ => self.infer_expr_type(default),
            },
            Expr::ArenaVecNew { vec_ty, .. } => *vec_ty,
            Expr::DeoptOk { deopt_ty, .. } => *deopt_ty,
            Expr::HostCallback { ret_ty, .. } => *ret_ty,
            Expr::EnumMake { enum_id, .. } => PolyType::Enum(*enum_id),
            Expr::EnumTag { .. } => PolyType::I32,
            Expr::EnumPayload { payload_ty, .. } => *payload_ty,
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
                "thread_id_x" | "block_id_x" | "block_dim_x" | "global_id_x" => PolyType::I64,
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
            (PolyType::I64, PolyType::F32) => {
                self.emit_line(&format!("{r} = sitofp i64 {val} to float"));
                Ok(r)
            }
            (PolyType::I64, PolyType::I32) | (PolyType::I64, PolyType::U32) => {
                self.emit_line(&format!("{r} = trunc i64 {val} to i32"));
                Ok(r)
            }
            (PolyType::I32, PolyType::I64) => {
                self.emit_line(&format!("{r} = sext i32 {val} to i64"));
                Ok(r)
            }
            (PolyType::U32, PolyType::I64) => {
                self.emit_line(&format!("{r} = zext i32 {val} to i64"));
                Ok(r)
            }
            (PolyType::I32, PolyType::U32) | (PolyType::U32, PolyType::I32) => Ok(val),
            (PolyType::I32, PolyType::F32) => {
                self.emit_line(&format!("{r} = sitofp i32 {val} to float"));
                Ok(r)
            }
            (PolyType::U32, PolyType::F32) => {
                self.emit_line(&format!("{r} = uitofp i32 {val} to float"));
                Ok(r)
            }
            (PolyType::I32, PolyType::F64) => {
                self.emit_line(&format!("{r} = sitofp i32 {val} to double"));
                Ok(r)
            }
            (PolyType::U32, PolyType::F64) => {
                self.emit_line(&format!("{r} = uitofp i32 {val} to double"));
                Ok(r)
            }
            (PolyType::F32, PolyType::F64) => {
                self.emit_line(&format!("{r} = fpext float {val} to double"));
                Ok(r)
            }
            (PolyType::F64, PolyType::F32) => {
                self.emit_line(&format!("{r} = fptrunc double {val} to float"));
                Ok(r)
            }
            (PolyType::F32, PolyType::I64) => {
                self.emit_line(&format!("{r} = fptosi float {val} to i64"));
                Ok(r)
            }
            (PolyType::F32, PolyType::I32) => {
                self.emit_line(&format!("{r} = fptosi float {val} to i32"));
                Ok(r)
            }
            (PolyType::F32, PolyType::U32) => {
                self.emit_line(&format!("{r} = fptoui float {val} to i32"));
                Ok(r)
            }
            (PolyType::F64, PolyType::I64) => {
                self.emit_line(&format!("{r} = fptosi double {val} to i64"));
                Ok(r)
            }
            (PolyType::F64, PolyType::I32) => {
                self.emit_line(&format!("{r} = fptosi double {val} to i32"));
                Ok(r)
            }
            (PolyType::F64, PolyType::U32) => {
                self.emit_line(&format!("{r} = fptoui double {val} to i32"));
                Ok(r)
            }
            (PolyType::Bool, PolyType::I64) => {
                self.emit_line(&format!("{r} = zext i1 {val} to i64"));
                Ok(r)
            }
            (PolyType::Bool, PolyType::I32) | (PolyType::Bool, PolyType::U32) => {
                self.emit_line(&format!("{r} = zext i1 {val} to i32"));
                Ok(r)
            }
            (PolyType::Bool, PolyType::F64) => {
                self.emit_line(&format!("{r} = uitofp i1 {val} to double"));
                Ok(r)
            }
            (PolyType::Bool, PolyType::F32) => {
                self.emit_line(&format!("{r} = uitofp i1 {val} to float"));
                Ok(r)
            }
            (PolyType::I64, PolyType::Bool) => {
                self.emit_line(&format!("{r} = icmp ne i64 {val}, 0"));
                Ok(r)
            }
            (PolyType::I32, PolyType::Bool) | (PolyType::U32, PolyType::Bool) => {
                self.emit_line(&format!("{r} = icmp ne i32 {val}, 0"));
                Ok(r)
            }
            (PolyType::F64, PolyType::Bool) => {
                self.emit_line(&format!("{r} = fcmp one double {val}, 0.0"));
                Ok(r)
            }
            (PolyType::F32, PolyType::Bool) => {
                self.emit_line(&format!("{r} = fcmp one float {val}, 0.0"));
                Ok(r)
            }
            (PolyType::OptionI64, PolyType::Bool) => {
                self.emit_line(&format!("{r} = extractvalue %axon.opt.i64 {val}, 0"));
                Ok(r)
            }
            (PolyType::OptionF64, PolyType::Bool) => {
                self.emit_line(&format!("{r} = extractvalue %axon.opt.f64 {val}, 0"));
                Ok(r)
            }
            (PolyType::ResultI64, PolyType::Bool) => {
                self.emit_line(&format!("{r} = extractvalue %axon.res.i64 {val}, 0"));
                Ok(r)
            }
            // Allow SliceU8 <-> StrSlice zero-cost view conversion
            (PolyType::SliceU8, PolyType::StrSlice) | (PolyType::StrSlice, PolyType::SliceU8) => {
                Ok(val)
            }
            // Extract raw data pointer from Slice/ArenaVec if passed to raw C pointer extern
            (f, t) if (f.is_slice() || f.is_arena_vec()) && t.is_ptr() => {
                let agg_ty = if f.is_slice() { "%axon.slice" } else { "%axon.vec" };
                self.emit_line(&format!("{r} = extractvalue {agg_ty} {val}, 0"));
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
                if target_ty == PolyType::Void {
                    let _ = self.emit_expr(init)?;
                    return Ok(());
                }
                let (val, val_ty) = self.emit_expr(init)?;
                let coerced = self.coerce(val, val_ty, target_ty)?;
                let ptr = self.var_ptrs[name].clone();
                let lty = self.llvm_ty(target_ty);
                self.emit_line(&format!("store {lty} {coerced}, ptr {ptr}"));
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
                let lty = self.llvm_ty(target_ty);
                self.emit_line(&format!("store {lty} {coerced}, ptr {ptr}"));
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
                        msg: format!("cannot index into non-indexable '{array}' of type {arr_ty:?}"),
                    }
                })?;
                let elem_ty = arr_ty.elem_type().unwrap();

                let arr_ptr_slot = self.var_ptrs[array].clone();
                let base_ptr = if arr_ty.is_slice() {
                    let s = self.fresh_reg();
                    let p = self.fresh_reg();
                    self.emit_line(&format!("{s} = load %axon.slice, ptr {arr_ptr_slot}"));
                    self.emit_line(&format!("{p} = extractvalue %axon.slice {s}, 0"));
                    p
                } else if arr_ty.is_arena_vec() {
                    let v = self.fresh_reg();
                    let p = self.fresh_reg();
                    self.emit_line(&format!("{v} = load %axon.vec, ptr {arr_ptr_slot}"));
                    self.emit_line(&format!("{p} = extractvalue %axon.vec {v}, 0"));
                    p
                } else {
                    let p = self.fresh_reg();
                    self.emit_line(&format!("{p} = load ptr, ptr {arr_ptr_slot}"));
                    p
                };

                let (idx_val, idx_ty) = self.emit_expr(index)?;
                let idx_i64 = self.coerce(idx_val, idx_ty, PolyType::I64)?;

                let (rhs_val, rhs_ty) = self.emit_expr(value)?;
                let rhs_coerced = self.coerce(rhs_val, rhs_ty, elem_ty)?;

                let gep = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds {pointee}, ptr {base_ptr}, i64 {idx_i64}"
                ));

                if arr_ty.is_byte_indexed() {
                    let trunc = self.fresh_reg();
                    self.emit_line(&format!("{trunc} = trunc i64 {rhs_coerced} to i8"));
                    self.emit_line(&format!("store i8 {trunc}, ptr {gep}"));
                } else {
                    self.emit_line(&format!("store {pointee} {rhs_coerced}, ptr {gep}"));
                }
            }
            Stmt::FieldAssign {
                target,
                field,
                value,
            } => {
                let target_ty = *self.var_types.get(target).ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("undeclared struct variable '{target}'"),
                    }
                })?;
                let (struct_id, struct_ptr) = match target_ty {
                    PolyType::Struct(id) => (id, self.var_ptrs[target].clone()),
                    PolyType::PtrStruct(id) => {
                        let slot = self.var_ptrs[target].clone();
                        let p = self.fresh_reg();
                        self.emit_line(&format!("{p} = load ptr, ptr {slot}"));
                        (id, p)
                    }
                    _ => {
                        return Err(PolyglotError::TypeError {
                            function: self.func.name.clone(),
                            msg: format!(
                                "cannot assign field '{field}' on non-struct '{target}' ({target_ty:?})"
                            ),
                        });
                    }
                };
                let (field_idx, struct_llvm, field_ty) =
                    self.resolve_struct_field(struct_id, field)?;
                let (rhs_v, rhs_t) = self.emit_expr(value)?;
                let coerced = self.coerce(rhs_v, rhs_t, field_ty)?;
                let gep = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds {struct_llvm}, ptr {struct_ptr}, i32 0, i32 {field_idx}"
                ));
                let flty = self.llvm_ty(field_ty);
                self.emit_line(&format!("store {flty} {coerced}, ptr {gep}"));
            }
            Stmt::VecPush { vec, arena, value } => {
                *self.needs_arena_helper = true;
                self.used_intrinsics.insert(
                    "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)",
                );
                let vec_ty = *self.var_types.get(vec).ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("undeclared ArenaVec '{vec}'"),
                    }
                })?;
                if !vec_ty.is_arena_vec() {
                    return Err(PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("VecPush target '{vec}' is not an ArenaVec ({vec_ty:?})"),
                    });
                }
                let pointee = vec_ty.llvm_pointee_type().unwrap();
                let elem_ty = vec_ty.elem_type().unwrap();
                let elem_bytes = vec_ty.elem_byte_size().unwrap();
                let vec_slot = self.var_ptrs[vec].clone();
                let arena_slot = self.var_ptrs.get(arena).cloned().ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("undeclared arena '{arena}' in VecPush"),
                    }
                })?;

                let (val_v, val_t) = self.emit_expr(value)?;
                let val_coerced = self.coerce(val_v, val_t, elem_ty)?;

                let cur_vec = self.fresh_reg();
                let cur_ptr = self.fresh_reg();
                let cur_len = self.fresh_reg();
                let cur_cap = self.fresh_reg();
                self.emit_line(&format!("{cur_vec} = load %axon.vec, ptr {vec_slot}"));
                self.emit_line(&format!("{cur_ptr} = extractvalue %axon.vec {cur_vec}, 0"));
                self.emit_line(&format!("{cur_len} = extractvalue %axon.vec {cur_vec}, 1"));
                self.emit_line(&format!("{cur_cap} = extractvalue %axon.vec {cur_vec}, 2"));

                let need_grow = self.fresh_reg();
                self.emit_line(&format!("{need_grow} = icmp sge i64 {cur_len}, {cur_cap}"));
                let grow_lbl = self.fresh_lbl("vec.grow");
                let store_lbl = self.fresh_lbl("vec.store");
                let entry_lbl = self.cur_label.clone();
                self.emit_line(&format!(
                    "br i1 {need_grow}, label %{grow_lbl}, label %{store_lbl}"
                ));
                self.terminated = true;

                // Grow path: double cap (min 8), allocate from arena, memcpy existing items
                self.start_block(&grow_lbl);
                let is_zero_cap = self.fresh_reg();
                let doubled = self.fresh_reg();
                let new_cap = self.fresh_reg();
                let alloc_bytes = self.fresh_reg();
                let arena_ptr = self.fresh_reg();
                let new_ptr = self.fresh_reg();
                let old_bytes = self.fresh_reg();
                self.emit_line(&format!("{is_zero_cap} = icmp sle i64 {cur_cap}, 0"));
                self.emit_line(&format!("{doubled} = shl i64 {cur_cap}, 1"));
                self.emit_line(&format!(
                    "{new_cap} = select i1 {is_zero_cap}, i64 8, i64 {doubled}"
                ));
                self.emit_line(&format!("{alloc_bytes} = mul i64 {new_cap}, {elem_bytes}"));
                self.emit_line(&format!("{arena_ptr} = load ptr, ptr {arena_slot}"));
                self.emit_line(&format!(
                    "{new_ptr} = call ptr @__axon_arena_alloc(ptr {arena_ptr}, i64 {alloc_bytes})"
                ));
                self.emit_line(&format!("{old_bytes} = mul i64 {cur_len}, {elem_bytes}"));
                let has_old = self.fresh_reg();
                let non_null = self.fresh_reg();
                let do_copy = self.fresh_reg();
                let copy_lbl = self.fresh_lbl("vec.copy");
                let grow_done_lbl = self.fresh_lbl("vec.grow.done");
                self.emit_line(&format!("{has_old} = icmp sgt i64 {old_bytes}, 0"));
                self.emit_line(&format!("{non_null} = icmp ne ptr {new_ptr}, null"));
                self.emit_line(&format!("{do_copy} = and i1 {has_old}, {non_null}"));
                self.emit_line(&format!(
                    "br i1 {do_copy}, label %{copy_lbl}, label %{grow_done_lbl}"
                ));
                self.terminated = true;

                self.start_block(&copy_lbl);
                self.emit_line(&format!(
                    "call void @llvm.memcpy.p0.p0.i64(ptr {new_ptr}, ptr {cur_ptr}, i64 {old_bytes}, i1 false)"
                ));
                self.emit_line(&format!("br label %{grow_done_lbl}"));
                self.terminated = true;

                self.start_block(&grow_done_lbl);
                self.emit_line(&format!("br label %{store_lbl}"));
                self.terminated = true;

                // Store path
                self.start_block(&store_lbl);
                let eff_ptr = self.fresh_reg();
                let eff_cap = self.fresh_reg();
                self.emit_line(&format!(
                    "{eff_ptr} = phi ptr [ {cur_ptr}, %{entry_lbl} ], [ {new_ptr}, %{grow_done_lbl} ]"
                ));
                self.emit_line(&format!(
                    "{eff_cap} = phi i64 [ {cur_cap}, %{entry_lbl} ], [ {new_cap}, %{grow_done_lbl} ]"
                ));
                let ptr_ok = self.fresh_reg();
                let write_lbl = self.fresh_lbl("vec.write");
                let end_lbl = self.fresh_lbl("vec.end");
                self.emit_line(&format!("{ptr_ok} = icmp ne ptr {eff_ptr}, null"));
                self.emit_line(&format!(
                    "br i1 {ptr_ok}, label %{write_lbl}, label %{end_lbl}"
                ));
                self.terminated = true;

                self.start_block(&write_lbl);
                let gep = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds {pointee}, ptr {eff_ptr}, i64 {cur_len}"
                ));
                if vec_ty.is_byte_indexed() {
                    let b = self.fresh_reg();
                    self.emit_line(&format!("{b} = trunc i64 {val_coerced} to i8"));
                    self.emit_line(&format!("store i8 {b}, ptr {gep}"));
                } else {
                    self.emit_line(&format!("store {pointee} {val_coerced}, ptr {gep}"));
                }
                let next_len = self.fresh_reg();
                let v0 = self.fresh_reg();
                let v1 = self.fresh_reg();
                let v2 = self.fresh_reg();
                self.emit_line(&format!("{next_len} = add i64 {cur_len}, 1"));
                self.emit_line(&format!("{v0} = insertvalue %axon.vec undef, ptr {eff_ptr}, 0"));
                self.emit_line(&format!("{v1} = insertvalue %axon.vec {v0}, i64 {next_len}, 1"));
                self.emit_line(&format!("{v2} = insertvalue %axon.vec {v1}, i64 {eff_cap}, 2"));
                self.emit_line(&format!("store %axon.vec {v2}, ptr {vec_slot}"));
                self.emit_line(&format!("br label %{end_lbl}"));
                self.terminated = true;

                self.start_block(&end_lbl);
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
                        let lty = self.llvm_ty(ret_ty);
                        self.emit_line(&format!("ret {lty} {coerced}"));
                    }
                    (None, ret_ty) => {
                        let lty = self.llvm_ty(ret_ty);
                        let zero = zero_literal_for_type(ret_ty);
                        self.emit_line(&format!("ret {lty} {zero}"));
                    }
                }
                self.terminated = true;
            }
            Stmt::ExprStmt { expr } => {
                let _ = self.emit_expr(expr)?;
            }
            Stmt::DeoptGuard { cond, reason_id } => {
                let (cv, ct) = self.emit_expr(cond)?;
                let cb = self.coerce(cv, ct, PolyType::Bool)?;
                let ok_lbl = self.fresh_lbl("deopt.ok");
                let fail_lbl = self.fresh_lbl("deopt.bail");
                self.emit_line(&format!(
                    "br i1 {cb}, label %{ok_lbl}, label %{fail_lbl}"
                ));
                self.terminated = true;

                self.start_block(&fail_lbl);
                match self.func.ret_type {
                    PolyType::DeoptI64 => {
                        let r_code = (*reason_id).max(1) as i64;
                        let d0 = self.fresh_reg();
                        let d1 = self.fresh_reg();
                        self.emit_line(&format!(
                            "{d0} = insertvalue %axon.deopt.i64 undef, i64 {r_code}, 0"
                        ));
                        self.emit_line(&format!(
                            "{d1} = insertvalue %axon.deopt.i64 {d0}, i64 0, 1"
                        ));
                        self.emit_line(&format!("ret %axon.deopt.i64 {d1}"));
                    }
                    PolyType::DeoptF64 => {
                        let r_code = (*reason_id).max(1) as i64;
                        let d0 = self.fresh_reg();
                        let d1 = self.fresh_reg();
                        self.emit_line(&format!(
                            "{d0} = insertvalue %axon.deopt.f64 undef, i64 {r_code}, 0"
                        ));
                        self.emit_line(&format!(
                            "{d1} = insertvalue %axon.deopt.f64 {d0}, double 0.0, 1"
                        ));
                        self.emit_line(&format!("ret %axon.deopt.f64 {d1}"));
                    }
                    other => {
                        return Err(PolyglotError::TypeError {
                            function: self.func.name.clone(),
                            msg: format!(
                                "DeoptGuard requires function return type DeoptI64 or DeoptF64, got {other:?}"
                            ),
                        });
                    }
                }
                self.terminated = true;

                self.start_block(&ok_lbl);
            }
            Stmt::MatchEnum {
                scrutinee,
                arms,
                default_body,
            } => {
                let (sv, st) = self.emit_expr(scrutinee)?;
                let (tag_i32, raw_payload_i64) = match st {
                    PolyType::Enum(_) => {
                        let tag = self.fresh_reg();
                        let pay = self.fresh_reg();
                        self.emit_line(&format!("{tag} = extractvalue %axon.enum {sv}, 0"));
                        self.emit_line(&format!("{pay} = extractvalue %axon.enum {sv}, 1"));
                        (tag, Some(pay))
                    }
                    PolyType::I32 | PolyType::U32 => (sv, None),
                    PolyType::I64 => {
                        let tag = self.fresh_reg();
                        self.emit_line(&format!("{tag} = trunc i64 {sv} to i32"));
                        (tag, None)
                    }
                    other => {
                        return Err(PolyglotError::TypeError {
                            function: self.func.name.clone(),
                            msg: format!("MatchEnum scrutinee must be Enum or integer, got {other:?}"),
                        });
                    }
                };

                let def_lbl = self.fresh_lbl("match.default");
                let end_lbl = self.fresh_lbl("match.end");
                let mut arm_lbls = Vec::with_capacity(arms.len());
                for idx in 0..arms.len() {
                    arm_lbls.push(self.fresh_lbl(&format!("match.arm{idx}")));
                }

                let mut switch_cases = String::new();
                for (arm, lbl) in arms.iter().zip(arm_lbls.iter()) {
                    switch_cases.push_str(&format!("\n    i32 {}, label %{lbl}", arm.tag));
                }
                self.emit_line(&format!(
                    "switch i32 {tag_i32}, label %{def_lbl} [{switch_cases}\n  ]"
                ));
                self.terminated = true;

                let mut any_falls_through = false;
                for (arm, lbl) in arms.iter().zip(arm_lbls.iter()) {
                    self.start_block(lbl);
                    if let (Some((bname, bty)), Some(ref pay_reg)) = (&arm.binding, &raw_payload_i64)
                    {
                        let decoded = self.decode_enum_payload(pay_reg, *bty)?;
                        let bptr = self.var_ptrs[bname].clone();
                        let blty = self.llvm_ty(*bty);
                        self.emit_line(&format!("store {blty} {decoded}, ptr {bptr}"));
                    }
                    for s in &arm.body {
                        if self.terminated {
                            break;
                        }
                        self.emit_stmt(s)?;
                    }
                    if !self.terminated {
                        self.emit_line(&format!("br label %{end_lbl}"));
                        self.terminated = true;
                        any_falls_through = true;
                    }
                }

                self.start_block(&def_lbl);
                for s in default_body {
                    if self.terminated {
                        break;
                    }
                    self.emit_stmt(s)?;
                }
                if !self.terminated {
                    self.emit_line(&format!("br label %{end_lbl}"));
                    self.terminated = true;
                    any_falls_through = true;
                }

                if any_falls_through {
                    self.start_block(&end_lbl);
                }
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
            Expr::StrLit { .. } => Ok(("0".to_string(), PolyType::I64)),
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
                let lty = self.llvm_ty(ty);
                self.emit_line(&format!("{r} = load {lty}, ptr {ptr}"));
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
                        } else if ty == PolyType::F32 {
                            self.emit_line(&format!("{r} = fneg {}float {v}", self.fmf()));
                            Ok((r, PolyType::F32))
                        } else if ty == PolyType::I32 {
                            self.emit_line(&format!("{r} = sub i32 0, {v}"));
                            Ok((r, PolyType::I32))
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
                let (base_val, base_ty) = self.emit_expr(base)?;
                let pointee = base_ty.llvm_pointee_type().ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("cannot index into non-indexable type {base_ty:?}"),
                    }
                })?;
                let elem_ty = base_ty.elem_type().unwrap();

                let base_ptr = if base_ty.is_slice() {
                    let p = self.fresh_reg();
                    self.emit_line(&format!("{p} = extractvalue %axon.slice {base_val}, 0"));
                    p
                } else if base_ty.is_arena_vec() {
                    let p = self.fresh_reg();
                    self.emit_line(&format!("{p} = extractvalue %axon.vec {base_val}, 0"));
                    p
                } else {
                    base_val
                };

                let (idx_v, idx_ty) = self.emit_expr(index)?;
                let idx_i64 = self.coerce(idx_v, idx_ty, PolyType::I64)?;

                let gep = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds {pointee}, ptr {base_ptr}, i64 {idx_i64}"
                ));

                if base_ty.is_byte_indexed() {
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
            Expr::Len { expr } => {
                let (val, ty) = self.emit_expr(expr)?;
                let r = self.fresh_reg();
                if ty.is_slice() {
                    self.emit_line(&format!("{r} = extractvalue %axon.slice {val}, 1"));
                    Ok((r, PolyType::I64))
                } else if ty.is_arena_vec() {
                    self.emit_line(&format!("{r} = extractvalue %axon.vec {val}, 1"));
                    Ok((r, PolyType::I64))
                } else {
                    Err(PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("len() requires Slice/StrSlice/ArenaVec, got {ty:?}"),
                    })
                }
            }
            Expr::Field { base, field } => {
                // Allow `.len` / `.length` on slices & arena vecs seamlessly
                let base_ty_inferred = self.infer_expr_type(base);
                if (field == "len" || field == "length")
                    && (base_ty_inferred.is_slice() || base_ty_inferred.is_arena_vec())
                {
                    return self.emit_expr(&Expr::Len { expr: base.clone() });
                }
                let (bval, bty) = self.emit_expr(base)?;
                match bty {
                    PolyType::Struct(id) => {
                        let (field_idx, struct_llvm, field_ty) =
                            self.resolve_struct_field(id, field)?;
                        let r = self.fresh_reg();
                        self.emit_line(&format!(
                            "{r} = extractvalue {struct_llvm} {bval}, {field_idx}"
                        ));
                        Ok((r, field_ty))
                    }
                    PolyType::PtrStruct(id) => {
                        let (field_idx, struct_llvm, field_ty) =
                            self.resolve_struct_field(id, field)?;
                        let gep = self.fresh_reg();
                        let r = self.fresh_reg();
                        let flty = self.llvm_ty(field_ty);
                        self.emit_line(&format!(
                            "{gep} = getelementptr inbounds {struct_llvm}, ptr {bval}, i32 0, i32 {field_idx}"
                        ));
                        self.emit_line(&format!("{r} = load {flty}, ptr {gep}"));
                        Ok((r, field_ty))
                    }
                    other => Err(PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("cannot access field '.{field}' on non-struct type {other:?}"),
                    }),
                }
            }
            Expr::SliceMake {
                ptr,
                len,
                slice_ty,
            } => {
                let (pv, pt) = self.emit_expr(ptr)?;
                let raw_ptr = if pt.is_slice() {
                    let r = self.fresh_reg();
                    self.emit_line(&format!("{r} = extractvalue %axon.slice {pv}, 0"));
                    r
                } else if pt.is_arena_vec() {
                    let r = self.fresh_reg();
                    self.emit_line(&format!("{r} = extractvalue %axon.vec {pv}, 0"));
                    r
                } else {
                    pv
                };
                let (lv, lt) = self.emit_expr(len)?;
                let li = self.coerce(lv, lt, PolyType::I64)?;
                let s0 = self.fresh_reg();
                let s1 = self.fresh_reg();
                self.emit_line(&format!("{s0} = insertvalue %axon.slice undef, ptr {raw_ptr}, 0"));
                self.emit_line(&format!("{s1} = insertvalue %axon.slice {s0}, i64 {li}, 1"));
                Ok((s1, *slice_ty))
            }
            Expr::SliceSub { base, start, end } => {
                let (bv, bt) = self.emit_expr(base)?;
                let pointee = bt.llvm_pointee_type().ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("cannot sub-slice non-slice type {bt:?}"),
                    }
                })?;
                let base_ptr = if bt.is_slice() {
                    let r = self.fresh_reg();
                    self.emit_line(&format!("{r} = extractvalue %axon.slice {bv}, 0"));
                    r
                } else if bt.is_arena_vec() {
                    let r = self.fresh_reg();
                    self.emit_line(&format!("{r} = extractvalue %axon.vec {bv}, 0"));
                    r
                } else {
                    bv
                };
                let (sv, st) = self.emit_expr(start)?;
                let si = self.coerce(sv, st, PolyType::I64)?;
                let (ev, et) = self.emit_expr(end)?;
                let ei = self.coerce(ev, et, PolyType::I64)?;
                let new_ptr = self.fresh_reg();
                let raw_len = self.fresh_reg();
                let non_neg = self.fresh_reg();
                let clamped_len = self.fresh_reg();
                let s0 = self.fresh_reg();
                let s1 = self.fresh_reg();
                self.emit_line(&format!(
                    "{new_ptr} = getelementptr inbounds {pointee}, ptr {base_ptr}, i64 {si}"
                ));
                self.emit_line(&format!("{raw_len} = sub i64 {ei}, {si}"));
                self.emit_line(&format!("{non_neg} = icmp sgt i64 {raw_len}, 0"));
                self.emit_line(&format!(
                    "{clamped_len} = select i1 {non_neg}, i64 {raw_len}, i64 0"
                ));
                self.emit_line(&format!("{s0} = insertvalue %axon.slice undef, ptr {new_ptr}, 0"));
                self.emit_line(&format!(
                    "{s1} = insertvalue %axon.slice {s0}, i64 {clamped_len}, 1"
                ));
                let out_ty = match bt {
                    PolyType::ArenaVecI64 => PolyType::SliceI64,
                    PolyType::ArenaVecF64 => PolyType::SliceF64,
                    PolyType::ArenaVecF32 => PolyType::SliceF32,
                    PolyType::ArenaVecU8 => PolyType::SliceU8,
                    other => other,
                };
                Ok((s1, out_ty))
            }
            Expr::OptionSome { value, opt_ty } => {
                let (vv, vt) = self.emit_expr(value)?;
                match opt_ty {
                    PolyType::OptionF64 => {
                        let vf = self.coerce(vv, vt, PolyType::F64)?;
                        let o0 = self.fresh_reg();
                        let o1 = self.fresh_reg();
                        self.emit_line(&format!("{o0} = insertvalue %axon.opt.f64 undef, i1 true, 0"));
                        self.emit_line(&format!(
                            "{o1} = insertvalue %axon.opt.f64 {o0}, double {vf}, 1"
                        ));
                        Ok((o1, PolyType::OptionF64))
                    }
                    _ => {
                        let vi = self.coerce(vv, vt, PolyType::I64)?;
                        let o0 = self.fresh_reg();
                        let o1 = self.fresh_reg();
                        self.emit_line(&format!("{o0} = insertvalue %axon.opt.i64 undef, i1 true, 0"));
                        self.emit_line(&format!(
                            "{o1} = insertvalue %axon.opt.i64 {o0}, i64 {vi}, 1"
                        ));
                        Ok((o1, PolyType::OptionI64))
                    }
                }
            }
            Expr::OptionNone { opt_ty } => {
                let lty = self.llvm_ty(*opt_ty);
                let o0 = self.fresh_reg();
                self.emit_line(&format!("{o0} = insertvalue {lty} zeroinitializer, i1 false, 0"));
                Ok((o0, *opt_ty))
            }
            Expr::ResultOk { value } => {
                let (vv, vt) = self.emit_expr(value)?;
                let vi = self.coerce(vv, vt, PolyType::I64)?;
                let r0 = self.fresh_reg();
                let r1 = self.fresh_reg();
                let r2 = self.fresh_reg();
                self.emit_line(&format!("{r0} = insertvalue %axon.res.i64 undef, i1 true, 0"));
                self.emit_line(&format!("{r1} = insertvalue %axon.res.i64 {r0}, i64 {vi}, 1"));
                self.emit_line(&format!("{r2} = insertvalue %axon.res.i64 {r1}, i64 0, 2"));
                Ok((r2, PolyType::ResultI64))
            }
            Expr::ResultErr { code } => {
                let (cv, ct) = self.emit_expr(code)?;
                let ci = self.coerce(cv, ct, PolyType::I64)?;
                let r0 = self.fresh_reg();
                let r1 = self.fresh_reg();
                let r2 = self.fresh_reg();
                self.emit_line(&format!("{r0} = insertvalue %axon.res.i64 undef, i1 false, 0"));
                self.emit_line(&format!("{r1} = insertvalue %axon.res.i64 {r0}, i64 0, 1"));
                self.emit_line(&format!("{r2} = insertvalue %axon.res.i64 {r1}, i64 {ci}, 2"));
                Ok((r2, PolyType::ResultI64))
            }
            Expr::IsSome { expr } => {
                let (v, ty) = self.emit_expr(expr)?;
                let r = self.fresh_reg();
                let agg = match ty {
                    PolyType::OptionI64 => "%axon.opt.i64",
                    PolyType::OptionF64 => "%axon.opt.f64",
                    PolyType::ResultI64 => "%axon.res.i64",
                    other => {
                        return Err(PolyglotError::TypeError {
                            function: self.func.name.clone(),
                            msg: format!("is_some/is_ok requires Option/Result, got {other:?}"),
                        });
                    }
                };
                self.emit_line(&format!("{r} = extractvalue {agg} {v}, 0"));
                Ok((r, PolyType::Bool))
            }
            Expr::UnwrapOr { expr, default } => {
                let (v, ty) = self.emit_expr(expr)?;
                let (dv, dt) = self.emit_expr(default)?;
                let tag = self.fresh_reg();
                let payload = self.fresh_reg();
                let r = self.fresh_reg();
                match ty {
                    PolyType::OptionF64 => {
                        let df = self.coerce(dv, dt, PolyType::F64)?;
                        self.emit_line(&format!("{tag} = extractvalue %axon.opt.f64 {v}, 0"));
                        self.emit_line(&format!("{payload} = extractvalue %axon.opt.f64 {v}, 1"));
                        self.emit_line(&format!(
                            "{r} = select i1 {tag}, double {payload}, double {df}"
                        ));
                        Ok((r, PolyType::F64))
                    }
                    PolyType::OptionI64 => {
                        let di = self.coerce(dv, dt, PolyType::I64)?;
                        self.emit_line(&format!("{tag} = extractvalue %axon.opt.i64 {v}, 0"));
                        self.emit_line(&format!("{payload} = extractvalue %axon.opt.i64 {v}, 1"));
                        self.emit_line(&format!("{r} = select i1 {tag}, i64 {payload}, i64 {di}"));
                        Ok((r, PolyType::I64))
                    }
                    PolyType::ResultI64 => {
                        let di = self.coerce(dv, dt, PolyType::I64)?;
                        self.emit_line(&format!("{tag} = extractvalue %axon.res.i64 {v}, 0"));
                        self.emit_line(&format!("{payload} = extractvalue %axon.res.i64 {v}, 1"));
                        self.emit_line(&format!("{r} = select i1 {tag}, i64 {payload}, i64 {di}"));
                        Ok((r, PolyType::I64))
                    }
                    other => Err(PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("unwrap_or requires Option/Result, got {other:?}"),
                    }),
                }
            }
            Expr::ArenaVecNew {
                arena,
                initial_cap,
                vec_ty,
            } => {
                *self.needs_arena_helper = true;
                let elem_bytes = vec_ty.elem_byte_size().ok_or_else(|| {
                    PolyglotError::TypeError {
                        function: self.func.name.clone(),
                        msg: format!("ArenaVecNew requires ArenaVec type, got {vec_ty:?}"),
                    }
                })?;
                let (av, _) = self.emit_expr(arena)?;
                let (cv, ct) = self.emit_expr(initial_cap)?;
                let cap_i64 = self.coerce(cv, ct, PolyType::I64)?;
                let alloc_bytes = self.fresh_reg();
                let raw_ptr = self.fresh_reg();
                let v0 = self.fresh_reg();
                let v1 = self.fresh_reg();
                let v2 = self.fresh_reg();
                self.emit_line(&format!("{alloc_bytes} = mul i64 {cap_i64}, {elem_bytes}"));
                self.emit_line(&format!(
                    "{raw_ptr} = call ptr @__axon_arena_alloc(ptr {av}, i64 {alloc_bytes})"
                ));
                self.emit_line(&format!("{v0} = insertvalue %axon.vec undef, ptr {raw_ptr}, 0"));
                self.emit_line(&format!("{v1} = insertvalue %axon.vec {v0}, i64 0, 1"));
                self.emit_line(&format!("{v2} = insertvalue %axon.vec {v1}, i64 {cap_i64}, 2"));
                Ok((v2, *vec_ty))
            }
            Expr::DeoptOk { value, deopt_ty } => {
                let (vv, vt) = self.emit_expr(value)?;
                match deopt_ty {
                    PolyType::DeoptF64 => {
                        let vf = self.coerce(vv, vt, PolyType::F64)?;
                        let d0 = self.fresh_reg();
                        let d1 = self.fresh_reg();
                        self.emit_line(&format!(
                            "{d0} = insertvalue %axon.deopt.f64 undef, i64 0, 0"
                        ));
                        self.emit_line(&format!(
                            "{d1} = insertvalue %axon.deopt.f64 {d0}, double {vf}, 1"
                        ));
                        Ok((d1, PolyType::DeoptF64))
                    }
                    _ => {
                        let vi = self.coerce(vv, vt, PolyType::I64)?;
                        let d0 = self.fresh_reg();
                        let d1 = self.fresh_reg();
                        self.emit_line(&format!(
                            "{d0} = insertvalue %axon.deopt.i64 undef, i64 0, 0"
                        ));
                        self.emit_line(&format!(
                            "{d1} = insertvalue %axon.deopt.i64 {d0}, i64 {vi}, 1"
                        ));
                        Ok((d1, PolyType::DeoptI64))
                    }
                }
            }
            Expr::HostCallback {
                fn_ptr,
                args,
                ret_ty,
            } => {
                let (fp, _) = self.emit_expr(fn_ptr)?;
                let mut llvm_args = Vec::with_capacity(args.len());
                for a in args {
                    let (av, at) = self.emit_expr(a)?;
                    let alty = self.llvm_ty(at);
                    llvm_args.push(format!("{alty} {av}"));
                }
                if *ret_ty == PolyType::Void {
                    self.emit_line(&format!("call void {fp}({})", llvm_args.join(", ")));
                    Ok(("0".to_string(), PolyType::Void))
                } else {
                    let r = self.fresh_reg();
                    let rlty = self.llvm_ty(*ret_ty);
                    self.emit_line(&format!("{r} = call {rlty} {fp}({})", llvm_args.join(", ")));
                    Ok((r, *ret_ty))
                }
            }
            Expr::EnumMake {
                enum_id,
                variant_tag,
                payload,
            } => {
                let payload_i64 = if let Some(p_expr) = payload {
                    let (pv, pt) = self.emit_expr(p_expr)?;
                    self.encode_enum_payload(pv, pt)?
                } else {
                    "0".to_string()
                };
                let e0 = self.fresh_reg();
                let e1 = self.fresh_reg();
                self.emit_line(&format!(
                    "{e0} = insertvalue %axon.enum undef, i32 {variant_tag}, 0"
                ));
                self.emit_line(&format!(
                    "{e1} = insertvalue %axon.enum {e0}, i64 {payload_i64}, 1"
                ));
                Ok((e1, PolyType::Enum(*enum_id)))
            }
            Expr::EnumTag { expr } => {
                let (v, _) = self.emit_expr(expr)?;
                let r = self.fresh_reg();
                self.emit_line(&format!("{r} = extractvalue %axon.enum {v}, 0"));
                Ok((r, PolyType::I32))
            }
            Expr::EnumPayload { expr, payload_ty } => {
                let (v, _) = self.emit_expr(expr)?;
                let raw = self.fresh_reg();
                self.emit_line(&format!("{raw} = extractvalue %axon.enum {v}, 1"));
                let decoded = self.decode_enum_payload(&raw, *payload_ty)?;
                Ok((decoded, *payload_ty))
            }
            Expr::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                // Lazy short-circuiting ternary (`a if cond else b` / `cond ? a : b`):
                // emit conditional branch + phi so recursive calls, div-by-zero, or
                // guarded indexing in the untaken arm are NEVER speculatively evaluated.
                // LLVM SimplifyCFG still folds pure/cheap arms back into branchless `select`.
                let (cv, ct) = self.emit_expr(cond)?;
                let cb = self.coerce(cv, ct, PolyType::Bool)?;
                let then_lbl = self.fresh_lbl("sel.then");
                let else_lbl = self.fresh_lbl("sel.else");
                let merge_lbl = self.fresh_lbl("sel.end");

                let tt_inferred = self.infer_expr_type(then_expr);
                let et_inferred = self.infer_expr_type(else_expr);
                let res_ty = if tt_inferred == PolyType::F64 || et_inferred == PolyType::F64 {
                    PolyType::F64
                } else if tt_inferred == PolyType::F32 || et_inferred == PolyType::F32 {
                    PolyType::F32
                } else {
                    tt_inferred
                };

                self.emit_line(&format!(
                    "br i1 {cb}, label %{then_lbl}, label %{else_lbl}"
                ));
                self.terminated = true;

                self.start_block(&then_lbl);
                let (tv, tt) = self.emit_expr(then_expr)?;
                let tv2 = self.coerce(tv, tt, res_ty)?;
                let then_end = self.cur_label.clone();
                self.emit_line(&format!("br label %{merge_lbl}"));
                self.terminated = true;

                self.start_block(&else_lbl);
                let (ev, et) = self.emit_expr(else_expr)?;
                let ev2 = self.coerce(ev, et, res_ty)?;
                let else_end = self.cur_label.clone();
                self.emit_line(&format!("br label %{merge_lbl}"));
                self.terminated = true;

                self.start_block(&merge_lbl);
                let phi = self.fresh_reg();
                self.emit_line(&format!(
                    "{phi} = phi {} [ {tv2}, %{then_end} ], [ {ev2}, %{else_end} ]",
                    res_ty.llvm_type()
                ));
                Ok((phi, res_ty))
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
            } else if lt == PolyType::F32 || rt == PolyType::F32 {
                let l = self.coerce(lv, lt, PolyType::F32)?;
                let r = self.coerce(rv, rt, PolyType::F32)?;
                let pred = match op {
                    BinOp::Eq => "oeq",
                    BinOp::Ne => "une",
                    BinOp::Lt => "olt",
                    BinOp::Le => "ole",
                    BinOp::Gt => "ogt",
                    BinOp::Ge => "oge",
                    _ => unreachable!(),
                };
                self.emit_line(&format!("{res} = fcmp {}{pred} float {l}, {r}", self.fmf()));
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
            } else if lt == PolyType::U32 && rt == PolyType::U32 {
                let pred = match op {
                    BinOp::Eq => "eq",
                    BinOp::Ne => "ne",
                    BinOp::Lt => "ult",
                    BinOp::Le => "ule",
                    BinOp::Gt => "ugt",
                    BinOp::Ge => "uge",
                    _ => unreachable!(),
                };
                self.emit_line(&format!("{res} = icmp {pred} i32 {lv}, {rv}"));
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
        let use_f64 = lt == PolyType::F64
            || rt == PolyType::F64
            || (op == BinOp::Div
                && self.func.source_lang == SourceLang::Python
                && lt != PolyType::F32
                && rt != PolyType::F32);
        let use_f32 = !use_f64 && (lt == PolyType::F32 || rt == PolyType::F32);
        let use_i32 = !use_f64 && !use_f32 && lt == PolyType::I32 && rt == PolyType::I32;
        let use_u32 = !use_f64 && !use_f32 && lt == PolyType::U32 && rt == PolyType::U32;

        let res = self.fresh_reg();
        if use_f64 {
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
        } else if use_f32 {
            let l = self.coerce(lv, lt, PolyType::F32)?;
            let r = self.coerce(rv, rt, PolyType::F32)?;
            let fmf = self.fmf();
            let inst = match op {
                BinOp::Add => "fadd",
                BinOp::Sub => "fsub",
                BinOp::Mul => "fmul",
                BinOp::Div => "fdiv",
                BinOp::Mod => "frem",
                _ => unreachable!(),
            };
            self.emit_line(&format!("{res} = {inst} {fmf}float {l}, {r}"));
            Ok((res, PolyType::F32))
        } else if use_i32 || use_u32 {
            let inst = match op {
                BinOp::Add => "add",
                BinOp::Sub => "sub",
                BinOp::Mul => "mul",
                BinOp::Div => if use_u32 { "udiv" } else { "sdiv" },
                BinOp::Mod => if use_u32 { "urem" } else { "srem" },
                _ => unreachable!(),
            };
            self.emit_line(&format!("{res} = {inst} i32 {lv}, {rv}"));
            Ok((res, if use_u32 { PolyType::U32 } else { PolyType::I32 }))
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
            "thread_id_x" | "thread_id_y" | "thread_id_z" | "block_id_x" | "block_id_y"
            | "block_id_z" | "block_dim_x" | "block_dim_y" | "block_dim_z" | "grid_dim_x"
            | "grid_dim_y" | "grid_dim_z"
                if args.is_empty() =>
            {
                let (decl, name) = match callee {
                    "thread_id_x" => ("declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()", "@llvm.nvvm.read.ptx.sreg.tid.x"),
                    "thread_id_y" => ("declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()", "@llvm.nvvm.read.ptx.sreg.tid.y"),
                    "thread_id_z" => ("declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()", "@llvm.nvvm.read.ptx.sreg.tid.z"),
                    "block_id_x" => ("declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()", "@llvm.nvvm.read.ptx.sreg.ctaid.x"),
                    "block_id_y" => ("declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()", "@llvm.nvvm.read.ptx.sreg.ctaid.y"),
                    "block_id_z" => ("declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()", "@llvm.nvvm.read.ptx.sreg.ctaid.z"),
                    "block_dim_x" => ("declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()", "@llvm.nvvm.read.ptx.sreg.ntid.x"),
                    "block_dim_y" => ("declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()", "@llvm.nvvm.read.ptx.sreg.ntid.y"),
                    "block_dim_z" => ("declare i32 @llvm.nvvm.read.ptx.sreg.ntid.z()", "@llvm.nvvm.read.ptx.sreg.ntid.z"),
                    "grid_dim_x" => ("declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()", "@llvm.nvvm.read.ptx.sreg.nctaid.x"),
                    "grid_dim_y" => ("declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.y()", "@llvm.nvvm.read.ptx.sreg.nctaid.y"),
                    "grid_dim_z" => ("declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.z()", "@llvm.nvvm.read.ptx.sreg.nctaid.z"),
                    _ => unreachable!(),
                };
                self.used_intrinsics.insert(decl);
                let raw32 = self.fresh_reg();
                let r = self.fresh_reg();
                self.emit_line(&format!("{raw32} = call i32 {name}()"));
                self.emit_line(&format!("{r} = zext i32 {raw32} to i64"));
                return Ok((r, PolyType::I64));
            }
            "global_id_x" | "global_id_y" | "global_id_z" if args.is_empty() => {
                let (d_tid, n_tid, d_bid, n_bid, d_bdim, n_bdim) = match callee {
                    "global_id_x" => (
                        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()", "@llvm.nvvm.read.ptx.sreg.tid.x",
                        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()", "@llvm.nvvm.read.ptx.sreg.ctaid.x",
                        "declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()", "@llvm.nvvm.read.ptx.sreg.ntid.x",
                    ),
                    "global_id_y" => (
                        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()", "@llvm.nvvm.read.ptx.sreg.tid.y",
                        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()", "@llvm.nvvm.read.ptx.sreg.ctaid.y",
                        "declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()", "@llvm.nvvm.read.ptx.sreg.ntid.y",
                    ),
                    "global_id_z" => (
                        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()", "@llvm.nvvm.read.ptx.sreg.tid.z",
                        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()", "@llvm.nvvm.read.ptx.sreg.ctaid.z",
                        "declare i32 @llvm.nvvm.read.ptx.sreg.ntid.z()", "@llvm.nvvm.read.ptx.sreg.ntid.z",
                    ),
                    _ => unreachable!(),
                };
                self.used_intrinsics.insert(d_tid);
                self.used_intrinsics.insert(d_bid);
                self.used_intrinsics.insert(d_bdim);
                let tid = self.fresh_reg();
                let bid = self.fresh_reg();
                let bdim = self.fresh_reg();
                let prod = self.fresh_reg();
                let gid32 = self.fresh_reg();
                let gid64 = self.fresh_reg();
                self.emit_line(&format!("{tid} = call i32 {n_tid}()"));
                self.emit_line(&format!("{bid} = call i32 {n_bid}()"));
                self.emit_line(&format!("{bdim} = call i32 {n_bdim}()"));
                self.emit_line(&format!("{prod} = mul i32 {bid}, {bdim}"));
                self.emit_line(&format!("{gid32} = add i32 {prod}, {tid}"));
                self.emit_line(&format!("{gid64} = zext i32 {gid32} to i64"));
                return Ok((gid64, PolyType::I64));
            }
            "sync_threads" | "syncthreads" if args.is_empty() => {
                self.used_intrinsics.insert("declare void @llvm.nvvm.barrier0()");
                self.emit_line("call void @llvm.nvvm.barrier0()");
                return Ok(("0".to_string(), PolyType::Void));
            }
            "shared_f32_load" if args.len() == 1 => {
                let (iv, it) = self.emit_expr(&args[0])?;
                let idx = self.coerce(iv, it, PolyType::I64)?;
                self.used_intrinsics.insert(
                    "@__axon_smem_f32 = internal addrspace(3) global [1024 x float] undef, align 16",
                );
                let gep = self.fresh_reg();
                let r = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds [1024 x float], ptr addrspace(3) @__axon_smem_f32, i64 0, i64 {idx}"
                ));
                self.emit_line(&format!("{r} = load float, ptr addrspace(3) {gep}, align 4"));
                return Ok((r, PolyType::F32));
            }
            "shared_f32_store" if args.len() == 2 => {
                let (iv, it) = self.emit_expr(&args[0])?;
                let (vv, vt) = self.emit_expr(&args[1])?;
                let idx = self.coerce(iv, it, PolyType::I64)?;
                let val = self.coerce(vv, vt, PolyType::F32)?;
                self.used_intrinsics.insert(
                    "@__axon_smem_f32 = internal addrspace(3) global [1024 x float] undef, align 16",
                );
                let gep = self.fresh_reg();
                self.emit_line(&format!(
                    "{gep} = getelementptr inbounds [1024 x float], ptr addrspace(3) @__axon_smem_f32, i64 0, i64 {idx}"
                ));
                self.emit_line(&format!("store float {val}, ptr addrspace(3) {gep}, align 4"));
                return Ok(("0".to_string(), PolyType::Void));
            }
            "warp_shfl_down_f32" if args.len() == 2 => {
                let (vv, vt) = self.emit_expr(&args[0])?;
                let (dv, dt) = self.emit_expr(&args[1])?;
                let val = self.coerce(vv, vt, PolyType::F32)?;
                let delta = self.coerce(dv, dt, PolyType::I32)?;
                self.used_intrinsics.insert(
                    "declare float @llvm.nvvm.shfl.sync.down.f32(i32, float, i32, i32)",
                );
                let r = self.fresh_reg();
                self.emit_line(&format!(
                    "{r} = call float @llvm.nvvm.shfl.sync.down.f32(i32 -1, float {val}, i32 {delta}, i32 31)"
                ));
                return Ok((r, PolyType::F32));
            }
            "warp_shfl_down_i32" if args.len() == 2 => {
                let (vv, vt) = self.emit_expr(&args[0])?;
                let (dv, dt) = self.emit_expr(&args[1])?;
                let val = self.coerce(vv, vt, PolyType::I32)?;
                let delta = self.coerce(dv, dt, PolyType::I32)?;
                self.used_intrinsics.insert(
                    "declare i32 @llvm.nvvm.shfl.sync.down.i32(i32, i32, i32, i32)",
                );
                let r = self.fresh_reg();
                self.emit_line(&format!(
                    "{r} = call i32 @llvm.nvvm.shfl.sync.down.i32(i32 -1, i32 {val}, i32 {delta}, i32 31)"
                ));
                return Ok((r, PolyType::I32));
            }
            "fma_f32" if args.len() == 3 => {
                let (av, at) = self.emit_expr(&args[0])?;
                let (bv, bt) = self.emit_expr(&args[1])?;
                let (cv, ct) = self.emit_expr(&args[2])?;
                let a = self.coerce(av, at, PolyType::F32)?;
                let b = self.coerce(bv, bt, PolyType::F32)?;
                let c = self.coerce(cv, ct, PolyType::F32)?;
                self.used_intrinsics
                    .insert("declare float @llvm.fma.f32(float, float, float)");
                let r = self.fresh_reg();
                self.emit_line(&format!(
                    "{r} = call float @llvm.fma.f32(float {a}, float {b}, float {c})"
                ));
                return Ok((r, PolyType::F32));
            }
            "fma_f64" if args.len() == 3 => {
                let (av, at) = self.emit_expr(&args[0])?;
                let (bv, bt) = self.emit_expr(&args[1])?;
                let (cv, ct) = self.emit_expr(&args[2])?;
                let a = self.coerce(av, at, PolyType::F64)?;
                let b = self.coerce(bv, bt, PolyType::F64)?;
                let c = self.coerce(cv, ct, PolyType::F64)?;
                self.used_intrinsics
                    .insert("declare double @llvm.fma.f64(double, double, double)");
                let r = self.fresh_reg();
                self.emit_line(&format!(
                    "{r} = call double @llvm.fma.f64(double {a}, double {b}, double {c})"
                ));
                return Ok((r, PolyType::F64));
            }
            "exp2_f32" if args.len() == 1 => {
                let (av, at) = self.emit_expr(&args[0])?;
                let a = self.coerce(av, at, PolyType::F32)?;
                self.used_intrinsics
                    .insert("declare float @llvm.exp2.f32(float)");
                let r = self.fresh_reg();
                self.emit_line(&format!("{r} = call float @llvm.exp2.f32(float {a})"));
                return Ok((r, PolyType::F32));
            }
            "rsqrt_f32" if args.len() == 1 => {
                let (av, at) = self.emit_expr(&args[0])?;
                let a = self.coerce(av, at, PolyType::F32)?;
                self.used_intrinsics
                    .insert("declare float @llvm.sqrt.f32(float)");
                let sq = self.fresh_reg();
                let r = self.fresh_reg();
                self.emit_line(&format!("{sq} = call float @llvm.sqrt.f32(float {a})"));
                self.emit_line(&format!("{r} = fdiv {}float 1.0, {sq}", self.fmf()));
                return Ok((r, PolyType::F32));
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

        // `#4` Automatic flat `(ptr, len)` ABI upgrade for Rust slice trampolines:
        // If calling `<fn>_cabi(slice)` and `<fn>_flat(ptr, len)` exists, unpack `%axon.slice`
        // into two scalar registers so LLVM 21 Full/Thin LTO achieves 100% zero-call inlining!
        let flat_target = callee
            .strip_suffix("_cabi")
            .map(|stem| format!("{stem}_flat"))
            .filter(|flat_name| {
                param_tys.iter().any(|t| t.is_slice())
                    && self
                        .sigs
                        .get(flat_name)
                        .map(|(_, r)| *r == ret_ty)
                        .unwrap_or(false)
            });

        let mut llvm_args = Vec::with_capacity(args.len() * 2);
        let actual_callee = if let Some(ref flat_name) = flat_target {
            for (arg_expr, expected_ty) in args.iter().zip(param_tys.iter()) {
                let (av, at) = self.emit_expr(arg_expr)?;
                let coerced = self.coerce(av, at, *expected_ty)?;
                if expected_ty.is_slice() {
                    let p_reg = self.fresh_reg();
                    let l_reg = self.fresh_reg();
                    self.emit_line(&format!("{p_reg} = extractvalue %axon.slice {coerced}, 0"));
                    self.emit_line(&format!("{l_reg} = extractvalue %axon.slice {coerced}, 1"));
                    llvm_args.push(format!("ptr {p_reg}"));
                    llvm_args.push(format!("i64 {l_reg}"));
                } else {
                    let elty = self.llvm_ty(*expected_ty);
                    llvm_args.push(format!("{elty} {coerced}"));
                }
            }
            flat_name.as_str()
        } else {
            for (arg_expr, expected_ty) in args.iter().zip(param_tys.iter()) {
                let (av, at) = self.emit_expr(arg_expr)?;
                let coerced = self.coerce(av, at, *expected_ty)?;
                let elty = self.llvm_ty(*expected_ty);
                llvm_args.push(format!("{elty} {coerced}"));
            }
            callee
        };

        if ret_ty == PolyType::Void {
            self.emit_line(&format!(
                "call void @{actual_callee}({})",
                llvm_args.join(", ")
            ));
            Ok(("0".to_string(), PolyType::Void))
        } else {
            let r = self.fresh_reg();
            let rlty = self.llvm_ty(ret_ty);
            self.emit_line(&format!(
                "{r} = call {rlty} @{actual_callee}({})",
                llvm_args.join(", ")
            ));
            Ok((r, ret_ty))
        }
    }
}
