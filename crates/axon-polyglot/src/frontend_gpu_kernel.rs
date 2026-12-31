//! Tier 1C: Portable GPU Kernel Frontend (`CUDA .cu`, `WGSL .wgsl`, Python `@kernel`).
//!
//! Parses portable 1D compute kernels from CUDA, WGSL, or Python `@kernel` into unified
//! `PolyModule` (`gpu_kernel = true`, canonical `gpu_global_id_x()` / `gpu_tid_x()` / `gpu_cta_x()`),
//! and lowers ONE kernel simultaneously to ALL 3 Axon native backends with ZERO LLVM required:
//!   1. **NVIDIA Blackwell / Ada PTX** via `crate::native_ptx::emit_direct_ptx`
//!   2. **AMD RDNA 3.5 (`gfx1151`) bare-metal machine code + ELF64 `.hsaco`** via `crate::native_rdna35::compile_module_to_rdna35`
//!   3. **x86_64 Native CPU Fallback** via synthesized `<name>_cpu_dispatch(..., n)` loop + `crate::native_x86_64::compile_module_to_x86_64`

use crate::error::{PolyglotError, Result};
use crate::frontend_python::parse_python;
use crate::ir::{Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};
use crate::native_c_pp::parse_c_to_poly_module;
use crate::native_ptx::{emit_direct_ptx, DirectPtxArtifact};
use crate::native_rdna35::{compile_module_to_rdna35, Rdna35KernelArtifact};
use crate::native_x86_64::{compile_module_to_x86_64, NativeX86Artifact};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuKernelDialect {
    Cuda,
    Wgsl,
    PythonKernel,
}

#[derive(Debug, Clone)]
pub struct PortableGpuArtifacts {
    pub dialect: GpuKernelDialect,
    pub ptx: DirectPtxArtifact,
    pub rdna35: Vec<Rdna35KernelArtifact>,
    pub cpu_x86: NativeX86Artifact,
}

/// Detect whether `source` is CUDA `.cu`, WGSL `.wgsl`, or Python `@kernel`/`@gpu_kernel`.
pub fn detect_gpu_kernel_dialect(source: &str) -> GpuKernelDialect {
    if source.contains("@compute") || source.contains("@workgroup_size") || source.contains("global_invocation_id") {
        GpuKernelDialect::Wgsl
    } else if source.contains("__global__") || source.contains("threadIdx") || source.contains("blockIdx") {
        GpuKernelDialect::Cuda
    } else {
        GpuKernelDialect::PythonKernel
    }
}

/// Normalize CUDA `.cu` kernel source into canonical C11 with `gpu_global_id_x()` intrinsics.
fn normalize_cuda_to_c(source: &str) -> String {
    let mut s = source.to_string();
    // Canonical 1D global thread index idioms
    for pat in [
        "blockIdx.x * blockDim.x + threadIdx.x",
        "blockDim.x * blockIdx.x + threadIdx.x",
        "threadIdx.x + blockIdx.x * blockDim.x",
        "threadIdx.x + blockDim.x * blockIdx.x",
    ] {
        s = s.replace(pat, "gpu_global_id_x()");
    }
    s = s
        .replace("threadIdx.x", "gpu_tid_x()")
        .replace("blockIdx.x", "gpu_cta_x()")
        .replace("blockDim.x", "64")
        .replace("__global__", "")
        .replace("__device__", "")
        .replace("__host__", "")
        .replace("__restrict__", "")
        .replace("__restrict", "")
        .replace("extern \"C\"", "");
    s
}

/// Normalize WGSL `@compute` kernel source into canonical C11 with `gpu_global_id_x()`.
fn normalize_wgsl_to_c(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + 64);
    for raw_line in source.lines() {
        let mut line = raw_line.trim().to_string();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        // Strip leading `@compute`, `@workgroup_size(...)`, `@builtin(...)` decorators
        while line.starts_with('@') {
            if let Some(after_at) = strip_leading_wgsl_attr(&line) {
                line = after_at.trim_start().to_string();
            } else {
                break;
            }
        }
        if line.is_empty() {
            continue;
        }
        // Rewrite `fn name(x: ptr<f64>, y: ptr<f64>, a: f64, n: i64) {`
        if let Some(rest) = line.strip_prefix("fn ") {
            if let (Some(lp), Some(rp)) = (rest.find('('), rest.rfind(')')) {
                let fname = rest[..lp].trim();
                let raw_params = &rest[lp + 1..rp];
                let trailing = &rest[rp + 1..];
                let mut c_params = Vec::new();
                for p in raw_params.split(',') {
                    let pt = p.trim();
                    if pt.is_empty() {
                        continue;
                    }
                    // Strip `@builtin(...)` on param if present
                    let pt_clean = strip_all_wgsl_attrs(pt);
                    if let Some((pname, pty)) = pt_clean.split_once(':') {
                        let c_ty = map_wgsl_type(pty.trim());
                        c_params.push(format!("{c_ty} {}", pname.trim()));
                    }
                }
                let brace = if trailing.contains('{') { " {" } else { "" };
                out.push_str(&format!("void {fname}({}){brace}\n", c_params.join(", ")));
                continue;
            }
        }
        // Rewrite `let gid: i64 = ...;` / `var acc: f64 = ...;`
        let stmt = line
            .replace("global_invocation_id.x", "gpu_global_id_x()")
            .replace("local_invocation_id.x", "gpu_tid_x()")
            .replace("workgroup_id.x", "gpu_cta_x()");
        if let Some(rest) = stmt.strip_prefix("let ").or_else(|| stmt.strip_prefix("var ")) {
            if let Some(eq) = rest.find('=') {
                let lhs = rest[..eq].trim();
                let rhs = rest[eq + 1..].trim();
                if let Some((vname, vty)) = lhs.split_once(':') {
                    let c_ty = map_wgsl_type(vty.trim());
                    out.push_str(&format!("    {c_ty} {} = {rhs}\n", vname.trim()));
                    continue;
                } else {
                    let c_ty = if rhs.contains('.') { "double" } else { "int64_t" };
                    out.push_str(&format!("    {c_ty} {lhs} = {rhs}\n"));
                    continue;
                }
            }
        }
        out.push_str("    ");
        out.push_str(&stmt);
        out.push('\n');
    }
    out
}

fn strip_leading_wgsl_attr(s: &str) -> Option<&str> {
    let rest = s.strip_prefix('@')?;
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'(' {
        let mut depth = 1usize;
        i += 1;
        while i < bytes.len() && depth > 0 {
            if bytes[i] == b'(' {
                depth += 1;
            } else if bytes[i] == b')' {
                depth -= 1;
            }
            i += 1;
        }
    }
    Some(&rest[i..])
}

fn strip_all_wgsl_attrs(s: &str) -> String {
    let mut cur = s.trim();
    while cur.starts_with('@') {
        if let Some(next) = strip_leading_wgsl_attr(cur) {
            cur = next.trim_start();
        } else {
            break;
        }
    }
    cur.to_string()
}

fn map_wgsl_type(raw: &str) -> &'static str {
    let cleaned = raw.replace(' ', "");
    if cleaned.contains("f64") && (cleaned.starts_with("ptr<") || cleaned.starts_with("array<")) {
        "double*"
    } else if cleaned.contains("f32") && (cleaned.starts_with("ptr<") || cleaned.starts_with("array<")) {
        "float*"
    } else if (cleaned.contains("i64") || cleaned.contains("u64"))
        && (cleaned.starts_with("ptr<") || cleaned.starts_with("array<"))
    {
        "int64_t*"
    } else if (cleaned.contains("i32") || cleaned.contains("u32"))
        && (cleaned.starts_with("ptr<") || cleaned.starts_with("array<"))
    {
        "int32_t*"
    } else {
        match cleaned.as_str() {
            "f64" => "double",
            "f32" => "float",
            "i32" => "int32_t",
            "u32" => "uint32_t",
            "bool" => "bool",
            _ => "int64_t",
        }
    }
}

/// Parse a portable GPU kernel (`CUDA .cu`, `WGSL .wgsl`, or Python `@kernel`) into `PolyModule`.
pub fn parse_gpu_kernel(module_name: &str, source: &str) -> Result<PolyModule> {
    let dialect = detect_gpu_kernel_dialect(source);
    let mut module = match dialect {
        GpuKernelDialect::Cuda => {
            let c_src = normalize_cuda_to_c(source);
            parse_c_to_poly_module(module_name, &c_src, None)?
        }
        GpuKernelDialect::Wgsl => {
            let c_src = normalize_wgsl_to_c(source);
            parse_c_to_poly_module(module_name, &c_src, None)?
        }
        GpuKernelDialect::PythonKernel => {
            let py_src = source
                .replace("@kernel", "@gpu_kernel")
                .replace("tl.program_id(0)", "gpu_global_id_x()");
            parse_python(module_name, &py_src)?
        }
    };
    for f in &mut module.functions {
        f.gpu_kernel = true;
    }
    if module.functions.is_empty() {
        return Err(PolyglotError::ParseError {
            lang: "gpu_kernel".into(),
            line: 0,
            col: 0,
            msg: "no GPU kernel functions found".into(),
        });
    }
    Ok(module)
}

fn replace_gid_in_expr(expr: &Expr, gid_var: &str) -> Expr {
    match expr {
        Expr::Call { callee, .. }
            if callee == "gpu_global_id_x" || callee == "gpu_tid_x" || callee == "thread_idx_x" =>
        {
            Expr::var(gid_var)
        }
        Expr::Call { callee, .. } if callee == "gpu_cta_x" || callee == "block_idx_x" => Expr::int(0),
        Expr::BinOp { op, lhs, rhs } => Expr::bin(
            *op,
            replace_gid_in_expr(lhs, gid_var),
            replace_gid_in_expr(rhs, gid_var),
        ),
        Expr::UnaryOp { op, expr } => Expr::unary(*op, replace_gid_in_expr(expr, gid_var)),
        Expr::Call { callee, args } => Expr::Call {
            callee: callee.clone(),
            args: args.iter().map(|a| replace_gid_in_expr(a, gid_var)).collect(),
        },
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(replace_gid_in_expr(base, gid_var)),
            index: Box::new(replace_gid_in_expr(index, gid_var)),
        },
        Expr::Cast { expr, target } => Expr::Cast {
            expr: Box::new(replace_gid_in_expr(expr, gid_var)),
            target: *target,
        },
        other => other.clone(),
    }
}

fn replace_gid_in_stmts(stmts: &[Stmt], gid_var: &str) -> Vec<Stmt> {
    stmts
        .iter()
        .map(|s| match s {
            Stmt::VarDecl { name, ty, init } => Stmt::VarDecl {
                name: name.clone(),
                ty: *ty,
                init: replace_gid_in_expr(init, gid_var),
            },
            Stmt::Assign { name, value } => Stmt::Assign {
                name: name.clone(),
                value: replace_gid_in_expr(value, gid_var),
            },
            Stmt::IndexAssign { array, index, value } => Stmt::IndexAssign {
                array: array.clone(),
                index: replace_gid_in_expr(index, gid_var),
                value: replace_gid_in_expr(value, gid_var),
            },
            Stmt::If { cond, then_body, else_body } => Stmt::If {
                cond: replace_gid_in_expr(cond, gid_var),
                then_body: replace_gid_in_stmts(then_body, gid_var),
                else_body: replace_gid_in_stmts(else_body, gid_var),
            },
            Stmt::While { cond, body } => Stmt::While {
                cond: replace_gid_in_expr(cond, gid_var),
                body: replace_gid_in_stmts(body, gid_var),
            },
            Stmt::ForRange { var, start, end, step, body } => Stmt::ForRange {
                var: var.clone(),
                start: replace_gid_in_expr(start, gid_var),
                end: replace_gid_in_expr(end, gid_var),
                step: step.as_ref().map(|e| replace_gid_in_expr(e, gid_var)),
                body: replace_gid_in_stmts(body, gid_var),
            },
            Stmt::Return { value } => Stmt::Return {
                value: value.as_ref().map(|e| replace_gid_in_expr(e, gid_var)),
            },
            Stmt::ExprStmt { expr } => Stmt::ExprStmt {
                expr: replace_gid_in_expr(expr, gid_var),
            },
            other => other.clone(),
        })
        .collect()
}

/// Synthesize a CPU x86_64 loop-dispatch module where each GPU kernel `<name>(..., n)` becomes
/// `<name>_cpu_dispatch(..., n)` looping `__axon_gid` over `0..n` (or an appended `__axon_total_threads`).
pub fn synthesize_cpu_fallback_module(module: &PolyModule) -> PolyModule {
    let mut cpu_mod = PolyModule::new(format!("{}_cpu", module.name));
    for f in &module.functions {
        let mut params = f.params.clone();
        // Use existing integer length parameter (`n` / last `I64` param) or append `__axon_grid_n`
        let bound_name = if let Some(p) = params
            .iter()
            .rev()
            .find(|p| p.ty == PolyType::I64 && (p.name == "n" || p.name == "len" || p.name == "size"))
        {
            p.name.clone()
        } else if let Some(p) = params.iter().rev().find(|p| p.ty == PolyType::I64) {
            p.name.clone()
        } else {
            params.push(Param::new("__axon_grid_n", PolyType::I64));
            "__axon_grid_n".to_string()
        };
        let loop_body = replace_gid_in_stmts(&f.body, "__axon_gid");
        let cpu_fn = PolyFunction {
            name: format!("{}_cpu_dispatch", f.name),
            source_lang: SourceLang::PolyIr,
            params,
            ret_type: PolyType::I64,
            noalias: true,
            pure: false,
            fast_math: f.fast_math,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "__axon_gid".into(),
                    start: Expr::int(0),
                    end: Expr::var(bound_name),
                    step: Some(Expr::int(1)),
                    body: loop_body,
                },
                Stmt::Return {
                    value: Some(Expr::int(0)),
                },
            ],
        };
        cpu_mod.functions.push(cpu_fn);
    }
    cpu_mod
}

/// Lower ONE portable GPU kernel module to ALL 3 Axon native targets:
/// NVIDIA PTX (`sm_120`/`sm_89`), AMD RDNA 3.5 (`gfx1151`), and x86_64 CPU fallback.
pub fn lower_gpu_kernel_all_targets(
    module: &PolyModule,
    dialect: GpuKernelDialect,
    target_sm: &str,
) -> Result<PortableGpuArtifacts> {
    let ptx = emit_direct_ptx(module, target_sm)?;
    let rdna35 = compile_module_to_rdna35(module)?;
    let cpu_mod = synthesize_cpu_fallback_module(module);
    let cpu_x86 = compile_module_to_x86_64(&cpu_mod)?;
    Ok(PortableGpuArtifacts {
        dialect,
        ptx,
        rdna35,
        cpu_x86,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_x86_64::NativeJitModule;

    #[test]
    fn test_cuda_cu_daxpy_lowers_to_ptx_rdna35_and_cpu_x86_exact() {
        let cu = r#"
__global__ void cuda_daxpy(double* __restrict__ x, double* __restrict__ y, double a, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = a * x[idx] + y[idx];
    }
}
"#;
        let dialect = detect_gpu_kernel_dialect(cu);
        assert_eq!(dialect, GpuKernelDialect::Cuda);
        let m = parse_gpu_kernel("cuda_daxpy_mod", cu).expect("parse_gpu_kernel cuda");
        let arts = lower_gpu_kernel_all_targets(&m, dialect, "sm_120").expect("lower all targets");

        // 1. Verify NVIDIA PTX sm_120
        assert!(arts.ptx.ptx_text.contains(".target sm_120"));
        assert!(arts.ptx.ptx_text.contains(".visible .entry cuda_daxpy"));
        assert!(arts.ptx.external_tools_invoked.is_empty());

        // 2. Verify AMD RDNA 3.5 gfx1151
        assert_eq!(arts.rdna35.len(), 1);
        assert!(!arts.rdna35[0].elf64_bytes.is_empty());
        assert!(!arts.rdna35[0].kfd_kernel_object_bytes.is_empty());

        // 3. Execute synthesized x86_64 CPU dispatch and verify WrongAcc == 0
        let jit = NativeJitModule::from_artifact(&arts.cpu_x86).expect("NativeJitModule");
        let f: extern "C" fn(*const f64, *mut f64, f64, i64) -> i64 =
            unsafe { jit.get_fn("cuda_daxpy_cpu_dispatch").expect("cpu_dispatch") };
        let x = [1.0f64, 2.5, -3.0, 4.0, 8.25];
        let mut y = [0.5f64, -1.0, 2.0, 3.5, 0.75];
        let orig_y = y;
        let a = 3.0f64;
        assert_eq!(f(x.as_ptr(), y.as_mut_ptr(), a, x.len() as i64), 0);
        for i in 0..x.len() {
            let want = a * x[i] + orig_y[i];
            assert!((y[i] - want).abs() < 1e-12, "idx={i} got={} want={want}", y[i]);
        }
    }

    #[test]
    fn test_wgsl_daxpy_lowers_to_ptx_rdna35_and_cpu_x86_exact() {
        let wgsl = r#"
@compute @workgroup_size(64)
fn wgsl_daxpy(x: ptr<f64>, y: ptr<f64>, a: f64, n: i64) {
    let gid: i64 = global_invocation_id.x;
    if (gid < n) {
        y[gid] = a * x[gid] + y[gid];
    }
}
"#;
        let dialect = detect_gpu_kernel_dialect(wgsl);
        assert_eq!(dialect, GpuKernelDialect::Wgsl);
        let m = parse_gpu_kernel("wgsl_daxpy_mod", wgsl).expect("parse_gpu_kernel wgsl");
        let arts = lower_gpu_kernel_all_targets(&m, dialect, "sm_120").expect("lower all targets");

        assert!(arts.ptx.ptx_text.contains(".visible .entry wgsl_daxpy"));
        assert!(!arts.rdna35[0].elf64_bytes.is_empty());

        let jit = NativeJitModule::from_artifact(&arts.cpu_x86).expect("NativeJitModule");
        let f: extern "C" fn(*const f64, *mut f64, f64, i64) -> i64 =
            unsafe { jit.get_fn("wgsl_daxpy_cpu_dispatch").expect("wgsl cpu_dispatch") };
        let x = [2.0f64, -4.0, 6.0, 8.0];
        let mut y = [1.0f64, 1.0, 1.0, 1.0];
        let orig_y = y;
        let a = -0.5f64;
        assert_eq!(f(x.as_ptr(), y.as_mut_ptr(), a, x.len() as i64), 0);
        for i in 0..x.len() {
            let want = a * x[i] + orig_y[i];
            assert!((y[i] - want).abs() < 1e-12, "idx={i} got={} want={want}", y[i]);
        }
    }
}
