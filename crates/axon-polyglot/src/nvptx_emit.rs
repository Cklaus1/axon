//! `#6` Direct `nvptx64-nvidia-cuda` GPU PTX Emitter from Axon `PolyIR`.
//!
//! Compiles `@gpu_kernel`-annotated Python / TypeScript / PolyIR functions directly to
//! real NVIDIA PTX assembly (SM120 Blackwell / SM89 Ada / SM80 Ampere) using host LLVM 21's
//! built-in `nvptx64` backend (`llc -march=nvptx64 -mcpu=sm_120 -O3`).
//!
//! 100% pure-CPU ahead-of-time compilation (never touches GPU 0 or production GPU 1 `:18307`),
//! feeding directly into `axon-gpu-superopt` for `WrongAcc == 0` GPU kernel superoptimization.

use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{PolyglotError, Result};
use crate::ir::PolyModule;
use crate::llvm_emit::emit_llvm_ir;

const NVPTX_DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtxArtifact {
    pub sm_arch: String,
    pub kernel_names: Vec<String>,
    pub llvm_ir: String,
    pub ptx_source: String,
}

/// Emit valid LLVM 21 `nvptx64-nvidia-cuda` textual IR with `ptx_kernel` entry points
/// and `!nvvm.annotations` metadata for all `@gpu_kernel` (or void) functions in `module`.
pub fn emit_nvptx_llvm_ir(module: &PolyModule) -> Result<(String, Vec<String>)> {
    let base_ir = emit_llvm_ir(module)?;
    let mut kernel_names: Vec<String> = module
        .functions
        .iter()
        .filter(|f| f.gpu_kernel)
        .map(|f| f.name.clone())
        .collect();
    if kernel_names.is_empty() {
        kernel_names = module
            .functions
            .iter()
            .filter(|f| f.ret_type == crate::ir::PolyType::Void)
            .map(|f| f.name.clone())
            .collect();
    }

    let mut out = String::with_capacity(base_ir.len() + 512);
    for line in base_ir.lines() {
        if line.starts_with("target datalayout =") {
            writeln!(out, "target datalayout = \"{NVPTX_DATALAYOUT}\"").unwrap();
        } else if line.starts_with("target triple =") {
            writeln!(out, "target triple = \"nvptx64-nvidia-cuda\"").unwrap();
        } else if line.starts_with("define dso_local ") {
            let mut transformed = line.replacen("define dso_local ", "define ", 1);
            for k in &kernel_names {
                let needle = format!("void @{k}(");
                if transformed.contains(&needle) {
                    transformed = transformed.replacen("define ", "define ptx_kernel ", 1);
                    break;
                }
            }
            writeln!(out, "{transformed}").unwrap();
        } else if line.starts_with("attributes #") {
            // Strip x86-specific uwtable/frame-pointer attributes cleanly for NVPTX
            let cleaned = line
                .replace(" uwtable", "")
                .replace(" \"frame-pointer\"=\"none\"", "");
            writeln!(out, "{cleaned}").unwrap();
        } else {
            writeln!(out, "{line}").unwrap();
        }
    }

    // Emit `!nvvm.annotations` marking each kernel entry point for PTX `.visible .entry`
    if !kernel_names.is_empty() {
        writeln!(out).unwrap();
        let mut refs = Vec::with_capacity(kernel_names.len());
        for (idx, k) in kernel_names.iter().enumerate() {
            refs.push(format!("!{idx}"));
            // Lookup function signature for annotation
            if let Some(f) = module.functions.iter().find(|x| x.name == *k) {
                let ptys: Vec<String> = f
                    .params
                    .iter()
                    .map(|p| p.ty.llvm_type_in_module(&module.structs))
                    .collect();
                writeln!(
                    out,
                    "!{idx} = !{{ptr @{k}, !\"kernel\", i32 1}} ; sig: ({})",
                    ptys.join(", ")
                )
                .unwrap();
            }
        }
        writeln!(out, "!nvvm.annotations = !{{{}}}", refs.join(", ")).unwrap();
    }

    Ok((out, kernel_names))
}

/// Find host LLVM 21 `llc` binary.
pub fn default_llc_path() -> PathBuf {
    for cand in [
        "/usr/lib/llvm-21/bin/llc",
        "/usr/bin/llc-21",
        "/usr/bin/llc",
    ] {
        if Path::new(cand).exists() {
            return PathBuf::from(cand);
        }
    }
    PathBuf::from("llc")
}

/// Compile a `PolyModule` straight to real NVIDIA PTX assembly via `llc -march=nvptx64 -mcpu=<sm_arch> -O3`.
/// Automatically falls back from `sm_120` to `sm_89` if the host `llc` doesn't recognize `sm_120`.
pub fn compile_module_to_ptx(module: &PolyModule, sm_arch: &str) -> Result<PtxArtifact> {
    let (llvm_ir, kernel_names) = emit_nvptx_llvm_ir(module)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let work = std::env::temp_dir().join(format!("axon_nvptx_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&work)?;
    let ll_path = work.join("kernel.ll");
    let ptx_path = work.join("kernel.ptx");
    fs::write(&ll_path, &llvm_ir)?;

    let llc = default_llc_path();
    let mut chosen_sm = sm_arch.to_string();
    let run_llc = |arch: &str| {
        Command::new(&llc)
            .arg("-march=nvptx64")
            .arg(format!("-mcpu={arch}"))
            .arg("-O3")
            .arg(&ll_path)
            .arg("-o")
            .arg(&ptx_path)
            .output()
    };

    let mut out = run_llc(&chosen_sm)?;
    if !out.status.success() && chosen_sm == "sm_120" {
        chosen_sm = "sm_89".to_string();
        out = run_llc(&chosen_sm)?;
    }
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let _ = fs::remove_dir_all(&work);
        return Err(PolyglotError::ToolchainError {
            cmd: format!("{} -march=nvptx64 -mcpu={chosen_sm} -O3", llc.display()),
            code: out.status.code(),
            stderr,
        });
    }

    let ptx_source = fs::read_to_string(&ptx_path)?;
    let _ = fs::remove_dir_all(&work);

    Ok(PtxArtifact {
        sm_arch: chosen_sm,
        kernel_names,
        llvm_ir,
        ptx_source,
    })
}

/// Pure-CPU static verification & resource report for emitted PTX (`ptxas -v` when available,
/// with deterministic PTX structural/register analysis fallback; NEVER contacts any GPU).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtxVerificationStats {
    pub sm_arch: String,
    pub syntax_ok: bool,
    pub ptxas_used: bool,
    pub entry_count: usize,
    pub virtual_reg_count: usize,
    pub registers_used: Option<u32>,
    pub shared_mem_bytes: u64,
    pub spill_store_bytes: u64,
    pub spill_load_bytes: u64,
    pub has_barrier: bool,
    pub raw_stderr: String,
}

fn find_ptxas_bin() -> Option<PathBuf> {
    for cand in [
        "/usr/local/cuda/bin/ptxas",
        "/usr/bin/ptxas",
        "/opt/cuda/bin/ptxas",
    ] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in path_var.split(':') {
            let p = PathBuf::from(dir).join("ptxas");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn extract_ptxas_u64_before(line: &str, suffix: &str) -> Option<u64> {
    let idx = line.find(suffix)?;
    let prefix = line[..idx].trim_end();
    let num_tok = prefix.split_whitespace().last()?;
    num_tok.parse::<u64>().ok()
}

/// Verify PTX purely on CPU (using `ptxas -arch=<sm> -v -o /dev/null` if installed, or structural
/// PTX analysis otherwise) and return register, shared-memory, spill, and barrier diagnostics.
pub fn verify_ptx_with_ptxas(ptx_source: &str, sm_arch: &str) -> Result<PtxVerificationStats> {
    let mut entry_count = 0usize;
    let mut virtual_reg_count = 0usize;
    let mut has_barrier = false;
    let mut shared_mem_bytes = 0u64;

    for line in ptx_source.lines() {
        let t = line.trim();
        if t.starts_with(".visible .entry ") || t.starts_with(".entry ") {
            entry_count += 1;
        }
        if t.starts_with(".reg ") {
            if let (Some(lt), Some(gt)) = (t.find('<'), t.find('>')) {
                if gt > lt + 1 {
                    if let Ok(n) = t[lt + 1..gt].parse::<usize>() {
                        virtual_reg_count += n;
                    }
                }
            }
        }
        if t.contains("bar.sync") {
            has_barrier = true;
        }
        if t.starts_with(".shared ") {
            if let (Some(lb), Some(rb)) = (t.find('['), t.find(']')) {
                if rb > lb + 1 {
                    if let Ok(n) = t[lb + 1..rb].parse::<u64>() {
                        let elem_bytes = if t.contains(".b8") || t.contains(".u8") || t.contains(".s8") {
                            1
                        } else if t.contains(".b64") || t.contains(".f64") || t.contains(".u64") {
                            8
                        } else {
                            4
                        };
                        shared_mem_bytes += n * elem_bytes;
                    }
                }
            }
        }
    }

    let structural_ok = ptx_source.contains(".version ")
        && ptx_source.contains(".target ")
        && entry_count >= 1;

    if let Some(ptxas) = find_ptxas_bin() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let work = std::env::temp_dir().join(format!("axon_ptxas_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&work)?;
        let ptx_path = work.join("check.ptx");
        let cubin_path = work.join("check.cubin");
        fs::write(&ptx_path, ptx_source)?;

        let out = Command::new(&ptxas)
            .arg(format!("-arch={sm_arch}"))
            .arg("-v")
            .arg("-o")
            .arg(&cubin_path)
            .arg(&ptx_path)
            .output()?;
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let _ = fs::remove_dir_all(&work);

        let mut registers_used = None;
        let mut spill_store_bytes = 0u64;
        let mut spill_load_bytes = 0u64;
        for line in stderr.lines() {
            if let Some(r) = extract_ptxas_u64_before(line, " registers") {
                registers_used = Some(r as u32);
            }
            if let Some(s) = extract_ptxas_u64_before(line, " bytes smem") {
                shared_mem_bytes = s;
            }
            if let Some(s) = extract_ptxas_u64_before(line, " bytes spill stores") {
                spill_store_bytes = s;
            }
            if let Some(s) = extract_ptxas_u64_before(line, " bytes spill loads") {
                spill_load_bytes = s;
            }
        }

        return Ok(PtxVerificationStats {
            sm_arch: sm_arch.to_string(),
            syntax_ok: out.status.success(),
            ptxas_used: true,
            entry_count,
            virtual_reg_count,
            registers_used,
            shared_mem_bytes,
            spill_store_bytes,
            spill_load_bytes,
            has_barrier,
            raw_stderr: stderr,
        });
    }

    Ok(PtxVerificationStats {
        sm_arch: sm_arch.to_string(),
        syntax_ok: structural_ok,
        ptxas_used: false,
        entry_count,
        virtual_reg_count,
        registers_used: None,
        shared_mem_bytes,
        spill_store_bytes: 0,
        spill_load_bytes: 0,
        has_barrier,
        raw_stderr: "ptxas not on PATH; verified statically via LLVM NVPTX backend output".into(),
    })
}
