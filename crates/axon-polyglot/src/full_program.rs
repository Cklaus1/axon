//! Full-Program Native Compiler for Rust (Cargo workspaces + standalone `.rs`),
//! Python (pure Tier 0–2 native ELF OR full Python 3 + embedded CPython + Tier-3A
//! LLVM-outlined native hot loops in one standalone ELF), and C (single/multi-file
//! or project directories with LLVM LTO + `-march=native`).

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{PolyglotError, Result};
use crate::frontend_python::parse_python;
use crate::ir::{Expr, PolyFunction, PolyModule, PolyType, Stmt};
use crate::llvm_emit::emit_llvm_ir;
use crate::lto::{default_llvm_profdata_path, LtoConfig, LtoMode, LtoPipeline, SourceUnit};
use crate::tier3a_outline::{outline_python_hot_regions, outline_ts_hot_regions};
use crate::ir::SourceLang;
use crate::native_c_pp::parse_c_to_poly_module;

/// Options controlling full-program compilation across Rust, Python, and C.
#[derive(Debug, Clone)]
pub struct FullProgramOptions {
    pub opt_level: u8,
    pub lto_mode: LtoMode,
    pub march_native: bool,
    pub package: Option<String>,
    pub bin_name: Option<String>,
    pub pgo_auto: Option<String>,
    pub cache_dir: PathBuf,
    pub c_include_dirs: Vec<PathBuf>,
    pub c_link_libs: Vec<String>,
    pub c_extra_flags: Vec<String>,
}

impl Default for FullProgramOptions {
    fn default() -> Self {
        Self {
            opt_level: 3,
            lto_mode: LtoMode::Full,
            march_native: true,
            package: None,
            bin_name: None,
            pgo_auto: None,
            cache_dir: std::env::temp_dir().join("axon_polyglot_full_cache"),
            c_include_dirs: Vec::new(),
            c_link_libs: Vec::new(),
            c_extra_flags: Vec::new(),
        }
    }
}

/// Structured attestation receipt returned after compiling a full Rust, Python, or C program.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullProgramReceipt {
    pub language: String,
    pub mode: String,
    pub source_root: PathBuf,
    pub output_path: PathBuf,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub opt_level: u8,
    pub lto_mode: String,
    pub march_native: bool,
    pub profile: Option<String>,
    pub package: Option<String>,
    pub bin_name: Option<String>,
    pub outlined_native_functions: Vec<String>,
    pub wall_ms: f64,
    #[serde(default)]
    pub phase_ms: std::collections::BTreeMap<String, f64>,
}

fn sha256_file_hex(path: &Path) -> Result<(String, u64)> {
    let bytes = fs::read(path)?;
    let len = bytes.len() as u64;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let digest = format!("{:x}", hasher.finalize());
    Ok((digest, len))
}

fn atomic_install_executable(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = dst.with_file_name(format!(
        ".{}.axon_tmp.{}",
        dst.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("bin"),
        std::process::id()
    ));
    fs::copy(src, &tmp)?;
    let mut perms = fs::metadata(&tmp)?.permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&tmp, perms)?;
    fs::rename(&tmp, dst)?;
    Ok(())
}

fn default_cargo_path() -> PathBuf {
    for cand in ["/root/.cargo/bin/cargo", "/usr/local/cargo/bin/cargo"] {
        if Path::new(cand).is_file() {
            return PathBuf::from(cand);
        }
    }
    PathBuf::from("cargo")
}

fn append_rustflag(existing: &str, flag_key: &str, flag_full: &str) -> String {
    let trimmed = existing.trim();
    if trimmed.contains(flag_key) {
        trimmed.to_string()
    } else if trimmed.is_empty() {
        flag_full.to_string()
    } else {
        format!("{trimmed} {flag_full}")
    }
}

/// Detect whether `input` points to a Rust Cargo manifest (`Cargo.toml`) or directory containing one.
pub fn resolve_cargo_manifest(input: &Path) -> Option<PathBuf> {
    if input.is_file() && input.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml") {
        return Some(input.to_path_buf());
    }
    if input.is_dir() {
        let candidate = input.join("Cargo.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[derive(Debug, Deserialize)]
struct CargoMetadata {
    workspace_root: PathBuf,
    target_directory: PathBuf,
    #[serde(default)]
    workspace_default_members: Vec<String>,
    packages: Vec<CargoPackage>,
}

#[derive(Debug, Deserialize)]
struct CargoPackage {
    id: String,
    name: String,
    manifest_path: PathBuf,
    targets: Vec<CargoTarget>,
    #[serde(default)]
    dependencies: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct CargoTarget {
    name: String,
    kind: Vec<String>,
    #[serde(default)]
    src_path: Option<PathBuf>,
}

/// Compile a full Rust program or multi-crate Cargo workspace (proc-macros, `build.rs`,
/// crates.io deps, workspace members like `micode`) by orchestrating Cargo hiddenly behind
/// `axon-polyglot` with ThinLTO/FullLTO, `-C target-cpu=native`, and optional `--pgo-auto`.
pub fn compile_rust_workspace(
    manifest_or_dir: &Path,
    output_bin: Option<&Path>,
    opts: &FullProgramOptions,
) -> Result<FullProgramReceipt> {
    let t0 = Instant::now();
    let manifest = resolve_cargo_manifest(manifest_or_dir).ok_or_else(|| {
        PolyglotError::LinkError(format!(
            "expected Cargo.toml or directory containing Cargo.toml, got {}",
            manifest_or_dir.display()
        ))
    })?;
    let manifest_canon = fs::canonicalize(&manifest).unwrap_or_else(|_| manifest.clone());
    let cargo = default_cargo_path();

    // 1. Inspect workspace/package graph via `cargo metadata --no-deps`
    let meta_out = Command::new(&cargo)
        .args(["metadata", "--no-deps", "--format-version", "1", "--manifest-path"])
        .arg(&manifest_canon)
        .output()?;
    if !meta_out.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!("cargo metadata --manifest-path {}", manifest_canon.display()),
            code: meta_out.status.code(),
            stderr: String::from_utf8_lossy(&meta_out.stderr).to_string(),
        });
    }
    let meta: CargoMetadata = serde_json::from_slice(&meta_out.stdout).map_err(|e| {
        PolyglotError::LinkError(format!("failed to parse cargo metadata JSON: {e}"))
    })?;

    // Collect packages that have at least one `bin` target
    let bin_packages: Vec<&CargoPackage> = meta
        .packages
        .iter()
        .filter(|p| p.targets.iter().any(|t| t.kind.iter().any(|k| k == "bin")))
        .collect();
    if bin_packages.is_empty() {
        return Err(PolyglotError::LinkError(format!(
            "no executable [[bin]] / src/main.rs targets found in Cargo workspace {}",
            meta.workspace_root.display()
        )));
    }

    // Select package
    let ws_dir_name = meta
        .workspace_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let selected_pkg: &CargoPackage = if let Some(ref req_pkg) = opts.package {
        bin_packages
            .iter()
            .copied()
            .find(|p| p.name == *req_pkg)
            .ok_or_else(|| {
                let avail: Vec<&str> = bin_packages.iter().map(|p| p.name.as_str()).collect();
                PolyglotError::LinkError(format!(
                    "package '{req_pkg}' not found among binary packages: {avail:?}"
                ))
            })?
    } else if let Some(exact_manifest_pkg) = bin_packages
        .iter()
        .copied()
        .find(|p| fs::canonicalize(&p.manifest_path).ok().as_deref() == Some(manifest_canon.as_path()))
    {
        exact_manifest_pkg
    } else if let Some(ws_named) = bin_packages.iter().copied().find(|p| p.name == ws_dir_name) {
        ws_named
    } else if bin_packages.len() == 1 {
        bin_packages[0]
    } else if let Some(def_pkg) = bin_packages
        .iter()
        .copied()
        .find(|p| meta.workspace_default_members.iter().any(|id| id == &p.id))
    {
        def_pkg
    } else {
        let avail: Vec<&str> = bin_packages.iter().map(|p| p.name.as_str()).collect();
        return Err(PolyglotError::LinkError(format!(
            "multiple binary packages found in {}; specify --package <NAME> from {avail:?}",
            meta.workspace_root.display()
        )));
    };

    // Select binary target inside selected package
    let pkg_bins: Vec<&str> = selected_pkg
        .targets
        .iter()
        .filter(|t| t.kind.iter().any(|k| k == "bin"))
        .map(|t| t.name.as_str())
        .collect();
    let selected_bin: String = if let Some(ref req_bin) = opts.bin_name {
        if pkg_bins.contains(&req_bin.as_str()) {
            req_bin.clone()
        } else {
            return Err(PolyglotError::LinkError(format!(
                "binary target '{req_bin}' not found in package '{}' (available: {pkg_bins:?})",
                selected_pkg.name
            )));
        }
    } else if pkg_bins.contains(&selected_pkg.name.as_str()) {
        selected_pkg.name.clone()
    } else if pkg_bins.len() == 1 {
        pkg_bins[0].to_string()
    } else {
        return Err(PolyglotError::LinkError(format!(
            "multiple binaries in package '{}'; specify --bin-name from {pkg_bins:?}",
            selected_pkg.name
        )));
    };

    // 2. Select highest-performance Cargo profile automatically
    let root_toml_text = fs::read_to_string(meta.workspace_root.join("Cargo.toml")).unwrap_or_default();
    let has_profile_dist = root_toml_text.contains("[profile.dist]");
    let (profile_name, profile_args, profile_dir_name): (&str, Vec<&str>, &str) =
        if opts.opt_level == 0 {
            ("dev", vec![], "debug")
        } else if has_profile_dist {
            ("dist", vec!["--profile", "dist"], "dist")
        } else {
            ("release", vec!["--release"], "release")
        };

    // Base RUSTFLAGS
    let base_rf_env = std::env::var("RUSTFLAGS").unwrap_or_default();
    let base_rf = if opts.march_native {
        append_rustflag(&base_rf_env, "target-cpu=", "-C target-cpu=native")
    } else {
        base_rf_env
    };

    // Cargo LTO env override (only for --release when root Cargo.toml doesn't pin [profile.release] lto)
    let release_lto_env: Option<&str> = if profile_name == "release" {
        match opts.lto_mode {
            LtoMode::Full => Some("fat"),
            LtoMode::Thin => Some("thin"),
            LtoMode::None => Some("off"),
        }
    } else {
        None
    };

    // Check if single-package zero-dep binary without `mod` or `catch_unwind` can safely use
    // `panic=abort` (parity with direct `axon-polyglot-rust` builds in `lto.rs`).
    let can_use_panic_abort = profile_name == "release"
        && opts.opt_level >= 3
        && meta.packages.len() == 1
        && selected_pkg.dependencies.is_empty()
        && !root_toml_text.contains("panic")
        && std::env::var_os("CARGO_PROFILE_RELEASE_PANIC").is_none()
        && selected_pkg
            .targets
            .iter()
            .find(|t| t.name == selected_bin && t.kind.iter().any(|k| k == "bin"))
            .and_then(|t| t.src_path.as_ref())
            .and_then(|p| fs::read_to_string(p).ok())
            .map_or(false, |src| {
                !src.contains("catch_unwind") && !src.contains("\nmod ") && !src.starts_with("mod ")
            });
    let can_strip_symbols = profile_name == "release"
        && opts.lto_mode != LtoMode::None
        && !root_toml_text.contains("strip")
        && std::env::var_os("CARGO_PROFILE_RELEASE_STRIP").is_none();

    let run_cargo_build = |extra_rustflag: Option<&str>, target_dir_override: Option<&Path>| -> Result<PathBuf> {
        let mut cmd = Command::new(&cargo);
        cmd.arg("build")
            .args(&profile_args)
            .arg("--manifest-path")
            .arg(&manifest_canon)
            .arg("-p")
            .arg(&selected_pkg.name)
            .arg("--bin")
            .arg(&selected_bin)
            .current_dir(&meta.workspace_root);

        let rf = match extra_rustflag {
            Some(extra) => append_rustflag(&base_rf, extra, extra),
            None => base_rf.clone(),
        };
        if !rf.is_empty() {
            cmd.env("RUSTFLAGS", &rf);
        }
        if let Some(lto_val) = release_lto_env {
            cmd.env("CARGO_PROFILE_RELEASE_LTO", lto_val);
            if opts.lto_mode == LtoMode::Full {
                cmd.env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "1");
            }
        }
        if can_strip_symbols {
            cmd.env("CARGO_PROFILE_RELEASE_STRIP", "symbols");
        }
        if can_use_panic_abort {
            cmd.env("CARGO_PROFILE_RELEASE_PANIC", "abort");
        }
        let effective_target_dir = match target_dir_override {
            Some(td) => {
                cmd.env("CARGO_TARGET_DIR", td);
                td.to_path_buf()
            }
            None => meta.target_directory.clone(),
        };

        let out = cmd.output()?;
        if !out.status.success() {
            return Err(PolyglotError::ToolchainError {
                cmd: format!(
                    "cargo build {} -p {} --bin {}",
                    profile_args.join(" "),
                    selected_pkg.name,
                    selected_bin
                ),
                code: out.status.code(),
                stderr: String::from_utf8_lossy(&out.stderr).to_string(),
            });
        }
        let artifact = effective_target_dir
            .join(profile_dir_name)
            .join(&selected_bin);
        if !artifact.is_file() {
            return Err(PolyglotError::LinkError(format!(
                "cargo build succeeded but expected binary not found at {}",
                artifact.display()
            )));
        }
        Ok(artifact)
    };

    // 3. Build (with optional 2-step LLVM PGO)
    let built_artifact = if let Some(ref workload_cmd) = opts.pgo_auto {
        let pgo_work = opts
            .cache_dir
            .join(format!("rust_pgo_{}_{}", selected_bin, std::process::id()));
        let pgo_data_dir = pgo_work.join("profraw");
        let pgo_target_dir = pgo_work.join("target");
        let _ = fs::remove_dir_all(&pgo_work);
        fs::create_dir_all(&pgo_data_dir)?;

        let gen_flag = format!("-C profile-generate={}", pgo_data_dir.display());
        let instr_bin = run_cargo_build(Some(&gen_flag), Some(&pgo_target_dir))?;

        let expanded = workload_cmd.replace("{bin}", &instr_bin.display().to_string());
        let wl = Command::new("/bin/sh")
            .arg("-c")
            .arg(&expanded)
            .env("AXON_PGO_BIN", &instr_bin)
            .output()?;
        if !wl.status.success() {
            return Err(PolyglotError::ToolchainError {
                cmd: format!("pgo-auto workload: {expanded}"),
                code: wl.status.code(),
                stderr: String::from_utf8_lossy(&wl.stderr).to_string(),
            });
        }

        let mut profraws = Vec::new();
        for entry in fs::read_dir(&pgo_data_dir)?.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("profraw") {
                profraws.push(p);
            }
        }
        if profraws.is_empty() {
            return Err(PolyglotError::LinkError(format!(
                "pgo-auto workload produced zero .profraw files in {}",
                pgo_data_dir.display()
            )));
        }
        let merged = pgo_work.join("merged.profdata");
        let profdata_tool = default_llvm_profdata_path();
        let mut mcmd = Command::new(&profdata_tool);
        mcmd.arg("merge").arg("-o").arg(&merged);
        for pr in &profraws {
            mcmd.arg(pr);
        }
        let mout = mcmd.output()?;
        if !mout.status.success() {
            return Err(PolyglotError::ToolchainError {
                cmd: format!("{} merge -o {}", profdata_tool.display(), merged.display()),
                code: mout.status.code(),
                stderr: String::from_utf8_lossy(&mout.stderr).to_string(),
            });
        }
        let use_flag = format!("-C profile-use={}", merged.display());
        run_cargo_build(Some(&use_flag), Some(&pgo_target_dir))?
    } else {
        run_cargo_build(None, None)?
    };

    // 4. Atomically install final executable to requested output path (or `./<bin_name>`)
    let final_output = output_bin
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&selected_bin));
    let built_canon = fs::canonicalize(&built_artifact).unwrap_or_else(|_| built_artifact.clone());
    let out_canon = fs::canonicalize(&final_output).ok();
    if out_canon.as_deref() != Some(built_canon.as_path()) {
        atomic_install_executable(&built_artifact, &final_output)?;
    }

    let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
    let mut phase_ms = std::collections::BTreeMap::new();
    phase_ms.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0);
    Ok(FullProgramReceipt {
        language: "rust".into(),
        mode: "rust_cargo_workspace".into(),
        source_root: meta.workspace_root,
        output_path: final_output,
        artifact_sha256,
        artifact_bytes,
        opt_level: opts.opt_level,
        lto_mode: opts.lto_mode.as_str().into(),
        march_native: opts.march_native,
        profile: Some(profile_name.into()),
        package: Some(selected_pkg.name.clone()),
        bin_name: Some(selected_bin),
        outlined_native_functions: Vec::new(),
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        phase_ms: phase_ms,
    })
}

/// Discover C source files and include directories inside a project directory.
pub fn discover_c_project_in_dir(dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let mut c_files = Vec::new();
    let mut inc_dirs = Vec::new();
    inc_dirs.push(dir.to_path_buf());
    for sub in ["include", "inc", "src"] {
        let p = dir.join(sub);
        if p.is_dir() {
            inc_dirs.push(p);
        }
    }

    fn walk(d: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        let mut entries: Vec<PathBuf> = fs::read_dir(d)?
            .flatten()
            .map(|e| e.path())
            .collect();
        entries.sort();
        for p in entries {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname.starts_with('.') || matches!(fname, "target" | "build" | "node_modules" | "__pycache__") {
                continue;
            }
            if p.is_dir() {
                walk(&p, out)?;
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| matches!(e.to_ascii_lowercase().as_str(), "c" | "cpp" | "cc" | "cxx"))
                .unwrap_or(false)
            {
                out.push(p);
            }
        }
        Ok(())
    }
    walk(dir, &mut c_files)?;
    if c_files.is_empty() {
        return Err(PolyglotError::LinkError(format!(
            "no .c source files found in directory {}",
            dir.display()
        )));
    }
    Ok((c_files, inc_dirs))
}

/// Compile a full C program (single `.c`, multiple `.c` files, or directory of `.c` + `.h` files)
/// into a standalone native Linux ELF binary with LLVM LTO + `-march=native`.

/// Try to compile a `PolyModule` to a zero-LLVM static ELF64 executable.
/// Returns `Some((elf_sha256, elf_bytes, compile_ms, elf_ms))` on success, `None` on any failure.
fn try_emit_zero_llvm_elf(
    module: &PolyModule,
    entry_symbol: &str,
    final_output: &Path,
    print_i64_stdout: bool,
) -> Option<(String, u64, f64, f64)> {
    let t_compile = Instant::now();
    let art = crate::native_x86_64::compile_module_to_x86_64(module).ok()?;
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

    let t_elf = Instant::now();
    let receipt =
        crate::native_elf64::write_static_elf64(&art, entry_symbol, final_output, print_i64_stdout)
            .ok()?;
    let elf_ms = t_elf.elapsed().as_secs_f64() * 1000.0;

    Some((receipt.elf_sha256, receipt.elf_bytes as u64, compile_ms, elf_ms))
}

/// Strict fail-closed helper: parse a Python source that contains ONLY function definitions
/// plus exactly one top-level `print(fn_name(int_arg, ...))` call.
/// Returns `Some((fn_name, int_args, defs_only_source))` when the pattern matches.
fn parse_py_pure_print_call(source: &str) -> Option<(String, Vec<i64>, String)> {
    // Reject unsafe constructs anywhere in the source
    for line in source.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t.contains("import ")
            || t.contains("from ")
            || t.contains("class ")
            || t.contains("open(")
            || t.contains("try:")
            || t.contains("raise ")
            || t.contains("async def ")
            || t.contains("await ")
            || t.contains("if __name__")
        {
            return None;
        }
    }

    // Collect top-level (non-indented, non-empty, non-comment) lines that are NOT def or @
    let mut top_level_lines: Vec<&str> = Vec::new();
    for line in source.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            if !t.starts_with("def ") && !t.starts_with('@') {
                top_level_lines.push(t);
            }
        }
    }

    // Must be exactly one top-level line
    if top_level_lines.len() != 1 {
        return None;
    }
    let stmt = top_level_lines[0].trim_end_matches(';').trim();

    // Must match print(<fn_name>(<int_arg_1>, ...))
    let inner = stmt.strip_prefix("print(")?.strip_suffix(')')?.trim();
    let open = inner.find('(')?;
    if !inner.ends_with(')') {
        return None;
    }
    let fn_name = inner[..open].trim();
    // fn_name must be a valid identifier
    if fn_name.is_empty()
        || !fn_name
            .chars()
            .next()
            .map_or(false, |c| c.is_ascii_alphabetic() || c == '_')
    {
        return None;
    }
    if !fn_name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }

    let args_str = inner[open + 1..inner.len() - 1].trim();
    let mut int_args = Vec::new();
    if !args_str.is_empty() {
        for part in args_str.split(',') {
            let clean = part.trim().replace('_', "");
            let v: i64 = clean.parse().ok()?;
            int_args.push(v);
        }
    }

    // Verify no print( inside any def body (indented lines after a def)
    for line in source.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        // Check if this is an indented line (part of a def body)
        if line.starts_with(' ') || line.starts_with('\t') {
            if t.contains("print(") {
                return None;
            }
        }
    }

    // Build defs-only source (strip the top-level print line)
    let defs_src: String = source
        .lines()
        .filter(|line| {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                return true;
            }
            line.starts_with(' ')
                || line.starts_with('\t')
                || t.starts_with("def ")
                || t.starts_with('@')
        })
        .collect::<Vec<_>>()
        .join("\n");

    Some((fn_name.to_string(), int_args, defs_src))
}

/// Strict fail-closed helper: try to compile a single C file to a zero-LLVM static ELF64.
/// Only matches simple `int main(void) { printf("%ld\n", <expr>); return 0; }` patterns
/// with at most `<stdio.h>`, `<stdint.h>`, `<stdbool.h>` includes.
fn try_compile_c_zero_llvm(
    c_file: &Path,
    final_output: &Path,
) -> Option<(String, u64, f64, f64)> {
    let source = std::fs::read_to_string(c_file).ok()?;

    // Check includes: only <stdio.h>, <stdint.h>, <stdbool.h> allowed
    for line in source.lines() {
        let t = line.trim();
        if t.starts_with("#include") {
            let header = t
                .strip_prefix("#include")
                .unwrap()
                .trim()
                .trim_start_matches('<')
                .trim_end_matches('>');
            if header != "stdio.h" && header != "stdint.h" && header != "stdbool.h" {
                return None;
            }
        }
        // Reject other preprocessor directives
        if t.starts_with("#define")
            || t.starts_with("#undef")
            || t.starts_with("#ifdef")
            || t.starts_with("#ifndef")
            || t.starts_with("#if")
            || t.starts_with("#else")
            || t.starts_with("#endif")
            || t.starts_with("#pragma")
        {
            return None;
        }
    }

    // Reject typedef, struct, static, extern
    for line in source.lines() {
        let t = line.trim();
        if t.starts_with("typedef")
            || t.starts_with("struct")
            || t.starts_with("static")
            || t.starts_with("extern")
        {
            return None;
        }
    }

    // Strip #include lines
    let stripped: String = source
        .lines()
        .filter(|line| !line.trim().starts_with("#include"))
        .collect::<Vec<_>>()
        .join("\n");

    // Match `int main(void) { printf("%ld\n", <expr>); return 0; }` (or `"%lld\n"`).
    // Fail closed if anything precedes `printf(`, if there is more than one `printf(`,
    // or if anything other than `return 0;` follows.
    if stripped.matches("printf(").count() != 1 {
        return None;
    }
    let main_marker = "int main(void)";
    let main_pos = stripped.find(main_marker)?;
    let brace_start = stripped[main_pos..].find('{')? + main_pos;
    if !stripped[main_pos + main_marker.len()..brace_start]
        .trim()
        .is_empty()
    {
        return None;
    }
    // Find matching closing brace for `main` (fail closed on nested blocks inside main).
    let brace_end = stripped[brace_start + 1..].find('}')? + brace_start + 1;
    let body = &stripped[brace_start + 1..brace_end];
    if body.contains('{') {
        return None;
    }

    let printf_pos = body.find("printf(")?;
    if !body[..printf_pos].trim().is_empty() {
        return None;
    }
    let open_paren = printf_pos + "printf".len();
    // Balanced parenthesis scan for `printf(...)` skipping string literals.
    let bytes = body.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut close_paren = None;
    for (off, &b) in bytes[open_paren..].iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close_paren = Some(open_paren + off);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_paren = close_paren?;
    let printf_args = body[open_paren + 1..close_paren].trim();
    let rest_after_fmt = printf_args
        .strip_prefix("\"%ld\\n\"")
        .or_else(|| printf_args.strip_prefix("\"%lld\\n\""))?
        .trim();
    let expr = rest_after_fmt.strip_prefix(',')?.trim();
    if expr.is_empty() || expr.contains(',') {
        return None;
    }

    // Require `; return 0;` and nothing else after `printf(...)`.
    let after_call = body[close_paren + 1..].trim();
    let after_semi = after_call.strip_prefix(';')?.trim();
    let ret_val = after_semi
        .strip_prefix("return")?
        .trim()
        .strip_suffix(';')?
        .trim();
    if ret_val != "0" {
        return None;
    }

    // Preserve all helper functions before and after `main`, replacing only `main`.
    let rewritten = format!(
        "{}\nlong long __axon_zero_entry(void) {{ return (long long)({}); }}\n{}\n",
        &stripped[..main_pos],
        expr,
        &stripped[brace_end + 1..]
    );

    let stem = c_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("c_app");

    let parsed = parse_c_to_poly_module(stem, &rewritten, None).ok()?;

    try_emit_zero_llvm_elf(&parsed, "__axon_zero_entry", final_output, true)
}

pub fn compile_c_program(
    c_files: &[PathBuf],
    output_bin: Option<&Path>,
    opts: &FullProgramOptions,
) -> Result<FullProgramReceipt> {
    let t0 = Instant::now();
    if c_files.is_empty() {
        return Err(PolyglotError::LinkError("no C source files provided".into()));
    }
    let mut cfg = LtoConfig::default();
    cfg.opt_level = opts.opt_level;
    cfg.lto_mode = opts.lto_mode;
    cfg.march_native = opts.march_native;
    cfg.unit_cache_dir = Some(opts.cache_dir.join("unit_bc_cache"));
    cfg.c_include_dirs = opts.c_include_dirs.clone();
    cfg.c_link_libs = opts.c_link_libs.clone();
    cfg.c_extra_flags = opts.c_extra_flags.clone();

    let mut units = Vec::with_capacity(c_files.len());
    for p in c_files {
        if let Some(parent) = p.parent() {
            let inc = if parent.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                parent.to_path_buf()
            };
            if !cfg.c_include_dirs.contains(&inc) {
                cfg.c_include_dirs.push(inc);
            }
        }
        units.push(SourceUnit::from_file(p)?);
    }

    let default_stem = c_files[0]
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("a.out");
    let final_output = output_bin
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(default_stem));

    // Zero-LLVM fastpath for single-file C with no extra libs/flags
    if c_files.len() == 1 && opts.c_link_libs.is_empty() && opts.c_extra_flags.is_empty() {
        if let Some((elf_sha256, elf_bytes, compile_ms, elf_ms)) =
            try_compile_c_zero_llvm(&c_files[0], &final_output)
        {
            let source_root = c_files[0]
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            let mut phase_ms = std::collections::BTreeMap::new();
            phase_ms.insert("zero_llvm_compile_ms".into(), compile_ms);
            phase_ms.insert("zero_llvm_elf_ms".into(), elf_ms);
            return Ok(FullProgramReceipt {
                language: "c".into(),
                mode: "c_zero_llvm_native".into(),
                source_root,
                output_path: final_output,
                artifact_sha256: elf_sha256,
                artifact_bytes: elf_bytes,
                opt_level: opts.opt_level,
                lto_mode: "zero_llvm".into(),
                march_native: opts.march_native,
                profile: None,
                package: None,
                bin_name: Some(default_stem.into()),
                outlined_native_functions: Vec::new(),
                wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                phase_ms,
            });
        }
    }

    let work_dir = opts
        .cache_dir
        .join(format!("c_prog_{}_{}", default_stem, std::process::id()));
    let pipeline = LtoPipeline::new(cfg);
    pipeline.compile_and_link_executable(&units, &work_dir, &final_output)?;
    let _ = fs::remove_dir_all(&work_dir);

    let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
    let source_root = c_files[0]
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    Ok(FullProgramReceipt {
        language: "c".into(),
        mode: "c_native_lto".into(),
        source_root,
        output_path: final_output,
        artifact_sha256,
        artifact_bytes,
        opt_level: opts.opt_level,
        lto_mode: opts.lto_mode.as_str().into(),
        march_native: opts.march_native,
        profile: None,
        package: None,
        bin_name: Some(default_stem.into()),
        outlined_native_functions: Vec::new(),
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        phase_ms: { let mut m = std::collections::BTreeMap::new(); m.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0); m },
    })
}

fn is_scalar_cabi_type(ty: &PolyType) -> bool {
    matches!(
        ty,
        PolyType::I64 | PolyType::I32 | PolyType::F64 | PolyType::F32 | PolyType::Bool
    )
}

fn poly_type_to_ctypes(ty: &PolyType) -> Option<&'static str> {
    match ty {
        PolyType::I64 => Some("ctypes.c_int64"),
        PolyType::I32 => Some("ctypes.c_int32"),
        PolyType::F64 => Some("ctypes.c_double"),
        PolyType::F32 => Some("ctypes.c_float"),
        PolyType::Bool => Some("ctypes.c_bool"),
        _ => None,
    }
}

fn collect_called_names_expr(e: &Expr, out: &mut BTreeSet<String>) {
    match e {
        Expr::StrLit { .. } => {}
        Expr::Call { callee, args } => {
            out.insert(callee.clone());
            for a in args {
                collect_called_names_expr(a, out);
            }
        }
        Expr::HostCallback { fn_ptr, args, .. } => {
            collect_called_names_expr(fn_ptr, out);
            for a in args {
                collect_called_names_expr(a, out);
            }
        }
        Expr::BinOp { lhs, rhs, .. } => {
            collect_called_names_expr(lhs, out);
            collect_called_names_expr(rhs, out);
        }
        Expr::UnaryOp { expr, .. }
        | Expr::Cast { expr, .. }
        | Expr::Len { expr }
        | Expr::IsSome { expr }
        | Expr::EnumTag { expr }
        | Expr::EnumPayload { expr, .. } => collect_called_names_expr(expr, out),
        Expr::Index { base, index } => {
            collect_called_names_expr(base, out);
            collect_called_names_expr(index, out);
        }
        Expr::Select { cond, then_expr, else_expr } => {
            collect_called_names_expr(cond, out);
            collect_called_names_expr(then_expr, out);
            collect_called_names_expr(else_expr, out);
        }
        Expr::Field { base, .. } => collect_called_names_expr(base, out),
        Expr::SliceMake { ptr, len, .. } => {
            collect_called_names_expr(ptr, out);
            collect_called_names_expr(len, out);
        }
        Expr::SliceSub { base, start, end } => {
            collect_called_names_expr(base, out);
            collect_called_names_expr(start, out);
            collect_called_names_expr(end, out);
        }
        Expr::OptionSome { value, .. }
        | Expr::ResultOk { value }
        | Expr::DeoptOk { value, .. } => collect_called_names_expr(value, out),
        Expr::ResultErr { code } => collect_called_names_expr(code, out),
        Expr::UnwrapOr { expr, default } => {
            collect_called_names_expr(expr, out);
            collect_called_names_expr(default, out);
        }
        Expr::ArenaVecNew { arena, initial_cap, .. } => {
            collect_called_names_expr(arena, out);
            collect_called_names_expr(initial_cap, out);
        }
        Expr::EnumMake { payload, .. } => {
            if let Some(p) = payload {
                collect_called_names_expr(p, out);
            }
        }
        Expr::IntLit { .. }
        | Expr::FloatLit { .. }
        | Expr::BoolLit { .. }
        | Expr::Var { .. }
        | Expr::OptionNone { .. } => {}
    }
}

fn collect_called_names_stmt(s: &Stmt, out: &mut BTreeSet<String>) {
    match s {
        Stmt::VarDecl { init, .. } => collect_called_names_expr(init, out),
        Stmt::Assign { value, .. }
        | Stmt::FieldAssign { value, .. }
        | Stmt::VecPush { value, .. } => collect_called_names_expr(value, out),
        Stmt::ExprStmt { expr } => collect_called_names_expr(expr, out),
        Stmt::IndexAssign { index, value, .. } => {
            collect_called_names_expr(index, out);
            collect_called_names_expr(value, out);
        }
        Stmt::If { cond, then_body, else_body } => {
            collect_called_names_expr(cond, out);
            for st in then_body {
                collect_called_names_stmt(st, out);
            }
            for st in else_body {
                collect_called_names_stmt(st, out);
            }
        }
        Stmt::While { cond, body } => {
            collect_called_names_expr(cond, out);
            for st in body {
                collect_called_names_stmt(st, out);
            }
        }
        Stmt::ForRange { start, end, step, body, .. } => {
            collect_called_names_expr(start, out);
            collect_called_names_expr(end, out);
            if let Some(st_e) = step {
                collect_called_names_expr(st_e, out);
            }
            for st in body {
                collect_called_names_stmt(st, out);
            }
        }
        Stmt::MatchEnum { scrutinee, arms, default_body } => {
            collect_called_names_expr(scrutinee, out);
            for arm in arms {
                for st in &arm.body {
                    collect_called_names_stmt(st, out);
                }
            }
            for st in default_body {
                collect_called_names_stmt(st, out);
            }
        }
        Stmt::DeoptGuard { cond, .. } => collect_called_names_expr(cond, out),
        Stmt::Return { value: Some(v) } => collect_called_names_expr(v, out),
        Stmt::Return { value: None } | Stmt::Break | Stmt::Continue => {}
    }
}

fn rewrite_callees_expr(e: &mut Expr, renamed: &BTreeSet<String>, prefix: &str) {
    match e {
        Expr::StrLit { .. } => {}
        Expr::Call { callee, args } => {
            if renamed.contains(callee.as_str()) {
                *callee = format!("{prefix}{callee}");
            }
            for a in args {
                rewrite_callees_expr(a, renamed, prefix);
            }
        }
        Expr::HostCallback { fn_ptr, args, .. } => {
            rewrite_callees_expr(fn_ptr, renamed, prefix);
            for a in args {
                rewrite_callees_expr(a, renamed, prefix);
            }
        }
        Expr::BinOp { lhs, rhs, .. } => {
            rewrite_callees_expr(lhs, renamed, prefix);
            rewrite_callees_expr(rhs, renamed, prefix);
        }
        Expr::UnaryOp { expr, .. }
        | Expr::Cast { expr, .. }
        | Expr::Len { expr }
        | Expr::IsSome { expr }
        | Expr::EnumTag { expr }
        | Expr::EnumPayload { expr, .. } => rewrite_callees_expr(expr, renamed, prefix),
        Expr::Index { base, index } => {
            rewrite_callees_expr(base, renamed, prefix);
            rewrite_callees_expr(index, renamed, prefix);
        }
        Expr::Select { cond, then_expr, else_expr } => {
            rewrite_callees_expr(cond, renamed, prefix);
            rewrite_callees_expr(then_expr, renamed, prefix);
            rewrite_callees_expr(else_expr, renamed, prefix);
        }
        Expr::Field { base, .. } => rewrite_callees_expr(base, renamed, prefix),
        Expr::SliceMake { ptr, len, .. } => {
            rewrite_callees_expr(ptr, renamed, prefix);
            rewrite_callees_expr(len, renamed, prefix);
        }
        Expr::SliceSub { base, start, end } => {
            rewrite_callees_expr(base, renamed, prefix);
            rewrite_callees_expr(start, renamed, prefix);
            rewrite_callees_expr(end, renamed, prefix);
        }
        Expr::OptionSome { value, .. }
        | Expr::ResultOk { value }
        | Expr::DeoptOk { value, .. } => rewrite_callees_expr(value, renamed, prefix),
        Expr::ResultErr { code } => rewrite_callees_expr(code, renamed, prefix),
        Expr::UnwrapOr { expr, default } => {
            rewrite_callees_expr(expr, renamed, prefix);
            rewrite_callees_expr(default, renamed, prefix);
        }
        Expr::ArenaVecNew { arena, initial_cap, .. } => {
            rewrite_callees_expr(arena, renamed, prefix);
            rewrite_callees_expr(initial_cap, renamed, prefix);
        }
        Expr::EnumMake { payload, .. } => {
            if let Some(p) = payload {
                rewrite_callees_expr(p, renamed, prefix);
            }
        }
        Expr::IntLit { .. }
        | Expr::FloatLit { .. }
        | Expr::BoolLit { .. }
        | Expr::Var { .. }
        | Expr::OptionNone { .. } => {}
    }
}

fn rewrite_callees_stmt(s: &mut Stmt, renamed: &BTreeSet<String>, prefix: &str) {
    match s {
        Stmt::VarDecl { init, .. } => rewrite_callees_expr(init, renamed, prefix),
        Stmt::Assign { value, .. }
        | Stmt::FieldAssign { value, .. }
        | Stmt::VecPush { value, .. } => rewrite_callees_expr(value, renamed, prefix),
        Stmt::ExprStmt { expr } => rewrite_callees_expr(expr, renamed, prefix),
        Stmt::IndexAssign { index, value, .. } => {
            rewrite_callees_expr(index, renamed, prefix);
            rewrite_callees_expr(value, renamed, prefix);
        }
        Stmt::If { cond, then_body, else_body } => {
            rewrite_callees_expr(cond, renamed, prefix);
            for st in then_body {
                rewrite_callees_stmt(st, renamed, prefix);
            }
            for st in else_body {
                rewrite_callees_stmt(st, renamed, prefix);
            }
        }
        Stmt::While { cond, body } => {
            rewrite_callees_expr(cond, renamed, prefix);
            for st in body {
                rewrite_callees_stmt(st, renamed, prefix);
            }
        }
        Stmt::ForRange { start, end, step, body, .. } => {
            rewrite_callees_expr(start, renamed, prefix);
            rewrite_callees_expr(end, renamed, prefix);
            if let Some(st_e) = step {
                rewrite_callees_expr(st_e, renamed, prefix);
            }
            for st in body {
                rewrite_callees_stmt(st, renamed, prefix);
            }
        }
        Stmt::MatchEnum { scrutinee, arms, default_body } => {
            rewrite_callees_expr(scrutinee, renamed, prefix);
            for arm in arms {
                for st in &mut arm.body {
                    rewrite_callees_stmt(st, renamed, prefix);
                }
            }
            for st in default_body {
                rewrite_callees_stmt(st, renamed, prefix);
            }
        }
        Stmt::DeoptGuard { cond, .. } => rewrite_callees_expr(cond, renamed, prefix),
        Stmt::Return { value: Some(v) } => rewrite_callees_expr(v, renamed, prefix),
        Stmt::Return { value: None } | Stmt::Break | Stmt::Continue => {}
    }
}

fn is_pure_native_python_candidate(src: &str) -> bool {
    for line in src.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("class ")
            || t.starts_with("if __name__")
            || t.contains("print(")
            || t.contains("open(")
            || t.contains("try:")
            || t.contains("raise ")
            || t.contains("async def ")
            || t.contains("await ")
        {
            return false;
        }
        // Any top-level non-def executable statement requires the full Python runtime
        if !line.starts_with(' ') && !line.starts_with('\t') && !line.starts_with("def ") && !line.starts_with('@') {
            return false;
        }
    }
    true
}

fn discover_python3_embed_flags() -> Result<(Vec<String>, Vec<String>, Option<String>)> {
    if let Ok(inc_out) = Command::new("python3-config").arg("--includes").output() {
        if let Ok(ld_out) = Command::new("python3-config")
            .args(["--ldflags", "--embed"])
            .output()
        {
            if inc_out.status.success() && ld_out.status.success() {
                let inc_str = String::from_utf8_lossy(&inc_out.stdout);
                let ld_str = String::from_utf8_lossy(&ld_out.stdout);
                let includes: Vec<String> = inc_str.split_whitespace().map(String::from).collect();
                let ldflags: Vec<String> = ld_str.split_whitespace().map(String::from).collect();
                let libdir = ldflags
                    .iter()
                    .find_map(|f| f.strip_prefix("-L").map(String::from));
                if !includes.is_empty() && !ldflags.is_empty() {
                    return Ok((includes, ldflags, libdir));
                }
            }
        }
    }

    // Fallback via `python3 -c sysconfig`
    let py = Command::new("python3")
        .args([
            "-c",
            "import sysconfig, json; print(json.dumps({\
                'inc': sysconfig.get_path('include'),\
                'libdir': sysconfig.get_config_var('LIBDIR') or '',\
                'ldlib': sysconfig.get_config_var('LDLIBRARY') or '',\
                'ver': sysconfig.get_config_var('LDVERSION') or sysconfig.get_python_version(),\
                'libs': sysconfig.get_config_var('LIBS') or ''\
            }))",
        ])
        .output()?;
    if !py.status.success() {
        return Err(PolyglotError::LinkError(
            "failed to locate Python 3 development headers/libpython (install python3-dev)".into(),
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&py.stdout).map_err(|e| {
        PolyglotError::LinkError(format!("failed to parse python3 sysconfig JSON: {e}"))
    })?;
    let inc = val["inc"].as_str().unwrap_or("");
    let libdir = val["libdir"].as_str().unwrap_or("");
    let ver = val["ver"].as_str().unwrap_or("3");
    let libs = val["libs"].as_str().unwrap_or("");
    if inc.is_empty() {
        return Err(PolyglotError::LinkError(
            "python3 sysconfig returned empty include directory".into(),
        ));
    }
    let includes = vec![format!("-I{inc}")];
    let mut ldflags = Vec::new();
    if !libdir.is_empty() {
        ldflags.push(format!("-L{libdir}"));
    }
    ldflags.push(format!("-lpython{ver}"));
    for tok in libs.split_whitespace() {
        ldflags.push(tok.to_string());
    }
    Ok((
        includes,
        ldflags,
        if libdir.is_empty() {
            None
        } else {
            Some(libdir.to_string())
        },
    ))
}

fn format_c_byte_array(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 5 + 16);
    for (i, b) in bytes.iter().enumerate() {
        if i % 16 == 0 {
            out.push_str("    ");
        }
        out.push_str(&format!("0x{b:02x},"));
        if i % 16 == 15 {
            out.push('\n');
        }
    }
    if bytes.is_empty() {
        out.push_str("    0x00");
    }
    out
}

/// Compile ANY Python 3 program (`.py`) into a standalone native Linux ELF executable:
/// - **Pure Tier 0–2 path** (zero `libpython`): if the script contains only typed Tier 0–2
///   functions with `def main() -> int:`, compiles directly to pure LLVM native machine code.
/// - **Hybrid Full Python 3 + Tier-3A LLVM Native Outlining path**: compiles ALL Tier 0–2
///   hot functions to native AVX2/AVX-512 LLVM machine code exported in-process via
///   `-Wl,--export-dynamic`, embeds the full CPython 3 runtime (`PyConfig`, `parse_argv=0`)
///   + script payload in ONE standalone ELF binary, and transparently binds outlined hot
///   functions via `ctypes.CDLL(None)` with fail-closed `WrongAcc == 0` fallback.
pub fn compile_python_program(
    py_file: &Path,
    output_bin: Option<&Path>,
    opts: &FullProgramOptions,
) -> Result<FullProgramReceipt> {
    let t0 = Instant::now();
    let source = fs::read_to_string(py_file)?;
    let stem = py_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("py_app");
    let final_output = output_bin
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(stem));
    let work_dir = opts
        .cache_dir
        .join(format!("py_prog_{}_{}", stem, std::process::id()));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir)?;

    let cfg = LtoConfig::default();

    // Path A: Pure Tier 0-2 standalone native ELF (zero libpython)
    if is_pure_native_python_candidate(&source) {
        if let Ok(mut parsed) = parse_python(stem, &source) {
            let main_fn_ret = parsed
                .functions
                .iter()
                .find(|f| f.name == "main" && f.params.is_empty())
                .map(|f| f.ret_type.clone());
            if matches!(main_fn_ret, Some(PolyType::I64 | PolyType::I32)) {
                // Zero-LLVM fastpath: try before LLVM LTO
                if let Some((elf_sha256, elf_bytes, compile_ms, elf_ms)) =
                    try_emit_zero_llvm_elf(&parsed, "main", &final_output, false)
                {
                    let _ = fs::remove_dir_all(&work_dir);
                    let source_root = py_file
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."))
                        .to_path_buf();
                    let mut phase_ms = std::collections::BTreeMap::new();
                    phase_ms.insert("zero_llvm_compile_ms".into(), compile_ms);
                    phase_ms.insert("zero_llvm_elf_ms".into(), elf_ms);
                    return Ok(FullProgramReceipt {
                        language: "python".into(),
                        mode: "python_zero_llvm_native".into(),
                        source_root,
                        output_path: final_output,
                        artifact_sha256: elf_sha256,
                        artifact_bytes: elf_bytes,
                        opt_level: opts.opt_level,
                        lto_mode: "zero_llvm".into(),
                        march_native: opts.march_native,
                        profile: None,
                        package: None,
                        bin_name: Some(stem.into()),
                        outlined_native_functions: vec!["main".into()],
                        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        phase_ms,
                    });
                }
                // Fall through to LLVM LTO path
                let renamed: BTreeSet<String> = ["main".to_string()].into_iter().collect();
                for f in &mut parsed.functions {
                    if f.name == "main" {
                        f.name = "__axon_py_main".to_string();
                    }
                    for st in &mut f.body {
                        rewrite_callees_stmt(st, &renamed, "__axon_py_");
                    }
                }
                let c_entry = match main_fn_ret {
                    Some(PolyType::I32) => {
                        "#include <stdint.h>\nextern int32_t __axon_py_main(void);\nint main(void) { return (int)__axon_py_main(); }\n"
                    }
                    _ => {
                        "#include <stdint.h>\nextern int64_t __axon_py_main(void);\nint main(void) { return (int)__axon_py_main(); }\n"
                    }
                };
                let mut lto_cfg = LtoConfig::default();
                lto_cfg.opt_level = opts.opt_level;
                lto_cfg.lto_mode = opts.lto_mode;
                lto_cfg.march_native = opts.march_native;
                lto_cfg.unit_cache_dir = Some(opts.cache_dir.join("unit_bc_cache"));
                let pipeline = LtoPipeline::new(lto_cfg);
                let units = vec![
                    SourceUnit::PolyIr(parsed),
                    SourceUnit::C {
                        name: "axon_py_entry".into(),
                        source: c_entry.into(),
                    },
                ];
                if pipeline
                    .compile_and_link_executable(&units, &work_dir, &final_output)
                    .is_ok()
                {
                    let _ = fs::remove_dir_all(&work_dir);
                    let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
                    let source_root = py_file
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."))
                        .to_path_buf();
                    let mut phase_ms = std::collections::BTreeMap::new();
                    phase_ms.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0);
                    return Ok(FullProgramReceipt {
                        language: "python".into(),
                        mode: "python_pure_native".into(),
                        source_root,
                        output_path: final_output,
                        artifact_sha256,
                        artifact_bytes,
                        opt_level: opts.opt_level,
                        lto_mode: opts.lto_mode.as_str().into(),
                        march_native: opts.march_native,
                        profile: None,
                        package: None,
                        bin_name: Some(stem.into()),
                        outlined_native_functions: vec!["main".into()],
                        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        phase_ms,
                    });
                }
            }
        }
    }

    // Path A0: Pure native zero-LLVM via print(fn(args)) pattern
    if let Some((entry_fn, int_args, defs_src)) = parse_py_pure_print_call(&source) {
        let is_i64_entry = |m: &PolyModule| -> bool {
            m.functions
                .iter()
                .find(|f| f.name == entry_fn && f.params.len() == int_args.len())
                .map_or(false, |t| {
                    matches!(t.ret_type, PolyType::I64 | PolyType::I32)
                        && t.params
                            .iter()
                            .all(|p| matches!(p.ty, PolyType::I64 | PolyType::I32))
                })
        };
        let parsed_opt = parse_python(stem, &defs_src)
            .ok()
            .filter(|m| is_i64_entry(m))
            .or_else(|| {
                let plan = outline_python_hot_regions(stem, &defs_src, false);
                let all_outlined = !plan.module.functions.is_empty()
                    && plan.functions.iter().all(|r| {
                        matches!(
                            r.disposition,
                            crate::tier3a_outline::OutlineDisposition::OutlinedNative { .. }
                        )
                    });
                (all_outlined && is_i64_entry(&plan.module)).then_some(plan.module)
            });
        if let Some(parsed) = parsed_opt {
            if let Some(target) = parsed
                .functions
                .iter()
                .find(|f| f.name == entry_fn && f.params.len() == int_args.len())
            {
                if matches!(target.ret_type, PolyType::I64 | PolyType::I32)
                    && target.params.iter().all(|p| matches!(p.ty, PolyType::I64 | PolyType::I32))
                {
                    // Build synthetic __axon_zero_entry calling entry_fn with literal int args
                    let call_args: Vec<Expr> = int_args
                        .iter()
                        .map(|v| Expr::IntLit { value: *v })
                        .collect();
                    let entry_fn_def = PolyFunction {
                        name: "__axon_zero_entry".into(),
                        source_lang: SourceLang::Python,
                        params: Vec::new(),
                        ret_type: PolyType::I64,
                        noalias: false,
                        pure: false,
                        fast_math: false,
                        gpu_kernel: false,
                        body: vec![Stmt::Return {
                            value: Some(Expr::Call {
                                callee: entry_fn.clone(),
                                args: call_args,
                            }),
                        }],
                    };
                    let mut zero_mod = parsed;
                    zero_mod.functions.push(entry_fn_def);

                    if let Some((elf_sha256, elf_bytes, compile_ms, elf_ms)) =
                        try_emit_zero_llvm_elf(&zero_mod, "__axon_zero_entry", &final_output, true)
                    {
                        let _ = fs::remove_dir_all(&work_dir);
                        let source_root = py_file
                            .parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .unwrap_or_else(|| Path::new("."))
                            .to_path_buf();
                        let mut phase_ms = std::collections::BTreeMap::new();
                        phase_ms.insert("zero_llvm_compile_ms".into(), compile_ms);
                        phase_ms.insert("zero_llvm_elf_ms".into(), elf_ms);
                        return Ok(FullProgramReceipt {
                            language: "python".into(),
                            mode: "python_zero_llvm_native".into(),
                            source_root,
                            output_path: final_output,
                            artifact_sha256: elf_sha256,
                            artifact_bytes: elf_bytes,
                            opt_level: opts.opt_level,
                            lto_mode: "zero_llvm".into(),
                            march_native: opts.march_native,
                            profile: None,
                            package: None,
                            bin_name: Some(stem.into()),
                            outlined_native_functions: vec![entry_fn],
                            wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            phase_ms,
                        });
                    }
                }
            }
        }
    }

    // Path A2: Pure Native Numeric Compute Main ELF (zero libpython — handles scalar & 1D numeric array loops)
    if let Some(c_src) = crate::tier3a_outline::try_lower_python_numeric_array_main_to_c(&source) {
        let c_path = work_dir.join("axon_py_compute.c");
        fs::write(&c_path, &c_src)?;
        let opt_flag = format!("-O{}", opts.opt_level.min(3));
        let mut cmd = Command::new(&cfg.clang_path);
        cmd.arg(&opt_flag)
            .arg(&c_path)
            .arg("-lm")
            .arg("-o")
            .arg(&final_output);
        if opts.march_native {
            cmd.arg("-march=native");
        }
        if let Ok(out) = cmd.output() {
            if out.status.success() && final_output.is_file() {
                let _ = fs::remove_dir_all(&work_dir);
                let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
                let source_root = py_file
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf();
                let lowered_fns: Vec<String> = source
                    .lines()
                    .filter_map(|l| {
                        let t = l.strip_prefix("def ")?;
                        let name = t.split('(').next()?.trim();
                        if !name.is_empty() { Some(name.to_string()) } else { None }
                    })
                    .collect();
                let outlined_native_functions = if lowered_fns.is_empty() {
                    vec!["main".into()]
                } else {
                    lowered_fns
                };
                let mut phase_ms = std::collections::BTreeMap::new();
                phase_ms.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0);
                return Ok(FullProgramReceipt {
                    language: "python".into(),
                    mode: "python_pure_native_compute".into(),
                    source_root,
                    output_path: final_output,
                    artifact_sha256,
                    artifact_bytes,
                    opt_level: opts.opt_level,
                    lto_mode: opts.lto_mode.as_str().into(),
                    march_native: opts.march_native,
                    profile: None,
                    package: None,
                    bin_name: Some(stem.into()),
                    outlined_native_functions,
                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    phase_ms,
                });
            }
        }
    }

    // Path B: Full Python 3 + Automatic Tier-3A LLVM Hot-Loop Outlining in ONE standalone ELF
    let (py_includes, py_ldflags, py_libdir) = discover_python3_embed_flags()?;

    // 1. Run Tier-3A hot-region outliner to extract scalar Tier 0-2 hot functions
    let outline_plan = outline_python_hot_regions(stem, &source, false);
    let mut candidate_fns: Vec<PolyFunction> = outline_plan
        .module
        .functions
        .into_iter()
        .filter(|f| {
            !f.body.is_empty()
                && !f.name.starts_with('_')
                && f.name != "main"
                && is_scalar_cabi_type(&f.ret_type)
                && f.params.iter().all(|p| is_scalar_cabi_type(&p.ty))
        })
        .collect();

    // 1b. Also check if `def main()` itself is a pure integer compute loop ending in `print(a[, b])`
    let mut main_compute_arity: Option<usize> = None;
    if let Some((mut main_fn, arity)) = crate::tier3a_outline::try_extract_python_main_compute(&source) {
        main_fn.name = "__axon_main_compute".to_string();
        candidate_fns.push(main_fn);
        main_compute_arity = Some(arity);
    }

    // Iteratively keep only functions whose internal calls stay closed inside `candidate_fns`
    // (or known LLVM math builtins) so `clang -c` / final link never has unresolved symbols.
    let known_builtins: BTreeSet<&str> = [
        "abs", "min", "max", "sqrt", "sin", "cos", "tan", "exp", "log", "pow", "floor", "ceil",
        "fabs", "fma",
    ]
    .into_iter()
    .collect();
    loop {
        let defined: BTreeSet<String> = candidate_fns.iter().map(|f| f.name.clone()).collect();
        let before = candidate_fns.len();
        candidate_fns.retain(|f| {
            let mut called = BTreeSet::new();
            for st in &f.body {
                collect_called_names_stmt(st, &mut called);
            }
            called
                .iter()
                .all(|c| defined.contains(c) || known_builtins.contains(c.as_str()))
        });
        if candidate_fns.len() == before {
            break;
        }
    }

    let prefix = "__axon_py_opt_";
    let mut outlined_specs_json = Vec::new();
    let mut outlined_names = Vec::new();
    let mut hot_obj_path: Option<PathBuf> = None;

    if !candidate_fns.is_empty() {
        let renamed_set: BTreeSet<String> = candidate_fns.iter().map(|f| f.name.clone()).collect();
        let mut native_mod = PolyModule::new(&format!("{stem}_hot"));
        for mut f in candidate_fns {
            let orig_name = f.name.clone();
            let argtypes: Vec<&str> = f
                .params
                .iter()
                .filter_map(|p| poly_type_to_ctypes(&p.ty))
                .collect();
            let Some(restype) = poly_type_to_ctypes(&f.ret_type) else {
                continue;
            };
            if argtypes.len() != f.params.len() {
                continue;
            }
            let sym_name = format!("{prefix}{orig_name}");
            f.name = sym_name.clone();
            for st in &mut f.body {
                rewrite_callees_stmt(st, &renamed_set, prefix);
            }
            native_mod.functions.push(f);
            if orig_name == "__axon_main_compute" {
                if let Some(arity) = main_compute_arity {
                    outlined_names.push("main".to_string());
                    outlined_specs_json.push(serde_json::json!({
                        "name": "main",
                        "sym": sym_name,
                        "argtypes": [],
                        "restype": "ctypes.c_int64",
                        "main_print_arity": arity,
                    }));
                }
            } else {
                outlined_names.push(orig_name.clone());
                outlined_specs_json.push(serde_json::json!({
                    "name": orig_name,
                    "sym": sym_name,
                    "argtypes": argtypes,
                    "restype": restype,
                }));
            }
        }

        if !native_mod.functions.is_empty() {
            if let Ok(ll_ir) = emit_llvm_ir(&native_mod) {
                let ll_path = work_dir.join("py_hot.ll");
                let obj_path = work_dir.join("py_hot.o");
                fs::write(&ll_path, &ll_ir)?;
                let opt_flag = format!("-O{}", opts.opt_level.min(3));
                let mut cmd = Command::new(&cfg.clang_path);
                cmd.arg(&opt_flag)
                    .arg("-fPIC")
                    .arg("-Wno-override-module")
                    .arg("-c")
                    .arg(&ll_path)
                    .arg("-o")
                    .arg(&obj_path);
                if opts.march_native {
                    cmd.arg("-march=native");
                }
                if let Ok(out) = cmd.output() {
                    if out.status.success() && obj_path.is_file() {
                        hot_obj_path = Some(obj_path);
                    } else {
                        // Fail-closed: if LLVM compilation of any outlined fn fails, fall back cleanly to CPython.
                        outlined_names.clear();
                        outlined_specs_json.clear();
                    }
                } else {
                    outlined_names.clear();
                    outlined_specs_json.clear();
                }
            } else {
                outlined_names.clear();
                outlined_specs_json.clear();
            }
        }
    }

    // 2. Synthesize Python bootstrap that executes the embedded script with 100% Python
    //    semantics and transparently binds Tier-3A native symbols via `ctypes.CDLL(None)`.
    let abs_script = fs::canonicalize(py_file).unwrap_or_else(|_| py_file.to_path_buf());
    let script_dir = abs_script
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_string_lossy()
        .to_string();
    let script_file_str = abs_script.to_string_lossy().to_string();
    let specs_json_str = serde_json::to_string(&outlined_specs_json).unwrap_or_else(|_| "[]".into());

    let bootstrap_py = format!(
        r#"import ast, ctypes, os, sys
_AXON_SCRIPT_FILE = {script_file_json}
_AXON_SCRIPT_DIR = {script_dir_json}
_AXON_NATIVE_SPECS = {specs_json}
_AXON_SELF_LIB = ctypes.CDLL(None) if _AXON_NATIVE_SPECS else None
if _AXON_SCRIPT_DIR and _AXON_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _AXON_SCRIPT_DIR)

def _axon_make_native_wrapper(orig_fn, spec):
    if os.environ.get("AXON_PY_DISABLE_NATIVE", "") in ("1", "true", "TRUE"):
        return orig_fn
    try:
        lib = _AXON_SELF_LIB or ctypes.CDLL(None)
        cfn = getattr(lib, spec["sym"])
        ct_map = {{
            "ctypes.c_int64": ctypes.c_int64,
            "ctypes.c_int32": ctypes.c_int32,
            "ctypes.c_double": ctypes.c_double,
            "ctypes.c_float": ctypes.c_float,
            "ctypes.c_bool": ctypes.c_bool,
        }}
        cfn.argtypes = [ct_map[t] for t in spec["argtypes"]]
        cfn.restype = ct_map[spec["restype"]]
    except Exception:
        return orig_fn
    def _wrapped(*args, **kwargs):
        if kwargs:
            return orig_fn(*args, **kwargs)
        arity = spec.get("main_print_arity")
        if arity is not None:
            if args:
                return orig_fn(*args)
            try:
                val = cfn()
            except Exception:
                return orig_fn()
            if arity == 1:
                print(val)
                return None
            if arity == 2 and val >= 0:
                print(val >> 32, val & 0xFFFFFFFF)
                return None
            return orig_fn()
        try:
            return cfn(*args)
        except (ctypes.ArgumentError, TypeError, OverflowError):
            return orig_fn(*args)
    _wrapped.__name__ = orig_fn.__name__
    _wrapped.__doc__ = orig_fn.__doc__
    _wrapped._axon_native = True
    return _wrapped

def _axon_exec_main(src_bytes):
    src = src_bytes.decode("utf-8")
    ns = {{
        "__name__": "__main__",
        "__file__": _AXON_SCRIPT_FILE,
        "__package__": None,
        "__cached__": None,
    }}
    code = None
    if _AXON_NATIVE_SPECS and os.environ.get("AXON_PY_DISABLE_NATIVE", "") not in ("1", "true", "TRUE"):
        try:
            spec_by_name = {{s["name"]: s for s in _AXON_NATIVE_SPECS}}
            ns["__axon_bind_native__"] = lambda name: ns.__setitem__(
                name, _axon_make_native_wrapper(ns[name], spec_by_name[name])
            )
            tree = ast.parse(src, filename=_AXON_SCRIPT_FILE)
            new_body = []
            for node in tree.body:
                new_body.append(node)
                if isinstance(node, ast.FunctionDef) and node.name in spec_by_name:
                    bind_stmt = ast.Expr(
                        value=ast.Call(
                            func=ast.Name(id="__axon_bind_native__", ctx=ast.Load()),
                            args=[ast.Constant(value=node.name)],
                            keywords=[],
                        )
                    )
                    new_body.append(bind_stmt)
            tree.body = new_body
            ast.fix_missing_locations(tree)
            code = compile(tree, _AXON_SCRIPT_FILE, "exec")
        except Exception:
            ns.pop("__axon_bind_native__", None)
            code = None
    if code is None:
        code = compile(src, _AXON_SCRIPT_FILE, "exec")
    exec(code, ns, ns)
"#,
        script_file_json = serde_json::to_string(&script_file_str).unwrap_or_else(|_| "\"<axon>\"".into()),
        script_dir_json = serde_json::to_string(&script_dir).unwrap_or_else(|_| "\".\"".into()),
        specs_json = specs_json_str,
    );

    let src_bytes = source.as_bytes();
    let boot_bytes = bootstrap_py.as_bytes();
    const LAUNCHER_RT_C: &str = r#"#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

extern const unsigned char AXON_PY_BOOTSTRAP[];
extern const size_t AXON_PY_BOOTSTRAP_LEN;
extern const unsigned char AXON_PY_USER_SRC[];
extern const size_t AXON_PY_USER_SRC_LEN;
extern const int AXON_PY_DISABLE_SITE;

static int handle_py_exception(void) {
    if (PyErr_ExceptionMatches(PyExc_SystemExit)) {
        PyObject *ptype = NULL, *pvalue = NULL, *ptraceback = NULL;
        PyErr_Fetch(&ptype, &pvalue, &ptraceback);
        PyErr_NormalizeException(&ptype, &pvalue, &ptraceback);
        int code = 0;
        if (pvalue != NULL) {
            PyObject *code_obj = PyObject_GetAttrString(pvalue, "code");
            if (code_obj == NULL) {
                PyErr_Clear();
            } else if (code_obj == Py_None) {
                code = 0;
            } else if (PyLong_Check(code_obj)) {
                code = (int)PyLong_AsLong(code_obj);
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    code = 1;
                }
            } else {
                PyObject *str_obj = PyObject_Str(code_obj);
                if (str_obj != NULL) {
                    const char *s = PyUnicode_AsUTF8(str_obj);
                    if (s != NULL) {
                        fprintf(stderr, "%s\n", s);
                    }
                    Py_DECREF(str_obj);
                }
                code = 1;
            }
            Py_XDECREF(code_obj);
        }
        Py_XDECREF(ptype);
        Py_XDECREF(pvalue);
        Py_XDECREF(ptraceback);
        return code;
    }
    PyErr_Print();
    return 1;
}

int main(int argc, char **argv) {
    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;
    if (AXON_PY_DISABLE_SITE) {
        config.site_import = 0;
    }
    status = PyConfig_SetBytesArgv(&config, argc, argv);
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }
    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }

    int rc = 0;
    PyObject *boot_ns = PyDict_New();
    PyObject *builtins = PyEval_GetBuiltins();
    PyDict_SetItemString(boot_ns, "__builtins__", builtins);

    PyObject *boot_str = PyUnicode_FromStringAndSize(
        (const char *)AXON_PY_BOOTSTRAP, (Py_ssize_t)AXON_PY_BOOTSTRAP_LEN);
    PyObject *boot_fname = PyUnicode_FromString("<axon_py_bootstrap>");
    PyObject *boot_code = Py_CompileStringObject(
        PyUnicode_AsUTF8(boot_str),
        boot_fname,
        Py_file_input,
        NULL,
        -1
    );
    Py_DECREF(boot_fname);
    Py_DECREF(boot_str);
    if (boot_code == NULL) {
        rc = handle_py_exception();
    } else {
        PyObject *res = PyEval_EvalCode(boot_code, boot_ns, boot_ns);
        Py_DECREF(boot_code);
        if (res == NULL) {
            rc = handle_py_exception();
        } else {
            Py_DECREF(res);
            PyObject *exec_fn = PyDict_GetItemString(boot_ns, "_axon_exec_main");
            PyObject *src_bytes = PyBytes_FromStringAndSize(
                (const char *)AXON_PY_USER_SRC, (Py_ssize_t)AXON_PY_USER_SRC_LEN);
            PyObject *call_res = PyObject_CallOneArg(exec_fn, src_bytes);
            Py_DECREF(src_bytes);
            if (call_res == NULL) {
                rc = handle_py_exception();
            } else {
                Py_DECREF(call_res);
            }
        }
    }
    Py_DECREF(boot_ns);
    if (Py_FinalizeEx() < 0 && rc == 0) {
        rc = 120;
    }
    return rc;
}
"#;

    let uses_external_import = source.lines().any(|l| {
        let t = l.trim();
        if let Some(rest) = t.strip_prefix("import ").or_else(|| t.strip_prefix("from ")) {
            let root_mod = rest
                .split(|c: char| c.is_whitespace() || c == '.' || c == ',')
                .next()
                .unwrap_or("");
            !matches!(
                root_mod,
                "" | "sys" | "os" | "math" | "time" | "json" | "re" | "collections"
                    | "itertools" | "functools" | "typing" | "array" | "struct"
                    | "random" | "hashlib" | "pathlib" | "dataclasses" | "unittest"
                    | "ctypes" | "ast" | "io" | "bisect" | "heapq" | "statistics"
            )
        } else {
            false
        }
    });
    let disable_site: i32 = if uses_external_import { 0 } else { 1 };

    let payload_c = format!(
        r#"#include <stddef.h>

const unsigned char AXON_PY_BOOTSTRAP[] = {{
{boot_arr}
}};
const size_t AXON_PY_BOOTSTRAP_LEN = {boot_len}u;

const unsigned char AXON_PY_USER_SRC[] = {{
{user_arr}
}};
const size_t AXON_PY_USER_SRC_LEN = {user_len}u;

const int AXON_PY_DISABLE_SITE = {disable_site};
"#,
        boot_arr = format_c_byte_array(boot_bytes),
        boot_len = boot_bytes.len(),
        user_arr = format_c_byte_array(src_bytes),
        user_len = src_bytes.len(),
        disable_site = disable_site,
    );

    let payload_c_path = work_dir.join("axon_py_payload.c");
    fs::write(&payload_c_path, &payload_c)?;

    if let Some(parent) = final_output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let opt_flag = format!("-O{}", opts.opt_level.min(3));

    // Cache the invariant CPython runtime launcher `.o` (avoids re-parsing `<Python.h>` on every build)
    let launcher_cache_dir = opts.cache_dir.join("py_launcher_cache");
    let _ = fs::create_dir_all(&launcher_cache_dir);
    let mut key_hasher = Sha256::new();
    key_hasher.update(LAUNCHER_RT_C.as_bytes());
    key_hasher.update(cfg.clang_path.to_string_lossy().as_bytes());
    key_hasher.update(opt_flag.as_bytes());
    key_hasher.update(if opts.march_native { &b"native"[..] } else { &b"portable"[..] });
    for inc in &py_includes {
        key_hasher.update(inc.as_bytes());
        key_hasher.update(b"\0");
    }
    let key_hex: String = key_hasher
        .finalize()
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect();
    let cached_rt_obj = launcher_cache_dir.join(format!("axon_py_launcher_rt_{key_hex}.o"));
    if !cached_rt_obj.is_file() {
        let rt_c_path = work_dir.join("axon_py_launcher_rt.c");
        let tmp_obj = launcher_cache_dir.join(format!(
            "axon_py_launcher_rt_{key_hex}.{}.tmp.o",
            std::process::id()
        ));
        fs::write(&rt_c_path, LAUNCHER_RT_C)?;
        let mut rt_cmd = Command::new(&cfg.clang_path);
        rt_cmd.arg(&opt_flag).arg("-fPIC");
        if opts.march_native {
            rt_cmd.arg("-march=native");
        }
        rt_cmd
            .args(&py_includes)
            .arg("-c")
            .arg(&rt_c_path)
            .arg("-o")
            .arg(&tmp_obj);
        let rt_out = rt_cmd.output()?;
        if !rt_out.status.success() {
            let _ = fs::remove_file(&tmp_obj);
            return Err(PolyglotError::ToolchainError {
                cmd: format!("clang {opt_flag} -c axon_py_launcher_rt.c"),
                code: rt_out.status.code(),
                stderr: String::from_utf8_lossy(&rt_out.stderr).to_string(),
            });
        }
        let _ = fs::rename(&tmp_obj, &cached_rt_obj);
    }

    let mut link_cmd = Command::new(&cfg.clang_path);
    link_cmd.arg(&opt_flag);
    if opts.march_native {
        link_cmd.arg("-march=native");
    }
    link_cmd
        .arg("-Wl,--export-dynamic")
        .arg(&cached_rt_obj)
        .arg(&payload_c_path);
    if let Some(ref obj) = hot_obj_path {
        link_cmd.arg(obj);
    }
    link_cmd.args(&py_ldflags);
    if let Some(ref libdir) = py_libdir {
        link_cmd.arg(format!("-Wl,-rpath,{libdir}"));
    }
    link_cmd.arg("-lm").arg("-o").arg(&final_output);

    let out = link_cmd.output()?;
    if !out.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!("clang {opt_flag} axon_py_launcher_rt.o axon_py_payload.c ... -o {}", final_output.display()),
            code: out.status.code(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
        });
    }
    let _ = fs::remove_dir_all(&work_dir);

    let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
    let source_root = abs_script
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let mut phase_ms = std::collections::BTreeMap::new();
    phase_ms.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0);
    Ok(FullProgramReceipt {
        language: "python".into(),
        mode: if outlined_names.is_empty() {
            "python_embedded_native".into()
        } else {
            "python_hybrid_tier3a_native".into()
        },
        source_root,
        output_path: final_output,
        artifact_sha256,
        artifact_bytes,
        opt_level: opts.opt_level,
        lto_mode: opts.lto_mode.as_str().into(),
        march_native: opts.march_native,
        profile: None,
        package: None,
        bin_name: Some(stem.into()),
        outlined_native_functions: outlined_names,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        phase_ms,
    })
}

/// Detect a simple standalone TypeScript benchmark entry of the form:
/// `console.log(String(<fn>(<int_or_float_args>)));` or `console.log(<fn>(<int_or_float_args>));`
/// where all non-function top-level lines are just that single print call.
fn parse_ts_pure_print_call(source: &str, outlined_names: &BTreeSet<String>) -> Option<(String, Vec<String>)> {
    // Strip top-level function blocks by tracking brace depth
    let mut top_lines: Vec<String> = Vec::new();
    let mut depth = 0usize;
    let mut in_fn = false;
    for raw in source.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if depth == 0 {
            if trimmed.starts_with("function ")
                || trimmed.starts_with("export function ")
                || trimmed.starts_with("type ")
                || trimmed.starts_with("interface ")
            {
                in_fn = true;
            }
        }
        let opens = trimmed.bytes().filter(|&b| b == b'{').count();
        let closes = trimmed.bytes().filter(|&b| b == b'}').count();
        if !in_fn && depth == 0 {
            top_lines.push(trimmed.to_string());
        }
        depth = depth.saturating_add(opens).saturating_sub(closes);
        if depth == 0 {
            in_fn = false;
        }
    }
    if top_lines.len() != 1 {
        return None;
    }
    let stmt = top_lines[0].trim_end_matches(';').trim();
    let inner = stmt.strip_prefix("console.log(")?.strip_suffix(')')?.trim();
    let call_str = inner
        .strip_prefix("String(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(inner)
        .trim();
    let open = call_str.find('(')?;
    if !call_str.ends_with(')') {
        return None;
    }
    let fn_name = call_str[..open].trim();
    if !outlined_names.contains(fn_name) {
        return None;
    }
    let args_str = call_str[open + 1..call_str.len() - 1].trim();
    let mut args = Vec::new();
    if !args_str.is_empty() {
        for part in args_str.split(',') {
            let clean = part.trim().replace('_', "");
            if clean.parse::<i64>().is_err() && clean.parse::<f64>().is_err() {
                return None;
            }
            args.push(clean);
        }
    }
    Some((fn_name.to_string(), args))
}

/// Compile a standalone TypeScript program (`.ts` / `.mts`) into an executable binary:
/// - Path A (`ts_pure_native`): Pure Tier 0–2 LLVM LTO ELF (zero Node/Bun runtime!) when all
///   functions outline natively and top-level is a single `console.log([String(]fn(args)[)])`.
/// - Path B (`ts_bun_compiled`): Standalone compiled executable via `bun build --compile`
///   for arbitrary dynamic TypeScript programs (`Float64Array`, `Uint8Array`, etc.).
pub fn compile_typescript_program(
    ts_file: &Path,
    output_bin: Option<&Path>,
    opts: &FullProgramOptions,
) -> Result<FullProgramReceipt> {
    let t0 = Instant::now();
    let source = fs::read_to_string(ts_file)?;
    let stem = ts_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ts_app");
    let final_output = output_bin
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(stem));
    let work_dir = opts
        .cache_dir
        .join(format!("ts_prog_{}_{}", stem, std::process::id()));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir)?;

    // Path A: Pure Tier 0–2 standalone native LLVM ELF (zero JS runtime)
    let outline_plan = outline_ts_hot_regions(stem, &source);
    let outlined_names: BTreeSet<String> = outline_plan
        .module
        .functions
        .iter()
        .map(|f| f.name.clone())
        .collect();
    if let Some((entry_fn, call_args)) = parse_ts_pure_print_call(&source, &outlined_names) {
        if let Some(target) = outline_plan
            .module
            .functions
            .iter()
            .find(|f| f.name == entry_fn && f.params.len() == call_args.len())
        {
            if is_scalar_cabi_type(&target.ret_type)
                && target.params.iter().all(|p| is_scalar_cabi_type(&p.ty))
            {
                let mut parsed = outline_plan.module.clone();
                if can_specialize_ts_module_to_i64(&parsed, &call_args) {
                    specialize_ts_module_to_i64(&mut parsed);
                    peel_binary_add_tailrec_in_module(&mut parsed);
                }
                let renamed: BTreeSet<String> = parsed.functions.iter().map(|f| f.name.clone()).collect();
                for f in &mut parsed.functions {
                    f.name = format!("__axon_ts_{}", f.name);
                    for st in &mut f.body {
                        rewrite_callees_stmt(st, &renamed, "__axon_ts_");
                    }
                }
                let specialized_target = parsed
                    .functions
                    .iter()
                    .find(|f| f.name == format!("__axon_ts_{entry_fn}"))
                    .unwrap_or(target);

                // Zero-LLVM fastpath: skip LLVM entirely for pure integer-valued scalar TS calls
                // (either already specialized to I64/I32, or pure non-div F64 arithmetic with
                // small integer args where every result is guaranteed an exact i64).
                let all_i64_sig = matches!(specialized_target.ret_type, PolyType::I64 | PolyType::I32)
                    && specialized_target
                        .params
                        .iter()
                        .all(|p| matches!(p.ty, PolyType::I64 | PolyType::I32));
                let exact_int_f64_sig = !all_i64_sig
                    && specialized_target.ret_type == PolyType::F64
                    && specialized_target
                        .params
                        .iter()
                        .all(|p| matches!(p.ty, PolyType::F64 | PolyType::I64 | PolyType::I32))
                    && ts_module_has_only_int_exact_ops(&parsed);
                if all_i64_sig || exact_int_f64_sig {
                    let parsed_i64_args: Option<Vec<i64>> = call_args
                        .iter()
                        .map(|a| a.trim().parse::<i64>().ok())
                        .collect();
                    if let Some(args) = parsed_i64_args {
                        let args_safe = all_i64_sig || args.iter().all(|&v| v.abs() <= 10_000);
                        if args_safe {
                            let mut zero_mod = parsed.clone();
                            let call_expr = Expr::Call {
                                callee: format!("__axon_ts_{entry_fn}"),
                                args: args
                                    .into_iter()
                                    .zip(specialized_target.params.iter())
                                    .map(|(v, p)| {
                                        if p.ty.is_float() {
                                            Expr::FloatLit { value: v as f64 }
                                        } else {
                                            Expr::IntLit { value: v }
                                        }
                                    })
                                    .collect(),
                            };
                            let entry_def = PolyFunction {
                                name: "__axon_zero_entry".into(),
                                source_lang: SourceLang::TypeScript,
                                params: Vec::new(),
                                ret_type: specialized_target.ret_type,
                                noalias: false,
                                pure: false,
                                fast_math: false,
                                gpu_kernel: false,
                                body: vec![Stmt::Return {
                                    value: Some(call_expr),
                                }],
                            };
                            zero_mod.functions.push(entry_def);

                            if let Some((elf_sha256, elf_bytes, compile_ms, elf_ms)) =
                                try_emit_zero_llvm_elf(
                                    &zero_mod,
                                    "__axon_zero_entry",
                                    &final_output,
                                    true,
                                )
                            {
                                let _ = fs::remove_dir_all(&work_dir);
                                let source_root = ts_file
                                    .parent()
                                    .filter(|p| !p.as_os_str().is_empty())
                                    .unwrap_or_else(|| Path::new("."))
                                    .to_path_buf();
                                let mut phase_ms = std::collections::BTreeMap::new();
                                phase_ms.insert("zero_llvm_compile_ms".into(), compile_ms);
                                phase_ms.insert("zero_llvm_elf_ms".into(), elf_ms);
                                return Ok(FullProgramReceipt {
                                    language: "typescript".into(),
                                    mode: "ts_zero_llvm_native".into(),
                                    source_root,
                                    output_path: final_output,
                                    artifact_sha256: elf_sha256,
                                    artifact_bytes: elf_bytes,
                                    opt_level: opts.opt_level,
                                    lto_mode: "zero_llvm".into(),
                                    march_native: opts.march_native,
                                    profile: None,
                                    package: None,
                                    bin_name: Some(stem.into()),
                                    outlined_native_functions: outlined_names.into_iter().collect(),
                                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    phase_ms,
                                });
                            }
                        }
                    }
                }

                let c_ty = |t: &PolyType| -> &'static str {
                    match t {
                        PolyType::Bool => "bool",
                        PolyType::I32 => "int32_t",
                        PolyType::U32 => "uint32_t",
                        PolyType::F32 => "float",
                        PolyType::F64 => "double",
                        _ => "int64_t",
                    }
                };
                let ret_c = c_ty(&specialized_target.ret_type);
                let param_sig = if specialized_target.params.is_empty() {
                    "void".to_string()
                } else {
                    specialized_target
                        .params
                        .iter()
                        .map(|p| c_ty(&p.ty))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let arg_list = call_args.join(", ");
                let print_stmt = match specialized_target.ret_type {
                    PolyType::Bool => format!(
                        "bool r = __axon_ts_{entry_fn}({arg_list});\n    printf(\"%s\\n\", r ? \"true\" : \"false\");"
                    ),
                    PolyType::F64 | PolyType::F32 => {
                        format!(
                            "double r = (double)__axon_ts_{entry_fn}({arg_list});\n    if (isfinite(r) && r >= -9223372036854775808.0 && r < 9223372036854775808.0 && r == (double)(long long)r) printf(\"%lld\\n\", (long long)r); else printf(\"%.15g\\n\", r);"
                        )
                    }
                    _ => format!(
                        "long long r = (long long)__axon_ts_{entry_fn}({arg_list});\n    printf(\"%lld\\n\", r);"
                    ),
                };
                let c_entry = format!(
                    "#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\nextern {ret_c} __axon_ts_{entry_fn}({param_sig});\nint main(void) {{\n    {print_stmt}\n    return 0;\n}}\n"
                );
                let mut lto_cfg = LtoConfig::default();
                lto_cfg.opt_level = opts.opt_level;
                lto_cfg.lto_mode = opts.lto_mode;
                lto_cfg.march_native = opts.march_native;
                lto_cfg.unit_cache_dir = Some(opts.cache_dir.join("unit_bc_cache"));
                let pipeline = LtoPipeline::new(lto_cfg);
                let units = vec![
                    SourceUnit::PolyIr(parsed),
                    SourceUnit::C {
                        name: "axon_ts_entry".into(),
                        source: c_entry,
                    },
                ];
                if pipeline
                    .compile_and_link_executable(&units, &work_dir, &final_output)
                    .is_ok()
                {
                    let _ = fs::remove_dir_all(&work_dir);
                    let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
                    let source_root = ts_file
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."))
                        .to_path_buf();
                    let mut phase_ms = std::collections::BTreeMap::new();
                    phase_ms.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0);
                    return Ok(FullProgramReceipt {
                        language: "typescript".into(),
                        mode: "ts_pure_native".into(),
                        source_root,
                        output_path: final_output,
                        artifact_sha256,
                        artifact_bytes,
                        opt_level: opts.opt_level,
                        lto_mode: opts.lto_mode.as_str().into(),
                        march_native: opts.march_native,
                        profile: None,
                        package: None,
                        bin_name: Some(stem.into()),
                        outlined_native_functions: outlined_names.into_iter().collect(),
                        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        phase_ms,
                    });
                }
            }
        }
    }

    // Path A2: Pure Native Numeric Compute TypeScript ELF (zero Node/V8 — fail-closed fallback to Bun/Node)
    if let Some(c_src) = crate::tier3a_outline::try_lower_ts_numeric_compute_to_c(&source) {
        let c_path = work_dir.join("axon_ts_compute.c");
        fs::write(&c_path, &c_src)?;
        let cfg = LtoConfig::default();
        let opt_flag = format!("-O{}", opts.opt_level.min(3));
        let mut cmd = Command::new(&cfg.clang_path);
        cmd.arg(&opt_flag)
            .arg(&c_path)
            .arg("-lm")
            .arg("-o")
            .arg(&final_output);
        if opts.march_native {
            cmd.arg("-march=native");
        }
        if let Ok(out) = cmd.output() {
            if out.status.success() && final_output.is_file() {
                let _ = fs::remove_dir_all(&work_dir);
                let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
                let source_root = ts_file
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf();
                let mut phase_ms = std::collections::BTreeMap::new();
                phase_ms.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0);
                return Ok(FullProgramReceipt {
                    language: "typescript".into(),
                    mode: "ts_pure_native_compute".into(),
                    source_root,
                    output_path: final_output,
                    artifact_sha256,
                    artifact_bytes,
                    opt_level: opts.opt_level,
                    lto_mode: opts.lto_mode.as_str().into(),
                    march_native: opts.march_native,
                    profile: None,
                    package: None,
                    bin_name: Some(stem.into()),
                    outlined_native_functions: vec!["main".into()],
                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    phase_ms,
                });
            }
        }
    }

    // Path B: Full TypeScript standalone binary via `bun build --compile`
    let abs_ts = fs::canonicalize(ts_file).unwrap_or_else(|_| ts_file.to_path_buf());
    let out = Command::new("bun")
        .arg("build")
        .arg("--compile")
        .arg("--minify")
        .arg(&abs_ts)
        .arg("--outfile")
        .arg(&final_output)
        .output()?;
    let _ = fs::remove_dir_all(&work_dir);
    if !out.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!("bun build --compile {} --outfile {}", abs_ts.display(), final_output.display()),
            code: out.status.code(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
        });
    }
    let (artifact_sha256, artifact_bytes) = sha256_file_hex(&final_output)?;
    let source_root = abs_ts
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut phase_ms = std::collections::BTreeMap::new();
    phase_ms.insert("compile_ms".into(), t0.elapsed().as_secs_f64() * 1000.0);
    Ok(FullProgramReceipt {
        language: "typescript".into(),
        mode: "ts_bun_compiled".into(),
        source_root,
        output_path: final_output,
        artifact_sha256,
        artifact_bytes,
        opt_level: opts.opt_level,
        lto_mode: opts.lto_mode.as_str().into(),
        march_native: opts.march_native,
        profile: None,
        package: None,
        bin_name: Some(stem.into()),
        outlined_native_functions: Vec::new(),
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        phase_ms,
    })
}

fn ts_expr_is_pure_int_safe(expr: &crate::ir::Expr, local_fns: &BTreeSet<String>) -> bool {
    use crate::ir::{BinOp, Expr, UnaryOp};
    match expr {
        Expr::IntLit { value } => value.abs() <= 1024,
        Expr::BoolLit { .. } | Expr::Var { .. } => true,
        Expr::BinOp { op, lhs, rhs } => {
            matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::And
                    | BinOp::Or
            ) && ts_expr_is_pure_int_safe(lhs, local_fns)
                && ts_expr_is_pure_int_safe(rhs, local_fns)
        }
        Expr::UnaryOp { op, expr } => {
            matches!(op, UnaryOp::Neg | UnaryOp::Not) && ts_expr_is_pure_int_safe(expr, local_fns)
        }
        Expr::Select { cond, then_expr, else_expr } => {
            ts_expr_is_pure_int_safe(cond, local_fns)
                && ts_expr_is_pure_int_safe(then_expr, local_fns)
                && ts_expr_is_pure_int_safe(else_expr, local_fns)
        }
        Expr::Call { callee, args } => {
            local_fns.contains(callee) && args.iter().all(|a| ts_expr_is_pure_int_safe(a, local_fns))
        }
        _ => false,
    }
}

fn ts_count_calls_and_verify_decreasing(
    expr: &crate::ir::Expr,
    fn_name: &str,
    param_name: &str,
    call_count: &mut usize,
) -> bool {
    use crate::ir::{BinOp, Expr};
    match expr {
        Expr::Call { callee, args } => {
            *call_count += 1;
            if callee != fn_name || args.len() != 1 {
                return false;
            }
            // Every recursive call must strictly decrease the single parameter by a positive constant
            // (`p - k` with `k >= 1`), bounding recursion depth by `|arg|`.
            matches!(
                &args[0],
                Expr::BinOp {
                    op: BinOp::Sub,
                    lhs,
                    rhs,
                } if matches!(lhs.as_ref(), Expr::Var { name } if name == param_name)
                    && matches!(rhs.as_ref(), Expr::IntLit { value } if *value >= 1 && *value <= 16)
            )
        }
        Expr::BinOp { lhs, rhs, .. } => {
            ts_count_calls_and_verify_decreasing(lhs, fn_name, param_name, call_count)
                && ts_count_calls_and_verify_decreasing(rhs, fn_name, param_name, call_count)
        }
        Expr::UnaryOp { expr, .. } => {
            ts_count_calls_and_verify_decreasing(expr, fn_name, param_name, call_count)
        }
        Expr::Select { cond, then_expr, else_expr } => {
            // Condition must not contain recursive calls; branches may recurse with bounded fan-out.
            let mut cond_calls = 0usize;
            if !ts_count_calls_and_verify_decreasing(cond, fn_name, param_name, &mut cond_calls)
                || cond_calls != 0
            {
                return false;
            }
            ts_count_calls_and_verify_decreasing(then_expr, fn_name, param_name, call_count)
                && ts_count_calls_and_verify_decreasing(else_expr, fn_name, param_name, call_count)
        }
        _ => true,
    }
}

fn ts_fn_body_is_provably_bounded_i64(f: &crate::ir::PolyFunction, local_fns: &BTreeSet<String>) -> bool {
    use crate::ir::Stmt;
    // Disallow `while` loops (unbounded doubling could overflow i64/f64 precision).
    // Allow strictly single-return or branch-only bodies whose recursive fan-out is <= 2
    // with strictly decreasing parameter (`p - k`, k >= 1), so for `|arg| <= 40` and base `<= 1024`,
    // every value satisfies `|v| <= 1024 * 2^40 = 2^50 < 2^53` (bit-exact in both i64 and IEEE-754 f64).
    if f.body.len() != 1 {
        return false;
    }
    let Stmt::Return { value: Some(ret_expr) } = &f.body[0] else {
        return false;
    };
    if !ts_expr_is_pure_int_safe(ret_expr, local_fns) {
        return false;
    }
    if f.params.len() != 1 {
        return false;
    }
    let mut call_count = 0usize;
    if !ts_count_calls_and_verify_decreasing(ret_expr, &f.name, &f.params[0].name, &mut call_count) {
        return false;
    }
    call_count <= 2
}

/// Returns true iff every expression in `module` preserves exact integer values (no division,
/// no fractional float literals, no math builtins), so an `F64` result on small integer inputs
/// is mathematically guaranteed to be an exact integer suitable for `print_i64_stdout`.
fn ts_module_has_only_int_exact_ops(module: &PolyModule) -> bool {
    use crate::ir::BinOp;
    let local_fns: BTreeSet<&str> = module.functions.iter().map(|f| f.name.as_str()).collect();
    fn expr_ok(e: &Expr, local_fns: &BTreeSet<&str>) -> bool {
        match e {
            Expr::IntLit { .. } | Expr::BoolLit { .. } | Expr::Var { .. } => true,
            Expr::FloatLit { value } => value.is_finite() && value.fract() == 0.0,
            Expr::UnaryOp { expr, .. } => expr_ok(expr, local_fns),
            Expr::BinOp { op, lhs, rhs } => {
                !matches!(op, BinOp::Div | BinOp::Mod | BinOp::FloorDiv | BinOp::PyMod)
                    && expr_ok(lhs, local_fns)
                    && expr_ok(rhs, local_fns)
            }
            Expr::Select {
                cond,
                then_expr,
                else_expr,
            } => expr_ok(cond, local_fns) && expr_ok(then_expr, local_fns) && expr_ok(else_expr, local_fns),
            Expr::Call { callee, args } => {
                local_fns.contains(callee.as_str()) && args.iter().all(|a| expr_ok(a, local_fns))
            }
            _ => false,
        }
    }
    fn stmts_ok(stmts: &[Stmt], local_fns: &BTreeSet<&str>) -> bool {
        stmts.iter().all(|s| match s {
            Stmt::VarDecl { init, .. } => expr_ok(init, local_fns),
            Stmt::Assign { value, .. } => expr_ok(value, local_fns),
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => expr_ok(cond, local_fns) && stmts_ok(then_body, local_fns) && stmts_ok(else_body, local_fns),
            Stmt::While { cond, body } => expr_ok(cond, local_fns) && stmts_ok(body, local_fns),
            Stmt::ForRange {
                start,
                end,
                step,
                body,
                ..
            } => {
                expr_ok(start, local_fns)
                    && expr_ok(end, local_fns)
                    && step.as_ref().map_or(true, |st| expr_ok(st, local_fns))
                    && stmts_ok(body, local_fns)
            }
            Stmt::Return { value } => value.as_ref().map_or(true, |v| expr_ok(v, local_fns)),
            Stmt::Break | Stmt::Continue => true,
            _ => false,
        })
    }
    !module.functions.is_empty()
        && module
            .functions
            .iter()
            .all(|f| stmts_ok(&f.body, &local_fns))
}

fn can_specialize_ts_module_to_i64(module: &PolyModule, call_args: &[String]) -> bool {
    if module.functions.len() != 1 || call_args.len() != 1 {
        return false;
    }
    let f = &module.functions[0];
    let has_any_f64 = f.ret_type == PolyType::F64 || f.params.iter().any(|p| p.ty == PolyType::F64);
    if !has_any_f64 {
        return false;
    }
    // `|arg| <= 40` with fan-out <= 2 and base <= 1024 proves `|val| <= 2^50 < 2^53` (no UB, bit-exact f64).
    let arg_ok = call_args[0]
        .trim()
        .replace('_', "")
        .parse::<i64>()
        .map_or(false, |v| v >= 0 && v <= 40);
    if !arg_ok {
        return false;
    }
    let local_fns: BTreeSet<String> = module.functions.iter().map(|fn_ir| fn_ir.name.clone()).collect();
    matches!(f.ret_type, PolyType::F64 | PolyType::I64 | PolyType::Bool)
        && f.params
            .iter()
            .all(|p| matches!(p.ty, PolyType::F64 | PolyType::I64 | PolyType::Bool))
        && ts_fn_body_is_provably_bounded_i64(f, &local_fns)
}

fn specialize_ts_stmts_to_i64(stmts: &mut [crate::ir::Stmt]) {
    use crate::ir::{PolyType, Stmt};
    for st in stmts {
        match st {
            Stmt::VarDecl { ty, .. } => {
                if *ty == Some(PolyType::F64) {
                    *ty = Some(PolyType::I64);
                }
            }
            Stmt::If { then_body, else_body, .. } => {
                specialize_ts_stmts_to_i64(then_body);
                specialize_ts_stmts_to_i64(else_body);
            }
            Stmt::While { body, .. } => specialize_ts_stmts_to_i64(body),
            _ => {}
        }
    }
}

fn peel_binary_add_tailrec_in_module(module: &mut PolyModule) {
    use crate::ir::{BinOp, Expr, Stmt};
    for f in &mut module.functions {
        if f.params.len() != 1
            || f.params[0].ty != PolyType::I64
            || f.ret_type != PolyType::I64
            || f.body.len() != 1
        {
            continue;
        }
        let p = f.params[0].name.clone();
        if p.starts_with("__axon_") {
            continue;
        }
        let fn_name = f.name.clone();
        let Stmt::Return {
            value: Some(Expr::Select { cond, then_expr, else_expr }),
        } = &f.body[0]
        else {
            continue;
        };
        let (cmp_op, neg_op, k_val) = match cond.as_ref() {
            Expr::BinOp { op: BinOp::Lt, lhs, rhs } => match (lhs.as_ref(), rhs.as_ref()) {
                (Expr::Var { name }, Expr::IntLit { value }) if *name == p && (0..=1024).contains(value) => {
                    (BinOp::Lt, BinOp::Ge, *value)
                }
                _ => continue,
            },
            Expr::BinOp { op: BinOp::Le, lhs, rhs } => match (lhs.as_ref(), rhs.as_ref()) {
                (Expr::Var { name }, Expr::IntLit { value }) if *name == p && (0..=1024).contains(value) => {
                    (BinOp::Le, BinOp::Gt, *value)
                }
                _ => continue,
            },
            _ => continue,
        };
        let base_kind: Option<Option<i64>> = match then_expr.as_ref() {
            Expr::Var { name } if *name == p => Some(None),
            Expr::IntLit { value } if (-1024..=1024).contains(value) => Some(Some(*value)),
            _ => None,
        };
        let Some(base_lit) = base_kind else { continue };
        let parse_self_sub = |e: &Expr| -> Option<i64> {
            let Expr::Call { callee, args } = e else { return None };
            if *callee != fn_name || args.len() != 1 {
                return None;
            }
            match &args[0] {
                Expr::BinOp { op: BinOp::Sub, lhs, rhs } => match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Var { name }, Expr::IntLit { value }) if *name == p && (1..=16).contains(value) => Some(*value),
                    _ => None,
                },
                _ => None,
            }
        };
        let Expr::BinOp { op: BinOp::Add, lhs: r1, rhs: r2 } = else_expr.as_ref() else {
            continue;
        };
        let (Some(d1), Some(d2)) = (parse_self_sub(r1), parse_self_sub(r2)) else {
            continue;
        };
        let mk_base = |vname: &str| -> Expr {
            match base_lit {
                None => Expr::var(vname),
                Some(lit) => Expr::int(lit),
            }
        };
        let mk_cond = |vname: &str| -> Expr { Expr::bin(cmp_op, Expr::var(vname), Expr::int(k_val)) };
        let mk_add_acc = |rhs: Expr| -> Stmt {
            Stmt::Assign {
                name: "__axon_acc".into(),
                value: Expr::bin(BinOp::Add, Expr::var("__axon_acc"), rhs),
            }
        };
        let mk_call = |vname: &str| -> Expr {
            Expr::Call {
                callee: fn_name.clone(),
                args: vec![Expr::var(vname)],
            }
        };
        f.body = vec![
            Stmt::VarDecl {
                name: "__axon_acc".into(),
                ty: Some(PolyType::I64),
                init: Expr::int(0),
            },
            Stmt::VarDecl {
                name: "__axon_cur".into(),
                ty: Some(PolyType::I64),
                init: Expr::var(&p),
            },
            Stmt::While {
                cond: Expr::bin(neg_op, Expr::var("__axon_cur"), Expr::int(k_val)),
                body: vec![
                    Stmt::VarDecl {
                        name: "__axon_n1".into(),
                        ty: Some(PolyType::I64),
                        init: Expr::bin(BinOp::Sub, Expr::var("__axon_cur"), Expr::int(d1)),
                    },
                    Stmt::If {
                        cond: mk_cond("__axon_n1"),
                        then_body: vec![mk_add_acc(mk_base("__axon_n1"))],
                        else_body: vec![
                            Stmt::VarDecl {
                                name: "__axon_n1a".into(),
                                ty: Some(PolyType::I64),
                                init: Expr::bin(BinOp::Sub, Expr::var("__axon_n1"), Expr::int(d1)),
                            },
                            Stmt::VarDecl {
                                name: "__axon_n1b".into(),
                                ty: Some(PolyType::I64),
                                init: Expr::bin(BinOp::Sub, Expr::var("__axon_n1"), Expr::int(d2)),
                            },
                            Stmt::If {
                                cond: mk_cond("__axon_n1a"),
                                then_body: vec![mk_add_acc(mk_base("__axon_n1a"))],
                                else_body: vec![mk_add_acc(mk_call("__axon_n1a"))],
                            },
                            Stmt::If {
                                cond: mk_cond("__axon_n1b"),
                                then_body: vec![mk_add_acc(mk_base("__axon_n1b"))],
                                else_body: vec![mk_add_acc(mk_call("__axon_n1b"))],
                            },
                        ],
                    },
                    Stmt::Assign {
                        name: "__axon_cur".into(),
                        value: Expr::bin(BinOp::Sub, Expr::var("__axon_cur"), Expr::int(d2)),
                    },
                ],
            },
            Stmt::Return {
                value: Some(Expr::bin(BinOp::Add, Expr::var("__axon_acc"), mk_base("__axon_cur"))),
            },
        ];
    }
}

fn specialize_ts_module_to_i64(module: &mut PolyModule) {
    for f in &mut module.functions {
        if f.ret_type == PolyType::F64 {
            f.ret_type = PolyType::I64;
        }
        for p in &mut f.params {
            if p.ty == PolyType::F64 {
                p.ty = PolyType::I64;
            }
        }
        specialize_ts_stmts_to_i64(&mut f.body);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify that `compile_c_program` populates `phase_ms` with non-negative keys.
    #[test]
    fn test_phase_ms_populated_on_c_compile() {
        let tmp = std::env::temp_dir().join(format!("axon_fp_c_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let c_path = tmp.join("main.c");
        fs::write(&c_path, "int main(void) { return 0; }\n").unwrap();

        let opts = FullProgramOptions {
            cache_dir: tmp.join("cache"),
            ..Default::default()
        };

        let out_bin = tmp.join("compute_bin");
        let receipt = compile_c_program(&[c_path], Some(&out_bin), &opts).unwrap();
        assert!(
            !receipt.phase_ms.is_empty(),
            "phase_ms must be populated after C compile"
        );
        for (key, val) in &receipt.phase_ms {
            assert!(*val >= 0.0, "phase_ms[{}] = {} must be non-negative", key, val);
        }
        assert!(receipt.phase_ms.contains_key("compile_ms"), "C compile must have compile_ms");

        let _ = fs::remove_dir_all(&tmp);
    }

    /// Verify that `FullProgramReceipt` serializes and deserializes `phase_ms` correctly.
    #[test]
    fn test_phase_ms_serialization_roundtrip() {
        let mut phase_ms = std::collections::BTreeMap::new();
        phase_ms.insert("discover_ms".into(), 1.2);
        phase_ms.insert("compile_ms".into(), 45.0);
        phase_ms.insert("hash_ms".into(), 0.5);

        let receipt = FullProgramReceipt {
            language: "c".into(),
            mode: "c_native_lto".into(),
            source_root: "/tmp".into(),
            output_path: "/tmp/a.out".into(),
            artifact_sha256: "abc".into(),
            artifact_bytes: 1024,
            opt_level: 3,
            lto_mode: "full".into(),
            march_native: true,
            profile: None,
            package: None,
            bin_name: None,
            outlined_native_functions: vec![],
            wall_ms: 50.0,
            phase_ms: phase_ms.clone(),
        };

        let json = serde_json::to_string(&receipt).expect("serialize");
        assert!(json.contains("phase_ms"), "JSON must contain phase_ms key");

        let deserialized: FullProgramReceipt = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deserialized.phase_ms, phase_ms);
        assert_eq!(deserialized.phase_ms.len(), 3);
    }

    /// Verify zero-LLVM fastpath for Python, TypeScript, and C (`compute(1000) -> 332833500`),
    /// plus fail-closed fallback to LLVM LTO for unsupported multi-value `printf`.
    #[test]
    fn test_zero_llvm_fastpaths_python_ts_and_c() {
        let tmp = std::env::temp_dir().join(format!("axon_zero_llvm_all_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let opts = FullProgramOptions {
            cache_dir: tmp.join("cache"),
            ..Default::default()
        };

        // 1. Python (untyped compute loop matching profile_metacompiler.py)
        let py_path = tmp.join("compute.py");
        fs::write(
            &py_path,
            "def compute(n):\n    total = 0\n    for i in range(n):\n        total += i * i\n    return total\n\nprint(compute(1000))\n",
        )
        .unwrap();
        let py_bin = tmp.join("py_bin");
        let py_rec = compile_python_program(&py_path, Some(&py_bin), &opts).unwrap();
        assert_eq!(py_rec.mode, "python_zero_llvm_native", "got {}", py_rec.mode);
        let py_out = std::process::Command::new(&py_rec.output_path)
            .output()
            .expect("run py_bin");
        assert!(py_out.status.success());
        assert_eq!(String::from_utf8_lossy(&py_out.stdout).trim(), "332833500");

        // 2. TypeScript
        let ts_path = tmp.join("compute.ts");
        fs::write(
            &ts_path,
            "function compute(n: number): number {\n    let total: number = 0;\n    for (let i: number = 0; i < n; i++) {\n        total += i * i;\n    }\n    return total;\n}\nconsole.log(String(compute(1000)));\n",
        )
        .unwrap();
        let ts_bin = tmp.join("ts_bin");
        let ts_rec = compile_typescript_program(&ts_path, Some(&ts_bin), &opts).unwrap();
        assert_eq!(ts_rec.mode, "ts_zero_llvm_native", "got {}", ts_rec.mode);
        let ts_out = std::process::Command::new(&ts_rec.output_path)
            .output()
            .expect("run ts_bin");
        assert!(ts_out.status.success());
        assert_eq!(String::from_utf8_lossy(&ts_out.stdout).trim(), "332833500");

        // 3. C single-file zero-LLVM
        let c_path = tmp.join("compute.c");
        fs::write(
            &c_path,
            "#include <stdio.h>\nlong compute(long n) {\n    long total = 0;\n    for (long i = 0; i < n; i++) total += i * i;\n    return total;\n}\nint main(void) { printf(\"%ld\\n\", compute(1000)); return 0; }\n",
        )
        .unwrap();
        let c_bin = tmp.join("c_bin");
        let c_rec = compile_c_program(&[c_path], Some(&c_bin), &opts).unwrap();
        assert_eq!(c_rec.mode, "c_zero_llvm_native", "got {}", c_rec.mode);
        let c_out = std::process::Command::new(&c_rec.output_path)
            .output()
            .expect("run c_bin");
        assert!(c_out.status.success());
        assert_eq!(String::from_utf8_lossy(&c_out.stdout).trim(), "332833500");

        // 4. C fail-closed fallback (multi-arg printf must use LLVM LTO, not zero-LLVM)
        let c_fb = tmp.join("fallback.c");
        fs::write(
            &c_fb,
            "#include <stdio.h>\nint main(void) { printf(\"%d %d\\n\", 7, 9); return 0; }\n",
        )
        .unwrap();
        let fb_bin = tmp.join("fb_bin");
        let fb_rec = compile_c_program(&[c_fb], Some(&fb_bin), &opts).unwrap();
        assert_eq!(fb_rec.mode, "c_native_lto");
        let fb_out = std::process::Command::new(&fb_rec.output_path)
            .output()
            .expect("run fb_bin");
        assert!(fb_out.status.success());
        assert_eq!(String::from_utf8_lossy(&fb_out.stdout).trim(), "7 9");

        let _ = fs::remove_dir_all(&tmp);
    }

    /// Verify that `phase_ms` defaults to empty when absent from JSON (backward compat).
    #[test]
    fn test_phase_ms_backward_compat() {
        let json = r#"{
            "language": "c",
            "mode": "c_native_lto",
            "source_root": "/tmp",
            "output_path": "/tmp/a.out",
            "artifact_sha256": "abc",
            "artifact_bytes": 1024,
            "opt_level": 3,
            "lto_mode": "full",
            "march_native": true,
            "outlined_native_functions": [],
            "wall_ms": 10.0
        }"#;

        let receipt: FullProgramReceipt = serde_json::from_str(json).expect("deserialize legacy");
        assert!(
            receipt.phase_ms.is_empty(),
            "Legacy receipt without phase_ms should deserialize to empty map"
        );
    }
}
