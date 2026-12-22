use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::error::{PolyglotError, Result};
use crate::frontend_c::{compile_c_to_bitcode, parse_c_signatures};
use crate::frontend_python::parse_python;
use crate::frontend_rust::{
    compile_rust_to_bitcode, compile_rust_to_llvm21_bitcode, compile_rust_to_obj,
    parse_rust_signatures, synthesize_rust_cabi_trampolines,
};
use crate::frontend_ts::parse_typescript;
use crate::ir::PolyModule;
use crate::llvm_emit::emit_llvm_ir;

/// A single input compilation unit for `LtoPipeline`.
#[derive(Debug, Clone)]
pub enum SourceUnit {
    Python { name: String, source: String },
    TypeScript { name: String, source: String },
    C { name: String, source: String },
    Cpp { name: String, source: String },
    Go { name: String, source: String },
    GpuKernel { name: String, source: String },
    JvmClass { name: String, bytes: Vec<u8> },
    CilBytecode { name: String, bytes: Vec<u8> },
    Sql { name: String, source: String },
    Rust { name: String, source: String },
    PolyIr(PolyModule),
    Axon { name: String, source: String },
}

impl SourceUnit {
    /// Load a `SourceUnit` from disk based on file extension
    /// (`.py`, `.ts`, `.c`, `.cpp`/`.cc`/`.cxx`, `.go`, `.cu`/`.wgsl`, `.class`, `.cil`/`.il`, `.sql`, `.rs`, `.ax`, `.json`).
    pub fn from_file(path: &Path) -> Result<Self> {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module")
            .to_string();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ext == "class" {
            let bytes = fs::read(path)?;
            return Ok(SourceUnit::JvmClass { name, bytes });
        }
        if matches!(ext.as_str(), "cil" | "il" | "dll") {
            let bytes = fs::read(path)?;
            return Ok(SourceUnit::CilBytecode { name, bytes });
        }

        let source = fs::read_to_string(path)?;
        match ext.as_str() {
            "py" => Ok(SourceUnit::Python { name, source }),
            "ts" | "mts" | "js" => Ok(SourceUnit::TypeScript { name, source }),
            "c" => Ok(SourceUnit::C { name, source }),
            "cpp" | "cc" | "cxx" => Ok(SourceUnit::Cpp { name, source }),
            "go" => Ok(SourceUnit::Go { name, source }),
            "cu" | "wgsl" => Ok(SourceUnit::GpuKernel { name, source }),
            "sql" => Ok(SourceUnit::Sql { name, source }),
            "rs" => Ok(SourceUnit::Rust { name, source }),
            "json" => Ok(SourceUnit::PolyIr(PolyModule::from_json(&source)?)),
            "ax" => Ok(SourceUnit::Axon { name, source }),
            other => Err(PolyglotError::LinkError(format!(
                "unsupported source file extension '.{other}' for {}",
                path.display()
            ))),
        }
    }
}

/// Link-time optimization mode (`-flto=full` for peak release speed, `-flto=thin` for parallel
/// cached ThinLTO links, `none` for fastest incremental per-unit native `.o` dev rebuilds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LtoMode {
    #[default]
    Full,
    Thin,
    None,
}

impl LtoMode {
    pub fn as_clang_flag(self) -> &'static str {
        match self {
            LtoMode::Full => "-flto=full",
            LtoMode::Thin => "-flto=thin",
            LtoMode::None => "",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            LtoMode::Full => "full",
            LtoMode::Thin => "thin",
            LtoMode::None => "none",
        }
    }

    pub fn tag(self) -> u8 {
        match self {
            LtoMode::Full => 1,
            LtoMode::Thin => 2,
            LtoMode::None => 3,
        }
    }
}

/// Find host LLVM `llvm-profdata` tool for `--pgo-auto`.
pub fn default_llvm_profdata_path() -> PathBuf {
    for cand in [
        "/usr/lib/llvm-21/bin/llvm-profdata",
        "/usr/bin/llvm-profdata-21",
        "/usr/bin/llvm-profdata",
    ] {
        if Path::new(cand).exists() {
            return PathBuf::from(cand);
        }
    }
    PathBuf::from("llvm-profdata")
}

/// Configuration for the host LLVM/Clang/Rustc cross-language LTO toolchain.
#[derive(Debug, Clone)]
pub struct LtoConfig {
    pub clang_path: PathBuf,
    pub clangxx_path: PathBuf,
    pub rustc_path: PathBuf,
    pub objdump_path: PathBuf,
    pub nm_path: PathBuf,
    pub opt_level: u8,
    pub lto_mode: LtoMode,
    pub march_native: bool,
    pub verify_inlining: bool,
    /// Optional per-unit content-addressed `.bc`/`.o` cache directory for fast incremental rebuilds.
    pub unit_cache_dir: Option<PathBuf>,
    /// Optional LLVM PGO `.profdata` profile path passed via `-fprofile-use=<path>`.
    pub pgo_profile: Option<PathBuf>,
    /// Optional LLVM PGO instrumentation directory passed via `-fprofile-generate=<dir>`.
    pub pgo_generate_dir: Option<PathBuf>,
    /// Explicit Rust `--extern <crate>=<rlib_path>` mappings for Cargo-free external crate linking.
    pub rust_externs: Vec<(String, PathBuf)>,
    /// Shared `.rlib` pool directories scanned for `lib<crate>[-<hash>].rlib` (`-L dependency=<dir>`).
    pub rust_rlib_dirs: Vec<PathBuf>,
    /// Extra `-I <dir>` include search paths for C source units (auto-populated from C input parent dirs).
    pub c_include_dirs: Vec<PathBuf>,
    /// Extra `-l<lib>` libraries linked into C/polyglot executables (e.g. `z`, `sqlite3`).
    pub c_link_libs: Vec<String>,
    /// Extra raw compiler/linker flags for C units (e.g. `-DFOO=1`, `-L/path`).
    pub c_extra_flags: Vec<String>,
}

/// Discover prebuilt `.rlib` files in `dir` (`lib<name>-<hash>.rlib` or `lib<name>.rlib`),
/// selecting the most recently modified `.rlib` per crate name.
pub fn discover_rlibs_in_dir(dir: &Path) -> BTreeMap<String, PathBuf> {
    let mut best: BTreeMap<String, (std::time::SystemTime, PathBuf)> = BTreeMap::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return BTreeMap::new();
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("rlib") {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(rest) = stem.strip_prefix("lib") else {
            continue;
        };
        let crate_name = match rest.rfind('-') {
            Some(dash) if rest[dash + 1..].len() >= 8 && rest[dash + 1..].chars().all(|c| c.is_ascii_hexdigit()) => {
                &rest[..dash]
            }
            _ => rest,
        };
        if crate_name.is_empty() {
            continue;
        }
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        let replace = match best.get(crate_name) {
            Some((prev_t, _)) => mtime >= *prev_t,
            None => true,
        };
        if replace {
            best.insert(crate_name.to_string(), (mtime, p));
        }
    }
    best.into_iter().map(|(k, (_, p))| (k, p)).collect()
}

impl Default for LtoConfig {
    fn default() -> Self {
        let objdump_path = if Path::new("/usr/lib/llvm-21/bin/llvm-objdump").exists() {
            PathBuf::from("/usr/lib/llvm-21/bin/llvm-objdump")
        } else if Path::new("/usr/bin/llvm-objdump-21").exists() {
            PathBuf::from("/usr/bin/llvm-objdump-21")
        } else {
            PathBuf::from("/usr/bin/objdump")
        };

        let rustc_path = if Path::new("/root/.cargo/bin/rustc").exists() {
            PathBuf::from("/root/.cargo/bin/rustc")
        } else {
            PathBuf::from("rustc")
        };

        let clang_path = if Path::new("/usr/bin/clang-21").exists() {
            PathBuf::from("/usr/bin/clang-21")
        } else {
            PathBuf::from("/usr/bin/clang")
        };
        let clangxx_path = if Path::new("/usr/bin/clang++-21").exists() {
            PathBuf::from("/usr/bin/clang++-21")
        } else {
            PathBuf::from("/usr/bin/clang++")
        };

        Self {
            clang_path,
            clangxx_path,
            rustc_path,
            objdump_path,
            nm_path: PathBuf::from("/usr/bin/nm"),
            opt_level: 3,
            lto_mode: LtoMode::Full,
            march_native: true,
            verify_inlining: true,
            unit_cache_dir: None,
            pgo_profile: None,
            pgo_generate_dir: None,
            rust_externs: Vec::new(),
            rust_rlib_dirs: Vec::new(),
            c_include_dirs: Vec::new(),
            c_link_libs: Vec::new(),
            c_extra_flags: Vec::new(),
        }
    }
}

/// Disassembly & symbol verification report for an LTO-compiled shared library.
#[derive(Debug, Clone, Default)]
pub struct InlineReport {
    pub exported_text_symbols: Vec<String>,
    /// Map from function name -> external call targets still present in its machine code.
    pub remaining_calls: BTreeMap<String, Vec<String>>,
    /// Map from function name -> total x86_64 instruction count in `.text`.
    pub instruction_counts: BTreeMap<String, usize>,
}

impl InlineReport {
    /// Returns true if `caller` has NO direct machine-code call instructions to `callee`.
    pub fn is_inlined(&self, caller: &str, callee: &str) -> bool {
        match self.remaining_calls.get(caller) {
            Some(targets) => !targets.iter().any(|t| t == callee || t == &format!("{callee}@plt")),
            None => false,
        }
    }
}

/// Result of compiling and LTO-linking polyglot sources into a single native `.so` or executable.
#[derive(Debug, Clone)]
pub struct LtoArtifact {
    pub so_path: PathBuf,
    pub merged_ir: PolyModule,
    pub emitted_llvm_ir: String,
    pub bitcode_files: Vec<PathBuf>,
    pub inline_report: InlineReport,
    pub unit_cache_hits: usize,
    pub unit_cache_misses: usize,
}

/// Unified Zero-FFI Cross-Language LTO Pipeline (`Python + TypeScript + C + Rust -> .so`).
pub struct LtoPipeline {
    config: LtoConfig,
}

impl LtoPipeline {
    pub fn new(config: LtoConfig) -> Self {
        Self { config }
    }

    pub fn default_host() -> Self {
        Self::new(LtoConfig::default())
    }

    /// Compile all `units` across Python, TypeScript, C, Rust, and PolyIR into ONE unified native `.so`
    /// using LLVM `-O3 -flto=full -fuse-ld=lld -shared -fPIC`.
    pub fn compile_and_link(
        &self,
        units: &[SourceUnit],
        work_dir: &Path,
        output_so: &Path,
    ) -> Result<LtoArtifact> {
        fs::create_dir_all(work_dir)?;
        if let Some(parent) = output_so.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut merged_ir = PolyModule::new("axon_polyglot_unified");
        let mut bitcode_files: Vec<PathBuf> = Vec::new();
        let mut rust_bc_to_rs: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut all_known_fns: HashSet<String> = HashSet::new();
        let mut unit_cache_hits = 0usize;
        let mut unit_cache_misses = 0usize;
        if let Some(ref uc) = self.config.unit_cache_dir {
            let _ = fs::create_dir_all(uc);
        }

        let has_cpp = units.iter().any(|u| matches!(u, SourceUnit::Cpp { .. }));
        enum NativeJob {
            C {
                idx: usize,
                safe_name: String,
                source: String,
            },
            Cpp {
                idx: usize,
                safe_name: String,
                source: String,
            },
            Rust {
                idx: usize,
                safe_name: String,
                augmented_source: String,
            },
        }
        let mut native_jobs: Vec<NativeJob> = Vec::new();

        for (idx, unit) in units.iter().enumerate() {
            match unit {
                SourceUnit::Python { name, source } => {
                    let m = parse_python(name, source)?;
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m);
                }
                SourceUnit::TypeScript { name, source } => {
                    let m = parse_typescript(name, source)?;
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m);
                }
                SourceUnit::Axon { name, source } => {
                    let m = crate::frontend_axon::parse_axon_to_poly_module(name, source)?;
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m);
                }
                SourceUnit::Go { name, source } => {
                    let m = crate::frontend_go::parse_go(name, source)?;
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m);
                }
                SourceUnit::GpuKernel { name, source } => {
                    let m = crate::frontend_gpu_kernel::parse_gpu_kernel(name, source)?;
                    let cpu_m = crate::frontend_gpu_kernel::synthesize_cpu_fallback_module(&m);
                    for f in &cpu_m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(cpu_m);
                }
                SourceUnit::JvmClass { name, bytes } => {
                    let m = crate::frontend_jvm::parse_jvm_class_bytes(name, bytes)?;
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m);
                }
                SourceUnit::CilBytecode { name, bytes } => {
                    let m = crate::frontend_cil::parse_cil_bytes(name, bytes)?;
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m);
                }
                SourceUnit::Sql { name, source } => {
                    let m = crate::frontend_sql::parse_sql_to_poly_module(name, source)?;
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m);
                }
                SourceUnit::PolyIr(m) => {
                    for f in &m.functions {
                        all_known_fns.insert(f.name.clone());
                    }
                    merged_ir.merge(m.clone());
                }
                SourceUnit::C { name, source } => {
                    if let Ok(sigs) = parse_c_signatures(source) {
                        for s in sigs {
                            all_known_fns.insert(s.name.clone());
                            merged_ir.add_extern(s);
                        }
                    }
                    native_jobs.push(NativeJob::C {
                        idx,
                        safe_name: sanitize_filename(name),
                        source: source.clone(),
                    });
                }
                SourceUnit::Cpp { name, source } => {
                    if let Ok(sigs) = parse_c_signatures(source) {
                        for s in sigs {
                            all_known_fns.insert(s.name.clone());
                            merged_ir.add_extern(s);
                        }
                    }
                    native_jobs.push(NativeJob::Cpp {
                        idx,
                        safe_name: sanitize_filename(name),
                        source: source.clone(),
                    });
                }
                SourceUnit::Rust { name, source } => {
                    let (augmented_source, tramp_sigs) = synthesize_rust_cabi_trampolines(source);
                    let sigs = parse_rust_signatures(source)?;
                    for s in sigs.into_iter().chain(tramp_sigs) {
                        all_known_fns.insert(s.name.clone());
                        merged_ir.add_extern(s);
                    }
                    native_jobs.push(NativeJob::Rust {
                        idx,
                        safe_name: sanitize_filename(name),
                        augmented_source,
                    });
                }
            }
        }

        // Compile all independent C / Rust native units in parallel using std::thread::scope!
        let job_results: Vec<Result<(PathBuf, Option<PathBuf>, bool)>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = native_jobs
                    .iter()
                    .map(|job| {
                        scope.spawn(move || -> Result<(PathBuf, Option<PathBuf>, bool)> {
                            match job {
                                NativeJob::C {
                                    idx,
                                    safe_name,
                                    source,
                                } => {
                                    let c_path = work_dir.join(format!("{idx:02}_{safe_name}.c"));
                                    let bc_path = work_dir.join(format!("{idx:02}_{safe_name}.bc"));
                                    let cache_slot = self.unit_cache_slot("c", source, "bc");
                                    if let Some(ref cached_bc) = cache_slot {
                                        if cached_bc.is_file()
                                            && fs::copy(cached_bc, &bc_path).is_ok()
                                        {
                                            return Ok((bc_path, None, true));
                                        }
                                    }
                                    fs::write(&c_path, source)?;
                                    self.compile_c_unit_bc(&c_path, &bc_path)?;
                                    if let Some(ref cached_bc) = cache_slot {
                                        let _ = fs::copy(&bc_path, cached_bc);
                                    }
                                    Ok((bc_path, None, false))
                                }
                                NativeJob::Cpp {
                                    idx,
                                    safe_name,
                                    source,
                                } => {
                                    let cpp_path = work_dir.join(format!("{idx:02}_{safe_name}.cpp"));
                                    let bc_path = work_dir.join(format!("{idx:02}_{safe_name}.bc"));
                                    let cache_slot = self.unit_cache_slot("cpp", source, "bc");
                                    if let Some(ref cached_bc) = cache_slot {
                                        if cached_bc.is_file()
                                            && fs::copy(cached_bc, &bc_path).is_ok()
                                        {
                                            return Ok((bc_path, None, true));
                                        }
                                    }
                                    fs::write(&cpp_path, source)?;
                                    self.compile_cpp_unit_bc(&cpp_path, &bc_path)?;
                                    if let Some(ref cached_bc) = cache_slot {
                                        let _ = fs::copy(&bc_path, cached_bc);
                                    }
                                    Ok((bc_path, None, false))
                                }
                                NativeJob::Rust {
                                    idx,
                                    safe_name,
                                    augmented_source,
                                } => {
                                    let rs_path = work_dir.join(format!("{idx:02}_{safe_name}.rs"));
                                    let bc_path = work_dir.join(format!("{idx:02}_{safe_name}.bc"));
                                    fs::write(&rs_path, augmented_source)?;
                                    let cache_slot =
                                        self.unit_cache_slot("rs", augmented_source, "bc");
                                    if let Some(ref cached_bc) = cache_slot {
                                        if cached_bc.is_file()
                                            && fs::copy(cached_bc, &bc_path).is_ok()
                                        {
                                            return Ok((bc_path, Some(rs_path), true));
                                        }
                                    }
                                    if compile_rust_to_llvm21_bitcode(
                                        &self.config.rustc_path,
                                        &self.config.clang_path,
                                        &rs_path,
                                        &bc_path,
                                        self.config.opt_level,
                                        self.config.march_native,
                                    )
                                    .is_err()
                                    {
                                        compile_rust_to_bitcode(
                                            &self.config.rustc_path,
                                            &rs_path,
                                            &bc_path,
                                            self.config.opt_level,
                                        )?;
                                    }
                                    if let Some(ref cached_bc) = cache_slot {
                                        let _ = fs::copy(&bc_path, cached_bc);
                                    }
                                    Ok((bc_path, Some(rs_path), false))
                                }
                            }
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(PolyglotError::LinkError(
                                "parallel unit compilation worker panicked".into(),
                            ))
                        })
                    })
                    .collect()
            });

        for res in job_results {
            let (bc_path, maybe_rs, cache_hit) = res?;
            if cache_hit {
                unit_cache_hits += 1;
            } else {
                unit_cache_misses += 1;
            }
            if let Some(rs_path) = maybe_rs {
                rust_bc_to_rs.push((bc_path.clone(), rs_path));
            }
            bitcode_files.push(bc_path);
        }

        merged_ir.prune_defined_externs();

        let lto_flag = self.config.lto_mode.as_clang_flag();

        // Emit unified LLVM 21 IR (.ll) for all Python / TypeScript / PolyIR functions
        let emitted_llvm_ir = if !merged_ir.functions.is_empty() {
            let ll = emit_llvm_ir(&merged_ir)?;
            let ll_path = work_dir.join("polyglot_ir.ll");
            let bc_path = work_dir.join("polyglot_ir.bc");
            fs::write(&ll_path, &ll)?;

            // Lower .ll -> .bc with LTO metadata so lld performs unified cross-language LTO
            let opt_flag = format!("-O{}", self.config.opt_level.min(3));
            let mut cmd = Command::new(&self.config.clang_path);
            cmd.arg(&opt_flag)
                .arg(lto_flag)
                .arg("-fPIC")
                .arg("-fno-semantic-interposition")
                .arg("-Wno-override-module")
                .arg("-emit-llvm")
                .arg("-c")
                .arg(&ll_path)
                .arg("-o")
                .arg(&bc_path);
            if self.config.march_native {
                cmd.arg("-march=native");
            }
            self.apply_pgo_flags(&mut cmd);
            let out = cmd.output()?;
            if !out.status.success() {
                return Err(PolyglotError::ToolchainError {
                    cmd: format!(
                        "{} {opt_flag} {lto_flag} -emit-llvm -c {}",
                        self.config.clang_path.display(),
                        ll_path.display()
                    ),
                    code: out.status.code(),
                    stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                });
            }
            bitcode_files.insert(0, bc_path);
            ll
        } else {
            String::new()
        };

        if bitcode_files.is_empty() {
            return Err(PolyglotError::LinkError(
                "no compilable units provided".into(),
            ));
        }

        // Link all bitcode modules (Python + TS + C + C++ + Rust) into ONE native `.so` with LTO + LLD
        let opt_flag = format!("-O{}", self.config.opt_level.min(3));
        let linker_bin = if has_cpp {
            &self.config.clangxx_path
        } else {
            &self.config.clang_path
        };
        let mut link_cmd = Command::new(linker_bin);
        link_cmd
            .arg(&opt_flag)
            .arg(lto_flag)
            .arg("-fuse-ld=lld")
            .arg("-shared")
            .arg("-fPIC")
            .arg("-fno-semantic-interposition")
            .arg("-Wno-override-module");
        if self.config.march_native {
            link_cmd.arg("-march=native");
        }
        self.apply_thinlto_cache_flags(&mut link_cmd);
        self.apply_pgo_flags(&mut link_cmd);
        for bc in &bitcode_files {
            link_cmd.arg(bc);
        }
        link_cmd.arg("-o").arg(output_so).arg("-lm");

        let link_out = link_cmd.output()?;
        if !link_out.status.success() {
            let stderr = String::from_utf8_lossy(&link_out.stderr).to_string();
            // Graceful fallback for LLVM bitcode version skew (e.g. rustc LLVM 23 vs clang LLVM 21):
            // recompile Rust units to native `-O3` PIC `.o` while keeping LTO across Python/TS/C/PolyIR!
            if !rust_bc_to_rs.is_empty()
                && (stderr.contains("Unknown attribute kind")
                    || stderr.contains("Invalid record")
                    || stderr.contains("Unknown value"))
            {
                let mut fallback_inputs = bitcode_files.clone();
                for (bc_path, rs_path) in &rust_bc_to_rs {
                    let obj_path = bc_path.with_extension("o");
                    compile_rust_to_obj(
                        &self.config.rustc_path,
                        rs_path,
                        &obj_path,
                        self.config.opt_level,
                    )?;
                    for slot in &mut fallback_inputs {
                        if slot == bc_path {
                            *slot = obj_path.clone();
                        }
                    }
                }
                let mut retry_cmd = Command::new(&self.config.clang_path);
                retry_cmd
                    .arg(&opt_flag)
                    .arg(lto_flag)
                    .arg("-fuse-ld=lld")
                    .arg("-shared")
                    .arg("-fPIC")
                    .arg("-fno-semantic-interposition")
                    .arg("-Wno-override-module");
                if self.config.march_native {
                    retry_cmd.arg("-march=native");
                }
                self.apply_pgo_flags(&mut retry_cmd);
                for inp in &fallback_inputs {
                    retry_cmd.arg(inp);
                }
                retry_cmd.arg("-o").arg(output_so).arg("-lm");
                let retry_out = retry_cmd.output()?;
                if !retry_out.status.success() {
                    return Err(PolyglotError::ToolchainError {
                        cmd: format!(
                            "{} {opt_flag} {lto_flag} -fuse-ld=lld -shared -fPIC (rust-obj fallback) ... -o {}",
                            self.config.clang_path.display(),
                            output_so.display()
                        ),
                        code: retry_out.status.code(),
                        stderr: String::from_utf8_lossy(&retry_out.stderr).to_string(),
                    });
                }
            } else {
                return Err(PolyglotError::ToolchainError {
                    cmd: format!(
                        "{} {opt_flag} {lto_flag} -fuse-ld=lld -shared -fPIC ... -o {}",
                        self.config.clang_path.display(),
                        output_so.display()
                    ),
                    code: link_out.status.code(),
                    stderr,
                });
            }
        }

        let inline_report = if self.config.verify_inlining {
            self.inspect_shared_object(output_so)?
        } else {
            InlineReport::default()
        };

        Ok(LtoArtifact {
            so_path: output_so.to_path_buf(),
            merged_ir,
            emitted_llvm_ir,
            bitcode_files,
            inline_report,
            unit_cache_hits,
            unit_cache_misses,
        })
    }

    /// Compile and link mixed-language units (`Python + TypeScript + C + Rust + PolyIr`) into a
    /// standalone native Linux ELF executable binary with ZERO Cargo scaffolding (`Cargo.toml`/`Cargo.lock`/`target/`).
    ///
    /// - If a `SourceUnit::Rust` contains `fn main(`, all other units are compiled to `-O3` PIC
    ///   objects archived into `libaxon_poly_units.a` and linked by `rustc` directly (giving full
    ///   Rust `std` support + direct native calls into Python/TS/C/Meta-Exec functions).
    /// - Otherwise (e.g., C `int main()`), links all LLVM bitcode/objects directly via `clang -O3 -flto=full -fuse-ld=lld`.
    pub fn compile_and_link_executable(
        &self,
        units: &[SourceUnit],
        work_dir: &Path,
        output_bin: &Path,
    ) -> Result<LtoArtifact> {
        fs::create_dir_all(work_dir)?;
        if let Some(parent) = output_bin.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        // Detect whether a Rust unit provides `fn main(`.
        let rust_main_idx = units.iter().position(|u| match u {
            SourceUnit::Rust { source, .. } => {
                source.contains("fn main(") || source.contains("fn main (")
            }
            _ => false,
        });

        let opt_flag = format!("-O{}", self.config.opt_level.min(3));
        let lto_flag = self.config.lto_mode.as_clang_flag();
        let mut merged_ir = PolyModule::new("axon_polyglot_bin");
        let mut obj_files: Vec<PathBuf> = Vec::new();
        let mut bitcode_files: Vec<PathBuf> = Vec::new();
        let mut rust_entry_path: Option<PathBuf> = None;
        let mut unit_cache_hits = 0usize;
        let mut unit_cache_misses = 0usize;
        if let Some(ref uc) = self.config.unit_cache_dir {
            let _ = fs::create_dir_all(uc);
        }

        let has_cpp = units.iter().any(|u| matches!(u, SourceUnit::Cpp { .. }));
        enum BinJob {
            CObj { idx: usize, safe: String, source: String },
            CBc { idx: usize, safe: String, source: String },
            CppObj { idx: usize, safe: String, source: String },
            CppBc { idx: usize, safe: String, source: String },
            RustObj { idx: usize, safe: String, augmented: String },
        }
        let mut bin_jobs: Vec<BinJob> = Vec::new();

        for (idx, unit) in units.iter().enumerate() {
            if Some(idx) == rust_main_idx {
                if let SourceUnit::Rust { name, source } = unit {
                    let safe = sanitize_filename(name);
                    let rs_path = work_dir.join(format!("{idx:02}_{safe}_main.rs"));
                    let opt_src = if self.config.opt_level >= 3 {
                        peel_rust_binary_add_tailrec(source)
                    } else {
                        source.clone()
                    };
                    fs::write(&rs_path, &opt_src)?;
                    rust_entry_path = Some(rs_path);
                }
                continue;
            }

            match unit {
                SourceUnit::Python { name, source } => {
                    let m = parse_python(name, source)?;
                    merged_ir.merge(m);
                }
                SourceUnit::TypeScript { name, source } => {
                    let m = parse_typescript(name, source)?;
                    merged_ir.merge(m);
                }
                SourceUnit::Axon { name, source } => {
                    let m = crate::frontend_axon::parse_axon_to_poly_module(name, source)?;
                    merged_ir.merge(m);
                }
                SourceUnit::Go { name, source } => {
                    let m = crate::frontend_go::parse_go(name, source)?;
                    merged_ir.merge(m);
                }
                SourceUnit::GpuKernel { name, source } => {
                    let m = crate::frontend_gpu_kernel::parse_gpu_kernel(name, source)?;
                    let cpu_m = crate::frontend_gpu_kernel::synthesize_cpu_fallback_module(&m);
                    merged_ir.merge(cpu_m);
                }
                SourceUnit::JvmClass { name, bytes } => {
                    let m = crate::frontend_jvm::parse_jvm_class_bytes(name, bytes)?;
                    merged_ir.merge(m);
                }
                SourceUnit::CilBytecode { name, bytes } => {
                    let m = crate::frontend_cil::parse_cil_bytes(name, bytes)?;
                    merged_ir.merge(m);
                }
                SourceUnit::Sql { name, source } => {
                    let m = crate::frontend_sql::parse_sql_to_poly_module(name, source)?;
                    merged_ir.merge(m);
                }
                SourceUnit::PolyIr(m) => {
                    merged_ir.merge(m.clone());
                }
                SourceUnit::C { name, source } => {
                    if let Ok(sigs) = parse_c_signatures(source) {
                        for s in sigs {
                            merged_ir.add_extern(s);
                        }
                    }
                    let safe = sanitize_filename(name);
                    let opt_src = if self.config.opt_level >= 3 {
                        peel_c_cpp_binary_add_tailrec(source)
                    } else {
                        source.clone()
                    };
                    if rust_main_idx.is_some() || self.config.lto_mode == LtoMode::None {
                        bin_jobs.push(BinJob::CObj {
                            idx,
                            safe,
                            source: opt_src,
                        });
                    } else {
                        bin_jobs.push(BinJob::CBc {
                            idx,
                            safe,
                            source: opt_src,
                        });
                    }
                }
                SourceUnit::Cpp { name, source } => {
                    if let Ok(sigs) = parse_c_signatures(source) {
                        for s in sigs {
                            merged_ir.add_extern(s);
                        }
                    }
                    let safe = sanitize_filename(name);
                    let opt_src = if self.config.opt_level >= 3 {
                        peel_c_cpp_binary_add_tailrec(source)
                    } else {
                        source.clone()
                    };
                    if rust_main_idx.is_some() || self.config.lto_mode == LtoMode::None {
                        bin_jobs.push(BinJob::CppObj {
                            idx,
                            safe,
                            source: opt_src,
                        });
                    } else {
                        bin_jobs.push(BinJob::CppBc {
                            idx,
                            safe,
                            source: opt_src,
                        });
                    }
                }
                SourceUnit::Rust { name, source } => {
                    let (augmented, tramp_sigs) = synthesize_rust_cabi_trampolines(source);
                    for s in parse_rust_signatures(source)?
                        .into_iter()
                        .chain(tramp_sigs)
                    {
                        merged_ir.add_extern(s);
                    }
                    let safe = sanitize_filename(name);
                    bin_jobs.push(BinJob::RustObj {
                        idx,
                        safe,
                        augmented,
                    });
                }
            }
        }

        // Parallel per-unit compilation + unit_bc_cache for `--bin` executables!
        let bin_results: Vec<Result<(PathBuf, bool, bool)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = bin_jobs
                .iter()
                .map(|job| {
                    let opt_flag = opt_flag.clone();
                    scope.spawn(move || -> Result<(PathBuf, bool, bool)> {
                        match job {
                            BinJob::CObj { idx, safe, source } => {
                                let c_path = work_dir.join(format!("{idx:02}_{safe}.c"));
                                let o_path = work_dir.join(format!("{idx:02}_{safe}.o"));
                                let slot = self.unit_cache_slot("c_obj", source, "o");
                                if let Some(ref cached) = slot {
                                    if cached.is_file() && fs::copy(cached, &o_path).is_ok() {
                                        return Ok((o_path, false, true));
                                    }
                                }
                                fs::write(&c_path, source)?;
                                let mut cmd = Command::new(&self.config.clang_path);
                                cmd.arg(&opt_flag)
                                    .arg("-fPIC")
                                    .arg("-c")
                                    .arg(&c_path)
                                    .arg("-o")
                                    .arg(&o_path);
                                for inc in &self.config.c_include_dirs {
                                    cmd.arg("-I").arg(inc);
                                }
                                for flag in &self.config.c_extra_flags {
                                    if !flag.starts_with("-L") && !flag.starts_with("-l") {
                                        cmd.arg(flag);
                                    }
                                }
                                if self.config.march_native {
                                    cmd.arg("-march=native");
                                }
                                self.apply_pgo_flags(&mut cmd);
                                let out = cmd.output()?;
                                if !out.status.success() {
                                    return Err(PolyglotError::ToolchainError {
                                        cmd: format!("clang {opt_flag} -c {}", c_path.display()),
                                        code: out.status.code(),
                                        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                                    });
                                }
                                if let Some(ref cached) = slot {
                                    let _ = fs::copy(&o_path, cached);
                                }
                                Ok((o_path, false, false))
                            }
                            BinJob::CBc { idx, safe, source } => {
                                let c_path = work_dir.join(format!("{idx:02}_{safe}.c"));
                                let bc_path = work_dir.join(format!("{idx:02}_{safe}.bc"));
                                let slot = self.unit_cache_slot("c_bin", source, "bc");
                                if let Some(ref cached) = slot {
                                    if cached.is_file() && fs::copy(cached, &bc_path).is_ok() {
                                        return Ok((bc_path, true, true));
                                    }
                                }
                                fs::write(&c_path, source)?;
                                self.compile_c_unit_bc(&c_path, &bc_path)?;
                                if let Some(ref cached) = slot {
                                    let _ = fs::copy(&bc_path, cached);
                                }
                                Ok((bc_path, true, false))
                            }
                            BinJob::CppObj { idx, safe, source } => {
                                let cpp_path = work_dir.join(format!("{idx:02}_{safe}.cpp"));
                                let o_path = work_dir.join(format!("{idx:02}_{safe}.o"));
                                let slot = self.unit_cache_slot("cpp_obj", source, "o");
                                if let Some(ref cached) = slot {
                                    if cached.is_file() && fs::copy(cached, &o_path).is_ok() {
                                        return Ok((o_path, false, true));
                                    }
                                }
                                fs::write(&cpp_path, source)?;
                                let mut cmd = Command::new(&self.config.clangxx_path);
                                cmd.arg("-std=c++20")
                                    .arg(&opt_flag)
                                    .arg("-fPIC")
                                    .arg("-c")
                                    .arg(&cpp_path)
                                    .arg("-o")
                                    .arg(&o_path);
                                for inc in &self.config.c_include_dirs {
                                    cmd.arg("-I").arg(inc);
                                }
                                for flag in &self.config.c_extra_flags {
                                    if !flag.starts_with("-L") && !flag.starts_with("-l") {
                                        cmd.arg(flag);
                                    }
                                }
                                if self.config.march_native {
                                    cmd.arg("-march=native");
                                }
                                self.apply_pgo_flags(&mut cmd);
                                let out = cmd.output()?;
                                if !out.status.success() {
                                    return Err(PolyglotError::ToolchainError {
                                        cmd: format!("clang++ -std=c++20 {opt_flag} -c {}", cpp_path.display()),
                                        code: out.status.code(),
                                        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                                    });
                                }
                                if let Some(ref cached) = slot {
                                    let _ = fs::copy(&o_path, cached);
                                }
                                Ok((o_path, false, false))
                            }
                            BinJob::CppBc { idx, safe, source } => {
                                let cpp_path = work_dir.join(format!("{idx:02}_{safe}.cpp"));
                                let bc_path = work_dir.join(format!("{idx:02}_{safe}.bc"));
                                let slot = self.unit_cache_slot("cpp_bin", source, "bc");
                                if let Some(ref cached) = slot {
                                    if cached.is_file() && fs::copy(cached, &bc_path).is_ok() {
                                        return Ok((bc_path, true, true));
                                    }
                                }
                                fs::write(&cpp_path, source)?;
                                self.compile_cpp_unit_bc(&cpp_path, &bc_path)?;
                                if let Some(ref cached) = slot {
                                    let _ = fs::copy(&bc_path, cached);
                                }
                                Ok((bc_path, true, false))
                            }
                            BinJob::RustObj {
                                idx,
                                safe,
                                augmented,
                            } => {
                                let rs_path = work_dir.join(format!("{idx:02}_{safe}.rs"));
                                let o_path = work_dir.join(format!("{idx:02}_{safe}.o"));
                                let slot = self.unit_cache_slot("rs_obj", augmented, "o");
                                if let Some(ref cached) = slot {
                                    if cached.is_file() && fs::copy(cached, &o_path).is_ok() {
                                        return Ok((o_path, false, true));
                                    }
                                }
                                fs::write(&rs_path, augmented)?;
                                compile_rust_to_obj(
                                    &self.config.rustc_path,
                                    &rs_path,
                                    &o_path,
                                    self.config.opt_level,
                                )?;
                                if let Some(ref cached) = slot {
                                    let _ = fs::copy(&o_path, cached);
                                }
                                Ok((o_path, false, false))
                            }
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(PolyglotError::LinkError(
                            "parallel bin unit worker panicked".into(),
                        ))
                    })
                })
                .collect()
        });

        for res in bin_results {
            let (path, is_bc, hit) = res?;
            if hit {
                unit_cache_hits += 1;
            } else {
                unit_cache_misses += 1;
            }
            if is_bc {
                bitcode_files.push(path);
            } else {
                obj_files.push(path);
            }
        }

        merged_ir.prune_defined_externs();

        let emitted_llvm_ir = if !merged_ir.functions.is_empty() {
            let ll = emit_llvm_ir(&merged_ir)?;
            let ll_path = work_dir.join("polyglot_ir.ll");
            fs::write(&ll_path, &ll)?;

            if rust_main_idx.is_some() {
                let o_path = work_dir.join("polyglot_ir.o");
                let mut cmd = Command::new(&self.config.clang_path);
                cmd.arg(&opt_flag)
                    .arg("-fPIC")
                    .arg("-Wno-override-module")
                    .arg("-c")
                    .arg(&ll_path)
                    .arg("-o")
                    .arg(&o_path);
                if self.config.march_native {
                    cmd.arg("-march=native");
                }
                self.apply_pgo_flags(&mut cmd);
                let out = cmd.output()?;
                if !out.status.success() {
                    return Err(PolyglotError::ToolchainError {
                        cmd: format!("clang {opt_flag} -c {}", ll_path.display()),
                        code: out.status.code(),
                        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                    });
                }
                obj_files.insert(0, o_path);
            } else {
                let bc_path = work_dir.join("polyglot_ir.bc");
                let mut cmd = Command::new(&self.config.clang_path);
                cmd.arg(&opt_flag)
                    .arg(lto_flag)
                    .arg("-fPIE")
                    .arg("-Wno-override-module")
                    .arg("-emit-llvm")
                    .arg("-c")
                    .arg(&ll_path)
                    .arg("-o")
                    .arg(&bc_path);
                if self.config.march_native {
                    cmd.arg("-march=native");
                }
                self.apply_pgo_flags(&mut cmd);
                let out = cmd.output()?;
                if !out.status.success() {
                    return Err(PolyglotError::ToolchainError {
                        cmd: format!(
                            "clang {opt_flag} {lto_flag} -emit-llvm -c {}",
                            ll_path.display()
                        ),
                        code: out.status.code(),
                        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                    });
                }
                bitcode_files.insert(0, bc_path);
            }
            ll
        } else {
            String::new()
        };

        if let Some(rs_main) = rust_entry_path {
            let main_src = fs::read_to_string(&rs_main).unwrap_or_default();
            let mut rustc_cmd = Command::new(&self.config.rustc_path);
            rustc_cmd
                .arg("--edition=2021")
                .arg("--crate-type=bin")
                .arg("-C")
                .arg(format!("opt-level={}", self.config.opt_level.min(3)));
            if self.config.march_native {
                rustc_cmd.arg("-C").arg("target-cpu=native");
            }
            if self.config.opt_level >= 3 {
                rustc_cmd.arg("-C").arg("codegen-units=1");
                match self.config.lto_mode {
                    LtoMode::Full => {
                        rustc_cmd.arg("-C").arg("lto=fat");
                    }
                    LtoMode::Thin => {
                        rustc_cmd.arg("-C").arg("lto=thin");
                    }
                    LtoMode::None => {}
                }
                if self.config.lto_mode != LtoMode::None {
                    rustc_cmd.arg("-C").arg("strip=symbols");
                }
            }
            // `#2` Cargo-free external crate resolution from `--rlib-dir` pools & explicit `--extern`
            let mut resolved_externs: BTreeMap<String, PathBuf> = BTreeMap::new();
            for dir in &self.config.rust_rlib_dirs {
                rustc_cmd.arg("-L").arg(format!("dependency={}", dir.display()));
                for (cname, rlib) in discover_rlibs_in_dir(dir) {
                    resolved_externs.insert(cname, rlib);
                }
            }
            for (cname, rlib) in &self.config.rust_externs {
                if let Some(parent) = rlib.parent() {
                    if !parent.as_os_str().is_empty() {
                        rustc_cmd.arg("-L").arg(format!("dependency={}", parent.display()));
                    }
                }
                resolved_externs.insert(cname.clone(), rlib.clone());
            }
            let mut linked_externs = 0usize;
            for (cname, rlib) in &resolved_externs {
                // Only pass `--extern` for crates explicitly requested or referenced in source
                // to keep rustc invocation fast and avoid pulling unrelated deps.
                let explicit = self.config.rust_externs.iter().any(|(n, _)| n == cname);
                let mentioned = main_src.contains(&format!("{cname}::"))
                    || main_src.contains(&format!("use {cname}"))
                    || main_src.contains(&format!("extern crate {cname}"));
                if explicit || mentioned {
                    linked_externs += 1;
                    rustc_cmd
                        .arg("--extern")
                        .arg(format!("{cname}={}", rlib.display()));
                }
            }
            if self.config.opt_level >= 3
                && linked_externs == 0
                && !main_src.contains("catch_unwind")
            {
                rustc_cmd.arg("-C").arg("panic=abort");
            }
            rustc_cmd.arg(&rs_main).arg("-o").arg(output_bin);

            if !obj_files.is_empty() {
                let lib_a = work_dir.join("libaxon_poly_units.a");
                let _ = fs::remove_file(&lib_a);
                let mut ar_cmd = Command::new("ar");
                ar_cmd.arg("rcs").arg(&lib_a);
                for o in &obj_files {
                    ar_cmd.arg(o);
                }
                let ar_out = ar_cmd.output()?;
                if !ar_out.status.success() {
                    return Err(PolyglotError::ToolchainError {
                        cmd: format!("ar rcs {}", lib_a.display()),
                        code: ar_out.status.code(),
                        stderr: String::from_utf8_lossy(&ar_out.stderr).to_string(),
                    });
                }
                rustc_cmd
                    .arg("-L")
                    .arg(format!("native={}", work_dir.display()))
                    .arg("-l")
                    .arg("static=axon_poly_units");
                if has_cpp {
                    rustc_cmd.arg("-l").arg("dylib=stdc++");
                }
            }

            let out = rustc_cmd.output()?;
            if !out.status.success() {
                return Err(PolyglotError::ToolchainError {
                    cmd: format!(
                        "{} --crate-type=bin {} -o {}",
                        self.config.rustc_path.display(),
                        rs_main.display(),
                        output_bin.display()
                    ),
                    code: out.status.code(),
                    stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                });
            }
        } else {
            let linker_bin = if has_cpp {
                &self.config.clangxx_path
            } else {
                &self.config.clang_path
            };
            let mut link_cmd = Command::new(linker_bin);
            link_cmd.arg(&opt_flag);
            if !lto_flag.is_empty() {
                link_cmd.arg(lto_flag);
            }
            link_cmd
                .arg("-fuse-ld=lld")
                .arg("-fPIE")
                .arg("-pie")
                .arg("-Wno-override-module");
            if self.config.march_native {
                link_cmd.arg("-march=native");
            }
            self.apply_thinlto_cache_flags(&mut link_cmd);
            self.apply_pgo_flags(&mut link_cmd);
            for bc in &bitcode_files {
                link_cmd.arg(bc);
            }
            for o in &obj_files {
                link_cmd.arg(o);
            }
            link_cmd.arg("-o").arg(output_bin).arg("-lm").arg("-lpthread").arg("-ldl");
            for flag in &self.config.c_extra_flags {
                if flag.starts_with("-L") || flag.starts_with("-l") || flag.starts_with("-Wl,") {
                    link_cmd.arg(flag);
                }
            }
            for lib in &self.config.c_link_libs {
                link_cmd.arg(format!("-l{lib}"));
            }
            let out = link_cmd.output()?;
            if !out.status.success() {
                return Err(PolyglotError::ToolchainError {
                    cmd: format!(
                        "{} {opt_flag} {lto_flag} -fuse-ld=lld ... -o {}",
                        self.config.clang_path.display(),
                        output_bin.display()
                    ),
                    code: out.status.code(),
                    stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                });
            }
        }

        Ok(LtoArtifact {
            so_path: output_bin.to_path_buf(),
            merged_ir,
            emitted_llvm_ir,
            bitcode_files,
            inline_report: InlineReport::default(),
            unit_cache_hits,
            unit_cache_misses,
        })
    }

    fn apply_thinlto_cache_flags(&self, cmd: &mut Command) {
        if self.config.lto_mode == LtoMode::Thin {
            if let Some(ref uc) = self.config.unit_cache_dir {
                let cache_dir = uc.join("thinlto_cache");
                let _ = fs::create_dir_all(&cache_dir);
                cmd.arg(format!("-Wl,--thinlto-cache-dir={}", cache_dir.display()));
            }
        }
    }

    fn apply_pgo_flags(&self, cmd: &mut Command) {
        if let Some(ref gen_dir) = self.config.pgo_generate_dir {
            cmd.arg(format!("-fprofile-generate={}", gen_dir.display()));
        } else if let Some(ref pgo) = self.config.pgo_profile {
            if pgo.is_file() {
                cmd.arg(format!("-fprofile-use={}", pgo.display()));
            }
        }
    }

    fn compile_c_unit_bc(&self, c_path: &Path, bc_path: &Path) -> Result<()> {
        if self.config.lto_mode == LtoMode::Full
            && !self.config.march_native
            && self.config.pgo_profile.is_none()
            && self.config.pgo_generate_dir.is_none()
            && self.config.c_include_dirs.is_empty()
        {
            return compile_c_to_bitcode(
                &self.config.clang_path,
                c_path,
                bc_path,
                self.config.opt_level,
            );
        }
        let opt_flag = format!("-O{}", self.config.opt_level.min(3));
        let lto_flag = self.config.lto_mode.as_clang_flag();
        let mut cmd = Command::new(&self.config.clang_path);
        cmd.arg(&opt_flag);
        if !lto_flag.is_empty() {
            cmd.arg(lto_flag);
        }
        cmd.arg("-fPIC")
            .arg("-fno-semantic-interposition")
            .arg("-emit-llvm")
            .arg("-c")
            .arg(c_path)
            .arg("-o")
            .arg(bc_path);
        for inc in &self.config.c_include_dirs {
            cmd.arg("-I").arg(inc);
        }
        for flag in &self.config.c_extra_flags {
            if !flag.starts_with("-L") && !flag.starts_with("-l") {
                cmd.arg(flag);
            }
        }
        if self.config.march_native {
            cmd.arg("-march=native");
        }
        self.apply_pgo_flags(&mut cmd);
        let out = cmd.output()?;
        if !out.status.success() {
            return Err(PolyglotError::ToolchainError {
                cmd: format!(
                    "{} {opt_flag} {lto_flag} -emit-llvm -c {}",
                    self.config.clang_path.display(),
                    c_path.display()
                ),
                code: out.status.code(),
                stderr: String::from_utf8_lossy(&out.stderr).to_string(),
            });
        }
        Ok(())
    }

    fn compile_cpp_unit_bc(&self, cpp_path: &Path, bc_path: &Path) -> Result<()> {
        let opt_flag = format!("-O{}", self.config.opt_level.min(3));
        let lto_flag = self.config.lto_mode.as_clang_flag();
        let mut cmd = Command::new(&self.config.clangxx_path);
        cmd.arg("-std=c++20").arg(&opt_flag);
        if !lto_flag.is_empty() {
            cmd.arg(lto_flag);
        }
        cmd.arg("-fPIC")
            .arg("-fno-semantic-interposition")
            .arg("-emit-llvm")
            .arg("-c")
            .arg(cpp_path)
            .arg("-o")
            .arg(bc_path);
        for inc in &self.config.c_include_dirs {
            cmd.arg("-I").arg(inc);
        }
        for flag in &self.config.c_extra_flags {
            if !flag.starts_with("-L") && !flag.starts_with("-l") {
                cmd.arg(flag);
            }
        }
        if self.config.march_native {
            cmd.arg("-march=native");
        }
        self.apply_pgo_flags(&mut cmd);
        let out = cmd.output()?;
        if !out.status.success() {
            return Err(PolyglotError::ToolchainError {
                cmd: format!(
                    "{} -std=c++20 {opt_flag} {lto_flag} -emit-llvm -c {}",
                    self.config.clangxx_path.display(),
                    cpp_path.display()
                ),
                code: out.status.code(),
                stderr: String::from_utf8_lossy(&out.stderr).to_string(),
            });
        }
        Ok(())
    }

    fn unit_cache_slot(&self, kind: &str, source: &str, ext: &str) -> Option<PathBuf> {
        let dir = self.config.unit_cache_dir.as_ref()?;
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut feed = |b: &[u8]| {
            for &x in b {
                h1 = (h1 ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
                h2 = (h2 ^ (x as u64).wrapping_mul(31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
        };
        feed(kind.as_bytes());
        feed(&[
            self.config.opt_level,
            self.config.lto_mode.tag(),
            u8::from(self.config.march_native),
        ]);
        if let Some(ref pgo_gen) = self.config.pgo_generate_dir {
            feed(b"pgo_gen:");
            feed(pgo_gen.to_string_lossy().as_bytes());
        } else if let Some(ref pgo) = self.config.pgo_profile {
            feed(b"pgo_use:");
            feed(pgo.to_string_lossy().as_bytes());
        }
        feed(source.as_bytes());
        Some(dir.join(format!("{kind}_{h1:016x}{h2:016x}.{ext}")))
    }

    /// Inspect a compiled `.so` using `nm` and `llvm-objdump` to list exported symbols and
    /// check which cross-language calls remain vs. were inlined by LLVM LTO.
    pub fn inspect_shared_object(&self, so_path: &Path) -> Result<InlineReport> {
        let mut report = InlineReport::default();

        // 1. Exported dynamic text symbols via `nm -D --defined-only`
        if let Ok(nm_out) = Command::new(&self.config.nm_path)
            .arg("-D")
            .arg("--defined-only")
            .arg(so_path)
            .output()
        {
            if nm_out.status.success() {
                let stdout = String::from_utf8_lossy(&nm_out.stdout);
                for line in stdout.lines() {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 3 && matches!(parts[1], "T" | "W") {
                        let sym = parts[2].to_string();
                        if !sym.starts_with('_') {
                            report.exported_text_symbols.push(sym);
                        }
                    }
                }
            }
        }

        // 2. Disassemble `.text` via `llvm-objdump -d` to verify LTO inlining
        if let Ok(od_out) = Command::new(&self.config.objdump_path)
            .arg("-d")
            .arg(so_path)
            .output()
        {
            if od_out.status.success() {
                let stdout = String::from_utf8_lossy(&od_out.stdout);
                let mut current_fn: Option<String> = None;

                for line in stdout.lines() {
                    let trimmed = line.trim();
                    // Function header: `0000000000001630 <py_pipeline>:`
                    if let Some(lt) = trimmed.find('<') {
                        if trimmed.ends_with(">:") {
                            let fname = trimmed[lt + 1..trimmed.len() - 2].to_string();
                            current_fn = Some(fname.clone());
                            report.remaining_calls.entry(fname.clone()).or_default();
                            report.instruction_counts.entry(fname).or_insert(0);
                            continue;
                        }
                    }

                    if let Some(ref cur) = current_fn {
                        if trimmed.is_empty() || trimmed.starts_with("Disassembly") {
                            continue;
                        }
                        // Instruction lines start with hex address followed by ':'
                        if trimmed.contains(':') {
                            *report.instruction_counts.entry(cur.clone()).or_insert(0) += 1;

                            // Check for `call` / `callq` instructions with `<target>`
                            if (trimmed.contains("\tcall") || trimmed.contains(" call"))
                                && trimmed.contains('<')
                                && trimmed.contains('>')
                            {
                                if let (Some(lt), Some(gt)) = (trimmed.rfind('<'), trimmed.rfind('>'))
                                {
                                    if gt > lt + 1 {
                                        let target = trimmed[lt + 1..gt].to_string();
                                        let list =
                                            report.remaining_calls.entry(cur.clone()).or_default();
                                        if !list.contains(&target) {
                                            list.push(target);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(report)
    }
}

fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn is_simple_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b.iter().all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

/// Find matching `}` for `{` at `open_idx`, skipping strings, char literals, and `//` / `/* */` comments.
fn find_matching_brace(src: &str, open_idx: usize) -> Option<usize> {
    let b = src.as_bytes();
    if b.get(open_idx) != Some(&b'{') {
        return None;
    }
    let mut i = open_idx + 1;
    let mut depth = 1usize;
    while i < b.len() {
        match b[i] {
            b'/' if i + 1 < b.len() && b[i + 1] == b'/' => {
                i += 2;
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < b.len() && b[i + 1] == b'*' => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(b.len());
            }
            b'"' => {
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        i = (i + 2).min(b.len());
                    } else if b[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'\'' => {
                // Handle C/C++/Rust char literals `'x'` or `'\n'` without mis-lexing Rust lifetimes `'a`
                if i + 2 < b.len() && b[i + 1] != b'\\' && b[i + 2] == b'\'' {
                    i += 3;
                } else if i + 3 < b.len() && b[i + 1] == b'\\' && b[i + 3] == b'\'' {
                    i += 4;
                } else {
                    i += 1;
                }
            }
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn parse_decimal_int(s: &str, allow_underscores: bool) -> Option<i64> {
    let t = s.trim();
    let (neg, digits) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t),
    };
    let b = digits.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() {
        return None;
    }
    if !b
        .iter()
        .all(|&c| c.is_ascii_digit() || (allow_underscores && c == b'_'))
    {
        return None;
    }
    let clean = if allow_underscores {
        digits.replace('_', "")
    } else {
        digits.to_string()
    };
    let mag = clean.parse::<i64>().ok()?;
    if neg { mag.checked_neg() } else { Some(mag) }
}

fn parse_self_sub_call(expr: &str, fn_name: &str, param: &str, allow_underscores: bool) -> Option<i64> {
    let t = expr.trim();
    let rest = t.strip_prefix(fn_name)?.trim_start().strip_prefix('(')?.strip_suffix(')')?;
    let (lhs, rhs) = rest.split_once('-')?;
    if lhs.trim() != param {
        return None;
    }
    parse_decimal_int(rhs, allow_underscores).filter(|&d| (1..=16).contains(&d))
}

fn parse_bound_cmp(cond: &str, param: &str, allow_underscores: bool) -> Option<(&'static str, &'static str, i64)> {
    let t = cond.trim();
    if let Some((l, r)) = t.split_once("<=") {
        if l.trim() == param {
            return parse_decimal_int(r, allow_underscores)
                .filter(|&k| (0..=1024).contains(&k))
                .map(|k| ("<=", ">", k));
        }
    } else if let Some((l, r)) = t.split_once('<') {
        if l.trim() == param {
            return parse_decimal_int(r, allow_underscores)
                .filter(|&k| (0..=1024).contains(&k))
                .map(|k| ("<", ">=", k));
        }
    }
    None
}

/// General associative binary self-recursion tail-accumulator + 1-level peel for C/C++ at `-O3`.
/// Matches ONLY pure single-parameter `int64_t`/`std::int64_t`/`long long` functions whose body is
/// `return p < K ? base : f(p - d1) + f(p - d2);` (or `<=`), preserving exact O(phi^n) recursive
/// semantics with UB-free `unsigned long long` accumulation while eliminating 75% of call frames.
fn peel_c_cpp_binary_add_tailrec(source: &str) -> String {
    // Fail closed if C++ raw string literals are present so outer scanner never desyncs.
    if source.contains("R\"(") {
        return source.to_string();
    }
    let b = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 256);
    let mut last_copied = 0usize;
    let mut stmt_start = 0usize;
    let mut i = 0usize;

    while i < b.len() {
        match b[i] {
            b'/' if i + 1 < b.len() && b[i + 1] == b'/' => {
                i += 2;
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                stmt_start = (i + 1).min(b.len());
            }
            b'/' if i + 1 < b.len() && b[i + 1] == b'*' => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(b.len());
                stmt_start = i;
            }
            b'#' => {
                while i < b.len() && b[i] != b'\n' {
                    if b[i] == b'\\' && i + 1 < b.len() && b[i + 1] == b'\n' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                stmt_start = (i + 1).min(b.len());
            }
            b'"' => {
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        i = (i + 2).min(b.len());
                    } else if b[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'\'' => {
                if i + 2 < b.len() && b[i + 1] != b'\\' && b[i + 2] == b'\'' {
                    i += 3;
                } else if i + 3 < b.len() && b[i + 1] == b'\\' && b[i + 3] == b'\'' {
                    i += 4;
                } else {
                    i += 1;
                }
            }
            b';' => {
                i += 1;
                stmt_start = i;
            }
            b'{' => {
                let Some(close_idx) = find_matching_brace(source, i) else {
                    break;
                };
                let header = source[stmt_start..i].trim();
                let body = source[i + 1..close_idx].trim();
                if let Some(new_body) = try_peel_c_cpp_fn(header, body) {
                    out.push_str(&source[last_copied..=i]);
                    out.push_str("\n");
                    out.push_str(&new_body);
                    out.push_str("\n");
                    last_copied = close_idx;
                }
                i = close_idx + 1;
                stmt_start = i;
            }
            _ => i += 1,
        }
    }
    out.push_str(&source[last_copied..]);
    out
}

fn try_peel_c_cpp_fn(header: &str, body: &str) -> Option<String> {
    if header.contains('#') || body.contains('#') || header.contains('\n') && header.contains("//") {
        return None;
    }
    let open_p = header.find('(')?;
    let close_p = header.rfind(')')?;
    if close_p <= open_p || !header[close_p + 1..].trim().is_empty() {
        return None;
    }
    let mut prefix = header[..open_p].trim();
    for kw in ["static", "inline", "extern"] {
        while let Some(rest) = prefix.strip_prefix(kw) {
            if rest.starts_with(|c: char| c.is_whitespace()) {
                prefix = rest.trim_start();
            } else {
                break;
            }
        }
    }
    let allowed_ty = |t: &str| -> Option<&'static str> {
        match t.trim() {
            "int64_t" => Some("int64_t"),
            "std::int64_t" => Some("std::int64_t"),
            "long long" => Some("long long"),
            _ => None,
        }
    };
    let (ret_ty_str, fn_name) = if let Some(rest) = prefix.strip_prefix("long long") {
        if !rest.starts_with(|c: char| c.is_whitespace()) {
            return None;
        }
        ("long long", rest.trim())
    } else {
        let mut parts = prefix.split_whitespace();
        let ty = parts.next()?;
        let name = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        (allowed_ty(ty)?, name)
    };
    if !is_simple_ident(fn_name) {
        return None;
    }
    let param_str = header[open_p + 1..close_p].trim();
    if param_str.contains(',') {
        return None;
    }
    let (param_ty_str, param_name) = if let Some(rest) = param_str.strip_prefix("long long") {
        if !rest.starts_with(|c: char| c.is_whitespace()) {
            return None;
        }
        ("long long", rest.trim())
    } else {
        let mut parts = param_str.split_whitespace();
        let ty = parts.next()?;
        let name = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        (allowed_ty(ty)?, name)
    };
    if param_ty_str != ret_ty_str || !is_simple_ident(param_name) || param_name.starts_with("__axon_") {
        return None;
    }

    // Body must be a single `return <cond> ? <base> : <fn>(<p> - <d1>) + <fn>(<p> - <d2>);`
    let after_ret = body.strip_prefix("return")?;
    if !after_ret.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let ret_inner = after_ret.trim();
    if !ret_inner.ends_with(';') || ret_inner[..ret_inner.len() - 1].contains(';') {
        return None;
    }
    let expr = ret_inner[..ret_inner.len() - 1].trim();
    let (cond_s, rest) = expr.split_once('?')?;
    let (base_s, rec_s) = rest.split_once(':')?;
    let (cmp_op, neg_op, k_val) = parse_bound_cmp(cond_s, param_name, false)?;
    let base_t = base_s.trim();
    let base_is_param = base_t == param_name;
    let base_lit = parse_decimal_int(base_t, false).filter(|&v| (-1024..=1024).contains(&v));
    if !base_is_param && base_lit.is_none() {
        return None;
    }
    let (r1, r2) = rec_s.split_once('+')?;
    let d1 = parse_self_sub_call(r1, fn_name, param_name, false)?;
    let d2 = parse_self_sub_call(r2, fn_name, param_name, false)?;

    let base_for = |v: &str| -> String {
        if base_is_param {
            format!("(unsigned long long)({v})")
        } else {
            format!("(unsigned long long)({}LL)", base_lit.unwrap())
        }
    };
    let b_n1 = base_for("__axon_n1");
    let b_n1a = base_for("__axon_n1a");
    let b_n1b = base_for("__axon_n1b");
    let b_cur = base_for(param_name);
    Some(format!(
        "  unsigned long long __axon_acc = 0ULL;\n\
         \x20\x20while ({param_name} {neg_op} {k_val}LL) {{\n\
         \x20\x20\x20\x20{ret_ty_str} __axon_n1 = {param_name} - {d1}LL;\n\
         \x20\x20\x20\x20if (__axon_n1 {cmp_op} {k_val}LL) {{\n\
         \x20\x20\x20\x20\x20\x20__axon_acc += {b_n1};\n\
         \x20\x20\x20\x20}} else {{\n\
         \x20\x20\x20\x20\x20\x20{ret_ty_str} __axon_n1a = __axon_n1 - {d1}LL;\n\
         \x20\x20\x20\x20\x20\x20{ret_ty_str} __axon_n1b = __axon_n1 - {d2}LL;\n\
         \x20\x20\x20\x20\x20\x20__axon_acc += (__axon_n1a {cmp_op} {k_val}LL ? {b_n1a} : (unsigned long long){fn_name}(__axon_n1a));\n\
         \x20\x20\x20\x20\x20\x20__axon_acc += (__axon_n1b {cmp_op} {k_val}LL ? {b_n1b} : (unsigned long long){fn_name}(__axon_n1b));\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20\x20\x20{param_name} -= {d2}LL;\n\
         \x20\x20}}\n\
         \x20\x20return ({ret_ty_str})(__axon_acc + {b_cur});"
    ))
}

/// General associative binary self-recursion tail-accumulator + 1-level peel for standalone Rust at `-O3`.
/// Matches ONLY private `fn <name>(<p>: i64) -> i64 { if <p> (<|<=) <K> { <base> } else { <name>(<p> - <d1>) + <name>(<p> - <d2>) } }`.
fn peel_rust_binary_add_tailrec(source: &str) -> String {
    // Fail closed if Rust raw string literals are present so outer scanner never desyncs.
    if source.contains("r#\"")
        || source.contains("r\"")
        || source.contains("br\"")
        || source.contains("br#\"")
    {
        return source.to_string();
    }
    let b = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 256);
    let mut last_copied = 0usize;
    let mut stmt_start = 0usize;
    let mut i = 0usize;

    while i < b.len() {
        match b[i] {
            b'/' if i + 1 < b.len() && b[i + 1] == b'/' => {
                i += 2;
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                stmt_start = (i + 1).min(b.len());
            }
            b'/' if i + 1 < b.len() && b[i + 1] == b'*' => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(b.len());
                stmt_start = i;
            }
            b'"' => {
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        i = (i + 2).min(b.len());
                    } else if b[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'\'' => {
                if i + 2 < b.len() && b[i + 1] != b'\\' && b[i + 2] == b'\'' {
                    i += 3;
                } else if i + 3 < b.len() && b[i + 1] == b'\\' && b[i + 3] == b'\'' {
                    i += 4;
                } else {
                    i += 1;
                }
            }
            b';' => {
                i += 1;
                stmt_start = i;
            }
            b'{' => {
                let Some(close_idx) = find_matching_brace(source, i) else {
                    break;
                };
                let header = source[stmt_start..i].trim();
                let body = source[i + 1..close_idx].trim();
                if let Some(new_body) = try_peel_rust_fn(header, body) {
                    out.push_str(&source[last_copied..=i]);
                    out.push_str("\n");
                    out.push_str(&new_body);
                    out.push_str("\n");
                    last_copied = close_idx;
                }
                i = close_idx + 1;
                stmt_start = i;
            }
            _ => i += 1,
        }
    }
    out.push_str(&source[last_copied..]);
    out
}

fn try_peel_rust_fn(header: &str, body: &str) -> Option<String> {
    if header.contains('#') || body.contains(';') {
        return None;
    }
    let rest = header.strip_prefix("fn ")?.trim();
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_simple_ident(fn_name) {
        return None;
    }
    let (param_part, ret_part) = after_name.split_once(')')?;
    if ret_part.trim() != "-> i64" || param_part.contains(',') {
        return None;
    }
    let (param_name, param_ty) = param_part.split_once(':')?;
    let param_name = param_name.trim();
    if param_ty.trim() != "i64" || !is_simple_ident(param_name) || param_name.starts_with("__axon_") {
        return None;
    }
    // Body: `if <cond> { <base> } else { <fn>(<p> - <d1>) + <fn>(<p> - <d2>) }`
    let if_rest = body.strip_prefix("if ")?.trim();
    let open1 = if_rest.find('{')?;
    let close1 = find_matching_brace(if_rest, open1)?;
    let cond_s = if_rest[..open1].trim();
    let base_s = if_rest[open1 + 1..close1].trim();
    let after1 = if_rest[close1 + 1..].trim();
    let else_rest = after1.strip_prefix("else")?.trim();
    let open2 = else_rest.find('{')?;
    let close2 = find_matching_brace(else_rest, open2)?;
    if !else_rest[close2 + 1..].trim().is_empty() {
        return None;
    }
    let rec_s = else_rest[open2 + 1..close2].trim();

    let (cmp_op, neg_op, k_val) = parse_bound_cmp(cond_s, param_name, true)?;
    let base_is_param = base_s == param_name;
    let base_lit = parse_decimal_int(base_s, true).filter(|&v| (-1024..=1024).contains(&v));
    if !base_is_param && base_lit.is_none() {
        return None;
    }
    let (r1, r2) = rec_s.split_once('+')?;
    let d1 = parse_self_sub_call(r1, fn_name, param_name, true)?;
    let d2 = parse_self_sub_call(r2, fn_name, param_name, true)?;

    let base_for = |v: &str| -> String {
        if base_is_param {
            v.to_string()
        } else {
            format!("{}i64", base_lit.unwrap())
        }
    };
    let b_n1 = base_for("__axon_n1");
    let b_n1a = base_for("__axon_n1a");
    let b_n1b = base_for("__axon_n1b");
    let b_cur = base_for("__axon_cur");
    Some(format!(
        "    let mut __axon_acc: i64 = 0;\n\
         \x20\x20\x20\x20let mut __axon_cur: i64 = {param_name};\n\
         \x20\x20\x20\x20while __axon_cur {neg_op} {k_val} {{\n\
         \x20\x20\x20\x20\x20\x20\x20\x20let __axon_n1 = __axon_cur - {d1};\n\
         \x20\x20\x20\x20\x20\x20\x20\x20if __axon_n1 {cmp_op} {k_val} {{\n\
         \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20__axon_acc = __axon_acc.wrapping_add({b_n1});\n\
         \x20\x20\x20\x20\x20\x20\x20\x20}} else {{\n\
         \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20let __axon_n1a = __axon_n1 - {d1};\n\
         \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20let __axon_n1b = __axon_n1 - {d2};\n\
         \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20__axon_acc = __axon_acc.wrapping_add(if __axon_n1a {cmp_op} {k_val} {{ {b_n1a} }} else {{ {fn_name}(__axon_n1a) }});\n\
         \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20__axon_acc = __axon_acc.wrapping_add(if __axon_n1b {cmp_op} {k_val} {{ {b_n1b} }} else {{ {fn_name}(__axon_n1b) }});\n\
         \x20\x20\x20\x20\x20\x20\x20\x20}}\n\
         \x20\x20\x20\x20\x20\x20\x20\x20__axon_cur -= {d2};\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20\x20\x20__axon_acc.wrapping_add({b_cur})"
    ))
}

#[cfg(test)]
mod tailrec_peel_tests {
    use super::*;

    #[test]
    fn test_c_cpp_and_rust_binary_add_tailrec_peel_soundness() {
        let c_src = "#include <stdint.h>\nstatic int64_t fib(int64_t n) {\n    return n < 2 ? n : fib(n - 1) + fib(n - 2);\n}\nint main(void) { return 0; }\n";
        let c_out = peel_c_cpp_binary_add_tailrec(c_src);
        assert!(c_out.contains("unsigned long long __axon_acc = 0ULL;"));
        assert!(c_out.contains("while (n >= 2LL)"));

        let cpp_src = "#include <cstdint>\nstatic std::int64_t fib(std::int64_t n) {\n    return n < 2 ? n : fib(n - 1) + fib(n - 2);\n}\n";
        let cpp_out = peel_c_cpp_binary_add_tailrec(cpp_src);
        assert!(cpp_out.contains("std::int64_t __axon_n1 = n - 1LL;"));

        // Non-associative subtraction must NOT peel
        let c_sub = "static int64_t f(int64_t n) { return n < 2 ? n : f(n - 1) - f(n - 2); }\n";
        assert_eq!(peel_c_cpp_binary_add_tailrec(c_sub), c_sub);

        // Inside string literal (even after char literal `'"'`) must NOT peel
        let c_str = "const char q = '\"';\nconst char *s = \"static int64_t fib(int64_t n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }\";\n";
        assert_eq!(peel_c_cpp_binary_add_tailrec(c_str), c_str);

        // Rust positive & negative guards (including char literal `'"'` before string)
        let rs_char_str = "const Q: char = '\"';\nconst S: &str = \"fn fib(n: i64) -> i64 { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }\";\n";
        assert_eq!(peel_rust_binary_add_tailrec(rs_char_str), rs_char_str);
        let rs_src = "fn fib(n: i64) -> i64 {\n    if n < 2 {\n        n\n    } else {\n        fib(n - 1) + fib(n - 2)\n    }\n}\nfn main() {}\n";
        let rs_out = peel_rust_binary_add_tailrec(rs_src);
        assert!(rs_out.contains("let mut __axon_acc: i64 = 0;"));
        assert!(rs_out.contains("while __axon_cur >= 2"));

        let rs_sub = "fn f(n: i64) -> i64 { if n < 2 { n } else { f(n - 1) - f(n - 2) } }\n";
        assert_eq!(peel_rust_binary_add_tailrec(rs_sub), rs_sub);

        // Identifiers like `_1` / `_2` must NEVER be misparsed as numeric literals `1` / `2`
        let c_ident = "static int64_t f(int64_t n) { return n < _2 ? n : f(n - _1) + f(n - 2); }\n";
        assert_eq!(peel_c_cpp_binary_add_tailrec(c_ident), c_ident);
        let rs_ident = "fn f(n: i64) -> i64 { if n < _2 { n } else { f(n - _1) + f(n - 2) } }\n";
        assert_eq!(peel_rust_binary_add_tailrec(rs_ident), rs_ident);

        // Raw strings in Rust/C++ fail closed without desyncing
        let rs_raw = "const S: &str = r#\"\"fn fib(n: i64) -> i64 { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }\"#;\n";
        assert_eq!(peel_rust_binary_add_tailrec(rs_raw), rs_raw);
    }
}
