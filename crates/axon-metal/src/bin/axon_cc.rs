//! `axon-cc` — native drop-in `cc` accelerator binary (zero-LLVM, in-process).
//!
//! The Python `tools/axon_shims/axon-cc` wrapper hid the 0.46–0.73ms zero-LLVM
//! compile behind ~16ms of Python startup. This binary performs the whole
//! intercept → parse → lower → emit → write `.o` path in-process with <1ms
//! startup, and falls back to the host compiler with a true `exec(2)` when
//! `AXON_SHIM_RECEIPT_LOG` is unset — i.e. the wrapper literally ceases to exist
//! in the process table on the fallback path.
//!
//! Intercept rule (must match `parse_cc_intercept` tests):
//! `-c` present, exactly ONE `.c` source, `-o <out>` or `-o<out>` present, and no
//! disqualifying flags. Optimization/warning/arch/std flags are allowed so the
//! common `CC="axon-cc" axon-cc -O3 -Wall -c kernel.c -o kernel.o` intercepts.
//!
//! Environment:
//!   AXON_SHIM_CACHE_DIR    — optional content-addressed `.o` cache
//!   AXON_SHIM_RECEIPT_LOG  — optional JSONL receipt log (disables `exec` fallback)
//!   AXON_SHIM_REAL_CC      — host compiler override (default: clang if on PATH, else cc)
#![allow(clippy::needless_range_loop)]

use std::env;
use std::ffi::OsString;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use sha2::{Digest, Sha256};

use axon_metal::{
    emit_metal_x86_64, lower_poly_to_metal, MachineFile, TargetArch,
};
use axon_polyglot::{compile_module_to_x86_64, write_relocatable_elf64_obj};

// ---------------------------------------------------------------------------
// Eligibility classifier
// ---------------------------------------------------------------------------

/// Exact-match disqualifiers. Everything a real `cc` would need that the
/// zero-LLVM in-process path cannot honour: debug info, shared objects, negative
/// PIC/PIE, preprocessor-only modes, dependency-file generation, language selection.
const DISQUALIFYING_FLAGS: &[&str] = &[
    // debug info (-g, -g0..-g3, and anything -g*)
    "-g",
    // position independence / shared objects
    // note: -fPIC, -fpic, -fPIE, -fpie are ACCEPTED: axon-metal x86_64 emits
    // only PC-relative rel32 jumps with zero absolute relocations.
    "-fno-PIC", "-fno-PIE", "-shared",
    // preprocessor / assembly / dependency output
    "-E", "-S", "-M", "-MM", "-MD", "-MMD", "-MF", "-MT", "-MQ",
    // language selection
    "-x",
    // misc non-object outputs
    "-MJ", "-MG",
];

/// Prefix disqualifiers: `-fsanitize*` and any future `-f`-family that the
/// zero-LLVM path does not model. Checked with care so `-fsanitize=` and `-x`
/// are caught even when glued to an argument.
fn has_disqualifying_prefix(arg: &str) -> bool {
    arg.starts_with("-fsanitize") || arg.starts_with("-x") || arg.starts_with("-I")
        || arg.starts_with("-D") || arg.starts_with("-U") || arg.starts_with("-include")
        || arg.starts_with("-isystem") || arg.starts_with("-iquote")
        || arg.starts_with("-imacros") || arg.starts_with("-idirafter")
        || arg.starts_with("--sysroot") || arg.starts_with("-L") || arg.starts_with("-l")
        || arg.starts_with("-Wl,") || arg.starts_with("-X")
        || arg.starts_with("-framework") || arg.starts_with("-F")
        || arg.starts_with("-arch") || arg.starts_with("-m32") || arg.starts_with("-m64")
}

/// Classify a `cc`-style argv for in-process zero-LLVM interception.
///
/// Returns `Some((src_c, out_o))` only for a simple single-source object
/// compile: `-c`, exactly one `.c` input, an explicit `-o`, and no
/// disqualifying flags. Allowed pass-through flags are the ones a plain
/// `CC=axon-cc axon-cc -O3 -Wall -c kernel.c -o kernel.o` uses: `-O*`, `-W*`,
/// `-march=*`, `-mtune=*`, `-std=c*`, `-static`, `-pedantic`, `-ansi`, `-v`,
/// `-pipe`, `-fno-strict-aliasing`, `-fno-stack-protector`, `-fomit-frame-pointer`.
///
/// Note on `-std`: only C dialects (`-std=c89/c99/c11/c17/c2x/gnu89/...`) are
/// allowed; C++ dialects (`-std=c++*`, `-std=g++*`) are disqualifying because
/// the zero-LLVM frontend is C-only.
pub fn parse_cc_intercept(args: &[String]) -> Option<(PathBuf, PathBuf)> {
    parse_cc_intercept_with_opts(args).map(|(src, out, _)| (src, out))
}

/// Parse with fast-math detection. Returns `Some((src, out, fast_math))`.
pub fn parse_cc_intercept_with_opts(args: &[String]) -> Option<(PathBuf, PathBuf, bool)> {
    let mut has_c = false;
    let mut src: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut c_inputs = 0usize;
    let mut fast_math = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();

        if arg.is_empty() {
            i += 1;
            continue;
        }

        // Disqualifiers first — an exact match or a dangerous prefix kills it.
        if DISQUALIFYING_FLAGS.contains(&arg) {
            return None;
        }
        if has_disqualifying_prefix(arg) {
            return None;
        }
        // Any `-g*` (e.g. -gdwarf-4) — but not `-O`-family or allowed -W etc.
        if arg.starts_with("-g") && arg.len() > 2 {
            return None;
        }

        // Fast-math flags: accept but don't disqualify. `-fno-fast-math` is the
        // explicit negation — it clears fast_math regardless of position, so
        // `-ffast-math -fno-fast-math` (and `-Ofast -fno-fast-math`) end up
        // strict, matching real-compiler "last flag wins" semantics rather than
        // silently leaving fast_math on.
        if arg == "-ffast-math" {
            fast_math = true;
            i += 1;
            continue;
        }
        if arg == "-Ofast" {
            fast_math = true;
            i += 1;
            continue;
        }
        if arg == "-fno-fast-math" {
            fast_math = false;
            i += 1;
            continue;
        }

        if arg == "-c" {
            has_c = true;
            i += 1;
            continue;
        }

        if arg == "-o" {
            if i + 1 >= args.len() {
                return None; // -o with no argument
            }
            if out.is_some() {
                return None; // duplicate -o
            }
            out = Some(PathBuf::from(&args[i + 1]));
            i += 2;
            continue;
        }

        if let Some(rest) = arg.strip_prefix("-o") {
            if rest.is_empty() || out.is_some() {
                return None;
            }
            out = Some(PathBuf::from(rest));
            i += 1;
            continue;
        }

        // Allowed pass-through flags (no argument consumed).
        if arg == "-O" || arg.starts_with("-O") && arg.len() > 2 && arg[2..].chars().all(|c| c.is_ascii_digit() || c == 's' || c == 'f')
            || arg.starts_with("-W")
            || arg.starts_with("-march=") || arg.starts_with("-mtune=")
            || arg.starts_with("-mavx") || arg.starts_with("-mavx2") || arg.starts_with("-msse")
            || arg.starts_with("-std=c") && !arg.starts_with("-std=c++")
            || arg.starts_with("-std=gnu")
            || arg == "-static" || arg == "-pedantic" || arg == "-ansi" || arg == "-v"
            || arg == "-pipe"
            || arg == "-fno-strict-aliasing" || arg == "-fno-stack-protector"
            || arg == "-fomit-frame-pointer" || arg == "-fno-common" || arg == "-fwrapv"
            || arg == "-fPIC" || arg == "-fpic" || arg == "-fPIE" || arg == "-fpie"
        {
            i += 1;
            continue;
        }

        // `.c` source input.
        if arg.ends_with(".c") && !arg.starts_with('-') {
            c_inputs += 1;
            if c_inputs > 1 {
                return None; // multiple translation units: no interception
            }
            src = Some(PathBuf::from(arg));
            i += 1;
            continue;
        }

        // Anything else is unrecognized (e.g. `-foo`, positional non-.c):
        // fail closed — let the real compiler decide.
        if arg.starts_with('-') {
            return None;
        }
        // A non-flag, non-.c positional argument (e.g. a .o already listed):
        // not a simple compile; bail.
        return None;
    }

    if !has_c || c_inputs != 1 {
        return None;
    }
    let src = src?;
    let out = out?;
    Some((src, out, fast_math))
}

// ---------------------------------------------------------------------------
// Zero-LLVM compile path
// ---------------------------------------------------------------------------

/// Compile `src` to a relocatable ELF64 object at `out` entirely in-process.
///
/// Pipeline (mirrors `axon-metal build-obj`):
/// 1. `axon_polyglot::parse_c_to_poly_module` — zero-clang C frontend.
/// 2. `lower_poly_to_metal` + `emit_metal_x86_64` (`axon_metal_v15`) when the
///    module lowers and verifies; otherwise fall back to
///    `compile_module_to_x86_64` (`axon_polyglot_x86_64`).
/// 3. `write_relocatable_elf64_obj` writes the `.o`.
///
/// Returns `(backend, wall_micros)` on success. `Err` means "fall back to the
/// host compiler" — never a hard failure.
pub fn try_compile_zero_llvm_obj(
    src: &Path,
    out: &Path,
) -> Result<(&'static str, usize), String> {
    try_compile_zero_llvm_obj_with_opts(src, out, false)
}

pub fn try_compile_zero_llvm_obj_with_opts(
    src: &Path,
    out: &Path,
    fast_math: bool,
) -> Result<(&'static str, usize), String> {
    let t0 = Instant::now();

    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("non-UTF8 source path: {}", src.display()))?;
    let source = fs::read_to_string(src)
        .map_err(|e| format!("cannot read {}: {e}", src.display()))?;

    let mut poly = axon_polyglot::parse_c_to_poly_module(&stem, &source, src.parent())
        .map_err(|e| format!("C parse failed: {e}"))?;
    if fast_math {
        for f in &mut poly.functions {
            f.fast_math = true;
        }
    }
    if poly.functions.is_empty() {
        return Err("no functions in module".into());
    }

    // Primary backend: verified axon.metal lowering + x86_64 emitter.
    let (art, backend) = match lower_poly_to_metal(&poly, TargetArch::X86_64, None)
        .and_then(|(mm, _rep)| {
            emit_metal_x86_64(&mm, Some(&MachineFile::x86_64_avx2()))
                .map(|em| em.artifact)
        }) {
        Ok(artifact) => (artifact, "axon_metal_v15"),
        Err(_) => {
            // Secondary backend: direct polyglot codegen (handles `while`, etc.).
            let artifact = compile_module_to_x86_64(&poly)
                .map_err(|e| format!("zero-LLVM codegen failed: {e}"))?;
            (artifact, "axon_polyglot_x86_64")
        }
    };

    write_relocatable_elf64_obj(&art, out)
        .map_err(|e| format!("ELF64 .o write failed: {e}"))?;
    Ok((backend, t0.elapsed().as_micros() as usize))
}

// ---------------------------------------------------------------------------
// Cache + receipts
// ---------------------------------------------------------------------------

/// Content-addressed cache key for a source blob. The fast-math dimension is
/// folded into the hashed domain tag so a strict and a fast-math `.o` for the
/// SAME source never collide in `AXON_SHIM_CACHE_DIR` (they emit different
/// bytes: `mulsd+addsd` vs fused `vfmadd231sd`).
fn cache_key(source: &[u8], fast_math: bool) -> String {
    let mut h = Sha256::new();
    if fast_math {
        h.update(b"axon-cc-v1-fastmath\n");
    } else {
        h.update(b"axon-cc-v1\n");
    }
    h.update(source);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Cache-first probe: when `AXON_SHIM_CACHE_DIR` holds a previously-built `.o`
/// for this exact source, copy it to `out` and return `Some(backend)`.
/// On miss (or any I/O error) returns `None` so the caller compiles.
fn cache_hit_copy(cache_dir: &Path, source: &[u8], out: &Path, fast_math: bool) -> Option<&'static str> {
    let hex = cache_key(source, fast_math);
    let hit = cache_dir.join(hex);
    if !hit.is_file() {
        return None;
    }
    fs::copy(&hit, out).ok()?;
    Some("cache")
}

/// Store `obj_bytes` under the content-addressed cache key (best-effort).
fn cache_store(cache_dir: &Path, source: &[u8], obj_bytes: &[u8], fast_math: bool) {
    let hex = cache_key(source, fast_math);
    let path = cache_dir.join(&hex);
    if path.is_file() {
        return;
    }
    let _ = fs::create_dir_all(cache_dir);
    let tmp = cache_dir.join(format!("{hex}.tmp.{}", std::process::id()));
    if fs::write(&tmp, obj_bytes).is_ok() {
        let _ = fs::rename(&tmp, &path);
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

/// Append one JSONL receipt line. Best-effort: never fails the compile.
fn log_receipt(
    log_path: &Path,
    intercepted: bool,
    backend: &str,
    cache_hit: bool,
    wall_us: usize,
    rc: i32,
) {
    let entry = serde_json::json!({
        "mode": "cc",
        "intercepted": intercepted,
        "backend": backend,
        "cache_hit": cache_hit,
        "wall_ms": (wall_us as f64 / 1000.0).floor() as u64,
        "wall_us": wall_us,
        "rc": rc,
    });
    if let Ok(line) = serde_json::to_string(&entry) {
        use std::io::Write;
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
        {
            let _ = writeln!(f, "{line}");
        }
    }
}

// ---------------------------------------------------------------------------
// Host-compiler fallback
// ---------------------------------------------------------------------------

/// Resolve the host compiler: `AXON_SHIM_REAL_CC` if set, else `clang` when
/// on PATH, else `cc`.
fn real_cc_program() -> OsString {
    if let Ok(p) = env::var("AXON_SHIM_REAL_CC") {
        if !p.is_empty() {
            return OsString::from(p);
        }
    }
    if which_on_path("clang").is_some() {
        return OsString::from("clang");
    }
    OsString::from("cc")
}

fn which_on_path(prog: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(prog);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Transparent fallback. When `AXON_SHIM_RECEIPT_LOG` is unset this `exec`s the
/// host compiler so the process image is replaced — zero wrapper overhead, the
/// process never returns through this binary. When the receipt log IS set we
/// must survive to write the receipt, so we `status()` instead and exit with
/// the child's code.
fn fallback_exec(args: &[String], wall_us: usize) -> ! {
    let real = real_cc_program();
    let receipt = env::var_os("AXON_SHIM_RECEIPT_LOG").map(PathBuf::from);

    let mut cmd = Command::new(&real);
    for a in args {
        cmd.arg(a);
    }

    if receipt.is_none() {
        let err = cmd.exec();
        // exec() only returns on error.
        let e = format!("{err}");
        eprintln!("axon-cc: exec {real:?} failed: {e}");
        std::process::exit(127);
    }

    let log = receipt.unwrap();
    match cmd.status() {
        Ok(status) => {
            let rc = status.code().unwrap_or(1);
            log_receipt(&log, false, "fallback", false, wall_us, rc);
            std::process::exit(rc);
        }
        Err(e) => {
            log_receipt(&log, false, "fallback", false, wall_us, 127);
            eprintln!("axon-cc: spawn {real:?} failed: {e}");
            std::process::exit(127);
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn run(args: &[String]) -> ! {
    let t0 = Instant::now();
    let receipt = env::var_os("AXON_SHIM_RECEIPT_LOG").map(PathBuf::from);
    let cache_dir = env::var_os("AXON_SHIM_CACHE_DIR").map(PathBuf::from);

    let Some((src, out, fast_math)) = parse_cc_intercept_with_opts(args) else {
        fallback_exec(args, t0.elapsed().as_micros() as usize)
    };

    // Cache-first: a previously-built `.o` for this exact source wins.
    if let Some(dir) = &cache_dir {
        if let Ok(source) = fs::read(&src) {
            if let Some(backend) = cache_hit_copy(dir, &source, &out, fast_math) {
                let wall = t0.elapsed().as_micros() as usize;
                if let Some(log) = &receipt {
                    log_receipt(log, true, backend, true, wall, 0);
                }
                std::process::exit(0);
            }
        }
    }

    // In-process zero-LLVM compile.
    match try_compile_zero_llvm_obj_with_opts(&src, &out, fast_math) {
        Ok((backend, _us)) => {
            // Store the fresh object for future runs (best-effort).
            if let Some(dir) = &cache_dir {
                if let (Ok(obj_bytes), Ok(source)) = (fs::read(&out), fs::read(&src)) {
                    cache_store(dir, &source, &obj_bytes, fast_math);
                }
            }
            let wall = t0.elapsed().as_micros() as usize;
            if let Some(log) = &receipt {
                log_receipt(log, true, backend, false, wall, 0);
            }
            std::process::exit(0);
        }
        Err(_compile_err) => {
            // Zero-LLVM path cannot handle this source: hand off to the host
            // compiler transparently.
            fallback_exec(args, t0.elapsed().as_micros() as usize)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    run(&args)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    // -- eligibility -------------------------------------------------------

    #[test]
    fn accepts_plain_optimized_compile() {
        let args = s(&["-O3", "-Wall", "-c", "kernel.c", "-o", "kernel.o"]);
        let (src, out) = parse_cc_intercept(&args).expect("should intercept");
        assert_eq!(src, PathBuf::from("kernel.c"));
        assert_eq!(out, PathBuf::from("kernel.o"));
    }

    #[test]
    fn accepts_glued_dash_o() {
        let args = s(&["-O3", "-c", "-okernel.o", "kernel.c"]);
        let (src, out) = parse_cc_intercept(&args).expect("should intercept");
        assert_eq!(src, PathBuf::from("kernel.c"));
        assert_eq!(out, PathBuf::from("kernel.o"));
    }

    #[test]
    fn accepts_arch_and_std_flags() {
        let args = s(&[
            "-O2", "-march=x86-64-v3", "-mtune=native", "-std=c11", "-c", "a.c", "-o", "a.o",
        ]);
        assert!(parse_cc_intercept(&args).is_some());
    }

    #[test]
    fn rejects_debug_info() {
        assert!(parse_cc_intercept(&s(&["-g", "-c", "a.c", "-o", "a.o"])).is_none());
        assert!(parse_cc_intercept(&s(&["-g3", "-c", "a.c", "-o", "a.o"])).is_none());
        assert!(parse_cc_intercept(&s(&["-gdwarf-4", "-c", "a.c", "-o", "a.o"])).is_none());
    }

    #[test]
    fn rejects_pic_pie_shared() {
        for f in ["-fno-PIC", "-fno-PIE", "-shared"] {
            assert!(
                parse_cc_intercept(&s(&[f, "-c", "a.c", "-o", "a.o"])).is_none(),
                "{f} must disqualify"
            );
        }
    }

    #[test]
    fn accepts_fpic_fpie_and_emits_zero_reloc_elf64() {
        // 1. Verify interception works for all PIC/PIE flags
        for flag in ["-fPIC", "-fpic", "-fPIE", "-fpie"] {
            let args = s(&["-O3", flag, "-c", "a.c", "-o", "a.o"]);
            let result = parse_cc_intercept(&args);
            assert!(result.is_some(), "{flag} should be accepted");
            let (src, out) = result.unwrap();
            assert_eq!(src, PathBuf::from("a.c"));
            assert_eq!(out, PathBuf::from("a.o"));
        }

        // 2. Verify compiled ELF64 has valid magic and zero .rela.* sections
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("axon_cc_pic_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("tmpdir");
        
        let c_path = dir.join("test.c");
        let o_path = dir.join("test.o");
        fs::write(&c_path, "int add(int a, int b) { return a + b; }").expect("write c");
        
        let (_backend, _) = try_compile_zero_llvm_obj(&c_path, &o_path)
            .unwrap_or_else(|e| panic!("compile failed: {e}"));
        
        let elf_bytes = fs::read(&o_path).expect("read .o");
        assert_eq!(&elf_bytes[0..4], b"\x7fELF", "must be ELF64");
        
        // Check for zero .rela.* sections (no absolute relocations)
        // ELF64 header layout:
        //   e_shoff   at 0x28..0x30 (u64, section header table offset)
        //   e_shentsize at 0x3A..0x3C (u16)
        //   e_shnum   at 0x3C..0x3E (u16)
        let sh_offset = u64::from_le_bytes(elf_bytes[0x28..0x30].try_into().unwrap());
        let sh_entsize = u16::from_le_bytes(elf_bytes[0x3A..0x3C].try_into().unwrap());
        let shnum = u16::from_le_bytes(elf_bytes[0x3C..0x3E].try_into().unwrap());
        assert!(sh_offset > 0 && sh_entsize >= 64 && shnum > 0, "invalid ELF64 section table");
        
        let mut rela_sections = 0;
        if sh_offset > 0 && sh_entsize >= 64 {
            for i in 0..shnum {
                let off = (sh_offset + i as u64 * sh_entsize as u64) as usize;
                if off + 64 > elf_bytes.len() { break; }
                // Check section type at offset 4 (SHT_RELA=4, SHT_REL=9)
                let sh_type = u32::from_le_bytes(elf_bytes[off+4..off+8].try_into().unwrap());
                if sh_type == 4 || sh_type == 9 {
                    rela_sections += 1;
                }
            }
        }
        
        assert_eq!(rela_sections, 0, "axon-metal must emit zero relocation sections");
        
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_sanitize() {
        assert!(parse_cc_intercept(&s(&["-fsanitize=address", "-c", "a.c", "-o", "a.o"])).is_none());
        assert!(parse_cc_intercept(&s(&["-fsanitize=thread", "-c", "a.c", "-o", "a.o"])).is_none());
    }

    #[test]
    fn rejects_dependency_and_preproc_modes() {
        for f in ["-MD", "-MMD", "-MF", "-MT", "-MQ", "-M", "-MM", "-E", "-S"] {
            assert!(
                parse_cc_intercept(&s(&[f, "-c", "a.c", "-o", "a.o"])).is_none(),
                "{f} must disqualify"
            );
        }
    }

    #[test]
    fn rejects_include_and_defines() {
        assert!(parse_cc_intercept(&s(&["-I/inc", "-c", "a.c", "-o", "a.o"])).is_none());
        assert!(parse_cc_intercept(&s(&["-DFOO=1", "-c", "a.c", "-o", "a.o"])).is_none());
        assert!(parse_cc_intercept(&s(&["-include", "hdr.h", "-c", "a.c", "-o", "a.o"])).is_none());
        assert!(parse_cc_intercept(&s(&["-isystem", "/usr/x", "-c", "a.c", "-o", "a.o"])).is_none());
    }

    #[test]
    fn rejects_multiple_c_inputs() {
        assert!(parse_cc_intercept(&s(&["-c", "a.c", "b.c", "-o", "a.o"])).is_none());
    }

    #[test]
    fn rejects_missing_c_or_o() {
        assert!(parse_cc_intercept(&s(&["-c", "kernel.c"])).is_none()); // no -o
        assert!(parse_cc_intercept(&s(&["-O2", "-o", "a.o", "a.c"])).is_none()); // no -c
        assert!(parse_cc_intercept(&s(&["-O2", "-c", "-o", "a.o"])).is_none()); // no source
    }

    #[test]
    fn rejects_cpp_std() {
        assert!(parse_cc_intercept(&s(&["-std=c++17", "-c", "a.c", "-o", "a.o"])).is_none());
    }

    // -- end-to-end zero-LLVM compile + cc link + execute ------------------

    /// Compile `src_text` through the in-process pipeline, link with the host
    /// `cc`, run, and return stdout. Both kernels must print `WrongAcc == 0`.
    /// Compile `src_text` through the in-process pipeline, link with a small
    /// native harness, run, and return `(backend, harness_stdout)`.
    ///
    /// The zero-LLVM backends emit no `printf`/string literals, so the compiled
    /// object exports a `wrongacc` probe returning 0 on bit-exact match (the
    /// repo-wide convention: metalbench "fails closed with exit code 1 if any
    /// kernel reports WrongAcc > 0"). The harness prints `WrongAcc == <n>` and
    /// propagates the probe's exit code.
    fn compile_link_run(src_text: &str) -> (String, String) {
        if env::var_os("AXON_CC_DEBUG").is_some() {
            eprintln!("--- source ---\n{src_text}");
        }
        // Unique per test invocation: `std::process::id()` is shared by every
        // test in this harness process, so parallel tests would otherwise race
        // on `remove_dir_all`/write of the same temp tree. The atomic counter
        // makes each call's directory distinct even under `--test-threads=N`.
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axon_cc_e2e_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("tmpdir");
        let c_path = dir.join("kernel.c");
        let o_path = dir.join("kernel.o");
        let harness_path = dir.join("harness.c");
        let exe = dir.join("kernel");
        fs::write(&c_path, src_text).expect("write c");

        let (backend, us) = try_compile_zero_llvm_obj(&c_path, &o_path)
            .unwrap_or_else(|e| panic!("zero-LLVM compile failed: {e}"));
        if env::var_os("AXON_CC_DEBUG").is_some() {
            eprintln!("backend={backend} us={us}");
        }
        assert!(o_path.is_file(), ".o not written");
        // Sanity: it must be an ELF object.
        let elf = fs::read(&o_path).expect("read .o");
        assert_eq!(&elf[0..4], b"\x7fELF", "not an ELF file (backend={backend})");

        // Native harness: calls the zero-LLVM probe, prints the verdict, and
        // propagates its exit code (0 == bit-exact).
        fs::write(
            &harness_path,
            "#include <stdio.h>\n\
             long long wrongacc(void);\n\
             int main(void) {\n\
                 long long acc = wrongacc();\n\
                 printf(\"WrongAcc == %lld\\n\", acc);\n\
                 return acc == 0 ? 0 : 1;\n\
             }\n",
        )
        .expect("write harness");

        let cc = if which_on_path("cc").is_some() { "cc" } else { "clang" };
        let status = Command::new(cc)
            .arg(o_path.as_os_str())
            .arg(harness_path.as_os_str())
            .arg("-o")
            .arg(exe.as_os_str())
            .status()
            .expect("spawn cc link");
        assert!(status.success(), "host link failed with {cc}");

        let output = Command::new(&exe).output().expect("run linked exe");
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let _ = fs::remove_dir_all(&dir);
        (backend.to_string(), stdout)
    }

    // Straight-line kernel: arithmetic only — NO calls, NO `if` (the v15
    // lowering is fail-closed on `Call` exprs and on branch-mutated vars;
    // that is exactly what `axon_polyglot_x86_64` exists for). Exports
    // `wrongacc` returning 0 on bit-exact match.
    const STRAIGHT_KERNEL: &str = "\
long long wrongacc(void) {
    long long acc = 0;
    acc = acc + 3;
    acc = acc * 7;
    acc = acc - 5;
    return acc - 16;
}
";

    // Loop kernel: `while` + a helper call — both unsupported by the v15
    // lowering (fail-closed), so this MUST fall through to
    // `axon_polyglot_x86_64`. Returns 0 on bit-exact match (sum 0..4 = 10).
    const LOOP_KERNEL: &str = "\
long long helper(long long x) {
    return x + 1;
}

long long wrongacc(void) {
    long long acc = 0;
    long long i = 0;
    while (i < 5) {
        acc = acc + helper(i);
        i = i + 1;
    }
    return acc - 15;
}
";

    #[test]
    fn e2e_straight_line_kernel_via_metal_v15() {
        let (backend, stdout) = compile_link_run(STRAIGHT_KERNEL);
        assert_eq!(backend, "axon_metal_v15");
        // Straight-line arithmetic lowers cleanly; the linked program runs.
        assert_eq!(stdout, "WrongAcc == 0", "unexpected stdout: {stdout:?}");
    }

    #[test]
    fn e2e_while_loop_kernel_via_polyglot_x86_64() {
        let (backend, stdout) = compile_link_run(LOOP_KERNEL);
        assert_eq!(backend, "axon_polyglot_x86_64");
        assert_eq!(stdout, "WrongAcc == 0", "unexpected stdout: {stdout:?}");
    }

    #[test]
    fn e2e_fallback_on_unsupported_source() {
        // A `.c` file the zero-LLVM frontend cannot handle must yield Err so
        // the shim falls back — here we just assert the pipeline reports Err
        // (or succeeds) without panicking, and that eligibility rejects flags.
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("axon_cc_fb_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("tmpdir");
        let c_path = dir.join("bad.c");
        fs::write(&c_path, "this is not C at all !!!").expect("write");
        let o_path = dir.join("bad.o");
        let res = try_compile_zero_llvm_obj(&c_path, &o_path);
        assert!(res.is_err(), "garbage source must not compile in-process");
        assert!(!o_path.is_file(), "no .o may be written on failure");
        let _ = fs::remove_dir_all(&dir);
    }

    // -- fast-math flag parsing ------------------------------------------

    #[test]
    fn accepts_ffast_math_flag() {
        let args = s(&["-O3", "-ffast-math", "-c", "foo.c", "-o", "foo.o"]);
        let (src, out, fast_math) = parse_cc_intercept_with_opts(&args)
            .expect("should intercept with -ffast-math");
        assert_eq!(src, PathBuf::from("foo.c"));
        assert_eq!(out, PathBuf::from("foo.o"));
        assert!(fast_math, "-ffast-math must set fast_math = true");
    }

    #[test]
    fn accepts_ofast_flag() {
        let args = s(&["-Ofast", "-c", "foo.c", "-o", "foo.o"]);
        let (src, out, fast_math) = parse_cc_intercept_with_opts(&args)
            .expect("should intercept with -Ofast");
        assert_eq!(src, PathBuf::from("foo.c"));
        assert_eq!(out, PathBuf::from("foo.o"));
        assert!(fast_math, "-Ofast must set fast_math = true");
    }

    #[test]
    fn no_fast_math_without_flag() {
        let args = s(&["-O3", "-c", "foo.c", "-o", "foo.o"]);
        let (_, _, fast_math) = parse_cc_intercept_with_opts(&args)
            .expect("should intercept plain -O3");
        assert!(!fast_math, "plain -O3 must not set fast_math");
    }

    // -- fast-math negation ----------------------------------------------

    #[test]
    fn fno_fast_math_resets_after_ffast_math() {
        let args = s(&["-O3", "-ffast-math", "-fno-fast-math", "-c", "foo.c", "-o", "foo.o"]);
        let (src, out, fast_math) = parse_cc_intercept_with_opts(&args)
            .expect("should intercept -ffast-math -fno-fast-math");
        assert_eq!(src, PathBuf::from("foo.c"));
        assert_eq!(out, PathBuf::from("foo.o"));
        assert!(!fast_math, "-fno-fast-math must reset fast_math to false");
    }

    #[test]
    fn fno_fast_math_resets_after_ofast() {
        let args = s(&["-Ofast", "-fno-fast-math", "-c", "foo.c", "-o", "foo.o"]);
        let (_, _, fast_math) = parse_cc_intercept_with_opts(&args)
            .expect("should intercept -Ofast -fno-fast-math");
        assert!(!fast_math, "-fno-fast-math must reset fast_math to false");
    }

    #[test]
    fn fast_math_sticks_when_no_negation() {
        let args = s(&["-O3", "-fno-fast-math", "-ffast-math", "-c", "foo.c", "-o", "foo.o"]);
        let (_, _, fast_math) = parse_cc_intercept_with_opts(&args)
            .expect("should intercept -fno-fast-math -ffast-math");
        assert!(fast_math, "later -ffast-math must re-enable fast_math");
    }

    // -- cache key ------------------------------------------------------------

    #[test]
    fn cache_key_separates_fast_math_domain() {
        let src = b"double mac(double a, double b, double c) { return a * b + c; }\n";
        let strict = cache_key(src, false);
        let fast = cache_key(src, true);
        assert_ne!(strict, fast, "cache keys must not collide between strict and fast-math");
        // Determinism + shape sanity (hex digest).
        assert_eq!(strict, cache_key(src, false));
        assert_eq!(fast, cache_key(src, true));
        assert_eq!(strict.len(), 64, "sha256 hex digest must be 64 chars");
        assert!(strict.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(fast.chars().all(|c| c.is_ascii_hexdigit()));
    }

    // -- fast-math produces different .o bytes ---------------------------

    #[test]
    fn fast_math_produces_different_object_bytes() {
        const MAC_SRC: &str = "double mac(double a, double b, double c) { return a * b + c; }\n";
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("axon_cc_fm_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("tmpdir");
        let c_path = dir.join("mac.c");
        fs::write(&c_path, MAC_SRC).expect("write c");

        // Strict compile (fast_math = false) → mulsd + addsd
        let o_strict = dir.join("mac_strict.o");
        let (backend_s, _) = try_compile_zero_llvm_obj_with_opts(&c_path, &o_strict, false)
            .unwrap_or_else(|e| panic!("strict compile failed: {e}"));
        assert_eq!(backend_s, "axon_metal_v15", "strict must use metal v15 backend");

        // Fast-math compile (fast_math = true) → vfmadd231sd
        let o_fast = dir.join("mac_fast.o");
        let (backend_f, _) = try_compile_zero_llvm_obj_with_opts(&c_path, &o_fast, true)
            .unwrap_or_else(|e| panic!("fast-math compile failed: {e}"));
        assert_eq!(backend_f, "axon_metal_v15", "fast-math must use metal v15 backend");

        // Both must produce valid ELF objects
        let bytes_s = fs::read(&o_strict).expect("read strict .o");
        let bytes_f = fs::read(&o_fast).expect("read fast .o");
        assert_eq!(&bytes_s[0..4], b"\x7fELF", "strict .o must be ELF");
        assert_eq!(&bytes_f[0..4], b"\x7fELF", "fast .o must be ELF");

        // The two .o files MUST differ (FMA fusion changes instruction encoding)
        assert_ne!(
            bytes_s, bytes_f,
            "strict (mulsd+addsd) and fast-math (vfmadd231sd) must produce different bytes"
        );

        // Cache keys must not collide (via the shared helper, not duplicated hashing).
        let hex_strict = cache_key(MAC_SRC.as_bytes(), false);
        let hex_fast = cache_key(MAC_SRC.as_bytes(), true);
        assert_ne!(hex_strict, hex_fast, "cache keys must not collide between strict and fast-math");

        let _ = fs::remove_dir_all(&dir);
    }
}
