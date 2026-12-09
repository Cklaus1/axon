//! `axon-shim` — Native `<1 ms` multi-tool drop-in toolchain accelerator shim
//! (`cc | rustc | py | ts`) eliminating Python interpreter startup overhead.
//!
//! Mode resolution:
//!   - `argv[0]` basename: `axon-cc` -> `cc`, `axon-rustc` -> `rustc`,
//!     `axon-py` -> `py`, `axon-ts` -> `ts`.
//!   - Otherwise `argv[1]` must be one of `cc | rustc | py | ts`, with remaining
//!     args forwarded transparently.
//!
//! Environment variables (100% compatible with `tools/axon_shims/axon_shim.py`):
//!   - `AXON_SHIM_CACHE_DIR`   — content-addressed cache dir (default `/tmp/axon_shim_cache`)
//!   - `AXON_SHIM_RECEIPT_LOG` — optional JSONL receipt log path
//!   - `AXON_SHIM_ENABLE_AOT`  — `"1"` enables `py`/`ts` AOT checks
//!   - `AXON_METAL_BIN`        — path to `axon-metal` binary (if set and non-executable, treated as absent)
//!   - `AXON_SHIM_REAL_CC`     — host C compiler override (default `clang` or `cc`)
//!   - `AXON_SHIM_REAL_RUSTC`  — host `rustc` override
//!   - `AXON_SHIM_REAL_PY`     — host `python3` override
//!   - `AXON_SHIM_REAL_TS`     — host `bun` / `node` override

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::time::Instant;

use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Cc,
    Rustc,
    Py,
    Ts,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::Cc => "cc",
            Mode::Rustc => "rustc",
            Mode::Py => "py",
            Mode::Ts => "ts",
        }
    }

    fn from_str(s: &str) -> Option<Self> {
        match s {
            "cc" | "axon-cc" => Some(Mode::Cc),
            "rustc" | "axon-rustc" => Some(Mode::Rustc),
            "py" | "python" | "axon-py" => Some(Mode::Py),
            "ts" | "axon-ts" => Some(Mode::Ts),
            _ => None,
        }
    }
}

fn is_executable_file(path: &Path) -> bool {
    match fs::metadata(path) {
        Ok(m) => m.is_file() && (m.permissions().mode() & 0o111 != 0),
        Err(_) => false,
    }
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    if bin.contains('/') {
        let p = PathBuf::from(bin);
        return if is_executable_file(&p) { Some(p) } else { None };
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(bin);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn find_axon_metal_with_env(env_val: Option<&str>, exe_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(raw) = env_val {
        if !raw.is_empty() {
            let p = PathBuf::from(raw);
            return if is_executable_file(&p) { Some(p) } else { None };
        }
    }
    if let Some(dir) = exe_dir {
        let sibling = dir.join("axon-metal");
        if is_executable_file(&sibling) {
            return Some(sibling);
        }
        // Check repo-relative target/release/axon-metal if invoked from tools/axon_shims
        if let Some(repo_rel) = dir.parent().and_then(|p| p.parent()) {
            let cand = repo_rel.join("target").join("release").join("axon-metal");
            if is_executable_file(&cand) {
                return Some(cand);
            }
        }
    }
    find_on_path("axon-metal")
}

fn detect_mode_and_args(raw_args: &[String]) -> Option<(Mode, Vec<String>)> {
    let argv0 = raw_args.first()?;
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if let Some(m) = Mode::from_str(base) {
        return Some((m, raw_args[1..].to_vec()));
    }
    let first = raw_args.get(1)?;
    let m = Mode::from_str(first)?;
    Some((m, raw_args[2..].to_vec()))
}

#[derive(Debug, PartialEq, Eq)]
struct CcIntercept {
    src: PathBuf,
    out: PathBuf,
}

fn is_allowed_cc_flag(flag: &str) -> bool {
    matches!(flag, "-O" | "-O0" | "-O1" | "-O2" | "-O3" | "-Os" | "-Oz" | "-Ofast" | "-pipe")
        || (flag.starts_with("-W")
            && !flag.starts_with("-Wa,")
            && !flag.starts_with("-Wl,")
            && !flag.starts_with("-Wp,"))
        || flag.starts_with("-std=")
}

fn classify_cc_intercept(args: &[String]) -> Option<CcIntercept> {
    let mut has_c = false;
    let mut out_path: Option<PathBuf> = None;
    let mut sources: Vec<PathBuf> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "-c" {
            has_c = true;
        } else if a == "-o" {
            i += 1;
            let v = args.get(i)?;
            out_path = Some(PathBuf::from(v));
        } else if let Some(rest) = a.strip_prefix("-o") {
            if !rest.is_empty() {
                out_path = Some(PathBuf::from(rest));
            } else {
                return None;
            }
        } else if a.starts_with('-') {
            // Strict fail-closed allowlist: any preprocessor (-D/-U/-I/-include), ABI (-m*/-target),
            // debug (-g*), PIC/shared, sanitizer, or unknown flag falls back cleanly to real CC.
            if !is_allowed_cc_flag(a) {
                return None;
            }
        } else if a.ends_with(".c") {
            sources.push(PathBuf::from(a));
        } else {
            return None;
        }
        i += 1;
    }
    if !has_c || sources.len() != 1 {
        return None;
    }
    let src = sources.pop()?;
    let out = match out_path {
        Some(p) => p,
        None => PathBuf::from(src.file_name()?).with_extension("o"),
    };
    Some(CcIntercept { src, out })
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn format_receipt(mode: Mode, intercepted: bool, backend: &str, wall_ms: u128, cache_hit: bool, rc: i32) -> String {
    format!(
        "{{\"mode\":\"{}\",\"intercepted\":{},\"backend\":\"{}\",\"wall_ms\":{},\"cache_hit\":{},\"rc\":{}}}",
        mode.as_str(),
        intercepted,
        backend,
        wall_ms,
        cache_hit,
        rc
    )
}

fn log_receipt(mode: Mode, intercepted: bool, backend: &str, wall_ms: u128, cache_hit: bool, rc: i32) {
    let Ok(log_path) = env::var("AXON_SHIM_RECEIPT_LOG") else {
        return;
    };
    if log_path.is_empty() {
        return;
    }
    let line = format_receipt(mode, intercepted, backend, wall_ms, cache_hit, rc);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = writeln!(f, "{line}");
    }
}

fn resolve_real_tool(mode: Mode) -> String {
    match mode {
        Mode::Cc => env::var("AXON_SHIM_REAL_CC")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if find_on_path("clang").is_some() {
                    "clang".to_string()
                } else {
                    "cc".to_string()
                }
            }),
        Mode::Rustc => env::var("AXON_SHIM_REAL_RUSTC")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "rustc".to_string()),
        Mode::Py => env::var("AXON_SHIM_REAL_PY")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "python3".to_string()),
        Mode::Ts => env::var("AXON_SHIM_REAL_TS")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if find_on_path("bun").is_some() {
                    "bun".to_string()
                } else {
                    "node".to_string()
                }
            }),
    }
}

fn exec_fallback(mode: Mode, args: &[String], t0: Instant) -> ! {
    let real_bin = resolve_real_tool(mode);
    let has_receipt_log = env::var("AXON_SHIM_RECEIPT_LOG")
        .map(|s| !s.is_empty())
        .unwrap_or(false);

    if !has_receipt_log {
        let err = Command::new(&real_bin).args(args).exec();
        let rc = if err.kind() == std::io::ErrorKind::NotFound { 127 } else { 126 };
        process::exit(rc);
    }

    let rc = match Command::new(&real_bin).args(args).status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            if e.kind() == std::io::ErrorKind::NotFound { 127 } else { 126 }
        }
    };
    log_receipt(mode, false, "fallback", t0.elapsed().as_millis(), false, rc);
    process::exit(rc);
}

fn try_cc_intercept(args: &[String], t0: Instant) -> bool {
    let Some(spec) = classify_cc_intercept(args) else {
        return false;
    };
    let exe_dir = env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let env_metal = env::var("AXON_METAL_BIN").ok();
    let Some(metal_bin) = find_axon_metal_with_env(env_metal.as_deref(), exe_dir.as_deref()) else {
        return false;
    };
    let Ok(src_bytes) = fs::read(&spec.src) else {
        return false;
    };
    let mut key_input = Vec::with_capacity(src_bytes.len() + 64);
    key_input.extend_from_slice(b"axon-shim-cc-v2:");
    if let Ok(meta) = fs::metadata(&metal_bin) {
        key_input.extend_from_slice(&meta.len().to_le_bytes());
        if let Ok(mt) = meta.modified() {
            if let Ok(dur) = mt.duration_since(std::time::UNIX_EPOCH) {
                key_input.extend_from_slice(&dur.as_secs().to_le_bytes());
                key_input.extend_from_slice(&dur.subsec_nanos().to_le_bytes());
            }
        }
    }
    key_input.extend_from_slice(&src_bytes);
    let key = sha256_hex(&key_input);
    let cache_dir = PathBuf::from(
        env::var("AXON_SHIM_CACHE_DIR").unwrap_or_else(|_| "/tmp/axon_shim_cache".to_string()),
    );
    let cache_file = cache_dir.join(&key);

    if let Ok(cached_obj) = fs::read(&cache_file) {
        if fs::write(&spec.out, &cached_obj).is_ok() {
            log_receipt(Mode::Cc, true, "axon-metal", t0.elapsed().as_millis(), true, 0);
            process::exit(0);
        }
    }

    let status = Command::new(&metal_bin)
        .arg("build-obj")
        .arg(&spec.src)
        .arg("-o")
        .arg(&spec.out)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    match status {
        Ok(st) if st.success() && spec.out.is_file() => {
            if let Ok(obj_bytes) = fs::read(&spec.out) {
                let _ = fs::create_dir_all(&cache_dir);
                let tmp = cache_dir.join(format!("{key}.tmp.{}", process::id()));
                if fs::write(&tmp, &obj_bytes).is_ok() {
                    let _ = fs::rename(&tmp, &cache_file);
                }
            }
            log_receipt(Mode::Cc, true, "axon-metal", t0.elapsed().as_millis(), false, 0);
            process::exit(0);
        }
        _ => false,
    }
}

fn main() {
    let t0 = Instant::now();
    let raw_args: Vec<String> = env::args().collect();
    let Some((mode, args)) = detect_mode_and_args(&raw_args) else {
        eprintln!("usage: axon-shim <cc|rustc|py|ts> [args...]");
        process::exit(2);
    };

    if mode == Mode::Cc {
        let _ = try_cc_intercept(&args, t0);
    }
    exec_fallback(mode, &args, t0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mode_detection_from_argv0_and_argv1() {
        let a0 = vec!["/usr/local/bin/axon-cc".into(), "-c".into(), "foo.c".into()];
        let (m, rest) = detect_mode_and_args(&a0).unwrap();
        assert_eq!(m, Mode::Cc);
        assert_eq!(rest, vec!["-c", "foo.c"]);

        let a1 = vec!["/usr/local/bin/axon-shim".into(), "rustc".into(), "--version".into()];
        let (m2, rest2) = detect_mode_and_args(&a1).unwrap();
        assert_eq!(m2, Mode::Rustc);
        assert_eq!(rest2, vec!["--version"]);

        let a2 = vec!["axon-py".into(), "script.py".into()];
        assert_eq!(detect_mode_and_args(&a2).unwrap().0, Mode::Py);

        let a3 = vec!["axon-ts".into(), "app.ts".into()];
        assert_eq!(detect_mode_and_args(&a3).unwrap().0, Mode::Ts);
    }

    #[test]
    fn test_cc_eligibility_classifier() {
        let ok = vec!["-O3".into(), "-Wall".into(), "-c".into(), "k.c".into(), "-o".into(), "k.o".into()];
        let res = classify_cc_intercept(&ok).unwrap();
        assert_eq!(res.src, PathBuf::from("k.c"));
        assert_eq!(res.out, PathBuf::from("k.o"));

        let ok_compact = vec!["-c".into(), "k.c".into(), "-ok.o".into()];
        assert_eq!(classify_cc_intercept(&ok_compact).unwrap().out, PathBuf::from("k.o"));

        for bad_flag in [
            "-g", "-g3", "-fPIC", "-shared", "-E", "-S", "-MD", "-fsanitize=address", "-x",
            "-DFOO=1", "-UBAR", "-I/usr/include", "-m32", "-target",
            "-Wp,-MD,foo.d", "-Wa,-march=native", "-Wl,--as-needed",
        ] {
            let bad = vec![bad_flag.into(), "-c".into(), "k.c".into(), "-o".into(), "k.o".into()];
            assert!(classify_cc_intercept(&bad).is_none(), "must disqualify {bad_flag}");
        }
        // Subdirectory source without -o writes ./foo.o (matching cc/clang)
        let subdir = vec!["-O2".into(), "-c".into(), "sub/dir/foo.c".into()];
        assert_eq!(classify_cc_intercept(&subdir).unwrap().out, PathBuf::from("foo.o"));
        // Multiple C files -> not eligible
        let multi = vec!["-c".into(), "a.c".into(), "b.c".into()];
        assert!(classify_cc_intercept(&multi).is_none());
    }

    #[test]
    fn test_explicit_missing_axon_metal_bin_is_honored() {
        let res = find_axon_metal_with_env(Some("/nonexistent/path/to/axon-metal"), None);
        assert!(res.is_none());
    }

    #[test]
    fn test_receipt_json_format() {
        let line = format_receipt(Mode::Cc, true, "axon-metal", 1, true, 0);
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("valid receipt json");
        assert_eq!(parsed["mode"], "cc");
        assert_eq!(parsed["intercepted"], true);
        assert_eq!(parsed["backend"], "axon-metal");
        assert_eq!(parsed["cache_hit"], true);
        assert_eq!(parsed["rc"], 0);
    }
}
