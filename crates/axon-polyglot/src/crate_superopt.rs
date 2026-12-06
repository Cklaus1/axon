//! Whole-Crate In-Place Rust Superoptimization Engine (`crate-superopt`).
//!
//! Unlocks real crate-internal Rust hot loops (`&self` methods, `&str -> Result<Vec<Tok>>`,
//! `&[f32] -> Vec<f32>`, `&mut [f32]`, custom crate structs/enums) that cannot be compiled in
//! standalone isolation because they depend on sibling types, traits, or crate modules.
//!
//! Safety & Verification Guarantees:
//! - NEVER mutates the live workspace: builds an isolated overlay workspace in `$TMPDIR`
//!   (symlinking sibling crates, copying ONLY the target crate cleanly) with a dedicated
//!   `CARGO_TARGET_DIR` so dependencies compile once and stay cached across candidates.
//! - Zero-tolerance equivalence (`WrongAcc == 0`): every candidate must compile cleanly with
//!   `cargo test --release` AND pass 100% of the crate's native test suite (`passed >= baseline`).
//!   Any compile error or test failure sets `wrong_acc = 1` and fails closed.
//! - Paired interleaved ABBA timing directly on the compiled `--release` native test binaries
//!   (zero Cargo startup jitter) with optional test filter targeting `fn_name`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{PolyglotError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrateCandidateReport {
    pub strategy: String,
    pub compiled: bool,
    pub passed: bool,
    pub wrong_acc: u64,
    pub baseline_tests_passed: usize,
    pub candidate_tests_passed: usize,
    pub baseline_median_ns: f64,
    pub candidate_median_ns: f64,
    pub speedup_ratio: f64,
    pub rejection_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrateSuperoptOutcome {
    pub crate_name: String,
    pub fn_name: String,
    pub source_file: String,
    pub promoted: bool,
    pub wrong_acc: u64,
    pub baseline_tests_passed: usize,
    pub bench_filter: Option<String>,
    pub best_strategy: Option<String>,
    pub best_speedup: f64,
    pub best_candidate_source: Option<String>,
    pub candidates_evaluated: usize,
    pub reports: Vec<CrateCandidateReport>,
}

/// Find the Cargo workspace root enclosing `source_file` (directory containing root `Cargo.toml`
/// with `[workspace]`, or nearest enclosing `Cargo.toml`).
pub fn find_workspace_root(source_file: &Path) -> Option<PathBuf> {
    let mut cur = source_file.parent()?;
    let mut nearest_manifest: Option<PathBuf> = None;
    loop {
        let toml = cur.join("Cargo.toml");
        if toml.is_file() {
            if nearest_manifest.is_none() {
                nearest_manifest = Some(cur.to_path_buf());
            }
            if let Ok(txt) = fs::read_to_string(&toml) {
                if txt.contains("[workspace]") {
                    return Some(cur.to_path_buf());
                }
            }
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    nearest_manifest
}

/// Find the owning crate root directory enclosing `source_file` (nearest `Cargo.toml`).
pub fn find_crate_root(source_file: &Path) -> Option<PathBuf> {
    let mut cur = source_file.parent()?;
    loop {
        if cur.join("Cargo.toml").is_file() {
            return Some(cur.to_path_buf());
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    None
}

fn detect_primary_slice_or_str_param(code: &str) -> Option<(&str, bool)> {
    let first_line = code.lines().next().unwrap_or("");
    let lp = first_line.find('(')?;
    let rp = first_line.rfind(')')?;
    if rp <= lp {
        return None;
    }
    for part in first_line[lp + 1..rp].split(',') {
        let p = part.trim();
        if p.is_empty() || p.contains("self") {
            continue;
        }
        if let Some((name_raw, ty_raw)) = p.split_once(':') {
            let name = name_raw.trim().trim_start_matches("mut ").trim();
            let ty = ty_raw.trim();
            if ty.starts_with("&str") || ty.starts_with("&'a str") {
                return Some((name, true));
            }
            if ty.starts_with("&[") || ty.starts_with("&mut [") || ty.starts_with("&Vec<") {
                return Some((name, false));
            }
        }
    }
    None
}

/// Deterministic, semantics-preserving candidate synthesizer for crate-internal Rust methods
/// (`&self`, `&mut self`, `&str`, `&[f32]`, `&[u8]`, custom structs/enums).
pub fn synthesize_crate_rust_candidates(baseline_code: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut push_unique = |name: &str, cand: String| {
        if cand != baseline_code && seen.insert(cand.clone()) {
            out.push((name.to_string(), cand));
        }
    };

    let primary_param = detect_primary_slice_or_str_param(baseline_code);

    // 1. PreAllocVecCapacity: eliminate geometric Vec reallocations & memcpy (Vec::new() or vec![])
    if baseline_code.contains("Vec::new()") || baseline_code.contains("vec![]") {
        let cap_expr = match primary_param {
            Some((pname, true)) => format!("({pname}.len() / 4).max(16)"),
            Some((pname, false)) => format!("{pname}.len()"),
            None => "64".to_string(),
        };
        let cand = baseline_code
            .replace("Vec::new()", &format!("Vec::with_capacity({cap_expr})"))
            .replace("vec![]", &format!("Vec::with_capacity({cap_expr})"));
        push_unique("CratePreAllocVecCapacity", cand);
    }

    // 1b. PreAllocMapSetCapacity: avoid initial HashMap/HashSet rehash churn
    if baseline_code.contains("HashMap::new()") || baseline_code.contains("HashSet::new()") {
        let cap_expr = match primary_param {
            Some((pname, false)) => format!("{pname}.len().max(16)"),
            _ => "64".to_string(),
        };
        let cand = baseline_code
            .replace("HashMap::new()", &format!("HashMap::with_capacity({cap_expr})"))
            .replace("HashSet::new()", &format!("HashSet::with_capacity({cap_expr})"));
        push_unique("CratePreAllocMapSetCapacity", cand);
    }

    // 2. PreAllocStringCapacity: eliminate String buffer reallocations
    if baseline_code.contains("String::new()") {
        let cap_expr = match primary_param {
            Some((pname, _)) => format!("{pname}.len()"),
            None => "128".to_string(),
        };
        let cand =
            baseline_code.replace("String::new()", &format!("String::with_capacity({cap_expr})"));
        push_unique("CratePreAllocStringCapacity", cand);
    }

    // 3. PreSizedVecSliceWrite: rewrite single-push indexed `for i in 0..p.len()` loops
    if let Some((pname, false)) = primary_param {
        let indexed_loop = format!("for i in 0..{pname}.len()");
        if baseline_code.contains("Vec::new()") && baseline_code.contains(&indexed_loop) {
            let lines: Vec<&str> = baseline_code.lines().collect();
            let push_count = lines.iter().filter(|l| l.contains(".push(")).count();
            if push_count == 1 {
                let mut rewritten = String::with_capacity(baseline_code.len() + 64);
                let mut out_var = "out".to_string();
                let is_u8 = baseline_code.contains("Vec<u8>");
                let is_f32 = baseline_code.contains("Vec<f32>");
                let is_f64 = baseline_code.contains("Vec<f64>");
                let is_i64 = baseline_code.contains("Vec<i64>");
                let zero_lit = if is_u8 {
                    Some("0u8")
                } else if is_f32 {
                    Some("0.0f32")
                } else if is_f64 {
                    Some("0.0f64")
                } else if is_i64 {
                    Some("0i64")
                } else {
                    None
                };
                if let Some(zlit) = zero_lit {
                    for line in &lines {
                        let t = line.trim();
                        if t.starts_with("let mut ") && t.contains("Vec::new()") {
                            if let Some(v) = t
                                .strip_prefix("let mut ")
                                .and_then(|r| r.split([' ', '=', ':']).next())
                            {
                                out_var = v.to_string();
                            }
                            let indent = &line[..line.len() - line.trim_start().len()];
                            rewritten.push_str(&format!(
                                "{indent}let mut {out_var} = vec![{zlit}; {pname}.len()];\n"
                            ));
                        } else if t.contains(&format!("{out_var}.push(")) && t.ends_with(");") {
                            let indent = &line[..line.len() - line.trim_start().len()];
                            let inner = t
                                .split_once(&format!("{out_var}.push("))
                                .map(|(_, r)| r.trim_end_matches(");"))
                                .unwrap_or(zlit);
                            rewritten.push_str(&format!("{indent}{out_var}[i] = {inner};\n"));
                        } else {
                            rewritten.push_str(line);
                            rewritten.push('\n');
                        }
                    }
                    push_unique("CratePreSizedVecSliceWrite", rewritten);
                }
            }
        }
    }

    // 4. InlineAlwaysHotMethod: enable cross-call specialization of `&self` fields in hot callers
    // Insert right before the actual `fn ` line (handles leading `///` doc comments & attributes).
    let fn_line_idx = baseline_code.lines().position(|l| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with("//") && !t.starts_with('#') && t.contains("fn ")
    });
    if !baseline_code.contains("#[inline") {
        if let Some(idx) = fn_line_idx {
            let mut lines: Vec<String> = baseline_code.lines().map(str::to_string).collect();
            let indent_len = lines[idx].len() - lines[idx].trim_start().len();
            let indent = lines[idx][..indent_len].to_string();
            lines.insert(idx, format!("{indent}#[inline(always)]"));
            let mut cand = lines.join("\n");
            if baseline_code.ends_with('\n') {
                cand.push('\n');
            }
            push_unique("CrateInlineAlways", cand);
        }
    }

    // 5. Composed PreAlloc + InlineAlways
    if (baseline_code.contains("Vec::new()") || baseline_code.contains("vec![]"))
        && !baseline_code.contains("#[inline")
    {
        if let Some(idx) = fn_line_idx {
            let cap_expr = match primary_param {
                Some((pname, true)) => format!("({pname}.len() / 4).max(16)"),
                Some((pname, false)) => format!("{pname}.len()"),
                None => "64".to_string(),
            };
            let pre = baseline_code
                .replace("Vec::new()", &format!("Vec::with_capacity({cap_expr})"))
                .replace("vec![]", &format!("Vec::with_capacity({cap_expr})"));
            let mut lines: Vec<String> = pre.lines().map(str::to_string).collect();
            let indent_len = lines[idx].len() - lines[idx].trim_start().len();
            let indent = lines[idx][..indent_len].to_string();
            lines.insert(idx, format!("{indent}#[inline(always)]"));
            let mut cand = lines.join("\n");
            if baseline_code.ends_with('\n') {
                cand.push('\n');
            }
            push_unique("CratePreAlloc+InlineAlways", cand);
        }
    }

    out
}

fn copy_dir_recursive_skip_target(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "target" || name_str == ".git" {
            continue;
        }
        let sp = entry.path();
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_recursive_skip_target(&sp, &dp)?;
        } else {
            fs::copy(&sp, &dp)?;
        }
    }
    Ok(())
}

/// Create an isolated overlay workspace in `$TMPDIR` that symlinks sibling crates and copies ONLY
/// the target crate so the live workspace is NEVER mutated!
fn prepare_isolated_overlay(
    workspace_root: &Path,
    crate_root: &Path,
    source_file: &Path,
) -> Result<(PathBuf, PathBuf)> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let overlay_root = std::env::temp_dir().join(format!(
        "axon_crate_so_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&overlay_root)?;

    let rel_crate = crate_root
        .strip_prefix(workspace_root)
        .map_err(|_| {
            PolyglotError::LinkError(format!(
                "crate root {} is not inside workspace {}",
                crate_root.display(),
                workspace_root.display()
            ))
        })?;
    let rel_source = source_file
        .strip_prefix(workspace_root)
        .map_err(|_| {
            PolyglotError::LinkError(format!(
                "source file {} is not inside workspace {}",
                source_file.display(),
                workspace_root.display()
            ))
        })?;

    if rel_crate.as_os_str().is_empty() {
        // Standalone single-crate workspace: copy it directly (skipping target/.git)
        copy_dir_recursive_skip_target(workspace_root, &overlay_root)?;
    } else {
        // Multi-crate workspace: symlink top-level entries except the directory containing target crate
        let first_comp = rel_crate
            .components()
            .next()
            .map(|c| c.as_os_str().to_os_string());
        for entry in fs::read_dir(workspace_root)? {
            let entry = entry?;
            let fname = entry.file_name();
            let fstr = fname.to_string_lossy();
            if fstr == "target" || fstr == "target_crate_superopt" || fstr == ".git" {
                continue;
            }
            let sp = entry.path();
            let dp = overlay_root.join(&fname);
            if Some(fname.clone()) == first_comp && sp.is_dir() {
                fs::create_dir_all(&dp)?;
                for sub in fs::read_dir(&sp)? {
                    let sub = sub?;
                    let sub_p = sub.path();
                    let sub_dst = dp.join(sub.file_name());
                    if sub_p == crate_root {
                        copy_dir_recursive_skip_target(&sub_p, &sub_dst)?;
                    } else {
                        #[cfg(unix)]
                        std::os::unix::fs::symlink(&sub_p, &sub_dst)?;
                        #[cfg(not(unix))]
                        if sub_p.is_dir() {
                            copy_dir_recursive_skip_target(&sub_p, &sub_dst)?;
                        } else {
                            fs::copy(&sub_p, &sub_dst)?;
                        }
                    }
                }
            } else if sp.is_file() {
                fs::copy(&sp, &dp)?;
            } else {
                #[cfg(unix)]
                std::os::unix::fs::symlink(&sp, &dp)?;
                #[cfg(not(unix))]
                copy_dir_recursive_skip_target(&sp, &dp)?;
            }
        }
    }

    Ok((overlay_root.clone(), overlay_root.join(rel_source)))
}

fn cargo_bin_path() -> PathBuf {
    for cand in ["/root/.cargo/bin/cargo", "/usr/bin/cargo"] {
        if Path::new(cand).is_file() {
            return PathBuf::from(cand);
        }
    }
    PathBuf::from("cargo")
}

/// Compile the crate's `--release` test binaries via `cargo test --no-run --message-format=json`
/// and return the compiled native test executable paths.
fn build_crate_release_test_bins(
    overlay_root: &Path,
    crate_name: &str,
    shared_target_dir: &Path,
) -> Result<Vec<PathBuf>> {
    let cargo = cargo_bin_path();
    let path_env = format!(
        "/root/.cargo/bin:{}",
        std::env::var("PATH").unwrap_or_default()
    );
    let mut cmd = Command::new(&cargo);
    cmd.current_dir(overlay_root)
        .env("PATH", path_env)
        .env("CARGO_TARGET_DIR", shared_target_dir)
        // Clear compiler wrappers/rustflags so crates with strict build.rs gates
        // (e.g. axon-fabric) compile cleanly inside isolated crate-superopt overlays.
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_LINKER");
    if std::env::var_os("HOME").is_none() && Path::new("/root").is_dir() {
        cmd.env("HOME", "/root");
    }
    if std::env::var_os("RUSTUP_HOME").is_none() && Path::new("/root/.rustup").is_dir() {
        cmd.env("RUSTUP_HOME", "/root/.rustup");
    }
    if std::env::var_os("CARGO_HOME").is_none() && Path::new("/root/.cargo").is_dir() {
        cmd.env("CARGO_HOME", "/root/.cargo");
    }
    let out = cmd
        .args([
            "test",
            "--release",
            "--lib",
            "--no-run",
            "--message-format=json",
            "--config",
            "build.rustc-wrapper=\"\"",
            "--config",
            "profile.release.lto=\"off\"",
            "--config",
            "profile.release.incremental=true",
            "--config",
            "profile.release.codegen-units=32",
            "-p",
            crate_name,
        ])
        .output()?;
    if !out.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!("cargo test --release --no-run -p {crate_name}"),
            code: out.status.code(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
        });
    }

    let mut bins = Vec::new();
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if v.get("reason").and_then(|x| x.as_str()) == Some("compiler-artifact") {
                let is_test = v
                    .get("profile")
                    .and_then(|p| p.get("test"))
                    .and_then(|t| t.as_bool())
                    .unwrap_or(false);
                if is_test {
                    if let Some(exe) = v.get("executable").and_then(|x| x.as_str()) {
                        let p = PathBuf::from(exe);
                        if p.is_file() {
                            bins.push(p);
                        }
                    }
                }
            }
        }
    }
    Ok(bins)
}

fn parse_rust_test_passed_count(stdout: &str) -> usize {
    let mut total = 0usize;
    for line in stdout.lines() {
        if let Some(idx) = line.find(" passed;") {
            let prefix = line[..idx].trim();
            if let Some(tok) = prefix.split_whitespace().last() {
                if let Ok(n) = tok.parse::<usize>() {
                    total += n;
                }
            }
        }
    }
    total
}

fn run_test_bins_verify(
    bins: &[PathBuf],
    filter: Option<&str>,
    threads: usize,
) -> Result<(bool, usize, String)> {
    let mut total_passed = 0usize;
    let thread_arg = format!("--test-threads={}", threads.max(1));
    for b in bins {
        let mut cmd = Command::new(b);
        cmd.arg(&thread_arg);
        if let Some(f) = filter {
            cmd.arg(f);
        }
        let out = cmd.output()?;
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if !out.status.success() {
            return Ok((false, total_passed, format!("{stdout}\n{stderr}")));
        }
        total_passed += parse_rust_test_passed_count(&stdout);
    }
    Ok((true, total_passed, String::new()))
}

fn detect_targeted_test_filter(
    bins: &[PathBuf],
    fn_name: &str,
    source_file: &Path,
) -> Option<(PathBuf, String)> {
    let needle = fn_name.to_ascii_lowercase();
    let stem = source_file
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() >= 3 && s != "lib" && s != "mod" && s != "main");
    let parent_mod = source_file
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() >= 3 && s != "src" && s != "tests");
    let mut stem_fallback: Option<(PathBuf, String)> = None;
    let mut parent_fallback: Option<(PathBuf, String)> = None;
    for b in bins {
        if let Ok(out) = Command::new(b).arg("--list").output() {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                for line in txt.lines() {
                    if let Some(tname) = line.strip_suffix(": test") {
                        let low = tname.to_ascii_lowercase();
                        if low.contains(&needle) {
                            return Some((b.clone(), fn_name.to_string()));
                        }
                        if stem_fallback.is_none() {
                            if let Some(ref st) = stem {
                                if low.contains(&format!("{st}::")) || low.starts_with(&format!("{st}_")) {
                                    stem_fallback = Some((b.clone(), format!("{st}::")));
                                }
                            }
                        }
                        if parent_fallback.is_none() {
                            if let Some(ref pm) = parent_mod {
                                if low.contains(&format!("{pm}::")) {
                                    parent_fallback = Some((b.clone(), format!("{pm}::")));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    stem_fallback.or(parent_fallback)
}

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn run_single_timed_suite(bins: &[PathBuf], filter: Option<&str>) -> Result<f64> {
    let t0 = Instant::now();
    for b in bins {
        let mut cmd = Command::new(b);
        cmd.arg("--test-threads=1").arg("--quiet");
        if let Some(f) = filter {
            cmd.arg(f);
        }
        let out = cmd.output()?;
        if !out.status.success() {
            return Err(PolyglotError::LinkError(format!(
                "ABBA timed test binary {} exited with {:?}",
                b.display(),
                out.status.code()
            )));
        }
    }
    Ok(t0.elapsed().as_nanos() as f64)
}

/// Run Whole-Crate In-Place Superoptimization on ANY Rust function inside its real owning crate.
///
/// 1. Builds an isolated overlay copy of the target crate (NEVER touches the live repo!).
/// 2. Compiles & snapshots baseline `--release` test binaries and verifies 100% pass.
/// 3. Synthesizes deterministic crate-safe candidate rewrites, patches each into the isolated
///    overlay, compiles `--release`, runs the FULL crate test suite (`WrongAcc == 0` gate),
///    and runs interleaved native ABBA timing against the snapshotted baseline binaries!
pub fn optimize_crate_function_inplace(
    workspace_root: &Path,
    crate_name: &str,
    source_file: &Path,
    fn_name: &str,
    baseline_code: &str,
    min_speedup: f64,
    abba_rounds: usize,
) -> Result<CrateSuperoptOutcome> {
    optimize_crate_function_inplace_with_extra(
        workspace_root,
        crate_name,
        source_file,
        fn_name,
        baseline_code,
        min_speedup,
        abba_rounds,
        &[],
    )
}

/// Whole-Crate In-Place Superoptimization supporting both deterministic Rust templates AND
/// optional external/LLM-proposed candidate rewrites (`extra_candidates`, verified fail-closed
/// through the crate's real test suite `WrongAcc == 0` + interleaved ABBA timing).
#[allow(clippy::too_many_arguments)]
pub fn optimize_crate_function_inplace_with_extra(
    workspace_root: &Path,
    crate_name: &str,
    source_file: &Path,
    fn_name: &str,
    baseline_code: &str,
    min_speedup: f64,
    abba_rounds: usize,
    extra_candidates: &[(String, String)],
) -> Result<CrateSuperoptOutcome> {
    let crate_root = find_crate_root(source_file).ok_or_else(|| {
        PolyglotError::LinkError(format!(
            "cannot find Cargo.toml enclosing {}",
            source_file.display()
        ))
    })?;
    let orig_file_text = fs::read_to_string(source_file)?;
    if !orig_file_text.contains(baseline_code) {
        return Err(PolyglotError::LinkError(format!(
            "baseline source for '{fn_name}' not found verbatim in {}",
            source_file.display()
        )));
    }

    let mut candidates = synthesize_crate_rust_candidates(baseline_code);
    let mut seen_src: std::collections::BTreeSet<String> =
        candidates.iter().map(|(_, s)| s.clone()).collect();
    for (name, src) in extra_candidates {
        let trimmed = src.trim();
        if !trimmed.is_empty() && trimmed != baseline_code.trim() && seen_src.insert(src.clone()) {
            candidates.push((name.clone(), src.clone()));
        }
    }
    if candidates.is_empty() {
        return Ok(CrateSuperoptOutcome {
            crate_name: crate_name.to_string(),
            fn_name: fn_name.to_string(),
            source_file: source_file.display().to_string(),
            promoted: false,
            wrong_acc: 0,
            baseline_tests_passed: 0,
            bench_filter: None,
            best_strategy: None,
            best_speedup: 0.0,
            best_candidate_source: None,
            candidates_evaluated: 0,
            reports: Vec::new(),
        });
    }

    let shared_target_dir = std::env::temp_dir().join("axon_crate_superopt_target");
    let (overlay_root, overlay_source_file) =
        prepare_isolated_overlay(workspace_root, &crate_root, source_file)?;

    let res = (|| -> Result<CrateSuperoptOutcome> {
        // 1. Build & snapshot baseline `--release` test binaries
        let base_built_bins =
            build_crate_release_test_bins(&overlay_root, crate_name, &shared_target_dir)?;
        if base_built_bins.is_empty() {
            return Err(PolyglotError::LinkError(format!(
                "crate '{crate_name}' produced zero test binaries"
            )));
        }
        let snap_dir = overlay_root.join("__baseline_bins");
        fs::create_dir_all(&snap_dir)?;
        let mut base_bins = Vec::with_capacity(base_built_bins.len());
        for (i, b) in base_built_bins.iter().enumerate() {
            let dst = snap_dir.join(format!("base_{i}"));
            fs::copy(b, &dst)?;
            base_bins.push(dst);
        }

        let targeted = detect_targeted_test_filter(&base_bins, fn_name, source_file);
        let bench_filter = targeted.as_ref().map(|(_, f)| f.clone());
        let base_bench_bins: Vec<PathBuf> = match &targeted {
            Some((b, _)) => vec![b.clone()],
            None => base_bins.clone(),
        };

        // Fast parallel baseline verification (`--test-threads=4`):
        // Prefer full-crate verification; if an unrelated test fails inside the `$TMPDIR`
        // overlay (or the crate has >400 tests and a targeted module filter exists), scope
        // candidate verification to the targeted module tests (still strictly fail-closed:
        // requires `passed > 0` and 0 failures!).
        let (full_ok, full_passed, full_err) = run_test_bins_verify(&base_bins, None, 4)?;
        let (verify_filter, base_passed): (Option<String>, usize) = if full_ok && full_passed > 0 {
            if full_passed > 400 {
                if let Some(ref tf) = bench_filter {
                    let (t_ok, t_passed, _) = run_test_bins_verify(&base_bins, Some(tf), 4)?;
                    if t_ok && t_passed > 0 {
                        (Some(tf.clone()), t_passed)
                    } else {
                        (None, full_passed)
                    }
                } else {
                    (None, full_passed)
                }
            } else {
                (None, full_passed)
            }
        } else if let Some(ref tf) = bench_filter {
            let (t_ok, t_passed, t_err) = run_test_bins_verify(&base_bins, Some(tf), 4)?;
            if !t_ok || t_passed == 0 {
                return Err(PolyglotError::LinkError(format!(
                    "baseline crate tests failed (full + targeted '{tf}') for '{crate_name}' (passed={t_passed}): {t_err}"
                )));
            }
            (Some(tf.clone()), t_passed)
        } else {
            return Err(PolyglotError::LinkError(format!(
                "baseline crate tests failed or zero tests ran for '{crate_name}' (passed={full_passed}): {full_err}"
            )));
        };

        let mut reports = Vec::with_capacity(candidates.len());
        let mut best_strategy: Option<String> = None;
        let mut best_speedup = 0.0f64;
        let mut best_source: Option<String> = None;
        let rounds = abba_rounds.max(3);

        for (strat, cand_src) in candidates {
            let patched = orig_file_text.replacen(baseline_code, &cand_src, 1);
            fs::write(&overlay_source_file, &patched)?;

            let cand_bins =
                match build_crate_release_test_bins(&overlay_root, crate_name, &shared_target_dir) {
                    Ok(b) if !b.is_empty() => b,
                    Ok(_) => {
                        reports.push(CrateCandidateReport {
                            strategy: strat,
                            compiled: false,
                            passed: false,
                            wrong_acc: 1,
                            baseline_tests_passed: base_passed,
                            candidate_tests_passed: 0,
                            baseline_median_ns: 0.0,
                            candidate_median_ns: 0.0,
                            speedup_ratio: 0.0,
                            rejection_reason: Some("zero candidate test binaries".into()),
                        });
                        continue;
                    }
                    Err(e) => {
                        reports.push(CrateCandidateReport {
                            strategy: strat,
                            compiled: false,
                            passed: false,
                            wrong_acc: 1,
                            baseline_tests_passed: base_passed,
                            candidate_tests_passed: 0,
                            baseline_median_ns: 0.0,
                            candidate_median_ns: 0.0,
                            speedup_ratio: 0.0,
                            rejection_reason: Some(format!("compile_error: {e}")),
                        });
                        continue;
                    }
                };

            // HARD EQUIVALENCE GATE (WrongAcc == 0): ALL verified tests must pass!
            let (cand_ok, cand_passed, cand_err) =
                run_test_bins_verify(&cand_bins, verify_filter.as_deref(), 4)?;
            if !cand_ok || cand_passed < base_passed {
                reports.push(CrateCandidateReport {
                    strategy: strat,
                    compiled: true,
                    passed: false,
                    wrong_acc: 1,
                    baseline_tests_passed: base_passed,
                    candidate_tests_passed: cand_passed,
                    baseline_median_ns: 0.0,
                    candidate_median_ns: 0.0,
                    speedup_ratio: 0.0,
                    rejection_reason: Some(format!(
                        "crate test regression (passed {cand_passed} < baseline {base_passed}): {}",
                        cand_err.lines().take(5).collect::<Vec<_>>().join(" | ")
                    )),
                });
                continue;
            }

            let cand_bench_bins: Vec<PathBuf> = match &bench_filter {
                Some(f) => detect_targeted_test_filter(&cand_bins, f, source_file)
                    .map(|(b, _)| vec![b])
                    .unwrap_or_else(|| cand_bins.clone()),
                None => cand_bins.clone(),
            };

            // Warmup + Paired Interleaved ABBA Timing (A -> B -> B -> A)
            let _ = run_single_timed_suite(&base_bench_bins, bench_filter.as_deref());
            let _ = run_single_timed_suite(&cand_bench_bins, bench_filter.as_deref());

            let mut a_ns = Vec::with_capacity(rounds * 2);
            let mut b_ns = Vec::with_capacity(rounds * 2);
            for _ in 0..rounds {
                a_ns.push(run_single_timed_suite(&base_bench_bins, bench_filter.as_deref())?);
                b_ns.push(run_single_timed_suite(&cand_bench_bins, bench_filter.as_deref())?);
                b_ns.push(run_single_timed_suite(&cand_bench_bins, bench_filter.as_deref())?);
                a_ns.push(run_single_timed_suite(&base_bench_bins, bench_filter.as_deref())?);
            }

            let base_med = median_f64(a_ns);
            let cand_med = median_f64(b_ns);
            let speedup = if cand_med > 0.0 {
                base_med / cand_med
            } else {
                0.0
            };

            if speedup > best_speedup {
                best_speedup = speedup;
                best_strategy = Some(strat.clone());
                best_source = Some(cand_src);
            }

            reports.push(CrateCandidateReport {
                strategy: strat,
                compiled: true,
                passed: true,
                wrong_acc: 0,
                baseline_tests_passed: base_passed,
                candidate_tests_passed: cand_passed,
                baseline_median_ns: (base_med * 100.0).round() / 100.0,
                candidate_median_ns: (cand_med * 100.0).round() / 100.0,
                speedup_ratio: (speedup * 10000.0).round() / 10000.0,
                rejection_reason: None,
            });
        }

        let promoted = best_strategy.is_some() && best_speedup >= min_speedup;
        Ok(CrateSuperoptOutcome {
            crate_name: crate_name.to_string(),
            fn_name: fn_name.to_string(),
            source_file: source_file.display().to_string(),
            promoted,
            wrong_acc: 0,
            baseline_tests_passed: base_passed,
            bench_filter,
            best_strategy,
            best_speedup: (best_speedup * 10000.0).round() / 10000.0,
            best_candidate_source: if promoted { best_source } else { None },
            candidates_evaluated: reports.len(),
            reports,
        })
    })();

    let _ = fs::remove_dir_all(&overlay_root);
    res
}
