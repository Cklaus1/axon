//! Tier 1A: C++17/20 Frontend for Axon Polyglot Meta-Compiler.
//!
//! Two complementary paths:
//! 1. **Zero-LLVM Native Fast Path (`parse_cpp_to_poly_module`)**:
//!    Strips/normalizes C++17/20 constructs (`namespace`, `extern "C"`, `constexpr`, `inline`,
//!    `noexcept`, `[[...]]` attributes, `std::` integer types, `static_cast<T>(x)`, `auto`,
//!    `bool`/`true`/`false`, `nullptr`, `using` aliases) and lowers directly into `PolyModule`
//!    via `crate::native_c_pp::parse_c_to_poly_module` with ZERO external tools (`clang++` not needed).
//! 2. **Full C++17/20 Clang/LLVM-IR Bridge (`compile_cpp_to_llvm_ir`, `compile_cpp_to_bitcode`)**:
//!    Delegates arbitrary C++20 (templates, STL headers, RAII, lambdas, concepts) to `clang++`
//!    producing LLVM IR / LTO bitcode that links directly into Axon's closed-world LTO & superopt pipeline.

use std::fs;
use std::path::Path;
use std::process::Command;

use crate::error::{PolyglotError, Result};
use crate::ir::PolyModule;
use crate::native_c_pp::parse_c_to_poly_module;

/// Normalize a C++17/20 compute subset into clean C11 accepted by `parse_c_to_poly_module`.
pub fn normalize_cpp_subset_to_c(source: &str) -> String {
    let mut s = strip_cpp_attributes(source);
    s = unwrap_cpp_blocks(&s);
    s = rewrite_cpp_casts(&s);

    // Strip C++ std:: qualifiers on standard numeric types
    for (from, to) in [
        ("std::int64_t", "int64_t"),
        ("std::uint64_t", "uint64_t"),
        ("std::int32_t", "int32_t"),
        ("std::uint32_t", "uint32_t"),
        ("std::int16_t", "int16_t"),
        ("std::uint16_t", "uint16_t"),
        ("std::int8_t", "int8_t"),
        ("std::uint8_t", "uint8_t"),
        ("std::size_t", "size_t"),
        ("std::ptrdiff_t", "int64_t"),
    ] {
        s = s.replace(from, to);
    }

    // Rewrite C++ keywords/literals token-safely
    s = rewrite_cpp_tokens(&s);

    // Rewrite `auto var = expr;` declarations into typed `double` or `int64_t`
    rewrite_cpp_auto_decls(&s)
}

/// Remove `[[nodiscard]]`, `[[likely]]`, `[[gnu::always_inline]]`, etc.
fn strip_cpp_attributes(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b']' && bytes[i + 1] == b']') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Unwrap top-level `namespace foo::bar { ... }` and `extern "C" { ... }` blocks,
/// and drop `using namespace ...;` directives.
fn unwrap_cpp_blocks(src: &str) -> String {
    let mut cur = src.to_string();
    for _ in 0..8 {
        let next = unwrap_cpp_blocks_once(&cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn unwrap_cpp_blocks_once(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < bytes.len() {
        // Drop `using namespace ...;`
        if src[i..].starts_with("using ")
            && (i == 0 || !is_ident_char(bytes[i - 1]))
            && src[i..].contains(';')
        {
            let rest = &src[i..];
            if rest.starts_with("using namespace ") {
                if let Some(semi) = rest.find(';') {
                    i += semi + 1;
                    continue;
                }
            }
        }
        // Unwrap `extern "C" { ... }`
        if src[i..].starts_with("extern") && (i == 0 || !is_ident_char(bytes[i - 1])) {
            let mut j = i + 6;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j + 3 <= bytes.len() && &src[j..j + 3] == "\"C\"" {
                j += 3;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'{' {
                    if let Some(close) = find_matching_brace(bytes, j) {
                        out.push_str(&src[j + 1..close]);
                        i = close + 1;
                        continue;
                    }
                } else {
                    // Single declaration `extern "C" int64_t foo(...)` -> strip `extern "C"`
                    i = j;
                    continue;
                }
            }
        }
        // Unwrap `namespace foo { ... }`
        if src[i..].starts_with("namespace")
            && (i == 0 || !is_ident_char(bytes[i - 1]))
            && i + 9 < bytes.len()
            && (bytes[i + 9].is_ascii_whitespace() || bytes[i + 9] == b'{')
        {
            let mut j = i + 9;
            while j < bytes.len() && bytes[j] != b'{' && bytes[j] != b';' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'{' {
                if let Some(close) = find_matching_brace(bytes, j) {
                    out.push_str(&src[j + 1..close]);
                    i = close + 1;
                    continue;
                }
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn find_matching_brace(bytes: &[u8], open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = open_idx;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if !in_str {
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

/// Rewrite `static_cast<T>(expr)` / `reinterpret_cast<T>(expr)` / `const_cast<T>(expr)` -> `((T)(expr))`.
fn rewrite_cpp_casts(src: &str) -> String {
    let mut cur = src.to_string();
    for cast_kw in ["static_cast", "reinterpret_cast", "const_cast"] {
        loop {
            let needle = format!("{cast_kw}<");
            let Some(pos) = cur.find(&needle) else {
                break;
            };
            let ty_start = pos + needle.len();
            let bytes = cur.as_bytes();
            let mut angle = 1usize;
            let mut j = ty_start;
            while j < bytes.len() && angle > 0 {
                if bytes[j] == b'<' {
                    angle += 1;
                } else if bytes[j] == b'>' {
                    angle -= 1;
                }
                j += 1;
            }
            if angle != 0 {
                break;
            }
            let ty = cur[ty_start..j - 1].trim().to_string();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= bytes.len() || bytes[j] != b'(' {
                break;
            }
            let expr_start = j + 1;
            let mut paren = 1usize;
            let mut k = expr_start;
            while k < bytes.len() && paren > 0 {
                if bytes[k] == b'(' {
                    paren += 1;
                } else if bytes[k] == b')' {
                    paren -= 1;
                }
                k += 1;
            }
            if paren != 0 {
                break;
            }
            let inner = cur[expr_start..k - 1].to_string();
            let repl = format!("(({ty})({inner}))");
            cur.replace_range(pos..k, &repl);
        }
    }
    cur
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn rewrite_cpp_tokens(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                out.push(bytes[i] as char);
                if bytes[i] == b'"' && bytes[i - 1] != b'\\' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(bytes[i] as char);
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            let tok = &src[start..i];
            match tok {
                "constexpr" | "consteval" | "noexcept" | "inline" | "mutable" => {}
                "nullptr" => out.push('0'),
                "true" => out.push('1'),
                "false" => out.push('0'),
                _ => out.push_str(tok),
            }
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

fn rewrite_cpp_auto_decls(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim_start();
        let indent = &line[..line.len() - trimmed.len()];
        let maybe_rest = trimmed
            .strip_prefix("const auto ")
            .or_else(|| trimmed.strip_prefix("auto "));
        if let Some(rest) = maybe_rest {
            if let Some(eq) = rest.find('=') {
                let rhs = rest[eq + 1..].trim();
                let is_float = rhs.contains('.')
                    || rhs.contains("double")
                    || rhs.contains("float")
                    || rhs.contains("sqrt(");
                let ty = if is_float { "double" } else { "int64_t" };
                out.push_str(indent);
                out.push_str(ty);
                out.push(' ');
                out.push_str(rest);
                out.push('\n');
                continue;
            }
        }
        // Also handle `for (auto i = 0; ...)`
        if line.contains("for (auto ") || line.contains("for(auto ") {
            out.push_str(
                &line
                    .replace("for (auto ", "for (int64_t ")
                    .replace("for(auto ", "for(int64_t "),
            );
            out.push('\n');
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Direct zero-LLVM C++17/20 subset frontend -> `PolyModule` (compiles straight to x86_64/PTX/RDNA35).
pub fn parse_cpp_to_poly_module(
    module_name: &str,
    source: &str,
    base_dir: Option<&Path>,
) -> Result<PolyModule> {
    let normalized = normalize_cpp_subset_to_c(source);
    parse_c_to_poly_module(module_name, &normalized, base_dir)
}

/// Compile any full C++17/20 file (templates, STL, RAII, lambdas) to LLVM IR `.ll` via `clang++ -std=c++20`.
pub fn compile_cpp_to_llvm_ir(
    clangxx_path: &Path,
    cpp_path: &Path,
    out_ll_path: &Path,
    opt_level: u8,
) -> Result<String> {
    let opt_flag = format!("-O{}", opt_level.min(3));
    let output = Command::new(clangxx_path)
        .arg("-std=c++20")
        .arg(&opt_flag)
        .arg("-fPIC")
        .arg("-S")
        .arg("-emit-llvm")
        .arg(cpp_path)
        .arg("-o")
        .arg(out_ll_path)
        .output()?;
    if !output.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!(
                "{} -std=c++20 {} -S -emit-llvm {}",
                clangxx_path.display(),
                opt_flag,
                cpp_path.display()
            ),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        });
    }
    Ok(fs::read_to_string(out_ll_path)?)
}

/// Compile any full C++17/20 file to LLVM LTO bitcode (`.bc`) via `clang++ -std=c++20 -flto=full`.
pub fn compile_cpp_to_bitcode(
    clangxx_path: &Path,
    cpp_path: &Path,
    bc_path: &Path,
    opt_level: u8,
) -> Result<()> {
    let opt_flag = format!("-O{}", opt_level.min(3));
    let output = Command::new(clangxx_path)
        .arg("-std=c++20")
        .arg(&opt_flag)
        .arg("-flto=full")
        .arg("-fPIC")
        .arg("-fno-semantic-interposition")
        .arg("-emit-llvm")
        .arg("-c")
        .arg(cpp_path)
        .arg("-o")
        .arg(bc_path)
        .output()?;
    if !output.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!(
                "{} -std=c++20 {} -flto=full -emit-llvm -c {}",
                clangxx_path.display(),
                opt_flag,
                cpp_path.display()
            ),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_x86_64::{compile_module_to_x86_64, NativeJitModule};
    use std::path::PathBuf;

    #[test]
    fn test_cpp_zero_llvm_subset_jit_exact_parity() {
        let cpp = r#"
namespace axon::math {
extern "C" {
[[nodiscard]] constexpr inline std::int64_t weighted_sum(const std::int64_t* a, std::int64_t n) noexcept {
    auto acc = static_cast<std::int64_t>(0);
    for (auto i = 0; i < n; i++) {
        acc += a[i] * (i + 1);
    }
    return acc;
}
}
}
"#;
        let m = parse_cpp_to_poly_module("cpp_math", cpp, None).expect("parse_cpp_to_poly_module");
        let art = compile_module_to_x86_64(&m).expect("compile_module_to_x86_64");
        let jit = NativeJitModule::from_artifact(&art).expect("NativeJitModule");
        let f: extern "C" fn(*const i64, i64) -> i64 =
            unsafe { jit.get_fn("weighted_sum").expect("symbol weighted_sum") };

        let data = [3i64, 5, 7, 11, 13];
        let got = f(data.as_ptr(), data.len() as i64);
        let want: i64 = data
            .iter()
            .enumerate()
            .map(|(i, &v)| v * (i as i64 + 1))
            .sum();
        assert_eq!(got, want, "WrongAcc != 0 for C++ zero-LLVM native kernel");
    }

    #[test]
    fn test_cpp20_templates_clangxx_llvm_ir_bridge() {
        let clangxx = PathBuf::from("/usr/bin/clang++");
        if !clangxx.is_file() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("axon_cpp20_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let cpp_path = dir.join("tmpl.cpp");
        let ll_path = dir.join("tmpl.ll");
        fs::write(
            &cpp_path,
            r#"
#include <cstdint>
template <typename T>
constexpr T fma_acc(T a, T b, T c) noexcept {
    return a * b + c;
}
extern "C" std::int64_t cpp_tmpl_eval(std::int64_t x, std::int64_t y) {
    return fma_acc<std::int64_t>(x, y, 7);
}
"#,
        )
        .unwrap();
        let ll = compile_cpp_to_llvm_ir(&clangxx, &cpp_path, &ll_path, 3)
            .expect("compile_cpp_to_llvm_ir");
        assert!(ll.contains("define"), "expected LLVM IR define");
        assert!(ll.contains("cpp_tmpl_eval"), "expected exported C++ symbol");
        let _ = fs::remove_dir_all(&dir);
    }
}
