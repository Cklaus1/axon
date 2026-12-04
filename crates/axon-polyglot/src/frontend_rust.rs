use std::borrow::Cow;
use std::path::Path;
use std::process::Command;

use crate::error::{PolyglotError, Result};
use crate::ir::{ExternDecl, Param, PolyType, SourceLang};

const RUST_IDENT_CONT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        if b.is_ascii_alphanumeric() || b == b'_' {
            t[i] = 1;
        }
        i += 1;
    }
    t
};

#[inline]
fn is_rust_ident(s: &str) -> bool {
    !s.is_empty()
        && s.as_bytes()
            .iter()
            .all(|&b| RUST_IDENT_CONT[b as usize] != 0)
}

fn strip_rust_comments(src: &str) -> Cow<'_, str> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    // Fast path: scan for first comment start (`//` or `/*`) without allocating.
    while i + 1 < len {
        if bytes[i] == b'/' && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') {
            break;
        }
        i += 1;
    }
    if i + 1 >= len {
        return Cow::Borrowed(src);
    }

    let mut out = String::with_capacity(len);
    out.push_str(&src[..i]);
    let mut chunk_start = i;

    while i < len {
        if bytes[i] == b'/' && i + 1 < len {
            let next = bytes[i + 1];
            if next == b'/' {
                if chunk_start < i {
                    out.push_str(&src[chunk_start..i]);
                }
                i += 2;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
                chunk_start = i;
                continue;
            }
            if next == b'*' {
                if chunk_start < i {
                    out.push_str(&src[chunk_start..i]);
                }
                i += 2;
                let mut depth = 1usize;
                while i + 1 < len && depth > 0 {
                    if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        i += 1;
                    }
                }
                chunk_start = i;
                continue;
            }
        }
        i += 1;
    }

    if chunk_start < len {
        out.push_str(&src[chunk_start..len]);
    }
    Cow::Owned(out)
}

#[inline]
fn map_rust_type_exact(s: &str) -> Option<PolyType> {
    match s {
        "i64" | "u64" | "isize" | "usize" | "i32" | "u32" => Some(PolyType::I64),
        "f64" | "f32" => Some(PolyType::F64),
        "bool" => Some(PolyType::Bool),
        "()" | "" => Some(PolyType::Void),
        "*const i64" | "*mut i64" | "*const u64" | "*mut u64" => Some(PolyType::PtrI64),
        "*const f64" | "*mut f64" => Some(PolyType::PtrF64),
        "*const u8" | "*mut u8" | "*const i8" | "*mut i8" => Some(PolyType::PtrU8),
        _ => None,
    }
}

fn map_rust_type(raw: &str) -> Option<PolyType> {
    let trimmed = raw.trim();
    if let Some(ty) = map_rust_type_exact(trimmed) {
        return Some(ty);
    }
    // Fallback for multi-space / tab / newline separated pointer types without heap alloc.
    let mut buf = [0u8; 32];
    let mut n = 0usize;
    let mut first = true;
    for part in trimmed.split_whitespace() {
        let pb = part.as_bytes();
        let need = pb.len() + usize::from(!first);
        if n + need > buf.len() {
            return None;
        }
        if !first {
            buf[n] = b' ';
            n += 1;
        }
        buf[n..n + pb.len()].copy_from_slice(pb);
        n += pb.len();
        first = false;
    }
    let norm = std::str::from_utf8(&buf[..n]).ok()?;
    map_rust_type_exact(norm)
}

/// Extract exported `#[no_mangle] pub extern "C" fn ...` signatures from Rust source code.
pub fn parse_rust_signatures(source: &str) -> Result<Vec<ExternDecl>> {
    const NEEDLE: &str = "extern \"C\" fn ";
    let cleaned = strip_rust_comments(source);
    let cleaned_str: &str = &cleaned;
    let mut decls = Vec::with_capacity(8);
    let mut search_pos = 0usize;

    while let Some(rel) = cleaned_str[search_pos..].find(NEEDLE) {
        let fn_kw_start = search_pos + rel + NEEDLE.len();
        let prefix = &cleaned_str[search_pos..search_pos + rel];

        // Confirm `pub` appears before `extern "C"` (and ideally `#[no_mangle]` or `#[unsafe(no_mangle)]`)
        let is_pub = prefix.trim_end().ends_with("pub")
            || prefix.contains("pub extern")
            || prefix.contains("pub unsafe");

        let rest = &cleaned_str[fn_kw_start..];
        let Some(lparen) = rest.find('(') else {
            break;
        };
        let fn_name = rest[..lparen].trim();
        let Some(rparen) = rest[lparen + 1..].find(')').map(|p| lparen + 1 + p) else {
            break;
        };
        let params_str = rest[lparen + 1..rparen].trim();

        let after_rparen = &rest[rparen + 1..];
        let Some(brace_pos) = after_rparen.find('{') else {
            search_pos = fn_kw_start + rparen + 1;
            continue;
        };
        let ret_part = after_rparen[..brace_pos].trim();
        let ret_type = if let Some(arrow_pos) = ret_part.find("->") {
            let ret_raw = ret_part[arrow_pos + 2..].trim();
            map_rust_type(ret_raw).unwrap_or(PolyType::Void)
        } else {
            PolyType::Void
        };

        if is_pub && is_rust_ident(fn_name) {
            let mut params = Vec::with_capacity(4);
            let mut valid = true;
            if !params_str.is_empty() {
                for raw_param in params_str.split(',') {
                    let p = raw_param.trim();
                    if p.is_empty() {
                        continue;
                    }
                    let Some(colon) = p.find(':') else {
                        valid = false;
                        break;
                    };
                    let pname = p[..colon].trim().trim_start_matches("mut ").trim();
                    let ptype_raw = p[colon + 1..].trim();
                    let Some(ty) = map_rust_type(ptype_raw) else {
                        valid = false;
                        break;
                    };
                    params.push(Param {
                        name: pname.to_string(),
                        ty,
                        noalias: ty.is_ptr(),
                    });
                }
            }
            if valid {
                decls.push(ExternDecl {
                    name: fn_name.to_string(),
                    source_lang: SourceLang::Rust,
                    params,
                    ret_type,
                    pure: false,
                });
            }
        }

        search_pos = fn_kw_start + rparen + 1 + brace_pos + 1;
    }

    Ok(decls)
}

/// Compile a `.rs` source file into LLVM bitcode (`.bc`) using `rustc`.
pub fn compile_rust_to_bitcode(
    rustc_path: &Path,
    rs_path: &Path,
    bc_path: &Path,
    opt_level: u8,
) -> Result<()> {
    let crate_name = rs_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("poly_rust")
        .replace('-', "_");
    let opt_flag = format!("opt-level={}", opt_level.min(3));

    let output = Command::new(rustc_path)
        .arg("--crate-type=lib")
        .arg("--crate-name")
        .arg(&crate_name)
        .arg("--emit=llvm-bc")
        .arg("-C")
        .arg(&opt_flag)
        .arg("-C")
        .arg("lto=no")
        .arg("-C")
        .arg("panic=abort")
        .arg("-C")
        .arg("codegen-units=1")
        .arg("-C")
        .arg("relocation-model=pic")
        .arg(rs_path)
        .arg("-o")
        .arg(bc_path)
        .output()?;

    if !output.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!(
                "{} --crate-type=lib --emit=llvm-bc -C {opt_flag} {}",
                rustc_path.display(),
                rs_path.display()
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
    use std::time::Instant;

    #[test]
    fn test_rust_signature_scan_equivalence_and_throughput() {
        let fixture = r#"
// Line comment: pub extern "C" fn fake_ignored(x: i64) -> i64 { x }
/* Nested /* block comment pub extern "C" fn also_ignored() {} */ */
#[no_mangle]
pub extern "C" fn dot_kernel(a: *const   f64, b: *mut f64, n: usize) -> f64 {
    0.0
}

#[unsafe(no_mangle)]
pub extern "C" fn xor_bytes(mut ptr: *mut u8, len: i64) -> bool {
    true
}

fn private_helper(x: i64) -> i64 { x }
"#;
        let decls = parse_rust_signatures(fixture).expect("parse_rust_signatures failed");
        assert_eq!(decls.len(), 2);
        assert_eq!(decls[0].name, "dot_kernel");
        assert_eq!(decls[0].ret_type, PolyType::F64);
        assert_eq!(decls[0].params.len(), 3);
        assert_eq!(decls[0].params[0].ty, PolyType::PtrF64);
        assert_eq!(decls[0].params[1].ty, PolyType::PtrF64);
        assert_eq!(decls[0].params[2].ty, PolyType::I64);

        assert_eq!(decls[1].name, "xor_bytes");
        assert_eq!(decls[1].ret_type, PolyType::Bool);
        assert_eq!(decls[1].params[0].name, "ptr");
        assert_eq!(decls[1].params[0].ty, PolyType::PtrU8);

        // Comment-free fast path returns Borrowed
        let plain = "pub extern \"C\" fn f(x: i64) -> i64 { x }";
        assert!(matches!(strip_rust_comments(plain), Cow::Borrowed(_)));

        let big = fixture.repeat(64);
        let t0 = Instant::now();
        let mut count = 0usize;
        for _ in 0..20 {
            count += parse_rust_signatures(&big).unwrap().len();
        }
        assert_eq!(count, 2 * 64 * 20);
        assert!(t0.elapsed().as_secs_f64() < 5.0);
    }
}
