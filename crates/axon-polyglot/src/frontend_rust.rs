use std::path::Path;
use std::process::Command;

use crate::error::{PolyglotError, Result};
use crate::ir::{ExternDecl, Param, PolyType, SourceLang};

fn strip_rust_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < bytes.len() && depth > 0 {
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
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn map_rust_type(raw: &str) -> Option<PolyType> {
    let norm: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    match norm.as_str() {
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

/// Extract exported `#[no_mangle] pub extern "C" fn ...` signatures from Rust source code.
pub fn parse_rust_signatures(source: &str) -> Result<Vec<ExternDecl>> {
    let cleaned = strip_rust_comments(source);
    let mut decls = Vec::new();
    let mut search_pos = 0usize;

    while let Some(rel) = cleaned[search_pos..].find("extern \"C\" fn ") {
        let fn_kw_start = search_pos + rel + "extern \"C\" fn ".len();
        let prefix = &cleaned[search_pos..search_pos + rel];

        // Confirm `pub` appears before `extern "C"` (and ideally `#[no_mangle]` or `#[unsafe(no_mangle)]`)
        let is_pub = prefix
            .trim_end()
            .ends_with("pub")
            || prefix.contains("pub extern")
            || prefix.contains("pub unsafe");

        let rest = &cleaned[fn_kw_start..];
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

        if is_pub
            && !fn_name.is_empty()
            && fn_name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            let mut params = Vec::new();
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
