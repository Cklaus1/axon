use std::path::Path;
use std::process::Command;

use crate::error::{PolyglotError, Result};
use crate::ir::{ExternDecl, Param, PolyType, SourceLang};

/// Strip C `//` and `/* ... */` comments and preprocessor `#...` lines.
fn strip_c_comments_and_preproc(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut at_line_start = true;

    while i < bytes.len() {
        if at_line_start {
            // Skip horizontal whitespace before checking `#`
            let ws_start = i;
            while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            out.push_str(&src[ws_start..i]);
            at_line_start = false;
            if i >= bytes.len() {
                break;
            }
        }

        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'\n' {
            at_line_start = true;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn map_c_type(raw: &str) -> Option<(PolyType, bool)> {
    // Normalize pointers & qualifiers
    let cleaned = raw
        .replace('*', " * ")
        .replace("const", " ")
        .replace("volatile", " ")
        .replace("extern", " ")
        .replace("inline", " ")
        .replace("__inline__", " ")
        .replace("__restrict__", " restrict ")
        .replace("__restrict", " restrict ");

    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    let has_ptr = tokens.iter().any(|&t| t == "*");
    let has_restrict = tokens.iter().any(|&t| t == "restrict");
    let base: Vec<&str> = tokens
        .into_iter()
        .filter(|&t| t != "*" && t != "restrict")
        .collect();
    let base_str = base.join(" ");

    let ty = match (base_str.as_str(), has_ptr) {
        (
            "int64_t" | "long" | "long long" | "int64" | "size_t" | "uint64_t" | "unsigned long"
            | "unsigned long long",
            false,
        ) => PolyType::I64,
        ("int32_t" | "int" | "signed int" | "signed", false) => PolyType::I32,
        ("uint32_t" | "unsigned" | "unsigned int", false) => PolyType::U32,
        ("int64_t" | "long" | "long long" | "uint64_t", true) => PolyType::PtrI64,
        ("int32_t" | "int" | "uint32_t", true) => PolyType::PtrI32,
        ("double", false) => PolyType::F64,
        ("float", false) => PolyType::F32,
        ("double", true) => PolyType::PtrF64,
        ("float", true) => PolyType::PtrF32,
        ("uint8_t" | "unsigned char" | "char" | "int8_t" | "void", true) => PolyType::PtrU8,
        ("bool" | "_Bool", false) => PolyType::Bool,
        ("void", false) => PolyType::Void,
        // Tier 1 fat slices & UTF-8 string slice
        ("axon_slice_i64" | "struct axon_slice_i64", false) => PolyType::SliceI64,
        ("axon_slice_f64" | "struct axon_slice_f64", false) => PolyType::SliceF64,
        ("axon_slice_f32" | "struct axon_slice_f32", false) => PolyType::SliceF32,
        ("axon_slice_i32" | "struct axon_slice_i32", false) => PolyType::SliceI32,
        ("axon_slice_u8" | "struct axon_slice_u8", false) => PolyType::SliceU8,
        ("axon_str_t" | "struct axon_str_t", false) => PolyType::StrSlice,
        // Tier 2 Option / Result / Arena / ArenaVec
        ("axon_opt_i64" | "struct axon_opt_i64", false) => PolyType::OptionI64,
        ("axon_opt_f64" | "struct axon_opt_f64", false) => PolyType::OptionF64,
        ("axon_res_i64" | "struct axon_res_i64", false) => PolyType::ResultI64,
        ("axon_arena_t" | "struct axon_arena_t", true) => PolyType::PtrArena,
        ("axon_vec_i64" | "struct axon_vec_i64", false) => PolyType::ArenaVecI64,
        ("axon_vec_f64" | "struct axon_vec_f64", false) => PolyType::ArenaVecF64,
        ("axon_vec_f32" | "struct axon_vec_f32", false) => PolyType::ArenaVecF32,
        ("axon_vec_u8" | "struct axon_vec_u8", false) => PolyType::ArenaVecU8,
        _ => return None,
    };

    Some((ty, has_restrict || ty.is_ptr()))
}

/// Extract exported (non-`static`) C function signatures from C source code.
pub fn parse_c_signatures(source: &str) -> Result<Vec<ExternDecl>> {
    let cleaned = strip_c_comments_and_preproc(source);
    let bytes = cleaned.as_bytes();
    let mut decls = Vec::new();
    let mut brace_depth = 0usize;
    let mut stmt_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if brace_depth == 0 {
                    let header = cleaned[stmt_start..i].trim();
                    if let Some(decl) = parse_c_fn_header(header) {
                        decls.push(decl);
                    }
                }
                brace_depth += 1;
                i += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                i += 1;
                if brace_depth == 0 {
                    stmt_start = i;
                }
            }
            b';' if brace_depth == 0 => {
                // Skip forward declarations / typedefs / globals
                i += 1;
                stmt_start = i;
            }
            _ => i += 1,
        }
    }

    Ok(decls)
}

fn parse_c_fn_header(header: &str) -> Option<ExternDecl> {
    let lparen = header.find('(')?;
    let rparen = header.rfind(')')?;
    if rparen <= lparen {
        return None;
    }

    let before_paren = header[..lparen].trim();
    if before_paren.split_whitespace().any(|w| w == "static") {
        return None;
    }

    // Split return type + function name
    let before_spaced = before_paren.replace('*', "* ");
    let parts: Vec<&str> = before_spaced.split_whitespace().collect();
    if parts.len() < 2 {
        return None;
    }
    let fn_name = parts.last()?.trim_start_matches('*');
    if !fn_name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
        || fn_name.is_empty()
    {
        return None;
    }
    let ret_raw = parts[..parts.len() - 1].join(" ");
    let (ret_type, _) = map_c_type(&ret_raw)?;

    let params_str = header[lparen + 1..rparen].trim();
    let mut params = Vec::new();
    if !params_str.is_empty() && params_str != "void" {
        for (idx, raw_param) in params_str.split(',').enumerate() {
            let p = raw_param.trim();
            if p.is_empty() || p == "..." {
                continue;
            }
            // Split off parameter name (last identifier)
            let p_spaced = p.replace('*', " * ");
            let p_parts: Vec<&str> = p_spaced.split_whitespace().collect();
            if p_parts.len() < 2 {
                // Unnamed param (e.g. `int64_t`)
                let (ty, noalias) = map_c_type(p)?;
                params.push(Param {
                    name: format!("arg{idx}"),
                    ty,
                    noalias,
                });
            } else {
                let pname = p_parts.last().unwrap().trim_end_matches("[]").to_string();
                let is_array = p_parts.last().unwrap().ends_with("[]");
                let mut type_raw = p_parts[..p_parts.len() - 1].join(" ");
                if is_array {
                    type_raw.push_str(" *");
                }
                let (ty, noalias) = map_c_type(&type_raw)?;
                params.push(Param {
                    name: pname,
                    ty,
                    noalias,
                });
            }
        }
    }

    Some(ExternDecl {
        name: fn_name.to_string(),
        source_lang: SourceLang::C,
        params,
        ret_type,
        pure: false,
    })
}

/// Compile a `.c` file to LLVM bitcode (`.bc`) using `/usr/bin/clang -O3 -flto=full -emit-llvm -c`.
pub fn compile_c_to_bitcode(
    clang_path: &Path,
    c_path: &Path,
    bc_path: &Path,
    opt_level: u8,
) -> Result<()> {
    let opt_flag = format!("-O{}", opt_level.min(3));
    let output = Command::new(clang_path)
        .arg(&opt_flag)
        .arg("-flto=full")
        .arg("-fPIC")
        .arg("-fno-semantic-interposition")
        .arg("-emit-llvm")
        .arg("-c")
        .arg(c_path)
        .arg("-o")
        .arg(bc_path)
        .output()?;

    if !output.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!("{} {opt_flag} -flto=full -emit-llvm -c {}", clang_path.display(), c_path.display()),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        });
    }
    Ok(())
}
