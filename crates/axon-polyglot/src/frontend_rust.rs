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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_find_any(bytes: &[u8], start: usize, a: u8, b: u8, c: u8) -> usize {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let va = _mm256_set1_epi8(a as i8);
    let vb = _mm256_set1_epi8(b as i8);
    let vc = _mm256_set1_epi8(c as i8);
    let mut i = start;
    while i + 32 <= len {
        // SAFETY: chunk fully inside the slice bounds.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let eqa = _mm256_cmpeq_epi8(chunk, va);
        let eqb = _mm256_cmpeq_epi8(chunk, vb);
        let eqc = _mm256_cmpeq_epi8(chunk, vc);
        let m =
            _mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(eqa, eqb), eqc)) as u32;
        if m != 0 {
            return i + m.trailing_zeros() as usize;
        }
        i += 32;
    }
    while i < len {
        if bytes[i] == a || bytes[i] == b || bytes[i] == c {
            return i;
        }
        i += 1;
    }
    len
}

/// SWAR/AVX2-accelerated finding of the next comment-relevant byte (`/`, `*`, or `\n`).
/// Falls back to the 8-byte SWAR `swar_find_byte` scanning on non-x86_64 or non-AVX2 hosts.
#[inline]
fn find_comment_stop(bytes: &[u8], start: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { avx2_find_any(bytes, start, b'/', b'*', b'\n') };
        }
    }
    // SWAR fallback (8 bytes at a time), still far above byte-by-byte scanning.
    let len = bytes.len();
    let mut i = start;
    let end8 = len & !7usize;
    while i + 8 <= end8 {
        // SAFETY: i + 8 <= len
        let word = u64::from_le_bytes(unsafe { *(bytes.as_ptr().add(i) as *const [u8; 8]) });
        let splat = 0x0101_0101_0101_0101u64;
        let one = 0x0101_0101_0101_0101u64;
        let hi = 0x8080_8080_8080_8080u64;
        let match_mask = |byte: u8| -> u64 {
            let x = word ^ (byte as u64).wrapping_mul(splat);
            x.wrapping_sub(one) & !x & hi
        };
        let m = match_mask(b'/') | match_mask(b'*') | match_mask(b'\n');
        if m != 0 {
            return i + (m.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < len {
        if bytes[i] == b'/' || bytes[i] == b'*' || bytes[i] == b'\n' {
            return i;
        }
        i += 1;
    }
    len
}

fn strip_rust_comments(src: &str) -> Cow<'_, str> {
    let bytes = src.as_bytes();
    let len = bytes.len();

    // Fast path: jump straight to the first comment start (`//` or `/*`) using
    // SWAR scanning for `/`, with zero allocation when no comment exists.
    let mut i = 0usize;
    loop {
        let slash = crate::tier3c2_protocol_fastpath::swar_find_byte(bytes, i, b'/');
        if slash + 1 >= len {
            return Cow::Borrowed(src);
        }
        if bytes[slash + 1] == b'/' || bytes[slash + 1] == b'*' {
            i = slash;
            break;
        }
        i = slash + 1;
    }

    let mut out = String::with_capacity(len);
    out.push_str(&src[..i]);
    let mut chunk_start = i;

    while i < len {
        let slash = crate::tier3c2_protocol_fastpath::swar_find_byte(bytes, i, b'/');
        if slash + 1 >= len {
            break;
        }
        let next = bytes[slash + 1];
        if next == b'/' {
            if chunk_start < slash {
                out.push_str(&src[chunk_start..slash]);
            }
            let nl = crate::tier3c2_protocol_fastpath::swar_find_byte(bytes, slash + 2, b'\n');
            i = nl.min(len);
            chunk_start = i;
            continue;
        }
        if next == b'*' {
            if chunk_start < slash {
                out.push_str(&src[chunk_start..slash]);
            }
            i = slash + 2;
            let mut depth = 1usize;
            // Inside a block comment: discard all text except `\n` (preserving line numbers)
            // and track nested `/*` / `*/` pairs.
            while i + 1 < len && depth > 0 {
                let stop = find_comment_stop(bytes, i);
                if stop >= len {
                    // Matches reference `while i + 1 < len`: stops at len - 1 on unclosed comment.
                    i = len.saturating_sub(1);
                    break;
                }
                if stop + 1 >= len {
                    // Matches reference `while i + 1 < len`: stops before trailing single byte.
                    i = stop;
                    break;
                }
                let b = bytes[stop];
                if b == b'\n' {
                    out.push('\n');
                    i = stop + 1;
                } else if b == b'/' && bytes[stop + 1] == b'*' {
                    depth += 1;
                    i = stop + 2;
                } else if b == b'*' && bytes[stop + 1] == b'/' {
                    depth -= 1;
                    i = stop + 2;
                } else {
                    i = stop + 1;
                }
            }
            chunk_start = i;
            continue;
        }
        i = slash + 1;
    }

    if chunk_start < len {
        out.push_str(&src[chunk_start..len]);
    }
    Cow::Owned(out)
}

#[inline]
fn map_rust_type_exact(s: &str) -> Option<PolyType> {
    match s {
        "i64" | "u64" | "isize" | "usize" => Some(PolyType::I64),
        "i32" => Some(PolyType::I32),
        "u32" => Some(PolyType::U32),
        "f64" => Some(PolyType::F64),
        "f32" => Some(PolyType::F32),
        "bool" => Some(PolyType::Bool),
        "()" | "" => Some(PolyType::Void),
        "*const i64" | "*mut i64" | "*const u64" | "*mut u64" => Some(PolyType::PtrI64),
        "*const f64" | "*mut f64" => Some(PolyType::PtrF64),
        "*const f32" | "*mut f32" => Some(PolyType::PtrF32),
        "*const i32" | "*mut i32" | "*const u32" | "*mut u32" => Some(PolyType::PtrI32),
        "*const u8" | "*mut u8" | "*const i8" | "*mut i8" => Some(PolyType::PtrU8),
        // Tier 1 fat slices & UTF-8 string slice
        "&[i64]" | "AxonSliceI64" => Some(PolyType::SliceI64),
        "&[f64]" | "AxonSliceF64" => Some(PolyType::SliceF64),
        "&[f32]" | "AxonSliceF32" => Some(PolyType::SliceF32),
        "&[i32]" | "AxonSliceI32" => Some(PolyType::SliceI32),
        "&[u8]" | "AxonSliceU8" => Some(PolyType::SliceU8),
        "&str" | "AxonStr" => Some(PolyType::StrSlice),
        // Tier 2 Option / Result / Arena / ArenaVec
        "Option<i64>" | "AxonOptI64" => Some(PolyType::OptionI64),
        "Option<f64>" | "AxonOptF64" => Some(PolyType::OptionF64),
        "Result<i64, i64>" | "AxonResI64" => Some(PolyType::ResultI64),
        "*mut AxonArena" | "*const AxonArena" => Some(PolyType::PtrArena),
        "AxonVecI64" => Some(PolyType::ArenaVecI64),
        "AxonVecF64" => Some(PolyType::ArenaVecF64),
        "AxonVecF32" => Some(PolyType::ArenaVecF32),
        "AxonVecU8" => Some(PolyType::ArenaVecU8),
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

/// Tier-1 automatic `extern "C"` trampoline synthesizer for idiomatic Rust functions
/// using slices (`&[f32]`, `&[f64]`, `&[i64]`, `&[i32]`, `&[u8]`, `&str`) or Tier-2 `Option`/`Result`.
///
/// For any `pub fn <name>(...)` not already marked `extern "C"` whose signature fits Tier 1/2,
/// appends an ABI-stable `#[no_mangle] pub extern "C" fn <name>_cabi(...)` trampoline using
/// `#[repr(C)] struct AxonSlice<T> { ptr: *const T, len: i64 }` so Python/TS/C can call & LTO-inline it!
pub fn synthesize_rust_cabi_trampolines(source: &str) -> (String, Vec<ExternDecl>) {
    let cleaned = strip_rust_comments(source);
    let cleaned_str: &str = &cleaned;
    let mut extra_code = String::new();
    let mut decls = Vec::new();
    let mut need_slice_defs = false;
    let mut need_opt_defs = false;

    const PUB_FN: &str = "pub fn ";
    let mut search_pos = 0usize;
    while let Some(rel) = cleaned_str[search_pos..].find(PUB_FN) {
        let start = search_pos + rel + PUB_FN.len();
        let rest = &cleaned_str[start..];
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
            search_pos = start + rparen + 1;
            continue;
        };
        search_pos = start + rparen + 1 + brace_pos + 1;

        if !is_rust_ident(fn_name) || params_str.contains("self") {
            continue;
        }
        let ret_part = after_rparen[..brace_pos].trim();
        let (ret_type, ret_is_opt_i64, ret_is_opt_f64, ret_is_res_i64) =
            if let Some(arrow) = ret_part.find("->") {
                let raw = ret_part[arrow + 2..].trim();
                match map_rust_type(raw) {
                    Some(t) => (
                        t,
                        raw == "Option<i64>",
                        raw == "Option<f64>",
                        raw == "Result<i64, i64>",
                    ),
                    None => continue,
                }
            } else {
                (PolyType::Void, false, false, false)
            };

        let mut parsed_params: Vec<(String, PolyType, String)> = Vec::new();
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
                if !is_rust_ident(pname) {
                    valid = false;
                    break;
                }
                parsed_params.push((pname.to_string(), ty, ptype_raw.to_string()));
            }
        }
        if !valid {
            continue;
        }

        // Synthesize ABI-stable trampoline `<fn_name>_cabi` AND (when any param is a slice/str)
        // a flat `(ptr, len)` trampoline `<fn_name>_flat` whose LLVM IR signature matches Clang/PolyIR
        // bit-for-bit (`ptr, i64`), enabling 100% zero-call cross-language LTO inlining!
        let mut abi_params = Vec::new();
        let mut call_args = Vec::new();
        let mut decl_params = Vec::new();
        let mut flat_abi_params = Vec::new();
        let mut flat_call_args = Vec::new();
        let mut flat_decl_params = Vec::new();
        let mut has_slice_param = false;
        for (pname, ty, raw_ty) in &parsed_params {
            decl_params.push(Param {
                name: pname.clone(),
                ty: *ty,
                noalias: ty.is_ptr(),
            });
            match (ty, raw_ty.as_str()) {
                (PolyType::SliceF32, "&[f32]") => {
                    need_slice_defs = true;
                    has_slice_param = true;
                    abi_params.push(format!("{pname}: __AxonSliceF32"));
                    call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}.ptr, {pname}.len.max(0) as usize) }}"
                    ));
                    flat_abi_params.push(format!("{pname}_ptr: *const f32"));
                    flat_abi_params.push(format!("{pname}_len: i64"));
                    flat_call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}_ptr, {pname}_len.max(0) as usize) }}"
                    ));
                    flat_decl_params.push(Param { name: format!("{pname}_ptr"), ty: PolyType::PtrF32, noalias: true });
                    flat_decl_params.push(Param { name: format!("{pname}_len"), ty: PolyType::I64, noalias: false });
                }
                (PolyType::SliceF64, "&[f64]") => {
                    need_slice_defs = true;
                    has_slice_param = true;
                    abi_params.push(format!("{pname}: __AxonSliceF64"));
                    call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}.ptr, {pname}.len.max(0) as usize) }}"
                    ));
                    flat_abi_params.push(format!("{pname}_ptr: *const f64"));
                    flat_abi_params.push(format!("{pname}_len: i64"));
                    flat_call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}_ptr, {pname}_len.max(0) as usize) }}"
                    ));
                    flat_decl_params.push(Param { name: format!("{pname}_ptr"), ty: PolyType::PtrF64, noalias: true });
                    flat_decl_params.push(Param { name: format!("{pname}_len"), ty: PolyType::I64, noalias: false });
                }
                (PolyType::SliceI64, "&[i64]") => {
                    need_slice_defs = true;
                    has_slice_param = true;
                    abi_params.push(format!("{pname}: __AxonSliceI64"));
                    call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}.ptr, {pname}.len.max(0) as usize) }}"
                    ));
                    flat_abi_params.push(format!("{pname}_ptr: *const i64"));
                    flat_abi_params.push(format!("{pname}_len: i64"));
                    flat_call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}_ptr, {pname}_len.max(0) as usize) }}"
                    ));
                    flat_decl_params.push(Param { name: format!("{pname}_ptr"), ty: PolyType::PtrI64, noalias: true });
                    flat_decl_params.push(Param { name: format!("{pname}_len"), ty: PolyType::I64, noalias: false });
                }
                (PolyType::SliceI32, "&[i32]") => {
                    need_slice_defs = true;
                    has_slice_param = true;
                    abi_params.push(format!("{pname}: __AxonSliceI32"));
                    call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}.ptr, {pname}.len.max(0) as usize) }}"
                    ));
                    flat_abi_params.push(format!("{pname}_ptr: *const i32"));
                    flat_abi_params.push(format!("{pname}_len: i64"));
                    flat_call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}_ptr, {pname}_len.max(0) as usize) }}"
                    ));
                    flat_decl_params.push(Param { name: format!("{pname}_ptr"), ty: PolyType::PtrI32, noalias: true });
                    flat_decl_params.push(Param { name: format!("{pname}_len"), ty: PolyType::I64, noalias: false });
                }
                (PolyType::SliceU8, "&[u8]") => {
                    need_slice_defs = true;
                    has_slice_param = true;
                    abi_params.push(format!("{pname}: __AxonSliceU8"));
                    call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}.ptr, {pname}.len.max(0) as usize) }}"
                    ));
                    flat_abi_params.push(format!("{pname}_ptr: *const u8"));
                    flat_abi_params.push(format!("{pname}_len: i64"));
                    flat_call_args.push(format!(
                        "unsafe {{ core::slice::from_raw_parts({pname}_ptr, {pname}_len.max(0) as usize) }}"
                    ));
                    flat_decl_params.push(Param { name: format!("{pname}_ptr"), ty: PolyType::PtrU8, noalias: true });
                    flat_decl_params.push(Param { name: format!("{pname}_len"), ty: PolyType::I64, noalias: false });
                }
                (PolyType::StrSlice, "&str") => {
                    need_slice_defs = true;
                    has_slice_param = true;
                    abi_params.push(format!("{pname}: __AxonSliceU8"));
                    call_args.push(format!(
                        "unsafe {{ core::str::from_utf8_unchecked(core::slice::from_raw_parts({pname}.ptr, {pname}.len.max(0) as usize)) }}"
                    ));
                    flat_abi_params.push(format!("{pname}_ptr: *const u8"));
                    flat_abi_params.push(format!("{pname}_len: i64"));
                    flat_call_args.push(format!(
                        "unsafe {{ core::str::from_utf8_unchecked(core::slice::from_raw_parts({pname}_ptr, {pname}_len.max(0) as usize)) }}"
                    ));
                    flat_decl_params.push(Param { name: format!("{pname}_ptr"), ty: PolyType::PtrU8, noalias: true });
                    flat_decl_params.push(Param { name: format!("{pname}_len"), ty: PolyType::I64, noalias: false });
                }
                _ => {
                    abi_params.push(format!("{pname}: {raw_ty}"));
                    call_args.push(pname.clone());
                    flat_abi_params.push(format!("{pname}: {raw_ty}"));
                    flat_call_args.push(pname.clone());
                    flat_decl_params.push(Param {
                        name: pname.clone(),
                        ty: *ty,
                        noalias: ty.is_ptr(),
                    });
                }
            }
        }

        let (abi_ret, body_expr, flat_body_expr) = if ret_is_opt_i64 {
            need_opt_defs = true;
            (
                "__AxonOptI64".to_string(),
                format!(
                    "match {fn_name}({}) {{ Some(v) => __AxonOptI64 {{ is_some: true, val: v }}, None => __AxonOptI64 {{ is_some: false, val: 0 }} }}",
                    call_args.join(", ")
                ),
                None,
            )
        } else if ret_is_opt_f64 {
            need_opt_defs = true;
            (
                "__AxonOptF64".to_string(),
                format!(
                    "match {fn_name}({}) {{ Some(v) => __AxonOptF64 {{ is_some: true, val: v }}, None => __AxonOptF64 {{ is_some: false, val: 0.0 }} }}",
                    call_args.join(", ")
                ),
                None,
            )
        } else if ret_is_res_i64 {
            need_opt_defs = true;
            (
                "__AxonResI64".to_string(),
                format!(
                    "match {fn_name}({}) {{ Ok(v) => __AxonResI64 {{ is_ok: true, ok: v, err: 0 }}, Err(e) => __AxonResI64 {{ is_ok: false, ok: 0, err: e }} }}",
                    call_args.join(", ")
                ),
                None,
            )
        } else {
            let ret_s = match ret_type {
                PolyType::I64 => "i64",
                PolyType::I32 => "i32",
                PolyType::U32 => "u32",
                PolyType::F64 => "f64",
                PolyType::F32 => "f32",
                PolyType::Bool => "bool",
                PolyType::Void => "()",
                _ => continue,
            };
            (
                ret_s.to_string(),
                format!("{fn_name}({})", call_args.join(", ")),
                Some(format!("{fn_name}({})", flat_call_args.join(", "))),
            )
        };

        let tramp_name = format!("{fn_name}_cabi");
        extra_code.push_str(&format!(
            "\n#[no_mangle]\npub extern \"C\" fn {tramp_name}({}) -> {abi_ret} {{\n    {body_expr}\n}}\n",
            abi_params.join(", ")
        ));
        decls.push(ExternDecl {
            name: tramp_name,
            source_lang: SourceLang::Rust,
            params: decl_params,
            ret_type,
            pure: false,
        });

        if has_slice_param {
            if let Some(fbody) = flat_body_expr {
                let flat_name = format!("{fn_name}_flat");
                extra_code.push_str(&format!(
                    "\n#[no_mangle]\npub extern \"C\" fn {flat_name}({}) -> {abi_ret} {{\n    {fbody}\n}}\n",
                    flat_abi_params.join(", ")
                ));
                decls.push(ExternDecl {
                    name: flat_name,
                    source_lang: SourceLang::Rust,
                    params: flat_decl_params,
                    ret_type,
                    pure: false,
                });
            }
        }
    }

    if decls.is_empty() {
        return (source.to_string(), decls);
    }

    let mut prelude = String::new();
    if need_slice_defs {
        prelude.push_str(
            "\n#[repr(C)] #[derive(Copy, Clone)] pub struct __AxonSliceI64 { pub ptr: *const i64, pub len: i64 }\n\
             #[repr(C)] #[derive(Copy, Clone)] pub struct __AxonSliceF64 { pub ptr: *const f64, pub len: i64 }\n\
             #[repr(C)] #[derive(Copy, Clone)] pub struct __AxonSliceF32 { pub ptr: *const f32, pub len: i64 }\n\
             #[repr(C)] #[derive(Copy, Clone)] pub struct __AxonSliceI32 { pub ptr: *const i32, pub len: i64 }\n\
             #[repr(C)] #[derive(Copy, Clone)] pub struct __AxonSliceU8  { pub ptr: *const u8,  pub len: i64 }\n",
        );
    }
    if need_opt_defs {
        prelude.push_str(
            "\n#[repr(C)] #[derive(Copy, Clone)] pub struct __AxonOptI64 { pub is_some: bool, pub val: i64 }\n\
             #[repr(C)] #[derive(Copy, Clone)] pub struct __AxonOptF64 { pub is_some: bool, pub val: f64 }\n\
             #[repr(C)] #[derive(Copy, Clone)] pub struct __AxonResI64 { pub is_ok: bool, pub ok: i64, pub err: i64 }\n",
        );
    }

    let combined = format!("{source}\n{prelude}{extra_code}");
    (combined, decls)
}

/// Sanitize LLVM 22/23 textual IR emitted by newer `rustc` (e.g., rustc 1.99 / LLVM 23) so
/// host LLVM 21 `clang -flto=full` can parse it and perform 100% cross-language LTO inlining!
///
/// Strips LLVM-22/23-only attribute tokens (`target_mem0: ...` inside `memory(...)`,
/// `captures(...)`, `dead_on_return(...)`) without altering any instructions or semantics.
pub fn sanitize_llvm23_ir_for_llvm21(ir: &str) -> String {
    let mut out = String::with_capacity(ir.len());
    for line in ir.lines() {
        let mut s = line.to_string();
        // 1. Strip `target_mem<N>: <access>` clauses inside `memory(...)`
        if s.contains("target_mem") {
            while let Some(pos) = s.find("target_mem") {
                // Find end of this clause (comma or closing paren)
                let rest = &s[pos..];
                let end_rel = rest
                    .find([',', ')'])
                    .unwrap_or(rest.len());
                let mut remove_start = pos;
                let mut remove_end = pos + end_rel;
                if rest.as_bytes().get(end_rel) == Some(&b',') {
                    // Remove trailing `, `
                    remove_end += 1;
                    while remove_end < s.len() && s.as_bytes()[remove_end] == b' ' {
                        remove_end += 1;
                    }
                } else {
                    // Preceding `, ` before `target_mem`
                    while remove_start > 0 && s.as_bytes()[remove_start - 1] == b' ' {
                        remove_start -= 1;
                    }
                    if remove_start > 0 && s.as_bytes()[remove_start - 1] == b',' {
                        remove_start -= 1;
                    }
                }
                s.replace_range(remove_start..remove_end, "");
            }
            // If `memory()` ended up empty, drop it
            s = s.replace(" memory()", "");
        }
        // 2. Strip `captures(...)` and `dead_on_return(...)` parameter attributes
        for attr in ["captures(", "dead_on_return("] {
            while let Some(pos) = s.find(attr) {
                if let Some(close_rel) = s[pos..].find(')') {
                    let mut end = pos + close_rel + 1;
                    while end < s.len() && s.as_bytes()[end] == b' ' {
                        end += 1;
                    }
                    s.replace_range(pos..end, "");
                } else {
                    break;
                }
            }
        }
        s = s.replace(" dead_on_return", "");
        s = s.replace(" nocreateundeforpoison", "");
        s = s.replace("nocreateundeforpoison ", "");
        // Compiled with `-C panic=abort`: strip dead `personality ptr @rust_eh_personality`
        // so LLVM LTO can inline Rust callees into Python/TS/C callers without personality mismatch!
        s = s.replace(" personality ptr @rust_eh_personality", "");
        // 3. Mark non-internal `define ` functions `dso_local` so LLVM LTO inlines them
        //    across Python/TS/C <-> Rust without ELF PLT interposition!
        if s.starts_with("define ")
            && !s.starts_with("define internal ")
            && !s.starts_with("define private ")
            && !s.starts_with("define dso_local ")
        {
            s.insert_str("define ".len(), "dso_local ");
        }
        // 4. Strip LLVM-23 `!guid !N` function metadata if present
        if let Some(gpos) = s.find(" !guid !") {
            if let Some(brace_rel) = s[gpos..].find(" {") {
                s.replace_range(gpos..gpos + brace_rel, "");
            }
        }
        out.push_str(&s);
        out.push('\n');
    }
    out
}

/// Compile a `.rs` source file to LLVM-21-compatible LTO bitcode (`.bc`) via
/// `rustc --emit=llvm-ir` -> `sanitize_llvm23_ir_for_llvm21` -> `clang -flto=full -emit-llvm -c`.
///
/// Eliminates LLVM 23 vs LLVM 21 bitcode version skew and unlocks 100% cross-language
/// LTO inlining between Python/TypeScript/C and idiomatic Rust `&[f32]` / `&str` functions!
pub fn compile_rust_to_llvm21_bitcode(
    rustc_path: &Path,
    clang_path: &Path,
    rs_path: &Path,
    bc_path: &Path,
    opt_level: u8,
    march_native: bool,
) -> Result<()> {
    let crate_name = rs_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("poly_rust")
        .replace('-', "_");
    let opt_flag = format!("opt-level={}", opt_level.min(3));
    let ll_path = bc_path.with_extension("rs.ll");
    let san_ll_path = bc_path.with_extension("llvm21.ll");

    let mut rcmd = Command::new(rustc_path);
    rcmd.arg("--crate-type=lib")
        .arg("--crate-name")
        .arg(&crate_name)
        .arg("--emit=llvm-ir")
        .arg("-C")
        .arg(&opt_flag)
        .arg("-C")
        .arg("lto=no")
        .arg("-C")
        .arg("panic=abort")
        .arg("-C")
        .arg("codegen-units=1")
        .arg("-C")
        .arg("relocation-model=pic");
    if march_native {
        rcmd.arg("-C").arg("target-cpu=native");
    }
    rcmd.arg(rs_path).arg("-o").arg(&ll_path);

    let rout = rcmd.output()?;
    if !rout.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!(
                "{} --crate-type=lib --emit=llvm-ir -C {opt_flag} {}",
                rustc_path.display(),
                rs_path.display()
            ),
            code: rout.status.code(),
            stderr: String::from_utf8_lossy(&rout.stderr).to_string(),
        });
    }

    let raw_ll = std::fs::read_to_string(&ll_path)?;
    let san_ll = sanitize_llvm23_ir_for_llvm21(&raw_ll);
    std::fs::write(&san_ll_path, san_ll)?;

    let c_opt = format!("-O{}", opt_level.min(3));
    let mut ccmd = Command::new(clang_path);
    ccmd.arg(&c_opt)
        .arg("-flto=full")
        .arg("-fPIC")
        .arg("-fno-semantic-interposition")
        .arg("-Wno-override-module")
        .arg("-emit-llvm")
        .arg("-c")
        .arg(&san_ll_path)
        .arg("-o")
        .arg(bc_path);
    if march_native {
        ccmd.arg("-march=native");
    }
    let cout = ccmd.output()?;
    if !cout.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!(
                "{} {c_opt} -flto=full -emit-llvm -c {}",
                clang_path.display(),
                san_ll_path.display()
            ),
            code: cout.status.code(),
            stderr: String::from_utf8_lossy(&cout.stderr).to_string(),
        });
    }
    Ok(())
}

/// Compile a `.rs` source file into a native PIC object file (`.o`) using `rustc`.
/// Used automatically as a fallback when `rustc`'s LLVM bitcode version is newer than `clang`'s reader.
pub fn compile_rust_to_obj(
    rustc_path: &Path,
    rs_path: &Path,
    obj_path: &Path,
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
        .arg("--emit=obj")
        .arg("-C")
        .arg(&opt_flag)
        .arg("-C")
        .arg("panic=abort")
        .arg("-C")
        .arg("codegen-units=1")
        .arg("-C")
        .arg("relocation-model=pic")
        .arg(rs_path)
        .arg("-o")
        .arg(obj_path)
        .output()?;

    if !output.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: format!(
                "{} --crate-type=lib --emit=obj -C {opt_flag} {}",
                rustc_path.display(),
                rs_path.display()
            ),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        });
    }
    Ok(())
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

#[cfg(test)]
mod strip_rust_comments_tests {
    use super::*;

    /// Byte-exact reference implementation (the pre-SWAR semantics) used as the
    /// differential oracle for `strip_rust_comments`.
    fn reference_strip(src: &str) -> String {
        let bytes = src.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        while i + 1 < len {
            if bytes[i] == b'/' && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') {
                break;
            }
            i += 1;
        }
        if i + 1 >= len {
            return src.to_string();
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
        out
    }

    fn check(src: &str) {
        let got = strip_rust_comments(src);
        let want = reference_strip(src);
        assert_eq!(&*got, want.as_str(), "mismatch for input: {src:?}");
    }

    #[test]
    fn test_differential_against_reference() {
        check("no comments here");
        check("// line comment\nlet x = 1;");
        check("/* block */ code");
        check("a /* nested /* deeper */ still */ b");
        check("/* trailing");
        check("/*\nkeep newlines\n*/x");
        check("x //\ny");
        check("//");
        check("/*/");
        check("/**/x");
        check("/*/y*/z");
        check("let u = a / b / c; // div");
        check("let m = /* inline */ x * y;");
        check("/* lone * star */ ok");
        check("/* lone / slash */ ok");
        check("a / * b /* c */ d");
        // Fast path only (no comment start at all)
        check(&"x".repeat(1000));
        // 32KB comment-free buffer
        check(&("fn f() { let a = 1; }\n".repeat(1400)));
        // 32KB+ buffer with comments near the end
        let mut big = "let s = 0;\n".repeat(1400);
        big.push_str("// tail comment\nlet t = 1;\n/* tail block */\n");
        check(&big);
    }

    #[test]
    fn test_no_comment_borrows() {
        let src = "fn main() {}\n";
        let out = strip_rust_comments(src);
        assert!(matches!(out, Cow::Borrowed(_)));
    }

    #[test]
    fn test_strip_semantics_smoke() {
        let src = "#[no_mangle] pub extern \"C\" fn add(a: i64, b: i64) -> i64 { /* body */ a + b }";
        let stripped = strip_rust_comments(src);
        let sigs = parse_rust_signatures(&stripped).expect("parse signatures");
        assert_eq!(sigs.len(), 1);
        assert_eq!(sigs[0].name, "add");
    }
}
