//! Wave F3 (Coreutils Phase CU-3) — Zero-Spawn In-Process `axond cu.*` RPCs (`axon.cu.<tool>/1`).
//!
//! Cuts agent file/search/stat/hash tool latency from `~1 ms` `fork+exec` down to `< 50 µs`
//! over authenticated `AF_UNIX` while enforcing context bounds (`max_bytes`, `max_lines`)
//! and `TaintClass` provenance envelopes.

use std::fs;
use std::io::Read as _;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::promote::TaintClass;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuEnvelope {
    pub schema: String,
    pub ok: bool,
    pub taint: String,
    pub truncated: bool,
    pub elapsed_us: u64,
    pub result: serde_json::Value,
}

fn taint_str(t: TaintClass) -> &'static str {
    match t {
        TaintClass::Clean => "clean",
        TaintClass::UntrustedExternal => "untrusted_external",
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let d = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// `cu.read_slice` — Bounded UTF-8/lossy file read with hard `max_bytes` & `max_lines` caps.
pub fn cu_read_slice(
    path: &Path,
    max_bytes: usize,
    max_lines: usize,
    taint: TaintClass,
) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    let cap_bytes = max_bytes.clamp(1, 4 * 1024 * 1024);
    let mut f = fs::File::open(path).map_err(|e| format!("cu.read_slice open: {e}"))?;
    let mut buf = vec![0u8; cap_bytes + 1];
    let n = f.read(&mut buf).map_err(|e| format!("cu.read_slice read: {e}"))?;
    let mut truncated = n > cap_bytes;
    let slice = &buf[..n.min(cap_bytes)];
    let text_full = String::from_utf8_lossy(slice);
    let mut lines_out = Vec::new();
    let mut line_count = 0usize;
    for line in text_full.lines() {
        if max_lines > 0 && line_count >= max_lines {
            truncated = true;
            break;
        }
        lines_out.push(line);
        line_count += 1;
    }
    let content = if max_lines > 0 && truncated {
        lines_out.join("\n")
    } else {
        text_full.into_owned()
    };
    Ok(CuEnvelope {
        schema: "axon.cu.read_slice/1".into(),
        ok: true,
        taint: taint_str(taint).into(),
        truncated,
        elapsed_us: t0.elapsed().as_micros() as u64,
        result: serde_json::json!({
            "path": path.to_string_lossy(),
            "bytes_returned": content.len(),
            "lines_returned": line_count,
            "content": content,
        }),
    })
}

/// `cu.wc` — Zero-spawn line/word/byte count + SHA-256 digest.
pub fn cu_wc(path: &Path, taint: TaintClass) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    let data = fs::read(path).map_err(|e| format!("cu.wc read: {e}"))?;
    let mut lines = 0u64;
    let mut words = 0u64;
    let mut in_word = false;
    for &b in &data {
        if b == b'\n' {
            lines += 1;
        }
        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
            in_word = false;
        } else if !in_word {
            words += 1;
            in_word = true;
        }
    }
    let digest = sha256_hex(&data);
    Ok(CuEnvelope {
        schema: "axon.cu.wc/1".into(),
        ok: true,
        taint: taint_str(taint).into(),
        truncated: false,
        elapsed_us: t0.elapsed().as_micros() as u64,
        result: serde_json::json!({
            "path": path.to_string_lossy(),
            "lines": lines,
            "words": words,
            "bytes": data.len(),
            "sha256": digest,
        }),
    })
}

/// `cu.grep` — Zero-spawn fixed-string search returning structured `{line_no, text}` matches.
pub fn cu_grep(
    path: &Path,
    pattern: &str,
    max_lines: usize,
    taint: TaintClass,
) -> Result<CuEnvelope, String> {
    if pattern.is_empty() {
        return Err("cu.grep: pattern cannot be empty".into());
    }
    let t0 = Instant::now();
    let raw = fs::read_to_string(path).map_err(|e| format!("cu.grep read: {e}"))?;
    let cap = if max_lines == 0 { 200 } else { max_lines.min(5000) };
    let mut matches_total = 0usize;
    let mut truncated = false;
    let mut hits = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if line.contains(pattern) {
            matches_total += 1;
            if hits.len() < cap {
                hits.push(serde_json::json!({
                    "line_no": idx + 1,
                    "text": line,
                }));
            } else {
                truncated = true;
            }
        }
    }
    Ok(CuEnvelope {
        schema: "axon.cu.grep/1".into(),
        ok: true,
        taint: taint_str(taint).into(),
        truncated,
        elapsed_us: t0.elapsed().as_micros() as u64,
        result: serde_json::json!({
            "path": path.to_string_lossy(),
            "pattern": pattern,
            "matches": matches_total,
            "lines": hits,
        }),
    })
}

/// `cu.stat` — Zero-spawn structured file metadata.
pub fn cu_stat(path: &Path, taint: TaintClass) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    let meta = fs::symlink_metadata(path).map_err(|e| format!("cu.stat: {e}"))?;
    #[cfg(unix)]
    let mode_octal = {
        use std::os::unix::fs::PermissionsExt as _;
        format!("{:04o}", meta.permissions().mode() & 0o7777)
    };
    #[cfg(not(unix))]
    let mode_octal = "0644".to_string();
    Ok(CuEnvelope {
        schema: "axon.cu.stat/1".into(),
        ok: true,
        taint: taint_str(taint).into(),
        truncated: false,
        elapsed_us: t0.elapsed().as_micros() as u64,
        result: serde_json::json!({
            "path": path.to_string_lossy(),
            "is_file": meta.is_file(),
            "is_dir": meta.is_dir(),
            "is_symlink": meta.file_type().is_symlink(),
            "size": meta.len(),
            "mode_octal": mode_octal,
        }),
    })
}

/// `cu.ls` — Zero-spawn sorted directory listing with entry cap.
pub fn cu_ls(dir: &Path, max_entries: usize, taint: TaintClass) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    let cap = if max_entries == 0 { 256 } else { max_entries.min(4096) };
    let rd = fs::read_dir(dir).map_err(|e| format!("cu.ls read_dir: {e}"))?;
    let mut rows: Vec<(String, &'static str, u64)> = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let meta = entry.metadata().ok();
        let kind = match meta.as_ref() {
            Some(m) if m.is_dir() => "dir",
            Some(m) if m.is_file() => "file",
            _ => "other",
        };
        let size = meta.map(|m| m.len()).unwrap_or(0);
        rows.push((name, kind, size));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let truncated = rows.len() > cap;
    rows.truncate(cap);
    let entries: Vec<serde_json::Value> = rows
        .into_iter()
        .map(|(name, kind, size)| serde_json::json!({ "name": name, "kind": kind, "size": size }))
        .collect();
    Ok(CuEnvelope {
        schema: "axon.cu.ls/1".into(),
        ok: true,
        taint: taint_str(taint).into(),
        truncated,
        elapsed_us: t0.elapsed().as_micros() as u64,
        result: serde_json::json!({
            "dir": dir.to_string_lossy(),
            "count": entries.len(),
            "entries": entries,
        }),
    })
}

/// `cu.hash` — Zero-spawn SHA-256 + byte count.
pub fn cu_hash(path: &Path, taint: TaintClass) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    let data = fs::read(path).map_err(|e| format!("cu.hash read: {e}"))?;
    let digest = sha256_hex(&data);
    Ok(CuEnvelope {
        schema: "axon.cu.hash/1".into(),
        ok: true,
        taint: taint_str(taint).into(),
        truncated: false,
        elapsed_us: t0.elapsed().as_micros() as u64,
        result: serde_json::json!({
            "path": path.to_string_lossy(),
            "sha256": digest,
            "bytes": data.len(),
        }),
    })
}

pub fn cu_find(root: &Path, name_contains: Option<&str>, kind_filter: Option<&str>, max_entries: usize, taint: TaintClass) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    let cap = if max_entries == 0 { 256 } else { max_entries.min(4096) };
    let mut stack = vec![root.to_path_buf()];
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut truncated = false;
    while let Some(dir) = stack.pop() {
        let rd = match fs::read_dir(&dir) { Ok(r) => r, Err(_) => continue };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let path = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            let meta = fs::symlink_metadata(&path).ok();
            let kind = match meta.as_ref() {
                Some(m) if m.is_dir() => "dir",
                Some(m) if m.is_file() => "file",
                Some(m) if m.file_type().is_symlink() => "symlink",
                _ => "other",
            };
            // Always traverse subdirectories even when name_contains or kind_filter excludes the dir itself.
            if kind == "dir" {
                stack.push(path.clone());
            }
            if let Some(needle) = name_contains {
                if !name.contains(needle) {
                    continue;
                }
            }
            if let Some(k) = kind_filter {
                if k != kind {
                    continue;
                }
            }
            if rows.len() >= cap {
                truncated = true;
                break;
            }
            rows.push(serde_json::json!({
                "path": path.to_string_lossy(),
                "kind": kind,
                "size": meta.map(|m| m.len()).unwrap_or(0),
            }));
        }
        if truncated { break; }
    }
    rows.sort_by(|a,b| a["path"].as_str().unwrap_or("").cmp(b["path"].as_str().unwrap_or("")));
    Ok(CuEnvelope{ schema:"axon.cu.find/1".into(), ok:true, taint:taint_str(taint).into(), truncated, elapsed_us:t0.elapsed().as_micros() as u64,
        result: serde_json::json!({"root": root.to_string_lossy(), "count": rows.len(), "matches": rows}) })
}

pub fn cu_diff(path_a: &Path, path_b: &Path, max_hunks: usize, taint: TaintClass) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    let ta = fs::read_to_string(path_a).map_err(|e| format!("cu.diff read a: {e}"))?;
    let tb = fs::read_to_string(path_b).map_err(|e| format!("cu.diff read b: {e}"))?;
    let a: Vec<&str> = ta.lines().collect();
    let b: Vec<&str> = tb.lines().collect();
    let cap = if max_hunks == 0 { 100 } else { max_hunks.min(1000) };
    let mut hunks = Vec::new(); let mut added=0usize; let mut removed=0usize; let mut truncated=false;
    for i in 0..a.len().max(b.len()) {
        let (old,new) = (a.get(i).copied(), b.get(i).copied());
        if old != new {
            match (old,new) { (Some(_),None)=>removed+=1, (None,Some(_))=>added+=1, _=>{added+=1; removed+=1;} }
            if hunks.len() < cap { hunks.push(serde_json::json!({"line": i+1, "old": old.unwrap_or(""), "new": new.unwrap_or("")})); } else { truncated=true; }
        }
    }
    Ok(CuEnvelope{ schema:"axon.cu.diff/1".into(), ok:true, taint:taint_str(taint).into(), truncated, elapsed_us:t0.elapsed().as_micros() as u64,
        result: serde_json::json!({"equal": a==b, "added": added, "removed": removed, "hunks": hunks}) })
}

pub fn cu_mutate(op: &str, src: &Path, dst: Option<&Path>, mode: Option<u32>, dry_run: bool, taint: TaintClass) -> Result<CuEnvelope, String> {
    let t0 = Instant::now();
    if matches!(taint, TaintClass::UntrustedExternal) && !dry_run { return Err("cu.mutate: untrusted taint refused (dry_run only)".into()); }
    if !matches!(op, "cp"|"mv"|"rm"|"mkdir"|"chmod"|"ln") { return Err(format!("cu.mutate: unknown op `{op}`")); }
    if matches!(op, "cp" | "mv" | "ln") && dst.is_none() {
        return Err(format!("cu.mutate {op}: missing dst"));
    }
    if op == "chmod" && mode.is_none() {
        return Err("cu.mutate chmod: missing mode".into());
    }
    if !dry_run {
        match op {
            "cp" => { let d = dst.unwrap(); fs::copy(src, d).map_err(|e| format!("cu.mutate cp: {e}"))?; }
            "mv" => { let d = dst.unwrap(); fs::rename(src, d).map_err(|e| format!("cu.mutate mv: {e}"))?; }
            "rm" => {
                let meta = fs::symlink_metadata(src).map_err(|e| format!("cu.mutate rm: {e}"))?;
                if meta.is_dir() { fs::remove_dir_all(src).map_err(|e| format!("cu.mutate rm: {e}"))?; } else { fs::remove_file(src).map_err(|e| format!("cu.mutate rm: {e}"))?; }
            }
            "mkdir" => fs::create_dir_all(src).map_err(|e| format!("cu.mutate mkdir: {e}"))?,
            "chmod" => { let m = mode.unwrap(); #[cfg(unix)] { use std::os::unix::fs::PermissionsExt as _; fs::set_permissions(src, fs::Permissions::from_mode(m)).map_err(|e| format!("cu.mutate chmod: {e}"))?; } #[cfg(not(unix))] { let _ = m; } }
            "ln" => { let d = dst.unwrap(); #[cfg(unix)] std::os::unix::fs::symlink(src, d).map_err(|e| format!("cu.mutate ln: {e}"))?; #[cfg(not(unix))] return Err("cu.mutate ln: unix only".into()); }
            _ => unreachable!(),
        }
    }
    Ok(CuEnvelope{ schema:"axon.cu.mutate/1".into(), ok:true, taint:taint_str(taint).into(), truncated:false, elapsed_us:t0.elapsed().as_micros() as u64,
        result: serde_json::json!({"op": op, "src": src.to_string_lossy(), "dst": dst.map(|d| d.to_string_lossy().to_string()), "dry_run": dry_run, "applied": !dry_run}) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_f3_coreutils_rpc_and_bounds() {
        let tmp = std::env::temp_dir().join(format!("axon_cu_rpc_f3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let f = tmp.join("sample.txt");
        fs::write(&f, "alpha line\nbeta target line\ngamma target line\ndelta\n").unwrap();

        let r_slice = cu_read_slice(&f, 16, 2, TaintClass::Clean).unwrap();
        assert_eq!(r_slice.schema, "axon.cu.read_slice/1");
        assert!(r_slice.truncated);

        let r_wc = cu_wc(&f, TaintClass::Clean).unwrap();
        assert_eq!(r_wc.result["lines"], 4);
        assert_eq!(r_wc.result["words"], 9);

        let r_grep = cu_grep(&f, "target", 1, TaintClass::UntrustedExternal).unwrap();
        assert_eq!(r_grep.taint, "untrusted_external");
        assert_eq!(r_grep.result["matches"], 2);
        assert_eq!(r_grep.result["lines"].as_array().unwrap().len(), 1);
        assert!(r_grep.truncated);

        let r_stat = cu_stat(&f, TaintClass::Clean).unwrap();
        assert_eq!(r_stat.result["is_file"], true);

        let r_ls = cu_ls(&tmp, 10, TaintClass::Clean).unwrap();
        assert_eq!(r_ls.result["count"], 1);

        let r_hash = cu_hash(&f, TaintClass::Clean).unwrap();
        assert_eq!(r_hash.result["sha256"], r_wc.result["sha256"]);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_g4_cu_find_diff_and_mutate() {
        let tmp = std::env::temp_dir().join(format!("axon_cu_g4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp); fs::create_dir_all(&tmp.join("sub")).unwrap();
        fs::write(tmp.join("a.txt"), "one\ntwo\nthree\n").unwrap();
        fs::write(tmp.join("sub").join("b.txt"), "one\nTWO\nthree\nfour\n").unwrap();
        let f = cu_find(&tmp, Some("b"), Some("file"), 10, TaintClass::Clean).unwrap();
        assert_eq!(f.schema, "axon.cu.find/1"); assert_eq!(f.result["count"], 1);
        let d = cu_diff(&tmp.join("a.txt"), &tmp.join("sub").join("b.txt"), 10, TaintClass::Clean).unwrap();
        assert_eq!(d.result["equal"], false); assert_eq!(d.result["added"], 2); assert_eq!(d.result["removed"], 1);
        // dry-run: no mutation
        let dry = cu_mutate("cp", &tmp.join("a.txt"), Some(&tmp.join("c.txt")), None, true, TaintClass::Clean).unwrap();
        assert_eq!(dry.result["applied"], false); assert!(!tmp.join("c.txt").exists());
        // untrusted refusal
        assert!(cu_mutate("cp", &tmp.join("a.txt"), Some(&tmp.join("c.txt")), None, false, TaintClass::UntrustedExternal).is_err());
        // real ops
        cu_mutate("cp", &tmp.join("a.txt"), Some(&tmp.join("c.txt")), None, false, TaintClass::Clean).unwrap();
        assert!(tmp.join("c.txt").exists());
        cu_mutate("mkdir", &tmp.join("newdir"), None, None, false, TaintClass::Clean).unwrap();
        assert!(tmp.join("newdir").is_dir());
        cu_mutate("chmod", &tmp.join("c.txt"), None, Some(0o600), false, TaintClass::Clean).unwrap();
        cu_mutate("mv", &tmp.join("c.txt"), Some(&tmp.join("moved.txt")), None, false, TaintClass::Clean).unwrap();
        assert!(tmp.join("moved.txt").exists() && !tmp.join("c.txt").exists());
        cu_mutate("rm", &tmp.join("moved.txt"), None, None, false, TaintClass::Clean).unwrap();
        assert!(!tmp.join("moved.txt").exists());
        let _ = fs::remove_dir_all(&tmp);
    }
}
