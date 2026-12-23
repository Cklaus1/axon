//! Wave F4 (`OS-MEM`) — Incremental Merkle Semantic & Episodic Memory Fabric.
//!
//! Indexes regular text files under a directory/World incrementally by content SHA-256
//! (zero re-indexing on unchanged files), enforces cryptographic privacy-zone exclusion
//! (`.env`, `.pem`, `.key`, `id_rsa`, `id_ed25519`, `.aws/credentials`, `shadow`, `secrets.json`)
//! BEFORE tokenization, scrubs residual secrets via `shell::scrub_secrets`, and supports
//! taint-scoped TF-weighted retrieval plus cross-generation `diff_gens`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::promote::TaintClass;

const MAX_INDEX_FILE_BYTES: u64 = 256 * 1024;

/// Fail-closed privacy-zone denylist (`OS-MEM-3`): never tokenize or store secrets/keys.
pub fn is_excluded_memory_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let file_name = Path::new(&lower)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if file_name == ".env"
        || file_name.starts_with(".env.")
        || file_name.ends_with(".pem")
        || file_name.ends_with(".key")
        || file_name.ends_with(".p12")
        || file_name == "id_rsa"
        || file_name == "id_ed25519"
        || file_name == "id_ecdsa"
        || file_name == "shadow"
        || file_name == "secrets.json"
        || file_name == "credentials"
    {
        return true;
    }
    lower.contains("/.ssh/")
        || lower.contains("/.aws/")
        || lower.contains("/.gnupg/")
        || lower.contains("password")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn push_ident_tokens(ident: &str, out: &mut Vec<String>) {
    if ident.len() >= 2 {
        out.push(ident.to_string());
        if ident.contains('_') {
            for part in ident.split('_') {
                if part.len() >= 2 {
                    out.push(part.to_string());
                }
            }
        }
    }
}

fn tokenize_text(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            push_ident_tokens(&cur, &mut out);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        push_ident_tokens(&cur, &mut out);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub path: String,
    pub content_sha256: String,
    pub gen_id: u64,
    pub world_id: String,
    pub merkle_sha256: String,
    pub taint: TaintClass,
    pub tokens: Vec<String>,
    pub snippet: String,
    pub ts_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexReceipt {
    pub indexed_files: usize,
    pub skipped_privacy: usize,
    pub skipped_unchanged: usize,
    pub total_entries: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryHit {
    pub path: String,
    pub score: f64,
    pub gen_id: u64,
    pub world_id: String,
    pub merkle_sha256: String,
    pub taint: TaintClass,
    pub snippet: String,
}

#[derive(Default)]
pub struct SemanticMemoryFabric {
    /// Latest entry per canonical relative/absolute path.
    entries: BTreeMap<String, MemoryEntry>,
    /// Per-generation path -> content_sha256 map for `diff_gens`.
    gen_snapshots: BTreeMap<u64, BTreeMap<String, String>>,
    /// Inverted index: token -> set of paths.
    inverted: HashMap<String, BTreeSet<String>>,
}

impl SemanticMemoryFabric {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn walk_files(root: &Path, dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if name == ".git" || name == "target" || name == "node_modules" {
                continue;
            }
            if let Ok(ft) = entry.file_type() {
                if ft.is_dir() {
                    Self::walk_files(root, &p, out);
                } else if ft.is_file() {
                    out.push(p);
                }
            }
        }
    }

    /// Incrementally index all regular text files `<= 256 KiB` under `dir`.
    pub fn index_directory(
        &mut self,
        dir: &Path,
        gen_id: u64,
        world_id: &str,
        merkle_sha256: &str,
        taint: TaintClass,
        ts_ms: u64,
    ) -> Result<IndexReceipt, String> {
        if !dir.is_dir() {
            return Err(format!("mem.index_dir: `{}` is not a directory", dir.display()));
        }
        let mut files = Vec::new();
        Self::walk_files(dir, dir, &mut files);
        files.sort();

        let mut indexed_files = 0usize;
        let mut skipped_privacy = 0usize;
        let mut skipped_unchanged = 0usize;
        let mut gen_map = self.gen_snapshots.remove(&gen_id).unwrap_or_default();

        for fpath in files {
            let rel = fpath
                .strip_prefix(dir)
                .unwrap_or(&fpath)
                .to_string_lossy()
                .to_string();
            if is_excluded_memory_path(&rel) || is_excluded_memory_path(&fpath.to_string_lossy()) {
                skipped_privacy += 1;
                continue;
            }
            let Ok(meta) = fs::metadata(&fpath) else { continue };
            if meta.len() > MAX_INDEX_FILE_BYTES {
                continue;
            }
            let Ok(raw_bytes) = fs::read(&fpath) else { continue };
            // Skip binary files containing NUL bytes.
            if raw_bytes.contains(&0u8) {
                continue;
            }
            let content_sha = sha256_hex(&raw_bytes);
            gen_map.insert(rel.clone(), content_sha.clone());

            if let Some(prev) = self.entries.get(&rel) {
                if prev.content_sha256 == content_sha && prev.taint == taint {
                    skipped_unchanged += 1;
                    continue;
                }
                // Remove stale inverted tokens before re-indexing.
                for tok in &prev.tokens {
                    if let Some(set) = self.inverted.get_mut(tok) {
                        set.remove(&rel);
                    }
                }
            }

            let raw_text = String::from_utf8_lossy(&raw_bytes);
            let scrubbed = crate::shell::scrub_secrets(&raw_text);
            let tokens = tokenize_text(&scrubbed);
            for tok in &tokens {
                self.inverted
                    .entry(tok.clone())
                    .or_default()
                    .insert(rel.clone());
            }
            let snippet: String = scrubbed.chars().take(180).collect();
            self.entries.insert(
                rel.clone(),
                MemoryEntry {
                    path: rel,
                    content_sha256: content_sha,
                    gen_id,
                    world_id: world_id.to_string(),
                    merkle_sha256: merkle_sha256.to_string(),
                    taint,
                    tokens,
                    snippet,
                    ts_ms,
                },
            );
            indexed_files += 1;
        }

        self.gen_snapshots.insert(gen_id, gen_map);
        Ok(IndexReceipt {
            indexed_files,
            skipped_privacy,
            skipped_unchanged,
            total_entries: self.entries.len(),
        })
    }

    /// Query the semantic memory fabric with optional `clean_only` taint barrier.
    pub fn query(&self, q: &str, max_results: usize, clean_only: bool) -> Vec<MemoryHit> {
        let q_tokens = tokenize_text(q);
        if q_tokens.is_empty() {
            return Vec::new();
        }
        let mut candidate_paths: BTreeSet<String> = BTreeSet::new();
        for qt in &q_tokens {
            if let Some(paths) = self.inverted.get(qt) {
                candidate_paths.extend(paths.iter().cloned());
            }
        }
        let mut hits = Vec::new();
        for p in candidate_paths {
            let Some(entry) = self.entries.get(&p) else { continue };
            if clean_only && entry.taint != TaintClass::Clean {
                continue;
            }
            let mut matched = 0usize;
            for qt in &q_tokens {
                matched += entry.tokens.iter().filter(|t| *t == qt).count();
            }
            if matched == 0 {
                continue;
            }
            let score = (matched as f64) / ((entry.tokens.len().max(1) as f64).sqrt());
            hits.push(MemoryHit {
                path: entry.path.clone(),
                score: (score * 1000.0).round() / 1000.0,
                gen_id: entry.gen_id,
                world_id: entry.world_id.clone(),
                merkle_sha256: entry.merkle_sha256.clone(),
                taint: entry.taint,
                snippet: entry.snippet.clone(),
            });
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.path.cmp(&b.path))
        });
        hits.truncate(max_results.max(1));
        hits
    }

    /// Wave L1 (#8): Okapi BM25 ranked semantic retrieval (`k1 = 1.5, b = 0.75`)
    /// with taint-barrier enforcement (`clean_only`) and sub-30ms workspace query latency.
    pub fn search_bm25(&self, q: &str, max_results: usize, clean_only: bool) -> Vec<MemoryHit> {
        let q_tokens = tokenize_text(q);
        if q_tokens.is_empty() || self.entries.is_empty() {
            return Vec::new();
        }
        let n_docs = self.entries.len() as f64;
        let total_len: usize = self.entries.values().map(|e| e.tokens.len()).sum();
        let avg_dl = (total_len as f64 / n_docs).max(1.0);
        let k1 = 1.5_f64;
        let b = 0.75_f64;

        let mut candidate_paths: BTreeSet<String> = BTreeSet::new();
        let mut unique_q: BTreeSet<&str> = BTreeSet::new();
        for qt in &q_tokens {
            unique_q.insert(qt.as_str());
            if let Some(paths) = self.inverted.get(qt) {
                candidate_paths.extend(paths.iter().cloned());
            }
        }

        let mut hits = Vec::new();
        for p in candidate_paths {
            let Some(entry) = self.entries.get(&p) else { continue };
            if clean_only && entry.taint != TaintClass::Clean {
                continue;
            }
            let dl = entry.tokens.len().max(1) as f64;
            let mut bm25 = 0.0_f64;
            for &qt in &unique_q {
                let tf = entry.tokens.iter().filter(|t| t.as_str() == qt).count() as f64;
                if tf == 0.0 {
                    continue;
                }
                let df = self.inverted.get(qt).map(|s| s.len()).unwrap_or(0) as f64;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
                let num = tf * (k1 + 1.0);
                let den = tf + k1 * (1.0 - b + b * (dl / avg_dl));
                bm25 += idf * (num / den);
            }
            if bm25 <= 0.0 {
                continue;
            }
            hits.push(MemoryHit {
                path: entry.path.clone(),
                score: (bm25 * 1000.0).round() / 1000.0,
                gen_id: entry.gen_id,
                world_id: entry.world_id.clone(),
                merkle_sha256: entry.merkle_sha256.clone(),
                taint: entry.taint,
                snippet: entry.snippet.clone(),
            });
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.path.cmp(&b.path))
        });
        hits.truncate(max_results.max(1));
        hits
    }

    /// Time-travel diff: paths added, removed, or content-modified between `gen_a` and `gen_b`.
    pub fn diff_gens(&self, gen_a: u64, gen_b: u64) -> Vec<String> {
        let empty = BTreeMap::new();
        let a = self.gen_snapshots.get(&gen_a).unwrap_or(&empty);
        let b = self.gen_snapshots.get(&gen_b).unwrap_or(&empty);
        let mut all_keys: BTreeSet<&String> = BTreeSet::new();
        all_keys.extend(a.keys());
        all_keys.extend(b.keys());
        let mut changed = Vec::new();
        for k in all_keys {
            if a.get(k) != b.get(k) {
                changed.push(k.clone());
            }
        }
        changed
    }

    /// Export all indexed entries cleanly for lossless `OS-INTEROP-2` export.
    pub fn export_entries(&self) -> Vec<MemoryEntry> {
        self.entries.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_f4_memory_fabric_merkle_incremental_and_privacy() {
        let tmp = std::env::temp_dir().join(format!("axon_mem_f4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("kernel.ax"), "fn fma3_kernel() { avx512_vector_loop }").unwrap();
        fs::write(tmp.join(".env"), "OPENAI_API_KEY=sk-secret-never-index").unwrap();
        fs::write(tmp.join("id_rsa"), "-----BEGIN OPENSSH PRIVATE KEY-----").unwrap();

        let mut fab = SemanticMemoryFabric::new();
        let r1 = fab
            .index_directory(&tmp, 1, "w1", "merkle1", TaintClass::Clean, 100)
            .unwrap();
        assert_eq!(r1.indexed_files, 1);
        assert_eq!(r1.skipped_privacy, 2);
        assert_eq!(r1.skipped_unchanged, 0);

        // Incremental 2nd pass skips unchanged file!
        let r2 = fab
            .index_directory(&tmp, 1, "w1", "merkle1", TaintClass::Clean, 101)
            .unwrap();
        assert_eq!(r2.indexed_files, 0);
        assert_eq!(r2.skipped_unchanged, 1);

        // Query hits `kernel.ax` and NEVER returns `.env` or `id_rsa`
        let hits = fab.query("avx512 kernel", 5, true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "kernel.ax");
        assert!(fab.query("openai_api_key secret", 5, false).is_empty());

        // Time-travel diff_gens between gen 1 and gen 2
        fs::write(tmp.join("new_mod.ax"), "fn world_fork_fast() { reflink }").unwrap();
        fab.index_directory(&tmp, 2, "w2", "merkle2", TaintClass::UntrustedExternal, 200)
            .unwrap();
        assert_eq!(fab.diff_gens(1, 2), vec!["new_mod.ax".to_string()]);
        // Taint barrier: clean_only=true excludes UntrustedExternal `new_mod.ax`
        assert!(fab.query("reflink", 5, true).is_empty());
        assert_eq!(fab.query("reflink", 5, false).len(), 1);

        // BM25 ranking test: exact rare term ranks highest and completes in < 30ms
        fs::write(tmp.join("notes.md"), "generic kernel notes with common words").unwrap();
        fs::write(tmp.join("chart.md"), "webrtc latency chart 0.003ms vaapi benchmark").unwrap();
        fab.index_directory(&tmp, 3, "w3", "merkle3", TaintClass::Clean, 300)
            .unwrap();
        let t0 = std::time::Instant::now();
        let bm_hits = fab.search_bm25("webrtc vaapi latency", 5, true);
        assert!(t0.elapsed().as_millis() < 30);
        assert_eq!(bm_hits[0].path, "chart.md");
        assert!(fab.search_bm25("openai_api_key", 5, false).is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }
}
