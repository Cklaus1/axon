use crate::ticket::{sha256_hex, SourceLang};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const LOCKFILE_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_SUPEROPT_DAPO_OUT: &str =
    "/var/lib/axon-forge/looped_coder_data/superopt_wins_dapo.jsonl";
pub const SUPEROPT_DAPO_SCHEMA: &str = "axon.superopt.dapo_pair/1";

#[derive(Debug, Error)]
pub enum LockfileError {
    #[error("I/O error accessing lockfile: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("HARD GATE VIOLATION: refusing to record candidate with wrong_acc={0} (must be 0)")]
    NonZeroWrongAcc(u64),
    #[error("candidate digest mismatch: declared {declared}, computed {computed}")]
    DigestMismatch { declared: String, computed: String },
}

/// Content-addressed record of a verified superoptimized kernel rewrite.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LockEntry {
    pub input_sha256: String,
    pub fn_name: String,
    pub c_signature: String,
    pub source_lang: SourceLang,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_source: Option<String>,
    pub candidate_sha256: String,
    pub candidate_source: String,
    pub speedup_ratio: f64,
    pub baseline_median_ns: f64,
    pub candidate_median_ns: f64,
    pub fuzz_cases_passed: usize,
    pub wrong_acc: u64,
    pub timestamp: String,
    pub strategy: String,
}

impl LockEntry {
    /// Validate invariants (`wrong_acc == 0` and candidate SHA-256 integrity).
    pub fn validate(&self) -> Result<(), LockfileError> {
        if self.wrong_acc != 0 {
            return Err(LockfileError::NonZeroWrongAcc(self.wrong_acc));
        }
        let computed = sha256_hex(self.candidate_source.as_bytes());
        if computed != self.candidate_sha256 {
            return Err(LockfileError::DigestMismatch {
                declared: self.candidate_sha256.clone(),
                computed,
            });
        }
        Ok(())
    }
}

/// Deterministic content-addressed `superopt.lock.json` store.
///
/// Keyed by `input_sha256` using a `BTreeMap` so serialized JSON output is byte-for-byte
/// deterministic across builds and enables zero-LLM replay of verified winning rewrites.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SuperoptLockfile {
    pub schema_version: u32,
    pub entries: BTreeMap<String, LockEntry>,
}

impl Default for SuperoptLockfile {
    fn default() -> Self {
        Self::new()
    }
}

impl SuperoptLockfile {
    pub fn new() -> Self {
        Self {
            schema_version: LOCKFILE_SCHEMA_VERSION,
            entries: BTreeMap::new(),
        }
    }

    /// Load an existing `superopt.lock.json`, or create an empty lockfile if the file does not exist.
    pub fn load_or_default(path: impl AsRef<Path>) -> Result<Self, LockfileError> {
        let p = path.as_ref();
        if !p.exists() {
            return Ok(Self::new());
        }
        Self::load(p)
    }

    /// Load and validate all entries in a `superopt.lock.json` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, LockfileError> {
        let raw = fs::read_to_string(path)?;
        let lockfile: Self = serde_json::from_str(&raw)?;
        for entry in lockfile.entries.values() {
            entry.validate()?;
        }
        Ok(lockfile)
    }

    /// Atomically persist the lockfile to disk in deterministic pretty JSON format.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), LockfileError> {
        for entry in self.entries.values() {
            entry.validate()?;
        }
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let serialized = serde_json::to_string_pretty(self)?;
        let tmp_path = p.with_extension("json.tmp");
        fs::write(&tmp_path, format!("{serialized}\n"))?;
        fs::rename(&tmp_path, p)?;
        Ok(())
    }

    /// Look up a verified lock entry by `input_sha256`.
    pub fn lookup(&self, input_sha256: &str) -> Option<&LockEntry> {
        let key = input_sha256.trim().to_lowercase();
        let entry = self.entries.get(&key)?;
        if entry.validate().is_ok() {
            Some(entry)
        } else {
            None
        }
    }

    /// Insert or update a lock entry only if `wrong_acc == 0` and digest matches.
    /// Keeps the faster rewrite if an entry already exists for the same `input_sha256`.
    pub fn upsert_verified(&mut self, mut entry: LockEntry) -> Result<bool, LockfileError> {
        entry.input_sha256 = entry.input_sha256.trim().to_lowercase();
        entry.validate()?;
        if let Some(existing) = self.entries.get(&entry.input_sha256) {
            if existing.speedup_ratio >= entry.speedup_ratio {
                return Ok(false);
            }
        }
        self.entries.insert(entry.input_sha256.clone(), entry);
        Ok(true)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Export verified (`wrong_acc == 0`, `speedup_ratio >= min_speedup`) lockfile wins
    /// as Qwen3.8 v5 DAPO preference pairs (`baseline_code -> optimized_code`) in JSONL format.
    pub fn export_dapo_pairs_jsonl(
        &self,
        out_path: impl AsRef<Path>,
        min_speedup: f64,
    ) -> Result<usize, LockfileError> {
        let p = out_path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut lines = String::new();
        let mut exported = 0usize;

        for entry in self.entries.values() {
            if entry.wrong_acc != 0 || entry.speedup_ratio < min_speedup {
                continue;
            }
            if entry.validate().is_err() {
                continue;
            }

            let ext = entry.source_lang.file_extension();
            let lang_label = match entry.source_lang {
                SourceLang::C => "C",
                SourceLang::LlvmIr => "LLVM IR",
                SourceLang::Rust => "Rust",
            };
            let baseline_code = entry
                .baseline_source
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    format!(
                        "/* baseline kernel input_sha256={} */\n{};",
                        entry.input_sha256, entry.c_signature
                    )
                });
            let optimized_code = entry.candidate_source.trim().to_string();
            if baseline_code == optimized_code || optimized_code.is_empty() {
                continue;
            }

            let prompt = format!(
                "Superoptimize the following {lang_label} function `{}` (`{}`) for maximum speed over clang -O3 with zero-tolerance equivalence (WrongAcc == 0):\n\n```{ext}\n{baseline_code}\n```",
                entry.fn_name, entry.c_signature
            );
            let pair = SuperoptDapoPair {
                schema: SUPEROPT_DAPO_SCHEMA.to_string(),
                source: "superopt_wins".to_string(),
                bucket: "superopt_verified_speedup".to_string(),
                fn_name: entry.fn_name.clone(),
                c_signature: entry.c_signature.clone(),
                source_lang: entry.source_lang,
                strategy: entry.strategy.clone(),
                input_sha256: entry.input_sha256.clone(),
                candidate_sha256: entry.candidate_sha256.clone(),
                speedup_ratio: entry.speedup_ratio,
                baseline_median_ns: entry.baseline_median_ns,
                candidate_median_ns: entry.candidate_median_ns,
                fuzz_cases_passed: entry.fuzz_cases_passed,
                wrong_acc: 0,
                wrong_accepted: false,
                verified: true,
                timestamp: entry.timestamp.clone(),
                prompt,
                rejected: format!("```{ext}\n{baseline_code}\n```"),
                chosen: format!("```{ext}\n{optimized_code}\n```"),
                baseline_code,
                optimized_code,
            };
            lines.push_str(&serde_json::to_string(&pair)?);
            lines.push('\n');
            exported += 1;
        }

        let tmp_path = p.with_extension("jsonl.tmp");
        fs::write(&tmp_path, lines)?;
        fs::rename(&tmp_path, p)?;
        Ok(exported)
    }
}

/// Verified superopt win formatted as a Qwen3.8 v5 DAPO `(baseline -> optimized)` training pair.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SuperoptDapoPair {
    pub schema: String,
    pub source: String,
    pub bucket: String,
    pub fn_name: String,
    pub c_signature: String,
    pub source_lang: SourceLang,
    pub strategy: String,
    pub input_sha256: String,
    pub candidate_sha256: String,
    pub speedup_ratio: f64,
    pub baseline_median_ns: f64,
    pub candidate_median_ns: f64,
    pub fuzz_cases_passed: usize,
    pub wrong_acc: u64,
    pub wrong_accepted: bool,
    pub verified: bool,
    pub timestamp: String,
    pub prompt: String,
    pub baseline_code: String,
    pub optimized_code: String,
    pub rejected: String,
    pub chosen: String,
}

/// Format current UTC wall-clock time as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) without external crates.
pub fn utc_timestamp_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_secs_iso8601(secs)
}

fn format_unix_secs_iso8601(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonzero_wrong_acc() {
        let mut lf = SuperoptLockfile::new();
        let src = "int64_t f(int64_t x) { return x; }";
        let entry = LockEntry {
            input_sha256: "abc".into(),
            fn_name: "f".into(),
            c_signature: "int64_t f(int64_t x)".into(),
            source_lang: SourceLang::C,
            baseline_source: None,
            candidate_sha256: sha256_hex(src.as_bytes()),
            candidate_source: src.into(),
            speedup_ratio: 2.0,
            baseline_median_ns: 100.0,
            candidate_median_ns: 50.0,
            fuzz_cases_passed: 1000,
            wrong_acc: 1,
            timestamp: utc_timestamp_iso8601(),
            strategy: "test".into(),
        };
        assert!(matches!(
            lf.upsert_verified(entry),
            Err(LockfileError::NonZeroWrongAcc(1))
        ));
    }
}
