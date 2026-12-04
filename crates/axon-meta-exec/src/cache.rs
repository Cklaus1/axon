use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{MetaError, MetaResult};
use crate::ir::SemanticModule;
use crate::phases::Phase;
use crate::sandbox::sha256_hex;

pub const RECEIPT_VERSION: u32 = 1;

/// Cryptographic attestation proving deterministic execution, resource usage,
/// exact file I/O hashes, and IR delta hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReceipt {
    pub receipt_version: u32,
    pub input_digest: String,
    pub program_digest: String,
    pub policy_digest: String,
    pub phase: Phase,
    pub deterministic: bool,
    pub fuel_used: u64,
    pub memory_peak_bytes: u64,
    pub virtual_time_ms: u64,
    pub files_read: BTreeMap<String, String>,
    pub files_written: BTreeMap<String, String>,
    pub input_ir_hash: String,
    pub output_ir_hash: String,
    pub ir_delta_hash: String,
    pub receipt_sha256: String,
}

impl ExecutionReceipt {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        input_digest: String,
        program_digest: String,
        policy_digest: String,
        phase: Phase,
        deterministic: bool,
        fuel_used: u64,
        memory_peak_bytes: u64,
        virtual_time_ms: u64,
        files_read: BTreeMap<String, String>,
        files_written: BTreeMap<String, String>,
        input_ir_hash: String,
        output_ir_hash: String,
    ) -> MetaResult<Self> {
        let ir_delta_hash = compute_ir_delta_hash(&input_ir_hash, &output_ir_hash);
        let mut receipt = Self {
            receipt_version: RECEIPT_VERSION,
            input_digest,
            program_digest,
            policy_digest,
            phase,
            deterministic,
            fuel_used,
            memory_peak_bytes,
            virtual_time_ms,
            files_read,
            files_written,
            input_ir_hash,
            output_ir_hash,
            ir_delta_hash,
            receipt_sha256: String::new(),
        };
        receipt.receipt_sha256 = receipt.compute_receipt_sha256()?;
        Ok(receipt)
    }

    /// Recompute and verify the cryptographic self-attestation digest.
    pub fn verify(&self) -> MetaResult<bool> {
        let expected = self.compute_receipt_sha256()?;
        Ok(expected == self.receipt_sha256)
    }

    fn compute_receipt_sha256(&self) -> MetaResult<String> {
        #[derive(Serialize)]
        struct ReceiptForHash<'a> {
            receipt_version: u32,
            input_digest: &'a str,
            program_digest: &'a str,
            policy_digest: &'a str,
            phase: Phase,
            deterministic: bool,
            fuel_used: u64,
            memory_peak_bytes: u64,
            virtual_time_ms: u64,
            files_read: &'a BTreeMap<String, String>,
            files_written: &'a BTreeMap<String, String>,
            input_ir_hash: &'a str,
            output_ir_hash: &'a str,
            ir_delta_hash: &'a str,
            receipt_sha256: &'static str,
        }

        struct Sha256Writer(Sha256);
        impl std::io::Write for Sha256Writer {
            #[inline]
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.update(buf);
                Ok(buf.len())
            }
            #[inline]
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let view = ReceiptForHash {
            receipt_version: self.receipt_version,
            input_digest: &self.input_digest,
            program_digest: &self.program_digest,
            policy_digest: &self.policy_digest,
            phase: self.phase,
            deterministic: self.deterministic,
            fuel_used: self.fuel_used,
            memory_peak_bytes: self.memory_peak_bytes,
            virtual_time_ms: self.virtual_time_ms,
            files_read: &self.files_read,
            files_written: &self.files_written,
            input_ir_hash: &self.input_ir_hash,
            output_ir_hash: &self.output_ir_hash,
            ir_delta_hash: &self.ir_delta_hash,
            receipt_sha256: "",
        };
        let mut writer = Sha256Writer(Sha256::new());
        serde_json::to_writer(&mut writer, &view)
            .map_err(|e| MetaError::Io(format!("failed to serialize receipt: {e}")))?;
        Ok(hex::encode(writer.0.finalize()))
    }
}

pub fn compute_ir_delta_hash(input_ir_hash: &str, output_ir_hash: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input_ir_hash.as_bytes());
    hasher.update(b"->");
    hasher.update(output_ir_hash.as_bytes());
    hex::encode(hasher.finalize())
}

/// Exact SHA-256 input digest:
/// `SHA256(program || phase || policy || sorted_read_file_hashes || input_ir_hash)`
pub fn compute_input_digest(
    program_digest: &str,
    phase: Phase,
    policy_digest: &str,
    sorted_read_file_hashes: &BTreeMap<String, String>,
    input_ir_hash: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(program_digest.as_bytes());
    hasher.update(b"\0");
    hasher.update(phase.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(policy_digest.as_bytes());
    hasher.update(b"\0");
    for (path, file_hash) in sorted_read_file_hashes {
        hasher.update(path.as_bytes());
        hasher.update(b"=");
        hasher.update(file_hash.as_bytes());
        hasher.update(b"\n");
    }
    hasher.update(b"\0");
    hasher.update(input_ir_hash.as_bytes());
    hex::encode(hasher.finalize())
}

/// Base key without read file hashes, used to locate observed dependency sets
/// before computing the exact content-addressed `input_digest`.
pub fn compute_base_key(
    program_digest: &str,
    phase: Phase,
    policy_digest: &str,
    input_ir_hash: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(program_digest.as_bytes());
    hasher.update(b"\0");
    hasher.update(phase.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(policy_digest.as_bytes());
    hasher.update(b"\0");
    hasher.update(input_ir_hash.as_bytes());
    hex::encode(hasher.finalize())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedEntry {
    pub output_module: SemanticModule,
    pub return_value: Value,
    pub staged_writes: BTreeMap<String, Vec<u8>>,
    pub receipt: ExecutionReceipt,
}

/// Content-addressed reproducible cache supporting sub-millisecond in-memory hits
/// and optional persistent on-disk storage.
#[derive(Debug, Default)]
pub struct ContentAddressedCache {
    /// `base_key` -> observed sets of sorted read-file relative paths.
    dep_index: HashMap<String, Vec<Vec<String>>>,
    /// Exact `input_digest` -> cached result + cryptographic receipt.
    entries: HashMap<String, CachedEntry>,
    /// Already-validated policy digests to avoid recompiling GlobSets on cache hits.
    validated_policies: HashSet<String>,
    /// Optional on-disk cache root directory.
    disk_dir: Option<PathBuf>,
}

impl ContentAddressedCache {
    pub fn in_memory() -> Self {
        Self::default()
    }

    pub fn with_disk_dir(dir: impl Into<PathBuf>) -> Self {
        Self {
            dep_index: HashMap::new(),
            entries: HashMap::new(),
            validated_policies: HashSet::new(),
            disk_dir: Some(dir.into()),
        }
    }

    pub fn is_policy_validated(&self, policy_digest: &str) -> bool {
        self.validated_policies.contains(policy_digest)
    }

    pub fn mark_policy_validated(&mut self, policy_digest: String) {
        self.validated_policies.insert(policy_digest);
    }

    /// Look up a cache entry by hashing currently observed dependency files on disk
    /// and checking the exact content-addressed `input_digest`.
    pub fn lookup(
        &mut self,
        workspace_root: &Path,
        program_digest: &str,
        phase: Phase,
        policy_digest: &str,
        input_ir_hash: &str,
    ) -> MetaResult<Option<CachedEntry>> {
        let base_key = compute_base_key(program_digest, phase, policy_digest, input_ir_hash);

        // Load dep sets from memory or disk
        let dep_sets = if let Some(sets) = self.dep_index.get(&base_key) {
            sets.clone()
        } else if let Some(sets) = self.load_dep_sets_from_disk(&base_key)? {
            self.dep_index.insert(base_key.clone(), sets.clone());
            sets
        } else {
            return Ok(None);
        };

        for dep_paths in &dep_sets {
            let mut current_read_hashes = BTreeMap::new();
            let mut all_present = true;
            for rel_path in dep_paths {
                let full = workspace_root.join(rel_path);
                if !full.exists() {
                    all_present = false;
                    break;
                }
                let bytes = fs::read(&full)?;
                current_read_hashes.insert(rel_path.clone(), sha256_hex(&bytes));
            }
            if !all_present {
                continue;
            }
            let digest = compute_input_digest(
                program_digest,
                phase,
                policy_digest,
                &current_read_hashes,
                input_ir_hash,
            );
            if let Some(entry) = self.entries.get(&digest) {
                return Ok(Some(entry.clone()));
            }
            if let Some(entry) = self.load_entry_from_disk(&digest)? {
                if entry.receipt.verify()? {
                    self.entries.insert(digest, entry.clone());
                    return Ok(Some(entry));
                }
            }
        }

        Ok(None)
    }

    pub fn insert(
        &mut self,
        program_digest: &str,
        phase: Phase,
        policy_digest: &str,
        input_ir_hash: &str,
        entry: CachedEntry,
    ) -> MetaResult<()> {
        let base_key = compute_base_key(program_digest, phase, policy_digest, input_ir_hash);
        let dep_paths: Vec<String> = entry.receipt.files_read.keys().cloned().collect();
        let dep_list = self.dep_index.entry(base_key.clone()).or_default();
        if !dep_list.contains(&dep_paths) {
            dep_list.push(dep_paths);
        }
        let digest = entry.receipt.input_digest.clone();
        self.entries.insert(digest.clone(), entry.clone());

        if let Some(dir) = &self.disk_dir {
            let deps_dir = dir.join("deps");
            let entries_dir = dir.join("entries");
            fs::create_dir_all(&deps_dir)?;
            fs::create_dir_all(&entries_dir)?;

            let dep_file = deps_dir.join(format!("{base_key}.json"));
            let dep_json = serde_json::to_vec(self.dep_index.get(&base_key).unwrap())
                .map_err(|e| MetaError::Io(format!("cache dep serialize error: {e}")))?;
            fs::write(dep_file, dep_json)?;

            let entry_file = entries_dir.join(format!("{digest}.json"));
            let entry_json = serde_json::to_vec(&entry)
                .map_err(|e| MetaError::Io(format!("cache entry serialize error: {e}")))?;
            fs::write(entry_file, entry_json)?;
        }

        Ok(())
    }

    fn load_dep_sets_from_disk(&self, base_key: &str) -> MetaResult<Option<Vec<Vec<String>>>> {
        let Some(dir) = &self.disk_dir else {
            return Ok(None);
        };
        let path = dir.join("deps").join(format!("{base_key}.json"));
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        let sets = serde_json::from_slice(&bytes)
            .map_err(|e| MetaError::Io(format!("cache dep deserialize error: {e}")))?;
        Ok(Some(sets))
    }

    fn load_entry_from_disk(&self, digest: &str) -> MetaResult<Option<CachedEntry>> {
        let Some(dir) = &self.disk_dir else {
            return Ok(None);
        };
        let path = dir.join("entries").join(format!("{digest}.json"));
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        let entry = serde_json::from_slice(&bytes)
            .map_err(|e| MetaError::Io(format!("cache entry deserialize error: {e}")))?;
        Ok(Some(entry))
    }
}
