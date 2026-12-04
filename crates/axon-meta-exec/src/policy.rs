use std::path::Path;

use globset::{Glob, GlobSet, GlobSetBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MetaError, MetaResult};

pub const DEFAULT_MAX_CPU_MS: u64 = 5_000;
pub const DEFAULT_MAX_MEMORY_MB: u64 = 512;
pub const DEFAULT_MAX_META_ROUNDS: u32 = 3;
pub const DEFAULT_PRNG_SEED: u64 = 0x4158_4F4E_4D45_5441; // "AXONMETA"

fn default_true() -> bool {
    true
}

fn default_max_cpu_ms() -> u64 {
    DEFAULT_MAX_CPU_MS
}

fn default_max_memory_mb() -> u64 {
    DEFAULT_MAX_MEMORY_MB
}

fn default_max_meta_rounds() -> u32 {
    DEFAULT_MAX_META_ROUNDS
}

fn default_prng_seed() -> u64 {
    DEFAULT_PRNG_SEED
}

/// Explicit, deny-by-default capability manifest for compile-time meta-execution.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    #[serde(default)]
    pub filesystem_read: Vec<String>,
    #[serde(default)]
    pub filesystem_write: Vec<String>,
    #[serde(default)]
    pub network: bool,
    #[serde(default)]
    pub process_spawn: bool,
    #[serde(default)]
    pub environment_read: bool,
    #[serde(default)]
    pub secrets: bool,
}

/// Top-level execution policy loaded from TOML or JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetaExecutionPolicy {
    #[serde(default)]
    pub capabilities: Capabilities,
    #[serde(default = "default_true")]
    pub deterministic: bool,
    #[serde(default = "default_max_cpu_ms")]
    pub max_cpu_ms: u64,
    #[serde(default = "default_max_memory_mb")]
    pub max_memory_mb: u64,
    #[serde(default = "default_max_meta_rounds")]
    pub max_meta_rounds: u32,
    #[serde(default = "default_prng_seed")]
    pub prng_seed: u64,
}

impl Default for MetaExecutionPolicy {
    fn default() -> Self {
        Self {
            capabilities: Capabilities::default(),
            deterministic: true,
            max_cpu_ms: DEFAULT_MAX_CPU_MS,
            max_memory_mb: DEFAULT_MAX_MEMORY_MB,
            max_meta_rounds: DEFAULT_MAX_META_ROUNDS,
            prng_seed: DEFAULT_PRNG_SEED,
        }
    }
}

/// Normalize a user glob pattern relative to workspace root.
/// Strips leading `./` so both `./src/**` and `src/**` normalize to `src/**`.
pub fn normalize_glob_pattern(pattern: &str) -> MetaResult<String> {
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        return Err(MetaError::PolicyInvalid(
            "glob pattern cannot be empty".to_string(),
        ));
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Err(MetaError::PolicyInvalid(format!(
            "absolute glob pattern not allowed in capability manifest: '{trimmed}'"
        )));
    }
    let normalized = trimmed.replace('\\', "/");
    let stripped = normalized.strip_prefix("./").unwrap_or(&normalized);
    if stripped.split('/').any(|seg| seg == "..") {
        return Err(MetaError::PolicyInvalid(format!(
            "parent traversal '..' not allowed in capability glob: '{trimmed}'"
        )));
    }
    if stripped.is_empty() {
        return Err(MetaError::PolicyInvalid(format!(
            "glob pattern resolves to empty path: '{trimmed}'"
        )));
    }
    Ok(stripped.to_string())
}

pub fn compile_glob_set(patterns: &[String]) -> MetaResult<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        let norm = normalize_glob_pattern(pat)?;
        let glob = Glob::new(&norm).map_err(|e| {
            MetaError::PolicyInvalid(format!("invalid glob pattern '{pat}': {e}"))
        })?;
        builder.add(glob);
    }
    builder
        .build()
        .map_err(|e| MetaError::PolicyInvalid(format!("failed to compile glob set: {e}")))
}

impl MetaExecutionPolicy {
    pub fn from_toml(toml_str: &str) -> MetaResult<Self> {
        let policy: Self = toml::from_str(toml_str)
            .map_err(|e| MetaError::PolicyInvalid(format!("TOML parse error: {e}")))?;
        policy.validate()?;
        Ok(policy)
    }

    pub fn from_json(json_str: &str) -> MetaResult<Self> {
        let policy: Self = serde_json::from_str(json_str)
            .map_err(|e| MetaError::PolicyInvalid(format!("JSON parse error: {e}")))?;
        policy.validate()?;
        Ok(policy)
    }

    pub fn from_file(path: &Path) -> MetaResult<Self> {
        let content = std::fs::read_to_string(path)?;
        match path.extension().and_then(|s| s.to_str()) {
            Some("json") => Self::from_json(&content),
            Some("toml") => Self::from_toml(&content),
            _ => Self::from_toml(&content).or_else(|_| Self::from_json(&content)),
        }
    }

    pub fn to_toml(&self) -> MetaResult<String> {
        toml::to_string_pretty(self)
            .map_err(|e| MetaError::PolicyInvalid(format!("TOML serialize error: {e}")))
    }

    pub fn validate(&self) -> MetaResult<()> {
        if self.max_cpu_ms == 0 {
            return Err(MetaError::PolicyInvalid(
                "max_cpu_ms must be greater than 0".to_string(),
            ));
        }
        if self.max_memory_mb == 0 {
            return Err(MetaError::PolicyInvalid(
                "max_memory_mb must be greater than 0".to_string(),
            ));
        }
        if self.max_meta_rounds == 0 {
            return Err(MetaError::PolicyInvalid(
                "max_meta_rounds must be greater than 0".to_string(),
            ));
        }
        compile_glob_set(&self.capabilities.filesystem_read)?;
        compile_glob_set(&self.capabilities.filesystem_write)?;
        Ok(())
    }

    /// Canonical serialized representation with sorted glob lists for stable SHA-256 hashing.
    pub fn canonical_json(&self) -> MetaResult<String> {
        let mut normalized = self.clone();
        normalized.capabilities.filesystem_read = normalized
            .capabilities
            .filesystem_read
            .iter()
            .map(|p| normalize_glob_pattern(p))
            .collect::<MetaResult<Vec<_>>>()?;
        normalized.capabilities.filesystem_read.sort();
        normalized.capabilities.filesystem_read.dedup();

        normalized.capabilities.filesystem_write = normalized
            .capabilities
            .filesystem_write
            .iter()
            .map(|p| normalize_glob_pattern(p))
            .collect::<MetaResult<Vec<_>>>()?;
        normalized.capabilities.filesystem_write.sort();
        normalized.capabilities.filesystem_write.dedup();

        serde_json::to_string(&normalized)
            .map_err(|e| MetaError::PolicyInvalid(format!("canonical JSON error: {e}")))
    }

    pub fn digest_sha256(&self) -> MetaResult<String> {
        let canonical = self.canonical_json()?;
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        Ok(hex::encode(hasher.finalize()))
    }
}
