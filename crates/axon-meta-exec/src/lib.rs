pub mod cache;
pub mod error;
pub mod host;
pub mod ir;
pub mod phases;
pub mod policy;
pub mod sandbox;
pub mod vm;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cache::{
    compute_input_digest, CachedEntry, ContentAddressedCache, ExecutionReceipt,
};
use crate::error::{MetaError, MetaResult};
use crate::host::MetaHost;
use crate::ir::SemanticModule;
use crate::phases::Phase;
use crate::policy::MetaExecutionPolicy;
use crate::sandbox::{sha256_hex, FsAccessMode, Sandbox};
use crate::vm::{MetaProgram, MetaVm};

/// Execution state for one or more monotonic compile-time phases.
pub struct MetaContext {
    pub workspace_root: PathBuf,
    pub module: SemanticModule,
    pub last_phase: Option<Phase>,
    pub rounds_in_phase: BTreeMap<Phase, u32>,
    pub cache: ContentAddressedCache,
}

impl MetaContext {
    pub fn new(workspace_root: impl AsRef<Path>, module: SemanticModule) -> MetaResult<Self> {
        let canonical = fs::canonicalize(workspace_root.as_ref()).map_err(|e| {
            MetaError::Io(format!(
                "failed to canonicalize workspace '{}': {e}",
                workspace_root.as_ref().display()
            ))
        })?;
        Ok(Self {
            workspace_root: canonical,
            module,
            last_phase: None,
            rounds_in_phase: BTreeMap::new(),
            cache: ContentAddressedCache::in_memory(),
        })
    }

    pub fn with_disk_cache(
        workspace_root: impl AsRef<Path>,
        module: SemanticModule,
        cache_dir: impl Into<PathBuf>,
    ) -> MetaResult<Self> {
        let mut ctx = Self::new(workspace_root, module)?;
        ctx.cache = ContentAddressedCache::with_disk_dir(cache_dir);
        Ok(ctx)
    }

    /// Reset module and phase progression while retaining the content-addressed cache
    /// (useful for deterministic replay benchmarks and incremental rebuilds).
    pub fn reset_for_replay(&mut self, module: SemanticModule) {
        self.module = module;
        self.last_phase = None;
        self.rounds_in_phase.clear();
    }
}

/// Result returned by `forge_meta_execute`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionOutcome {
    pub return_value: Value,
    pub receipt: ExecutionReceipt,
    pub cache_hit: bool,
    pub elapsed_us: u64,
}

/// First-class entry point: `forge.meta.execute(program, phase, capabilities)`.
///
/// Enforces phase monotonicity, round limits, capability sandboxing, CPU/memory budgets,
/// transactional filesystem & IR commits, and content-addressed reproducible caching.
pub fn forge_meta_execute(
    program: &MetaProgram,
    phase: Phase,
    policy: &MetaExecutionPolicy,
    ctx: &mut MetaContext,
) -> MetaResult<ExecutionOutcome> {
    let start = Instant::now();
    let policy_digest = policy.digest_sha256()?;
    if !ctx.cache.is_policy_validated(&policy_digest) {
        policy.validate()?;
        ctx.cache.mark_policy_validated(policy_digest.clone());
    }

    // Enforce monotonic phase progression & bounded fixpoint round cap.
    Phase::check_transition(ctx.last_phase, phase)?;
    let round = ctx.rounds_in_phase.get(&phase).copied().unwrap_or(0);
    if round >= policy.max_meta_rounds {
        return Err(MetaError::BudgetRounds(format!(
            "phase '{}' exceeded max_meta_rounds ({})",
            phase.as_str(),
            policy.max_meta_rounds
        )));
    }

    let program_digest = program.digest_sha256()?;
    let input_ir_hash = ctx.module.content_hash()?;

    // Deterministic content-addressed cache lookup
    if policy.deterministic {
        if let Some(cached) = ctx.cache.lookup(
            &ctx.workspace_root,
            &program_digest,
            phase,
            &policy_digest,
            &input_ir_hash,
        )? {
            replay_staged_writes_if_needed(&ctx.workspace_root, policy, &cached.staged_writes)?;
            ctx.module = cached.output_module;
            ctx.last_phase = Some(phase);
            *ctx.rounds_in_phase.entry(phase).or_insert(0) += 1;
            return Ok(ExecutionOutcome {
                return_value: cached.return_value,
                receipt: cached.receipt,
                cache_hit: true,
                elapsed_us: start.elapsed().as_micros() as u64,
            });
        }
    }

    let ast = program.compile()?;

    // Transactional working copy of the module so errors leave ctx.module untouched
    let mut working_module = ctx.module.clone();
    let mut sandbox = Sandbox::new(&ctx.workspace_root, policy.clone())?;

    let exec_result = {
        let mut host = MetaHost::new(phase, &mut working_module, &mut sandbox);
        let mut vm = MetaVm::new();
        vm.execute(&ast, &mut host)
    };

    let return_value = match exec_result {
        Ok(val) => val,
        Err(err) => {
            sandbox.rollback();
            return Err(err);
        }
    };

    // Commit staged writes atomically ONLY after clean execution!
    let staged_snapshot = sandbox.staged_writes().clone();
    let files_written = match sandbox.commit() {
        Ok(written) => written,
        Err(err) => {
            sandbox.rollback();
            return Err(err);
        }
    };

    let output_ir_hash = working_module.content_hash()?;
    let files_read = sandbox.files_read().clone();
    let input_digest = compute_input_digest(
        &program_digest,
        phase,
        &policy_digest,
        &files_read,
        &input_ir_hash,
    );

    let receipt = ExecutionReceipt::build(
        input_digest,
        program_digest.clone(),
        policy_digest.clone(),
        phase,
        policy.deterministic,
        sandbox.fuel_used(),
        sandbox.memory_peak_bytes(),
        sandbox.virtual_time_ms(),
        files_read,
        files_written,
        input_ir_hash.clone(),
        output_ir_hash,
    )?;

    ctx.module = working_module.clone();
    ctx.last_phase = Some(phase);
    *ctx.rounds_in_phase.entry(phase).or_insert(0) += 1;

    if policy.deterministic {
        ctx.cache.insert(
            &program_digest,
            phase,
            &policy_digest,
            &input_ir_hash,
            CachedEntry {
                output_module: working_module,
                return_value: return_value.clone(),
                staged_writes: staged_snapshot,
                receipt: receipt.clone(),
            },
        )?;
    }

    Ok(ExecutionOutcome {
        return_value,
        receipt,
        cache_hit: false,
        elapsed_us: start.elapsed().as_micros() as u64,
    })
}

/// Rust-native host execution entry point (`forge.meta.execute` with a Rust closure).
/// Provides the exact same phase monotonicity, capability sandbox, transactional commit/rollback,
/// and cryptographic `ExecutionReceipt` guarantees as VM-executed programs.
pub fn forge_meta_execute_native<F>(
    program_id: &str,
    phase: Phase,
    policy: &MetaExecutionPolicy,
    ctx: &mut MetaContext,
    f: F,
) -> MetaResult<ExecutionOutcome>
where
    F: FnOnce(&mut MetaHost<'_>) -> MetaResult<Value>,
{
    let start = Instant::now();
    policy.validate()?;

    Phase::check_transition(ctx.last_phase, phase)?;
    let round = ctx.rounds_in_phase.get(&phase).copied().unwrap_or(0);
    if round >= policy.max_meta_rounds {
        return Err(MetaError::BudgetRounds(format!(
            "phase '{}' exceeded max_meta_rounds ({})",
            phase.as_str(),
            policy.max_meta_rounds
        )));
    }

    let program_digest = sha256_hex(format!("native:{program_id}").as_bytes());
    let policy_digest = policy.digest_sha256()?;
    let input_ir_hash = ctx.module.content_hash()?;

    let mut working_module = ctx.module.clone();
    let mut sandbox = Sandbox::new(&ctx.workspace_root, policy.clone())?;

    let exec_result = {
        let mut host = MetaHost::new(phase, &mut working_module, &mut sandbox);
        f(&mut host)
    };

    let return_value = match exec_result {
        Ok(val) => val,
        Err(err) => {
            sandbox.rollback();
            return Err(err);
        }
    };

    let files_written = match sandbox.commit() {
        Ok(written) => written,
        Err(err) => {
            sandbox.rollback();
            return Err(err);
        }
    };

    let output_ir_hash = working_module.content_hash()?;
    let files_read = sandbox.files_read().clone();
    let input_digest = compute_input_digest(
        &program_digest,
        phase,
        &policy_digest,
        &files_read,
        &input_ir_hash,
    );

    let receipt = ExecutionReceipt::build(
        input_digest,
        program_digest,
        policy_digest,
        phase,
        policy.deterministic,
        sandbox.fuel_used(),
        sandbox.memory_peak_bytes(),
        sandbox.virtual_time_ms(),
        files_read,
        files_written,
        input_ir_hash,
        output_ir_hash,
    )?;

    ctx.module = working_module;
    ctx.last_phase = Some(phase);
    *ctx.rounds_in_phase.entry(phase).or_insert(0) += 1;

    Ok(ExecutionOutcome {
        return_value,
        receipt,
        cache_hit: false,
        elapsed_us: start.elapsed().as_micros() as u64,
    })
}

fn replay_staged_writes_if_needed(
    workspace_root: &Path,
    policy: &MetaExecutionPolicy,
    staged_writes: &BTreeMap<String, Vec<u8>>,
) -> MetaResult<()> {
    if staged_writes.is_empty() {
        return Ok(());
    }
    // Fast path: if every cached output file already matches on disk, skip compiling GlobSets.
    let all_match = staged_writes.iter().all(|(rel_path, expected_bytes)| {
        let dest = workspace_root.join(rel_path);
        match fs::read(&dest) {
            Ok(existing) => existing == *expected_bytes,
            Err(_) => false,
        }
    });
    if all_match {
        return Ok(());
    }

    let mut sandbox = Sandbox::new(workspace_root, policy.clone())?;
    for (rel_path, expected_bytes) in staged_writes {
        let (_, dest) = sandbox.validate_fs_path(rel_path, FsAccessMode::Write)?;
        let already_matches = match fs::read(&dest) {
            Ok(existing) => existing == *expected_bytes,
            Err(_) => false,
        };
        if !already_matches {
            sandbox.stage_write(rel_path, expected_bytes.clone())?;
        }
    }
    if !sandbox.staged_writes().is_empty() {
        sandbox.commit()?;
    }
    Ok(())
}
