//! Unified Content-Addressed Polyglot Meta-Build Driver (`MetaBuildGraph`).
//!
//! Orchestrates mixed-language compilation units (`Python`, `TypeScript`, `C`, `Rust`,
//! `PolyIr`, `axon-meta-exec` `SemanticModule` JSON, and optional Tier-3C-4 `AxonDynVal`
//! runtime) as one deterministic DAG:
//!   - Topological dependency validation (fail-closed on cycles)
//!   - Content-addressed SHA-256 build cache (instant cache hit when inputs unchanged)
//!   - Single unified LLVM 21 `-O3 -flto=full` `.so` output + structured `MetaBuildReceipt`
//!
//! Keeps `rustc`/`clang`/`lld` strictly as hidden backend codegen workers under one
//! unified Axon build orchestrator.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use axon_meta_exec::ir::SemanticModule;
use axon_meta_exec::phases::Phase;
use axon_meta_exec::policy::MetaExecutionPolicy;
use axon_meta_exec::vm::MetaProgram;
use axon_meta_exec::{forge_meta_execute, MetaContext};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{PolyglotError, Result};
use crate::frontend_c::parse_c_signatures;
use crate::frontend_python::parse_python;
use crate::frontend_ts::parse_typescript;
use crate::ir::CapabilityTier;
use crate::llvm_emit::emit_llvm_ir;
use crate::lto::{default_llvm_profdata_path, LtoConfig, LtoPipeline, SourceUnit};
use crate::meta_bridge::lower_semantic_module_json;
use crate::tier3c4_dyn_runtime::emit_tier3c4_dyn_runtime_c;

#[derive(Debug, Clone)]
pub enum BuildUnitSpec {
    Python { source: String },
    TypeScript { source: String },
    C { source: String },
    Cpp { source: String },
    Go { source: String },
    GpuKernel { source: String },
    JvmClass { bytes: Vec<u8> },
    CilBytecode { bytes: Vec<u8> },
    Sql { source: String },
    Rust { source: String },
    SemanticModuleJson { json: String },
    IncludeTier3C4DynRuntime,
}

#[derive(Debug, Clone)]
pub struct MetaBuildNode {
    pub id: String,
    pub unit: BuildUnitSpec,
    pub deps: Vec<String>,
}

/// Declarative multi-language DAG specification compiled by `MetaBuildDriver`.
#[derive(Debug, Clone, Default)]
pub struct MetaBuildGraph {
    pub name: String,
    pub nodes: BTreeMap<String, MetaBuildNode>,
}

impl MetaBuildGraph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: BTreeMap::new(),
        }
    }

    pub fn add_node(&mut self, id: impl Into<String>, unit: BuildUnitSpec, deps: Vec<String>) {
        let id = id.into();
        self.nodes.insert(id.clone(), MetaBuildNode { id, unit, deps });
    }

    /// Deterministic lexicographical topological sort (fail-closed on cycle or missing dep).
    pub fn topo_sort(&self) -> Result<Vec<String>> {
        let mut in_deg: BTreeMap<String, usize> =
            self.nodes.keys().map(|k| (k.clone(), 0usize)).collect();
        let mut rev_adj: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for (id, node) in &self.nodes {
            for dep in &node.deps {
                if !self.nodes.contains_key(dep) {
                    return Err(PolyglotError::LinkError(format!(
                        "MetaBuildGraph node '{id}' depends on unknown node '{dep}'"
                    )));
                }
                *in_deg.get_mut(id).unwrap() += 1;
                rev_adj.entry(dep.clone()).or_default().push(id.clone());
            }
        }

        let mut ready: BTreeSet<String> = in_deg
            .iter()
            .filter_map(|(k, &d)| if d == 0 { Some(k.clone()) } else { None })
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());

        while let Some(cur) = ready.pop_first() {
            order.push(cur.clone());
            if let Some(children) = rev_adj.get(&cur) {
                for ch in children {
                    let deg = in_deg.get_mut(ch).unwrap();
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(ch.clone());
                    }
                }
            }
        }

        if order.len() != self.nodes.len() {
            return Err(PolyglotError::LinkError(
                "cycle detected in MetaBuildGraph".into(),
            ));
        }
        Ok(order)
    }

    /// Deterministic FNV-1a 128-bit hex content digest over topological unit sources & opt level.
    pub fn content_digest(&self, order: &[String], opt_level: u8) -> String {
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h1 = (h1 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
                h2 = (h2 ^ (b as u64).wrapping_mul(31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
        };
        feed(self.name.as_bytes());
        feed(&[opt_level]);
        for id in order {
            feed(id.as_bytes());
            match &self.nodes[id].unit {
                BuildUnitSpec::Python { source } => {
                    feed(b":py:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::TypeScript { source } => {
                    feed(b":ts:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::C { source } => {
                    feed(b":c:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::Cpp { source } => {
                    feed(b":cpp:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::Go { source } => {
                    feed(b":go:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::GpuKernel { source } => {
                    feed(b":gpu:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::JvmClass { bytes } => {
                    feed(b":jvm:");
                    feed(bytes);
                }
                BuildUnitSpec::CilBytecode { bytes } => {
                    feed(b":cil:");
                    feed(bytes);
                }
                BuildUnitSpec::Sql { source } => {
                    feed(b":sql:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::Rust { source } => {
                    feed(b":rs:");
                    feed(source.as_bytes());
                }
                BuildUnitSpec::SemanticModuleJson { json } => {
                    feed(b":meta:");
                    feed(json.as_bytes());
                }
                BuildUnitSpec::IncludeTier3C4DynRuntime => {
                    feed(b":t3c4_dyn_rt");
                }
            }
        }
        format!("{h1:016x}{h2:016x}")
    }
}

/// One compile-time `forge.meta.execute` step executed prior to native compilation.
#[derive(Debug, Clone)]
pub struct MetaExecStep {
    pub program_source: String,
    pub is_json_ast: bool,
    pub phase: String,
    pub policy: MetaExecutionPolicy,
    pub workspace_root: PathBuf,
}

/// Options for `#2` automatic `axon-superopt` lockfile replay & ticket emission inside `MetaBuildDriver`.
#[derive(Debug, Clone, Default)]
pub struct SuperoptBuildOptions {
    /// Path to `superopt.lock.json` (e.g. `/var/lib/axon-forge/telemetry/superopt.lock.json`).
    pub lockfile_path: Option<PathBuf>,
    /// Optional JSONL ticket queue where uncached C kernels are emitted for background superoptimization.
    pub emit_tickets_path: Option<PathBuf>,
    /// Minimum locked ABBA speedup required to auto-substitute a verified (`wrong_acc == 0`) winner.
    pub min_locked_speedup: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct SuperoptLockEntryWire {
    fn_name: String,
    #[serde(default)]
    #[allow(dead_code)]
    c_signature: String,
    #[serde(default)]
    source_lang: String,
    candidate_source: String,
    speedup_ratio: f64,
    wrong_acc: u64,
    #[serde(default)]
    strategy: String,
}

fn extract_single_rust_pub_fn(source: &str) -> Option<(String, String)> {
    let mut found: Option<(String, String)> = None;
    for line in source.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("pub fn ") {
            let name = rest.split('(').next()?.trim();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                continue;
            }
            if found.is_some() {
                return None; // multiple pub fns -> rely on exact input_sha256 only
            }
            let sig = t.trim_end_matches('{').trim().to_string();
            found = Some((name.to_string(), sig));
        }
    }
    found
}

fn poly_type_to_c_sig(ty: crate::ir::PolyType) -> &'static str {
    use crate::ir::PolyType;
    match ty {
        PolyType::I64 => "int64_t",
        PolyType::I32 => "int32_t",
        PolyType::U32 => "uint32_t",
        PolyType::F64 => "double",
        PolyType::F32 => "float",
        PolyType::Bool => "int",
        PolyType::Void => "void",
        PolyType::PtrI64 => "int64_t*",
        PolyType::PtrF64 => "double*",
        PolyType::PtrF32 => "float*",
        PolyType::PtrI32 => "int32_t*",
        PolyType::PtrU8 => "uint8_t*",
        _ => "void*",
    }
}

fn append_ticket_jsonl(
    tp: &Path,
    ticket: &serde_json::Value,
    src_sha: String,
    existing_ticket_shas: &mut BTreeSet<String>,
    emitted: &mut usize,
) {
    if let Some(p) = tp.parent() {
        let _ = fs::create_dir_all(p);
    }
    use std::io::Write;
    if let Ok(mut fh) = fs::OpenOptions::new().create(true).append(true).open(tp) {
        if writeln!(fh, "{ticket}").is_ok() {
            existing_ticket_shas.insert(src_sha);
            *emitted += 1;
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SuperoptLockfileWire {
    #[serde(default)]
    entries: BTreeMap<String, SuperoptLockEntryWire>,
}

fn sha256_hex_str(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let dig = h.finalize();
    let mut out = String::with_capacity(64);
    for b in dig {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaBuildReceipt {
    pub graph_name: String,
    pub content_digest: String,
    pub cache_hit: bool,
    pub emit_executable: bool,
    pub topo_order: Vec<String>,
    pub highest_tier: CapabilityTier,
    pub so_path: PathBuf,
    pub exported_symbols_count: usize,
    #[serde(default)]
    pub unit_cache_hits: usize,
    #[serde(default)]
    pub unit_cache_misses: usize,
    #[serde(default)]
    pub superopt_lock_hits: usize,
    #[serde(default)]
    pub superopt_substituted_fns: Vec<String>,
    #[serde(default)]
    pub superopt_tickets_emitted: usize,
    #[serde(default)]
    pub meta_exec_receipt_digests: Vec<String>,
    #[serde(default)]
    pub meta_exec_cache_hits: usize,
    pub wall_ms: f64,
    /// Per-phase timing breakdown in milliseconds (lightweight, no GPU/baseline impact).
    #[serde(default)]
    pub phase_ms: BTreeMap<String, f64>,
}

/// Unified polyglot content-addressed build driver.
pub struct MetaBuildDriver {
    pub cache_dir: PathBuf,
    pub lto_config: LtoConfig,
    pub superopt: SuperoptBuildOptions,
}

impl MetaBuildDriver {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        let cache_dir = cache_dir.into();
        let lto_config = LtoConfig {
            unit_cache_dir: Some(cache_dir.join("unit_bc_cache")),
            ..LtoConfig::default()
        };
        Self {
            cache_dir,
            lto_config,
            superopt: SuperoptBuildOptions {
                lockfile_path: None,
                emit_tickets_path: None,
                min_locked_speedup: 1.10,
            },
        }
    }

    pub fn build(&self, graph: &MetaBuildGraph) -> Result<MetaBuildReceipt> {
        self.build_with_options(graph, &[], false, None)
    }

    /// Unified one-command meta-build:
    ///   1. Executes any `MetaExecStep` compile-time scripts via `axon_meta_exec::forge_meta_execute`
    ///      (with capability policy enforcement, cryptographic `ExecutionReceipt`, and disk cache).
    ///   2. Lowers the resulting `SemanticModule` IR + any `generated_code` units directly into
    ///      the `MetaBuildGraph`.
    ///   3. Compiles and links everything into ONE content-addressed `.so` or standalone native
    ///      ELF executable (`emit_executable = true`) with ZERO Cargo files.
    pub fn build_with_options(
        &self,
        base_graph: &MetaBuildGraph,
        meta_steps: &[MetaExecStep],
        emit_executable: bool,
        explicit_output: Option<&Path>,
    ) -> Result<MetaBuildReceipt> {
        let t0 = Instant::now();
        let mut phase_ms: BTreeMap<String, f64> = BTreeMap::new();
        let mut graph = base_graph.clone();
        let mut meta_receipt_digests = Vec::new();
        let mut meta_cache_hits = 0usize;

        // 1. Run compile-time `forge.meta.execute` steps (if any) and inject lowered IR & generated code!
        let t_meta_exec = Instant::now();
        if !meta_steps.is_empty() {
            let meta_cache = self.cache_dir.join("meta_exec_cache");
            fs::create_dir_all(&meta_cache)?;
            let ws_root = meta_steps[0].workspace_root.clone();
            let mut ctx = MetaContext::with_disk_cache(
                &ws_root,
                SemanticModule::new(&graph.name),
                &meta_cache,
            )
            .map_err(|e| PolyglotError::CodegenError(format!("meta-exec init failed: {e}")))?;

            for step in meta_steps {
                let phase = Phase::from_str(&step.phase).map_err(|e| {
                    PolyglotError::CodegenError(format!("invalid meta-exec phase '{}': {e}", step.phase))
                })?;
                let program = if step.is_json_ast {
                    MetaProgram::from_json(&step.program_source)
                } else {
                    Ok(MetaProgram::script(step.program_source.clone()))
                }
                .map_err(|e| PolyglotError::CodegenError(format!("meta program parse failed: {e}")))?;

                let outcome = forge_meta_execute(&program, phase, &step.policy, &mut ctx)
                    .map_err(|e| PolyglotError::CodegenError(format!("forge.meta.execute failed: {e}")))?;
                if outcome.cache_hit {
                    meta_cache_hits += 1;
                }
                meta_receipt_digests.push(outcome.receipt.receipt_sha256);
            }

            // Inject lowered SemanticModule functions/structs (if any) as a build node
            if !ctx.module.functions.is_empty() || !ctx.module.types.is_empty() {
                let sem_json = serde_json::to_string(&ctx.module)?;
                graph.add_node(
                    "__meta_exec_semantic_ir",
                    BuildUnitSpec::SemanticModuleJson { json: sem_json },
                    vec![],
                );
            }
            // Inject any generated source files emitted by `meta.emit_code(path, src)`
            for (gkey, gsrc) in &ctx.module.generated_code {
                let low = gkey.to_ascii_lowercase();
                let node_id = format!("__meta_gen_{}", gkey.replace(['/', '.', '-'], "_"));
                if low.ends_with(".py") {
                    graph.add_node(node_id, BuildUnitSpec::Python { source: gsrc.clone() }, vec![]);
                } else if low.ends_with(".ts") || low.ends_with(".js") {
                    graph.add_node(node_id, BuildUnitSpec::TypeScript { source: gsrc.clone() }, vec![]);
                } else if low.ends_with(".c") {
                    graph.add_node(node_id, BuildUnitSpec::C { source: gsrc.clone() }, vec![]);
                } else if low.ends_with(".cpp") || low.ends_with(".cc") || low.ends_with(".cxx") {
                    graph.add_node(node_id, BuildUnitSpec::Cpp { source: gsrc.clone() }, vec![]);
                } else if low.ends_with(".rs") {
                    graph.add_node(node_id, BuildUnitSpec::Rust { source: gsrc.clone() }, vec![]);
                }
            }
        }
        phase_ms.insert("meta_exec_ms".into(), t_meta_exec.elapsed().as_secs_f64() * 1000.0);

        let mut superopt_lock_hits = 0usize;
        let mut superopt_substituted_fns: Vec<String> = Vec::new();
        let mut superopt_tickets_emitted = 0usize;

        // 1b. `#2` Superopt lockfile replay (`WrongAcc == 0` verified winners) & ticket emission across C + Rust + Python!
        if self.superopt.lockfile_path.is_some() || self.superopt.emit_tickets_path.is_some() {
            let mut by_sha: BTreeMap<String, SuperoptLockEntryWire> = BTreeMap::new();
            let mut by_lang_fn: BTreeMap<(String, String), SuperoptLockEntryWire> = BTreeMap::new();
            if let Some(ref lp) = self.superopt.lockfile_path {
                if let Ok(raw) = fs::read_to_string(lp) {
                    if let Ok(lf) = serde_json::from_str::<SuperoptLockfileWire>(&raw) {
                        for (k, entry) in lf.entries {
                            if entry.wrong_acc == 0
                                && entry.speedup_ratio >= self.superopt.min_locked_speedup
                                && !entry.candidate_source.trim().is_empty()
                            {
                                let norm_lang = if entry.source_lang.trim().is_empty() {
                                    "c".to_string()
                                } else {
                                    entry.source_lang.trim().to_ascii_lowercase()
                                };
                                by_lang_fn.insert((norm_lang, entry.fn_name.clone()), entry.clone());
                                by_sha.insert(k, entry);
                            }
                        }
                    }
                }
            }

            let mut existing_ticket_shas: BTreeSet<String> = BTreeSet::new();
            if let Some(ref tp) = self.superopt.emit_tickets_path {
                if let Ok(raw) = fs::read_to_string(tp) {
                    for line in raw.lines() {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                            if let Some(s) = v.get("ir_sha256").and_then(|x| x.as_str()) {
                                existing_ticket_shas.insert(s.to_string());
                            }
                        }
                    }
                }
            }

            for node in graph.nodes.values_mut() {
                match &mut node.unit {
                    BuildUnitSpec::C { ref mut source } => {
                        let src_sha = sha256_hex_str(source);
                        let mut matched: Option<SuperoptLockEntryWire> = by_sha
                            .get(&src_sha)
                            .filter(|e| e.source_lang.is_empty() || e.source_lang.eq_ignore_ascii_case("c"))
                            .cloned();
                        if matched.is_none() {
                            if let Ok(decls) = parse_c_signatures(source) {
                                if decls.len() == 1 {
                                    matched = by_lang_fn
                                        .get(&("c".to_string(), decls[0].name.clone()))
                                        .cloned();
                                }
                            }
                        }

                        if let Some(entry) = matched {
                            *source = entry.candidate_source.clone();
                            superopt_lock_hits += 1;
                            superopt_substituted_fns.push(format!(
                                "{}({:.2}x:{})",
                                entry.fn_name, entry.speedup_ratio, entry.strategy
                            ));
                        } else if let Some(ref tp) = self.superopt.emit_tickets_path {
                            if !existing_ticket_shas.contains(&src_sha) {
                                if let Ok(decls) = parse_c_signatures(source) {
                                    if let Some(d) = decls.first() {
                                        let ticket = serde_json::json!({
                                            "kind": "request_optimization_experiment",
                                            "ticket_id": format!("polybuild-c-{}-{}", d.name, &src_sha[..8]),
                                            "fn_name": d.name,
                                            "source_lang": "c",
                                            "ir_sha256": src_sha,
                                            "source_code": source,
                                            "goal": "minimize_latency",
                                            "min_speedup": 1.15
                                        });
                                        append_ticket_jsonl(
                                            tp,
                                            &ticket,
                                            src_sha,
                                            &mut existing_ticket_shas,
                                            &mut superopt_tickets_emitted,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    BuildUnitSpec::Rust { ref mut source } => {
                        let src_sha = sha256_hex_str(source);
                        let mut matched: Option<SuperoptLockEntryWire> = by_sha
                            .get(&src_sha)
                            .filter(|e| e.source_lang.eq_ignore_ascii_case("rust"))
                            .cloned();
                        let single_fn = extract_single_rust_pub_fn(source);
                        if matched.is_none() {
                            if let Some((ref fname, _)) = single_fn {
                                matched = by_lang_fn
                                    .get(&("rust".to_string(), fname.clone()))
                                    .cloned();
                            }
                        }
                        if let Some(entry) = matched {
                            *source = entry.candidate_source.clone();
                            superopt_lock_hits += 1;
                            superopt_substituted_fns.push(format!(
                                "{}({:.2}x:{})",
                                entry.fn_name, entry.speedup_ratio, entry.strategy
                            ));
                        } else if let Some(ref tp) = self.superopt.emit_tickets_path {
                            if !existing_ticket_shas.contains(&src_sha) {
                                if let Some((fname, fsig)) = single_fn {
                                    let ticket = serde_json::json!({
                                        "kind": "request_optimization_experiment",
                                        "ticket_id": format!("polybuild-rs-{}-{}", fname, &src_sha[..8]),
                                        "fn_name": fname,
                                        "source_lang": "rust",
                                        "c_signature": fsig,
                                        "ir_sha256": src_sha,
                                        "source_code": source,
                                        "goal": "minimize_latency",
                                        "min_speedup": 1.15
                                    });
                                    append_ticket_jsonl(
                                        tp,
                                        &ticket,
                                        src_sha,
                                        &mut existing_ticket_shas,
                                        &mut superopt_tickets_emitted,
                                    );
                                }
                            }
                        }
                    }
                    BuildUnitSpec::Python { source } => {
                        let src_sha = sha256_hex_str(source);
                        let parsed = parse_python(&node.id, source).ok();
                        let mut replacement_c: Option<(SuperoptLockEntryWire, String)> = None;
                        if let Some(ref m) = parsed {
                            if m.functions.len() == 1 {
                                let fname = &m.functions[0].name;
                                let hit = by_sha
                                    .get(&src_sha)
                                    .filter(|e| e.source_lang.is_empty() || e.source_lang.eq_ignore_ascii_case("c"))
                                    .or_else(|| by_lang_fn.get(&("c".to_string(), fname.clone())))
                                    .cloned();
                                if let Some(entry) = hit {
                                    let cand = entry.candidate_source.clone();
                                    replacement_c = Some((entry, cand));
                                } else if let Some(ref tp) = self.superopt.emit_tickets_path {
                                    if !existing_ticket_shas.contains(&src_sha) {
                                        if let Ok(ll) = emit_llvm_ir(m) {
                                            let f = &m.functions[0];
                                            let params_sig: Vec<String> = f
                                                .params
                                                .iter()
                                                .map(|p| format!("{} {}", poly_type_to_c_sig(p.ty), p.name))
                                                .collect();
                                            let c_sig = format!(
                                                "{} {}({})",
                                                poly_type_to_c_sig(f.ret_type),
                                                f.name,
                                                params_sig.join(", ")
                                            );
                                            let ticket = serde_json::json!({
                                                "kind": "request_optimization_experiment",
                                                "ticket_id": format!("polybuild-py-{}-{}", f.name, &src_sha[..8]),
                                                "fn_name": f.name,
                                                "source_lang": "llvm_ir",
                                                "c_signature": c_sig,
                                                "ir_sha256": src_sha,
                                                "source_code": ll,
                                                "goal": "minimize_latency",
                                                "min_speedup": 1.15
                                            });
                                            append_ticket_jsonl(
                                                tp,
                                                &ticket,
                                                src_sha,
                                                &mut existing_ticket_shas,
                                                &mut superopt_tickets_emitted,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if let Some((entry, cand_c)) = replacement_c {
                            node.unit = BuildUnitSpec::C { source: cand_c };
                            superopt_lock_hits += 1;
                            superopt_substituted_fns.push(format!(
                                "{}({:.2}x:{})",
                                entry.fn_name, entry.speedup_ratio, entry.strategy
                            ));
                        }
                    }
                    BuildUnitSpec::TypeScript { source } => {
                        let src_sha = sha256_hex_str(source);
                        let parsed = parse_typescript(&node.id, source).ok();
                        let mut replacement_c: Option<(SuperoptLockEntryWire, String)> = None;
                        if let Some(ref m) = parsed {
                            if m.functions.len() == 1 {
                                let fname = &m.functions[0].name;
                                let hit = by_sha
                                    .get(&src_sha)
                                    .filter(|e| e.source_lang.is_empty() || e.source_lang.eq_ignore_ascii_case("c"))
                                    .or_else(|| by_lang_fn.get(&("c".to_string(), fname.clone())))
                                    .cloned();
                                if let Some(entry) = hit {
                                    let cand = entry.candidate_source.clone();
                                    replacement_c = Some((entry, cand));
                                } else if let Some(ref tp) = self.superopt.emit_tickets_path {
                                    if !existing_ticket_shas.contains(&src_sha) {
                                        if let Ok(ll) = emit_llvm_ir(m) {
                                            let f = &m.functions[0];
                                            let params_sig: Vec<String> = f
                                                .params
                                                .iter()
                                                .map(|p| format!("{} {}", poly_type_to_c_sig(p.ty), p.name))
                                                .collect();
                                            let c_sig = format!(
                                                "{} {}({})",
                                                poly_type_to_c_sig(f.ret_type),
                                                f.name,
                                                params_sig.join(", ")
                                            );
                                            let ticket = serde_json::json!({
                                                "kind": "request_optimization_experiment",
                                                "ticket_id": format!("polybuild-ts-{}-{}", f.name, &src_sha[..8]),
                                                "fn_name": f.name,
                                                "source_lang": "llvm_ir",
                                                "c_signature": c_sig,
                                                "ir_sha256": src_sha,
                                                "source_code": ll,
                                                "goal": "minimize_latency",
                                                "min_speedup": 1.15
                                            });
                                            append_ticket_jsonl(
                                                tp,
                                                &ticket,
                                                src_sha,
                                                &mut existing_ticket_shas,
                                                &mut superopt_tickets_emitted,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if let Some((entry, cand_c)) = replacement_c {
                            node.unit = BuildUnitSpec::C { source: cand_c };
                            superopt_lock_hits += 1;
                            superopt_substituted_fns.push(format!(
                                "{}({:.2}x:{})",
                                entry.fn_name, entry.speedup_ratio, entry.strategy
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }

        let t_topo = Instant::now();
        let order = graph.topo_sort()?;
        phase_ms.insert("topo_ms".into(), t_topo.elapsed().as_secs_f64() * 1000.0);
        let t_digest = Instant::now();
        let mode_salt = (if emit_executable { 128u8 } else { 0u8 })
            ^ (if self.lto_config.march_native { 64u8 } else { 0u8 })
            ^ (self.lto_config.lto_mode.tag() << 4)
            ^ (if self.lto_config.pgo_generate_dir.is_some() { 8u8 } else { 0u8 })
            ^ (if self.lto_config.pgo_profile.is_some() { 4u8 } else { 0u8 });
        let mut digest = graph.content_digest(&order, self.lto_config.opt_level.wrapping_add(mode_salt));
        if let Some(ref pgo) = self.lto_config.pgo_profile {
            if let Ok(bytes) = fs::read(pgo) {
                let mut h = Sha256::new();
                h.update(digest.as_bytes());
                h.update(&bytes);
                let hex = format!("{:x}", h.finalize());
                digest = hex[..32].to_string();
            }
        }
        phase_ms.insert("digest_ms".into(), t_digest.elapsed().as_secs_f64() * 1000.0);

        fs::create_dir_all(&self.cache_dir)?;
        let entry_dir = self.cache_dir.join(&digest);
        let cached_artifact = if emit_executable {
            entry_dir.join(&graph.name)
        } else {
            entry_dir.join(format!("lib{}.so", graph.name))
        };
        let receipt_path = entry_dir.join("receipt.json");

        if cached_artifact.is_file() && receipt_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&receipt_path) {
                if let Ok(mut cached) = serde_json::from_str::<MetaBuildReceipt>(&raw) {
                    if let Some(dest) = explicit_output {
                        if let Some(p) = dest.parent() {
                            if !p.as_os_str().is_empty() {
                                fs::create_dir_all(p)?;
                            }
                        }
                        if dest != cached_artifact {
                            fs::copy(&cached_artifact, dest)?;
                        }
                        cached.so_path = dest.to_path_buf();
                    }
                    cached.cache_hit = true;
                    cached.meta_exec_receipt_digests = meta_receipt_digests;
                    cached.meta_exec_cache_hits = meta_cache_hits;
                    cached.wall_ms = (t0.elapsed().as_micros() as f64) / 1000.0;
                    // Record per-phase breakdown on cache hit
                    let mut hit_phases = phase_ms.clone();
                    hit_phases.insert("cache_lookup_ms".into(), t_digest.elapsed().as_secs_f64() * 1000.0);
                    cached.phase_ms = hit_phases;
                    return Ok(cached);
                }
            }
        }

        let mut units = Vec::with_capacity(order.len());
        let mut saw_tier3c4 = false;
        for id in &order {
            let node = &graph.nodes[id];
            match &node.unit {
                BuildUnitSpec::Python { source } => units.push(SourceUnit::Python {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::TypeScript { source } => units.push(SourceUnit::TypeScript {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::C { source } => units.push(SourceUnit::C {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::Cpp { source } => units.push(SourceUnit::Cpp {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::Go { source } => units.push(SourceUnit::Go {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::GpuKernel { source } => units.push(SourceUnit::GpuKernel {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::JvmClass { bytes } => units.push(SourceUnit::JvmClass {
                    name: id.clone(),
                    bytes: bytes.clone(),
                }),
                BuildUnitSpec::CilBytecode { bytes } => units.push(SourceUnit::CilBytecode {
                    name: id.clone(),
                    bytes: bytes.clone(),
                }),
                BuildUnitSpec::Sql { source } => units.push(SourceUnit::Sql {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::Rust { source } => units.push(SourceUnit::Rust {
                    name: id.clone(),
                    source: source.clone(),
                }),
                BuildUnitSpec::SemanticModuleJson { json } => {
                    let m = lower_semantic_module_json(json)?;
                    units.push(SourceUnit::PolyIr(m));
                }
                BuildUnitSpec::IncludeTier3C4DynRuntime => {
                    saw_tier3c4 = true;
                    units.push(SourceUnit::C {
                        name: format!("{id}_t3c4_dyn_rt"),
                        source: emit_tier3c4_dyn_runtime_c().to_string(),
                    });
                }
            }
        }

        let work_dir = entry_dir.join("work");
        let mut lto_cfg = self.lto_config.clone();
        if lto_cfg.unit_cache_dir.is_none() {
            lto_cfg.unit_cache_dir = Some(self.cache_dir.join("unit_bc_cache"));
        }
        let pipeline = LtoPipeline::new(lto_cfg);
        let t_lto_link = Instant::now();
        let artifact = if emit_executable {
            pipeline.compile_and_link_executable(&units, &work_dir, &cached_artifact)?
        } else {
            pipeline.compile_and_link(&units, &work_dir, &cached_artifact)?
        };
        phase_ms.insert("lto_link_ms".into(), t_lto_link.elapsed().as_secs_f64() * 1000.0);
        // Remove temporary per-build scratch copies (unit_bc_cache retains reusable units).
        let _ = fs::remove_dir_all(&work_dir);

        let final_out = if let Some(dest) = explicit_output {
            if let Some(p) = dest.parent() {
                if !p.as_os_str().is_empty() {
                    fs::create_dir_all(p)?;
                }
            }
            if dest != cached_artifact {
                fs::copy(&cached_artifact, dest)?;
            }
            dest.to_path_buf()
        } else {
            cached_artifact
        };

        let mut tier = artifact.merged_ir.classify_tier();
        if saw_tier3c4 {
            tier = CapabilityTier::Tier3CDynamicHostOnly;
        }

        let receipt = MetaBuildReceipt {
            graph_name: graph.name.clone(),
            content_digest: digest,
            cache_hit: false,
            emit_executable,
            topo_order: order,
            highest_tier: tier,
            so_path: final_out,
            exported_symbols_count: artifact.inline_report.exported_text_symbols.len(),
            unit_cache_hits: artifact.unit_cache_hits,
            unit_cache_misses: artifact.unit_cache_misses,
            superopt_lock_hits,
            superopt_substituted_fns,
            superopt_tickets_emitted,
            meta_exec_receipt_digests: meta_receipt_digests,
            meta_exec_cache_hits: meta_cache_hits,
            wall_ms: (t0.elapsed().as_micros() as f64) / 1000.0,
            phase_ms,
        };
        let _ = fs::write(&receipt_path, serde_json::to_string_pretty(&receipt)?);
        Ok(receipt)
    }

    /// One-command 2-step LLVM PGO (`--pgo-auto`):
    ///   1. Build an instrumented artifact with `-fprofile-generate=<prof_dir>`.
    ///   2. Execute `workload_cmd` (replacing `{bin}` and setting `AXON_PGO_BIN` + `LLVM_PROFILE_FILE`).
    ///   3. Merge collected `.profraw` files via `llvm-profdata merge -o merged.profdata`.
    ///   4. Rebuild the final PGO-optimized artifact with `-fprofile-use=merged.profdata`.
    pub fn build_with_pgo_auto(
        &self,
        base_graph: &MetaBuildGraph,
        meta_steps: &[MetaExecStep],
        emit_executable: bool,
        explicit_output: Option<&Path>,
        workload_cmd: &str,
    ) -> Result<(MetaBuildReceipt, PathBuf)> {
        let pgo_work = self.cache_dir.join(format!("pgo_auto_{}", std::process::id()));
        let profraw_dir = pgo_work.join("profraw");
        let _ = fs::remove_dir_all(&pgo_work);
        fs::create_dir_all(&profraw_dir)?;

        let inst_artifact = pgo_work.join(if emit_executable {
            format!("{}_pgo_inst", base_graph.name)
        } else {
            format!("lib{}_pgo_inst.so", base_graph.name)
        });

        // Step 1: Instrumented build
        let mut inst_driver = MetaBuildDriver {
            cache_dir: self.cache_dir.clone(),
            lto_config: self.lto_config.clone(),
            superopt: self.superopt.clone(),
        };
        inst_driver.lto_config.pgo_profile = None;
        inst_driver.lto_config.pgo_generate_dir = Some(profraw_dir.clone());
        let inst_receipt = inst_driver.build_with_options(
            base_graph,
            meta_steps,
            emit_executable,
            Some(&inst_artifact),
        )?;

        // Step 2: Run workload command
        let expanded_cmd = workload_cmd.replace("{bin}", &inst_receipt.so_path.to_string_lossy());
        let prof_pattern = profraw_dir.join("axon_%p_%m.profraw");
        let run_out = std::process::Command::new("sh")
            .arg("-c")
            .arg(&expanded_cmd)
            .env("AXON_PGO_BIN", &inst_receipt.so_path)
            .env("LLVM_PROFILE_FILE", &prof_pattern)
            .output()?;
        if !run_out.status.success() {
            return Err(PolyglotError::ToolchainError {
                cmd: expanded_cmd,
                code: run_out.status.code(),
                stderr: String::from_utf8_lossy(&run_out.stderr).to_string(),
            });
        }

        // Step 3: Collect .profraw files and merge with llvm-profdata
        let mut raw_files: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(&profraw_dir)? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("profraw") {
                raw_files.push(p);
            }
        }
        if raw_files.is_empty() {
            return Err(PolyglotError::LinkError(format!(
                "PGO workload produced zero .profraw files in {}",
                profraw_dir.display()
            )));
        }

        let merged_profdata = pgo_work.join("merged.profdata");
        let profdata_bin = default_llvm_profdata_path();
        let mut merge_cmd = std::process::Command::new(&profdata_bin);
        merge_cmd.arg("merge").arg("-output").arg(&merged_profdata);
        for rf in &raw_files {
            merge_cmd.arg(rf);
        }
        let merge_out = merge_cmd.output()?;
        if !merge_out.status.success() {
            return Err(PolyglotError::ToolchainError {
                cmd: format!("{} merge -output {}", profdata_bin.display(), merged_profdata.display()),
                code: merge_out.status.code(),
                stderr: String::from_utf8_lossy(&merge_out.stderr).to_string(),
            });
        }

        // Step 4: Final PGO-optimized rebuild
        let mut opt_driver = MetaBuildDriver {
            cache_dir: self.cache_dir.clone(),
            lto_config: self.lto_config.clone(),
            superopt: self.superopt.clone(),
        };
        opt_driver.lto_config.pgo_generate_dir = None;
        opt_driver.lto_config.pgo_profile = Some(merged_profdata.clone());
        let final_receipt = opt_driver.build_with_options(
            base_graph,
            meta_steps,
            emit_executable,
            explicit_output,
        )?;
        Ok((final_receipt, merged_profdata))
    }
}

/// Disk usage breakdown for an `axon-polyglot` content-addressed build cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStats {
    pub cache_dir: PathBuf,
    pub total_files: usize,
    pub total_bytes: u64,
    pub unit_cache_files: usize,
    pub unit_cache_bytes: u64,
    pub graph_entries: usize,
}

/// Result of LRU cache garbage collection (`axon-polyglot cache gc --max-mb <N>`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheGcReport {
    pub cache_dir: PathBuf,
    pub max_bytes: u64,
    pub before_bytes: u64,
    pub freed_bytes: u64,
    pub removed_entries: usize,
    pub remaining_bytes: u64,
}

fn dir_size_and_files(path: &Path) -> (u64, usize) {
    if path.is_file() {
        let sz = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        return (sz, 1);
    }
    let mut bytes = 0u64;
    let mut files = 0usize;
    if let Ok(rd) = fs::read_dir(path) {
        for entry in rd.flatten() {
            let (b, f) = dir_size_and_files(&entry.path());
            bytes += b;
            files += f;
        }
    }
    (bytes, files)
}

/// Inspect cache directory usage across `unit_bc_cache`, `meta_exec_cache`, and graph build directories.
pub fn inspect_cache(cache_dir: &Path) -> CacheStats {
    if !cache_dir.exists() {
        return CacheStats {
            cache_dir: cache_dir.to_path_buf(),
            total_files: 0,
            total_bytes: 0,
            unit_cache_files: 0,
            unit_cache_bytes: 0,
            graph_entries: 0,
        };
    }
    let (total_bytes, total_files) = dir_size_and_files(cache_dir);
    let unit_dir = cache_dir.join("unit_bc_cache");
    let (unit_cache_bytes, unit_cache_files) = if unit_dir.exists() {
        dir_size_and_files(&unit_dir)
    } else {
        (0, 0)
    };
    let mut graph_entries = 0usize;
    if let Ok(rd) = fs::read_dir(cache_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("receipt.json").is_file() {
                graph_entries += 1;
            }
        }
    }
    CacheStats {
        cache_dir: cache_dir.to_path_buf(),
        total_files,
        total_bytes,
        unit_cache_files,
        unit_cache_bytes,
        graph_entries,
    }
}

/// Evict oldest cached graph directories and `unit_bc_cache` files until total cache size <= `max_bytes`.
pub fn gc_cache(cache_dir: &Path, max_bytes: u64) -> Result<CacheGcReport> {
    let before = inspect_cache(cache_dir);
    if before.total_bytes <= max_bytes || !cache_dir.exists() {
        return Ok(CacheGcReport {
            cache_dir: cache_dir.to_path_buf(),
            max_bytes,
            before_bytes: before.total_bytes,
            freed_bytes: 0,
            removed_entries: 0,
            remaining_bytes: before.total_bytes,
        });
    }

    // Collect evictable items (whole-graph entry dirs + individual unit_bc_cache files) sorted oldest-first
    let mut items: Vec<(std::time::SystemTime, u64, PathBuf, bool)> = Vec::new();
    if let Ok(rd) = fs::read_dir(cache_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name == "unit_bc_cache" {
                if let Ok(urd) = fs::read_dir(&p) {
                    for u in urd.flatten() {
                        let up = u.path();
                        if up.is_file() {
                            let meta = u.metadata().ok();
                            let sz = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                            let mt = meta
                                .and_then(|m| m.modified().ok())
                                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                            items.push((mt, sz, up, false));
                        }
                    }
                }
            } else if p.is_dir() && name != "meta_exec_cache" {
                let (sz, _) = dir_size_and_files(&p);
                let mt = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                items.push((mt, sz, p, true));
            }
        }
    }
    items.sort_by_key(|(mt, _, _, _)| *mt);

    let mut cur = before.total_bytes;
    let mut freed = 0u64;
    let mut removed = 0usize;
    for (_, sz, path, is_dir) in items {
        if cur <= max_bytes {
            break;
        }
        let ok = if is_dir {
            fs::remove_dir_all(&path).is_ok()
        } else {
            fs::remove_file(&path).is_ok()
        };
        if ok {
            cur = cur.saturating_sub(sz);
            freed += sz;
            removed += 1;
        }
    }

    Ok(CacheGcReport {
        cache_dir: cache_dir.to_path_buf(),
        max_bytes,
        before_bytes: before.total_bytes,
        freed_bytes: freed,
        removed_entries: removed,
        remaining_bytes: cur,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify that `MetaBuildReceipt` serializes and deserializes `phase_ms` correctly.
    /// This is a lightweight unit test — no GPU, no baseline, no external toolchain needed.
    #[test]
    fn test_phase_ms_serialization_roundtrip() {
        let mut phase_ms = BTreeMap::new();
        phase_ms.insert("meta_exec_ms".into(), 12.5);
        phase_ms.insert("topo_ms".into(), 0.3);
        phase_ms.insert("digest_ms".into(), 1.1);
        phase_ms.insert("cache_lookup_ms".into(), 0.05);
        phase_ms.insert("lto_link_ms".into(), 45.0);

        let receipt = MetaBuildReceipt {
            graph_name: "test_graph".into(),
            content_digest: "abc123".into(),
            cache_hit: false,
            emit_executable: true,
            topo_order: vec!["a".into(), "b".into()],
            highest_tier: CapabilityTier::Tier3C2ProtocolFastPath,
            so_path: "/tmp/test.so".into(),
            exported_symbols_count: 2,
            unit_cache_hits: 0,
            unit_cache_misses: 2,
            superopt_lock_hits: 0,
            superopt_substituted_fns: vec![],
            superopt_tickets_emitted: 0,
            meta_exec_receipt_digests: vec![],
            meta_exec_cache_hits: 0,
            wall_ms: 60.0,
            phase_ms: phase_ms.clone(),
        };

        // Serialize to JSON
        let json = serde_json::to_string(&receipt).expect("serialize");
        assert!(json.contains("phase_ms"), "JSON must contain phase_ms key");
        assert!(json.contains("meta_exec_ms"), "JSON must contain meta_exec_ms");

        // Deserialize back
        let deserialized: MetaBuildReceipt = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deserialized.phase_ms, phase_ms);
        assert_eq!(deserialized.phase_ms.len(), 5);
        assert!((deserialized.phase_ms["meta_exec_ms"] - 12.5).abs() < 1e-10);
        assert!((deserialized.phase_ms["topo_ms"] - 0.3).abs() < 1e-10);
        assert!((deserialized.phase_ms["digest_ms"] - 1.1).abs() < 1e-10);
        assert!((deserialized.phase_ms["cache_lookup_ms"] - 0.05).abs() < 1e-10);
        assert!((deserialized.phase_ms["lto_link_ms"] - 45.0).abs() < 1e-10);
    }

    /// Verify that `phase_ms` defaults to empty when absent from JSON (backward compat).
    #[test]
    fn test_phase_ms_backward_compat() {
        let json = r#"{
            "graph_name": "legacy",
            "content_digest": "def456",
            "cache_hit": false,
            "emit_executable": false,
            "topo_order": [],
            "highest_tier": "tier3_c2_protocol_fast_path",
            "so_path": "/tmp/legacy.so",
            "exported_symbols_count": 0,
            "unit_cache_hits": 0,
            "unit_cache_misses": 0,
            "superopt_lock_hits": 0,
            "superopt_substituted_fns": [],
            "superopt_tickets_emitted": 0,
            "meta_exec_receipt_digests": [],
            "meta_exec_cache_hits": 0,
            "wall_ms": 10.0
        }"#;

        let receipt: MetaBuildReceipt = serde_json::from_str(json).expect("deserialize legacy");
        assert!(receipt.phase_ms.is_empty(), "Legacy receipt without phase_ms should deserialize to empty map");
    }

    /// Functional test: cold build populates phase_ms with non-negative keys
    /// including digest_ms and lto_link_ms. Cache hit records cache_lookup_ms.
    #[test]
    fn test_phase_ms_populated_on_cold_build_and_cache_hit() {
        let tmp = std::env::temp_dir().join(format!("axon_phase_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let driver = MetaBuildDriver::new(&tmp);

        let mut graph = MetaBuildGraph::new("phase_test");
        graph.add_node(
            "fib",
            BuildUnitSpec::C {
                source: "long fib(long n) { return n <= 1 ? n : fib(n-1) + fib(n-2); }\nint main(void) { return (int)fib(10); }".into(),
            },
            vec![],
        );

        // Cold build
        let receipt = driver.build_with_options(&graph, &[], true, None).unwrap();
        assert!(!receipt.phase_ms.is_empty(), "phase_ms must be populated on cold build");
        for (key, val) in &receipt.phase_ms {
            assert!(*val >= 0.0, "phase_ms[{}] = {} must be non-negative", key, val);
        }
        assert!(receipt.phase_ms.contains_key("digest_ms"), "cold build must have digest_ms");
        assert!(receipt.phase_ms.contains_key("lto_link_ms"), "cold build must have lto_link_ms");
        assert!(receipt.phase_ms.contains_key("meta_exec_ms"), "cold build must have meta_exec_ms");
        assert!(receipt.phase_ms.contains_key("topo_ms"), "cold build must have topo_ms");

        // Cache hit — second build with same graph should hit cache
        let receipt2 = driver.build_with_options(&graph, &[], true, None).unwrap();
        assert!(receipt2.cache_hit, "second build should be a cache hit");
        assert!(receipt2.phase_ms.contains_key("cache_lookup_ms"), "cache hit must record cache_lookup_ms");

        let _ = fs::remove_dir_all(&tmp);
    }
}

// ============================================================================
// Wave F5: Content-Addressed Incremental Object Cache + Structured JSON
//          Diagnostics & Standardized `axon.rsi.trajectory/1` Receipts
// ============================================================================

/// Content-addressed on-disk cache for relocatable ELF `.o` artifacts keyed by
/// `SHA-256(target \0 flags \0 source)`.
#[derive(Debug, Clone)]
pub struct ContentAddressedObjCache {
    cache_dir: PathBuf,
}

impl ContentAddressedObjCache {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self { cache_dir: cache_dir.into() }
    }

    pub fn compute_key(source: &str, target: &str, flags: &str) -> String {
        let mut h = Sha256::new();
        h.update(target.as_bytes());
        h.update(b"\0");
        h.update(flags.as_bytes());
        h.update(b"\0");
        h.update(source.as_bytes());
        let digest = h.finalize();
        let mut out = String::with_capacity(digest.len() * 2);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    fn key_path(&self, key: &str) -> Option<PathBuf> {
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        Some(self.cache_dir.join(format!("{key}.o")))
    }

    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        let path = self.key_path(key)?;
        fs::read(path).ok()
    }

    pub fn put(&self, key: &str, bytes: &[u8]) -> std::io::Result<PathBuf> {
        let path = self.key_path(key).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid cache key: expected non-empty hex digest",
            )
        })?;
        fs::create_dir_all(&self.cache_dir)?;
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = self.cache_dir.join(format!(
            "{key}.o.tmp.{}.{seq}",
            std::process::id()
        ));
        fs::write(&tmp_path, bytes)?;
        fs::rename(&tmp_path, &path)?;
        Ok(path)
    }
}

/// Machine-readable structured diagnostic (`axon.polyglot.diag/1`) for humans & coding agents.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolyglotDiagnostic {
    pub schema: String,
    pub code: String,
    pub severity: String,
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub message: String,
}

/// Standardized native compilation & cache trajectory receipt (`axon.rsi.trajectory/1`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolyglotTrajectoryReceipt {
    pub schema: String,
    pub source_sha256: String,
    pub target: String,
    pub cache_hit: bool,
    pub compile_us: u64,
    pub code_bytes: usize,
    pub external_tools_invoked: Vec<String>,
}

#[cfg(test)]
mod wave_f5_meta_build_tests {
    use super::*;

    #[test]
    fn test_wave_f5_incremental_obj_cache_and_structured_diag() {
        let tmp = std::env::temp_dir().join(format!(
            "axon_polyglot_obj_cache_f5_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let cache = ContentAddressedObjCache::new(&tmp);
        let key = ContentAddressedObjCache::compute_key(
            "def add(a: int, b: int) -> int:\n    return a + b\n",
            "x86_64-unknown-linux-gnu",
            "-O3",
        );
        assert_eq!(key.len(), 64);
        assert!(cache.get(&key).is_none(), "cold lookup must miss");

        let obj_bytes = b"\x7fELF_AXON_OBJ_F5_TEST".to_vec();
        let written = cache.put(&key, &obj_bytes).expect("put should succeed");
        assert!(written.exists());
        assert_eq!(cache.get(&key), Some(obj_bytes.clone()), "warm lookup must hit identically");
        assert!(cache.put("../escape", &obj_bytes).is_err(), "path traversal key must be rejected");

        let diag = PolyglotDiagnostic {
            schema: "axon.polyglot.diag/1".into(),
            code: "E_POLY_TYPE_001".into(),
            severity: "error".into(),
            file: "kernel.py".into(),
            line: 12,
            col: 5,
            message: "expected f64 operand".into(),
        };
        let diag_json = serde_json::to_string(&diag).unwrap();
        let diag_rt: PolyglotDiagnostic = serde_json::from_str(&diag_json).unwrap();
        assert_eq!(diag_rt, diag);
        assert_eq!(diag_rt.schema, "axon.polyglot.diag/1");

        let traj = PolyglotTrajectoryReceipt {
            schema: "axon.rsi.trajectory/1".into(),
            source_sha256: key,
            target: "x86_64-unknown-linux-gnu".into(),
            cache_hit: true,
            compile_us: 42,
            code_bytes: obj_bytes.len(),
            external_tools_invoked: Vec::new(),
        };
        let traj_json = serde_json::to_string(&traj).unwrap();
        let traj_rt: PolyglotTrajectoryReceipt = serde_json::from_str(&traj_json).unwrap();
        assert_eq!(traj_rt, traj);
        assert_eq!(traj_rt.schema, "axon.rsi.trajectory/1");
        assert!(traj_rt.external_tools_invoked.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }
}
