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

use crate::error::{PolyglotError, Result};
use crate::ir::CapabilityTier;
use crate::lto::{LtoConfig, LtoPipeline, SourceUnit};
use crate::meta_bridge::lower_semantic_module_json;
use crate::tier3c4_dyn_runtime::emit_tier3c4_dyn_runtime_c;

#[derive(Debug, Clone)]
pub enum BuildUnitSpec {
    Python { source: String },
    TypeScript { source: String },
    C { source: String },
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
    pub meta_exec_receipt_digests: Vec<String>,
    #[serde(default)]
    pub meta_exec_cache_hits: usize,
    pub wall_ms: f64,
}

/// Unified polyglot content-addressed build driver.
pub struct MetaBuildDriver {
    pub cache_dir: PathBuf,
    pub lto_config: LtoConfig,
}

impl MetaBuildDriver {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            lto_config: LtoConfig::default(),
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
        let mut graph = base_graph.clone();
        let mut meta_receipt_digests = Vec::new();
        let mut meta_cache_hits = 0usize;

        // 1. Run compile-time `forge.meta.execute` steps (if any) and inject lowered IR & generated code!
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
                } else if low.ends_with(".rs") {
                    graph.add_node(node_id, BuildUnitSpec::Rust { source: gsrc.clone() }, vec![]);
                }
            }
        }

        let order = graph.topo_sort()?;
        let mode_salt = if emit_executable { 128u8 } else { 0u8 };
        let digest = graph.content_digest(&order, self.lto_config.opt_level.wrapping_add(mode_salt));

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
        let pipeline = LtoPipeline::new(self.lto_config.clone());
        let artifact = if emit_executable {
            pipeline.compile_and_link_executable(&units, &work_dir, &cached_artifact)?
        } else {
            pipeline.compile_and_link(&units, &work_dir, &cached_artifact)?
        };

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
            meta_exec_receipt_digests: meta_receipt_digests,
            meta_exec_cache_hits: meta_cache_hits,
            wall_ms: (t0.elapsed().as_micros() as f64) / 1000.0,
        };
        let _ = fs::write(&receipt_path, serde_json::to_string_pretty(&receipt)?);
        Ok(receipt)
    }
}
