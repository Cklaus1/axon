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
use std::path::PathBuf;
use std::time::Instant;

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaBuildReceipt {
    pub graph_name: String,
    pub content_digest: String,
    pub cache_hit: bool,
    pub topo_order: Vec<String>,
    pub highest_tier: CapabilityTier,
    pub so_path: PathBuf,
    pub exported_symbols_count: usize,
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
        let t0 = Instant::now();
        let order = graph.topo_sort()?;
        let digest = graph.content_digest(&order, self.lto_config.opt_level);

        fs::create_dir_all(&self.cache_dir)?;
        let entry_dir = self.cache_dir.join(&digest);
        let so_path = entry_dir.join(format!("lib{}.so", graph.name));
        let receipt_path = entry_dir.join("receipt.json");

        if so_path.is_file() && receipt_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&receipt_path) {
                if let Ok(mut cached) = serde_json::from_str::<MetaBuildReceipt>(&raw) {
                    cached.cache_hit = true;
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
        let artifact = pipeline.compile_and_link(&units, &work_dir, &so_path)?;

        let mut tier = artifact.merged_ir.classify_tier();
        if saw_tier3c4 {
            tier = CapabilityTier::Tier3CDynamicHostOnly;
        }

        let receipt = MetaBuildReceipt {
            graph_name: graph.name.clone(),
            content_digest: digest,
            cache_hit: false,
            topo_order: order,
            highest_tier: tier,
            so_path,
            exported_symbols_count: artifact.inline_report.exported_text_symbols.len(),
            wall_ms: (t0.elapsed().as_micros() as f64) / 1000.0,
        };
        let _ = fs::write(&receipt_path, serde_json::to_string_pretty(&receipt)?);
        Ok(receipt)
    }
}
