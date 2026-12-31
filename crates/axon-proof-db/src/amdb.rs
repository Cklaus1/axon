//! Content-Addressed MathDB (`axon-math.amdb`), Discrimination Tree & Instance Coherence (`P-I7`, `P-I8`).

use axon_proof_kernel::{CheckVerdict, Decl, KernelEnv, ProofCertificate, TermId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const AMDB_MAGIC: &[u8; 8] = b"AXMDB01\0";
pub const DEFAULT_AMDB_PATH: &str = "/var/lib/axon-math/amdb/axon-math.amdb";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeclMeta {
    pub name: String,
    pub pack: String,
    pub domain: String,
    pub statement_text: String,
    pub tags: Vec<String>,
    pub is_simp: bool,
    pub decl_hash: String,
}

/// Flat discrimination tree key: head constant + top-level structural tags.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SimpDiscTree {
    pub by_head: BTreeMap<String, Vec<String>>,
}

impl SimpDiscTree {
    pub fn insert(&mut self, head: impl Into<String>, lemma_name: impl Into<String>) {
        let entry = self.by_head.entry(head.into()).or_default();
        let lname = lemma_name.into();
        if !entry.contains(&lname) {
            entry.push(lname);
        }
    }

    pub fn lookup(&self, head: &str) -> &[String] {
        self.by_head.get(head).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

/// Canonical `"(trait_name::carrier_name)" -> instance_decl` table (`P-I8`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InstanceCoherenceTable {
    /// Canonical instances: `"trait_name::carrier"` -> `instance_decl_name`.
    pub canonical: BTreeMap<String, String>,
    /// Inheritance edges: `sub_trait -> [super_traits]`.
    pub hierarchy: BTreeMap<String, Vec<String>>,
    /// Alternate path registrations checked for diamond conflict.
    #[serde(default)]
    pub path_witnesses: BTreeMap<String, BTreeSet<String>>,
}

fn inst_key(trait_name: &str, carrier: &str) -> String {
    format!("{trait_name}::{carrier}")
}

fn split_inst_key(k: &str) -> (&str, &str) {
    k.split_once("::").unwrap_or((k, ""))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoherenceReport {
    pub coherent: bool,
    pub instances_checked: usize,
    pub conflicts: Vec<String>,
}

impl InstanceCoherenceTable {
    pub fn add_hierarchy(&mut self, sub: impl Into<String>, super_trait: impl Into<String>) {
        let entry = self.hierarchy.entry(sub.into()).or_default();
        let st = super_trait.into();
        if !entry.contains(&st) {
            entry.push(st);
        }
    }

    /// Register a canonical instance; returns Err if a conflicting distinct instance already exists
    /// for the same `(trait_name, carrier)` (diamond violation under `P-I8`).
    pub fn register_instance(
        &mut self,
        trait_name: impl Into<String>,
        carrier: impl Into<String>,
        instance_decl: impl Into<String>,
    ) -> Result<(), String> {
        let tr = trait_name.into();
        let car = carrier.into();
        let key = inst_key(&tr, &car);
        let decl = instance_decl.into();
        self.path_witnesses.entry(key.clone()).or_default().insert(decl.clone());
        if let Some(existing) = self.canonical.get(&key) {
            if existing != &decl {
                return Err(format!(
                    "P-I8 diamond coherence conflict for ({tr}, {car}): '{existing}' vs '{decl}'"
                ));
            }
        } else {
            self.canonical.insert(key, decl);
        }
        Ok(())
    }

    /// O(1) canonical instance lookup.
    pub fn lookup(&self, trait_name: &str, carrier: &str) -> Option<&str> {
        self.canonical.get(&inst_key(trait_name, carrier)).map(|s| s.as_str())
    }

    /// Verify all registered instances and multi-inheritance paths are diamond-coherent (`P-I8`).
    pub fn verify_coherence(&self) -> CoherenceReport {
        let mut conflicts = Vec::new();
        for (k, witnesses) in &self.path_witnesses {
            if witnesses.len() > 1 {
                let (tr, car) = split_inst_key(k);
                conflicts.push(format!("diamond conflict on ({tr}, {car}): {witnesses:?}"));
            }
        }
        // Check transitive super-trait completeness for every registered `(sub, carrier)`.
        for k in self.canonical.keys() {
            let (tr, car) = split_inst_key(k);
            let mut stack: Vec<String> = self.hierarchy.get(tr).cloned().unwrap_or_default();
            let mut visited = BTreeSet::new();
            while let Some(sup) = stack.pop() {
                if !visited.insert(sup.clone()) {
                    continue;
                }
                if !self.canonical.contains_key(&inst_key(&sup, car)) {
                    conflicts.push(format!(
                        "missing canonical super-instance ({sup}, {car}) required by ({tr}, {car})"
                    ));
                }
                if let Some(next) = self.hierarchy.get(&sup) {
                    stack.extend(next.iter().cloned());
                }
            }
        }
        CoherenceReport {
            coherent: conflicts.is_empty(),
            instances_checked: self.canonical.len(),
            conflicts,
        }
    }
}

/// Complete immutable/serializable MathDB (`axon-math.amdb`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MathDb {
    pub schema: String,
    pub merkle_root: String,
    pub env: KernelEnv,
    pub meta: BTreeMap<String, DeclMeta>,
    pub simp_tree: SimpDiscTree,
    pub instances: InstanceCoherenceTable,
}

impl MathDb {
    pub fn new() -> Self {
        let mut env = KernelEnv::new();
        env.init_primitives();
        Self {
            schema: "axon.math.amdb/1".into(),
            merkle_root: String::new(),
            env,
            meta: BTreeMap::new(),
            simp_tree: SimpDiscTree::default(),
            instances: InstanceCoherenceTable::default(),
        }
    }

    /// Verify and add a declaration through Layer 0; records metadata and updates `simp_tree`.
    pub fn add_verified_decl(
        &mut self,
        decl: Decl,
        pack: &str,
        domain: &str,
        statement_text: &str,
        tags: Vec<String>,
        is_simp: bool,
        step_budget: u64,
    ) -> ProofCertificate {
        let name = decl.name().to_string();
        let ty = decl.ty();
        let cert = self.env.add_decl(decl, step_budget);
        if cert.verdict == CheckVerdict::Proved {
            if is_simp {
                let head = head_symbol_of(&self.env, ty);
                self.simp_tree.insert(head, name.clone());
            }
            self.meta.insert(
                name.clone(),
                DeclMeta {
                    name,
                    pack: pack.into(),
                    domain: domain.into(),
                    statement_text: statement_text.into(),
                    tags,
                    is_simp,
                    decl_hash: cert.decl_hash.clone(),
                },
            );
        }
        cert
    }

    pub fn recompute_merkle_root(&mut self) -> String {
        let mut h = Sha256::new();
        h.update(b"axon.math.amdb/1\0");
        for (name, dh) in &self.env.hashes {
            h.update(name.as_bytes());
            h.update([0]);
            h.update(dh.0);
        }
        let out = h.finalize();
        let mut hex = String::with_capacity(64);
        for b in out {
            hex.push_str(&format!("{b:02x}"));
        }
        self.merkle_root = hex.clone();
        hex
    }

    /// Write `AXMDB01` binary image (`MAGIC[8] + SHA256[32] + PAYLOAD_JSON`) atomically.
    pub fn save_to_file(&mut self, path: &Path) -> Result<usize, String> {
        self.recompute_merkle_root();
        let payload = serde_json::to_vec(self).map_err(|e| format!("amdb serialize: {e}"))?;
        let payload_digest = Sha256::digest(&payload);
        let mut buf = Vec::with_capacity(8 + 32 + payload.len());
        buf.extend_from_slice(AMDB_MAGIC);
        buf.extend_from_slice(&payload_digest);
        buf.extend_from_slice(&payload);

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create amdb dir: {e}"))?;
        }
        let tmp = path.with_extension("amdb.tmp");
        std::fs::write(&tmp, &buf).map_err(|e| format!("write amdb tmp: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename amdb: {e}"))?;
        Ok(buf.len())
    }

    /// Load and integrity-check an `AXMDB01` image (`P-I7`).
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read amdb {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 40 || &bytes[0..8] != AMDB_MAGIC {
            return Err("invalid AXMDB01 magic header".into());
        }
        let expected_sha = &bytes[8..40];
        let payload = &bytes[40..];
        let actual_sha = Sha256::digest(payload);
        if actual_sha.as_slice() != expected_sha {
            return Err("AXMDB01 SHA-256 payload integrity mismatch".into());
        }
        let mut db: MathDb =
            serde_json::from_slice(payload).map_err(|e| format!("amdb decode: {e}"))?;
        db.env.arena.rebuild_intern();
        let expected_root = db.merkle_root.clone();
        let actual_root = db.recompute_merkle_root();
        if !expected_root.is_empty() && expected_root != actual_root {
            return Err("AXMDB01 Merkle root mismatch".into());
        }
        Ok(db)
    }
}

fn head_symbol_of(env: &KernelEnv, ty: TermId) -> String {
    let mut cur = ty;
    while let axon_proof_kernel::ExprNode::Pi(_, _, cod, _) = env.arena.get(cur) {
        cur = *cod;
    }
    let (h, _) = env.arena.unfold_apps(cur);
    match env.arena.get(h) {
        axon_proof_kernel::ExprNode::Const(n, _) => n.clone(),
        _ => "_".into(),
    }
}
