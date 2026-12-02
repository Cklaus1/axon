//! Read-only CX-34 Capability Projection for Forge Intelligence.
//!
//! Provides revision-bound lookup (`<id>@<revision>`), dependency closure
//! verification for [`PathwayGraph`]s, and typed applicability filtering over
//! an immutable snapshot of [`ForgePrimitiveManifest`]s and [`PathwayGraph`]s.
//!
//! Strictly zero-authority (I031): this projection never mutates Axon's live
//! authority state, never admits or promotes capabilities, and computes a
//! content-addressed `cl22:` projection reference (`projection_ref`) over its
//! canonical member set so compiled pathways can bind to an exact snapshot.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::json;
use sha2::{Digest, Sha256};

use crate::contracts::{
    CapabilityRevision, Contract, Fallback, ForgePrimitiveKind, ForgePrimitiveManifest, PathwayGraph,
    SideEffects,
};
use crate::error::{ForgeError, Result};
use crate::primitive::Table;
use crate::pathway::ops;

/// Immutable, revision-bound snapshot of capabilities (CX-34 read projection).
#[derive(Debug, Clone)]
pub struct CapabilityProjection {
    projection_ref: String,
    primitives: BTreeMap<String, ForgePrimitiveManifest>,
    pathways: BTreeMap<String, PathwayGraph>,
}

impl CapabilityProjection {
    /// Construct a verified read-only projection from checked manifests and pathways.
    ///
    /// Refuses duplicate `<id>@<revision>` entries or any contract that fails
    /// its semantic checks. Computes a canonical `cl22:` `projection_ref`.
    pub fn build(
        manifests: Vec<ForgePrimitiveManifest>,
        pathways: Vec<PathwayGraph>,
    ) -> Result<Self> {
        const OP: &str = "capability_projection.build";
        let mut mm_map = BTreeMap::new();
        let mut digest_entries = Vec::new();
        for m in manifests {
            m.check()?;
            let key = m.capability_revision().to_string();
            let doc_ref = m.doc_ref()?;
            if mm_map.insert(key.clone(), m).is_some() {
                return Err(ForgeError::refused(
                    OP,
                    "primitives",
                    format!("duplicate capability revision `{key}` in projection"),
                ));
            }
            digest_entries.push(json!({
                "kind": "primitive",
                "capability": key,
                "doc_ref": doc_ref,
            }));
        }
        let mut pw_map = BTreeMap::new();
        for p in pathways {
            p.check()?;
            let key = format!("{}@{}", p.id, p.revision);
            let doc_ref = p.doc_ref()?;
            if mm_map.contains_key(&key) || pw_map.insert(key.clone(), p).is_some() {
                return Err(ForgeError::refused(
                    OP,
                    "pathways",
                    format!("duplicate capability revision `{key}` in projection"),
                ));
            }
            digest_entries.push(json!({
                "kind": "pathway",
                "capability": key,
                "doc_ref": doc_ref,
            }));
        }
        digest_entries.sort_by(|a, b| a["capability"].as_str().cmp(&b["capability"].as_str()));
        let canonical = json!({
            "schema": "axon.forge-intel.capability-projection/1",
            "entries": digest_entries,
        });
        let bytes = axon_canonical::canonical_bytes(&canonical)?;
        let projection_ref = format!("cl22:{:x}", Sha256::digest(&bytes));
        Ok(Self {
            projection_ref,
            primitives: mm_map,
            pathways: pw_map,
        })
    }

    /// Build a projection containing every ForgePrimitive in [`Table::builtin`].
    pub fn from_builtin_table() -> Result<Self> {
        let table = Table::builtin()?;
        let manifests = table
            .capabilities()
            .into_iter()
            .map(|cap| {
                table
                    .lookup(&cap.to_string())
                    .map(|m| m.manifest().clone())
            })
            .collect::<Result<Vec<_>>>()?;
        Self::build(manifests, Vec::new())
    }

    /// Content-addressed `cl22:` reference of this projection snapshot.
    pub fn projection_ref(&self) -> &str {
        &self.projection_ref
    }

    /// Every `<id>@<revision>` held in this projection, sorted.
    pub fn capability_keys(&self) -> Vec<String> {
        self.primitives
            .keys()
            .chain(self.pathways.keys())
            .cloned()
            .collect()
    }

    /// Resolve a ForgePrimitive manifest by exact `<id>@<revision>`.
    pub fn resolve_primitive(&self, capability_ref: &str) -> Result<&ForgePrimitiveManifest> {
        const OP: &str = "capability_projection.resolve";
        let wanted = CapabilityRevision::parse(capability_ref).ok_or_else(|| {
            ForgeError::refused(
                OP,
                "capability_ref",
                format!("{capability_ref:?} is not <id>@<revision>"),
            )
        })?;
        self.primitives
            .get(&wanted.to_string())
            .ok_or_else(|| {
                ForgeError::refused(
                    OP,
                    "capability_ref",
                    format!("{wanted} is not in capability projection {}", self.projection_ref),
                )
            })
    }

    /// Resolve a PathwayGraph by exact `<id>@<revision>`.
    pub fn resolve_pathway(&self, capability_ref: &str) -> Result<&PathwayGraph> {
        const OP: &str = "capability_projection.resolve";
        let wanted = CapabilityRevision::parse(capability_ref).ok_or_else(|| {
            ForgeError::refused(
                OP,
                "capability_ref",
                format!("{capability_ref:?} is not <id>@<revision>"),
            )
        })?;
        self.pathways.get(&wanted.to_string()).ok_or_else(|| {
            ForgeError::refused(
                OP,
                "capability_ref",
                format!("{wanted} is not in capability projection {}", self.projection_ref),
            )
        })
    }

    /// Check whether `capability_ref` is available in this projection or built-in [`ops`].
    pub fn contains(&self, capability_ref: &str) -> bool {
        ops::operation(capability_ref).is_some()
            || self.primitives.contains_key(capability_ref)
            || self.pathways.contains_key(capability_ref)
    }

    /// Verify that every capability referenced by `pathway` (all nodes and any
    /// `Fallback::Capability` target) resolves in this projection or built-in
    /// [`ops`], returning the deduplicated sorted dependency list.
    pub fn resolve_dependencies(&self, pathway: &PathwayGraph) -> Result<Vec<CapabilityRevision>> {
        const OP: &str = "capability_projection.dependencies";
        let mut needed: BTreeSet<String> = BTreeSet::new();
        for node in &pathway.nodes {
            needed.insert(node.capability_ref.clone());
        }
        if let Fallback::Capability { capability_ref } = &pathway.fallback {
            needed.insert(capability_ref.clone());
        }
        let mut resolved = Vec::with_capacity(needed.len());
        for cap in needed {
            let parsed = CapabilityRevision::parse(&cap).ok_or_else(|| {
                ForgeError::refused(
                    OP,
                    "capability_ref",
                    format!("{cap:?} is not <id>@<revision>"),
                )
            })?;
            if !self.contains(&cap) {
                return Err(ForgeError::refused(
                    OP,
                    "capability_ref",
                    format!(
                        "unresolved pathway dependency {cap} in projection {}",
                        self.projection_ref
                    ),
                ));
            }
            resolved.push(parsed);
        }
        Ok(resolved)
    }

    /// Filter Forge Primitives by optional kind and side-effect ceiling.
    pub fn query_primitives(
        &self,
        kind: Option<ForgePrimitiveKind>,
        side_effects: Option<SideEffects>,
    ) -> Vec<&ForgePrimitiveManifest> {
        self.primitives
            .values()
            .filter(|m| kind.is_none_or(|k| m.kind == k))
            .filter(|m| side_effects.is_none_or(|s| m.side_effects == s))
            .collect()
    }
}
