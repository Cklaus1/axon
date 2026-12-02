//! Variant enumeration without a model (FI-9).
//!
//! [`variants`] lists what could be measured against an incumbent. It reads
//! two things and nothing else: the implementations a
//! [`ForgePrimitiveManifest`] already names, and, when the incumbent is a
//! compiled pathway, the FI-8 rewrites that apply to its source. No model is
//! asked, nothing is generated, built, run, applied or measured.
//!
//! # What comes back
//!
//! References only, as [`CandidateRef`]:
//!
//! * one [`CandidateRef::Implementation`] per implementation of the manifest
//!   other than the incumbent, ascending by `implementation_id`;
//! * then, for a pathway incumbent, one [`CandidateRef::RewriteProposal`] per
//!   rewrite that has at least one applicable site, in the order of
//!   [`Rewrite::ALL`]. A proposal is the source reference and the rewrite
//!   name. It is not a rewritten graph and cites no evidence: the caller
//!   picks a site ([`crate::pathway::sites`]), obtains the equivalence
//!   evidence and calls [`crate::pathway::rewrite`].
//!
//! The order is fixed so that two calls agree; it states no preference. The
//! list is not ranked and nothing in it is chosen. The `direct_native`
//! baseline is an arm of the experiment profile and never a candidate here.
//! A manifest cannot name a learned implementation (its schema pins
//! `learned` to `false`), so none is listed (spec row FI-93).

use std::fmt;

use serde_json::Value;

use crate::contracts::walk::Out;
use crate::contracts::{Contract, ForgePrimitiveManifest, Rewrite};
use crate::error::{ForgeError, Result};
use crate::pathway::{sites, CompiledPathway};

/// What the candidates would replace.
#[derive(Debug, Clone, Copy)]
pub enum Incumbent<'a> {
    /// An implementation of the manifest, by its `implementation_id`.
    Implementation(&'a str),
    /// A compiled pathway that implements the manifest's contract. That it
    /// does is the caller's statement; nothing here can check it. Every
    /// implementation of the manifest is then an alternative.
    Pathway(&'a CompiledPathway),
}

/// A reference to something that could be measured against the incumbent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateRef {
    /// An implementation the manifest already names.
    Implementation {
        /// The capability revision, `<id>@<revision>`.
        capability_ref: String,
        /// The implementation within that revision.
        implementation_id: String,
        /// The digest of its artifact, `sha256:<64 hex>`.
        artifact_digest: String,
    },
    /// A rewrite that applies to the incumbent pathway source. Nothing has
    /// been applied.
    RewriteProposal {
        /// The source reference of the incumbent pathway.
        source_ref: String,
        /// The rewrite that has at least one applicable site.
        rewrite: Rewrite,
    },
}

impl CandidateRef {
    /// The JSON form: a closed object with a `kind` of `implementation` or
    /// `rewrite_proposal`.
    pub fn to_value(&self) -> Value {
        match self {
            CandidateRef::Implementation {
                capability_ref,
                implementation_id,
                artifact_digest,
            } => Out::new()
                .put("kind", "implementation")
                .put("capability_ref", capability_ref.as_str())
                .put("implementation_id", implementation_id.as_str())
                .put("artifact_digest", artifact_digest.as_str())
                .done(),
            CandidateRef::RewriteProposal {
                source_ref,
                rewrite,
            } => Out::new()
                .put("kind", "rewrite_proposal")
                .put("source_ref", source_ref.as_str())
                .put("rewrite", *rewrite)
                .done(),
        }
    }
}

/// The one-string form, for a `candidate_ref` field:
/// `<id>@<revision>#<implementation_id>@<artifact_digest>` or
/// `<source_ref>#<rewrite>`.
impl fmt::Display for CandidateRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CandidateRef::Implementation {
                capability_ref,
                implementation_id,
                artifact_digest,
            } => write!(f, "{capability_ref}#{implementation_id}@{artifact_digest}"),
            CandidateRef::RewriteProposal {
                source_ref,
                rewrite,
            } => write!(f, "{source_ref}#{rewrite}"),
        }
    }
}

impl serde::Serialize for CandidateRef {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}

/// The candidates for `incumbent` under the contract of `contract`, in the
/// order the module documentation gives. An incumbent with no alternative
/// yields an empty list.
///
/// `workload_ref` names the workload the candidates would be measured on. It
/// must be non-empty and has no other effect: the enumeration consults no
/// trace and no measurement, so every workload gets the same list.
///
/// Refuses a manifest that fails its semantic layer, an incumbent
/// implementation the manifest does not name, and an empty `workload_ref`.
pub fn variants(
    contract: &ForgePrimitiveManifest,
    incumbent: Incumbent<'_>,
    workload_ref: &str,
) -> Result<Vec<CandidateRef>> {
    contract.check()?;
    if workload_ref.is_empty() {
        return Err(refuse("workload_ref", "the workload reference is empty"));
    }
    let incumbent_id = match incumbent {
        Incumbent::Implementation(id) => {
            if !contract
                .implementations
                .iter()
                .any(|i| i.implementation_id == id)
            {
                return Err(refuse(
                    "incumbent",
                    format!("{id:?} is not an implementation of the manifest"),
                ));
            }
            Some(id)
        }
        Incumbent::Pathway(_) => None,
    };

    let capability_ref = contract.capability_revision().to_string();
    let mut others: Vec<_> = contract
        .implementations
        .iter()
        .filter(|i| Some(i.implementation_id.as_str()) != incumbent_id)
        .collect();
    // `check` refused a repeated id, so this order is total.
    others.sort_by(|a, b| a.implementation_id.cmp(&b.implementation_id));
    let mut out: Vec<CandidateRef> = others
        .into_iter()
        .map(|i| CandidateRef::Implementation {
            capability_ref: capability_ref.clone(),
            implementation_id: i.implementation_id.clone(),
            artifact_digest: i.artifact_digest.clone(),
        })
        .collect();

    if let Incumbent::Pathway(pathway) = incumbent {
        let source_ref = pathway.source_ref()?;
        let applicable: Vec<Rewrite> = sites(pathway).iter().map(|site| site.rewrite()).collect();
        out.extend(
            Rewrite::ALL
                .iter()
                .filter(|rewrite| applicable.contains(rewrite))
                .map(|rewrite| CandidateRef::RewriteProposal {
                    source_ref: source_ref.clone(),
                    rewrite: *rewrite,
                }),
        );
    }
    Ok(out)
}

fn refuse(field: &'static str, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused("perf.variants", field, reason)
}
