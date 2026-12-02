//! Reference forms the semantic layer enforces.
//!
//! The schema layer accepts any non-empty string for a reference, as the PKG
//! schemas do. The forms here are what the prose requires, re-implemented from
//! the cited patterns because this crate may not depend on
//! `axon-loop-contracts`:
//!
//! * [`Ref`]: `^(cl22|acf1|sha256):[0-9a-f]{64}$` (`axon-loop-contracts`
//!   `ids.rs`, `check_ref`).
//! * task id: `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$` (`ids.rs`, `check_id`).
//! * [`ExperimentRef`]: `<experiment_id>@<plan_ref>`, the encoding spec item
//!   FI-4 fixes for `axon_experiment_ref`. `plan_ref` is the `cl22:` digest
//!   `axon_loop::plan` prints.
//! * [`CapabilityRevision`]: `<id>@<revision>`, the identity of a ForgePrimitive
//!   independent of its implementations.

use std::fmt;

use super::walk::{is_artifact_id, is_hex64};

/// Whether `s` is a canonical content reference.
pub fn is_ref(s: &str) -> bool {
    match s.split_once(':') {
        Some((scheme, hex)) => matches!(scheme, "cl22" | "acf1" | "sha256") && is_hex64(hex),
        None => false,
    }
}

/// Whether `s` is in the task-id charset.
pub fn is_task_id(s: &str) -> bool {
    let b = s.as_bytes();
    (1..=128).contains(&b.len())
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b':' | b'-'))
}

/// A canonical content reference: `<scheme>:<64 lowercase hex>`, scheme one of
/// `cl22`, `acf1`, `sha256`. It identifies content; it grants nothing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Ref(String);

impl Ref {
    /// `None` unless `s` is in the canonical form.
    pub fn parse(s: &str) -> Option<Ref> {
        is_ref(s).then(|| Ref(s.to_string()))
    }

    /// The whole reference.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The scheme: `cl22`, `acf1` or `sha256`.
    pub fn scheme(&self) -> &str {
        self.0.split_once(':').map_or("", |(scheme, _)| scheme)
    }
}

impl fmt::Display for Ref {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A canonical experiment: `<experiment_id>@<plan_ref>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExperimentRef {
    /// The experiment id, in the task-id charset.
    pub experiment_id: String,
    /// The plan digest, a `cl22:` reference.
    pub plan_ref: Ref,
}

impl ExperimentRef {
    /// `None` unless both parts are well formed. The id charset has no `@`, so
    /// the first `@` is the separator.
    pub fn parse(s: &str) -> Option<ExperimentRef> {
        let (experiment_id, plan_ref) = s.split_once('@')?;
        ExperimentRef::from_parts(experiment_id, plan_ref)
    }

    /// The same check on the two values `axon-loop plan` prints.
    pub fn from_parts(experiment_id: &str, plan_ref: &str) -> Option<ExperimentRef> {
        let plan_ref = Ref::parse(plan_ref).filter(|r| r.scheme() == "cl22")?;
        is_task_id(experiment_id).then(|| ExperimentRef {
            experiment_id: experiment_id.to_string(),
            plan_ref,
        })
    }
}

impl fmt::Display for ExperimentRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.experiment_id, self.plan_ref)
    }
}

/// The identity of a capability revision: `<id>@<revision>`. It does not change
/// when an implementation is added, unlike the document reference of the
/// manifest that declares it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CapabilityRevision {
    /// The artifact id (`^[a-z][a-z0-9_.-]{0,127}$`).
    pub id: String,
    /// The revision, non-empty, without `@`.
    pub revision: String,
}

impl CapabilityRevision {
    /// `None` unless `s` is `<id>@<revision>` with a well-formed id and a
    /// non-empty revision.
    pub fn parse(s: &str) -> Option<CapabilityRevision> {
        let (id, revision) = s.split_once('@')?;
        (is_artifact_id(id) && !revision.is_empty() && !revision.contains('@')).then(|| {
            CapabilityRevision {
                id: id.to_string(),
                revision: revision.to_string(),
            }
        })
    }
}

impl fmt::Display for CapabilityRevision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.id, self.revision)
    }
}
