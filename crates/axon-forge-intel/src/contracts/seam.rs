//! `RuntimeSeamCapabilities` (`runtime-seam-capabilities.schema.json`).

use serde_json::Value;

use super::walk::{str_enum, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::Result;

const K: &str = "runtime-seam-capabilities";

str_enum! {
    /// Tri-state support (I023). `unknown` is treated as unsupported for
    /// protected work.
    Support {
        Supported => "supported",
        Unsupported => "unsupported",
        Unknown => "unknown",
    }
}

impl Support {
    /// Whether protected work may rely on the operation: only `supported`.
    pub fn usable_for_protected_work(self) -> bool {
        self == Support::Supported
    }
}

/// What the runtime reports for each operation. `activation_read` is a data
/// name the schema mandates, not an operation of this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeamOperations {
    pub cancel_ack: Support,
    pub per_request_accounting: Support,
    pub adapter_load: Support,
    pub activation_read: Support,
    pub residual_write: Support,
    pub recurrence_profile: Support,
    pub tensor_handles: Support,
    pub offline_enforced: Support,
}

/// A revision-bound projection of what a model runtime reports it can do. An
/// observation: `is_grant` is the constant `false` and is not a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeSeamCapabilities {
    pub runtime: String,
    pub runtime_revision: String,
    pub executor_abi_version: Option<u64>,
    pub observed_epoch: String,
    pub source_ref: String,
    pub operations: SeamOperations,
}

impl Contract for RuntimeSeamCapabilities {
    const KIND: ContractKind = ContractKind::RuntimeSeamCapabilities;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let runtime = o.string("runtime", 1)?;
        let runtime_revision = o.string("runtime_revision", 1)?;
        let executor_abi_version = o.uint_opt("executor_abi_version", 0)?;
        let observed_epoch = o.string("observed_epoch", 1)?;
        let source_ref = o.string("source_ref", 1)?;
        let operations = {
            let mut p = o.object("operations")?;
            let out = SeamOperations {
                cancel_ack: p.enumeration("cancel_ack")?,
                per_request_accounting: p.enumeration("per_request_accounting")?,
                adapter_load: p.enumeration("adapter_load")?,
                activation_read: p.enumeration("activation_read")?,
                residual_write: p.enumeration("residual_write")?,
                recurrence_profile: p.enumeration("recurrence_profile")?,
                tensor_handles: p.enumeration("tensor_handles")?,
                offline_enforced: p.enumeration("offline_enforced")?,
            };
            p.finish()?;
            out
        };
        o.const_false("is_grant")?;
        o.finish()?;
        Ok(RuntimeSeamCapabilities {
            runtime,
            runtime_revision,
            executor_abi_version,
            observed_epoch,
            source_ref,
            operations,
        })
    }

    fn to_value(&self) -> Value {
        let p = &self.operations;
        let operations = Out::new()
            .put("cancel_ack", p.cancel_ack)
            .put("per_request_accounting", p.per_request_accounting)
            .put("adapter_load", p.adapter_load)
            .put("activation_read", p.activation_read)
            .put("residual_write", p.residual_write)
            .put("recurrence_profile", p.recurrence_profile)
            .put("tensor_handles", p.tensor_handles)
            .put("offline_enforced", p.offline_enforced)
            .done();
        Out::new()
            .put("runtime", self.runtime.as_str())
            .put("runtime_revision", self.runtime_revision.as_str())
            .opt("executor_abi_version", self.executor_abi_version)
            .put("observed_epoch", self.observed_epoch.as_str())
            .put("source_ref", self.source_ref.as_str())
            .put("operations", operations)
            .put("is_grant", false)
            .done()
    }

    /// The prose adds no rule to this type beyond its schema.
    fn check(&self) -> Result<()> {
        Ok(())
    }
}
