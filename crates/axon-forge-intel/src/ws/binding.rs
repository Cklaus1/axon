//! `fit_binding`, as its refusal rule only (spec row FI-94).
//!
//! Fitting a binding reads a host model's activations and writes into its
//! residual stream. This build has no host, so [`fit_binding`] never returns a
//! binding. What it does decide is the one thing that needs no host: whether
//! the runtime's capability projection rules the binding out. A needed
//! operation that the projection reports as `unsupported` or `unknown` is a
//! refusal that names the operation; otherwise the answer is "host required".
//!
//! Which operations a binding needs is the table of
//! `PKG/profiles/intelligence/architecture/runtime-seam.md`: `activation_read`
//! for binding readers, `residual_write` for binding writers. A binding whose
//! writer is `none` writes nothing and does not need the second.

use crate::contracts::{
    ReaderKind, RuntimeSeamCapabilities, SeamOperations, Support, WeightSpaceBinding, WriterKind,
};
use crate::error::{ForgeError, Result};

const OP: &str = "ws.fit_binding";

/// A runtime operation a binding can need. The names are the property names
/// of the capability projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeededOperation {
    /// `activation_read`: the reader.
    ActivationRead,
    /// `residual_write`: the writer.
    ResidualWrite,
}

impl NeededOperation {
    /// The property name in `RuntimeSeamCapabilities.operations`.
    pub fn as_str(self) -> &'static str {
        match self {
            NeededOperation::ActivationRead => "activation_read",
            NeededOperation::ResidualWrite => "residual_write",
        }
    }

    /// What the projection reports for the operation.
    pub fn support(self, operations: &SeamOperations) -> Support {
        match self {
            NeededOperation::ActivationRead => operations.activation_read,
            NeededOperation::ResidualWrite => operations.residual_write,
        }
    }
}

/// The operations a binding with this reader and writer needs, reader first.
/// Every reader kind reads the host; every writer kind but `none` writes to it.
pub fn needed_operations(_reader: ReaderKind, writer: WriterKind) -> Vec<NeededOperation> {
    match writer {
        WriterKind::None => vec![NeededOperation::ActivationRead],
        WriterKind::FinalNormDirection
        | WriterKind::ConstrainedTokenSelection
        | WriterKind::LatentReplace => vec![
            NeededOperation::ActivationRead,
            NeededOperation::ResidualWrite,
        ],
    }
}

/// The refusal rule of `forge.intel.ws.fit_binding`. It never returns a
/// binding.
///
/// * [`ForgeError::Refused`] when `capabilities` reports a needed operation as
///   `unsupported` or `unknown`; `field` is
///   `capabilities.operations.<operation>`. The first such operation, reader
///   first.
/// * [`ForgeError::HostRequired`] otherwise: the projection does not rule the
///   binding out, and fitting it needs the host.
///
/// `core_ref` and `host_ref` are the references of the PKG signature. They are
/// carried into the messages and not resolved.
pub fn fit_binding(
    core_ref: &str,
    host_ref: &str,
    reader: ReaderKind,
    writer: WriterKind,
    capabilities: &RuntimeSeamCapabilities,
) -> Result<WeightSpaceBinding> {
    for operation in needed_operations(reader, writer) {
        let support = operation.support(&capabilities.operations);
        if !support.usable_for_protected_work() {
            return Err(ForgeError::refused(
                OP,
                format!("capabilities.operations.{}", operation.as_str()),
                format!(
                    "runtime {} at {} reports {} as {support}; a binding with a {reader} reader \
                     and a {writer} writer needs it, and unknown is treated as unsupported",
                    capabilities.runtime,
                    capabilities.runtime_revision,
                    operation.as_str()
                ),
            ));
        }
    }
    Err(ForgeError::host_required(
        OP,
        format!(
            "fitting a binding of core {core_ref} to host {host_ref} needs the host model's \
             activations and a device, which this build does not have (FI-94)"
        ),
    ))
}
