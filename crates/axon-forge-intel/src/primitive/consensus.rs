//! The consensus reducer as a ForgePrimitive: the verification engine's
//! [`reduce`] behind the ForgePrimitive interface.
//!
//! Input: an event batch in the JSON form [`EventBatch::from_value`] reads.
//! Output: the consensus state record of
//! [`crate::verify::ConsensusState::to_value`].
//!
//! The implementation is `src/verify/reduce.rs`; that file, not this wrapper,
//! is the artifact the manifest digests.

use super::{
    Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate, TypedValue,
};
use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::proc::CancelToken;
use crate::verify::{reduce, EventBatch};

/// The consensus reducer, `forge.intel.consensus_reducer@1`.
#[derive(Debug, Clone)]
pub struct ConsensusReducer(Native);

impl ConsensusReducer {
    /// `<id>@<revision>` of this ForgePrimitive.
    pub const CAPABILITY: &'static str = "forge.intel.consensus_reducer@1";
    /// The checked-in manifest.
    pub const MANIFEST_JSON: &'static str =
        include_str!("../../manifests/consensus-reducer.manifest.json");
    /// The checked-in resource model the manifest names.
    pub const RESOURCE_MODEL_JSON: &'static str =
        include_str!("../../manifests/consensus-reducer.resource-model.json");
    /// The bytes of the reducer's source file, the artifact the manifest
    /// digests.
    pub const SOURCE: &'static [u8] = include_bytes!("../verify/reduce.rs");

    /// Build it; refuses a manifest that does not describe this source.
    pub fn new() -> Result<ConsensusReducer> {
        Native::load(
            Self::CAPABILITY,
            Self::MANIFEST_JSON,
            Self::RESOURCE_MODEL_JSON,
            Self::SOURCE,
        )
        .map(ConsensusReducer)
    }

    /// The batch, when the input is one within the declared size.
    fn batch(&self, input: &TypedValue) -> Option<EventBatch> {
        let batch = EventBatch::from_value(&input.to_json()).ok()?;
        (batch.events.len() as u64 <= self.0.model.max_input_units).then_some(batch)
    }
}

impl ForgePrimitive for ConsensusReducer {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.0.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match self.batch(input) {
            Some(_) => Applicability::Applicable,
            None => Applicability::Unsupported,
        }
    }

    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate {
        self.0.estimate(self.supports(input, context))
    }

    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult {
        self.0
            .execute(self.supports(input, context), context, cancellation, || {
                let batch = self.batch(input)?;
                let state = TypedValue::from_json(&reduce(&batch).to_value()).ok()?;
                Some((state, batch.events.len() as u64))
            })
    }
}
