//! Observations, and the one rule that turns an observation into a payload.

use serde_json::{Map, Value};

use crate::contracts::{
    is_ref, Contract, EvidenceClass, EvidenceKind, ExecutionStatus, IntelligenceEvidencePayload,
    VerificationStatus,
};
use crate::error::{ForgeError, Result};

/// What an engine saw. A crate-local record: it has no evidence identity and
/// is not a contract document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation {
    /// The kind of observation.
    pub kind: EvidenceKind,
    /// What was observed: a candidate reference.
    pub subject_ref: String,
    /// The class the producing check declares. The class a payload reports is
    /// [`Observation::evidence_class`].
    pub declared_class: EvidenceClass,
    /// How the execution ended.
    pub execution_status: ExecutionStatus,
    /// What the check established.
    pub verification_status: VerificationStatus,
    /// The oracle the caller supplied, if any.
    pub oracle_ref: Option<String>,
    /// Whether the caller declared that oracle independent of the candidate.
    pub oracle_independent_of_candidate: Option<bool>,
    /// The execution receipt the caller's seam issued, if any.
    pub external_execution_ref: Option<String>,
    /// The method identities behind the observation.
    pub methods: Vec<String>,
    /// What the observation covers.
    pub coverage: Option<String>,
    /// The assumptions it rests on.
    pub assumptions: Vec<String>,
    /// The free-form record.
    pub details: Map<String, Value>,
    /// Known limits of the observation.
    pub limits: Vec<String>,
}

impl Observation {
    /// What a declared class of E3-E5 still lacks, or `None`.
    fn missing_for_declared_class(&self) -> Option<&'static str> {
        if !self.declared_class.needs_independent_oracle() {
            return None;
        }
        if self.oracle_ref.as_deref().unwrap_or("").is_empty() {
            Some("no caller-supplied oracle reference")
        } else if self.oracle_independent_of_candidate != Some(true) {
            Some("the oracle is not declared independent of the candidate")
        } else if self
            .external_execution_ref
            .as_deref()
            .unwrap_or("")
            .is_empty()
        {
            Some("no external execution receipt")
        } else {
            None
        }
    }

    /// The class a payload built from this observation reports.
    ///
    /// A declared class of E3, E4 or E5 is kept only when the observation
    /// carries a caller-supplied oracle reference, declared independent of the
    /// candidate, and an external execution receipt. Without all three it is
    /// reported as E2: a check run by this crate's own process carries no
    /// receipt (spec section 2, I007). Classes are labels; this is a rule
    /// about three named classes, not a comparison.
    pub fn evidence_class(&self) -> EvidenceClass {
        match self.missing_for_declared_class() {
            Some(_) => EvidenceClass::E2,
            None => self.declared_class,
        }
    }

    /// Build the payload for this observation under the caller's evidence
    /// identity.
    ///
    /// Refuses an `axon_evidence_ref` that is not a canonical reference (this
    /// crate never mints one), an empty subject and a `PASS` on an execution
    /// that did not succeed. The result has passed both contract layers.
    pub fn payload(&self, axon_evidence_ref: &str) -> Result<IntelligenceEvidencePayload> {
        const OP: &str = "verify.payload";
        if !is_ref(axon_evidence_ref) {
            return Err(ForgeError::refused(
                OP,
                "axon_evidence_ref",
                format!(
                    "{axon_evidence_ref:?} is not a canonical reference; the caller supplies the \
                     evidence identity"
                ),
            ));
        }
        if self.subject_ref.is_empty() {
            return Err(ForgeError::refused(OP, "subject_ref", "empty"));
        }
        if self.verification_status == VerificationStatus::Pass
            && self.execution_status != ExecutionStatus::Success
        {
            return Err(ForgeError::refused(
                OP,
                "verification_status",
                format!("PASS on an execution that ended {}", self.execution_status),
            ));
        }
        let mut limits = self.limits.clone();
        if let Some(missing) = self.missing_for_declared_class() {
            limits.push(format!(
                "declared {}, reported as E2: {missing}",
                self.declared_class
            ));
        }
        let mut methods: Vec<String> = Vec::with_capacity(self.methods.len());
        for method in &self.methods {
            if !methods.contains(method) {
                methods.push(method.clone());
            }
        }
        let payload = IntelligenceEvidencePayload {
            axon_evidence_ref: axon_evidence_ref.to_string(),
            kind: self.kind,
            subject_ref: self.subject_ref.clone(),
            evidence_class: self.evidence_class(),
            execution_status: self.execution_status,
            verification_status: self.verification_status,
            proposed_claim_type: None,
            oracle_ref: self.oracle_ref.clone(),
            oracle_independent_of_candidate: self.oracle_independent_of_candidate,
            methods: (!methods.is_empty()).then_some(methods),
            coverage: self.coverage.clone(),
            assumptions: (!self.assumptions.is_empty()).then(|| self.assumptions.clone()),
            external_execution_ref: self.external_execution_ref.clone(),
            observations: self.details.clone(),
            limits: (!limits.is_empty()).then_some(limits),
        };
        payload.canonical_bytes()?;
        payload.check()?;
        Ok(payload)
    }
}
