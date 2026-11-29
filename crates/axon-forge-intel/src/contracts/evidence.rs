//! `IntelligenceEvidencePayload` (`intelligence-evidence-payload.schema.json`).

use serde_json::{Map, Value};

use super::common::{require_ref, EvidenceClass, ExecutionStatus, VerificationStatus};
use super::walk::{str_enum, ArrayRule, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::{ForgeError, Result};

const K: &str = "intelligence-evidence-payload";

str_enum! {
    /// What kind of observation the payload carries.
    EvidenceKind {
        Consensus => "consensus",
        Differential => "differential",
        Property => "property",
        Mutation => "mutation",
        Oracle => "oracle",
        Certificate => "certificate",
        GuardRegression => "guard_regression",
        ExactnessQualification => "exactness_qualification",
        BindingQualification => "binding_qualification",
        PathwayEquivalence => "pathway_equivalence",
    }
}

str_enum! {
    /// The claim type the payload proposes. A proposal only.
    ClaimType {
        ObservedFact => "ObservedFact",
        DerivedFact => "DerivedFact",
        StatisticalEstimate => "StatisticalEstimate",
        VerifiedProperty => "VerifiedProperty",
        ProofBackedProperty => "ProofBackedProperty",
    }
}

/// A Forge observation attached to a canonical CX-32 evidence identity. Not an
/// admission: `is_admission` is the constant `false` and is not a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelligenceEvidencePayload {
    /// Supplied by the caller; this crate never mints one.
    pub axon_evidence_ref: String,
    pub kind: EvidenceKind,
    pub subject_ref: String,
    pub evidence_class: EvidenceClass,
    pub execution_status: ExecutionStatus,
    pub verification_status: VerificationStatus,
    pub proposed_claim_type: Option<ClaimType>,
    pub oracle_ref: Option<String>,
    pub oracle_independent_of_candidate: Option<bool>,
    /// Unique items.
    pub methods: Option<Vec<String>>,
    pub coverage: Option<String>,
    pub assumptions: Option<Vec<String>>,
    pub external_execution_ref: Option<String>,
    /// Free-form object; kept as parsed.
    pub observations: Map<String, Value>,
    pub limits: Option<Vec<String>>,
}

impl IntelligenceEvidencePayload {
    fn is_classified_verdict(&self) -> bool {
        self.evidence_class.needs_independent_oracle()
            && matches!(
                self.verification_status,
                VerificationStatus::Pass | VerificationStatus::Fail
            )
    }
}

impl Contract for IntelligenceEvidencePayload {
    const KIND: ContractKind = ContractKind::IntelligenceEvidencePayload;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let observations = o.object("observations")?.map().clone();
        let out = IntelligenceEvidencePayload {
            axon_evidence_ref: o.string("axon_evidence_ref", 1)?,
            kind: o.enumeration("kind")?,
            subject_ref: o.string("subject_ref", 1)?,
            evidence_class: o.enumeration("evidence_class")?,
            execution_status: o.enumeration("execution_status")?,
            verification_status: o.enumeration("verification_status")?,
            proposed_claim_type: o.enumeration_opt("proposed_claim_type")?,
            oracle_ref: o.string_opt("oracle_ref", 0)?,
            oracle_independent_of_candidate: o.boolean_opt("oracle_independent_of_candidate")?,
            methods: o.strings_opt(
                "methods",
                ArrayRule {
                    unique: true,
                    ..ArrayRule::ANY
                },
            )?,
            coverage: o.string_opt("coverage", 0)?,
            assumptions: o.strings_opt("assumptions", ArrayRule::ANY)?,
            external_execution_ref: o.string_opt("external_execution_ref", 0)?,
            observations,
            limits: o.strings_opt("limits", ArrayRule::ANY)?,
        };
        o.const_false("is_admission")?;
        // if verification_status is PASS then execution_status is SUCCESS (I006).
        if out.verification_status == VerificationStatus::Pass
            && out.execution_status != ExecutionStatus::Success
        {
            return Err(o.refuse(
                "execution_status",
                format!(
                    "verification_status PASS requires execution_status SUCCESS, found {}",
                    out.execution_status
                ),
            ));
        }
        // if E3-E5 and PASS or FAIL then the three oracle fields are required (I007).
        if out.is_classified_verdict() {
            for key in [
                "oracle_ref",
                "oracle_independent_of_candidate",
                "external_execution_ref",
            ] {
                if !o.has(key) {
                    return Err(ForgeError::schema(
                        K,
                        o.at(key),
                        format!(
                            "missing required property `{key}`: required for a {} {}",
                            out.evidence_class, out.verification_status
                        ),
                    ));
                }
            }
        }
        o.finish()?;
        Ok(out)
    }

    fn to_value(&self) -> Value {
        Out::new()
            .put("axon_evidence_ref", self.axon_evidence_ref.as_str())
            .put("kind", self.kind)
            .put("subject_ref", self.subject_ref.as_str())
            .put("evidence_class", self.evidence_class)
            .put("execution_status", self.execution_status)
            .put("verification_status", self.verification_status)
            .opt("proposed_claim_type", self.proposed_claim_type)
            .opt("oracle_ref", self.oracle_ref.as_deref())
            .opt(
                "oracle_independent_of_candidate",
                self.oracle_independent_of_candidate,
            )
            .opt("methods", self.methods.clone())
            .opt("coverage", self.coverage.as_deref())
            .opt("assumptions", self.assumptions.clone())
            .opt(
                "external_execution_ref",
                self.external_execution_ref.as_deref(),
            )
            .put("observations", Value::Object(self.observations.clone()))
            .opt("limits", self.limits.clone())
            .put("is_admission", false)
            .done()
    }

    /// `axon_evidence_ref` is a canonical reference (I004), and an E3-E5 pass
    /// or fail names a non-empty oracle that is independent of the candidate
    /// and a non-empty external execution receipt (I007). The schema accepts an
    /// empty `oracle_ref` and `oracle_independent_of_candidate: false`.
    fn check(&self) -> Result<()> {
        require_ref(K, "$.axon_evidence_ref", &self.axon_evidence_ref)?;
        if self.is_classified_verdict() {
            let verdict = format!("{} {}", self.evidence_class, self.verification_status);
            if self.oracle_ref.as_deref().unwrap_or("").is_empty() {
                return Err(ForgeError::semantic(
                    K,
                    "$.oracle_ref",
                    format!("a {verdict} names a non-empty oracle"),
                ));
            }
            if self.oracle_independent_of_candidate != Some(true) {
                return Err(ForgeError::semantic(
                    K,
                    "$.oracle_independent_of_candidate",
                    format!("a {verdict} needs an oracle independent of the candidate"),
                ));
            }
            if self
                .external_execution_ref
                .as_deref()
                .unwrap_or("")
                .is_empty()
            {
                return Err(ForgeError::semantic(
                    K,
                    "$.external_execution_ref",
                    format!("a {verdict} names a non-empty external execution receipt"),
                ));
            }
        }
        Ok(())
    }
}
