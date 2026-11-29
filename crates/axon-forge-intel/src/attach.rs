//! Canonical attachment (FI-4): builders for the evidence payload and the experiment profile.
//!
//! Forge facts are attached to objects other owners hold: a CX-32 evidence
//! identity (`axon_evidence_ref`, a canonical [`Ref`]) and a CX-33 experiment
//! (`axon_experiment_ref`, the single string `<experiment_id>@<plan_ref>` that
//! `axon-loop plan` prints as two values). This module mints neither. It
//! builds a document only around a reference the caller supplies, and refuses
//! when that reference is missing or malformed (I004, I008).
//!
//! Nothing here writes into the `axon-loop` store or runs a process: the
//! functions are pure. A refusal is a [`ForgeError::Refused`] naming the
//! offending field; it leaves no partial output and the next valid call
//! succeeds.

use serde_json::{Map, Value};

use crate::contracts::{
    is_ref, is_task_id, Contract, EvidenceClass, EvidenceKind, ExecutionStatus, ExperimentRef,
    IntelligenceEvidencePayload, IntelligenceExperimentProfile, MutationClass, Ref,
    VerificationStatus, DIRECT_NATIVE,
};
use crate::error::{ForgeError, Result};

const EVIDENCE_OP: &str = "attach.evidence_payload";
const EXPERIMENT_OP: &str = "attach.experiment_profile";
const EXPERIMENT_REF_OP: &str = "attach.experiment_ref";

/// What an engine saw. A crate-local record: it has no evidence identity and
/// is not a contract document. It is the one observation type of the crate:
/// the verification engine, Guard and the weight-space qualification all
/// report through it, and [`evidence_payload`] is the only way one becomes a
/// payload.
///
/// An engine of this crate fills it from its own run and hands it out through
/// [`Observation::capped`]. The three oracle fields and
/// `execution_hardware_isolated` are what a caller adds when the check ran
/// through a seam that issued an execution receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation {
    /// The kind of observation.
    pub kind: EvidenceKind,
    /// What was observed: a candidate reference, non-empty.
    pub subject_ref: String,
    /// The class the observation declares. E3, E4 and E5 stand only on the
    /// three oracle fields and `execution_hardware_isolated` below:
    /// [`evidence_payload`] refuses them otherwise, and
    /// [`Observation::capped`] lowers them to E2.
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
    /// Whether the caller states that the execution behind
    /// `external_execution_ref` was hardware-isolated. `false` when it was
    /// not, and when nobody said. A receipt from a seam that isolates nothing
    /// does not carry a class above E2. This is the crate's record only: the
    /// payload schema has no property for it, so it is not written into a
    /// payload.
    pub execution_hardware_isolated: bool,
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
    /// An observation of `kind` about `subject_ref` with the given statuses,
    /// class E2 (agreement between executions), not hardware-isolated, and
    /// nothing else.
    pub fn new(
        kind: EvidenceKind,
        subject_ref: impl Into<String>,
        execution_status: ExecutionStatus,
        verification_status: VerificationStatus,
    ) -> Self {
        Observation {
            kind,
            subject_ref: subject_ref.into(),
            declared_class: EvidenceClass::E2,
            execution_status,
            verification_status,
            oracle_ref: None,
            oracle_independent_of_candidate: None,
            external_execution_ref: None,
            execution_hardware_isolated: false,
            methods: Vec::new(),
            coverage: None,
            assumptions: Vec::new(),
            details: Map::new(),
            limits: Vec::new(),
        }
    }

    /// The same observation as a caller-classified one: class `class` with the
    /// oracle and the execution receipt the caller holds, and the caller's
    /// statement of whether that execution was hardware-isolated.
    pub fn classified(
        mut self,
        class: EvidenceClass,
        oracle_ref: impl Into<String>,
        oracle_independent_of_candidate: bool,
        external_execution_ref: impl Into<String>,
        execution_hardware_isolated: bool,
    ) -> Self {
        self.declared_class = class;
        self.oracle_ref = Some(oracle_ref.into());
        self.oracle_independent_of_candidate = Some(oracle_independent_of_candidate);
        self.external_execution_ref = Some(external_execution_ref.into());
        self.execution_hardware_isolated = execution_hardware_isolated;
        self
    }

    /// What the declared class lacks, as the field at fault and the reason,
    /// or `None` when the class stands. The one statement of the rule of spec
    /// section 2 (I007): a class of E3, E4 or E5 needs a non-empty
    /// caller-supplied `oracle_ref` and `external_execution_ref`, the
    /// caller's statement that the execution behind that receipt was
    /// hardware-isolated, and, for a `PASS` or a `FAIL`, the oracle declared
    /// independent of the candidate. Classes are labels; this is a rule about
    /// three named classes, not a comparison.
    fn class_gap(&self) -> Option<(&'static str, String)> {
        let class = self.declared_class;
        if !class.needs_independent_oracle() {
            return None;
        }
        if self.oracle_ref.as_deref().unwrap_or("").is_empty() {
            return Some((
                "oracle_ref",
                format!("class {class} needs a caller-supplied oracle reference"),
            ));
        }
        if self
            .external_execution_ref
            .as_deref()
            .unwrap_or("")
            .is_empty()
        {
            return Some((
                "external_execution_ref",
                format!(
                    "class {class} needs a caller-supplied execution receipt; a check run by \
                     this crate's own child process has none and is at most E2"
                ),
            ));
        }
        if !self.execution_hardware_isolated {
            return Some((
                "execution_hardware_isolated",
                format!(
                    "class {class} needs an execution the caller states was hardware-isolated; \
                     a receipt from a non-isolated execution is at most E2"
                ),
            ));
        }
        let verdict = matches!(
            self.verification_status,
            VerificationStatus::Pass | VerificationStatus::Fail
        );
        if verdict && self.oracle_independent_of_candidate != Some(true) {
            return Some((
                "oracle_independent_of_candidate",
                format!(
                    "a {class} {} needs an oracle declared independent of the candidate",
                    self.verification_status
                ),
            ));
        }
        None
    }

    /// The observation an engine hands out for a check it ran itself: a
    /// declared class of E3, E4 or E5 that does not stand on the caller's
    /// references is lowered to E2, and the lowering is recorded in `limits`.
    /// A check run by this crate's own process carries no receipt, and a
    /// receipt from a non-isolated execution does not count, so either
    /// observation is at most E2 (spec section 2). An observation whose class
    /// stands is returned unchanged.
    pub fn capped(mut self) -> Self {
        if let Some((field, reason)) = self.class_gap() {
            self.limits.push(format!(
                "declared {}, reported as E2: {field}: {reason}",
                self.declared_class
            ));
            self.declared_class = EvidenceClass::E2;
        }
        self
    }
}

fn evidence_refusal(field: &str, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(EVIDENCE_OP, field, reason)
}

/// Refuse an absent or malformed canonical reference.
fn canonical_ref(operation: &'static str, field: &str, value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(ForgeError::refused(
            operation,
            field,
            "missing: the caller supplies this reference, it is never minted here",
        ));
    }
    if !is_ref(value) {
        return Err(ForgeError::refused(
            operation,
            field,
            format!("{value:?} is not `<cl22|acf1|sha256>:<64 lowercase hex>`"),
        ));
    }
    Ok(())
}

/// Build the `IntelligenceEvidencePayload` for `observation` under the
/// evidence identity the caller supplies.
///
/// Refuses, naming the field:
///
/// * `axon_evidence_ref` empty or not a canonical [`Ref`] (I004);
/// * an empty `subject_ref`;
/// * a `PASS` on an execution that did not end `SUCCESS` (I006);
/// * a class of E3, E4 or E5 without a non-empty caller-supplied `oracle_ref`
///   and `external_execution_ref`, and, for a `PASS` or `FAIL`, without the
///   oracle declared independent of the candidate (I007). A check this crate
///   ran in its own child process has no receipt, so its observation is at
///   most E2.
///
/// The result has passed both contract layers.
pub fn evidence_payload(
    observation: &Observation,
    axon_evidence_ref: &str,
) -> Result<IntelligenceEvidencePayload> {
    canonical_ref(EVIDENCE_OP, "axon_evidence_ref", axon_evidence_ref)?;
    if observation.subject_ref.is_empty() {
        return Err(evidence_refusal("subject_ref", "empty"));
    }
    if observation.verification_status == VerificationStatus::Pass
        && observation.execution_status != ExecutionStatus::Success
    {
        return Err(evidence_refusal(
            "verification_status",
            format!(
                "PASS on an execution that ended {}",
                observation.execution_status
            ),
        ));
    }
    if let Some((field, reason)) = observation.class_gap() {
        return Err(evidence_refusal(field, reason));
    }
    let mut methods: Vec<String> = Vec::with_capacity(observation.methods.len());
    for method in &observation.methods {
        if !methods.contains(method) {
            methods.push(method.clone());
        }
    }
    let payload = IntelligenceEvidencePayload {
        axon_evidence_ref: axon_evidence_ref.to_string(),
        kind: observation.kind,
        subject_ref: observation.subject_ref.clone(),
        evidence_class: observation.declared_class,
        execution_status: observation.execution_status,
        verification_status: observation.verification_status,
        proposed_claim_type: None,
        oracle_ref: observation.oracle_ref.clone(),
        oracle_independent_of_candidate: observation.oracle_independent_of_candidate,
        methods: (!methods.is_empty()).then_some(methods),
        coverage: observation.coverage.clone(),
        assumptions: (!observation.assumptions.is_empty()).then(|| observation.assumptions.clone()),
        external_execution_ref: observation.external_execution_ref.clone(),
        observations: observation.details.clone(),
        limits: (!observation.limits.is_empty()).then(|| observation.limits.clone()),
    };
    // Both layers: the schema walk over what would be written, then the
    // semantic rules.
    payload.canonical_bytes()?;
    payload.check()?;
    Ok(payload)
}

/// The Forge facts about one candidate that an experiment profile carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExperimentCandidate {
    /// The candidate under test, non-empty.
    pub candidate_ref: String,
    /// What it is compared against, non-empty.
    pub incumbent_ref: String,
    /// What kind of change the candidate is.
    pub mutation_class: MutationClass,
    /// The invariants no arm may break, at least one.
    pub hard_invariants: Vec<String>,
    /// The baseline arms. Must contain [`DIRECT_NATIVE`] (I009).
    pub baselines: Vec<String>,
    /// The workload, if named.
    pub workload_ref: Option<String>,
    /// The obligations every arm satisfies, if named.
    pub obligation_refs: Option<Vec<String>>,
    /// The strategy profile in force, if any.
    pub strategy_ref: Option<String>,
}

/// The canonical experiment reference for the two values `axon-loop plan`
/// prints. Refuses an `experiment_id` outside the task-id charset and a
/// `plan_ref` that is not a `cl22:` reference.
pub fn experiment_ref(experiment_id: &str, plan_ref: &str) -> Result<ExperimentRef> {
    if !is_task_id(experiment_id) {
        return Err(ForgeError::refused(
            EXPERIMENT_REF_OP,
            "experiment_id",
            format!("{experiment_id:?} is not `[A-Za-z0-9][A-Za-z0-9._:-]{{0,127}}`"),
        ));
    }
    canonical_ref(EXPERIMENT_REF_OP, "plan_ref", plan_ref)?;
    if Ref::parse(plan_ref).is_none_or(|r| r.scheme() != "cl22") {
        return Err(ForgeError::refused(
            EXPERIMENT_REF_OP,
            "plan_ref",
            format!("{plan_ref:?} is not a `cl22:` plan digest"),
        ));
    }
    ExperimentRef::from_parts(experiment_id, plan_ref).ok_or_else(|| {
        ForgeError::refused(EXPERIMENT_REF_OP, "plan_ref", "not a canonical experiment")
    })
}

/// The canonical experiment reference read from the JSON object an
/// `axon-loop plan` verb prints (`experiment_id` and `plan_ref`; other
/// properties are ignored). The text is read; nothing is looked up.
pub fn experiment_ref_from_plan_output(json: &str) -> Result<ExperimentRef> {
    let value = axon_canonical::parse_value(json)?;
    let field = |name: &str| -> Result<&str> {
        value.get(name).and_then(Value::as_str).ok_or_else(|| {
            ForgeError::refused(
                EXPERIMENT_REF_OP,
                name,
                "missing from the plan output, or not a string",
            )
        })
    };
    experiment_ref(field("experiment_id")?, field("plan_ref")?)
}

fn experiment_refusal(field: &str, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(EXPERIMENT_OP, field, reason)
}

/// Build the `IntelligenceExperimentProfile` for `candidate` under the
/// canonical experiment the caller names (API `forge.intel.experiment_profile`).
///
/// Refuses, naming the field:
///
/// * `axon_experiment_ref` empty, or not `<experiment_id>@<cl22 plan_ref>`
///   (I008);
/// * `baselines` without [`DIRECT_NATIVE`]: the direct native implementation
///   is a mandatory baseline (I009). The PKG schema requires it of every
///   profile, so the refusal does not depend on the capability's determinism;
/// * an empty `candidate_ref`, `incumbent_ref` or `hard_invariants`.
///
/// The result has passed both contract layers. Forge does not own the
/// experiment and nothing is written to its store.
pub fn experiment_profile(
    candidate: &ExperimentCandidate,
    axon_experiment_ref: &str,
) -> Result<IntelligenceExperimentProfile> {
    if axon_experiment_ref.is_empty() {
        return Err(experiment_refusal(
            "axon_experiment_ref",
            "missing: the caller names the canonical experiment",
        ));
    }
    if ExperimentRef::parse(axon_experiment_ref).is_none() {
        return Err(experiment_refusal(
            "axon_experiment_ref",
            format!("{axon_experiment_ref:?} is not `<experiment_id>@cl22:<64 lowercase hex>`"),
        ));
    }
    if candidate.candidate_ref.is_empty() {
        return Err(experiment_refusal("candidate_ref", "empty"));
    }
    if candidate.incumbent_ref.is_empty() {
        return Err(experiment_refusal("incumbent_ref", "empty"));
    }
    if candidate.hard_invariants.is_empty() {
        return Err(experiment_refusal(
            "hard_invariants",
            "at least one hard invariant is required",
        ));
    }
    if !candidate.baselines.iter().any(|b| b == DIRECT_NATIVE) {
        return Err(experiment_refusal(
            "baselines",
            format!(
                "the direct native implementation (`{DIRECT_NATIVE}`) is a mandatory baseline, \
                 found {:?}",
                candidate.baselines
            ),
        ));
    }
    let profile = IntelligenceExperimentProfile {
        axon_experiment_ref: axon_experiment_ref.to_string(),
        candidate_ref: candidate.candidate_ref.clone(),
        incumbent_ref: candidate.incumbent_ref.clone(),
        mutation_class: candidate.mutation_class,
        hard_invariants: candidate.hard_invariants.clone(),
        baselines: candidate.baselines.clone(),
        workload_ref: candidate.workload_ref.clone(),
        obligation_refs: candidate.obligation_refs.clone(),
        strategy_ref: candidate.strategy_ref.clone(),
    };
    profile.canonical_bytes()?;
    profile.check()?;
    Ok(profile)
}
