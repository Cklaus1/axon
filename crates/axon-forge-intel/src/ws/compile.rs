//! `compile_core` and the `WeightSpaceCore` document.
//!
//! [`compile_core`] runs the whole pipeline on a [`CoreSource`] and returns a
//! [`CoreCompilation`]: the [`CoreBody`] (the bounds certificate and the two
//! lowerings) and a [`QualificationObservation`] (what the three-way
//! qualification found). Neither is a contract document and neither carries an
//! evidence identity: this crate issues none (spec section 2).
//!
//! [`core_document`] builds the `WeightSpaceCore` contract document. It needs a
//! [`CoreEvidence`] from the caller, and it refuses an observation that is not
//! exact: there is no document for a core whose lowerings and reference
//! disagree, and no `approximate` exactness to put in one (I014).
//!
//! The reference is a Rust function the caller passes. A JSON caller cannot
//! pass one, so a [`CoreRequest`] names a reference built into this crate
//! ([`ReferenceDecl`]); bracket-depth is the only one.

use serde_json::Value;

use crate::attach::Observation;
use crate::contracts::walk::{array, is_artifact_id, is_digit_string, str_enum, Obj, Out};
use crate::contracts::{
    is_ref, Backend, Contract, EvidenceClass, EvidenceKind, Exactness, ExecutionStatus, Lowering,
    ForgePrimitiveKind, ForgePrimitiveManifest, NumericProfile, VerificationStatus, WeightSpaceCore,
    WireType,
};
use crate::error::{ForgeError, Result};

use super::bounds::{certify, BoundsCertificate};
use super::circuit::{Circuit, K};
use super::example::BracketDepthReference;
use super::native::{self, NativeProgram};
use super::qualify::{qualify, Domain, Method, Qualification, SamplePlan, Verdict};
use super::sparse::{self, SparseProgram};
use super::NativeReference;

const DOCUMENT_OP: &str = "ws.core_document";

/// The `schema` constant of a core source. A crate-local document, not one of
/// the nine PKG contracts.
pub const SOURCE_SCHEMA_TAG: &str = "forge.intel.ws-core-source/1";

/// What `compile_core` compiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreSource {
    /// The circuit.
    pub circuit: Circuit,
    /// The numeric profile the sparse lowering is run in and the bounds are
    /// proved against.
    pub numeric_profile: NumericProfile,
    /// The domain the qualification speaks about. `None` is the whole declared
    /// input range.
    pub domain: Option<Domain>,
    /// The sample, required when the domain is above 2^20 points.
    pub sample: Option<SamplePlan>,
}

fn digits(o: &mut Obj<'_>, key: &'static str) -> Result<u64> {
    let text = o.pattern(key, is_digit_string, "^[0-9]+$")?;
    text.parse()
        .map_err(|_| o.refuse(key, format!("{text} does not fit 64 bits")))
}

fn read_source(o: &mut Obj<'_>) -> Result<CoreSource> {
    o.const_str("schema", SOURCE_SCHEMA_TAG)?;
    let circuit = Circuit::read(&o.at("circuit"), o.req("circuit")?)?;
    let numeric_profile = {
        let mut p = o.object("numeric_profile")?;
        let out = NumericProfile {
            dtype: p.enumeration("dtype")?,
            overflow_policy: p.enumeration("overflow_policy")?,
            max_abs_intermediate: p.pattern_opt(
                "max_abs_intermediate",
                is_digit_string,
                "^[0-9]+$",
            )?,
        };
        p.finish()?;
        out
    };
    let domain = match o.opt("domain") {
        Some(value) => Some(Domain::read(array(K, &o.at("domain"), value, 1)?)?),
        None => None,
    };
    let sample = if o.has("sample") {
        let mut s = o.object("sample")?;
        let plan = SamplePlan {
            seed: digits(&mut s, "seed")?,
            points: digits(&mut s, "points")?,
        };
        s.finish()?;
        Some(plan)
    } else {
        None
    };
    Ok(CoreSource {
        circuit,
        numeric_profile,
        domain,
        sample,
    })
}

impl CoreSource {
    /// Reads the JSON form. A shape refusal is a schema-layer error of kind
    /// `ws-core-source`.
    pub fn from_value(value: &Value) -> Result<CoreSource> {
        let mut o = Obj::new(K, "$", value)?;
        let source = read_source(&mut o)?;
        o.finish()?;
        Ok(source)
    }

    fn out(&self) -> Out {
        let profile = Out::new()
            .put("dtype", self.numeric_profile.dtype)
            .put("overflow_policy", self.numeric_profile.overflow_policy)
            .opt(
                "max_abs_intermediate",
                self.numeric_profile.max_abs_intermediate.as_deref(),
            )
            .done();
        Out::new()
            .put("schema", SOURCE_SCHEMA_TAG)
            .put("circuit", self.circuit.to_value())
            .put("numeric_profile", profile)
            .opt("domain", self.domain.as_ref().map(Domain::to_value))
            .opt(
                "sample",
                self.sample.map(|plan| {
                    Out::new()
                        .put("seed", plan.seed.to_string())
                        .put("points", plan.points.to_string())
                        .done()
                }),
            )
    }

    /// The JSON form.
    pub fn to_value(&self) -> Value {
        self.out().done()
    }
}

str_enum! {
    /// The native references built into this crate.
    ReferenceKind {
        BracketDepth => "bracket_depth",
    }
}

/// A native reference built into this crate, by name. Each is a hand-written
/// function that does not use the circuit IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceDecl {
    /// [`BracketDepthReference`] with the given maximum depth.
    BracketDepth {
        /// The declared maximum depth.
        max_depth: u32,
    },
}

impl ReferenceDecl {
    /// The function.
    pub fn function(self) -> Box<dyn NativeReference> {
        match self {
            ReferenceDecl::BracketDepth { max_depth } => {
                Box::new(BracketDepthReference { max_depth })
            }
        }
    }

    fn read(mut o: Obj<'_>) -> Result<ReferenceDecl> {
        let decl = match o.enumeration::<ReferenceKind>("kind")? {
            ReferenceKind::BracketDepth => {
                let max_depth = o.uint("max_depth", 0)?;
                ReferenceDecl::BracketDepth {
                    max_depth: u32::try_from(max_depth).map_err(|_| {
                        o.refuse("max_depth", format!("{max_depth} is above {}", u32::MAX))
                    })?,
                }
            }
        };
        o.finish()?;
        Ok(decl)
    }

    fn to_value(self) -> Value {
        match self {
            ReferenceDecl::BracketDepth { max_depth } => Out::new()
                .put("kind", ReferenceKind::BracketDepth)
                .put("max_depth", max_depth)
                .done(),
        }
    }
}

/// A [`CoreSource`] with the built-in reference to qualify against: the JSON
/// input of a core compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRequest {
    /// What to compile.
    pub source: CoreSource,
    /// The reference to qualify against.
    pub native_reference: ReferenceDecl,
}

impl CoreRequest {
    /// Reads the JSON form: a core source with a `native_reference` property.
    pub fn from_value(value: &Value) -> Result<CoreRequest> {
        let mut o = Obj::new(K, "$", value)?;
        let source = read_source(&mut o)?;
        let native_reference = ReferenceDecl::read(o.object("native_reference")?)?;
        o.finish()?;
        Ok(CoreRequest {
            source,
            native_reference,
        })
    }

    /// The JSON form.
    pub fn to_value(&self) -> Value {
        self.source
            .out()
            .put("native_reference", self.native_reference.to_value())
            .done()
    }

    /// [`compile_core`] against the named reference.
    pub fn compile(&self) -> Result<CoreCompilation> {
        compile_core(&self.source, self.native_reference.function().as_ref())
    }
}

/// What a compilation produced, apart from the verdict on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreBody {
    /// The wire types the circuit uses.
    pub wire_types: Vec<WireType>,
    /// The bounds proof. It names the circuit by its `ir_digest`.
    pub certificate: BoundsCertificate,
    /// The `native_integer` lowering (I015: always present).
    pub native_integer: NativeProgram,
    /// The `sparse_tensor` lowering, in the declared dtype.
    pub sparse_tensor: SparseProgram,
}

impl CoreBody {
    /// `sha256:` of the canonical circuit source.
    pub fn ir_digest(&self) -> &str {
        &self.certificate.ir_digest
    }

    /// The lowerings the body holds, `native_integer` first.
    pub fn lowerings(&self) -> Vec<Lowering> {
        vec![Lowering::NativeInteger, Lowering::SparseTensor]
    }

    /// The document reference of the bounds certificate.
    pub fn bounds_certificate_ref(&self) -> Result<String> {
        self.certificate.doc_ref()
    }

    /// The JSON form.
    pub fn to_value(&self) -> Value {
        Out::new()
            .put("ir_digest", self.ir_digest())
            .put(
                "wire_types",
                Value::Array(self.wire_types.iter().map(|w| (*w).into()).collect()),
            )
            .put("bounds_certificate", self.certificate.to_value())
            .put(
                "lowerings",
                Out::new()
                    .put(
                        Lowering::NativeInteger.as_str(),
                        self.native_integer.to_value(),
                    )
                    .put(
                        Lowering::SparseTensor.as_str(),
                        self.sparse_tensor.to_value(),
                    )
                    .done(),
            )
            .done()
    }
}

/// What the three-way qualification of one body found, in typed form:
/// [`core_document`] reads the verdict and the body it is about from it. It
/// is not evidence: it has no evidence identity and no execution receipt.
/// [`QualificationObservation::observation`] is the same finding as the
/// crate's shared [`Observation`], the form a payload is built from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualificationObservation {
    /// The circuit that was qualified.
    pub ir_digest: String,
    /// The document reference of the bounds certificate of the body.
    pub bounds_certificate_ref: String,
    /// The lowerings that were compared with the reference.
    pub lowerings: Vec<Lowering>,
    /// The run and its verdict.
    pub qualification: Qualification,
}

impl QualificationObservation {
    /// `PASS` when every tested point agreed, otherwise `FAIL`.
    pub fn verification_status(&self) -> VerificationStatus {
        match self.qualification.verdict {
            Verdict::Exact(_) => VerificationStatus::Pass,
            Verdict::NotExact(_) => VerificationStatus::Fail,
        }
    }

    /// E2, agreement between executions. The comparison ran in this process
    /// and carries no external execution receipt, so it is not reported in a
    /// higher class whatever the reference is (spec section 2).
    pub fn evidence_class(&self) -> EvidenceClass {
        EvidenceClass::E2
    }

    /// The exactness the run established, if any.
    pub fn exactness(&self) -> Option<Exactness> {
        self.qualification.exactness()
    }

    /// This finding as the crate's shared observation about `subject_ref`
    /// (the core candidate): kind `exactness_qualification`, class E2, the
    /// JSON form as the record. The comparison ran to its end in this
    /// process, so the execution status is `SUCCESS` whatever the verdict. A
    /// payload is built from it only by [`crate::attach::evidence_payload`],
    /// with an evidence reference the caller supplies.
    pub fn observation(&self, subject_ref: &str) -> Observation {
        let mut observation = Observation::new(
            EvidenceKind::ExactnessQualification,
            subject_ref,
            ExecutionStatus::Success,
            self.verification_status(),
        );
        observation.declared_class = self.evidence_class();
        observation.methods = vec![format!(
            "three_way_qualification:{}",
            match self.qualification.method {
                Method::Exhaustive => "exhaustive",
                Method::Sampled(_) => "sampled",
            }
        )];
        observation.coverage = Some(self.qualification.scope());
        observation.assumptions = vec![
            "the native reference is a hand-written function that does not use the circuit IR"
                .to_string(),
        ];
        if let Value::Object(details) = self.to_value() {
            observation.details = details;
        }
        observation.limits =
            vec!["in-process comparison: no isolation and no execution receipt".to_string()];
        observation
    }

    /// The JSON form.
    pub fn to_value(&self) -> Value {
        Out::new()
            .put("ir_digest", self.ir_digest.as_str())
            .put(
                "bounds_certificate_ref",
                self.bounds_certificate_ref.as_str(),
            )
            .put(
                "lowerings",
                Value::Array(self.lowerings.iter().map(|l| (*l).into()).collect()),
            )
            .put("verification_status", self.verification_status())
            .put("evidence_class", self.evidence_class())
            .put("qualification", self.qualification.to_value())
            .done()
    }
}

/// The result of [`compile_core`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreCompilation {
    /// The certificate and the lowerings.
    pub body: CoreBody,
    /// What the qualification found. Read it before using the body: a body
    /// whose observation is `FAIL` is a record of a defect.
    pub observation: QualificationObservation,
}

impl CoreCompilation {
    /// [`core_document`] over this compilation.
    pub fn document(&self, evidence: &CoreEvidence) -> Result<WeightSpaceCore> {
        core_document(&self.body, &self.observation, evidence)
    }

    /// The JSON form: `body` and `observation`.
    pub fn to_value(&self) -> Value {
        Out::new()
            .put("body", self.body.to_value())
            .put("observation", self.observation.to_value())
            .done()
    }
}

/// Compiles a core: type check, bounds proof, both lowerings, three-way
/// qualification against `reference`.
///
/// Refuses a circuit that does not type-check, a circuit the bounds pass cannot
/// prove in the declared numeric profile, and a domain or sample plan
/// [`qualify`] refuses. A disagreement between the lowerings and the reference
/// is not a refusal: it is returned as a `FAIL` observation, with the point,
/// and [`core_document`] then yields no document.
pub fn compile_core(
    source: &CoreSource,
    reference: &dyn NativeReference,
) -> Result<CoreCompilation> {
    let circuit = source.circuit.check()?;
    let certificate = certify(&circuit, &source.numeric_profile)?;
    let native_integer = native::lower(&circuit);
    let sparse_tensor = sparse::lower(&circuit, source.numeric_profile.dtype);
    let declared;
    let domain = match &source.domain {
        Some(domain) => domain,
        None => {
            declared = Domain::declared(&circuit);
            &declared
        }
    };
    let qualification = qualify(
        &native_integer,
        &sparse_tensor,
        reference,
        domain,
        source.sample,
    )?;
    let body = CoreBody {
        wire_types: circuit.wire_types(),
        certificate,
        native_integer,
        sparse_tensor,
    };
    let observation = QualificationObservation {
        ir_digest: body.ir_digest().to_string(),
        bounds_certificate_ref: body.bounds_certificate_ref()?,
        lowerings: body.lowerings(),
        qualification,
    };
    Ok(CoreCompilation { body, observation })
}

/// What the caller supplies for a `WeightSpaceCore` document. None of it is
/// produced by the compiler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreEvidence {
    /// The `id` of the core document.
    pub id: String,
    /// The `revision` of the core document.
    pub revision: String,
    /// The manifest of the ForgePrimitive the core is: kind `weight_space_core`.
    /// Its reference implementation is the native reference.
    pub manifest: ForgePrimitiveManifest,
    /// The evidence for the exactness claim: at least one canonical reference
    /// issued by the evidence owner.
    pub exactness_evidence_refs: Vec<String>,
}

impl CoreEvidence {
    /// Reads the JSON form: `id`, `revision`, `manifest` (a
    /// `ForgePrimitiveManifest` document) and `exactness_evidence_refs`. A shape
    /// refusal outside the manifest is a schema-layer error of kind
    /// `ws-core-source`.
    pub fn from_value(value: &Value) -> Result<CoreEvidence> {
        let mut o = Obj::new(K, "$", value)?;
        let evidence = CoreEvidence {
            id: o.string("id", 1)?,
            revision: o.string("revision", 1)?,
            manifest: ForgePrimitiveManifest::from_value(o.req("manifest")?)?,
            exactness_evidence_refs: o.strings("exactness_evidence_refs", Default::default())?,
        };
        o.finish()?;
        Ok(evidence)
    }
}

/// Builds the `WeightSpaceCore` document for a compiled body.
///
/// * `primitive_ref` is `<id>@<revision>` of the supplied manifest;
/// * `native_reference_ref` is that manifest's reference implementation,
///   `<id>@<revision>#<implementation_id>`;
/// * `bounds_certificate_ref` is the document reference of the certificate in
///   `body`;
/// * `exactness` and `exactness_domain` come from the observation;
/// * `numeric_profile` is the declared dtype with the proved bound.
///
/// Refuses: an observation that is not exact, or that is about another body;
/// an `id` outside the artifact-id pattern or an empty `revision`; a manifest
/// that fails its own check, is not of kind `weight_space_core`, or whose
/// reference implementation is not native code; no evidence reference, or one
/// that is not a canonical reference.
pub fn core_document(
    body: &CoreBody,
    observation: &QualificationObservation,
    evidence: &CoreEvidence,
) -> Result<WeightSpaceCore> {
    let refuse = |field: &str, reason: String| ForgeError::refused(DOCUMENT_OP, field, reason);
    let bounds_certificate_ref = body.bounds_certificate_ref()?;
    if observation.ir_digest != body.ir_digest()
        || observation.bounds_certificate_ref != bounds_certificate_ref
    {
        return Err(refuse(
            "observation",
            "the observation is about another circuit or another bounds certificate".to_string(),
        ));
    }
    let exactness = match &observation.qualification.verdict {
        Verdict::Exact(exactness) => *exactness,
        Verdict::NotExact(disagreement) => {
            return Err(refuse(
                "observation.qualification",
                format!(
                    "not exact: at point {:?} the reference gives {:?}, native_integer {:?}, \
                     sparse_tensor {:?}; a core is proved_within_domain or \
                     empirically_qualified, and this one is neither",
                    disagreement.point,
                    disagreement.reference,
                    disagreement.native_integer,
                    disagreement.sparse_tensor
                ),
            ))
        }
    };
    if !is_artifact_id(&evidence.id) {
        return Err(refuse(
            "evidence.id",
            format!(
                "{:?} does not match ^[a-z][a-z0-9_.-]{{0,127}}$",
                evidence.id
            ),
        ));
    }
    if evidence.revision.is_empty() {
        return Err(refuse(
            "evidence.revision",
            "a revision is not empty".to_string(),
        ));
    }
    let manifest = &evidence.manifest;
    manifest.check()?;
    if manifest.kind != ForgePrimitiveKind::WeightSpaceCore {
        return Err(refuse(
            "evidence.manifest.kind",
            format!(
                "a core is a ForgePrimitive of kind {}; the manifest is of kind {}",
                ForgePrimitiveKind::WeightSpaceCore,
                manifest.kind
            ),
        ));
    }
    let reference = manifest.reference_implementation().ok_or_else(|| {
        refuse(
            "evidence.manifest.reference_implementation_id",
            format!(
                "{:?} names no implementation of the manifest",
                manifest.reference_implementation_id
            ),
        )
    })?;
    if reference.backend != Backend::NativeCpu {
        return Err(refuse(
            "evidence.manifest.reference_implementation_id",
            format!(
                "the reference of a core is native code; implementation {:?} has backend {}",
                reference.implementation_id, reference.backend
            ),
        ));
    }
    if evidence.exactness_evidence_refs.is_empty() {
        return Err(refuse(
            "evidence.exactness_evidence_refs",
            "a core document names at least one evidence reference, supplied by the caller: \
             this build issues none"
                .to_string(),
        ));
    }
    for (i, reference) in evidence.exactness_evidence_refs.iter().enumerate() {
        if !is_ref(reference) {
            return Err(refuse(
                &format!("evidence.exactness_evidence_refs[{i}]"),
                format!("{reference:?} is not a canonical reference, (cl22|acf1|sha256):<64 hex>"),
            ));
        }
    }
    let primitive_ref = manifest.capability_revision().to_string();
    let document = WeightSpaceCore {
        id: evidence.id.clone(),
        revision: evidence.revision.clone(),
        native_reference_ref: format!("{primitive_ref}#{}", reference.implementation_id),
        primitive_ref,
        ir_digest: body.ir_digest().to_string(),
        wire_types: body.wire_types.clone(),
        numeric_profile: body.certificate.numeric_profile(),
        bounds_certificate_ref,
        exactness,
        exactness_domain: Some(observation.qualification.scope()),
        exactness_evidence_refs: evidence.exactness_evidence_refs.clone(),
        lowerings: body.lowerings(),
    };
    // The schema layer is the judge of what was built, not this function.
    WeightSpaceCore::from_value(&document.to_value())?;
    document.check()?;
    Ok(document)
}
