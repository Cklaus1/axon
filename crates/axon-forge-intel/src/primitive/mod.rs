//! ForgePrimitive interface and the native Forge Primitives (FI-2).
//!
//! A ForgePrimitive is a non-neural capability behind the logical interface of
//! PKG `architecture/forge-primitive-abi.md`: [`ForgePrimitive::manifest`],
//! [`ForgePrimitive::supports`], [`ForgePrimitive::estimate`] and
//! [`ForgePrimitive::execute`]. There is no `verify` method: a capability never
//! certifies itself, and `SUCCESS` means only that the implementation
//! returned.
//!
//! [`Table`] maps `id@revision` to the implementations compiled into this
//! build. It is a lookup table fixed at build time, not a capability
//! registry: nothing can be added to it at run time and being in it grants
//! nothing.
//!
//! Each ForgePrimitive's manifest is a checked-in JSON file under the crate's
//! `manifests/` directory. Its `artifact_digest` is the `sha256:` of the
//! implementation's source file, which is embedded in the build; a manifest
//! that does not match the code it is built with is refused when the table is
//! built.

mod calculator;
pub mod compile;
pub mod compile_v3;
pub mod v4;
pub mod v5;
mod consensus;
mod diff_compare;
mod equivalence;
mod fuzz_gen;
mod normalizer;
mod perf_bench;
pub mod router;
mod smt_solver;
mod static_check;
mod value;
pub mod wasm;
pub mod witness;

use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::contracts::walk::{str_enum, Obj, Out};
use crate::contracts::{CapabilityRevision, Contract, ExecutionStatus, ForgePrimitiveManifest};
use crate::error::{ForgeError, Result};
use crate::proc::CancelToken;

pub use calculator::{ExactCalculator, ExactRational};
pub use compile::{compile_expr_to_wasm, synthesize_wasm_primitive, SynthesisSpec, SynthesizedPrimitive};
pub use compile_v3::{
    compile_program_to_wasm, mine_primitive_candidates, prove_domain_equivalence,
    synthesize_imperative_wasm_primitive, ImperativeSynthesisSpec, ImperativeSynthesizedPrimitive,
    ImperativeTestCase, MinedPrimitiveCandidate, TraceObservation,
};
pub use v4::{
    compile_python_v4, execute_skill_graph, prove_symbolic_equivalence, transpile_python_to_axon_ir,
    DualCompiledPrimitiveV4, SkillGraph, SkillGraphNode, SkillGraphResult, TranspiledPython,
};
pub use v5::{
    emit_simd_and_cuda_batch_kernel, superoptimize_skill_graph, verify_federated_bundle,
    AlgebraicNode, CalibratedSurrogate, FederatedSkillBundle, HardwareKernelArtifact,
    SuperoptimizedGraph, SurrogateOutcome,
};
pub use consensus::ConsensusReducer;
pub use diff_compare::{CandidateSnapshot, DifferentialComparator};
pub use equivalence::ExactEquivalenceChecker;
pub use fuzz_gen::PropertyFuzzGenerator;
pub use normalizer::AnswerNormalizer;
pub use perf_bench::PerfBenchOracle;
pub use router::{InterceptionHit, PrimitiveRouter};
pub use smt_solver::ConstraintSolver;
pub use static_check::StaticInvariantChecker;
pub use value::TypedValue;
pub use wasm::{
    MicroVmPluginSpec, WasmModule, WasmPluginPrimitive, WasmTrap, DEFAULT_WASM_MAX_MEMORY_BYTES,
    DEFAULT_WASM_MAX_STEPS,
};
pub use witness::{build_builtin_witness, verify_witness, ProofWitness};

str_enum! {
    /// The answer types the normalizer and the equivalence checker declare.
    AnswerType {
        Integer => "integer",
        Decimal => "decimal",
        Rational => "rational",
        Boolean => "boolean",
        Text => "text",
    }
}

str_enum! {
    /// The answer of an applicability guard.
    Applicability {
        Applicable => "applicable",
        Unsupported => "unsupported",
        Unknown => "unknown",
    }
}

/// One declared worst-case quantity, or the reason none is declared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bound {
    /// The declared worst case.
    Declared(u64),
    /// Nothing is declared. Never to be read as zero.
    Undeclared {
        /// Why.
        reason: String,
    },
}

impl Bound {
    fn undeclared(reason: &str) -> Bound {
        Bound::Undeclared {
            reason: reason.to_string(),
        }
    }

    /// The declared value, if any.
    pub fn declared(&self) -> Option<u64> {
        match self {
            Bound::Declared(n) => Some(*n),
            Bound::Undeclared { .. } => None,
        }
    }

    fn to_value(&self) -> Value {
        match self {
            Bound::Declared(n) => Out::new().put("value", *n).done(),
            Bound::Undeclared { reason } => Out::new()
                .put("value", Value::Null)
                .put("unknown_reason", reason.as_str())
                .done(),
        }
    }
}

/// What a ForgePrimitive declares it may use on an input. A declaration read
/// from the resource model the manifest names; nothing is measured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceEstimate {
    /// Worst-case steps, in the unit the resource model states.
    pub worst_case_steps: Bound,
    /// Worst-case bytes of output and working copies.
    pub worst_case_bytes: Bound,
}

impl ResourceEstimate {
    fn undeclared(reason: &str) -> ResourceEstimate {
        ResourceEstimate {
            worst_case_steps: Bound::undeclared(reason),
            worst_case_bytes: Bound::undeclared(reason),
        }
    }

    /// The estimate as a JSON record: each quantity is `{"value": n}` or
    /// `{"value": null, "unknown_reason": ...}`.
    pub fn to_value(&self) -> Value {
        Out::new()
            .put("worst_case_steps", self.worst_case_steps.to_value())
            .put("worst_case_bytes", self.worst_case_bytes.to_value())
            .done()
    }
}

/// The resource model a manifest names with `resource_model_ref`: a
/// checked-in JSON document of this crate (not a PKG contract).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceModel {
    /// The capability the model belongs to, `<id>@<revision>`.
    pub capability: String,
    /// What one input unit is.
    pub input_unit: String,
    /// The largest input the capability supports, in input units.
    pub max_input_units: u64,
    /// What one step is.
    pub step_unit: String,
    /// Worst-case steps over every supported input, when declared.
    pub worst_case_steps: Option<u64>,
    /// Worst-case bytes over every supported input, when declared.
    pub worst_case_bytes: Option<u64>,
}

/// The `schema` constant of a resource model document.
pub const RESOURCE_MODEL_SCHEMA: &str = "axon-forge-intel.resource-model/1";

impl ResourceModel {
    /// Read a resource model from strict JSON text. The object is closed.
    pub fn parse(json: &str) -> Result<ResourceModel> {
        let value = axon_canonical::parse_value(json)?;
        let mut o = Obj::new("resource-model", "$", &value)?;
        o.const_str("schema", RESOURCE_MODEL_SCHEMA)?;
        let out = ResourceModel {
            capability: o.string("capability", 1)?,
            input_unit: o.string("input_unit", 1)?,
            max_input_units: o.uint("max_input_units", 1)?,
            step_unit: o.string("step_unit", 1)?,
            worst_case_steps: o.uint_opt("worst_case_steps", 0)?,
            worst_case_bytes: o.uint_opt("worst_case_bytes", 0)?,
        };
        o.finish()?;
        Ok(out)
    }

    /// The declared estimate for a supported input.
    fn estimate(&self) -> ResourceEstimate {
        let bound = |declared: Option<u64>, what: &str| match declared {
            Some(n) => Bound::Declared(n),
            None => Bound::Undeclared {
                reason: format!("the resource model declares no worst-case {what}"),
            },
        };
        ResourceEstimate {
            worst_case_steps: bound(self.worst_case_steps, "steps"),
            worst_case_bytes: bound(self.worst_case_bytes, "bytes"),
        }
    }
}

/// The estimate a manifest and its resource model declare for an input whose
/// applicability is `applicability`.
///
/// Every quantity is undeclared, with the reason, when the manifest names no
/// resource model, when none was supplied, or when the input is outside the
/// declared domain.
pub fn declared_estimate(
    manifest: &ForgePrimitiveManifest,
    model: Option<&ResourceModel>,
    applicability: Applicability,
) -> ResourceEstimate {
    if manifest.resource_model_ref.is_none() {
        return ResourceEstimate::undeclared("the manifest names no resource model");
    }
    let Some(model) = model else {
        return ResourceEstimate::undeclared("the resource model the manifest names is not held");
    };
    match applicability {
        Applicability::Applicable => model.estimate(),
        Applicability::Unsupported | Applicability::Unknown => ResourceEstimate::undeclared(
            "the input is outside the domain the resource model covers",
        ),
    }
}

/// The context of one call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Context {
    /// The instant after which `execute` returns `TIMEOUT`.
    pub deadline: Instant,
    /// The implementation to run; `None` selects the reference
    /// implementation.
    pub implementation_id: Option<String>,
}

impl Context {
    /// A context whose deadline is `limit` from now, on the reference
    /// implementation.
    pub fn within(limit: Duration) -> Context {
        Context::until(Instant::now() + limit)
    }

    /// A context with an absolute deadline, on the reference implementation.
    pub fn until(deadline: Instant) -> Context {
        Context {
            deadline,
            implementation_id: None,
        }
    }
}

/// What one `execute` call returned.
///
/// `output` is present exactly when `status` is `SUCCESS`: no other status
/// carries a partial answer. `SUCCESS` says the implementation returned; it
/// says nothing about whether the output is correct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionResult {
    /// How the execution ended.
    pub status: ExecutionStatus,
    /// The output, on `SUCCESS` only.
    pub output: Option<TypedValue>,
    /// The capability that ran.
    pub capability: CapabilityRevision,
    /// The implementation that ran, or was asked for.
    pub implementation_id: String,
    /// Steps used, in the unit of the resource model. Zero unless `SUCCESS`.
    pub steps_used: u64,
    /// The seed, for a stochastic capability. The native Forge Primitives are
    /// exact and have none.
    pub seed: Option<u64>,
    /// The execution receipt, when the run was isolated. An in-process call
    /// is not, and this crate never creates one.
    pub execution_receipt_ref: Option<String>,
    /// Optional proof-carrying witness independently checkable via [`verify_witness`].
    pub witness: Option<ProofWitness>,
    /// Why the status is not `SUCCESS`.
    pub reason: Option<String>,
}

impl ExecutionResult {
    /// The result as a JSON record.
    pub fn to_value(&self) -> Value {
        let mut out = Out::new()
            .put("status", self.status)
            .put(
                "output",
                self.output
                    .as_ref()
                    .map_or(Value::Null, TypedValue::to_json),
            )
            .put("capability", self.capability.to_string())
            .put("implementation_id", self.implementation_id.as_str())
            .put("steps_used", self.steps_used)
            .put("seed", self.seed.map_or(Value::Null, Value::from))
            .put(
                "execution_receipt_ref",
                self.execution_receipt_ref
                    .as_deref()
                    .map_or(Value::Null, Value::from),
            )
            .put(
                "reason",
                self.reason.as_deref().map_or(Value::Null, Value::from),
            );
        if let Some(w) = &self.witness {
            out = out.put("witness", w.to_value());
        }
        out.done()
    }
}

/// The logical interface of a ForgePrimitive.
pub trait ForgePrimitive {
    /// The manifest this implementation was built against.
    fn manifest(&self) -> &ForgePrimitiveManifest;

    /// The applicability guard. `Unsupported`: the input is outside what the
    /// capability handles. `Unknown`: the capability cannot tell, for example
    /// because the input names a type this revision does not declare.
    fn supports(&self, input: &TypedValue, context: &Context) -> Applicability;

    /// The declared worst case for `input`.
    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate;

    /// Run the capability. An input the guard does not answer `Applicable`
    /// for ends `UNSUPPORTED` without output; a cancelled token ends
    /// `CANCELLED`; a passed deadline ends `TIMEOUT`.
    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult;
}

/// `sha256:<hex>` of an implementation's source bytes: the `artifact_digest`
/// of an in-process implementation.
pub fn source_digest(source: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(source))
}

/// The parts every native ForgePrimitive holds: its manifest, its resource
/// model, and the shared `execute` protocol.
#[derive(Debug, Clone)]
struct Native {
    manifest: ForgePrimitiveManifest,
    model: ResourceModel,
    capability: CapabilityRevision,
}

impl Native {
    /// Read the embedded manifest and resource model and refuse a manifest
    /// that does not describe this build: another `id@revision`, a failed
    /// contract layer, or an `artifact_digest` that is not the digest of
    /// `source`.
    fn load(
        expected: &str,
        manifest_json: &str,
        model_json: &str,
        source: &[u8],
    ) -> Result<Native> {
        const OP: &str = "primitive.table";
        let manifest = ForgePrimitiveManifest::parse(manifest_json)?;
        manifest.check()?;
        let capability = manifest.capability_revision();
        if capability.to_string() != expected {
            return Err(ForgeError::refused(
                OP,
                "id",
                format!("the embedded manifest is {capability}, the implementation is {expected}"),
            ));
        }
        let digest = source_digest(source);
        let reference = manifest
            .reference_implementation()
            .map(|i| i.artifact_digest.as_str());
        if reference != Some(digest.as_str()) {
            return Err(ForgeError::refused(
                OP,
                "artifact_digest",
                format!(
                    "{capability}: the manifest's reference implementation digest is {}, the \
                     source built here is {digest}",
                    reference.unwrap_or("absent")
                ),
            ));
        }
        let model = ResourceModel::parse(model_json)?;
        if model.capability != expected {
            return Err(ForgeError::refused(
                OP,
                "resource_model_ref",
                format!(
                    "the embedded resource model is for {}, not {expected}",
                    model.capability
                ),
            ));
        }
        Ok(Native {
            manifest,
            model,
            capability,
        })
    }

    fn estimate(&self, applicability: Applicability) -> ResourceEstimate {
        declared_estimate(&self.manifest, Some(&self.model), applicability)
    }

    /// The `execute` protocol shared by the native Forge Primitives. `work` runs
    /// only for an applicable input on a live token before the deadline, and
    /// returns the output with the steps it used.
    fn execute(
        &self,
        applicability: Applicability,
        context: &Context,
        cancellation: &CancelToken,
        work: impl FnOnce() -> Option<(TypedValue, u64)>,
    ) -> ExecutionResult {
        let reference = &self.manifest.reference_implementation_id;
        let implementation_id = context.implementation_id.as_ref().unwrap_or(reference);
        let end = |status: ExecutionStatus, reason: &str| ExecutionResult {
            status,
            output: None,
            capability: self.capability.clone(),
            implementation_id: implementation_id.clone(),
            steps_used: 0,
            seed: None,
            execution_receipt_ref: None,
            witness: None,
            reason: Some(reason.to_string()),
        };
        if cancellation.is_cancelled() {
            return end(
                ExecutionStatus::Cancelled,
                "cancelled before the work started",
            );
        }
        if Instant::now() >= context.deadline {
            return end(
                ExecutionStatus::Timeout,
                "the deadline passed before the work started",
            );
        }
        if implementation_id != reference {
            return end(
                ExecutionStatus::Unsupported,
                "this build holds only the reference implementation",
            );
        }
        match applicability {
            Applicability::Applicable => {}
            Applicability::Unsupported => {
                return end(
                    ExecutionStatus::Unsupported,
                    "the guard answered unsupported",
                )
            }
            Applicability::Unknown => {
                return end(ExecutionStatus::Unsupported, "the guard answered unknown")
            }
        }
        let Some((output, steps_used)) = work() else {
            return end(
                ExecutionStatus::Error,
                "the implementation produced no output for an applicable input",
            );
        };
        if cancellation.is_cancelled() {
            return end(ExecutionStatus::Cancelled, "cancelled during the work");
        }
        if Instant::now() >= context.deadline {
            return end(
                ExecutionStatus::Timeout,
                "the deadline passed during the work",
            );
        }
        ExecutionResult {
            status: ExecutionStatus::Success,
            output: Some(output),
            capability: self.capability.clone(),
            implementation_id: implementation_id.clone(),
            steps_used,
            seed: None,
            execution_receipt_ref: None,
            witness: None,
            reason: None,
        }
    }
}

/// The build-time table from `id@revision` to the implementations compiled
/// into this crate. Not a capability registry.
pub struct Table {
    machines: Vec<Box<dyn ForgePrimitive>>,
}

impl Table {
    /// The table of this build: the answer normalizer, the exact equivalence
    /// checker, the consensus reducer, the exact calculator and the
    /// differential comparator.
    ///
    /// Refuses when an embedded manifest does not describe the code built
    /// here.
    pub fn builtin() -> Result<Table> {
        Ok(Table {
            machines: vec![
                Box::new(AnswerNormalizer::new()?),
                Box::new(ExactEquivalenceChecker::new()?),
                Box::new(ConsensusReducer::new()?),
                Box::new(ExactCalculator::new()?),
                Box::new(DifferentialComparator::new()?),
                Box::new(StaticInvariantChecker::new()?),
                Box::new(PropertyFuzzGenerator::new()?),
                Box::new(ConstraintSolver::new()?),
                Box::new(PerfBenchOracle::new()?),
            ],
        })
    }

    /// Return a new table including an additional ForgePrimitive implementation
    /// (for example a sandboxed solver or domain kernel). Refuses duplicate
    /// `<id>@<revision>` entries. Being in a `Table` grants no authority.
    pub fn with_machine(mut self, machine: Box<dyn ForgePrimitive>) -> Result<Table> {
        let cap = machine.manifest().capability_revision();
        if self
            .machines
            .iter()
            .any(|m| m.manifest().capability_revision() == cap)
        {
            return Err(ForgeError::refused(
                "primitive.table",
                "id",
                format!("{cap} is already present in this table"),
            ));
        }
        self.machines.push(machine);
        Ok(self)
    }

    /// Dynamically mount a sandboxed WebAssembly Forge Primitive plugin verified
    /// against its manifest `artifact_digest`. Grants no authority.
    pub fn with_wasm_plugin(
        self,
        manifest: ForgePrimitiveManifest,
        wasm_bytes: &[u8],
        max_steps: u64,
        max_memory_bytes: u64,
    ) -> Result<Table> {
        let plugin = WasmPluginPrimitive::load(manifest, wasm_bytes, max_steps, max_memory_bytes)?;
        self.with_machine(Box::new(plugin))
    }

    /// Execute a capability by name and attach an independently verifiable
    /// [`ProofWitness`] when supported.
    pub fn execute_with_witness(
        &self,
        capability: &str,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> Result<ExecutionResult> {
        let prim = self.lookup(capability)?;
        let mut res = prim.execute(input, context, cancellation);
        if res.status == ExecutionStatus::Success && res.witness.is_none() {
            if let Some(out) = &res.output {
                res.witness = build_builtin_witness(capability, &input.to_json(), &out.to_json());
            }
        }
        Ok(res)
    }

    /// Every `id@revision` in the table, in table order.
    pub fn capabilities(&self) -> Vec<CapabilityRevision> {
        self.machines
            .iter()
            .map(|m| m.manifest().capability_revision())
            .collect()
    }

    /// The ForgePrimitive for `capability` (`<id>@<revision>`).
    ///
    /// Refuses a malformed reference and one the table does not hold. The
    /// revision is part of the key: another revision of a held id is absent.
    pub fn lookup(&self, capability: &str) -> Result<&dyn ForgePrimitive> {
        const OP: &str = "primitive.lookup";
        let wanted = CapabilityRevision::parse(capability).ok_or_else(|| {
            ForgeError::refused(
                OP,
                "capability",
                format!("{capability:?} is not <id>@<revision>"),
            )
        })?;
        self.machines
            .iter()
            .find(|m| m.manifest().capability_revision() == wanted)
            .map(|m| m.as_ref())
            .ok_or_else(|| {
                ForgeError::refused(
                    OP,
                    "capability",
                    format!("{wanted} is not in this build's table"),
                )
            })
    }
}
