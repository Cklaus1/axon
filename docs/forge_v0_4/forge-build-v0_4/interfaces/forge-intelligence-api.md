# Forge Intelligence API — Normative v0.4 (DRAFT)

The v0.3 `forge.*` API is unchanged and belongs to the Semantic profile. The Intelligence profile adds the `forge.intel.*` namespace. Transport-neutral logical interface; not a binary ABI.

```text
forge.intel.micromachine.manifest(ref) -> MicroMachineManifest
forge.intel.micromachine.supports(ref, input, context) -> Applicable | Unsupported | Unknown
forge.intel.micromachine.estimate(ref, input, context) -> ResourceEstimate
forge.intel.micromachine.execute(ref, input, context, cancellation) -> ExecutionResult

forge.intel.verify.plan(contract_ref, obligations, strategy_ref) -> VerificationPlan
forge.intel.verify.run(plan, candidates, oracle_refs) -> IntelligenceEvidencePayload[]
forge.intel.verify.reduce(event_batch) -> ConsensusState

forge.intel.guard.check(repo_snapshot_ref, base_rev, diff_ref, requirements) -> GuardReport

forge.intel.pathway.compile(graph_source, registry_projection_ref) -> PathwayGraph
forge.intel.pathway.rewrite(graph_ref, rewrite, equivalence_evidence_ref) -> PathwayGraph

forge.intel.ws.compile_core(circuit_source) -> WeightSpaceCore
forge.intel.ws.fit_binding(core_ref, host_ref, runtime_capabilities_ref) -> WeightSpaceBinding

forge.intel.perf.variants(contract_ref, incumbent_ref, workload_ref) -> CandidateRef[]
forge.intel.perf.report(measurements, axon_experiment_ref, axon_evidence_ref) -> PerformanceReportPayload

forge.intel.experiment_profile(candidate, axon_experiment_ref) -> IntelligenceExperimentProfile
forge.intel.strategy_profile(strategy_ref, configuration) -> IntelligenceStrategyProfile
```

Rules:

- Every call that causes effects carries external capability and execution references, as in v0.3.
- There is no `register`, `promote`, `approve`, `activate` or `release` call. Those operations belong to CX-34 and CX-11.
- There is no `invoke` for learned functions. Neural Programs are invoked through the CX-36 `NeuralProgramRuntime`.
- There is no `load` for bindings. Loading is a runtime operation (`runtime-seam.md`).
- `fit_binding` refuses when the capability projection reports a needed operation as `unsupported` or `unknown`.
