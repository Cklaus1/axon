# Forge Normative Specification v0.4 (DRAFT)

MUST, MUST NOT, SHOULD and MAY are normative for a conforming Forge. Every interface is proposed; none describes existing code.

## 1. Scope

Forge is a candidate compiler. It turns a source of behaviour (a program, or a recurring cognitive operation) into one or more candidate implementations with explicit contracts, runs the checks that make those candidates measurable, and attaches the results to Axon's experiment and evidence machinery.

Forge is not an optimization authority, a registry, an evidence store, a scheduler or an inference engine.

## 2. Profiles

A conforming implementation declares which profiles it implements.

| Profile | Compiles | Normative text |
|---|---|---|
| Forge Semantic | programs: SIR, transforms, migrations, build programs, backends | Axon Forge v0.3 `SPEC.md`, pinned in `integration/INPUT_LOCK.json` |
| Forge Intelligence | cognition: Forge Primitives, verification plans, pathway graphs, weight-space cores and bindings, performance variants | `profiles/intelligence/SPEC.md` |

The profiles are independent. Forge Intelligence MAY use Forge Semantic (Guard uses SemanticDiff where a frontend exists) and MUST NOT redefine any v0.3 contract.

## 3. Stable ownership boundary

### Forge MUST own

v0.3 section 2 list, unchanged, plus: `ForgePrimitiveManifest`, the verification engine and its evidence payload, Guard, `PathwayGraph`, `WeightSpaceCore`, `WeightSpaceBinding`, the Performance Compiler and its report payload, and Forge conformance for both profiles.

### Forge MUST NOT own

v0.3 section 2 list, unchanged: generic experiment identity or lifecycle, global evidence lineage, policy admission, capability grant minting, host isolation authority, production activation, physical resource inventory.

Added in v0.4. Forge MUST NOT own:

- a capability registry or any promotion pointer (CX-34 owns the registry; CX-11 owns lifecycle state);
- a learned-function package format (CX-36 owns `.nps`/`.np`);
- the decision of which representation a cognitive function should take (CX-22);
- model execution, weight residency, KV or recurrent state, batching or device scheduling (CERE Inference);
- a task loop runtime or budget ledger (workflow owner and Compute Fabric; see `profiles/intelligence/architecture/loop-strategy.md`).

Forge uses typed references and projections into those owners.

## 4. Semantic classes

Unchanged from v0.3 section 3: `semantic_invariant`, `implementation_strategy`, `optimization_parameter`. In the Intelligence profile, a capability contract and its mandatory verification obligations are semantic invariants; a ForgePrimitive implementation, a pathway graph and a weight-space binding are implementation strategies; fan-out, budgets and thresholds are optimization parameters.

## 5. Candidate rule

Every Forge output is a candidate.

- A Forge artifact carries no lifecycle state. `draft`, `qualified`, `approved` and similar fields MUST NOT appear in a Forge-owned schema. CX-11 holds the only state machine.
- Evaluation, reliability and admission records are detached from the artifact bytes they describe (CX-11 v0.16, CX-36 section 7).
- A Forge check that passes is an evidence payload. It is not admission, and it is not a task-level verified result unless the owning protected verifier produced it (CX-32 section 3).
- Hard invariant failures invalidate a candidate regardless of performance (v0.3 section 12; G11-r23-forge-admission).

## 6. Neural and non-neural artifacts

Forge does not define a second format for learned functions.

- A learned function with typed input and output (adapter, small model, classifier head, probe) is a Neural Program. It uses the CX-36 source, package, identity and release contracts under the CX-23 lifecycle.
- A non-neural capability is a ForgePrimitive and uses `schemas/forge-primitive-manifest.schema.json`.
- A weight-space binding is neither. It does not expose `invoke(input) -> output`; it reads and writes inside a host model's forward pass. It uses `schemas/weight-space-binding.schema.json`, adopts CX-36's canonical JSON profile, identity construction and detached-release rule by reference, and is not a `.np`. Any separable learned component of a binding SHOULD be a `.np` referenced from the binding.

## 7. Evidence, experiments, strategies

Forge emits profiles and payloads that attach to canonical Axon identities:

| Forge record | Attaches to |
|---|---|
| `ForgeEvidencePayload` (v0.3), `IntelligenceEvidencePayload`, `PerformanceReportPayload` | CX-32 evidence identity |
| `ForgeExperimentProfile` (v0.3), `IntelligenceExperimentProfile` | CX-33 experiment identity |
| `ForgeStrategyProfile` (v0.3), `IntelligenceStrategyProfile` | Cortex `StrategyArtifact` |
| `CapabilityRequest` (v0.3, reused unchanged) | CX-03 |
| `ResourceProjection` (v0.3, reused unchanged), `RuntimeSeamCapabilities` | Compute Fabric / CX-34, CERE Inference |

A Forge record without the canonical reference is invalid.

## 8. Runtime seam

Forge Intelligence artifacts that execute inside a model runtime are executed by CERE Inference, not by Forge. The seam is defined in `profiles/intelligence/architecture/runtime-seam.md` and `integration/cere-inference.md`. Forge consumes an observed capability projection; it does not assume a runtime feature exists.

## 9. Conformance

`conformance/vectors/core.json` lists the v0.4 vectors. The v0.3 vectors C001-C015 remain in force for the Semantic profile. Passing `tools/validate_package.py` shows the package is internally consistent; it is not evidence of a conforming implementation.

## 10. Non-goals

This package does not define a new model, a training recipe, a scheduler, a sandbox, a signing scheme, a registry, or numeric performance thresholds. It records no measured gain.
