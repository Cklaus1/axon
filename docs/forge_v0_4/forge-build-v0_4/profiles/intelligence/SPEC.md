# Forge Intelligence Profile — Normative Specification v0.4 (DRAFT)

## 1. Scope

Forge Intelligence compiles recurring cognition into candidate implementations and supplies the verification machinery that makes those candidates comparable. It is the implementation package for Cortex CX-22 (which representation) and CX-23 (learned-function lifecycle). It adds what those specifications do not contain: non-neural capabilities, a verification engine, pathway graphs, weight-space compilation and performance compilation.

Objective: independently verified task success per total resource spent, with quality and safety floors as hard constraints. Token throughput, call counts and probe confidence are not the objective.

## 2. Relationship to CX-22 and CX-23

- CX-22 decides whether a `CognitiveFunctionProfile` is eligible for specialization and which representation families to compare. Forge Intelligence builds the candidates for the non-learned families (rule, template, tool/procedure, graph) and for weight-space circuits, and builds learned candidates through the CX-23 compiler modes.
- CX-22 section 7 routing (`RULE`, specialized, general, `THINK`) is executed by the CX-34 scheduler. Forge supplies the applicability guard and fallback reference for each candidate; it does not route.
- CX-22 section 6 forbids collapsing quality, latency and cost into one unreviewed scalar. The Performance Compiler reports a Pareto set and never a single score (section 8).
- A Neural Program's output is a `ProposedValue` (CX-36 section 12). Forge verification MAY check it and emit an evidence payload; that does not construct a proof witness.

## 3. Forge Primitives

A ForgePrimitive is a versioned non-neural capability: a contract plus one or more interchangeable implementations. `architecture/forge-primitive-abi.md` and `schemas/forge-primitive-manifest.schema.json` are normative.

- Identity is independent of implementation. A change to input or output meaning is a new contract revision.
- Every ForgePrimitive names a reference implementation. Optimized implementations are qualified against it.
- A ForgePrimitive MUST declare an executable applicability guard. Unsupported or unknown input returns `Unsupported` or `Unknown`, never a partial answer.
- A manifest carries no lifecycle state and no learned weights.
- Learned capabilities are Neural Programs, not Forge Primitives.

## 4. Verification engine

`architecture/verification-engine.md` is normative.

- Evidence classes E0-E5 label what a check observed. They are payload-local and are not an ordering of trust. The CX-32 claim type is decided by CX-32 rules, not by the label.
- The consensus reducer MUST consume every completed result in an event batch before it evaluates cancellation, and MUST be invariant to event order.
- Only methodologically distinct evidence counts toward agreement. Different seeds or role prompts over the same method do not.
- Conflicting eligible results block fast acceptance unless a stronger independent oracle resolves them.
- An oracle failure, timeout or exhausted budget is never converted to a pass.
- Execution status, verification status and admission are three separate things.

## 5. Guard

`architecture/guard.md` is normative. Guard classifies a change against a base snapshot using reproducers: base pass and candidate fail is a demonstrated regression; both fail is pre-existing or environmental; a missing base result is inconclusive. Guard proposes; MiCode owns the repository change (CX-16).

## 6. Pathway graphs

`architecture/pathway-graph.md` and `schemas/pathway-graph.schema.json` are normative. A pathway graph composes registered capability revisions with typed edges, bounded loops, declared effects, cancellation points, a fallback and the verification obligations the composition must still satisfy. Graph rewrites (constant folding, common-subexpression and dead-node elimination, fusion, batching) are allowed only under proven or independently tested equivalence, and never remove a mandatory obligation, an effect or an audit record.

A pathway graph is a reusable composition artifact in the sense of CX-26 section 9: the crystallized form of a composition that THINK/GENERATE keeps recreating. CX-26 owns composition semantics, the result states and the composition verifier; CX-04 executes the graph as AIR; CX-11 admits it (CX-26 section 10). Forge compiles the candidate and does not run a composition runtime.

## 7. Weight-space compilation

`architecture/weight-space.md`, `schemas/weight-space-core.schema.json` and `schemas/weight-space-binding.schema.json` are normative.

- **Core**: a bounded typed circuit with fixed coefficients and a numeric profile. It is deterministic and portable. Exactness is `proved_within_domain` or `empirically_qualified` for the tested scope only.
- **Binding**: host-specific reader, writer, trigger and request-scoped state layout for one exact model checkpoint, tokenizer and precision. A new host is a new binding and a new qualification.
- A core is never quantized, fused or retrained without re-qualification. Training a core produces a new core.
- A binding with a `latent_replace` writer is research-only.
- Native code is the reference and the fallback. A weight-space implementation is promoted only if it shows a measured benefit over the native and text-tool baselines at matched correctness.
- Execution belongs to CERE Inference (section 9).

`architecture/neural-recurrence.md` covers within-forward recurrence and closed-form weight edits. That track is research, produces a new host checkpoint and is out of scope for the v0.4 schemas.

## 8. Performance Compiler

`architecture/performance-compiler.md` and `schemas/performance-report-payload.schema.json` are normative.

- Input: an immutable capability contract, its reference implementation, a workload profile, the mandatory obligations, the incumbent, permitted backends and resource ceilings.
- Output: competing candidates and a measured report. Never a promotion.
- The direct native implementation is a mandatory baseline for deterministic tasks.
- Reports use all-task denominators. Unknown measurements are `null` with a reason, never zero.
- Combined gains are measured, not multiplied from independent estimates.
- Kernels, quantization, KV cache, batching, device scheduling and speculative token decoding belong to CERE Inference. Forge may propose changes to them through the coding workflow; it does not build a second scheduler.

## 9. Runtime seam

`architecture/runtime-seam.md` is normative. Forge Intelligence requires the following of a model runtime and assumes none of it:

1. load a learned artifact or binding by immutable identity, and refuse on any identity mismatch;
2. request-scoped state for bindings, with no shared mutable singleton;
3. cancellation with acknowledgement, and accounting of work done until the acknowledgement;
4. per-request and per-branch accounting of tokens, passes and device time, with unavailable metrics reported as unknown;
5. a capability projection (`schemas/runtime-seam-capabilities.schema.json`) with `supported`, `unsupported` or `unknown` per operation;
6. no activation without a current release admission, and no bare-base substitution.

## 10. Loops and self-improvement

`architecture/loop-strategy.md` is normative. Forge defines no loop runtime.

- A task-level verification loop (waves, fan-out, escalation, termination) is an `IntelligenceStrategyProfile` bound to a Cortex `StrategyArtifact`. The workflow owner executes it. Budgets are reserved and settled by Compute Fabric.
- Offline improvement (the CERE Forge "MetaLoopers") is CX-29 self-application. Forge is a proposer. A candidate cannot change its evaluator, held-out data, permissions or admission rule (G29-r23-frozen-self-eval).

## 11. Security posture

Forge Intelligence adds no security mechanism. It requires: untrusted generated code runs only through the CX-13 seam; every protected execution used as evidence binds to an external execution receipt (G13-r23-forge-receipt); model output and retrieved content are data; no artifact is loaded through an arbitrary deserializer.

## 12. Open items

1. **CX-26 (closed in draft 2).** A pathway graph is a CX-26 reusable composition artifact compiled by Forge. Remaining owner question: whether CX-26 accepts the pathway-graph schema as its serialized form or defines its own.
2. **Binding as a CX-36 execution kind.** v0.4 keeps bindings outside `.np` because CX-36 v1 models `invoke` on typed input and prohibits serialized live model state. The alternative is a CX-36 revision adding an in-forward execution kind. That is a CX-36 owner decision.
3. **Scope identity (narrowed in draft 2).** CX-03 grants name an issuer and a principal; the CX-13 trusted parent owns grants and credentials and binds the principal into each `JobManifest`. Proposed: that parent issues the scope binding. Not yet accepted by the owners; the Compute Fabric role in provisioning runtime credentials was not read.
4. **Loop executor outside coding.** MiCode executes coding loops. The CX-13 supervisor owns job state and cancellation for any loop. Which component steps a non-coding loop is not identified; CX-04 AIR is the likely one and was not read beyond its validation rules.
5. **Recurrence and weight-edit artifacts.** No schema in v0.4.
6. **Numeric margins.** Non-inferiority margins, practical-gain thresholds and sample sizes are owner decisions made at preregistration (CX-33 G33-r22-decision-rule-freeze). None is set here.
