# Forge unification: one Forge for CERE and Axon (DRAFT)
Draft 5 | 2026-11-29 | Option B chosen by the owner. Moved into the Forge v0.4 package it describes. WeightLab in `ai-cere` is read in part and mapped in `weightlab.md`. No existing file in Axon, MiCode or CERE was changed.

## 0. Evidence
Read in full:
- Axon Forge v0.3 `SPEC.md`, `OWNERSHIP.md`, `BUILD_PLAN.md`, `CHANGELOG_v0_3.md`, `MIGRATION_v0_2_TO_v0_3.md` (`axon/docs/axon_cortex_v0_23/axon-cortex-build-v0_23/dependencies/axon-forge-v0_3/`).
- Cortex CX-22 (Cognitive Specialization Compiler) and CX-23 (Neural Program Runtime and Skill Compiler), v0.22 text including amendments through v0.21.
- Cortex v0.23 amendments CX-00 (Forge ownership) and CX-18 (Forge promotion); v0.23 `README.md`.
- CERE Forge v0.5 `FORGE-SPEC.md` sections 3-5, 8, 9, 11-13; `PERFORMANCE-SPEC.md` section 1; `contracts/asset.schema.json` enums.

Read since draft 1: CX-11, CX-18, CX-32, CX-33, CX-34, CX-36, the remaining v0.23 amendments, and CERE Forge v0.5 `WSM-TECHNICAL-SPEC.md` and `PERFORMANCE-SPEC.md` in full. Read since draft 2: CX-03, CX-13, CX-20, CX-26, CX-29.

Still known by title or cross-reference only: CX-04, 05, 06, 10, 16, 21, 37, Compute Fabric, and the ASI OS Semantic Compilation pack beyond the head of `FORGE_SOFTWARE_SEMANTICS.md` and ADR-013. Sections 1 to 6 below are draft 1 text; a **(title)** mark there on CX-03, 13, 20, 26 or 29 is superseded by the package's `OWNERSHIP.md`.

## 1. Findings
1. **Axon Forge v0.3 is a compiler substrate with no authority.** It owns SemanticIR, SemanticDiff, Transform, Migration, MetaExecution, BuildProgram/BuildGraph, backend adapters, diagnostics, bootstrap packs and truth resolution. It must not own experiments, evidence lineage, admission, grants, isolation, activation or resource inventory (SPEC section 2).
2. **CX-22 is the CERE Forge mission statement, already written.** "Compile recurring cognition into cheaper guarded representations", per function family, with applicability guards, fallback, drift handling and an economic objective. This covers CERE Forge's Discover, Compile, Neural, Pathways routing and most of the performance economics.
3. **CX-23 is the CERE Forge neural ForgePrimitive, already written.** A typed learned function artifact with a manifest, pinned base model, applicability guard, fallback, no-silent-base-fallback and output-is-data rules. Its "shared-base registry" runtime (section 6) is what CERE Inference would host.
4. **CERE Forge is broader than CX-22 and CX-23 in four places:** the verification engine (execution consensus, oracles, Guard), deterministic and symbolic Forge Primitives with an execute/verify ABI, weight-space work (WSM circuit compiler, R1 recurrence, FP-Solve), and the Performance Compiler.
5. **CERE Forge duplicates Axon in the control plane.** CP1-CP8, the evidence envelope, gate decision, release bundle, library promotion pointer and maturity ladder restate concerns that Axon Forge v0.3 already delegates to CX-03/11/13/18/32/33/34.
6. **All three are compilers that emit candidates.** Axon Forge compiles programs, CX-22/23 compile cognition, CERE Forge compiles both plus weights. None may promote its own output. That shared shape is the basis for unifying them.

## 2. Recommendation: unify under the existing Forge, do not rename it away
This revises my earlier suggestion to rename Axon Forge to something else.

**Option B (recommended): one Forge, two profiles.**
- "Forge" (no project prefix) becomes the cross-project candidate compiler for Axon and CERE.
- **Forge Semantic** = today's Axon Forge v0.3, unchanged in scope: program semantics.
- **Forge Intelligence** = the non-duplicated part of CERE Forge v0.5: cognition, verification and weight-space compilation. It is the implementation package for CX-22 and CX-23, not a parallel specification.
- The v0.3 ownership matrix and non-duplication invariant become the constitution of the unified Forge.

**Option A (the rename you asked about): give Axon Forge a new name and reuse "Forge" for the CERE spec.** Workable, but it costs more and buys less; see section 3.

Why B over A:
- The v0.3 boundary ("Forge is not an autonomous optimization authority") is exactly the rule the CERE Forge spec was missing. Under A it would have to be re-derived; under B it is inherited.
- Every existing Forge identifier stays valid under B.
- A leaves CX-22/23 and the new Forge as two specifications of the same compiler.

## 3. Rename plan
### 3.1 Option B: minimal rename
| Today | Becomes | Mechanism |
|---|---|---|
| Product name "Axon Forge" | "Forge" | Wording in the next package revision only |
| Axon Forge v0.3 package | Forge v0.4, profile **Forge Semantic** | v0.3 content carried forward byte-compatible; v0.3 archive stays pinned and immutable |
| CERE Forge v0.5 package | Forge v0.4, profile **Forge Intelligence** | Rewritten per sections 4-6 below |
| "CERE Forge" as a name | Retired | CERE hosts execution backends; it has no Forge of its own |
| Schema `$id` base `https://axon-forge/spec/v0.3/` | Unchanged for v0.3 schemas | New Intelligence schemas use a v0.4 base |
| Wire names `axon.forge.*`/1, `axon.forge-*`/1 (7 found) | Unchanged | |
| Gate IDs `G*-r23-forge-*` (7 found) | Unchanged | New gates use the next Cortex overlay number |
| 16 v0.23 `CX-*-forge-*` amendments | Unchanged | A v0.24 overlay adds the Intelligence profile to the owner map |

### 3.2 Option A: full rename, for comparison
Candidate names with no existing use in the Axon repo: Lathe, Anvil, Loom, Kiln. Avoid "Axon SIR" (SIR is already the type name, 70 files) and "Axon Semantics" (collides with the ASI OS Semantic Compilation pack).

What A would touch:
- 78 files in the Forge v0.3 package, including 17 schemas and their `$id` base.
- 68 files in the v0.23 overlay outside the parent archive, including 16 amendments, the crosswalk, the input lock and 7 gate IDs.
- At least 20 files in the ASI OS Semantic Compilation pack, including ADR-013 ("Forge owns program semantics").
- Both packages are hash-pinned, so this is a new Forge package version plus a new Cortex overlay, not an in-place edit.
- No Rust code: the `forge` hits in `crates/` that I opened are the verb (forged runner, forged pointer).

## 4. Unified ownership matrix
Authority column follows Axon Forge v0.3 `OWNERSHIP.md` where a row exists there. "Candidate only" means Forge produces an artifact and evidence payload and has no say in its activation.

| Concern | Authority | Forge Semantic | Forge Intelligence | CERE Inference | MiCode |
|---|---|---|---|---|---|
| Program semantics: SIR, semantic diff | Forge | owner | consumer | none | consumer |
| Transform, meta-execution, migration ABI | Forge | owner | consumer | none | consumer |
| Build program, backend, diagnostics contracts | Forge | owner | consumer | none | consumer |
| Truth resolution, bootstrap packs | Forge | owner | consumer | none | consumer |
| Cognitive function profile, specialization eligibility | CX-22 | none | implements | none | supplies traces |
| Representation search (rule, template, head, neural program, graph) | CX-22 | none | implements | none | none |
| Applicability guard, fallback, de-specialization | CX-22 | none | implements | enforces at dispatch | none |
| Neural program lifecycle and skill compiler | CX-23 | none | implements | none | none |
| Neural program source, package and manifest format | CX-36 | none | consumer; no second manifest | loads by immutable ID | none |
| ForgePrimitive ABI for deterministic and symbolic assets (`supports`/`estimate`/`execute`/`verify`) | Forge | none | owner | none | caller |
| Verification engine: execution consensus, oracles, differential and property checks | Forge | none | owner of the machinery; verdicts are evidence payloads | none | caller |
| Guard: reproducer-backed change validation | Forge | uses semantic diff | owner | none | consumer; owns the merge |
| Pathway graph IR and graph compilation | Forge | none | owner | none | none |
| Weight-space compilers: WSM circuits, FP-Solve, R1 recurrence edits | Forge | none | owner of compiler and candidate | none | none |
| Performance Compiler: algorithm, routing and graph optimization proposals | Forge | none | owner of proposals | none | none |
| Experiment identity and lineage | CX-33 | profile/attach | profile/attach | none | none |
| Evidence and provenance graph | CX-32 | payload/attach | payload/attach | emits attributable telemetry | emits episodes |
| Admission | CX-11 | candidate only | candidate only | none | none |
| Native promotion, crystallization | CX-18 | candidate only | candidate only | none | none |
| Capability grants | CX-03 | request only | request only | none | none |
| Isolation and runtime effects | CX-13 | request/receipt | request/receipt | none | none |
| Registry of capabilities and artifacts | CX-34 | projection | projection; no Forge-local promotion pointer | reads released artifacts | none |
| Physical resources, reservations | Compute Fabric / CX-34 | projection | projection | reports capacity and usage | none |
| Controlled training and evaluation runs | CX-20 (title) | none | submits jobs | executes if scheduled | none |
| Whole-system benefit, frontier parity | CX-21 (title) | none | consumer | none | benchmark world |
| Self-improvement policy (MetaLoopers) | Cortex CX-29 (title) | consumer/proposer | consumer/proposer | none | none |
| Model execution, kernels, KV cache, batching, quantization | CERE Inference | none | requests capabilities | owner | none |
| Learned-artifact runtime: base-model residency, adapter and implant loading, cache identity | CERE Inference, to the CX-23 section 6 contract | none | supplies artifacts | owner | none |
| Recurrence execution hooks, cancellation acknowledgment, per-request accounting | CERE Inference | none | consumer | owner | none |
| Auth scope enforcement on inference requests | CERE Inference | none | none | owner | none |
| Repository mutation, user-facing decisions | MiCode / CX-16 | none | none | none | owner |
| Intent semantics | CX-19 IntentIR | input constraint | input constraint | none | none |

Invariants carried over unchanged:
- **Non-duplication.** Neither Forge profile creates a second global owner for a delegated concern. A local cache or index is allowed only as a revision-bound projection of the authoritative owner.
- **No self-promotion.** No Forge-local winner flag activates anything (CX-18 v0.23). CERE never activates an artifact that lacks a CX-11 release admission.
- **No silent base fallback.** A missing or corrupt learned artifact refuses or takes the registered fallback (CX-22 G22-fallback, CX-23 G23-no-fallback). CERE must enforce this at load and dispatch.
- **Output is data.** A learned artifact's output cannot mint paths, grants or completion evidence (CX-23 section 2).

## 5. What happens to each CERE Forge v0.5 part
| CERE Forge v0.5 | Disposition |
|---|---|
| Section 3 subsystems Acquire, Discover, Compile, Neural | Forge Intelligence, written as the CX-22/CX-23 implementation |
| Section 3 Verify, Guard | Forge Intelligence, new content; no Axon equivalent found in what I read |
| Section 3 Pathways, section 8 rapid pathways | Forge Intelligence; routing rule follows CX-22 section 7. Overlap with CX-26 decision composition not checked (title) |
| Section 3 Policy, section 9 learned controllers | Candidate artifacts under CX-22; routing calibration authority is CX-06 (title) |
| Section 3 Loop, section 6 external Looper | Open: see section 7 |
| Section 3 MetaLoop, section 13 | Proposer under CX-29; `axon-loop` already implements proposal, paired evaluation and admission for policy edits |
| Section 3 Library, section 5 registry, promotion pointer | Delete as an owner; replace with a CX-34 projection |
| Section 3 Evidence, section 7.5, `evidence.schema.json` | Replace with a Forge evidence payload attached to CX-32 identity, as v0.3 did for `forge-evidence-payload` |
| Section 3 Govern, section 16, CP1-CP7 | Delete as owners; keep as conformance requirements Forge must satisfy against CX-03/11/13/18 |
| `gate-decision.schema.json`, `release-bundle.schema.json` | Delete; CX-11 and CX-18 own these |
| `asset.schema.json` | Keep for deterministic, symbolic, graph and oracle assets; neural and weight assets use the CX-36 manifest. Drop the `status` promotion enum |
| Section 5 maturity ladder M0-M8 | Descriptive label only; never a promotion state |
| Section 10 R1 recurrence, WSM spec, `wsm-implant.schema.json` | Forge Intelligence compiles; CERE Inference executes. The implant schema is split into a portable core and a host binding; the binding stays outside CX-36 `.np` (decision 5) |
| Section 20, `PERFORMANCE-SPEC.md`, CP8, `performance-report.schema.json` | Forge Intelligence owns proposals and the report as an evidence payload; economics follow CX-22 section 6 and G22-fixed-task-economics; CERE supplies measurements |
| Section 11 CERE Coding | MiCode via CX-16; unchanged in intent |
| Section 12 CERE Inference | Kept; this is the CERE-side requirement list, reconciled in `cere-requirements.md` |
| "tenant" | CERE auth scope on the inference side; principal and grant identity come from CX-03 on the Axon side. Mapping between the two is undefined today |

## 6. Where the work lands
| Repository | Gets |
|---|---|
| `axon` | Forge v0.4 package (both profiles) under `docs/`, a v0.24 Cortex overlay adding Forge Intelligence to the owner map, and any Forge crates when built |
| `ai-cere` (private; public `cere` is its export) | Learned-artifact runtime to the CX-23 section 6 contract, implant and recurrence hooks, telemetry and cancellation acknowledgments. No registry, gate or promotion code |
| `micode` | Guard consumption and episode intake through the existing Axon bridge |
| This branch (`cere-forge` on public `cere`) | Should be abandoned or reduced to the CERE-side requirements once the Forge package moves to `axon` |

## 7. Decisions
Resolved in the v0.4 draft:
1. **A or B.** B. Axon Forge v0.3 is the Forge Semantic profile, referenced by hash and unchanged.
2. **Package or notes.** Package. Nine schemas, 32 conformance vectors, a structural validator.
3. **External Looper.** Forge defines no loop runtime. A task loop is a strategy profile bound to a Cortex `StrategyArtifact`; the workflow owner executes it and Compute Fabric holds the budget. The Looper named by CERE Forge v0.5 was still not found as code.
4. **ForgePrimitive.** The Forge Intelligence contract for non-neural capabilities. `verify` is removed from the capability and belongs to the verification engine. Learned functions are CX-36 Neural Programs.
5. **WSM implant versus `.np`.** Neither becomes a profile of the other. CX-36 v1 models a typed `invoke` and prohibits serialized live model state; a binding intervenes inside the host's forward pass. The core is a ForgePrimitive, the binding is a separate Forge candidate artifact that adopts CX-36 canonicalization, identity construction and detached release, and separable learned parts (gates, probes) are `.np` components.

Still open, listed in `profiles/intelligence/SPEC.md` section 12 of the package:
1. Whether Cortex owners accept decision 5 or prefer a CX-36 revision with an in-forward execution kind.
2. Closed: a pathway graph is a CX-26 reusable composition artifact (CX-26 sections 9 and 10) compiled by Forge, executed as CX-04 AIR, admitted by CX-11. Left for the CX-26 owner: whether the Forge schema is its serialized form.
3. **Scope identity.** Narrowed: proposed issuer is the CX-13 trusted parent, which already binds the principal into each `JobManifest`. Needs owner acceptance.
4. The loop executor for non-coding work. CX-13 owns job state and cancellation; which component steps the loop is still unidentified.
5. Recurrence and weight-edit artifacts have no schema.
6. Closed as delegated: frontier acquisition goes to CX-20 (data eligibility and lineage, with CX-10), CX-13 (per-job egress) and CX-37 (provider data handling). CX-10 and the body of CX-37 were not read.

## 8. Remaining work
- Cortex owner review of `integration/cortex-amendment-proposals.md`.
- Confirm `cancel_ack` and `per_request_accounting` in `ai-cere`; that part of `cere-requirements.md` section 2 is still from public documentation.
- Decided 2026-11-29: WeightLab is the Forge Weight Lab with a record projection, and held-out sets have a research and a protected tier (Axon package `integration/weightlab.md`). Open: name the interim holder of protected sets; Cortex acceptance of G20-rNN-lab-heldout-tiers.
- Read the rest of WeightLab (`wl-writer-spec.md`, `wl-probe-spec.md`, programs P1, P3-P5, P7, the study reports) before any of its numbers is cited as Forge evidence.
- Read CX-04, CX-10 and CX-37 if the loop-executor and acquisition rows need to be firm.
- The CERE Forge v0.5 package is kept outside this repository as the input the crosswalk refers to.
