# Forge v0.4 Ownership Matrix (DRAFT)

Rows 1-12 are the v0.3 matrix, unchanged. "Semantic" and "Intelligence" are the Forge role in each profile.

| Concern | Authority | Semantic | Intelligence |
|---|---|---|---|
| Program semantics / SIR | Forge | owner | consumer |
| Transform/meta/migration ABI | Forge | owner | consumer |
| Diagnostics/build/backend contracts | Forge | owner | consumer |
| Experiment identity/lineage | Axon CX-33 | profile/attach | profile/attach |
| Evidence/provenance graph | CX-32 UEG | payload/attach | payload/attach |
| Admission/promotion | CX-11 / CX-18 | candidate only | candidate only |
| Capability grants | CX-03 | request only | request only |
| Isolation/runtime effects | CX-13 | request/receipt only | request/receipt only |
| Physical resources | Compute Fabric / CX-34 | projection only | projection only |
| Intent semantics | CX-19 IntentIR | distinct input constraint | distinct input constraint |
| Cognitive/self-improvement policy | Cortex CX-29 | consumer/proposer | consumer/proposer |
| Coding workflow | MiCode CX-16 | consumer | consumer |
| Which representation a cognitive function takes; eligibility; applicability and drift rules | CX-22 | none | implements candidates on request |
| Learned-function compile/import/load/invoke lifecycle | CX-23 | none | implements compiler modes |
| `.nps`/`.np` format, identity, release envelope | CX-36 | none | consumer; no second format |
| Capability registry, scheduling, fallback graphs | CX-34 | none | projection only |
| Controlled training, data partitions, locked evaluation | CX-20 (data eligibility: CX-10) | none | submits jobs; never reads the locked test |
| Protected held-out sets for Forge Weight Lab results | CX-20 locked-evaluation owner (interim: a named separate holder) | none | none; the lab receives verdicts only |
| Whole-system and frontier comparison | CX-21 | consumer | consumer |
| ForgePrimitive contract (non-neural capabilities) | Forge | none | owner |
| Verification engine: consensus, differential, property, mutation, oracle handling | Forge | none | owner of machinery; results are payloads |
| Guard: reproducer-backed change validation | Forge | supplies SemanticDiff | owner; MiCode owns the merge |
| Composition semantics, result states and composition verifier | CX-26 | none | consumer |
| Pathway graph (reusable composition artifact) contract and compilation | Forge, under CX-26 semantics; CX-04 executes; CX-11 admits | none | owner of the candidate |
| Weight-space core (circuit) contract and compiler | Forge | none | owner |
| Weight-space binding contract and fitting | Forge | none | owner of the candidate |
| Forge Weight Lab: weight-space, recurrence and weight-edit experiments, research-tier sets, experiment record | WeightLab in `ai-cere` | none | candidate and evidence producer; admits nothing |
| Performance Compiler and report payload | Forge | none | owner of proposals |
| Task loop execution, loop state, checkpoints | workflow owner (MiCode for coding); job state and kill latch: CX-13 supervisor | none | supplies strategy profile only |
| Budget reservation and settlement | Compute Fabric | none | projection only |
| Model execution, kernels, quantization, batching, device scheduling | CERE Inference | none | requests capabilities |
| Weight residency, adapter/binding load, per-request state, cache identity | CERE Inference | none | supplies artifacts |
| Runtime scope enforcement on inference requests | CERE Inference | none | none |

## Non-duplication invariant

Unchanged from v0.3: a conforming Forge MUST NOT silently create a second global owner for any delegated concern. A local cache or index is allowed only as a revision-bound projection of the authoritative owner.

## Authority limits specific to v0.4

- A ForgePrimitive `verify` step, a consensus result or a Guard verdict is an evidence payload. Only the owning protected verifier produces a `VerifiedProperty` (CX-32 section 3).
- A weight-space binding declares the sites it wants to read and write. The declaration is a request. CERE Inference enforces the allowed sites; CX-03 grants the authority; CX-11 admits the release.
- A learned gate, probe or router may recommend. It cannot lower a verification obligation, widen authority or approve its own use (CX-22 section 7, CX-34 G34-hard-before-soft).
- CERE Inference never activates an artifact without a current CX-11 release admission, and never substitutes a bare base model for a missing learned artifact (CX-22 G22-fallback, CX-23 G23-no-fallback).

## Rows that rest on unread specifications

CX-03, CX-13, CX-20, CX-26 and CX-29 were read in full for draft 2 and their rows are stated from the text. CX-04, CX-10, CX-16, CX-19, CX-21 and CX-37 are still cited as v0.3, the v0.23 amendments and cross-references describe them. See `SOURCES.md`.
