# Migration v0.3 to v0.4 (DRAFT)

## For a v0.3 consumer

Nothing changes. v0.3 becomes the Forge Semantic profile without edits. Schema `$id` values, `axon.forge.*` wire names, conformance vectors C001-C015 and the Cortex v0.23 `G*-r23-*` gates remain valid. Cortex v0.23 keeps pinning Forge `0.3.0`.

v0.4 adds a second profile. No v0.3 file is copied, renamed or superseded.

## From CERE Forge v0.5

CERE Forge v0.5 is a separate specification written without access to Axon. Its content is disposed of as follows. `integration/CEREFORGE_V05_CROSSWALK.json` has the per-requirement table.

### Kept, as Forge Intelligence

| CERE Forge v0.5 | v0.4 |
|---|---|
| ForgePrimitive ABI (section 4) | `forge-primitive-abi.md`, narrowed to non-neural capabilities; `verify` moved out of the capability |
| Verification engine, evidence classes, consensus (sections 5, 6) | `verification-engine.md` |
| Guard (section 7) | `guard.md` |
| Rapid pathways, graph compilation (section 8) | `pathway-graph.md` |
| WSM core and binding | `weight-space.md`; one schema split into core and binding |
| Performance Compiler, IPO measurement rules | `performance-compiler.md`, `performance-report-payload` |

### Replaced by an existing Axon owner

| CERE Forge v0.5 | Owner |
|---|---|
| Shared library and registry | CX-34 registry |
| Asset `maturity`, `approval_state`, promotion ladder | CX-11 lifecycle, CX-18 ladder |
| Evidence envelope | CX-32, with a Forge payload |
| Gate decision, release bundle, release transaction, revocation | CX-11 and the CX-36 detached release record |
| Trust roles, grants, signing (CP1, CP2) | CX-03 |
| Sandbox (section 12) | CX-13 |
| Looper state machine, checkpoints, compute ledger (section 6, CP3) | workflow owner and Compute Fabric; Forge keeps a strategy profile |
| Experiment registry, preregistration, statistics (CP6) | CX-33 |
| MetaLoopers (section 13) | CX-29 |
| Neural Forge Primitives (section 9) | CX-23 lifecycle, CX-36 format |
| `tenant_id` on every contract | CX-03 principal and project; runtime scope binding in `runtime-seam.md` |

### Moved to the runtime

Model execution, R1 recurrence execution, cache identity, batching, per-request accounting, cancellation acknowledgement: CERE Inference, through `runtime-seam.md`.

### Dropped

- The seven v0.4/v0.5 contract schemas. They duplicate Axon owners. Their field-level content survives where listed above.
- Milestone M0 "source reconciliation" as a blocker for CERE Inference, Axon and MiCode. The remaining unknown is narrower (`SOURCES.md`).
- Any numeric default presented as a requirement.

### Delegated in draft 2

- Frontier acquisition: teacher labels carry lineage and an eligibility class and only CX-10-eligible data trains a production candidate (CX-20 section 13); network access of training jobs is bounded by the acquisition policy (CX-20 section 16); egress is per-job policy in the CX-13 `JobManifest`; provider retention and training declarations are CX-37 (G37-data-handling). CX-10 and the body of CX-37 were not read.
- Dataset partitions and locked-test access are CX-20 sections 5 and 18. Compliance holds were not located in the specifications read.

## Schema field mapping for weight-space

| v0.5 `wsm-implant` | v0.4 |
|---|---|
| `core` | `weight-space-core` |
| `binding` | `weight-space-binding` |
| `state` | `weight-space-binding.state`, scope fixed to `request` |
| `verification` | detached `IntelligenceEvidencePayload` records |
| `governance` (approval state) | removed; CX-11 |
| `schema_version`, `tenant_id` | removed; identity by canonical digest, scope by binding record |
| exactness `approximate` | removed from the core; an approximate function is a Neural Program |
| implementation `learned`, `hybrid` | learned parts become `.np` components referenced from the binding |
