# Sources and limits of this draft

Written 2026-11-28 from static reading. Nothing was built, run, trained or benchmarked.

## Read in full

- Axon Forge v0.3: `SPEC.md`, `OWNERSHIP.md`, `README.md`.
- Cortex v0.22: CX-03, CX-11, CX-13, CX-18, CX-20, CX-22, CX-23, CX-26, CX-29, CX-32, CX-33, CX-34, CX-36.
- Cortex v0.23: the sixteen Forge amendments.
- CERE Forge v0.5: `FORGE-SPEC.md`, `CONTROL-PLANE-SPEC.md`, `PERFORMANCE-SPEC.md`, `WSM-TECHNICAL-SPEC.md`, `IMPLEMENTATION-PLAN.md`, `README.md`.

## Read in part

- Axon Forge v0.3 schemas: evidence payload, experiment profile, strategy profile, capability request, resource projection. The other twelve were listed, not read.
- Cortex v0.23 `strategy-artifact.schema.json`; the input lock and crosswalk headers.
- CERE Forge v0.5 contract schemas (keys and enumerations), source audits (opening sections).
- CERE public repository at `5def694`: README, architecture, API and research-hook documents, schema keys, the executor header by grep.
- Cortex CX-04 (artifact contents and static validation rules) and CX-37 (gate G37-data-handling only).
- CERE private repository (`ai-cere`) at `a37916500`, WeightLab only: the parts listed in `integration/weightlab.md`.

## Not read

- Cortex CX-00, CX-10, CX-15, CX-16, CX-19, CX-21 base specifications, and CX-04 and CX-37 beyond the parts listed above. Ownership rows that name them rely on v0.3, the v0.23 amendments and cross-references from the specifications that were read.
- Compute Fabric (ACF-01) and the v0.22 `DEPENDENCY_ADOPTION.md` that G13-adoption refers to.
- Axon Forge v0.3 `architecture/`, `interfaces/` and `conformance/` contents.
- The Axon and MiCode source code, and the private CERE source code. Statements about what Axon crates implement come from crate descriptions and status documents, not from the code. Statements about WeightLab come from its specifications and one report.
- The weight-space and recurrence upstream repositories. Technique descriptions come from the CERE Forge v0.5 audits and from WeightLab's programs specification.

## Consequences

- Open items 2 to 6 in `profiles/intelligence/SPEC.md` section 12 cannot be closed from this draft; items 2 and 3 need an owner decision.
- The runtime seam is a requirement list. `activation_read`, `residual_write` and `adapter_load` are mapped to WeightLab in `integration/weightlab.md`; cancellation and accounting are mapped from public documentation only (`integration/cere-requirements.md`).
- The frontier-acquisition delegation rests partly on CX-10 and CX-37, which were not read.
- Schemas and fixtures were validated structurally only.
