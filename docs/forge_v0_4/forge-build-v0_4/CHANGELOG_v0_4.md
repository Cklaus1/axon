# Changelog v0.4 (DRAFT)

- Forge becomes one candidate compiler with two profiles. v0.3 is the Semantic profile, unchanged and referenced by hash.
- New Intelligence profile: ForgePrimitive contract, verification engine, Guard, pathway graphs, weight-space core and binding, Performance Compiler, loop strategy profile, runtime seam.
- Ownership matrix extended with CX-22, CX-23, CX-36, CX-34 registry, CX-20, CX-21 and CERE Inference rows.
- Nine new schemas under `https://axon-forge/spec/v0.4/`. No v0.3 schema is changed or reused.
- Conformance vectors I001-I032. I001-I023 have structural fixtures.
- CERE Forge v0.5 dispositioned in `integration/CEREFORGE_V05_CROSSWALK.json`; its seven contract schemas are not carried.
- Cortex amendment proposals recorded; none is in force.

## Draft 2

- CX-03, CX-13, CX-20, CX-26 and CX-29 read in full; ownership rows restated from the text.
- Pathway graphs are CX-26 reusable composition artifacts; CX-26 result states adopted; speculation disabled until qualified.
- Cancel acknowledgement separated from confirmed stop. Runtime treated as a CX-13 protected external backend.
- Frontier acquisition moved from open to delegated (CX-10, CX-20, CX-13, CX-37).

## Draft 3

- WeightLab (private CERE repository) read in part and mapped in `integration/weightlab.md`.
- Weight edits take three forms: checkpoint, adapter, activation plan.
- A weight-space core's bound is requalified at host precision; a form that adds host weights is a model artifact, not a binding.
- "No evaluation of candidates" narrowed to the runtime process; the WeightLab harness is a candidate and evidence producer.

## Draft 4

- WeightLab named as the Forge Weight Lab; existing WeightLab identifiers kept; its "binding" written "plan binding" in Forge documents.
- Two-tier held-out rule (research, protected); proposed as G20-rNN-lab-heldout-tiers. Two ownership rows added.
- Conditional CERE requirement C12 recorded: interventions on Inkling 2 Mini at its two capture points.

## Draft 5

- `integration/cere-requirements.md` (was `CERE-RECONCILIATION.md`) and `integration/forge-unification.md` moved in from the CERE Forge v0.5 folder.

## Implementation status (2026-11-29)

- `IMPLEMENTATION_STATUS.md` added: what `crates/axon-forge-intel` implements of the Intelligence profile, each vector I001-I032 mapped to its test or its owner, and the deviations from this package.
- `README.md` and `MANIFEST.json` state what is implemented and what is not. `production_proof` stays `false`.
- No specification, schema, fixture or vector changed.
- After the implementation review: `IMPLEMENTATION_STATUS.md` deviation 11 now states that integers above 2^53-1
  are refused although the schemas set no `maximum`; deviation 7 states which limitations hold a report; deviation
  13 (process containment and its limit) added; negative quantities are refused (deviation 6).
- After the owner decisions on FI-96 and FI-97: `IMPLEMENTATION_STATUS.md` states that paired results attach to a
  registered experiment as a side record through `axon-loop forge attach/show` (deviation 14), that a registered
  check run through `crates/axon-forge-fabric` cites Compute Fabric's execution receipt, and that classes E3-E5
  also need a hardware-isolated execution, so a receipt from a non-isolated backend stops at E2 (deviation 1).
  No specification, schema, fixture or vector changed.
- After FI-90 run D (2026-11-30): `IMPLEMENTATION_STATUS.md` deviation 12 states that `bench run` keeps its rows in
  `rows.jsonl` as it goes, with `bench assemble`, `--resume`, `--jobs` and the salvage arm; deviation 6 that a
  report refuses an incomplete run record; deviation 7 that the latency is not claimed for a run of concurrent
  jobs. No specification, schema, fixture or vector changed.
- Later the same day: deviation 12 adds the rows' `model_usage` block, the report's descriptive throughput and
  truncation metrics, and `bench run --stop-before`. No specification, schema, fixture or vector changed.
