# Forge Weight Lab: WeightLab integration (DRAFT)

WeightLab is CERE's existing research lab for reading and editing a served model's activations and weights. It lives in the private `ai-cere` repository and already implements, with measured results, most of what this package specifies for weight-space compilation, recurrence and weight edits. This note maps one onto the other. Nothing in `ai-cere` was changed.

## Naming

- **Forge Weight Lab** is the name of the role in this package: the lab of the Forge Intelligence profile for weight-space compilation, recurrence and weight edits. WeightLab in `ai-cere` implements it.
- Every existing WeightLab identifier is kept: the `wl_*` scripts, requirement IDs WL-nn, `weightlab_record.schema.json`, the `/v1/cere/research/*` routes, report file names and opportunity IDs. Registrations cite them, and renaming them would break the pre-registration trail.
- One word changes in Forge documents only: WeightLab's scope-to-plan "binding" is written **plan binding**. "Binding" alone means a host binding of a weight-space core. No code changes.
- New work is named in Forge vocabulary from the start: the record projection and any new seam operation.

## Evidence

`ai-cere` main at `a37916500` (2026-11-29). Static reading; nothing was built or run.

- Read: `tasks/weightlab-spec.md` lines 1-250 (facts F1-F24, design, requirements WL-01 to WL-34); `tasks/wl-programs-spec.md` sections 1, 2, 5 to 13 and programs P2, P6 and the head of P8; the enumerations of `schemas/weightlab_record.schema.json`; the verdict of `bench/reports/inkling-weightlab-port-20261125T121419Z.md`; `tasks/opportunities.md` rows O389 to O398; the header of `configs/runtime/native-g0-inkling-research.toml`.
- Not read: `tasks/wl-writer-spec.md` and `tasks/wl-probe-spec.md` beyond their outlines, the rest of `weightlab-spec.md` (first-target study, decisions), the 200-idea list, programs P1, P3, P4, P5 and P7, every study report except the one named, and all code.

Statuses below are the ones those documents record.

## What WeightLab is

| Part | State in `ai-cere` |
|---|---|
| Research profile on Qwen3.8-Flash-Next (`-v57`, GPU0 dev) | built; WL-01 to WL-25 PASS except the first-target study |
| Capture at named points: block tensors, HC residual state, router ids/weights/logits, top-k logits, shared-expert down-projection input | built; a capture-only plan is bit-identical to no plan (WL-16) |
| Interventions: `add`, `ablate_zero`, `ablate_mean`, `replace`, `expert_bias`, `expert_mask`, `expert_force` | built on Qwen; planned rows run eager at 0.83-0.93x |
| LoRA deltas, including a closed-form rank-1 projection removal | built on Qwen (`-v50` path); adapter decode 0.72-0.77x |
| Capture on Inkling 2 Mini (`-v70`) | built, two points, capture only; interventions not built (gated on a probe that failed) |
| Experiment record (JSONL: header, calibration, run, verdict) with a schema and validator | built |
| Registration before the first GPU row; bars never changed afterwards; a miss ends as a REPORT | practised on every study read |
| Discovery and held-out task sets frozen by SHA-256 in the registration commit | built |
| Writer contract: a model emits a plan proposal, the harness validates and scores it, the writer never reaches weights, artifacts, configs or the executor | built (WL-Writer stage 1 PASS, stage 2 FAIL) |
| Isolation: refused on the production port, the production GPU, without the operator token, and by the release tooling | built (WL-18) |
| Target allowlist; refusal, safety and policy behaviour is never a target | built (WL-20), one target |

## Mapping to this package

| WeightLab | Forge v0.4 / Cortex | Fit |
|---|---|---|
| Capture plan | seam `activation_read` | post-request download only; no reader that feeds a decision in the same forward |
| Intervention plan | seam `residual_write` | fixed vectors, masks and forced routes; no per-token circuit, gate or register (`gated_add` and `project` are listed as unbuilt executor work) |
| LoRA route, adapter SHA-256 mixed into the prefix-cache namespace | seam `adapter_load`; CX-23 shared base | matches; targets limited to attention projections and the shared expert |
| Intervening plan gets its own prefix namespace; never snapshotted or preempted | runtime-seam "State and caches" | matches |
| Unbound request bit-identical (WL-15), capture-only and no-op plans bit-identical (WL-16) | binding `inactive_identity: bitwise`; vector I028 | matches, measured |
| Record header `cere {git_head, library_sha256, profile_id, config_sha256, artifact_manifest_sha256, load_id}` | runtime identity in `IntelligenceExperimentProfile` | matches; no Axon experiment or evidence reference in the record |
| `prereg_commit`, frozen bar, kill rule, GPU-hour cap | CX-33 preregistration and decision-rule freeze | same discipline, different record |
| Verdict PASS / FAIL / REPORT; failed studies kept | CX-32 retained negative evidence; `IntelligenceEvidencePayload` | maps to `ObservedFact` and `StatisticalEstimate`; never `VerifiedProperty` |
| Held-out set unread until the final verdict | CX-20 locked evaluation | weaker: the lab that proposes also holds the held-out set |
| Referee: paired hidden-test loss, norm-matched random controls, identity at zero dose, D9 identity | verification engine checks | maps; the collateral map is an idea, not a tool |
| WL-Writer closed contract | untrusted candidate generator | matches |
| GPU0-hour ledger per step | `PerformanceReportPayload` lifecycle costs | maps |
| P2 hand-written circuits (WlCircuit) | `weight-space.md` core and binding | see below |
| P6 variable passes on Inkling | seam `recurrence_profile`; `neural-recurrence.md` R1 | reference-side plan only; no run was found |
| P8 self-edit loop, O395 outer driver | R3; CX-29 proposer | P8 is an owner decision still open; no driver exists |
| Section 13.5 Axon insertion points A1-A8 | Forge Semantic transforms (A1), CX-22/CX-23 candidates (A2-A5) | already scoped to land in Axon |
| Ship path: quality screen, release gate, owner flip | CERE's release of a served profile | stays CERE's; see "Two gates" |

## What WeightLab's results change in this package

1. **Weight edits are not always a new checkpoint.** On Qwen3.8-Flash-Next an edit written into the NVFP4 experts is mostly rounded away, so an edit ships as an adapter or an activation plan. On Inkling 2 Mini every non-expert weight is BF16 or FP32, so an edit there is exact. `neural-recurrence.md` now lists three forms.
2. **Host precision bounds a weight-space core.** WlCircuit's hand-written bracket-depth block is exact in float64 and FP32 on every split up to 16,384 tokens, loses depth past 17 with a BF16 residual, has heads above Inkling's query/key clip, and found no empty subspace in Inkling's captured loop residuals. A core that is exact in isolation is not exact in a host. `weight-space.md` now requires the bound to be qualified at the host's residual precision.
3. **A graft is a host weight change.** WeightLab's graft form adds an expert and a router row. Under this package that is a new host model artifact, not a binding. The sidecar form (circuit beside the model, logit bias at answer tokens) is the binding with writer `constrained token selection`.
4. **Steering moves volume, not decisions.** Every agent edit recorded cut output tokens and added turns (WL-D2, WL-D3, AgentLoRA). A weight-space or steering candidate needs a task-level decision metric as a bar, not only a token or latency metric.
5. **A separating probe is not a cause.** WL-Writer stage 2 and the Inkling routing probe both had readable signals that did not carry an edit or beat a state-free baseline. A learned reader qualifies only with an intervention result and a baseline that sees no model state.

## Ownership

- `cered` and the executor remain mechanism: capture, intervention, adapters, isolation, identity. This is the runtime seam.
- The WeightLab harness (`scripts/research/`, the record, the registrations) is a candidate producer and an evidence producer. It is the working implementation of this package's weight-space and recurrence tracks and stays in `ai-cere`, next to the executor, the GPU queue and the datasets it needs.
- WeightLab does not admit, register or activate anything in the Axon sense, and this package does not ask it to.
- The WL-20 target allowlist is a refusal inside the runtime. It can narrow what a CX-03 grant allows and can never widen it.

## Two gates

A WeightLab edit that changes served output reaches production only through CERE's own path: an opt-in profile, the quality screens, the release gate and an owner flip. That decides whether CERE serves a profile. CX-11 admission decides whether Axon may route protected work to it. Neither replaces the other, and a WeightLab PASS is evidence for both, not a decision of either.

## Gaps

1. No projection from a WeightLab record to `IntelligenceExperimentProfile`, `IntelligenceEvidencePayload` and `PerformanceReportPayload`. The record carries no Axon reference.
2. Evaluator independence. The proposing lab freezes and holds the held-out sets. CX-20 expects the submitter never to read the locked test. Addressed by "Held-out sets" below; the protected tier has no holder yet.
3. No same-forward read-to-write path, so no reader/core/writer binding can run in `cered`.
4. Interventions exist on one model. Inkling is capture only, because its interventions were gated on one routing probe that failed. Forge gives a separate reason: an activation-level candidate hosted on Inkling cannot be re-scored on the served path without them. Requirement C12 in `cere-requirements.md` adds them at the two existing points, conditional on the first Inkling-hosted candidate passing in the reference implementation.
5. One allowlisted target. Every program in the programs specification needs an owner decision to add its target.
6. Recurrence beyond three passes has no executor support and no reference run on record.
7. Closed by "Naming": the scope-to-plan association is written "plan binding".

## Held-out sets

Two tiers, chosen by what the result is used for.

| Tier | Holder of the held-out set | Counts as | Use |
|---|---|---|---|
| Research | the lab; frozen by SHA-256 in the registration commit, as today | evidence with `oracle_independent_of_candidate: false` | reports, choosing what to build next, ordinary Forge evidence |
| Protected | the CX-20 locked-evaluation owner; the lab submits a candidate and receives a verdict and aggregate numbers, never the set | evidence with `oracle_independent_of_candidate: true` | anything offered for CX-11 admission or a production flip in CERE |

- A research-tier result is never upgraded. A protected claim is a new run against a set the lab has not read.
- Until a CX-20 implementation exists, the protected holder is a second person or a separate credential, named in the registration. The registration records the holder and the set's digest; the lab's commit holds the digest only.
- First case: the H6 set of the self-edit loop (P8). It is not written yet, is already specified as never read before the final verdict, and a loop whose writer is the edited model is where a proposer-held set is weakest.

## Decisions

1. Taken 2026-11-29 (owner): WeightLab is named as the Forge Weight Lab, and its record is projected into Forge payloads by a converter beside `wl_record.py`. The record itself is unchanged.
2. Taken 2026-11-29 (owner): the two-tier held-out rule above. It is proposed to Cortex as G20-rNN-lab-heldout-tiers in `cortex-amendment-proposals.md` and is not in force there.

Not decided: who the interim protected holder is, and whether P8 proceeds at all (its own owner question OQ6 in `ai-cere`).
