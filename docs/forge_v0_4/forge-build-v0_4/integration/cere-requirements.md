# CERE-side requirements for Forge

Version 0.9 | 2026-11-29 | Moved into the Forge v0.4 package from the CERE Forge v0.5 folder, where it was `CERE-RECONCILIATION.md`. Proposed; nothing in CERE was changed.

## 0. Status and evidence

- **Decision this document follows.** Forge is one candidate compiler specified in Axon (this package, draft). CERE gets no second Forge. The runtime (`cered`, the executors) executes and measures; it does not promote, admit or register anything. WeightLab, CERE's research lab, produces candidates and evidence (section 8).
- **What this document is.** The list of things that Forge package asks of CERE, each set against what the CERE repository documents today.
- **Precedence.** Where the CERE Forge v0.5 package (`FORGE-SPEC.md`, `CONTROL-PLANE-SPEC.md`, `IMPLEMENTATION-PLAN.md`, `ACCEPTANCE-TESTS.md`, `contracts/`; pinned in `INPUT_LOCK.json`) says CERE hosts a library, gate, evidence store, Looper, sandbox or ledger, this document and the rest of this package win. The v0.5 disposition of every requirement is `CEREFORGE_V05_CROSSWALK.json`.
- **Evidence.** `github.com/Cklaus1/cere` at `5def694` (CERE 0.6.1): `README.md`, `docs/*.md`, `schemas/*.schema.json`, `executor/include/cere_executor.h` (ABI v5), the Inkling 2 Mini fixtures, targeted greps. From the private repository (`ai-cere` at `a37916500`), WeightLab only and in part: the list is in the Axon package, `integration/weightlab.md`. Static reading only. Nothing was built or run. "Today" columns are what the documents say; WeightLab statuses are the ones its specifications record.
- **Axon side.** Cortex CX-03, CX-11, CX-13, CX-18, CX-20, CX-22, CX-23, CX-26, CX-29, CX-32, CX-33, CX-34 and CX-36 were read in full. Their gate names are cited as written there.

## 1. Words that collide

| Word | In the CERE repo | In Forge and Cortex | Rule |
|---|---|---|---|
| scope | `scope_id`: one `[[auth.scopes]]` entry and its bearer tokens | a CX-03 principal and project | A `scope_id` is an enforcement key. It is never a grant (section 3, C6) |
| verify | `cerec verify` hashes an artifact; `CERE_OP_VERIFY` checks drafted tokens | independent checking of a task result | A `cerec verify` stamp or a draft-token check is never evidence of task correctness |
| evidence | provenance label on capabilities and benchmarks (`unknown`, `declared`, `measured`, `synthetic`) | CX-32 evidence node | A capability with `evidence = "declared"` is unmeasured and cannot back a performance claim |
| artifact | `ExecutionArtifact`: prepared model weights with a manifest SHA-256 | any content-addressed output, including a `.np` Neural Program | Write "model artifact" for the CERE one |
| adapter | a LoRA adapter (`adapter_sha256s` in the deployment lock) | also a host binding | Write "binding" for the weight-space one |
| binding | WeightLab: a scope bound to a research plan (`/v1/cere/research/bindings`) | a host binding of a weight-space core | Write "plan binding" for the CERE one |
| worker | a GPU-serving node (`cere-worker`) | an isolated process running untrusted code | CERE has only the first kind |
| speculation | lossless MTP token drafts, byte-identical to greedy | speculative branches of a pathway graph | Unrelated. The second is disabled until qualified (CX-26 G26-r22-speculation-disabled) |
| milestone | CERE M1 to M5 | Forge phases P0 to P3 | Always write "CERE M<n>" for the first |

## 2. The eight seam operations against the repo

The Forge package (`profiles/intelligence/architecture/runtime-seam.md`) asks a runtime to report each operation as `supported`, `unsupported` or `unknown`. `unknown` counts as `unsupported` for protected work. The last column is a reading of the documents and needs confirmation in `ai-cere`.

| Operation | What the repo documents | Gap | Reading |
|---|---|---|---|
| `cancel_ack` | `POST /v1/cere/requests/{id}/cancel`, states `cancel_pending` then `cancelled`; `CancelWork` on the worker RPC; `502 cancel_unacknowledged`; a cancelled request can still carry a usage chunk | Whether `cancelled` means the executor has stopped, and whether tokens decoded between request and stop are reported, was not established | partial |
| `per_request_accounting` | per request: prompt, cached and output tokens, `queue_wait_ms`, `wall_ms`; cached count is `null`/`unavailable` when not known | No GPU device time, CPU time, peak memory or pass count per request. Per-branch figures for native `n` > 1 not checked. `wall_ms - queue_wait_ms` is shared across concurrent rows and is an upper bound | partial |
| `adapter_load` | LoRA on the `-v50` path: attention projections on the 12 full-attention layers and the shared expert only; up to 64 adapters, rank 256; the adapter SHA-256 is mixed into the prefix-cache namespace; an adapter session is never snapshotted; decode 0.72-0.77x of base | A digest check on the dynamic load route was not found. Qwen3.8-Flash-Next on CUDA only | partial |
| `activation_read` | WeightLab capture on Qwen3.8-Flash-Next (`-v57`): block tensors, HC residual state, router ids/weights/logits, top-k logits, shared-expert down-projection input; a capture-only plan is bit-identical (WL-16). Inkling 2 Mini (`-v70`): two points, capture only | Download after the request. No read that feeds a decision inside the same forward pass | partial |
| `residual_write` | WeightLab interventions on Qwen3.8-Flash-Next: `add`, `ablate_zero`, `ablate_mean`, `replace`, `expert_bias`, `expert_mask`, `expert_force`; own prefix-cache namespace; deterministic within a load (WL-12) | Fixed vectors, masks and forced routes. No per-token circuit, gate or register; `gated_add` and `project` are listed as unbuilt. None on Inkling | partial |
| `recurrence_profile` | Inkling 2 Mini `loop_config`: layers 6 to 17, three passes, fixed in the model config and the compiled descriptor. WeightLab P6 plans 1 to 6 passes on the BF16 reference implementation | No executor pass control; no P6 run found. The model was trained at three passes (`is_varloop` false) | unsupported |
| `tensor_handles` | none; the C ABI exchanges tokens | Needs an ABI revision beyond v5 | unsupported |
| `offline_enforced` | documented policy default "no external tools, no online learning, no cloud egress" | Enforcement at the host boundary was not examined | unknown |

Consequences for the Forge build plan:

- Phase P0 (native verification, no model change) needs only `cancel_ack` and `per_request_accounting`.
- A first Neural Program over a shared base can use the existing LoRA path only on Qwen3.8-Flash-Next, CUDA, one replica, no federation.
- A weight-space binding as the Forge package defines it has no runtime today. WeightLab can host a sidecar or fixed-intervention experiment on Qwen3.8-Flash-Next, on the dev GPU and port only.
- Recurrence experiments beyond three passes run on the reference implementation first; the executor part is new work on a dev-lane model.

## 3. Requirements on CERE

Each is conditional on the Forge package being accepted. None is committed work. Every change lands in `ai-cere`, not on the public export, and needs approval under CERE's own rule against unapproved model, quantization or promotion changes.

| # | Requirement | Source | Today | Work |
|---|---|---|---|---|
| C1 | Report the eight seam operations in the existing capabilities document, with the existing `evidence` label | runtime-seam "Capability projection" | **Built in `ai-cere` (`c1b13bb70`):** optional `seam_operations` in `schemas/execution_capabilities.schema.json` and `cere-core` | landed |
| C2 | Report cancel acknowledgement and confirmed stop separately; report work done up to the stop; never apply a late result | CX-13 cancellation; G13-ace-attempts; vector I030 | **Built in `ai-cere` (`a61e506d7`):** 202 `cancel_pending` → confirmed stop emits usage chunk; late results ignored | landed |
| C3 | Per-request and per-branch accounting; a figure CERE cannot attribute is `unknown`, never `0` | runtime-seam "Accounting"; G13-r22-billing-settlement | **Server half + per-choice `n > 1` built in `ai-cere`:** opt-in `request_accounting` emits `usage.cere.queue_ms` and per-choice `usage.cere.choices` for `n > 1`; `device_ms` absent (unknown) until executor accounting lands | executor CUDA `device_ms` accounting (separate relock train) |
| C4 | Load an adapter or binding only by pinned digest; on any mismatch refuse and name the component; never run the bare base under the specialised identity | runtime-seam "Loading"; vector I029 | **Built in `ai-cere`:** readiness refuses mismatched deployment pin; dynamic `POST /v1/load_lora_adapter` enforces optional `expected_sha256` before executor load, refusing mismatches naming the adapter | landed for LoRA; required for any future binding |
| C5 | Cache identity includes the adapter and binding set; no prefix reuse across them | runtime-seam "State and caches" | **Verified in `ai-cere`:** `lora::namespace` mixes `adapter_sha256` into prefix cache & request digest; intervening research plan has own namespace | landed for LoRA; required for any future binding |
| C6 | Accept a scope binding (`axon_principal_ref`, `axon_project_ref`, `runtime_scope_id`, `policy_generation`) and enforce by `scope_id`. Never issue, widen or interpret it as a grant | runtime-seam "Scope binding"; G03-r22-authority-intersection | **Built in `ai-cere`:** optional `X-Axon-Principal`, `X-Axon-Project`, `X-Axon-Policy-Generation` headers validated and carried into `RequestStatus`, `UsageRow`, and terminal logs (omitted when absent per C9); enforcement remains strictly on `scope_id` | issuer remains an Axon decision (section 6) |
| C7 | Be qualifiable as a CX-13 protected external backend: pinned source, model and tokenizer identity, authenticated principal, transport policy, cache isolation between scopes | G13-adoption | deployment lock digests, bearer scopes, loopback default, mTLS between `cered` and workers, scoped prefix cache | qualification test producing evidence |
| C8 | An inactive binding leaves logits unchanged within its declared identity class | vector I028 | research hooks: unbound requests bit-identical, measured cost under 1 % | reproduce for any new binding path |
| C9 | Zero cost when unused: no Forge configuration means the same routes, outputs and config hash | CERE's existing pattern for research hooks and LoRA | holds for C1, C2, C3a, research hooks and LoRA | keep for every seam addition |
| C10 | No policy in the runtime: no library, registry, gate, evidence store, Looper, sandbox or promotion in `cered`. WeightLab stays a lab that produces candidates and evidence | Forge `OWNERSHIP.md`; CERE's "mechanism, not policy" boundary | none exists in `cered`; WeightLab has its own record, registrations and release-tool refusals | add none |
| C11 | Project a WeightLab record into the Forge experiment, evidence and performance payloads | Axon package `integration/weightlab.md` gap 1 | **Built in `ai-cere` (`5c2390d76`, `602302551`, hardened in Wave A):** `scripts/research/wl_forge.py` projects records into canonical `axon.cjson/1` payloads validated by `forge-intel validate` | landed |
| C12 | Interventions on Inkling 2 Mini at the two existing capture points (`native.layers.L.mlp_mix.out`, `native.final_mix.out`): `add`, `ablate_zero`, `ablate_mean`, `replace`. Conditional: built when the first Inkling-hosted candidate passes in the reference implementation, so it can be re-scored on the served path | Axon package `integration/weightlab.md` gap 4; seam `residual_write` | capture only (`-v70`); the Qwen patch kernels exist; priced in the port's registration at about one day and 0.2 GPU0-h; dropped there because a routing probe failed, a gate specific to that use | port the patch kernels to 2,304 columns; identity rows with nothing bound (as WL-15, WL-16); own plan namespace. Router and expert kinds have no points on Inkling and are not part of C12 |

## 4. What Forge reuses as a plain client

Forge runs on the Axon side and calls the public `cered` API. No change to CERE is needed for these.

| Need | CERE interface |
|---|---|
| Model, tokenizer, runtime and precision identity | deployment lock digests, `lock_sha256`, `config_sha256`, executor `library_sha256`, `state_compat_id`. Forge embeds them and never rehashes weights |
| Idempotent branch attempts | `Idempotency-Key` per `(scope, key)`. A streamed request is never replayed (`409 stream_not_replayable`) |
| Keeping bulk work off interactive traffic | `X-Cere-Class: batch`, `X-Cere-Priority`, per-scope in-flight caps, a dedicated scope. No Forge scheduler |
| Parallel candidates and shared prefixes | native `n` up to `decode_batch_max`; session fork; scoped exact-prefix cache |
| Typed candidate output | `json_schema`, grammar and tool calls, on profiles whose `validated_combinations` list them |
| Inference telemetry and benchmarks | trace events, usage journal, `benchmark_record` schema. Metadata only by default |
| Shipping new weights | `cerec prepare`/`verify`, the recipe/lock/capabilities triple. A learned artifact that changes served weights is a new model artifact with new digests; rollback is the previous pinned config |

Measured facts from the repo that any Forge experiment plan has to price in:

- Fan-out is not free on one card: 264 tok/s for one stream, 534 tok/s for four. Each of four branches decodes at about half the single-stream rate.
- The production profile has 16 decode rows in total, shared with interactive traffic.
- Greedy decoding is reproducible on the native path; branch diversity needs sampling, which a profile must list as validated.
- Qwen3.8-Flash-Next and Inkling 2 Mini do not fit one 96 GB card together, so a single-GPU two-model comparison runs them in turn.

## 5. Recurrence and weight-space work, if ever approved

Research only. Neither is required by any other part of Forge.

**Recurrence (Inkling 2 Mini).**
- Pass count is `loop_num_passes` in the config handed to the executor; it must equal the compiled descriptor or the load fails `CERE_ERR_UNSUPPORTED`. Other depths, damping or variable depth are a new library, a lever or ABI addition, a new `state_compat_id` and a new capabilities file.
- Weight edits. On Qwen3.8-Flash-Next an edit written into the NVFP4 experts is mostly rounded away, so an edit runs as an adapter or an activation plan. On Inkling 2 Mini every non-expert weight is BF16 or FP32 and an edit there is exact. A changed artifact re-enters through `cerec prepare` with its own quality gate.
- Inkling 2 Mini has a capture-only research profile (`-v70`, two points) and a BF16 reference implementation that runs on one card with gradients available.
- Inkling 2 Mini on CUDA is a dev lane with a report-only quality gate. A result there is research evidence only.
- Qwen3.8-Flash-Next has no loop region. Recurrence is unsupported there.

**Weight-space bindings.**
- Interventions exist only on Qwen3.8-Flash-Next on CUDA, dev port and GPU, operator token.
- Planned rows run eagerly without the decode graph (0.83-0.93x). This counts in any cost comparison.
- A reader/core/writer circuit evaluated per token is new executor work.
- WeightLab's hand-written bracket-depth circuit (WlCircuit, CPU, float64) passed every split; with a BF16 residual it loses depth past 17, and Inkling's loop residuals showed no empty subspace to hold its state. Grafting it into a host is unproven.

## 6. Open

1. **Confirm `cancel_ack` and `per_request_accounting` in `ai-cere`.** In particular what `cancelled` asserts and whether per-branch usage exists. Not checked in this pass.
2. **Scope-binding issuer.** Proposed in the Forge package: the Cortex CX-13 trusted parent. Not accepted by the Cortex owners. CERE's part does not depend on the answer.
3. **Whether any of C1 to C8 is funded.** C1 to C3 are the only ones Forge phase P0 needs.
4. **Fate of the `cere-forge` branch of the public CERE repository.** The work lands in `ai-cere` and Axon. The CERE Forge v0.5 package is an input, superseded as architecture, kept as the source the crosswalk refers to.

## 7. Withdrawn from v0.6 of this document

- A `crates/cere-forge` crate and binary in this repository.
- Renaming `tenant_id` to `scope_id` in the six contract schemas and moving them to `schemas/forge_*.schema.json`. The contracts are not carried forward at all.
- A gate service with Ed25519 attestation, an asset registry, an evidence store, a Looper journal, sandbox runners and a multi-dimension ledger as new CERE-adjacent work. Their owners are Cortex CX-11/CX-18, CX-34, CX-32, MiCode and CX-13, and Compute Fabric.
- The FM/AM milestone renaming. The Forge package uses phases P0 to P3.
- "ForgePrimitive, Looper, Axon and MiCode remain unreconciled." Axon and MiCode exist as repositories; the ForgePrimitive contract is defined in the Forge package; no external Looper code was found and the Forge package defines loop policy only.

## 8. WeightLab

WeightLab already does, in `ai-cere`, what the Forge package specifies for weight-space compilation, recurrence and weight edits: capture, interventions, adapters, a pre-registered experiment record, held-out sets and a closed writer contract. The full mapping, the five results that changed the package, and the gaps are in the Axon package at `integration/weightlab.md`.

- WeightLab is the Forge Weight Lab: the lab for those tracks. It stays in `ai-cere` and keeps every existing name (`wl_*`, WL-nn, the record schema, the routes, the reports). It is not a second Forge: it holds no registry and admits nothing.
- Held-out sets have two tiers. Research results keep lab-held sets frozen by hash, as today. A result offered for Axon admission or a production flip is run against a set held outside the lab, which the lab never reads. First case: P8's H6. The interim holder is not named yet.
- CERE's own ship path (quality screens, release gate, owner flip) still decides what CERE serves. Axon admission decides what protected work may use it. A WeightLab PASS is evidence for both.
- The v0.5 `WSM-TECHNICAL-SPEC.md` was written without WeightLab. Where they differ on what the executor exposes, WeightLab's facts F1-F24 are the measured ones.
