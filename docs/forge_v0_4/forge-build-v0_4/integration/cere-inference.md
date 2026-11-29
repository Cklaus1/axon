# CERE Inference integration (DRAFT)

CERE Inference is the model runtime. It executes; it does not decide. This matches its own stated boundary: Axon supplies strategy and bounded priorities, MiCode owns tools and permissions, CERE owns mechanisms and measurements.

## What CERE hosts

`architecture/runtime-seam.md` is the requirement list. In CERE terms:

1. **Capability projection.** Report the eight seam operations as supported, unsupported or unknown. CERE already has an execution-capabilities schema; extending it is preferred to a new document.
2. **Identity-checked load** of adapters and bindings, with refusal on mismatch.
3. **Request-scoped binding state** and cache identity that includes the adapter and binding set.
4. **Cancellation** that reports the acknowledgement and the confirmed stop separately, charges work until the stop, and never applies a late result.
5. **Per-request accounting** with unknown distinct from zero.
6. **Protected-backend evidence** for CX-13 G13-adoption: pinned model, tokenizer and build identity, authenticated principal, transport policy, cache isolation between scopes.
7. **No policy in the runtime.** `cered` does not promote, register or admit candidates.

## What CERE does not get

A second Forge. No library, gate, evidence store, looper or sandbox is added to CERE. The `cere-forge` branch reduces to the items above plus the scope binding.

## What CERE already has: WeightLab

The private repository holds WeightLab: a research profile with activation capture and interventions, LoRA deltas, an experiment record, pre-registered bars and held-out sets. It is the working form of this package's weight-space and recurrence tracks. `integration/weightlab.md` maps it. WeightLab produces candidates and evidence; it does not admit or activate in the Axon sense.

## Order of work

1. Map the existing CERE execution-capabilities schema to the seam operations. Mark each.
2. `cancel_ack` and `per_request_accounting`. These are needed by every Forge measurement and require no model change.
3. `adapter_load`, when the first Neural Program needs a shared base (CX-23).
4. `activation_read` and `residual_write` exist in WeightLab's research profile on one model as post-request capture and fixed interventions. The missing step is a read that feeds a write inside one forward pass.
5. `recurrence_profile`, research only. WeightLab plans it on the reference implementation; the executor has a fixed pass count.

Steps 3-5 are not committed work. Each needs its own approval under CERE's rule against unapproved model changes.

## Repositories

CERE development happens in the private repository and is exported to the public one. A seam change is made in the private repository. The public `cere-forge` branch is not where this work lands.

## Not verified

The seam requirements come from static reading of the public repository at `5def694`. WeightLab was read in the private repository at `a37916500`, in part (`integration/weightlab.md` lists what). Cancellation and accounting were not checked in the private repository. Nothing was run.
