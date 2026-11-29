# Neural recurrence and weight edits (research track)

Status: research. Not required by any other part of Forge. No schema in v0.4.

Technique source: `github.com/eelbaz/Recursive-Self-Improving-Loopers` at `765453d1`, as audited in the CERE Forge v0.5 package. That code implements recurrence inside one model's forward pass. It is not a task-level loop and is not evidence that another architecture supports the same recurrence.

## Three kinds of recursion, kept separate

| Kind | What repeats | Owner of execution |
|---|---|---|
| R1 | a model block across passes within one forward computation | CERE Inference |
| R2 | task-level execute, evidence, re-evaluate | workflow owner (`loop-strategy.md`) |
| R3 | offline search over capabilities, policies, graphs, weights | Cortex CX-29 |

Each has its own budget and telemetry. They are combined only after their effects are isolated.

## Capability probe first

Before any deeper pass, the runtime reports the loop region, native and maximum pass counts, per-pass cache layout, state snapshot and restore, and the trainable allow-list for the exact checkpoint. An unsupported architecture refuses. Parity for the native pass count (cached against uncached, streamed against batch) is established before anything else. A pass profile is fixed for the lifetime of the caches that depend on it.

## Weight edits

An edit takes one of three forms, chosen by the host's weight format:

| Form | When | Identity |
|---|---|---|
| New host checkpoint | the edited weights are stored exactly | a model artifact linked to its parent by exact hash; requalifies everything bound to that host, including weight-space bindings |
| Adapter | the edited weights are quantized so that a delta would round away, and the site is an adapter target | adapter digest, part of cache identity |
| Activation plan | no weight target exists at the site | plan digest, part of cache identity |

WeightLab records the first as exact for Inkling 2 Mini's non-expert weights and uses the other two on Qwen3.8-Flash-Next (`integration/weightlab.md`).

- Edits are computed offline, never in a serving process.
- Tensors are validated by key, shape, dtype and hash. Overlapping or unknown writes are rejected. Untrusted pickled tensors are never loaded.
- Training, repeated development gate and untouched final holdout are separate. Non-inferiority margins are preregistered by the owner.
- Export is atomic to a fresh location, with restore on failure.

## What Forge does here

Forge may propose an edit as a candidate and submit an `IntelligenceExperimentProfile` with mutation class `weight_edit` or `recurrence_profile`. Model build, residency and execution are CERE Inference. Admission is CX-11. There is no automatic production weight change.
