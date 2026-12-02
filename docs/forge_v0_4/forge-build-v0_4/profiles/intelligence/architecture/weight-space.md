# Weight-space compilation

Weight-space compilation expresses an algorithm as a fixed circuit that runs inside a host model's forward pass, with fitted interfaces that read tokens or activations and write into the residual stream or logits. It is one optional backend. Native code remains the reference and the fallback.

Technique source: Weight-Space Forge Primitives, `github.com/anadim/weight-space-primitives` at `ce65d7f5`, as audited in the CERE Forge v0.5 package. No result was reproduced.

## Three separate things

| Part | Nature | Portable | Schema |
|---|---|---|---|
| Core | typed affine/ReLU circuit, fixed coefficients | yes | `weight-space-core` |
| Binding | reader, writer, trigger, state layout for one host | no | `weight-space-binding` |
| Request state | registers, history window, phase | n/a | owned by the runtime |

The same core does not imply the same binding. A hosted API without activation access can use the native or external form of the capability, not a binding.

## Core

- Typed wires: boolean, bounded integer, fixed decimal, one-hot symbol, register, tensor with declared dtype and shape. Overflow policy is explicit.
- Bounds are proved for every intermediate. FP32 integers are exact only within certified bounds.
- The compiler validates, folds, eliminates dead units, orders by depth and emits a canonical serialization with a reproducible digest. It lowers separately to a native integer reference, a sparse tensor reference and a fused kernel.
- Exactness qualification: exhaustive small domain, seeded boundary and random differential tests against a separate oracle, malformed and overflow cases, interval or SMT validation where possible, and parity between full, fused and streaming forms. `empirically_qualified` covers the tested scope only.
- A core is a ForgePrimitive of kind `weight_space_core`. It contains no learned weights.
- A bound proved for the core alone does not carry into a host. The binding qualifies it again at the host's residual precision, attention clips and normalisation. WeightLab's hand-written bracket-depth block is exact in FP32 and loses depth past 17 with a BF16 residual (`integration/weightlab.md`).

## Binding

- Bound to an exact checkpoint digest, tokenizer digest, precision and runtime profile.
- **Reader**: token-identifier table, embedding direction, or trained probe. Validated over every vocabulary row including special and added tokens. Exact symbol decoding is not intent recognition.
- **Writer**: none, final-norm direction, constrained token selection, or latent replacement. A fitted writer is empirical: it is qualified over real hidden states with a recorded margin, leakage and sampling envelope. For a hard guarantee use constrained token selection and label it as such.
- **Causal scope**: `causal_decode`, `prefill_complete_span`, or `none`.
- **Inactive identity**: an inactive binding leaves logits unchanged, `bitwise` or `tolerance_qualified` with the noise floor measured.
- **State** is request-scoped. No shared mutable singleton, no hook that outlives the request.
- Conflicting writers are resolved by an approved deterministic precedence or rejected. They are never summed blindly.
- A form that adds host weights (an extra expert, a router row) is a new host model artifact under `neural-recurrence.md`, not a binding.

## Why a binding is not a Neural Program

CX-36 v1 describes `invoke(handle, typed_input) -> InvocationResult` and prohibits serialized live model state; cross-model cache transfer and latent-state synthesis are outside that format (CX-36 sections 9, 12, 16). A binding has no typed call boundary: it intervenes during the host's own generation. v0.4 therefore keeps it as a Forge artifact and adopts these CX-36 rules by reference:

- canonical JSON `axon.cjson/1`; decimal quantities as strings;
- identity `SHA256("FORGE-WSB" || 0x00 || "v1" || 0x00 || canonical_manifest)`, with no self-reference;
- evaluation, reliability and admission detached from the artifact bytes;
- the strict-reader rules of CX-36 section 8 for any packaged payload.

A separable learned component with typed input and output (a call gate, a retry-benefit probe) SHOULD be a `.np` and is listed in `packaging.learned_component_refs`.

## Governance

- Programmed coefficients are immutable in training. A changed core is a new core.
- Parameter allow-lists are verified by tensor hash before and after, not by name.
- No training edit happens in a serving process.
- `latent_replace` is research-only: explicit opt-in, transactional replacement, recomputation from the earliest affected position, and an independent external oracle for any claim.
- A learned probe may request a retry or an external check. It never certifies correctness.

## Qualification

Four separate questions: is the algorithm exact, is the binding correct and the trigger applicable, is the end-to-end task correct, and is there a measured lifecycle benefit. Mandatory comparisons: host alone, optimized native tool, in-process native tool, weight-space fixed core. If native wins, the weight-space form stays research-only.

## Execution

CERE Inference owns hooks, tensors, caches, batching and request state (`runtime-seam.md`). Cache identity includes the binding set. A mid-stream binding change may require a new prefill.
