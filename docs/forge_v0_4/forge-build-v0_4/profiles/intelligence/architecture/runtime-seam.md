# Runtime seam

The boundary between Forge Intelligence artifacts and the model runtime that executes them. CERE Inference is the runtime this draft was written against. Everything here is a requirement on a runtime, not a description of one.

## Capability projection

Forge reads a `RuntimeSeamCapabilities` record: a revision-bound, epoch-stamped projection of what the runtime reports. Each operation is `supported`, `unsupported` or `unknown`. `unknown` is treated as `unsupported` for protected work. The record is not a grant.

| Operation | Needed for |
|---|---|
| `cancel_ack` | early branch termination with truthful accounting: acknowledgement and confirmed stop are reported separately |
| `per_request_accounting` | per-request and per-branch tokens, passes, device time |
| `adapter_load` | Neural Programs over a shared base (CX-23 section 6) |
| `activation_read` | binding readers, learned probes |
| `residual_write` | binding writers |
| `recurrence_profile` | R1 pass-depth experiments |
| `tensor_handles` | typed tensor transport without a host round trip |
| `offline_enforced` | CX-36 `offline_required` at the host boundary |

## Loading

- Artifacts are resolved by immutable identity. A mismatch in artifact bytes, base, tokenizer, template, precision or runtime profile refuses and names the mismatched component.
- A missing or corrupt learned artifact refuses or takes the registered fallback as a new, visible invocation. The bare base model is never run under the specialized artifact's identity.
- No installer, arbitrary deserializer or package-supplied callback runs at load.
- Only a release with a current CX-11 admission is eligible for protected dispatch. Revocation is rechecked at dispatch, including on cache hits.

## State and caches

- Read-only base weights may be shared. Adapter binding, binding registers, KV and recurrent state, and temporary buffers are scoped to the exact artifact, target, caller, project and epoch.
- A prefix computed under one adapter or binding set is not reused under another without a validated compatibility contract.
- Cache identity includes host, tokenizer, binding set, numeric profile, recurrence profile and scope.
- A latent write invalidates the dependent cached region.
- Selection is frozen for an invocation. Hot swap is a new deployment revision; in-flight work drains or reconciles under its original revision.

## Accounting

Queue, prefill, decode, verification and wall time are separate. Model tokens and binding-forced tokens are separate. A metric the runtime cannot attribute is reported as unknown, not zero. Speculative, cancelled and fallback work is charged.

A cancel acknowledgement is not evidence that work stopped (CX-13, cancellation and recovery). The runtime reports the confirmed stop and the work done up to it. A late result after cancel or deadline is never applied (G13-ace-attempts).

## Protected backend

A model runtime used for protected work is a CX-13 protected external backend: pinned source, model, tokenizer and encoder identity, authenticated principal, transport policy and cache isolation between scopes (G13-adoption). Embedded inference is not a sandbox; untrusted model or container parsing does not run inside a grant signer or verifier process.

## Scope binding

A dispatch carries:

```text
ScopeBinding {
  axon_principal_ref,
  axon_project_ref,
  runtime_scope_id,
  policy_generation
}
```

The runtime scope identifier is an enforcement key local to the runtime. It is never a grant and never substitutes for the CX-03 check: holding a runtime handle adds no capability (G03-r22-authority-intersection). Proposed issuer: the CX-13 trusted parent, which already binds the principal into each `JobManifest`. The runtime never issues or widens a binding. Owner acceptance is open.

## What the runtime never does

Promote, register, or admit an artifact; lower a verification obligation; activate a binding or adapter from a model's request; mutate serving weights from a training job.

## Observed in CERE at `5def694` (static reading only)

- A versioned C executor ABI exists (`executor/include/cere_executor.h`).
- Request and trace schemas carry an auth `scope_id`.
- An execution-capabilities schema exists; it was not mapped field by field to the table above.
- One model family has a native looped layer range with a fixed pass count in its configuration.
- No sandbox, signing or admission code was found, consistent with CERE being mechanism and not policy.

Whether any operation in the table is supported today is `unknown` until checked against the runtime.
