# ForgePrimitive contract

A ForgePrimitive is a non-neural capability: deterministic function, algorithm, symbolic or SMT solver, solver configuration, oracle, certificate checker, reducer, diagnostic or recovery procedure, dataset, performance model, or weight-space core.

## Logical interface

```text
manifest() -> ForgePrimitiveManifest
supports(input, context) -> Applicable | Unsupported | Unknown
estimate(input, context) -> ResourceEstimate
execute(input, context, cancellation) -> ExecutionResult
```

This is a logical interface, not a binary ABI. Host-language traits and service adapters may implement it.

`verify` is deliberately not a method of the capability. Verification is performed by the verification engine against an independent oracle and yields an `IntelligenceEvidencePayload`. A capability never certifies itself.

## Values

Inputs and outputs are typed: exact integer or rational scalars, strings, structured records, tensors with declared shape, dtype, device, layout and ownership, repository snapshot references, artifact references. Executable objects are never deserialized implicitly. A tensor handle has an explicit lifetime and device.

## ExecutionResult

`SUCCESS | ERROR | TIMEOUT | CANCELLED | UNSUPPORTED`, with output, resource usage, reproducibility metadata (seed, model and configuration identity where stochastic) and an execution receipt reference when the run was isolated. `SUCCESS` means the implementation returned. It does not mean the output is correct.

## Manifest rules

- `implementations[]` each bind a backend, an artifact digest and a numeric profile. `learned` is always `false`.
- `reference_implementation_id` names one implementation. Others are qualified against it by differential test.
- `applicability_guard_ref` names executable code admitted separately. Text descriptions are documentation.
- `fallback` is either a capability reference or `refuse`.
- `authorities` restates the delegated owners. The manifest has no status field: registration is a CX-34 view and lifecycle is CX-11.

## Registration

A ForgePrimitive enters the CX-34 registry as a `CapabilityArtifact` only through CX-11 admission (G34-admission-only). The manifest fields map onto the CX-34 record: contract, types, applicability, effect ceiling, fallback. Forge does not keep a registry; it may keep a revision-bound projection.

## Initial set

Answer normalizer, exact equivalence checker, consensus reducer, reference comparator, differential tester, mutation tester, counterexample generator. Each has a native reference implementation first. Existing reliable libraries are preferred to rewrites.
