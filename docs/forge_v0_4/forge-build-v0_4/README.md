# Forge Build Files v0.4 (DRAFT)

**Forge is the candidate compiler for Axon and CERE.** It compiles programs and recurring cognition into cheaper, verifiable artifacts and hands them to the existing Axon owners for evidence, admission and activation. It promotes nothing itself.

Status: draft specification package. No runtime, model or benchmark was executed. Nothing here is implemented. All interfaces are proposed.

## What changed from v0.3

- The product name is **Forge**. "Axon Forge" remains valid as a reference to v0.3.
- Forge now has two profiles:
  - **Forge Semantic**: program semantics. This is Axon Forge v0.3, unchanged and included by hash reference (`profiles/semantic/README.md`).
  - **Forge Intelligence**: cognition, verification and weight-space compilation. New in v0.4 (`profiles/intelligence/SPEC.md`). It is the implementation package for Cortex CX-22 and CX-23 and absorbs the non-duplicated part of the CERE Forge v0.5 specification.
- The v0.3 ownership rule is unchanged and now covers both profiles (`OWNERSHIP.md`).

## Forge owns

Everything v0.3 owned, plus for the Intelligence profile:

- the MicroMachine contract for non-neural capabilities (functions, solvers, oracles, reducers);
- the verification engine: execution consensus, differential, property and mutation checks, oracle handling;
- Guard: reproducer-backed change validation;
- pathway graphs and their compilation;
- weight-space compilation: circuit cores and host bindings;
- the Performance Compiler: competing implementations and measured qualification reports;
- Forge Intelligence conformance.

## Forge delegates

Unchanged from v0.3: experiments to CX-33, evidence to CX-32, grants to CX-03, isolation to CX-13, admission and promotion to CX-11/CX-18, resources to Compute Fabric / CX-34, self-improvement policy to Cortex CX-29, coding workflow to MiCode / CX-16.

Added in v0.4:

- specialization selection -> **CX-22**;
- learned-function lifecycle -> **CX-23**; `.nps`/`.np` format and identity -> **CX-36**;
- capability registry and scheduling -> **CX-34**;
- model execution, residency, kernels, batching, per-request state -> **CERE Inference**.

The durable rule is unchanged:

> **Semantic invariants are contracts. Implementations and optimization strategies are candidates. External Axon owners decide evidence, authority, and promotion.**

## Read order

`SPEC.md`, `OWNERSHIP.md`, `profiles/intelligence/SPEC.md`, `MIGRATION_v0_3_TO_v0_4.md`, `integration/`, `schemas/`, `conformance/`. `SOURCES.md` lists exactly what was read to write this draft and what was not.

## Validate

```bash
python3 -B tools/validate_package.py
```

The validator checks package structure, schema well-formedness, fixtures and input hashes. It does not test any runtime behaviour.
