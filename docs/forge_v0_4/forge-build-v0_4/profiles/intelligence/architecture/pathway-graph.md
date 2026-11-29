# Pathway graphs

A pathway graph composes capabilities into one typed execution plan for a recurring task.

## Contract

- Nodes reference registered capability revisions by immutable identity, never by mutable name.
- Each node declares its effect class (`pure`, `read_only`, `effectful`), an iteration bound and whether it is a cancellation point.
- Edges are typed. A conditional edge names the predicate that guards it.
- The graph names an entry node, a fallback and the verification obligations that the composed result must satisfy.
- Loops are bounded. Unbounded recursion is invalid.

## Fast path and novel path

```text
fast:  match -> applicability guard -> execute -> required independent checks -> accept or fall back
novel: discover -> several approaches -> strong verification -> generalize -> compile -> qualify -> submit candidate
```

One solved task is not a problem family. Fast-path coverage and out-of-domain false acceptance are measured. A fast path may simply not exist for a novel task.

## Rewrites

| Rewrite | Allowed when |
|---|---|
| constant folding, partial evaluation | inputs are pinned and the node is pure |
| common-subexpression elimination | identical input, contract, environment and scope; node is deterministic and pure |
| dead-node elimination | no effect, dependency, required evidence or audit obligation is lost |
| fusion | equivalent numerical semantics; intermediate evidence and cancellation boundaries preserved; unfused variant compared |
| batching | compatible pure calls; per-request deadlines and isolation preserved |
| memoization | verified deterministic result; canonical identity; current revocation state; scope isolation |

Stochastic and stateful nodes are not interchangeable. Speculative execution has no external side effects, and speculative branches stay disabled until separately qualified (CX-26 G26-r22-speculation-disabled).

## Result states

A pathway run reports one of the CX-26 section 6 states: `CompleteComposition`, `PartialComposition`, `NoSuitableCandidate`, `NeedMoreObservation`, `BlockedByAuthority`, `InvalidComposition`, `GenerateFallback`. They are not collapsed into one failure. A graph never certifies its own result (CX-26 section 7).

## Composition is re-verified

Qualified parts do not make a qualified whole. The composed graph is verified end to end against its obligations and compared with the direct native baseline, including routing coverage, idle overhead and lifecycle cost.

## Economics

`C_total = discovery + compilation + maintenance + N * (routing + execution + validation + escalation)`, measured over the actual population including ineligible cases and fallbacks. Break-even is claimed only at matched correctness.

## Ownership

Composition semantics, result states and the composition verifier are CX-26. Execution is CX-04 AIR, which rejects cycles, unbounded iteration and invalid speculative regions (G04-schema). Routing between a pathway and its alternatives is CX-34 scheduling. Registration is CX-34; admission is CX-11. Forge owns the serialized graph contract and the compiler that produces candidates.
