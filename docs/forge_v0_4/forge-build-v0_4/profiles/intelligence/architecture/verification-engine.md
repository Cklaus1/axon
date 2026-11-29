# Verification engine

The engine runs candidate results against independent checks and reports what was observed. It decides nothing about admission.

## Evidence classes

| Class | Observation |
|---|---|
| E0 | assertion by the producer |
| E1 | model judgment |
| E2 | agreement between executions |
| E3 | independent executable property, regression or differential test |
| E4 | trusted oracle |
| E5 | formal certificate checked by a certificate checker |

The class labels the observation. Coverage, assumptions, oracle independence and test identity are stated per payload. A payload proposes a CX-32 claim type; CX-32 rules decide it. `VerifiedProperty` requires the protected verifier that owns the property.

## Statuses

- Execution: `SUCCESS | ERROR | TIMEOUT | CANCELLED | UNSUPPORTED`.
- Verification: `PASS | FAIL | INCONCLUSIVE | NOT_RUN`.
- Admission is not a Forge status.

Infrastructure failure, invalid input and real defect are kept distinct. A skipped check is recorded as `NOT_RUN`.

## Consensus reducer

- Consume all completed results available in an event batch, then evaluate cancellation.
- Distinguish pending, cancelled, timed out, failed and passed.
- Count only methodologically distinct eligible results.
- Conflicting eligible results prevent fast acceptance.
- The result is invariant under permutation of event order, including same-tick conflicting completions.
- A fallback extraction or prose tie-break is never labelled mechanically verified.
- Cancellation propagates to the model backend and the sandbox. An acknowledgement is not evidence that work stopped (CX-13). Work is charged until the stop is confirmed; unconfirmed work stays a reserved liability and is never counted as zero (G13-r22-billing-settlement).

## Exact comparison

Typed parsing, exact rational arithmetic, bounded symbolic transformation. Integer or rational equality, algebraic equivalence under stated domain assumptions, and approximate comparison under an explicit tolerance are three different checks. Units, sets, tuples and order semantics are preserved. No unsafe expression evaluation.

## Coding checks

- Existing and pinned tests stay authoritative. Trusted tests are never dropped.
- A generated test that fails every candidate may be wrong; it is quarantined with its reasoning, not silently removed, and candidates are not assumed correct.
- Differential fingerprints cover return values, types, exceptions, ordering, state changes and file writes, with bounded normalization.
- Mutation testing measures how well an oracle discriminates. It is not proof.
- Ranking applies hard gates first, then evidence quality, then correctness coverage and resource use. Shorter code is not preferred over correct code.

## Escalation

A verification plan is a strategy profile (`loop-strategy.md`). When no candidate meets the contract the result is `FAIL` or `INCONCLUSIVE`. It is never upgraded.

## Selecting a cheaper plan

The engine MAY choose the cheapest plan that satisfies every mandatory obligation. It MUST NOT drop or weaken an obligation because of confidence or cost.

## Isolation and receipts

Untrusted generated code runs through the CX-13 seam only. A protected check used as evidence carries the external execution receipt reference. If isolation is unavailable the check is `NOT_RUN`.
