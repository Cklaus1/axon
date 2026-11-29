# Loop strategies

Forge defines the policy of a task-level verification loop. It does not define a runtime that executes one.

## Why no Forge loop runtime

A loop runtime needs durable state, fencing, checkpoints, budget reservation and cancellation. Those exist or are specified elsewhere: Compute Fabric journals intent before effect and reserves in aggregate; the Cortex closed loop holds the policy pointer and authority epoch; MiCode runs the coding cycle. A Forge-owned loop state machine and ledger would be a second owner for each.

## What Forge supplies

An `IntelligenceStrategyProfile` bound to a canonical `StrategyArtifact` (Cortex v0.23, kinds `search`, `repair`, `routing`, `evaluation`):

- the wave plan: guarded fast path; independent methods with small adaptive fan-out; fresh-context retry with an evidence dossier; repair or new representation; stronger model or solver; return inconclusive;
- bounds: depth, concurrent children, iterations, retries;
- termination rules: repeated identical action, no evidence gain, cycling state, repeated tool error;
- the verification plan each wave must satisfy.

Fan-out defaults are optimization parameters and are benchmarked, not assumed.

## What the executor must guarantee

Stated as requirements on the workflow owner and Compute Fabric, not implemented by Forge:

- one atomic account for all work of a request, including speculative, cancelled and fallback work;
- child loops inherit narrowed permissions, the parent's absolute deadline and a carved-out budget, never a copy of the parent budget;
- terminal states are immutable; recovery is a new attempt;
- an effectful action is idempotent or compensated, and replay does not repeat it;
- cancellation is requested and then confirmed; work is charged until confirmation.

## Acceptance

A loop may reach "candidate meets contract" from engine evidence. Acceptance of a task result belongs to the independent verifier that owns completion for that workflow. A loop never accepts its own result, and a task failure never grants new permission.

## Failure records

A failed attempt records the exact artifact digest, environment, condition, error class and reproducer. A clean reset keeps verified facts and actionable failures and drops unsupported hypotheses. These are CX-32 evidence, including the negative evidence (CX-32 section 4).

## In-stream attempts

Several attempts inside one generation call (retry, voting, position reset) are a runtime execution mode of a weight-space binding, not a loop strategy and not model recurrence. They consume tokens sequentially and are budgeted and reported as such.

## Offline improvement

Search over capabilities, policies, graphs and weights is CX-29 self-application using CX-33 experiments. Forge proposes candidates. Evaluator, held-out data, permissions and the admission rule are outside candidate control.

## Open

The executor for loops outside coding is not identified. The "external Recursive Looper" named by CERE Forge v0.5 was not found as code in the `cere` repository.
