# Guard

Guard validates a software change with reproducers and reports evidence. It does not merge.

## Inputs

Repository snapshot reference, base revision, the authorized diff (staged, unstaged and untracked as requested), requirement identifiers, test and environment lock, budget and minimum evidence. All supplied by the coding workflow owner under its own permissions.

## Procedure

1. Snapshot base and changed states, dependency locks and fixtures.
2. Where a frontend lowers to SIR, compute a `SemanticDiff` (Forge Semantic). Otherwise use the text diff.
3. Generate reproducible tests for edge, state, concurrency and contract regressions.
4. Run base and candidate in isolation through the CX-13 seam. A worktree alone is not isolation.
5. Classify each reproducer.

| Base | Candidate | Classification |
|---|---|---|
| pass | fail | demonstrated regression |
| fail | fail | pre-existing or environmental |
| pass | pass | no failure reproduced |
| missing | any | inconclusive |

6. Confirm independently that a failing reproducer is relevant to the specification.
7. Detect flakiness with repeated controlled runs.

## Rules

- Suspected risks are reported separately from confirmed defects.
- An arbitrary failing test is not proof of a defect.
- A repair is a proposed patch. It is applied only by the workflow owner, after the full mandatory suite, and user changes are preserved.
- Stable reproducers are re-run against every repair.
- Reuse across repositories is of the bug class, never of the exact patch.

## Output

Patch or artifact reference if any, tests, `IntelligenceEvidencePayload` records of kind `guard_regression`, unresolved risks and a status. MiCode owns the decision and the repository effect (CX-16; G16-r23-forge-loop).
