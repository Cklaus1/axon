# Fault-localization labels (dev split only)

**Dev-only.** Every row here is a dev task of `../corpus/` (65 tasks). The held-out split (35 tasks) was not read
for design, features, training or tuning: `tools/ranker_labels.py` filters the manifest by `split` before it opens
any task file, reference or run report, and builds every path from dev task names. Nothing here is a held-out
number.

**Candidate only.** The logistic ranker below is a candidate ForgePrimitive. It is not promoted, not registered and
not called by `cortex repair`, whose order is still the spectrum order of `crates/axon-cortex/src/locate.rs`.

## Why

FI-90 run D2: with one candidate, `cortex repair` patches only the spectrum ranker's top function. In 8 of 20 D2
dev tasks the defect was in the #2 or #3 function (and `fx-0c42763b`'s at #4). In 4 of the 8 the scores tied and
the name order decided. These files turn that into labels.

## Files

- `labels.jsonl`: one row per (dev task, function in the `cortex locate` ranking), 329 rows over 65 tasks.
  - `task`, `split` (`dev`), `function`, `task_sha256`;
  - `label`: 1 when the reference fix (`../corpus/references/<task>.ax` diffed line by line against
    `<task>/task.ax`) changes this function's body, else 0. `truth` lists the changed functions. **The reference
    diff is the ground truth**; on all 65 dev tasks it names exactly the manifest's `symbol`;
  - `features`: `score` (Ochiai, from `cortex locate --json`), `rank` (spectrum order, 1-based), `n_candidates`,
    `is_top`, `score_gap` (top score minus this one), `tied_count` (candidates with exactly this score, itself
    included), `ef`/`ep` (failing/passing checks reaching it), `n_failing`, `n_passing`, `call_depth` (fewest calls
    from a failing visible check, 1..4), `called_by_failing_test` (depth 1), `calls_failing_test`,
    `callers_in_ranking`/`callees_in_ranking` (direct call edges to/from other ranked candidates),
    `tied_reached_by` (tied candidates that reach it through calls), `body_lines`, `body_bytes`;
  - `evidence`: what runs D and D2 did with this function, per arm: `rejected` (with the proposal number and
    rejection), `accepted` (`verified_done` patched it) or `no_verdict` (tried, no check verdict, e.g. a reply cut at
    the cap). A run's input copy of the task that differed from the corpus would add `task_differs`; none did.
    Evidence is supporting only; no label or feature reads it.
- `results.json`: the evaluation below, with each order's per-task rank of the truth and the full-dev logistic
  weights.

A row with `"function": null` and `absent` would mark a task whose truth is not in the ranking; there are none.

## Reproduce

```sh
B=$CARGO_TARGET_DIR/release   # cortex and axon built from this tree
python3 -B crates/axon-forge-intel/tools/ranker_labels.py extract --cortex $B/cortex --axon $B/axon
python3 -B crates/axon-forge-intel/tools/ranker_labels.py eval
```

`extract` runs `cortex locate --json --check <hidden check>` on a scratch copy of each dev task (the hidden check is
excluded from the spectrum, as in `cortex repair`), recomputes the call graph with a port of `locate.rs`'s reach,
and stops if the port's Ochiai score differs from the one `cortex` printed for any row. Run evidence is read from
`--run NAME=OUT=TASKS` (default: D at `/var/tmp/r51-tmp/FX/rund`, D2 at `/var/tmp/r51-tmp/FX/rund2`). `eval` needs
only `labels.jsonl`. Both are deterministic: two runs of each gave byte-identical `labels.jsonl`, `results.json` and
output (extraction built at `a3244b1b`).

## Results (leave-one-task-out, dev only)

| order | dev top-1 | dev top-3 | D2 top-1 | D2 top-3 | dev top-1 vs spectrum |
|---|---|---|---|---|---|
| spectrum | 40/65 (61.5%) | 59/65 (90.8%) | 11/20 (55.0%) | 19/20 (95.0%) | - |
| callee-first | 44/65 (67.7%) | 60/65 (92.3%) | 12/20 (60.0%) | 19/20 (95.0%) | +5 -1, sign p=0.219 |
| logistic (LOTO) | 42/65 (64.6%) | 60/65 (92.3%) | 12/20 (60.0%) | 17/20 (85.0%) | +4 -2, sign p=0.688 |

- **spectrum**: the order `cortex locate` reports: score, then name.
- **callee-first**: score, then within a tie the candidate more tied candidates reach through calls (callee before
  caller), then name.
- **logistic**: class-weighted L2 (λ=1) logistic regression on standardized features (`score`, `score_gap`,
  `is_top`, `tied_count`, `call_depth`, `called_by_failing_test`, `callers_in_ranking`, `callees_in_ranking`,
  `tied_reached_by`, log `body_lines`, log `ep`), fitted by Newton's method on the 64 other dev tasks; ties by
  spectrum order. Hyperparameters were fixed before the first run and not tuned.
- The D2 columns are the 20 dev tasks of run D2, a subset of the 65 (not independent of them).

The D2 tasks where spectrum's top was wrong (truth rank under spectrum / callee-first / logistic):

| task | spectrum top | truth | tied with top | ranks |
|---|---|---|---|---|
| fx-2290fa8f | apply | has_applied | yes (4-way) | 2 / **1** / 2 |
| fx-47083da2 | discount_cents | round_div | yes (2-way) | 2 / **1** / **1** |
| fx-20b6b65b | gcounter_increment | gcounter_new | yes (3-way, no call edge) | 2 / 2 / 2 |
| fx-22d5bcbc | item | line_net | yes (truth is the caller) | 2 / 2 / 2 |
| fx-0b61100e | replicated_converged | replicated_converge | no | 2 / 2 / 2 |
| fx-0dd6b12c | line_tax | item | no | 2 / 2 / 4 |
| fx-090d514d | observational_effect_per_unit | causal_effect_per_unit | no | 3 / 3 / 4 |
| fx-24de6058 | agent_alive | agent_step | no | 3 / 5 / 5 |
| fx-0c42763b | invoice_totals | tax_rate_bp | no | 4 / 3 / 3 |

## Reading

- Neither alternative is shown better than spectrum: on 65 tasks, callee-first's +5/-1 top-1 has sign-test
  p=0.22 and the logistic ranker's +4/-2 p=0.69. Callee-first fixes 2 of the 4 D2 ties; the other two have no call
  edge between the tied functions or have the bug in the caller. It also moves 4 dev tasks' truth down
  (`fx-303c41d7` from 1 to 2).
- The learned ranker does not beat the one-line tie-break and loses top-3 on D2 (17/20 against 19/20). With one
  positive per task and 65 tasks it is a starting point for labels from more runs, not a replacement.
- Top-3 is already 59/65 under spectrum: a walk over three candidates reaches most defects; the order mostly
  decides cost, not reach.
