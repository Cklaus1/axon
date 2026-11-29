# Performance Compiler

The Performance Compiler looks for a cheaper implementation of a fixed contract and reports what it measured.

## Stages

1. **Profile** representative traces. Separate queue, retrieval, prefill, decode, solver, verification, fallback and external I/O. Overlapping spans are not added as wall time.
2. **Generate** competing implementations from the simple reference: deterministic algorithm, native CPU, device kernel, bounded solver, weight-space core, learned module (through CX-23), hybrid, pathway graph.
3. **Lower and rewrite** under the rules in `pathway-graph.md`.
4. **Measure** each variant against the incumbent on a development workload, with the direct native baseline and the no-Forge overhead. Include setup, compilation, memory residency, cold cache and fallback. Keep failures, timeouts and rejected trials.
5. **Hand off** to locked evaluation (CX-20/CX-21). The compiler has no access to the locked test, cannot edit criteria, and cannot repeat a locked-test read for tuning (G20-locked-test).
6. **Submit** the report as an evidence payload. Shadow, canary, activation and rollback are CX-11.

## Report rules

- Candidate and incumbent are identified by immutable reference.
- `tasks_total` is the whole population. Success, acceptance and false acceptance are counted against it.
- Every metric is a decimal string with a unit, or `null` with `unknown_reason`. Zero is a measurement, not a default.
- Reduced work and faster execution of the remaining work are reported separately.
- Discovery, training, compilation, evaluation and failed research are recorded and reported both amortized and unamortized.
- `recommendation` is `SUBMIT`, `HOLD` or `STOP`. It is advice to the proposer. `is_admission` is always `false`.

## Metrics

All-task verified success; accepted fraction; false acceptance among accepted and across all tasks; abstention; time to a committed correct result with failures censored at the deadline; p50/p95/p99 with the sample count; loaded throughput in verified tasks per second; tokens (prompt, generated, forced, cached); model invocations, recurrent passes, branches, attempts, verifier calls; CPU and device time; peak and resident memory; energy only if measured; cost per verified success, undefined at zero successes; cancellation requested against acknowledged; instrumentation overhead.

## Economics

For N requests, discovery cost D, maintenance M and a positive measured per-request saving s, break-even is `ceil((D + M) / s)`. With a non-positive saving there is no break-even. Report a constrained Pareto set; do not combine incompatible units into one score (CX-22 section 6). Count only calls the incumbent actually makes (CX-22 v0.20).

## Boundary with CERE Inference

Forge optimizes how much work a task needs: which implementation, which graph, how much verification, which route. CERE Inference optimizes how fast the remaining model work runs. A proposal to change the runtime is a repository change made through the coding workflow and released under the runtime's own authority.

## Stop rule

Offline optimization is bounded and stops on repeated non-gains or an exhausted research budget. Cheap deterministic optimization is tried before a learned policy.
