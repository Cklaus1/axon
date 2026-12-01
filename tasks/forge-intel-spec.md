# forge-intel - spec (FI-0..FI-11): build the Forge Intelligence profile that Axon can build alone

**Status: BUILT 2026-11-29: FI-0..FI-11 built (branch `fi/a`, last code commit `060f6f44`); of the needs-human rows
(section 4), FI-96 and the receipt half of FI-97 were built afterwards by owner decision and the others stay
open.** Authorized 2026-11-29: build requested by the owner ("use build-loop to
complete everything end to end for the axon with this spec"). Base `forge-v0.4` `85178221`. Integration branch
`fi/int`. Harness: `tasks/build-loop-fi.md`. Vector map and deviations:
`docs/forge_v0_4/forge-build-v0_4/IMPLEMENTATION_STATUS.md`.

Source: the Forge v0.4 draft package, `docs/forge_v0_4/forge-build-v0_4/` (called PKG below). Normative texts:
`PKG/SPEC.md`, `PKG/profiles/intelligence/SPEC.md` (ISPEC), `PKG/profiles/intelligence/architecture/*.md`,
`PKG/interfaces/forge-intelligence-api.md` (API), `PKG/schemas/*.schema.json`, `PKG/conformance/` (fixtures and
vectors I001-I032), `PKG/BUILD_PLAN.md` (phases P0-P3), `PKG/OWNERSHIP.md`.

### Step 1 review

Forty findings: AuditForgeSpec A1-A20 (`/var/tmp/r51-tmp/FI/review-audit.md`) and DevloopForgeSpec D1-D20
(`/var/tmp/r51-tmp/FI/review-devloop.md`). **40 accepted, 0 rejected.** Each change below carries
`[REVISED: <id>]`. Blockers: A1 (strategy mapping), A2/D2 (binaries, fixture tasks), A3 (evidence and receipt
references), D1 (manifest class), D3 (package validator baseline).

## 1. What this run builds, and what it cannot

Forge Intelligence is a candidate compiler. It owns six things (ISPEC sections 3-8) and no authority: it never
registers, promotes, admits, activates or releases anything. This run builds every part of BUILD_PLAN P0-P3 that
needs only the Axon repository. The parts that need another owner, another repository or a model run are listed in
section 4 as `needs-human` and are excluded.

Facts the design rests on (verified by the two reviews; file:line in their appendices):

- No Rust type exists for a CX-34 capability registry, a CX-32 evidence graph, `StrategyArtifact` or Neural Programs.
- A canonical experiment is `experiment_id` (TaskId charset) plus `plan_ref` (`cl22:<64 hex>`), from
  `axon_loop::plan`. `PilotPlan` is `deny_unknown_fields`; it has no slot for a Forge profile.
- A canonical reference is a `Ref`: `^(cl22|acf1|sha256):[0-9a-f]{64}$` (`axon-loop-contracts/src/ids.rs`).
- Strict JSON and the `cl22` digest live in the leaf crate `axon-canonical`. `axon-loop-contracts` adds a closed
  schema-keyword subset that refuses `$ref`/`$defs`/`contains`, and links `axon-cortex`.
- The existing coding loop is `cortex repair`, with offline generators (`literal:`, `cmd:`, `none`). It has no flag
  for waves, concurrency, depth or retries `[REVISED: A1]`.
- `v022_refusal_coverage.py` scopes a crate in once one of its five root crates, or the guest image build, depends
  on it through a normal dependency `[REVISED: A20]`.

## 2. Design

One new workspace crate, `crates/axon-forge-intel` (library plus one binary, `forge-intel`).

- **Dependencies:** `serde`, `serde_json`, `sha2`, `axon-canonical`, `axon-jobctl` (process groups) `[REVISED: D11]`.
  Dev-dependency: `tempfile`. No new third-party crate. No dependency on `axon-loop-contracts`, `axon-cortex` or
  `axon-loop`. `cortex` and `axon-loop` are reached as child processes only.
- **Contracts have two layers** `[REVISED: A5, A6, A7]`.
  - *Schema layer (FI-1)* accepts exactly what the PKG schema accepts. Parsing is: `axon-canonical` strict parse to
    a value; a hand-written shape walk per type over that value (object versus array, closed key sets, enum strings,
    the four PKG patterns, `minLength`, `minimum`, `minItems`, `uniqueItems`, `oneOf` branches, `if/then`,
    `contains`); then the typed value. The walk runs before typed serde, so a positional array, `{"variant": null}`
    or a sibling field beside a `oneOf` branch is refused. Optional-and-nullable fields keep absent and `null`
    distinct and round-trip byte-identically.
  - *Semantic layer* (`check()` on each type, and the FI-4 builders) adds what prose requires and the schema does
    not: canonical `Ref` form, no dangling `reference_implementation_id`, `entry` or edge endpoint, counts not above
    the denominator, E3-E5 with a non-empty independent oracle. Fixture parity is asserted on the schema layer only.
- **Identity** `[REVISED: A9]`. `forge-intel ref` prints the *document reference*: `cl22` of the canonical bytes.
  That is not the artifact identity. A MicroMachine is identified by `id` plus `revision`, independent of its
  implementations; pathway nodes cite that form. A binding's identity uses the PKG `FORGE-WSB` construction, which
  this run does not compute (FI-94); `ref` on a binding is refused.
- **Evidence and receipts are never minted** `[REVISED: A3]`. No code issues a CX-32 evidence identity, and Forge
  issues no CX-13 execution receipt and must not. Every engine therefore returns an *observation* (a crate-local
  type). An `IntelligenceEvidencePayload` is built from an observation only when the caller supplies
  `axon_evidence_ref`. Classes E3-E5 additionally need a caller-supplied `oracle_ref` and `external_execution_ref`
  and a hardware-isolated execution behind that receipt (stated by the caller; not stated is not isolated). A
  check run by this crate's own child process carries no receipt, and a receipt from a non-isolated execution does
  not count, so either observation is at most E2 with the reason in its `limits`; a protected check is `NOT_RUN`.
  The receipt Forge cites is Compute Fabric's `acf-execution-receipt/1`, for registered checks only (FI-97).
- **Effects:** the library performs no I/O except through the `proc` trait (used by `guard` and `bench`), whose
  production implementation spawns a process group through `axon-jobctl` with a deadline and kills the whole group.
  Library code never looks for a binary and reads no environment variable: `bench` and the CLI take `--cortex` and
  `--axon` paths `[REVISED: D2]`. Nothing writes outside a caller-supplied output directory.
- **No authority (I031)** `[REVISED: A8, D13]`. The scan covers `pub fn` names, trait method names and CLI verb
  tokens. A hit is a whole identifier, or a whole `_`-separated segment, equal to `register`, `promote`, `approve`,
  `activate`, `release` or `admit`. Data names a PKG schema mandates (`register` wire type, `max_register_bytes`,
  `activation_read`, `is_admission`) are outside it and listed in the test. The test asserts a floor on the number
  of functions scanned. `is_admission: false` appears only on the two payloads whose schema has it `[REVISED: A20]`.
- **Numbers:** integers only; fractional quantities are decimal strings (I021). Unknown is `null` with a reason.
- **Tests** `[REVISED: D2, D8, D20]`. One test target per item. Own binary through
  `env!("CARGO_BIN_EXE_forge-intel")`. Sibling binaries only through `script_spawn::workspace_bin`, included from
  `tests/common/mod.rs`; a sibling that cannot be built is a FAILURE, never a skip or `#[ignore]`. Generated-input
  tests use a splitmix64 generator in `tests/common/mod.rs` with a fixed seed list and print the failing seed; small
  domains are enumerated instead. Budget: under 60 s of test time for the crate on a quiet host. No crate test reads
  a gitignored file or needs Python.

Module map: `error`, `proc`, `contracts/` (FI-1), `micromachine/` (FI-2), `verify/` (FI-3), `attach` (FI-4),
`strategy` and `bench` (FI-5), `perf/report` (FI-6), `perf/variants` (FI-9), `guard` (FI-7), `pathway/` (FI-8),
`ws/` (FI-10), `bin/forge-intel.rs` (FI-11). FI-0 declares every module; after FI-1 no lane edits `lib.rs`,
`Cargo.toml`, `Cargo.lock` or the binary `[REVISED: D9]`.

## 3. Items

"Refuses" means a typed error, no partial output, and the next valid call succeeds.

### FI-0 Crate scaffold and repository registration

`[REVISED: D1, D7, D14]` The literal edit list and the ordered acceptance commands are the "FI-0 literal edit list"
section of `/var/tmp/r51-tmp/FI/review-devloop.md`, adopted verbatim: release-manifest class **B** with
`required: ["cargo test --locked -p axon-forge-intel"]` (tests run in gate stage S20, clippy in S14), completeness
row, gate-lanes row, ARCHITECTURE row, `ci.yml` (unenforced), every module declared in `lib.rs`.

### FI-1 Contracts (critical path)

Types, both layers of section 2, canonical bytes and document reference for: `MicroMachineManifest`,
`IntelligenceEvidencePayload`, `IntelligenceExperimentProfile`, `IntelligenceStrategyProfile`, `PathwayGraph`,
`WeightSpaceCore`, `WeightSpaceBinding`, `PerformanceReportPayload`, `RuntimeSeamCapabilities`. Also the cross-lane
types: the error enum, the `proc` trait signature and the `perf` measurement row `[REVISED: D9, A12]`.

Acceptance:
- fixture parity on the schema layer: every case of `PKG/conformance/fixtures.json` matches its `expect` (vectors
  I001-I023). The test asserts the counts (9 bases, 51 cases, 23 vectors); for each rejecting case it asserts that
  the unmutated base validates and that the mutated document differs from the base `[REVISED: D17]`;
- crate-own cases for what the fixtures do not exercise: `pattern`, `minLength`, `minimum`, `uniqueItems`, the
  binding `trained_probe` rule, a positional array, `{"variant": null}`, a sibling beside a `oneOf` branch
  `[REVISED: A6]`;
- **extra proof (critical path):** for each type, parse of the canonical bytes equals the value; the document
  reference is stable across key order and whitespace; a duplicate key, a float and an unknown field are refused;
  absent and `null` `break_even_requests` round-trip differently;
- semantic-layer tests for each rule listed in section 2;
- I031 scan as defined in section 2; I032 compares schema file names and `$id` values with the tracked v0.3 schema
  directory named by `INPUT_LOCK.json` `[REVISED: D18]`;
- a Rust test recomputes `PKG/SHA256SUMS.txt` with `sha2`, so the gate sees package drift `[REVISED: D12]`.

If a fixture and a schema disagree, the schema text wins and the fixture is corrected, recorded in
`PKG/CHANGELOG_v0_4.md`. Every commit that touches PKG runs the package validator, then `--write`, then
`git diff --exit-code -- PKG/integration/INPUT_LOCK.json`, then the validator again `[REVISED: A19, D12]`.

### FI-2 MicroMachine interface and three native MicroMachines

`micromachine-abi.md` logical interface: `manifest`, `supports` (`Applicable | Unsupported | Unknown`), `estimate`
(`ResourceEstimate`: declared worst-case steps and bytes from the manifest, `null` with a reason when undeclared),
`execute` with typed values, a deadline and a cancellation token. A build-time in-process table maps
`id@revision` to implementations; it is not a capability registry.

Three MicroMachines, each with a manifest, a reference implementation and an applicability guard:
1. **answer normalizer** (`deterministic_function`): a raw answer string to canonical form for a declared answer
   type (integer, decimal string, rational, boolean, single-line text). Out-of-type input is `Unsupported`.
2. **exact equivalence checker** (`oracle`): `execute` on two normalized answers of one declared type returns
   `equal` or `not_equal`. Mixed or undeclared types are answered by `supports` (`Unsupported`/`Unknown`), never by
   `execute` `[REVISED: A18]`.
3. **consensus reducer** (`reducer`): added by the FI-3 lane after the reducer exists `[REVISED: A18]`.

Manifest contents for an in-process implementation `[REVISED: A18]`: `artifact_digest` is the `sha256:` of the
implementation's source file bytes, embedded with `include_bytes!`; `applicability_guard_ref` names the guard as
`<id>@<revision>#supports`; `provenance_ref` and the contract references are the document references of checked-in
JSON files under the crate's `manifests/` directory.

Acceptance: unsupported and unknown input never yields a partial answer; `execute` on a cancelled token returns
`CANCELLED` and a later call succeeds; repeated runs are identical; each manifest passes both layers; adding a
second implementation changes the document reference and leaves `id@revision` unchanged.

### FI-3 Verification engine

`verification-engine.md`: `plan`, `run`, `reduce`.
- `plan(contract_ref, obligations, strategy_ref) -> VerificationPlan` (crate-local type): the ordered checks. A
  plan that omits a mandatory obligation is refused, whatever it saves `[REVISED: A17]`.
- `reduce(event_batch) -> ConsensusState` consumes every completed result in the batch before it evaluates
  cancellation, and is invariant to event order (I024).
- Results sharing a declared method identity count once toward agreement, whatever their seed or role prompt.
- Conflicting eligible results block fast acceptance. They are resolved only by a result whose oracle is declared
  independent of every conflicting candidate. Classes E0-E5 are labels and are not compared as an order
  `[REVISED: A17]`.
- A timeout, error, cancellation or exhausted budget is never a pass (I006). Execution status and verification
  status are separate fields end to end.
- `run` returns observations; payloads are built under the section 2 evidence rule (I007).

Acceptance: every permutation of every batch of up to 6 events gives one `ConsensusState`; a cancel event before a
completed result in the same batch still counts the result; conflict, resolution and same-method tests; the
function from execution status to verification status is one total `match`, tested over every status
`[REVISED: A17]`.

### FI-4 Canonical attachment

Builders for `IntelligenceEvidencePayload` (from an observation) and `IntelligenceExperimentProfile`.
`axon_experiment_ref` is the single string `<experiment_id>@<plan_ref>` `[REVISED: A10]`; `axon_evidence_ref` is a
`Ref`. The `Ref` and TaskId matchers are re-implemented in this crate from the cited patterns. A builder refuses a
missing or malformed reference (I004, I008) and a profile whose baselines omit the direct native implementation for
a deterministic capability (I009).

Forge does not write into the `axon-loop` store; the store's owner records Forge documents with `axon-loop forge
attach` (FI-96). Acceptance: refusal tests; one process test registers a
complete pilot document with the real `axon-loop plan register` in a temp store, builds a profile from the printed
`experiment_id` and `plan_ref`, and asserts that `axon-loop plan show` for the parsed-back id returns the same
`plan_ref`, and that a second plan gives a different reference `[REVISED: A10]`.

### FI-5 Fixed loop strategy on the existing coding loop

`loop-strategy.md`. `strategy_profile(strategy_ref, configuration)` builds a bounded profile (I010, I011).

**Closed mapping to `cortex repair`** `[REVISED: A1]`. A profile is executable by this harness only if: `kind` is
`repair`; `waves` is exactly one wave with action `repair`; `bounds.max_depth` is 0; `max_concurrent_children` is 1;
`max_retries` is 0. Then `bounds.max_iterations` maps to `--max-proposals` and the wave's `max_fan_out` (default 1)
to `--candidates`. Any other schema-valid profile is refused with the field named. `termination` and
`mandatory_obligation_refs` are carried into the run record unchanged; the only termination the harness enforces
itself is the deadline.

`bench` (a measurement harness, outside the PKG API `[REVISED: A20]`) runs two arms over a task set, and a third
when `--direct-generator cmd:PATH` is given:
- **baseline:** the profile with `max_iterations` 1 and `max_fan_out` 1;
- **fixed strategy:** the supplied profile;
- **direct_native** `[REVISED: direct-native 2026-11-29]`: the package's mandatory baseline (I009). A repair task
  has no native implementation, so the arm is the generator called directly: the program once per task, no
  `cortex`, no strategy, the task file with the hidden check cut out on its stdin, the whole corrected file on its
  stdout, the run deadline. The harness appends the hidden check and runs the same check; a non-zero exit, a
  timeout, or an empty, cut, non-UTF-8 or hidden-check-naming answer writes nothing and is never a `PASS`. Only
  `cmd:` (absolute path) is accepted; that it reaches the `cortex` arms' model is the operator's statement,
  recorded per row. `crates/axon-forge-intel/tools/direct_openai.py` (python3 stdlib) is the program for an
  OpenAI-compatible endpoint: one call to `$AXON_AI_BASE_URL/v1/chat/completions`, key `$AXON_AI_API_KEY`, model
  `$FORGE_DIRECT_MODEL`, `max_tokens` `$AXON_CORTEX_AI_MAX_TOKENS` (default 1024); non-zero exit on a failed
  call, an empty reply or `finish_reason` `length` (tests: `tests/direct_openai.rs`, a stub server on 127.0.0.1).

Rules `[REVISED: A2, A11, A12, D16]`:
- A task is a directory with one `.ax` file (the function to repair, a visible failing test, a hidden test) and a
  `task.json` naming the file, the hidden check and the answer type. Fixture tasks live in
  `crates/axon-forge-intel/tests/fixtures/tasks/`. Each arm runs on a fresh copy in the output directory.
- Every child gets `--axon <path> --ranker spectrum --audit off --write-prefix <file> --check <hidden> --json` and
  an environment without `OPENROUTER_API_KEY` and `CORTEX_LABEL_LOG`, unless the generator is `ai:`.
- The verdict is not `cortex`'s exit code: after the child ends, the harness runs the hidden check itself on the
  arm's copy with the `axon` binary. The exit code and a reference to the `cortex-repair/1` JSON are recorded as
  the candidate's claim. A table in `bench.rs` maps each exit code (0, 2, 20-29) to an execution status.
- The claim does not embed the `cortex-repair/1` document `[REVISED: report-ref 2026-11-29]`: the document as
  printed is kept as `<arm>/<task>.cortex-repair.json` in the output directory, and `claim.report` is
  `{"path": <that relative path>, "digest": "sha256:<hex>"}` (no `.`, `..` or empty component), or `null` when
  the child printed none that parses. A run record over many tasks stays under `axon-canonical`'s 1 MiB cap.
  `perf report` does not read the referenced documents.
- A row is the FI-1 measurement row: task, arm, execution status, verification status, the claim, proposals used,
  wall time, timed out, cancel requested, cancel acknowledged, and `null` with a reason for tokens, device time and
  peak memory. A child that times out or dies is a row.

`[REVISED: durable rows 2026-11-30]` A run outlives its client (run D, section 7, lost 80 minutes of rows to a
client timeout because `run.json` was written only at the end):
- `bench run` keeps the run in `<out>/rows.jsonl`: a header line (`schema` `forge-intel-bench-rows/1`; the arms with
  profiles and flags, the generator, the direct generator, the tasks and the SHA-256 of each task directory, the
  `cortex` path and leading arguments, the `axon` path, both deadlines, the output cap, the job count), then each
  finished row as one canonical JSON line, synced to disk as it is written. `direct_native` rows are rows like the
  others. The file is locked while the run lasts, and a new run into a directory that already has one is refused.
  The record on stdout is assembled from that file at the end; for a run of one job it is byte for byte the record
  of before.
- `forge-intel bench assemble --out <dir>` prints the record of a run that died (crash, `SIGKILL`, client timeout):
  the rows it finished, `missing` (each unfinished `task` and `arm`, in run order) and the limitation
  `incomplete: N of M rows missing`. A last line cut mid-write is not a row. `perf report` refuses a record with
  either.
- `bench run --resume` runs only the pairs without a row, first removing what an unfinished pair left in the output
  directory. It refuses a missing rows file and a header other than this run's, naming the first field that
  differs: another task set or task content, profile, generator, set of arms, binary, deadline, cap or job count is
  another run.
- `--jobs N` (default 1: one unit after another, as before) runs up to N (task, arm) units at once, taken in run
  order. Rows and record are in run order whatever order the units finish in. With N above 1 the record carries
  `latency_not_claimed: concurrent jobs N`.
- `--salvage-arm` adds the arm `salvage` after `fixed_strategy`: the supplied profile and generator, its `cortex`
  children started with `AXON_CORTEX_AI_SALVAGE=1` (one follow-up request for the final code after a reply cut at
  the cap). Every other `cortex` child and the direct program have the variable removed, so the caller's
  environment cannot turn it on for another arm.
- `[REVISED: model usage 2026-11-30]` When the child's `cortex-repair/1` document carries a `model_usage` block (an
  `ai:` generator), the row keeps it: `calls`, `truncated_calls` (`finish_reason` `length` or `max_tokens`),
  `salvage_calls` (follow-ups marked `salvage`), the totals `prompt_tokens`, `completion_tokens`,
  `reasoning_tokens`, `latency_ms`, `device_ms`, `queue_ms`, and `check_ms` (wall time less model time). A total the
  block gives as `null` stays `null`, never 0. The row's `tokens_generated` is then the total `completion_tokens`
  and its `device_ms` the total `device_ms`, where known; else they keep their unknown reason.
- `--stop-before <unix-seconds>` starts no unit once now plus the mean `wall_ms` of the rows so far (resumed rows
  included) would pass that time. Running units finish and are kept; the record lists the pairs that did not run
  as `missing` with `incomplete: N of M rows missing`, `bench run` exits 4, and `--resume` (with another stop time
  or none: it is not in the header) runs them.

Acceptance: the mapping function over valid and refused profiles; an offline run with `literal:` and inline
`sh -c` stubs on the fixture tasks, every task present in both arms; a hanging stub gives a `TIMEOUT` row with
elapsed at least the deadline and no surviving process in the child's group, with no tight upper bound
`[REVISED: D11]`; the working tree is unchanged after a run.

### FI-6 Performance report

`performance-compiler.md`. `perf::report(measurements, axon_experiment_ref, axon_evidence_ref)` builds a
`PerformanceReportPayload` from measurement rows: every arm reports the all-task denominator, accepted, wrong
accepted, abstained, timed out and both cancellation counts (I022); every lifecycle cost category is present
(I020); unknown metrics are `null` with a reason (I021); break-even is `ceil((D + M) / s)` only when `s > 0` at
matched correctness, else `null` with a reason.

`[REVISED: A4]` The payload schema is closed, so: a stub generator is recorded as an entry in
`measurement_limitations` (`mock_generator: <name>`); the Pareto set over (verified successes, cost, latency) is a
separate crate-local `ParetoView` computed from a report and is never written into the payload.

`[REVISED: cost-not-claimed 2026-11-29]` The cost is not claimed when `device_ms_total` of any arm, or the
`discovery` or `maintenance` lifecycle cost the break-even reads, is unknown: the report writes
`cost_not_claimed: <reason>`, `break_even_requests` stays `null` with its `break_even:` line, and every comparison
below reads verified successes and latency only. An unknown cost is no reason to hold. Recommendation:
- `HOLD` when any arm has a mock limitation, any other required metric or lifecycle cost is unknown, or a named
  baseline has no arm (`baseline_not_measured: <name>`) `[REVISED: direct-native 2026-11-29]`;
- `STOP` when the candidate has fewer verified successes than the incumbent or is dominated by it (on verified
  successes and latency without a cost claim);
- `SUBMIT` when the candidate shows a measured benefit over every measured baseline at matched correctness
  (`baseline_not_beaten: <name>: <why>` otherwise) `[REVISED: direct-native 2026-11-29]` and there is a
  break-even (matched correctness and a measured positive saving) or, without a cost claim, correctness is matched
  and the candidate has strictly more verified successes than the incumbent. Without a cost a latency gain alone
  never submits: a strategy can buy latency with device work the report cannot see;
- `HOLD` otherwise.

`[REVISED: latency-not-claimed 2026-11-30]` The latency is not claimed when a row or the run record carries
`latency_not_claimed:` (concurrent jobs: overlapping wall times measure the neighbours too). The line is carried
into `measurement_limitations`, an unknown wall time holds nothing, and every comparison above reads verified
successes and the cost (the break-even decides as with all three axes), or verified successes alone when the cost
is not claimed either. A run record with `missing` pairs or an `incomplete:` limitation is refused. The comparison
document's `candidate_arm` picks the candidate among the record's arms: a record with `salvage` gives a second
report, `salvage` as the candidate against the same incumbent and baselines, beside the `fixed_strategy` one.

`[REVISED: descriptive metrics 2026-11-30]` Each arm also carries metrics no comparison reads: `wall_ms_total`,
`proposals_used_total`, the throughput `tasks_per_min` and `verified_per_min` (per minute of `wall_ms_total`,
`null` when the latency is not claimed), and from the rows' `model_usage` `model_calls_total`,
`truncated_calls_total`, `salvage_calls_total`, `truncation_rate` and `salvage_rate` (per call), known only when
every row of the arm has the block. `tokens_generated` and `device_ms_total` read the rows' model usage, so once
every arm's rows report device time the cost can be claimed (the lifecycle costs it reads still apply).

Acceptance: denominators equal assigned tasks; integer and decimal-string arithmetic at zero saving, negative
saving and division remainders; dominance including ties; each of the three recommendations reached from synthetic
measurement rows.

### FI-7 Guard

`guard.md`. `check(repo_snapshot_ref, base_rev, diff_ref, requirements) -> GuardReport` `[REVISED: A16]`. The
caller supplies the reproducers and two prepared directories (base and candidate); Guard prepares no snapshot,
generates no reproducer and computes no SemanticDiff (FI-98). Each reproducer runs `k` times per side (default 3)
through `proc`. Per side: `pass` (all pass), `fail` (all fail), `flaky` (mixed), `timeout` (any timeout),
`missing` (not run). Classification:

| base \ candidate | pass | fail | flaky | timeout | missing |
|---|---|---|---|---|---|
| pass | no regression | demonstrated regression | inconclusive | inconclusive | inconclusive |
| fail | fixed by candidate | pre-existing or environmental | inconclusive | inconclusive | inconclusive |
| flaky, timeout or missing | inconclusive | inconclusive | inconclusive | inconclusive | inconclusive |

A suspected risk is reported separately from a confirmed defect. Guard never applies a patch. Evidence payloads of
kind `guard_regression` follow the section 2 evidence rule.

Acceptance: every cell of the table (I026); a timeout is never a pass; the hang test of FI-5 for a reproducer.

### FI-8 Pathway graph compiler and pure rewrites

`pathway-graph.md`. `[REVISED: A13]` The `PathwayGraph` schema holds no port types, constants or outputs, so the
compiler's input is a crate-local `PathwaySource`: nodes with a capability reference, input and output port types,
effect, determinism, an iteration bound, optional constant inputs; typed edges between ports; declared outputs;
entry; fallback; obligations. `compile(graph_source, registry_projection_ref)` checks the source and emits the
`PathwayGraph` projection. The registry projection reference is carried, not resolved (FI-91). Checks: every edge's
type equals both port types; every node has a bound; a cycle is legal only through a node that declares itself the
loop head with a bound; entry and fallback exist; obligations are present (I012, I013).

`rewrite(graph, rewrite, equivalence_evidence_ref)` works on a compiled source and implements constant folding,
common-subexpression elimination, dead-node elimination and memoization for pure deterministic nodes, and fusion
and batching where the caller names the replacement capability reference. Each records an `applied_rewrites` entry
with the evidence reference. A rewrite that would remove an effect, a mandatory obligation or an audit record, or
merge stochastic or stateful nodes, is refused (I027).

Acceptance: positive and refusal tests per rewrite; over every source graph up to 4 nodes from a small built-in
pure operation set, plus seeded larger ones, each accepted rewrite leaves the effect multiset and obligation set
unchanged, and a test-only reference evaluator gives identical outputs before and after.

### FI-9 Performance Compiler variant generation

`[REVISED: A14]` `perf::variants(contract, incumbent, workload) -> CandidateRef[]` enumerates without a model: the
manifest's implementations other than the incumbent, and for a compiled pathway source one *rewrite proposal* per
applicable FI-8 rewrite (source reference plus rewrite name; nothing is applied and no evidence is cited). It
returns references only, ranks nothing and selects nothing. The direct native implementation is an arm of the
experiment profile (FI-4), not a candidate. Learned variants are out of scope (FI-93).

Acceptance: deterministic order; an incumbent with no alternative yields an empty list, not an error.

### FI-10 Weight-space core compiler (research gate)

`weight-space.md`, core only. A typed circuit IR (boolean, bounded integer and fixed-point wires; affine and ReLU
gates; fixed coefficients); a bounds pass that proves every wire stays in its declared range and emits a bounds
certificate; a `native_integer` lowering (I015) and a `sparse_tensor` lowering run by a reference interpreter in
the declared numeric profile.

`[REVISED: A15]` Qualification is three-way: both lowerings against an **independent native reference**, a
hand-written Rust function that does not use the IR. Exhaustive agreement over a declared domain of at most 2^20
points gives `proved_within_domain`; a seeded sample gives `empirically_qualified` for the tested scope.
`approximate` does not exist (I014). `compile_core` returns a core body and a qualification observation; a
`WeightSpaceCore` document is produced only when the caller supplies the evidence references (section 2), with
`micromachine_ref` naming a `weight_space_core` manifest, `native_reference_ref` the reference's manifest entry and
`bounds_certificate_ref` the certificate's document reference. Worked example: bracket-depth counting to a declared
maximum depth. Tests use a domain of at most 2^16 points; the 2^20 threshold is tested once with a trivial circuit
`[REVISED: D20]`.

`fit_binding` exists only as its refusal rule: a refusal when the capability projection reports a needed operation
as `unsupported` or `unknown`, and otherwise "host required" (FI-94).

Acceptance: the bounds pass refuses a circuit whose wire can overflow; exhaustive three-way agreement on the
example; a wrong sparse lowering and a wrong circuit are each caught; a float-profile lowering that loses exactness
past its bound is reported not exact.

### FI-11 CLI, smoke and package status

`forge-intel` verbs: `validate <kind> <file>`, `ref <file>`, `mm run`, `verify reduce`, `guard check`,
`pathway compile`, `pathway rewrite`, `ws compile-core`, `bench run`, `bench assemble`, `perf report`. JSON in, JSON
out, exit 0 on success, 2 on usage, 3 on refusal, 4 when `bench run --stop-before` left an incomplete run.

Smoke (`tests/smoke.rs`, and the run's `<SMOKE_SCENARIO>`), in a temp directory: `forge-intel bench run` over the
fixture tasks with stub generators, `forge-intel perf report`, then `forge-intel validate
performance-report-payload`. Signal: exit 0 three times, equal denominators in both arms, `recommendation` `HOLD`,
a `mock_generator` limitation. `git status --short --ignored` is identical before and after `[REVISED: D19]`.

Closing commit, made before the final strict gate `[REVISED: D15, A19]`: `PKG/IMPLEMENTATION_STATUS.md` maps each
vector I001-I032 to its test or its `needs-human` owner; PKG `README.md` and `MANIFEST.json` state what is
implemented; PKG hashes; manifest `surfaces` and `prerequisite`; completeness row; `CHANGELOG.md`; spec status.
Lanes never edit `CHANGELOG.md` or the status line.

## 4. Excluded: needs-human

| id | item | why it is not built here | recommendation |
|---|---|---|---|
| FI-90 | P0 exit: one frozen model, baseline against fixed strategy | a model run on CERE needs a GPU ticket and the owner's go | `bench run --generator ai:` once after FI-11 |
| FI-91 | P1.3 registration through CX-11 into the CX-34 registry | no registry in code; CX-11 admits only shortlist policies | Cortex owner decision |
| FI-92 | P1.4, P2.2 runtime seam in CERE; runtime vectors I028-I030 `[REVISED: A20]` | work in `ai-cere` (requirements C1-C12) | separate run in `ai-cere` |
| FI-93 | P2.1 learned candidates through CX-23/CX-36 | no implementation; `tasks/neural-programs-spec.md` has a stop in force | owner lifts the stop first |
| FI-94 | P3.2, P3.3 one binding on one host; binding identity | needs CERE interventions and a GPU | after FI-92 |
| FI-95 | Cortex amendment proposals | owner acceptance | review `PKG/integration/cortex-amendment-proposals.md` |
| FI-96 | P0 exit: submit paired results as CX-33 evidence | BUILT (`1d1bac86`, `727d6e12`): by owner decision, Forge results attach to a registered experiment as a side record, not a plan field. `axon-loop forge attach` journals a `forge_attachment` ledger event naming an `IntelligenceExperimentProfile` and optional performance reports and evidence payloads by `cl22:` digest; `axon-loop forge show` reads them back. `PilotPlan`, its schema and every v0.22 file are unchanged, and no plan, freeze, assignment, evaluation, admission or pointer code reads an attachment | an attachment is not CX-33 evidence; submission as CX-33 evidence stays an owner decision |
| FI-97 | CX-32 evidence identity issuance and the CX-13 execution seam `[REVISED: A3]` | CX-13 execution seam: BUILT for registered checks (`crates/axon-forge-fabric`, `17a76df6`): by owner decision the receipt Forge cites is Compute Fabric's `acf-execution-receipt/1`; `FabricRunner` submits a registered check through `axon_fabric::submit` and the outcome cites the content reference of the receipt Fabric recorded. A receipt does not lift a class: E3-E5 also need a hardware-isolated execution, and the adapter states one only when the request required it and the receipt names an isolated Fabric backend. Every run the adapter can make today is on `process_scoped/local-interpreter`, which isolates nothing, so its observations stay E2. CX-32 evidence identity issuance: open, no code issues one and Forge must not mint it | Cortex owner for CX-32; E3 through the adapter needs an isolated Fabric backend that serves a process request (`linux-microvm-protected` serves only the operator-suite form) |
| FI-98 | Guard reproducer generation, SemanticDiff, independent relevance check `[REVISED: A16]` | Semantic profile (Forge v0.3) and a model | after the Semantic profile is built |

## 5. Gates and their cost

`[REVISED: D4, D5, D6]` There is no lane tier: `gate.sh --lane` selects 459 of 459 units here.

| gate | when | cost | inputs that force a re-run |
|---|---|---|---|
| `cargo test -p axon-forge-intel --test <item>` and `cargo clippy -p axon-forge-intel --all-targets -- -D warnings` | every task | measured per item in `tasks/build-loop-fi.md`; budget 60 s of tests | crate source, PKG `conformance/` and `schemas/` |
| process tests (FI-4, FI-5, FI-11) | their lane and every merge | first use per target directory builds `axon`, `cortex`, `axon-loop` | those crates' sources |
| tripwire: axon-core `release_manifest`, `process_control_guard`, `r51_deferred_tests`, `harness_binaries every_script_spawn_in_the_workspace`, `--lib env_registry`, `cli_run architecture_doc_names_every_crate` | every merge to `fi/int` | one axon-core link plus seconds | any `.rs` in the crate, `ARCHITECTURE.md`, the release manifest, root `Cargo.toml` |
| scanners: fmt (4 s), spec ledger (1 s), completeness (1 s), artifact admission (10 s), lockfile, nested crates | every merge | about 20 s | their own inputs |
| `test_gate_lane.py` and `gate_lane.py check` | FI-0 only | 77 s | `gate.sh`, `gate_lane.py`, `governance/*.json` |
| package validator | every commit that touches PKG | 0.1 s; needs the ignored v0.3 zip copied into the worktree `[REVISED: D3]` | PKG files |
| strict gate | baseline, and once on the final head after the closing commit | 55-83 min, host CPU | any change |

No gate in this run is statistical and none uses a GPU or a paid model.

## 6. FI-90 registration (owner go 2026-11-29: Inkling, one GPU0 ticket)

Registered before the first ticket; nothing below is changed after a result is seen.

- **Model and server:** Inkling 2 Mini served by CERE (`ai-cere` main `c6d76d8cc`, lane
  `configs/runtime/native-g0-inkling-fast.toml`, profile `-v85`), model name `Inkling-2-Mini`, on
  `127.0.0.1:18309`. One GPU0 queue ticket, class `long`, bound 2400 s; the client runs under `timeout 1800`.
- **Client:** `forge-intel bench run --tasks crates/axon-forge-intel/tests/fixtures/tasks --generator
  ai:Inkling-2-Mini` with a `cortex` built `--features ai` from the gated head, `AXON_AI_PROVIDER=openai`,
  `AXON_AI_BASE_URL=http://127.0.0.1:18309`, `AXON_AI_API_KEY` the server's per-start token. The strategy profile is
  the smoke test's profile (`tests/smoke.rs`), unchanged. One run; no retry inside the ticket.
- **Arms:** baseline (direct single attempt) against the fixed strategy, the same three fixture tasks (`double`,
  `second-candidate`, `triple`), both arms on the same served model in the same ticket.
- **What is reported:** per arm `tasks_total`, verified successes by the harness's hidden check, inconclusive and
  timed-out runs, the run's limitations, and the `perf report` recommendation as printed. Runtime metrics CERE does
  not attribute (device time, per-choice usage: C3) are reported unknown.
- **Bars:** PATH-OK when both arms complete with no `SpawnFailed` and no run inconclusive for a transport or
  authentication reason, and no row carries a `mock` limitation. Anything else is PATH-FAIL and is reported as such.
- **Kill rule:** a ticket refused by the queue is requeued unchanged; a PATH-FAIL is diagnosed off the GPU before
  any second ticket. At most two tickets under this registration.
- **Not claimed:** n is 3 per arm. No gain, parity or significance statement is made from this run whatever the
  counts are, and the recommendation is not submitted to admission.

### FI-90 result (2026-11-29, ticket 1 of 2; registration above unchanged)

**PATH-OK.** Both arms completed against the served model; no `SpawnFailed`, no transport or authentication
failure, no `mock` limitation. `bench run` exit 0 in under 40 s of ticket; `perf report` exit 0.

| arm | tasks | verified successes | timed out | proposals used |
|---|---|---|---|---|
| baseline | 3 | 2 | 0 | 1, 1, 1 |
| fixed_strategy | 3 | 3 | 0 | 1, 2, 1 |

- Recommendation as printed: `HOLD` (`baseline_not_measured: direct_native`; break-even unknown).
- The one baseline miss is `second-candidate`: `needs_input`, "proposal invalid: empty body proposed for `shift`".
  The strategy arm's second proposal on the same task verified. The cause of the empty body was not diagnosed.
- Unknown, as registered: generated tokens (`cortex-repair/1` reports none), device time, per-choice usage.
- Deviations: the library was mounted from the build-cache entry `fd32e7ef…` (sha `667a0e76…`, the one the lane
  config pins) because `--cache-only` missed; the ticket's stop trap ran from the wrong directory, so the queue's
  orphan guard stopped the container.
- Artifacts (host-local, not committed): `/var/tmp/r51-tmp/FI/fi90/` (`run.json`, `report.json`, `out/`).
- Not claimed: any gain. n = 3 per arm, one run.

## 7. FI-90 phase 2 registration (owner go 2026-11-29: Inkling only)

Registered before any phase-2 ticket; nothing below changes after a result is seen. Server, lane, port, model name,
queue class and ticket mechanics as section 6, except the stop trap runs from the CERE checkout.

- **Corpus:** `crates/axon-forge-intel/tests/corpus/` at the gated head of this registration; split digests in its
  `manifest.json` are quoted in the result. Strategy profile: section 6's, unchanged.
- **Settings (frozen for both runs):** `AXON_CORTEX_AI_MAX_TOKENS=8192`, `AXON_CORTEX_AI_TIMEOUT_MS=300000`,
  `AXON_CORTEX_AI_REASONING_EFFORT` unset (server default), `--run-deadline-ms 600000`, `--check-deadline-ms 300000`.
- **Arms (amended 2026-11-29, before any phase-2 ticket):** `baseline`, `fixed_strategy`, and `direct_native`
  measured through `--direct-generator cmd:crates/axon-forge-intel/tools/direct_openai.py` with
  `FORGE_DIRECT_MODEL=Inkling-2-Mini` against the same endpoint and settings. Device time is unknown, so the report
  runs under the cost-not-claimed rule (owner decision 2026-11-29); its printed recommendation is reported as
  printed and is advice, not an admission. A `direct_native` arm that cannot run is reported, not substituted.
- **Run D (dev, 65 tasks):** one ticket, bound 5400 s (client `timeout 4800`). Purpose: path and settings check, and
  the empty-body diagnosis: count rows whose report says `reply truncated at max_tokens` and rows with
  `empty body proposed`. PATH-OK bar as section 6. Run D results do not change the settings unless PATH-FAIL; a
  settings change after a PATH-FAIL is a new registration.
- **Run H (held out, 35 tasks):** only after run D is PATH-OK, one ticket, bound 3600 s (client `timeout 3000`),
  run once. Primary measure: paired per-task verified success, `fixed_strategy` against `baseline`. Reported:
  both success counts, the discordant pairs (b = fixed only, c = baseline only) and the exact two-sided McNemar
  p-value. Stated as evidence of a strategy effect on this corpus only if p < 0.05 and b > c; otherwise reported as
  no detected effect. Secondary, descriptive only: proposals used, wall time per arm, timeouts, truncations.
- **Kill rule:** at most one requeue per run for a queue refusal or a server start failure; a client timeout counts
  unfinished tasks as failures in both arms and is reported, not rerun.
- **Not claimed:** anything about models other than Inkling 2 Mini on the fast lane, or tasks outside the corpus;
  no cost or break-even (device time is unknown); no admission submission. A printed `SUBMIT` is not a claim
  beyond the McNemar statement above.

### Run D result (2026-11-29; registration above unchanged): PATH-FAIL, client timeout

- Ticket: one GPU0 `long` ticket, binaries from `171f44c1`, `cered` built fresh at `c6d76d8cc` (the registered
  commit; the earlier copy had been pruned), library from build-cache `fd32e7ef…` as section 6. Two earlier queue
  attempts refused before the server started (a wrong guard in the ticket script; the pruned `cered`); no GPU work.
- The client hit `timeout 4800` (`BENCH rc=124`). `bench run` writes `run.json` only at the end, so there is no run
  record and no `perf report`: PATH-FAIL by the section 6 bar. Run H is not run under this registration.
- Read from the per-task `cortex-repair/1` reports and direct responses the bench saved (descriptive only, not a
  run record): about 49-50 of 65 dev tasks reached per arm in 80 minutes.
  - `baseline` 50 reports: 29 `verified_done`, 17 `needs_input`, 4 `budget_exhausted`.
  - `fixed_strategy` 49 reports: 43 `verified_done`, 6 `needs_input`.
  - 49 tasks reached in both: both 27, fixed only 16, baseline only 1, neither 5. Not a registered measure.
  - Every `needs_input` row is `reply truncated at max_tokens 8192` (17 baseline, 6 fixed). `empty body` appears 0
    times. `direct_native`: 49 prompts, 17 empty responses (the program prints nothing on a non-zero exit); its
    verdicts are not saved outside the run record.
- Diagnosis confirmed: the FI-90 empty body was a reasoning reply cut at the cap; at 8192 a third of baseline
  replies still are.
- Not claimed: anything in this section as a strategy effect; it is a partial, unregistered tally.
- Artifacts (host-local): `/var/tmp/r51-tmp/FX/rund/` (`out/`, `outcomes.txt`, `ticket.sh`, `ticket.log`).

### Harness changes after run D (2026-11-30; no registration changed)

FI-5 and FI-6 above: durable rows with `bench assemble` and `--resume`, `--jobs N` with the latency not claimed,
the `salvage` arm (`--salvage-arm`, `AXON_CORTEX_AI_SALVAGE=1` for that arm only), the rows' model usage with the
report's descriptive throughput and truncation metrics, and `--stop-before` (exit 4, resumable). Using any of them
in a ticket is a new registration; the registration above is unchanged.

## 8. FI-90 phase 2b registration (owner go 2026-11-30: settings A, salvage arm)

Registered before any phase-2b ticket, on `fi/x-int` after the strict gate passed on `84fea4f9`; nothing below
changes after a result is seen. Everything not named here is as in section 7.

- **Settings (frozen for every arm and both runs):** `AXON_CORTEX_AI_MAX_TOKENS=8192`,
  `AXON_CORTEX_AI_REASONING_EFFORT=low`, `AXON_CORTEX_AI_TIMEOUT_MS=300000`, `--run-deadline-ms 600000`,
  `--check-deadline-ms 300000`. Basis: the 2026-11-30 probe (effort `low` honoured, 162 vs 323 completion tokens;
  0 of 15 replies cut at 8192 on the 5 tasks run D cut most). The probe's verdicts are diagnostic only (tasks were
  chosen for truncation) and are not part of any result.
- **Arms:** `baseline`, `fixed_strategy`, `direct_native` (`--direct-generator cmd:tools/direct_openai.py`,
  `FORGE_DIRECT_MODEL=Inkling-2-Mini`), and `salvage` (`--salvage-arm`: the fixed strategy with
  `AXON_CORTEX_AI_SALVAGE=1`).
- **Server:** as section 6 (Inkling 2 Mini fast lane, `cered` at `c6d76d8cc`, library `667a0e76...`). The CERE
  `request_accounting` key (merged after, `f81fff01d`) is not used, so queue and device time stay unknown; keeping
  the registered server keeps 2b comparable with run D.
- **Harness:** `--jobs 3` (latency not claimed), durable rows, `--stop-before` 300 s inside the ticket bound, so a
  run that hits it exits 4 with a resumable `rows.jsonl`; a resumed run is the same run.
- **Run D2 (dev check):** the first 20 dev tasks in sorted directory order (corpus manifest `629e93d05021cec0`).
  One GPU0 `long` ticket, bound 2400 s. Bar: PATH-OK when all 80 task-arms have a row, no transport or auth
  failure, and the cut-off rate (`TRUNCATION_RATE`) of every arm is at most 10%. Anything else is PATH-FAIL,
  diagnosed before any held-out ticket.
- **Run H (held out):** only after D2 is PATH-OK; the 35 held-out tasks once, same settings, bound 3600 s.
  Primary: verified successes, `fixed_strategy` against `baseline`, exact two-sided McNemar on the discordant pairs;
  a strategy effect is stated only if p < 0.05 and fixed-only > baseline-only. Secondary, descriptive only:
  `salvage` and `direct_native` against `baseline` with the same test (no multiplicity correction claimed),
  truncation and salvage rates, tokens per verified success.
- **Kill rule:** as section 7. A `--stop-before` exit 4 is resumed once in a second ticket; tasks still missing
  count as failures in every arm and are reported.
- **Not claimed:** cost (device time unknown), latency (parallel), anything beyond Inkling 2 Mini at effort `low`
  on this corpus.

### Run D2 result (2026-11-30; registration above unchanged): PATH-OK

- Ticket: one GPU0 `long` ticket, binaries from `84fea4f9`; wait 3370 s, wall 819 s, `BENCH rc=0`, server stopped.
- Bar: 80 of 80 rows; no transport or auth failure; 0 replies cut at 8192 in every arm.
- Verified successes of 20: `baseline` 10, `fixed_strategy` 19, `direct_native` 18, `salvage` 18. Paired: 9 tasks
  pass in all four arms, 8 in every arm but `baseline`; `fixed_strategy` against `direct_native` is 1-1 discordant.
  One `direct_native` row is `ERROR` (`fx-5445eec6`, no reason recorded).
- Dev check only: these counts are not a result and claim nothing.
- Open before any held-out ticket: why a one-attempt `cortex repair` (`baseline`) passes 8 fewer tasks than one raw
  model call (`direct_native`). `salvage` is the fixed strategy plus `AXON_CORTEX_AI_SALVAGE=1` (above), so its
  count is compared with `fixed_strategy`, not `baseline`.
- Artifacts (host-local): `/var/tmp/r51-tmp/FX/rund2/` (`run.json`, `out/`, `ticket.sh`, `ticket.log`).

## 9. FI-90 run H′ registration (owner go 2026-11-30); replaces run H of section 8

Run H of section 8 is withdrawn before any held-out ticket. Reason: `bench.rs` gives `cortex repair` the task's
hidden check as `--check`, so the strategy arms are judged inside the loop by the same check that grades them,
which no production caller has; and D2 showed a one-call incumbent (`direct_native`) close to the strategy. The 35
held-out tasks remain unspent. Everything not named here is as in section 8.

- **Preconditions (all before the ticket, each its own commit and strict gate):** (1) the `baseline` gap of the D2
  result is diagnosed, and fixed if it is a harness bug (a fix to `cortex` itself is a new D2-style dev check on the
  same 20 tasks before H′); (2) a bench option makes the in-loop check the task's **visible** failing test, while
  the harness still grades every arm with the hidden check after the child ends; (3) the server is `cered` from
  CERE main at or after `f81fff01d` with a copy of the Inkling fast-lane config that sets
  `request_accounting = true`, named with its hash in the ticket commit; the shipped config is unchanged.
- **Arms:** `direct_native` (incumbent), `fixed_visible` (the fixed strategy with the visible test in the loop),
  `baseline`, and `fixed_ceiling` (today's `fixed_strategy`, hidden check in the loop; reported as an upper bound,
  never as a strategy result). `salvage` is dropped (0 cut-offs in D2).
- **Settings:** as section 8 (effort `low`, cap 8192, timeouts), `--jobs 3`, `--stop-before`.
- **Run H′:** the 35 held-out tasks once, one GPU0 `long` ticket, bound 3600 s.
- **Primary 1:** verified successes, `fixed_visible` against `direct_native`, exact two-sided McNemar; an effect is
  stated only if p < 0.05 and fixed-only > direct-only. With n = 35 this needs at least 6-0 discordant pairs, so
  "no detected effect" is the expected outcome for a small effect and is reported as such.
- **Primary 2:** cost per verified success per arm: summed `usage.cere.queue_ms` and completion tokens over all of
  an arm's requests (failed and cancelled included) divided by its verified successes. Device time remains
  unknown (the executor half is unmerged) and is not claimed.
- **Secondary, descriptive:** `fixed_ceiling` minus `fixed_visible` (the value of a better in-loop check), and
  `baseline` against `direct_native`.
- **Kill rule:** as section 7.
- **Not claimed:** latency (parallel), device-time cost, anything beyond Inkling 2 Mini at effort `low` on this
  corpus.
