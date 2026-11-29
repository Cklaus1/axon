# forge-intel - spec (FI-0..FI-11): build the Forge Intelligence profile that Axon can build alone

**Status: DRAFT 2026-11-29. Build requested by the owner ("use build-loop to complete everything end to end for
the axon with this spec").** Base `forge-v0.4` `85178221`. Integration branch `fi/int`.

Source: the Forge v0.4 draft package, `docs/forge_v0_4/forge-build-v0_4/` (called PKG below). Normative texts:
`PKG/SPEC.md`, `PKG/profiles/intelligence/SPEC.md` (ISPEC), `PKG/profiles/intelligence/architecture/*.md`,
`PKG/interfaces/forge-intelligence-api.md` (API), `PKG/schemas/*.schema.json`, `PKG/conformance/` (fixtures and
vectors I001-I032), `PKG/BUILD_PLAN.md` (phases P0-P3), `PKG/OWNERSHIP.md`.

## 1. What this run builds, and what it cannot

Forge Intelligence is a candidate compiler. It owns six things (ISPEC sections 3-8) and no authority: it never
registers, promotes, admits, activates or releases anything. This run builds every part of BUILD_PLAN P0-P3 that
needs only the Axon repository. The parts that need another owner, another repository or a model run are listed in
section 4 as `needs-human` and are excluded.

Facts the design rests on (read from code by scouts on 2026-11-29; file:line in `tasks/build-loop-fi.md`):

- No Rust type exists for a CX-34 capability registry, a CX-32 evidence graph, `StrategyArtifact` or Neural Programs.
- A canonical experiment is `experiment_id` (TaskId charset) plus `plan_ref` (`cl22:<64 hex>`), from
  `axon_loop::plan`. `PilotPlan` is `deny_unknown_fields`; it has no slot for a Forge profile.
- A canonical reference is a `Ref`: `^(cl22|acf1|sha256):[0-9a-f]{64}$`.
- Strict JSON and the `cl22` digest live in the leaf crate `axon-canonical`. `axon-loop-contracts` adds a closed
  schema-keyword subset that refuses `$ref`/`$defs`, and links `axon-cortex`.
- The existing coding loop is `cortex repair`, with offline generators (`literal:`, `cmd:`, `none`) and
  `--candidates N --max-proposals M`.
- `v022_refusal_coverage.py` scopes a crate in once `axon-fabric`, `axon-loop`, `axon-loop-contracts`, `axon-psv` or
  `axon-intent` depends on it.

## 2. Design

One new workspace crate, `crates/axon-forge-intel` (library plus one binary, `forge-intel`).

- **Dependencies:** `serde`, `serde_json`, `sha2`, `axon-canonical`. No new third-party crate. It does not depend on
  `axon-loop-contracts`, `axon-cortex` or `axon-loop`, and none of the five refusal-coverage root crates depends on
  it. `cortex repair` is reached as a child process only.
- **Contracts are typed Rust, checked against the package.** Each of the nine PKG schemas has a Rust type with
  `deny_unknown_fields`, strict parsing through `axon-canonical` (duplicate keys, no floats, safe integers, size and
  depth limits) and a `validate()` that carries every rule the JSON schema expresses with `if/then`, `const`,
  `contains` or `not`. The crate does not embed a JSON-schema interpreter. Agreement with the package is proven by
  running every case of `PKG/conformance/fixtures.json` through parse-and-validate and comparing with its `expect`.
- **Identity:** an artifact's reference is the `cl22` digest of its canonical bytes. Schema tags are the package's
  (`forge.intel.*/1`).
- **Effects:** the library performs no I/O except in `guard` reproducer execution and the `bench` harness, both
  behind a trait whose production implementation spawns a child process with a deadline. Nothing in the crate
  writes outside a caller-supplied output directory.
- **No authority:** no function, CLI verb, type or field named register, promote, approve, activate, release or
  admit (I031). Every payload carries `is_admission: false`.
- **Numbers:** integers only; quantities that may be fractional are decimal strings (I021). Unknown is `null` with a
  reason and is never zero.

Module map: `contracts/` (FI-1), `micromachine/` (FI-2), `verify/` (FI-3), `attach` (FI-4), `strategy` and `bench`
(FI-5), `perf` (FI-6, FI-9), `guard` (FI-7), `pathway/` (FI-8), `ws/` (FI-10), `bin/forge-intel.rs` (FI-11).

## 3. Items

Every item ends with tests in `crates/axon-forge-intel/tests/` named for its vectors. "Refuses" means a typed error,
no partial output, and the next valid call succeeds.

### FI-0 Crate scaffold and repository registration

Empty crate that builds and is registered in every hand-kept list: root `Cargo.toml` members, `Cargo.lock`,
`scripts/gate.sh` S14 clippy list, `governance/release-verification.json`, `governance/gate-lanes.json`,
`AXON-COMPLETENESS.json` (and the regenerated `.md`), `ARCHITECTURE.md` crate map, `.github/workflows/ci.yml` clippy
list. Acceptance: `cargo clippy -p axon-forge-intel -- -D warnings`, `completeness.py`, `gate_lane.py check`,
`test_gate_lane.py`, `lockfile_gate.sh`, `release_manifest` test, `spec_ledger.py` all pass.

### FI-1 Contracts (critical path)

Rust types, strict parse, canonical bytes, `cl22` reference and `validate()` for: `MicroMachineManifest`,
`IntelligenceEvidencePayload`, `IntelligenceExperimentProfile`, `IntelligenceStrategyProfile`, `PathwayGraph`,
`WeightSpaceCore`, `WeightSpaceBinding`, `PerformanceReportPayload`, `RuntimeSeamCapabilities`.

Acceptance:
- every base fixture in `PKG/conformance/fixtures.json` parses, validates and round-trips to identical canonical
  bytes; every mutated case matches its `expect` (vectors I001-I023);
- **extra proof (critical path):** for each type, `parse(canonical_bytes(x)) == x` and the digest is stable across
  key order and whitespace of the input; a duplicate key, a float and an unknown field are each refused;
- I031: a test scans the crate's public items and CLI verbs for the forbidden operation names;
- I032: a test compares `PKG/schemas` names and `$id` values with the pinned v0.3 schema directory.

If a fixture and a schema disagree, the schema text wins and the fixture is corrected in the same commit, recorded
in `PKG/CHANGELOG_v0_4.md`.

### FI-2 MicroMachine interface and three native MicroMachines

`micromachine-abi.md` logical interface: `manifest`, `supports` (`Applicable | Unsupported | Unknown`), `estimate`,
`execute` with typed values, a deadline and a cancellation token. A registry-free, in-process table maps a manifest
reference to its implementations; it is a build-time table, not a capability registry.

Three MicroMachines, each with a manifest, a reference implementation and an applicability guard:
1. **answer normalizer** (`deterministic_function`): maps a raw answer string to a canonical form for a declared
   answer type (integer, decimal string, rational, boolean, single-line text). Out-of-type input is `Unsupported`.
2. **exact equivalence checker** (`oracle`): two normalized answers of the same declared type are `equal`,
   `not_equal`, or `Unknown`; never a similarity score.
3. **consensus reducer** (`reducer`): the FI-3 reducer exposed through the interface.

Acceptance: unsupported and unknown input never yields a partial answer; `execute` on a cancelled token returns
`CANCELLED` and a later call succeeds; results are identical across repeated runs (determinism `exact`); each
manifest validates under FI-1 and its reference is stable.

### FI-3 Verification engine

`verification-engine.md`: `plan`, `run`, `reduce`.
- `reduce(event_batch) -> ConsensusState` consumes every completed result in the batch before it evaluates
  cancellation, and is invariant to event order (I024).
- Only methodologically distinct evidence counts toward agreement: results sharing a declared method identity count
  once, whatever their seed or role prompt.
- Conflicting eligible results block fast acceptance unless a result of a stronger class from an independent oracle
  resolves them (I025).
- A timeout, error, cancellation or exhausted budget is never a pass (I006). Execution status and verification
  status are separate fields end to end.
- `run` emits one `IntelligenceEvidencePayload` per check; E3-E5 pass or fail without `oracle_ref`,
  `oracle_independent_of_candidate` and `external_execution_ref` cannot be constructed (I007).

Acceptance: a test permutes every batch of up to 6 events and asserts one `ConsensusState`; a test delivers a
cancel event before a completed result in the same batch and asserts the result is counted; conflict and
same-method tests; no code path maps a non-`SUCCESS` execution to `PASS`.

### FI-4 Canonical attachment

Builders for `IntelligenceEvidencePayload` and `IntelligenceExperimentProfile` that require canonical identities:
an experiment reference is `experiment_id` plus `plan_ref` in the form `axon_loop::plan` issues; an evidence
reference is a `Ref`. A builder refuses a missing or malformed reference (I004, I008) and refuses a profile whose
baselines omit the direct native implementation for a deterministic capability (I009).

Forge does not write into the `axon-loop` store (section 4, FI-96). Acceptance: refusal tests; a test builds a
profile from a plan registered by the real `axon-loop plan register` CLI in a temp store and checks the reference
it carries equals the CLI's `plan_ref`.

### FI-5 Fixed loop strategy on the existing coding loop

`loop-strategy.md`. `strategy_profile(strategy_ref, configuration)` builds a bounded `IntelligenceStrategyProfile`
(I010, I011). `bench` runs two arms over a task set through `cortex repair` as a child process:
- **baseline:** direct single attempt (`--candidates 1 --max-proposals 1`);
- **fixed strategy:** the profile's fan-out and wave count mapped to `cortex repair` flags.

The mapping from profile to flags is a pure, tested function; a profile field with no `cortex repair` equivalent is
refused, not dropped. Each task row records execution status, verification status from the task's hidden check,
attempts and wall time; a child that times out or dies is a row, not a missing row. The harness carries no budget
ledger and no loop state of its own.

Acceptance: offline run with `--generator literal:`/`cmd:` stubs and `--ranker spectrum` on a fixture task set
checked into the crate; every assigned task appears in both arms; a stub that hangs produces `TIMEOUT` within the
deadline. Results from stub generators are labelled `mock` and yield recommendation `HOLD` (BUILD_PLAN P0 exit: no
claim from mocks).

### FI-6 Performance report

`performance-compiler.md`. `perf::report(measurements, axon_experiment_ref, axon_evidence_ref)` builds a
`PerformanceReportPayload`: every arm reports the all-task denominator and cancellation acknowledgements (I022),
every lifecycle cost category is present (I020), unknown metrics are `null` with a reason (I021), break-even is
`ceil((D + M) / s)` only when `s > 0` at matched correctness and otherwise `null` with a reason. The report holds a
Pareto set over (verified successes, cost, latency) and never a single score. Recommendation is `SUBMIT`, `HOLD` or
`STOP`; it is `HOLD` whenever any arm is `mock`, any required metric is unknown, or correctness is not matched.

Acceptance: denominators equal assigned tasks with failures and timeouts included; arithmetic is integer or
decimal-string, with tests at zero saving, negative saving and division remainders; Pareto dominance tests
including ties.

### FI-7 Guard

`guard.md`. Classification from reproducer results on base and candidate: base pass and candidate fail is a
demonstrated regression; both fail is pre-existing or environmental; missing base is inconclusive (I026). Flake
control: a reproducer is run `k` times per side (`k` from the request, default 3) and a side with mixed results is
`flaky`, which is never a demonstrated regression. Reproducers run through the process trait with a deadline; a
suspected risk is reported separately from a confirmed defect. Output is a `GuardReport` plus
`guard_regression` evidence payloads. Guard never applies a patch.

Acceptance: the full base x candidate result table including flaky and timeout cells; a timeout is not a pass.

### FI-8 Pathway graph compiler and pure rewrites

`pathway-graph.md`. `compile(graph_source, registry_projection_ref)` checks: node references are immutable
identities; every edge is typed and endpoint types agree; every loop is bounded; unbounded recursion and cycles
without a bound are refused; entry and fallback exist; verification obligations are present (I012, I013).
`rewrite(graph, rewrite, equivalence_evidence_ref)` implements constant folding, common-subexpression elimination,
dead-node elimination, fusion, batching and memoization, each only under its table precondition (node purity,
determinism, pinned inputs), each recording an `applied_rewrites` entry with the evidence reference. A rewrite that
would remove an effect, a mandatory obligation or an audit record is refused (I027). Stochastic and stateful nodes
are never merged.

Acceptance: per-rewrite positive and refusal tests; a property test over generated small graphs asserts that the
effect multiset and obligation set are unchanged by any accepted rewrite; a reference evaluator over pure nodes
gives identical outputs before and after each accepted rewrite on the tested graphs.

### FI-9 Performance Compiler variant generation

`perf::variants(contract, incumbent, workload)` enumerates candidates without a model: the manifest's non-reference
implementations, and for a pathway graph every applicable FI-8 rewrite. Output is candidate references with the
experiment profile each needs; the direct native baseline is always included. It ranks nothing and selects
nothing. Learned variants are out of scope (FI-93).

Acceptance: deterministic enumeration order; the baseline is present; an incumbent with no alternative yields an
empty candidate list, not an error.

### FI-10 Weight-space core compiler (research gate)

`weight-space.md`, core only. A typed circuit IR (boolean, bounded integer and fixed-point wires; affine and ReLU
gates; fixed coefficients), a bounds pass that proves every wire stays inside its declared range and emits a bounds
certificate, a native integer lowering (the reference, I015), and a sparse-tensor lowering evaluated by a reference
interpreter in the declared numeric profile. Exactness qualification compares the two lowerings: exhaustive over
the declared domain when it has at most 2^20 points gives `proved_within_domain`; otherwise a seeded sample gives
`empirically_qualified` for the tested scope. `approximate` does not exist (I014). `mutable_parameters` is false.
The circuit used as the worked example is bracket-depth counting to a declared maximum depth.

`fit_binding` exists only as its refusal rule: it returns a refusal when the capability projection reports a needed
operation as `unsupported` or `unknown` (API rule), and otherwise returns "host required" (FI-94).

Acceptance: the bounds pass refuses a circuit whose wire can overflow; exhaustive agreement on the example at the
declared precision; a deliberately wrong sparse lowering is caught; a float-profile lowering that loses exactness
past its bound is reported as not exact rather than qualified.

### FI-11 CLI, smoke and package status

`forge-intel` verbs: `validate <kind> <file>`, `ref <file>`, `mm run`, `verify reduce`, `guard classify`,
`pathway compile`, `pathway rewrite`, `ws compile-core`, `bench run`, `perf report`. JSON in, JSON out, exit 0 on
success, 2 on usage, 3 on refusal.

Smoke (the run's `<SMOKE_SCENARIO>`), in a temp directory: `forge-intel bench run` over the fixture task set with
stub generators, then `forge-intel perf report`, then `forge-intel validate performance-report-payload` on the
result. Signal: exit 0 three times, the report has equal denominators in both arms, `recommendation` is `HOLD` and
a limitation names the mock generator. `git status --short --ignored` shows nothing new afterwards.

Package: `PKG/IMPLEMENTATION_STATUS.md` maps each vector I001-I032 to the test that checks it or to the
`needs-human` item that owns it; `PKG/conformance/vectors/core.json` is unchanged; hashes regenerated last;
`CHANGELOG.md` entry once the status is BUILT or PARTIAL.

## 4. Excluded: needs-human

| id | BUILD_PLAN item | why it is not built here | recommendation |
|---|---|---|---|
| FI-90 | P0 exit: one frozen model, baseline against fixed strategy | a model run on CERE needs a GPU ticket and the owner's go | run `bench run --generator ai:` once on the dev lane after FI-11 |
| FI-91 | P1.3 registration through CX-11 into the CX-34 registry | no registry exists in code; CX-11 admits only shortlist policies | Cortex owner decision |
| FI-92 | P1.4, P2.2 runtime seam in CERE | work in `ai-cere` (requirements C1-C12) | separate run in `ai-cere` |
| FI-93 | P2.1 learned candidates through CX-23/CX-36 | no implementation; `tasks/neural-programs-spec.md` is DRAFT with a stop in force | owner lifts the stop first |
| FI-94 | P3.2, P3.3 one binding on one host and its comparisons | needs CERE interventions and a GPU | after FI-92 |
| FI-95 | Cortex amendment proposals | owner acceptance | review `PKG/integration/cortex-amendment-proposals.md` |
| FI-96 | P0 exit: submit paired results as CX-33 evidence | `PilotPlan` has no profile slot; adding one changes a Cortex contract | owner decision; Forge carries references only |

## 5. Gates and their cost

| gate | when | cost | inputs that force a re-run |
|---|---|---|---|
| crate tests + clippy (`-p axon-forge-intel`) | every task | to be measured at FI-0 | crate source |
| scanners (spec ledger, completeness, gate lanes, fmt, artifact admission, lockfile, nested crates) | every merge to `fi/int` | seconds | any tracked file |
| package validator (`PKG/tools/validate_package.py`) | every PKG edit | under 5 s | PKG files |
| strict gate (`scripts/gate.sh --strict`) | baseline, and once on the final integrated head | 45-83 min, host CPU | any change |

No gate in this run is statistical and none uses a GPU or a paid model.
