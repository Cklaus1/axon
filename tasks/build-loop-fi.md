# Build loop: forge-intel (FI-0..FI-11)

Spec: `tasks/forge-intel-spec.md` (Step 1 reviewed 2026-11-29, 40 findings accepted; build requested by the owner
2026-11-29). Base: `forge-v0.4` `85178221`. Integration branch `fi/int`
(`/home/cklaus/projects/axon-lanes/fi-int`). Reviews: `/var/tmp/r51-tmp/FI/review-{audit,devloop}.md`.

## Step 0 baseline

- Tree clean at `85178221` (`forge-v0.4` = `main` `7eb25a50` plus the docs-only package commit).
- Full suite: strict gate on `fi/int` `742bcf51` (spec commit only) PASSED: rc 0, 8361 passed, 0 failed, 18 ignored,
  6757 s wall under host load 20-58; log `/var/tmp/r51-tmp/FI/gate-0.log`. Known-failure list: empty.
- The lanes were merged in the `fi-a` worktree (branch `fi/a`) because the baseline gate occupied `fi-int`;
  `fi/int` is fast-forwarded to it before the final gate.
- Package validator: 103 passed, 0 failed, once the gitignored v0.3 zip is copied into the worktree (D3).
- `<TEST_CMD>`: `/var/tmp/r51-tmp/privtmp.sh nice -n 10 ./scripts/gate.sh --strict`, with
  `PATH=$HOME/.cargo/bin:$PATH TMPDIR=/var/tmp/r51-tmp` and one absolute `CARGO_TARGET_DIR` per checkout under
  `/home/cklaus/projects/axon-lanes/.doc-build/`.
- `<RUN_CMD>` / `<SMOKE_SCENARIO>`: spec FI-11 smoke (`forge-intel bench run`, `perf report`, `validate`); signal:
  three exit 0, equal denominators, `HOLD`, a `mock_generator` limitation.
- Scarce resource: host CPU (load 21-40 during Step 0, other lanes running). No GPU, no paid model.

## Plan options

| option | wall time | chance inside range | chance a real problem slips | cost of a slip |
|---|---|---|---|---|
| **Fastest (active; default, not chosen by the user)** | 5-9 h `[INFERENCE]` | 60 % `[INFERENCE]` | 10 % `[INFERENCE]` | found by the next strict gate or review; about 1-2 h |
| Most reliable | 12-18 h `[INFERENCE]` | 60 % `[INFERENCE]` | 2 % `[INFERENCE]` | same |

- Fastest: crate tests per task, tripwire and scanners per merge, one strict gate at the end. In plain words:
  done by tonight; out of 10 runs like this, about 1 lets a small mistake through and we fix it in an hour or two.
- Most reliable: a strict gate after every lane merge, lanes in series. In plain words: done tomorrow; out of 50
  runs, about 1 lets a mistake through.

Not production-level: the crate is called by nothing in the product and holds no authority.

## Decisions (engineering; canon)

| # | question | choice | why |
|---|---|---|---|
| E1 | where the code lives | one new crate `axon-forge-intel`, class B | no existing owner crate; tests must run in S20 (D1) |
| E2 | schema checking | hand-written shape walk before typed serde, no JSON-schema interpreter | no new dependency; closes the serde shape holes (A6) |
| E3 | reference strictness | schema layer as loose as PKG, semantic layer strict | fixtures use placeholders (A5) |
| E4 | evidence and receipts | caller-supplied only; observations cap at E2 | Forge must not mint identities (A3) |
| E5 | strategy to `cortex repair` | closed mapping, everything else refused | no flags for waves or concurrency (A1) |
| E6 | bench verdict | harness re-runs the hidden check | a loop never accepts its own result (A12) |
| E7 | pathway compiler input | crate-local `PathwaySource` | the schema lacks port types and constants (A13) |
| E8 | weight-space exactness | three-way against a hand-written native reference | lowering parity is not correctness (A15) |
| E9 | process control | `axon-jobctl` process groups | `Child::kill` leaves descendants (D11) |
| E10 | generated tests | splitmix64 in `tests/common`, enumerate small domains | no proptest in the workspace (D8) |
| E11 | lane tier | none; tripwire set instead | `--lane` selects every unit (D5) |
| E12 | identity | document reference is `cl22`; artifact identity is `id@revision` | ISPEC section 3 (A9) |

⚠ close call: E7. The alternative is to extend the PKG schema, which is an owner decision (ISPEC open item 1).

## needs-human (excluded)

FI-90..FI-98, spec section 4. Nine rows, no DAG node depends on them.

## Task DAG

```mermaid
graph TD
  FI0[FI-0 scaffold] --> FI1[FI-1 contracts: critical path]
  FI1 --> FI3[FI-3 verify] --> FI2[FI-2 micromachines]
  FI1 --> PROC[proc impl] --> FI7[FI-7 guard]
  PROC --> FI4[FI-4 attach] --> FI5[FI-5 strategy + bench]
  FI1 --> FI8[FI-8 pathway] --> FI9[FI-9 variants]
  FI1 --> FI6[FI-6 report] --> FI9
  FI1 --> FI10[FI-10 ws core]
  FI2 --> FI11[FI-11 CLI, smoke, closing]
  FI5 --> FI11
  FI7 --> FI11
  FI9 --> FI11
  FI10 --> FI11
```

Topological order: FI-0, FI-1, {FI-3, FI-2 | proc, FI-7, FI-4, FI-5 | FI-8, FI-6, FI-9 | FI-10}, FI-11. Twelve
nodes, each spec item once. Longest chain 5.

## Tracks

| step | lane (worktree, branch) | items | files owned |
|---|---|---|---|
| 0 | L1 (`fi-a`, `fi/a`) | FI-0, FI-1 | FI-0 list; `src/contracts/`, `src/error.rs`, `src/proc.rs` trait, `src/perf/mod.rs` row type, `tests/common/`, `tests/contracts*.rs`, PKG fixtures and hashes |
| 1 | L1 (`fi-a`) | FI-3, FI-2 | `src/verify/`, `src/micromachine/`, `manifests/`, their tests |
| 1 | L2 (`fi-b`) | proc impl, FI-7, FI-4, FI-5 | `src/proc.rs` body, `src/guard.rs`, `src/attach.rs`, `src/strategy.rs`, `src/bench.rs`, `tests/fixtures/tasks/`, their tests |
| 1 | L3 (`fi-c`) | FI-8, FI-6, FI-9 | `src/pathway/`, `src/perf/report.rs`, `src/perf/variants.rs`, their tests |
| 1 | L4 (`fi-d`) | FI-10 | `src/ws/`, its tests |
| 2 | integrator (`fi-int`) | merges, FI-11, closing commit, final strict gate | `src/bin/`, `tests/smoke.rs`, PKG status and hashes, registries, `CHANGELOG.md`, spec status |

Implicitly shared, integrator only after FI-1: `src/lib.rs`, `Cargo.toml`, `Cargo.lock`, `src/bin/forge-intel.rs`,
governance and completeness rows, PKG `SHA256SUMS.txt`, `CHANGELOG.md`, `tasks/*.md`.

## Loops

- **Inner:** one item; test first for behaviour; `cargo test -p axon-forge-intel --test <item>`, clippy
  `--all-targets -D warnings`, `cargo fmt --all -- --check`, the I031 scan test; self-review against the skill
  checklist; commit own paths only (`git commit -m … -- <paths>`).
- **Merge (integrator):** merge the lane; whole-crate tests and clippy; tripwire; scanners. `fi-int` is written
  only while no gate runs in it.
- **Full suite:** strict gate at baseline and on the final head after the closing commit. A new failure blocks
  unless listed below after the skill's tally and 3x isolated re-run through the gate's own launch.
- **Smoke:** FI-11 smoke at step 2.
- **Implementation review:** one read-only conformance audit of the finished crate against the spec; each finding
  reproduced before a fix.
- **Meta:** `tasks/lessons.md` on corrections; `tasks/opportunities.md` (`O-FI-n`) for anything out of scope.
- **Cost review:** at each merge, record the item's test seconds and nested-build time here.
- **Poison ceiling:** third failed attempt parks the item and its dependents. FI-1 blocked stops the run.

Critical path: FI-1. Extra proof: canonical round-trip and reference stability per type, plus fixture parity with
vacuity floors.

## Lane rules (every brief carries them)

The 12 rules at the end of `/var/tmp/r51-tmp/FI/review-devloop.md`, plus: lanes never edit `CHANGELOG.md`, the spec
status line, `src/lib.rs`, `Cargo.toml`, `Cargo.lock` or the binary; a lane keeps `NOTES.md` under
`/var/tmp/r51-tmp/FI/<lane>/` from its first step.

## Known-failure list

Empty.

## Measured costs

Test seconds are the sum of the `finished in` times, debug profile, warm target directory, host load 25-58. From
the lanes' `NOTES.md` files and the integrator's (`/var/tmp/r51-tmp/FI/{a,b,c,d,int}/NOTES.md`).

| item (commit) | test file: tests, seconds | whole `cargo test -p axon-forge-intel` at that head |
|---|---|---|
| FI-0, FI-1 (`99725f0f`, `d29b68ba`) | contracts: 24, 0.08; contracts_package: 4, 0.03 | 1.0 s wall |
| FI-3 (`c97f547a`), FI-2 (`cfe9d87f`) | verify: 22, 0.11; micromachine: 16, 0.14-0.32 | 5-11 s wall |
| proc (`3b12eb64`) | proc: 17, 2.0 | - |
| FI-4 (`b6af2d6b`) | attach: 11, 0.4 | - |
| FI-7 (`feac32e5`) | guard: 12, 1.6 | - |
| FI-5 (`0e21155e`) | strategy: 11, 0.05; bench: 14, 9 (three real-binary tests of about 7 s each, in parallel) | 93 tests, about 15 s of test time |
| FI-8 (`51c9b95b`) | pathway: 28, 2.3 (15 s before the sweeps were threaded) | - |
| FI-6 (`141b94b1`) | perf_report: 22, 0.6 | - |
| FI-9 (`55a6d439`) | perf_variants: 9, 0.13 | 87 tests, about 2.5 s of test time, 5 s wall |
| FI-10 (`ea8bfef3`) | ws: 18, 1.9-2.0 | 46 tests, 5.4 s wall |
| lanes merged (`79679ed0`) | - | 208 tests |
| integration cleanup (`e83538ec`) | bench: 15; ws: 19 | 210 tests |
| FI-11 (`4d0e928b`) | cli: 11, 3.4; smoke: 1, 6.3 (10.7 when run beside cli) | 222 tests, 30.6 s of test time, 31.0 s wall |
| implementation review fixes R1-R5 (`060f6f44`) | verify: 24; perf_report: 25; proc: 20, 2.1; guard: 13; bench: 16; contracts: 25 | 233 tests, 29.2 s of test time, 31.1 s wall |

At `4d0e928b` the largest files are bench 8.2 s, smoke 6.3 s, attach 3.9 s, cli 3.4 s, ws 2.2 s, proc 2.0 s,
pathway 1.7 s and guard 1.6 s. The budget is 60 s.

- Nested build of `axon`, `cortex` and `axon-loop` (first use per target directory): not timed. Lane L2 recorded
  "minutes"; every later run found the binaries built.
- Tripwire, six commands, warm: 41 s at FI-1, 42 s at the closing commit.
- Scanners at the closing commit: fmt 3.1 s, spec ledger 1.2 s, completeness 0.3 s, release ledger under 0.1 s,
  artifact admission 12.1 s, nested crates under 0.1 s, `v022_refusal_coverage.py` 9.1 s, `test_gate_lane.py` 85.9 s,
  `gate_lane.py check` 0.1 s (477 units). Package validator 0.1 s.
- Strict gate: baseline 6757 s (Step 0). The final gate's time is not recorded here; it runs after this commit.
- Implementation review (`/var/tmp/r51-tmp/FI/review/impl-review.md`): five defects reproduced on `d5660c1b`, fixed
  test-first in `060f6f44`. Before the fix the seven new regression tests failed (verify 3, perf_report 2, proc 2;
  the two proc tests took 64 s because the escaped processes held the wait); after it the crate has 233 tests.
