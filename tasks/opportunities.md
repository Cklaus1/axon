# Opportunities — deferred work sink

Anything discovered mid-build with no assigned task and no failing test lands here.
Logged, **not acted on**. Newly-discovered bugs/gaps become candidate tasks with a
proposed severity — never silently fixed.

Never write a secret/credential VALUE here — `file:line` reference only.

---

## From Step 0 (environment baseline)

### O001 — [medium] Baseline failure: `wasm_interp_matches_native_on_pure_compute`

`crates/axon-core/tests/cli_run.rs` · pre-existing at baseline commit `20eb218`.

34/35 pure-compute examples match; `anthropic_stream.ax` differs — native reports
`http_sse_post requires the asi-runtime feature or a network-capable host`, wasm
reports `ANTHROPIC_API_KEY environment variable not set`. Both are exit 1, so this
is a *message* divergence on an unconfigured-network path, not a compute
divergence. Candidate fix: make the missing-feature check precede the missing-key
check on both targets so the first failure reported is the same one.

### O002 — [low] **NOT a baseline failure** — build-state sensitive: `wasm_browser_examples_run_identically_via_js_host`

`crates/axon-core/tests/cli_run.rs:13734`.

An earlier *partial* run in this session showed this failing: 26 examples
linked+matched against a floor of 28; 0 differ, 8 object-only. On the clean full
workspace run at `20eb218` it **passes**. The earlier failure came from a stale
`target/` state, not from a defect — so it is not part of the baseline (see L003).

Still worth logging, for two reasons:

1. **It is build-state sensitive.** The test's pass/fail depends on how many
   examples happen to link, which depends on prior build artifacts. That is a
   latent flake and a candidate task: make the floor check deterministic
   (build the corpus from a clean target, or assert *which* examples linked, not
   how many).

2. **It is the model to copy.** This is the **opposite** of the vacuous-gate
   class that dominates the Pass 6/7 findings — the floor guard refuses to report
   green when coverage silently shrank. That is exactly the behaviour the broken
   aggregators should be repaired *towards*.

Only O001 is a real baseline failure: per the loop's rule it does **not** block,
but no task may make it worse, and "green" for the rest of this run means
"no failing test other than `wasm_interp_matches_native_on_pure_compute`."

---

## From Step 1 (adversarial triage)

### O003 — [high] `principal_root` is ungated — attenuation is bypassable without any forgery

`crates/axon-core/src/kernel.rs` · surfaced while **refuting** F154.

F154 claimed attenuation was defeated by forging a parent handle (handles are
dense `Vec` indices, so `child - 1` reaches the parent). The mechanism is real,
but the impact is nil — because `principal_root` is ungated, an attacker can
mint a root principal outright and never needs to forge anything.

Not covered by any of the 185 findings. It is a **larger** issue than the finding
that surfaced it: the entire principal-attenuation story assumes root authority
is hard to obtain, and it is not.

Not acted on. Candidate task, blocked on a design decision that is genuinely
**needs-human**: what *should* gate `principal_root`? (first-caller-wins? a
build-time capability? an explicit host grant?) Each has different implications
for the embedding story, and picking one is a product decision, not a bug fix.

### O004 — [medium] `wasm_browser_examples_run_identically_via_js_host` is FLAKY under concurrent test execution

Upgraded from [low] with direct evidence. Observed across four full runs of
`cargo test -p axon-core --test cli_run` at three different commits:

| run | result |
|---|---|
| after T1 | passes (420 passed / 1 failed) |
| after T8 | passes (421 passed / 1 failed) |
| after T2 | **FAILS** (420 passed / 2 failed) |
| after T2, immediate re-run, no code change | passes (421 passed / 1 failed) |
| after T2, run in isolation | passes |

Same binary, same commit, opposite results — so it is non-deterministic under
full-suite parallelism, not merely sensitive to a stale `target/`. The likely
mechanism is several tests racing on shared wasm build artifacts, so the "how
many examples linked" count is read while another test is mid-build.

This cost real time: it presented as a T2 regression and had to be
disambiguated by a 6-minute re-run plus an isolated run. A flaky gate is worse
than a missing one — it trains the reader to dismiss failures, which is the
same end state as a vacuous gate, reached from the other direction.

Candidate fix: assert *which* examples linked rather than how many, and give
the test its own build directory so it cannot race.

### O005 — [high] CI's `cargo fmt` job is RED on `main`, at baseline

`.github/workflows/ci.yml:55` runs `cargo fmt -p axon-core -- --check`. That
command fails at baseline with **41 diffs** (42 on nightly), across
`decimal.rs`, `codegen/bpf.rs`, `codegen/builtin_externs.rs`, `codegen/builtins.rs`,
`checker.rs`, `interp.rs`, `main.rs`, `lib.rs`, `error.rs`, `capabilities.rs`,
`builtins.rs`.

`decimal.rs` and `codegen/bpf.rs` are **byte-identical to `origin/main`**, so this
is not branch-local — CI is broken on main. Both trace to the parallel R21
(Decimal) / R23 (eBPF) track.

Not fixed here, deliberately: a 41-site reformat of another track's live files
would collide with concurrent work, and it would bury this run's security diff in
unrelated churn. It needs coordination with that track, not a unilateral sweep.

Consequence for this loop: the recorded baseline (`cargo test --workspace`) does
**not** include fmt. "Green" for this run remains test-only. T7 must account for
this — turning on more CI does not help while an existing CI job is already red.

`[FIXED 29802068 (fmt sweep) + 9520726f (fmt in gate.sh at --all): ci.yml:95-96 runs `cargo fmt --all -- --check`; it exits 0 with no output on 9300d9fd (2.6 s, nightly-2026-07-11). Open - CI has never reached that step: it follows `cargo test` (ci.yml:82-83), which fails every run; ci-hygiene CH-2]` Reached since CH-2: CI run 41978668226 ran `cargo fmt --all -- --check` and it passed (b4/ci-hygiene 33b9f2ea).

### O006 — [high] Audit every `*_parity.sh` gate for the same vacuous-skip pattern

Found while fixing T11. `codegen_str_reverse_replace_match_interp_on_utf8`
asserted a string the script **cannot emit** (`"str_reverse and str_replace
match the interpreter"`; the script's real success line uses slashes). The test
could therefore only ever pass via its early `skipping` return — and it did,
because the script's own `axon build` was failing from the runtime
`CARGO_MANIFEST_DIR` bug. So a UTF-8 parity gate had been measuring **nothing**,
while reporting green.

Two compounding defects, each of which hid the other: the build bug made the
script skip, and the stale assertion meant that even when it ran, the check
would not have matched. Fixing the build converted a vacuous pass into a real
failure, which is the only reason the stale assertion surfaced.

**[SWEPT — hypothesis was WRONG, and the residual risk is elsewhere.]**

I predicted this was a class across the ~50 harnesses. It is not. A mechanical
sweep of all **47** harness-backed tests — checking that every
`stdout.contains("...")` success literal actually appears in the script it
drives — found **zero** further instances. T11's stale assertion was a one-off.
(Two initial hits were false positives from a regex splitting an `||` chain;
both tests correctly check `contains("SKIP")` first.)

That check is now permanent: `harness_success_assertions_are_strings_their_
scripts_can_emit` in cli_run.rs re-derives the sweep on every run and fails with
the offending test/script/literal. It carries its own vacuity guard
(`checked >= 40`), and was verified to catch the original T11 defect when
reintroduced.

**The real residual risk is different and larger: 44 of the 47 harness-backed
tests have a silent skip early-return.** Each exits green when its script prints
SKIP — missing NDK, no emulator, no LLVM, no libz3, no Docker. On any given
machine or CI runner an unknown subset of the parity suite measures nothing,
and reports the same green as a full pass. That is not a stale-assertion bug; it
is the absence of a skip census. Worth doing:

1. have each harness-backed test report SKIPPED distinctly from PASSED, and
2. assert a floor on how many actually ran in CI, the way the browser-parity
   test already asserts a floor on examples linked (O002/O004) — the one
   harness observed doing this correctly.

**[DONE — and the first census is worse than expected.]** All 44 skip sites now
call `note_harness_skip`, which appends to `target/harness-skips.log` and, under
`AXON_HARNESS_STRICT=1`, PANICS — so CI can demand that the harnesses it thinks
it is running actually ran. Both modes verified.

The first census under `cargo test -p axon-core --no-default-features` — the
exact command CI ran before T7 — shows these silently measuring nothing:

```
codegen unavailable — all-examples parity
codegen unavailable — fuzz parity
codegen/wasm unavailable — AOT-wasm example sweep
codegen/wasm unavailable — browser-target parity
node/codegen/wasm unavailable — browser I/O parity
node/codegen/wasm unavailable — browser example sweep
Android NDK unavailable — lifecycle adapter
Android NDK/emulator unavailable — compute parity
```

**[CORRECTED.]** My first reading of this census overstated it. I wrote that
"the entire native/interp parity suite skipped in CI". That is wrong on two
counts, and the accurate version is narrower:

- **8 of the 44 skip-guarded tests actually skipped here, not 44.** The other 36
  ran for real. Harnesses that build their own codegen binary — `dict_parity`,
  `checked_arith_parity`, `str_utf8_parity` — invoke `cargo build -p axon-core`
  with DEFAULT features, so they get codegen regardless of the flags the outer
  `cargo test` used. They are unaffected.
- **This census was measured on THIS host, which has LLVM 17 installed.** It is
  not the CI census. On a runner without LLVM, every harness that shells out to
  build codegen would also skip — so the CI number is *worse* than these 8, but
  I have not measured it and should not quote 8 as if I had.

What the 8 do establish: the wasm/browser sweeps and the two script-driven
codegen parity harnesses (`all-examples parity`, `fuzz parity`) silently
measured nothing in this configuration and reported green. That is a real hole,
and it is the reason T7's codegen job matters — but "no gate at all" was my
overstatement, not the data.

Recommended next: set `AXON_HARNESS_STRICT=1` on the T7 codegen job (which HAS
LLVM), so a regression that disables codegen can never again present as green.

Directly relevant to O002/O004: the browser-parity floor guard is the one
harness observed doing this correctly, refusing to go green when coverage
shrank. It is the model to converge on.

### O007 — [critical] mmds fail-closed is correct but BLOCKED: the fail-open default is load-bearing

Attempted as T12 (finding OSK-P7-C3) and **reverted**, with new evidence that
makes the finding stronger than reported.

`mmds.rs` grants `EffectSet(0xFF)` — all eight effects — on every miss path (no
boot_params, no cmdline ptr, absent `axon.policy=`, non-array value, decode
failure, `!POLICY_READY`), and `enforce.rs:29` mirrors that default explicitly
"so the kernel boots even if K2 hasn't filled in a real policy yet". Inverting
all six to `EffectSet(0)` is a small, obviously-correct change and it compiles.

**But it breaks Layer 3 of the product's own gate**, and the reason matters:
`scripts/axon_kernel_gate.sh:113` invokes `axon-vm run "$GOOD" --kernel ...
--initrd ... --json` with **no policy argument at all**. Nothing ever sets
`axon.policy=`. So the microVM enforcement layer has only ever worked because
the kernel defaults to granting everything — the fail-open default is not a
safety-net, it is the mechanism by which the demo functions.

Correct sequencing, which is why this is not a one-line fix:

1. `axon-vm` must derive a policy from the job's grant and pass it on the kernel
   cmdline as `axon.policy=<base64>`; and refuse to launch when it has none.
2. **Only then** flip the six defaults to `EffectSet(0)` and the `enforce.rs`
   static to `0`.

Doing (2) without (1) means no agent can run in a microVM at all. Doing (1)
alone is already an improvement and is independently testable.

`[FIXED 2cdb481a (T48) + 25b7dea1: every miss path denies - mmds.rs:59-61 no boot_params, :71-73 no cmdline ptr, :111-113 axon.policy= absent, :137-139 base64 decodes to nothing, read_policy :173-179 !POLICY_READY, mmds_parse.rs:186-191 absent/non-array allowed_effects, :215-217 unterminated array (all EffectSet(0)); statics mmds.rs:47 EffectSet(0), enforce.rs:47 0; prerequisite (1) delivered: axon-vm firecracker.rs:802-807 appends axon.policy=<base64>; tests crates/axon-vm/tests/guest_policy_parse.rs:46,167. Nit - mmds.rs:58 comment still says "open policy"]` `[INFERENCE: not booted in a guest]`

### O008 — [medium] Rebuilding the guest kernel invalidates the local attestation baseline

`[REVISED e14fd4a2 (asi-fixes AF-6, re-grepped at ea91a254): fixed - explicit operator re-pin: axon-vm attest --pin-baseline [--repin] (crates/axon-vm/src/main.rs:283-295,891-903). Open - no doc says a kernel rebuild needs a re-pin, and scripts/axon_kernel_gate.sh:114 re-pins on its own]`

`~/.axon/kernel_baseline.sha256` pins the kernel digest, and `axon-vm run`
correctly refuses with "ATTESTATION FAILED: kernel digest mismatch" when the
kernel is rebuilt. That is attestation working as designed — but there is no
documented operator step for re-recording the baseline after a legitimate
rebuild, and `axon-vm attest` does not update it.

Consequence observed here: after `scripts/build-guest-image.sh` succeeds,
`axon_kernel_gate.sh` Layer 3 fails until an operator re-pins. Deliberately NOT
re-pinned by this run — silently re-recording an attestation baseline is exactly
the action that should require a human, and automating it would defeat the
control.

Needs: a documented `axon-vm attest --record-baseline` (or equivalent) plus a
note in the kernel-gate docs that a rebuild requires an explicit re-pin.

### O009 — [medium] Derive the wasm-parity exclusion set from `builtin_effect_row`, not a hand-written regex

`[REVISED e459558a (asi-fixes AF-6, re-grepped at ea91a254): drift caught by a test (crates/axon-core/tests/cli_run.rs:3373-3432 divergent_builtins_are_excluded_from_the_wasm_pure_corpus; scripts/wasm_parity.sh:107,118). Open - HOST_BUILTINS still hand-written]`

`scripts/wasm_parity.sh:50` defines `HOST_BUILTINS` as a hand-maintained
alternation, directly beneath a comment promising "no hand-maintained list to
drift". It drifted: `env_var` and the whole `http_*` family were missing, so
examples that read the environment or open a socket were auto-discovered as
"pure compute" (T14 / P5-03).

The exclusion set should come from `builtins::builtin_effect_row` — any builtin
with a non-empty effect row is host-touching by definition — so a newly-added
capability builtin cannot silently widen the "pure" corpus. Same shape as the
R1d drift test that already keeps `BUILTIN_EXTERNS` honest, and the same shape
recommended for axon-os `scan_effects` in T4.

Note the pattern this is the third instance of: a comment asserting an invariant
("no hand-maintained list", "deny-by-default", "attestation verified") sitting
directly above code that does not implement it. The comment is not evidence.

### O010 — [medium] `persistent_bandit_demo_accumulates_across_runs` depends on ambient leftover state

`crates/axon-core/tests/cli_run.rs:10775`. Fails with
`run 1 should be fresh: ... prior pulls (loaded): 40` when a persisted bandit
state file survives from an earlier suite run; passes in isolation and passes on
a clean tree.

Not caused by any change in this audit — it is a pre-existing state dependency,
surfaced because this run executed the suite many times in a row. Same family as
O004 (build-state-sensitive browser parity): a test whose greenness depends on
ambient state rather than on the code under test.

Fix: have the test create and remove its own state directory (or point the demo
at a temp path via env), so run 1 is fresh by construction rather than by luck.

Practical note for anyone reading a red suite here: `persistent_bandit_demo_*`
and `wasm_browser_examples_run_identically_via_js_host` are the two known
non-deterministic tests. Confirm with an isolated re-run before treating either
as a regression — this session lost time to exactly that twice.

### O011 — [low] `persistent_learner` has the same fixed-/tmp-path race as O010

`crates/axon-core/tests/cli_run.rs:11578` uses a hardcoded
`/tmp/axon_persistent_learner.txt`, exactly the pattern that made
`persistent_bandit_demo_accumulates_across_runs` fail intermittently (O010):
corpus-sweep tests run every example, including this one, in parallel with the
dedicated persistence test.

**[DONE — but read the rationale, which changed.]** The example now honours
`AXON_LEARNER_STATE` and the test uses a per-process file.

The original justification given here — "corpus-sweep tests run every example
including this one in parallel" — was WRONG, for the learner and for the bandit
that prompted it. `all_examples_parity.sh` iterates `examples/*.ax` and does not
recurse into `examples/asi/`; nothing sweeps that directory. See the correction
commit following O010.

This was applied anyway, on the narrower and defensible ground that removing a
fixed shared-mutable `/tmp` path is right on its own terms. It is hardening, not
a fix for any diagnosed failure — none was observed for the learner, and the
bandit's actual cause remains **undiagnosed**. Recorded that way deliberately:
"hardening with no known failure" and "fixes bug X" are different claims, and
only the first is supported.

### O012 — [high] F062: native codegen ignores the PER-CALL `tier:` on `ai_*` calls

**RESOLVED in T46.** The blocker below was real and was addressed head-on: a
reusable exhaustive `walk_expr` now exists in `codegen/mod.rs`, `expr_calls` is
rebuilt on top of it, and the per-call tier scan uses it. The original note is
kept for the reasoning, which held up — and note the walker's `_ => false`
catch-all turned out to be dropping `Select` and `WithHandler` already, so the
"next walker-missed-an-arm bug" it warned about had in fact already happened.


Verified in code, attempted, and **deliberately not fixed** — the correct fix is
larger than it looks and I would not ship a hasty version of a safety refusal.

`codegen/mod.rs:944` refuses (E0910) when a fn's ATTRIBUTES request a
non-`balanced` AI tier, because the native runtime routes every call to the
default model and would otherwise "silently call the wrong model". But R3b's
per-call form — `ai_complete("hi", tier: "cheap")` — is carried on
`Expr::Call { tier }`, and `codegen/expr.rs:375-377` explicitly DROPS it under a
comment that is factually wrong ("native AI calls aren't in the codegen path";
`ai_complete` is fully lowered in `codegen/builtins.rs`).

So the attribute path is closed and the per-call path is open, for the same
hazard. The interpreter gives the per-call tier TOP priority, so native and
interp disagree about which model runs — an I-2 divergence, and precisely the
outcome the attribute-level refusal exists to prevent.

Why it is not a small change: the scan needs to find `Expr::Call { tier: Some(t) }`
anywhere in a fn body, and `expr_calls` is a bespoke ~70-line recursion with no
generic visitor. Doing this right means extracting a reusable expression walker
(which several other checks in this file would also benefit from), not
copy-pasting the recursion a second time — a copy would itself become the next
"walker missed an arm" laundering bug, a class already fixed three times here
(R6 taint, @[contained] helpers, string-dispatch/T2).

Fix: add a generic `walk_expr(&Expr, &mut impl FnMut(&Expr))` to codegen/mod.rs,
re-express `expr_calls` in terms of it, then push the same E0910 for any
`Some(t)` where `t != "balanced"` — arguably for ANY `Some(t)`, since an unknown
tier is E1302 in the interpreter and native cannot replicate that.

`[FIXED 17f2be9b (T46): ast::walk_expr (ast.rs:702, moved from codegen/mod.rs); per-call tier refusal codegen/mod.rs:1391-1412 (E0910); tests cli_run.rs:703 native_guard_tier_e0910, :10997 build_refuses_per_call_ai_tier_e0910_f062]`

### O013 — [medium] `wasm_aot_runs_and_matches_interp_on_pure_int` fails under full-suite parallelism

Observed on the final verification run: 429 passed, 1 failed, with the failure
reporting `SKIP dict_closure (wasm build failed)` for 4 of its 7 cases. It
passes cleanly in isolation (all 7 OK).

Several wasm harnesses invoke `cargo build --target wasm32-*` concurrently and
contend on the same target directory, so some builds fail and the case is
skipped; the test then correctly refuses to pass on partial coverage.

**My part in this, stated plainly:** it did not appear in the T14 verification
run (426 passed / 0 failed). Between then and now this audit added three tests
(T16, T17 ×2), which increased concurrent load and made an existing contention
window more likely to be hit. So the behaviour is pre-existing but this run
raised its probability. That is not a code regression, and it is also not
nothing — a suite that gets flakier as tests are added has a scaling problem.

Note the harness does the RIGHT thing here, the same way the browser-parity
floor guard does (O002/O004): it refuses to report green when cases did not
actually run. Three separate harnesses now demonstrate that pattern; the fix is
to stop the contention, not to soften the assertion.

Fix: give each wasm harness its own `CARGO_TARGET_DIR`, or serialise the wasm
builds behind a shared lock. Related: O004 (browser parity, same cause), O010
(bandit, fixed-path contention).


### O013 follow-up — the browser-parity isolation ATTEMPT MADE IT WORSE (reverted)

Applying the per-harness `CARGO_TARGET_DIR` fix to
`wasm_browser_examples_parity.sh` **regressed** it and was reverted.

| condition | examples linked (floor 28) |
|---|---|
| shared target/, standalone | 30 — passes |
| isolated target/, standalone | 30 — passes |
| shared target/, full suite | 26 / 11 / (sometimes >=28) — variable |
| **isolated target/, full suite** | **5 — much worse** |

Cause: a fresh `CARGO_TARGET_DIR` forces `axon-rt` for wasm32-unknown-unknown to
rebuild from cold inside the harness. Standalone there is time; under full-suite
load that rebuild loses the race and most links fail. So isolation traded shared
contention for cold-cache rebuild cost — and the rebuild is the bigger cost.

The same change was a clear win for `wasm_aot_run_parity` (3/7 -> 7/7 under full
load) because that harness's wasm deps are far smaller. Kept there, reverted here.

Lesson for whoever fixes O004 properly: the answer is NOT per-harness target
dirs. Candidates that do not pay the rebuild cost — a shared *prebuilt*
wasm32-unknown-unknown artifact produced once before the suite runs, a lock
serialising the wasm harnesses against each other, or `--test-threads` pinning
for that group. The counts above are the measurements to beat.


### O004 — ROOT CAUSE FOUND: the wasm build lock exists but is only taken by 9 of 21 scripts

`scripts/wasm_browser_examples_parity.sh:22` already serialises wasm sweeps:

```sh
if command -v flock >/dev/null 2>&1; then exec 9>"${TMPDIR:-/tmp}/axon_wasm_parity.lock" && flock 9; fi
```

Nine scripts take that lock. **Twelve wasm-touching scripts do not**, and race
against the ones that do:

  browser_compute_parity.sh      wasm_asyncify_host_await.sh
  wasm_parity.sh                 wasm_browser_host_await.sh
  wasm_fs_parity.sh              wasm_aot_link_probe.sh
  wasm_browser_interp_parity.sh  wasm_unknown_interp_builds.sh
  wasm_host_await_parity.sh      wasm_object_prune.sh
  parity_all.sh                  setup-environments.sh

So the mitigation is real but partial, which is why O004 has been intermittently
red for the whole session despite a lock being present. This also explains why
per-harness CARGO_TARGET_DIR made things worse rather than better: the design
intent is one SHARED warm cache with serialised writers, and isolation fought
that intent instead of completing it.

Fix: add the same two-line guard to each unlocked script that builds for wasm32
(`parity_all.sh` and `setup-environments.sh` are orchestrators — check whether
they should take it or just not build directly). Then re-measure against the
recorded bar: browser parity must link >= 28 of 34 under a full-suite run, and
`wasm_aot_run_parity` must report 7/7.

NOT attempted here: 12 scripts is a mechanical change but it must be verified
under full-suite load, not standalone — standalone measurement is what made the
CARGO_TARGET_DIR attempt look like a fix when it was a regression.

### O014 — [low] `axon-os status --latest` is parsed and discarded (OSK-L03), attempted and reverted

`crates/axon-os/src/cli.rs:543` — the arm is inside **`cmd_status`**, not
`cmd_kill`. (The finding cites the line number but not the command; `cmd_kill`
at :486 has no `--latest` arm at all.)

```rust
"--latest" => {
    // Find the most recently modified .kill file in store.
    i += 1;          // ← advances the index and does nothing else
}
```

The most-recent-`.kill` search it advertises is the fallback at :565, which runs
only when no run-id was given. So `axon-os status <run-id> --latest` silently
ignores the flag and reports on `<run-id>`.

**[RESOLVED — FALSE POSITIVE. Do not "fix" this.]** Ran it. The flag works:

```
$ axon-os status --store D older --json
{"run_id":"older", ..., "kill_file":".../older.kill"}

$ axon-os status --store D older --latest --json
{"run_id":"older", ..., "kill_file":".../newest.kill"}     ← differs
```

Two `.kill` files of different mtimes; adding `--latest` changes which file is
reported, from `older.kill` to `newest.kill`. So the flag is NOT parsed and
discarded, whatever the `i += 1` arm looks like in isolation — some other part
of the path honours it.

I had already written the "fix" and reverted it for a *different* reason (could
not verify in the time left). That instinct was right, but for the wrong reason:
the change was not merely unverified, it was **unnecessary**, and applying it
would have altered working behaviour to match a misreading of the code.

Lesson, and the reason this entry is kept rather than deleted: OSK-L03 was
marked `confirmed` by triage on a code read — "VERIFIED at cli.rs:543-546" — and
the code really does look like a no-op at that line. Nobody ran it. That is the
same failure mode this audit documents in the codebase, occurring in the audit's
own evidence: a claim that reads as verified because someone looked carefully at
the wrong thing. Treat `confirmed`-by-code-read differently from
`confirmed`-by-repro; the triage JSON distinguishes them and it matters.

### O015 — [medium] INTERP-H04's claimed budget bypass did NOT reproduce (fix reverted)

`kernel_goal_run` computes `let evals = max_evals.max(0).min(avail);` and every
downstream site reads a non-positive eval count as "no cap" (goal.rs:137, :399,
:698 all test `max_evals <= 0`). On a code read that clearly implies: exhausted
budget → `evals == 0` → uncapped optimizer run.

**It does not happen.** With a principal whose budget is fully spent:

```
axon run <exhausted-budget goal>   →  exit 7
axon: goal budget exhausted: goal `metric` (principal 0) ran 0 of 100
      requested evaluations before its budget was exhausted
```

A downstream guard inside the optimizer catches the exhausted budget and raises
`GoalBudgetExhausted` before any uncapped work happens. The dangerous-looking
clamp is real; the consequence is already covered one layer down.

I wrote an early short-circuit, verified it produced a *clearer* message from a
*better* place — and reverted it, because "clearer error" is not what the
finding claimed and shipping it under this finding's banner would record a
bypass as fixed when no bypass existed.

Worth doing eventually, as HARDENING with an honest label: the early check makes
the invariant local instead of relying on a guard three call-levels away, and it
would survive someone refactoring the optimizer. But it must not be filed as
closing INTERP-H04.

**Second false positive from a code-read `confirmed`, after OSK-L03.** Both were
rated on how the code reads at one site, and both are covered elsewhere. The
`REPRODUCED`-vs-`verified by direct read` distinction in the triage rationales
is now measurably load-bearing: of the findings I worked, every code-read-only
one cost a revert, and every executed-repro one landed cleanly.

### O016 — [high] OSK-P4-H2 CONFIRMED BY EXECUTION: a job that never ran seals as `Completed`

`[FIXED 35ede229 (AUDIT T24) + e622e1c9 (T44): verdict by exit code + completion marker, never Completed by fallthrough (crates/axon-os/src/runtime.rs:1370-1458); test crates/axon-os/tests/acceptance.rs:966 t44_verdict_is_decided_by_exit_code_not_stderr_prose]`

Re-triaged by running it, not reading it (the method O015 argued for). This one
holds — and it is worse in the record than in the console.

A syntactically invalid program, zero statements executed:

```
$ axon-os run bad.axjob --run-id badtest --out D
✓ completed (value=2)   (run-id: badtest, record: D/badtest.json)
$ axon-os exit = 0

$ jq .verdict D/badtest.json
{"kind": "Completed", "value": 2}
```

`runtime.rs:377-415` infers the verdict from a chain of `err.contains(...)`
substring tests over the child's stderr, with a terminal
`else => Verdict::Completed { value: proc.code.unwrap_or(0) }`. The interpreter
reports a parse error as `error: parse error: ...` with exit 2 — no `axon:`
fault line, none of the matched substrings — so it falls through to Completed.

This is an ATTESTATION-INTEGRITY failure, not a containment bypass: the
hash-chained, tamper-evident record confidently attests that a job succeeded
when it never ran. Everything downstream that trusts the record inherits the
lie, and the same else-branch will swallow any future fault whose wording drifts.

Fix (from triage, unchanged): branch on the EXIT CODE first — 2 -> Malformed,
3/4/5/6/7/8/12 -> their carved verdicts, 0 -> Completed, any other non-zero ->
Denied{axis:"runtime"} — never Completed. Keep the stderr scan only to populate
the human-readable `reason`. Longer term, have the interpreter emit a
machine-readable outcome line so the supervisor stops parsing prose.

Not fixed here: it touches the verdict mapping that axon-os's records and tests
are built on, so it needs a full axon-os suite cycle to land safely.

**Method note:** 3 of the 4 code-read findings re-triaged by execution so far
were wrong (OSK-L03, INTERP-H04) or right-but-different (this one is right AND
worse than described). Executing before implementing is cheap and keeps paying.

### O017 — [high] OSK-P4-H4 CONFIRMED BY EXECUTION: the audit ledger never reaches a sandboxed job

`[FIXED 16d5d48b (AUDIT T23): AXON_* controls forwarded after env_clear (crates/axon-os/src/runtime.rs:903-944)]`

Third code-read finding re-triaged by running it. Confirmed, and the contrast
makes it unambiguous:

```
# through axon-os (env_clear strips it)
$ AXON_AUDIT_LEDGER=D/ledger.jsonl axon-os run ok.axjob ...
  ledger file exists: NO

# the same interpreter, invoked directly
$ AXON_AUDIT_LEDGER=D/direct.jsonl axon run io.ax
  ledger file exists: YES (1 entry)
```

`runtime.rs:339` calls `cmd.env_clear()` and then re-adds only `AXON_SEED` and
`PATH`. `AXON_AUDIT_LEDGER` is never forwarded, so the R28 capability-audit
ledger is silently disabled for **every** job run under the supervisor — the one
execution path where an operator most wants a capability audit trail.

The hermetic env_clear is correct and should stay; the bug is the allowlist
missing an entry. Note the failure mode: not an error, not a warning — the
operator sets the variable, the run succeeds, and no ledger appears.

Compounding: this sits next to O016 (the sealed record can attest `Completed`
for a job that never ran). Together, the supervisor's two audit artifacts — the
verdict record and the capability ledger — are respectively unreliable and
absent, on the same code path.

Fix: forward `AXON_AUDIT_LEDGER` (and audit which other AXON_* vars the
sandboxed job legitimately needs — `AXON_AI_MOCK`/`AXON_AI_REPLAY` are likely in
the same position) in the `env_clear` allowlist at runtime.rs:339. Add an
axon-os acceptance test asserting a ledger file is produced for a job that
exercises a capability.

**Execution re-triage scorecard so far: 5 findings, 5 answers changed.**
2 false (OSK-L03, INTERP-H04), 2 true-but-understated (O016, this), 1 true as
written (OSK-L02). Reading the code has not once predicted the outcome.

### O018 — [high] `AXON_AI_MOCK` is also stripped, and exit 5 seals as `Completed` — one repro, both bugs

`[FIXED 16d5d48b (T23) + 35ede229 (T24): AXON_AI_MOCK/REPLAY forwarded (crates/axon-os/src/runtime.rs:934-935); exit 5 -> Denied ai-policy (runtime.rs:1368,1435); test crates/axon-os/tests/sandbox_capture.rs:293-316]`

Follow-up to O017 (predicted) and O016 (strengthened). A job whose grant permits
net, calling `ai_complete`, run under `AXON_AI_MOCK=1`:

```
$ AXON_AI_MOCK=1 axon-os run ai.axjob ...
✓ completed (value=5)
$ grep verdict aitest2.json
"verdict":{"kind":"Completed","value":5}

# same program, same env, interpreter invoked directly
$ AXON_AI_MOCK=1 axon run ai.ax
AI OK
```

Two confirmations in one run:

1. **O017 generalises as predicted.** `AXON_AI_MOCK` does not survive
   `env_clear` either, so the deterministic AI stub is silently inert under the
   supervisor. The job fell through to the live path and hit the AI-policy
   refusal. `AXON_AI_REPLAY` is near-certainly in the same position, which would
   make the R15/§9.5 replay-reproducibility story non-functional through
   axon-os — the exact place reproducibility is supposed to be guaranteed.

2. **O016 is worse than my first repro showed.** Exit **5** is not an
   unrecognised code — it is `AI_POLICY_EXIT_CODE`, one of the project's
   deliberately CARVED fault codes (3=verify, 4=halted, 5=ai-policy, 6=refine,
   7=goal-budget, 8=sandbox, 12=containment). The verdict mapper still sealed it
   as `Completed{value:5}`. So the record does not merely mis-handle unknown
   faults; it mis-handles a fault the codebase went out of its way to define,
   and stores the fault code in the `value` field of a SUCCESS verdict.

Anyone reading these records sees `Completed` with a small integer value and has
no way to distinguish "returned 5" from "refused by AI policy".

Fix: both are one change each in `runtime.rs` (forward the AXON_* allowlist at
:441; branch on exit code before the stderr scan at :377). They should land
together with an acceptance test per carved code asserting the sealed verdict is
NOT `Completed`.

**Execution re-triage scorecard: 6 findings, 6 answers changed.**

### O019 — [high] OSK-P4-H3 CONFIRMED BY EXECUTION: axon-os deadlocks on a job with large stdout

`[FIXED d5afa6c5 (T25, drain child pipes concurrently), bounded by e1127c42: spawn_drain/join_drains (crates/axon-os/src/runtime.rs:408-450); test runtime.rs:1822 run_bounded_capped_drains_a_flood_without_retaining_it]`

The triage flagged this one honestly as *"Confirmed by code read (NOT reproduced
— building axon-os was out of budget, so confidence is code-level)"*. Reproduced
now, and it is real:

```
$ axon run big.ax                      -> 0.09s        (20,000 println lines)
$ axon-os run big.axjob                -> DENIED: timed out after 30000 ms
                                          (axis: time)
```

Same program. 0.09s standalone; killed by the 30-second timeout under the
supervisor.

`run_bounded` (`runtime.rs:132-190`) takes the child's stdout/stderr handles at
:138-139 but does not read them until :181-182 — strictly AFTER the
`try_wait`/timeout loop. So the child blocks writing into a full 64 KiB pipe
buffer, the parent blocks waiting for the child to exit, and neither proceeds.
The wall-clock timeout is the only thing that breaks it.

Severity is higher than "a slow job gets killed":

- **Any** job producing more than a pipe buffer of output is unrunnable under
  axon-os, and the failure is attributed to the wrong cause — the record says
  `Denied{axis:"time"}`, blaming the job for being slow when it was fast.
- The timeout MASKS the deadlock, so this presents as a mysterious performance
  problem rather than a hang. That is why it survived: the symptom is plausible.

Fix: drain stdout/stderr concurrently with the wait — spawn a reader thread per
pipe before the loop and join them after, or use a poll-based reader. The
handles are already `take()`n at :138, so the change is local to `run_bounded`.

Add an acceptance test with a job emitting >64 KiB that must complete, not time
out — it fails today in ~30s and passes in ~0.1s once fixed.

**Execution re-triage scorecard: 7 findings, 7 answers changed.** This one was
explicitly labelled unreproduced by the triage and turned out true AND
mis-attributed. Two were false. Two were true-but-understated. Reading has still
never predicted the outcome.

### O020 — [high] OSK-P4-H6 CONFIRMED BY EXECUTION: `--killable --monitor` silently disables the kill switch

`[FIXED 3aef7eb0: one shared <run>.kill for --killable/--monitor (crates/axon-os/src/cli.rs:433-439); test crates/axon-os/tests/r27_acceptance.rs one_kill_channel_per_run_across_flag_combinations]`

Eighth execution re-triage. Confirmed, and it is a safety-control failure with a
success banner on top.

```
$ axon-os run job --run-id km --killable --monitor IO
$ ls km.*
  km.axjob   km.json   km.monitor.kill        ← NO km.kill

$ axon-os kill --store D km
🛑 kill tripped for run `km` (reason: operator shutdown)
$ echo $?
0
```

`cli.rs:273` is `if killable && monitor_effects.is_none()`, so passing BOTH
flags takes the else branch and `$out/$run_id.kill` is never created;
`AXON_KILL_FILE` is then overwritten at :286 to point at `.monitor.kill`.
`cmd_kill` reconstructs `$store/$run_id.kill` by naming convention, writes that
file, prints the tripped banner, and exits 0 — against a path nothing polls.

So an operator who asks for BOTH the kill switch and compliance monitoring gets
neither a working kill switch nor any indication of that. The failure is
maximally quiet: the flag is accepted, the command succeeds, the banner says
"kill tripped". R27 documents sub-second operator kill as a headline guarantee
(it is Layer 3 of the flagship demo's four).

Fix options, needing a product call on intended semantics:
  (a) make the two flags share one kill file, so either path trips the same
      latch — probably right, since both mean "stop this run";
  (b) have `cmd_kill` trip whichever kill file exists for the run, rather than
      reconstructing one path by convention; and
  (c) at minimum, refuse the combination at parse time instead of silently
      dropping one — never accept a flag that will be ignored.

(b) alone fixes the observed symptom and needs no semantic decision; (a) is the
better end state. Not attempted: `cmd_kill`, `cmd_status`, the R29 monitor
thread and `run_bounded`'s poll all key on these paths, so it wants one coherent
change plus tests for each flag combination.

**Execution re-triage scorecard: 8 findings, 8 answers changed.**

---

## O021 — `axon fmt` emitted source it could not re-parse (FIXED)

**Found by executing, not reading.** The four `examples/*.ax` files dirty in the
working tree at session start were not somebody's edit — running `axon fmt` on a
pristine checkout reproduced the diff byte-for-byte. `fmt` was the author.

That prompted a look at the float renderer (`fmt.rs::emit_literal`), which was:

```rust
let s = format!("{f}");
self.write(&s);
if !s.contains('.') && !s.contains('e') { self.write(".0"); }
```

Two defects, both demonstrated end-to-end against the real binary:

1. **Source destruction.** `1e400` overflows to `f64::INFINITY` during lexing.
   `format!("{}", inf)` is `inf`, which contains neither `.` nor `e`, so the
   suffix fired and the formatter wrote `inf.0`. `axon check` on the
   formatter's *own output* then failed:
   `E0001 cannot find name 'inf' in this scope`. A valid file in, an
   unparseable file out, exit 0, written in place.
2. **Unbounded expansion.** `1e100` was written as a 103-character literal and
   `6.02e23` as 26 digits.

Fixed in `fmt.rs::format_float_literal`: non-finite values emit `1e400`
(which re-parses to infinity exactly), NaN emits `(0.0 / 0.0)` (defensive — no
literal the lexer accepts yields NaN), and plain renderings over 20 chars fall
back to exponent form when that is shorter. Ordinary literals are untouched.

**The test gap is the real lesson.** `fmt.rs` already had five round-trip tests.
Every one asserts `out1 == out2` — *idempotence only*, never comparing against
the input. A stable-but-wrong rendering satisfies that, which is exactly how
both defects survived. Added `assert_float_fidelity`, which asserts the two
properties that were missing: the output must parse, and every float must
survive with an identical bit pattern. Verified fails-before: the two
bug-targeting tests fail against the old renderer, the two guard tests pass in
both states.

Same class as the golden-IR shape-vs-content gap and the vacuous-pass coverage
guard: a test that checks a property adjacent to the one that matters.

**Still open (needs a design call, not a fix).** The formatter is AST-based, and
`Literal::Float` holds only an `f64`, so the original lexeme is gone before
`fmt` runs. Three losses therefore remain and cannot be fixed here:
`1.5e2` -> `150.0`, `Circle { radius }` -> `Circle { radius: radius }`, and
blank lines inside function bodies dropped entirely. None changes program
meaning; all degrade the source. Exact preservation needs either a
lexeme-carrying `Literal::Float(f64, String)` (16 match sites across 12 files)
or a token/span-based formatter. Worth noting `emit_program` carries an
`AUDIT T9` comment about `mod` declarations having been silently *deleted* by
this same tool — that is three data-loss bugs in one formatter, which argues
the architecture is the problem rather than any individual arm.

---

## O022 — `codegen_random_i64_degenerate_bounds_match_interp` is intermittent (UNDIAGNOSED)

Failed once in a full `cargo test -p axon-core --no-default-features` run
(432 passed / 1 failed), then passed in isolation and passed again in a second
full run of the same suite (433/0) on the same commit. So it is genuinely
non-deterministic, and it is NOT caused by the T29/T30 changes — those touch the
purity walker, the builtin effect catalog, and `--risk` parsing, none of which
the test exercises.

**Cause unknown.** My first hypothesis was build contention: the test shells out
to `scripts/random_i64_parity.sh`, which does a native LLVM build, and only
14 of 56 harness scripts take the shared `flock` (see O023). I tested that
directly — ran `random_i64_parity.sh` concurrently with four other unlocked
native-building harnesses — and it passed. So the contention hypothesis is
NOT confirmed, and I am not recording it as the explanation.

The diagnostic mistake worth avoiding next time: the first failing run was
captured through `grep -E "^test result|FAILED|^error"`, which threw away the
assertion body. The harness prints the script's stdout+stderr on failure and
that is the only real evidence — capture full output when chasing an
intermittent. (Second instance of a pipe destroying the evidence needed for the
decision, after the `| tail` exit-code masking.)

Sibling of the still-undiagnosed bandit flake. Two known intermittents now.
Next step when one recurs: full output, plus `--test-threads=1` to establish
whether cross-test interference is involved at all.

---

## O023 — harness lock coverage is 14 of 56 (LEAD, not a confirmed defect)

O004 fixed the wasm subset (9 of 21 scripts took the shared `flock`). The wider
picture: of 56 harness scripts, only 14 take it, and **38 of the unlocked ones
invoke `cargo build`/`cargo run`** — `checked_arith_parity`, `exit_code_parity`,
`fuzz_parity`, `random_i64_parity`, `qemu_boot_test`, and 33 more. They run
concurrently as cargo integration tests, each shelling out to its own build.

I could not make this produce a failure on demand (see O022), so this is a lead
rather than a diagnosed cause. Two cautions before anyone "fixes" it by adding
`flock` everywhere:

  * cargo's own target-dir lock already serialises these builds, so the flock
    changes queueing discipline, not whether they serialise;
  * an earlier attempt this session to wrap an ALREADY-locked harness in a
    second flock deadlocked and left a stale holder blocking later runs.

Worth measuring (does lock coverage correlate with the observed intermittents?)
before changing.

---

## O024 — chain truncation was undetectable in BOTH verify paths (PARTIALLY FIXED)

`chain.rs`, the `axon-vm chain` CLI help, and the R34 spec all asserted that
"removing / substituting / reordering any run is detectable by `chain verify`".
Removing is not. Executed against a real 3-entry chain:

| attack                                  | before                  |
|-----------------------------------------|-------------------------|
| modify an entry in place                | `CHAIN BROKEN` exit 15  |
| delete an INTERIOR entry (the tested case) | `CHAIN BROKEN` exit 15 |
| **truncate the tail** (hide the last runs) | `CHAIN OK: 1 entries` exit 0 |
| **erase the chain entirely**            | `CHAIN OK: 0 entries` exit 0 |
| **truncate, then re-export**            | `EXPORT OK: 1 entries` exit 0 |

The mechanism is not a bug in the hash — it is what linkage means. Every prefix
of a valid chain is itself a valid chain, so linkage proves the entries you were
GIVEN are well-formed and says nothing about entries you were not given.
`--genesis` pins the ROOT; truncation moves the TIP. The auditor-facing export
path was blind for a second reason: `head` is written by whoever produced the
export, so truncate-then-re-export yields a head consistent with the shortened
list and the existing head check passes.

Only `verify_detects_missing_entry` (INTERIOR deletion) was ever tested — the
same shape as the golden-IR shape-vs-content gap and the fmt idempotence gap:
the test next to the hole tested the neighbouring property.

**Fixed:** `--expect-head` / `--expect-count` on both `chain verify` and
`chain verify-export`, plus `ChainStore::verify_pinned` / `verify_export_pinned`
and a `ChainVerifyFailure` enum that distinguishes `Broken` / `CountMismatch` /
`HeadMismatch`. All five attacks above are refused (exit 15) when a pin is
supplied. Unpinned behaviour is unchanged for compatibility but now prints
"(unpinned — truncation undetectable, see --expect-head)" instead of a bare
`CHAIN OK`. The false claims in chain.rs, the CLI help, and the R34 spec were
corrected. `scripts/r34_acceptance_gate.sh` still passes (its checks are
substring matches).

**NOT fixed — needs an architecture decision.** Nothing in the system *stores* a
pin, so the guarantee is only as strong as the relying party's own bookkeeping.
Where the tip should live — R33 quorum state, the R28 capability ledger, or an
external attestation service — is a design call. Until that exists, an operator
who never records a head is exactly as exposed as before; the CLI can now tell
them so, which is the most a local fix can do.

A characterization test (`unpinned_verify_cannot_detect_a_truncated_tail`) pins
the limitation so it cannot silently regress or be silently "fixed" unnoticed.

---

## O025 — [CORRECTED, folded into T33] guest never powers off; the run is reported as OK

**Correction (same session).** As first written this entry claimed `axon-vm run`
"has no boot timeout" and "hangs the host command forever." **That is wrong.**
`run_in_firecracker` has a bounded wait — `AXON_VM_TIMEOUT_SECS`, default 45s
(main.rs ~1914) — that kills the child and returns 124 with a clear message. I
inferred "hangs forever" from a run I had wrapped in an external `timeout 40`,
which fired 5s BEFORE the internal deadline and so hid the very mechanism I was
claiming was absent. Measuring with an instrument that preempts the thing being
measured; the same shape as the earlier `| tail` exit-code masking and the `grep`
that destroyed a flake's evidence.

What IS real, re-measured without the external timeout:

```
AXON_VM_TIMEOUT_SECS=12 axon-vm run examples/flagship/agent_task.ax \
  --kernel dist/guest/vmlinuz --initrd dist/guest/initramfs.cpio.gz --no-attest --json
  → {"ok": true, "exit_code": 124, "error": null}   and the PROCESS exits 0
```

The guest reaches its intended end state and calls `clean_halt()`, which writes
ACPI S5 to port 0x604 — **a no-op under Firecracker**, whose guest-initiated
shutdown is the i8042 reset (hence `reboot=k` in the boot args). So the guest
spins in `hlt` until the deadline. This is the second sub-cause already recorded
in **P7-KRN-04**, which this entry duplicates; it is being fixed there as T33,
along with two things P7-KRN-04 names and one it does not:

- `"ok": result.is_ok()` reports whether the launcher drove the Firecracker API,
  not what the guest did — hence `ok:true` beside `exit_code:124`
- the `-VIOLATION8` serial sentinel the guest kernel emits has no parser in
  `axon-vm` at all (`grep VIOLATION crates/axon-vm/src/main.rs` → nothing)
- **not in the finding:** in `--json` mode `cmd_run` prints and falls off the end
  of the function, so `axon-vm run --json` exits **0 unconditionally**, whatever
  the guest did. Only the non-JSON path does `process::exit(r.exit_code)`
  (verified: same run, no `--json`, exits 124). Every caller that checks `$?`
  around a `--json` invocation is reading a constant.

---

## O026 — the in-guest effect policy defaults to OPEN when a program has no manifest

Found while fixing T33 — the reason `axon_kernel_gate.sh`'s evil-agent check had
never once observed the violation it claims to test.

`cmd_run` derives the guest's `allowed_effects` as: `AXON_VM_ALLOWED_EFFECTS`
override → the program's `.axmeta` `effect_union` → the principal's grant →
**`None`**. The guest reads `None` as no restriction and prints:

```
[axon-kernel] enforce: gate active — 8 effect bit(s) allowed (0xff)
```

So `axon-vm run prog.ax` on any program without a manifest and without a named
principal boots it with **every effect granted**, including FS, Net and Exec.
The syscall gate is active and working; its ceiling is just wide open.

That is fail-open on the load-bearing control, and it bites hardest exactly where
it matters: a program the compiler REFUSES cannot have a manifest at all
(`axon check examples/flagship/agent_task_evil.ax` → 3× E1001, so
`build --emit-manifest` produces nothing), so the least trustworthy programs are
the ones that reach the guest with the widest grant.

Not fixed here: closing it means picking a default (deny-all? IO-only?) and
deciding what `run` does for a program with no manifest — refuse, or run with a
minimal grant. Both change the behaviour of every unmanifested run, which is a
call for the operator, not a bug fix to slip into an unrelated commit. It is
closely related to **O007** (axon-vm policy delivery before mmds can fail
closed) and probably wants deciding alongside it.

Worth stating plainly: the flagship demo's Layer-2 claim rests on this path. The
containment story is sound where a manifest exists; where one does not, the VM
currently grants everything.

---

## O028 — the default gate takes 4× longer if it actually verifies I-2 (needs a call)

Measured while fixing T36/GATE-03, so the tradeoff is on record rather than
guessed at.

`scripts/parity_all.sh` — the aggregator that enforces the two-engine invariant
I-2 — takes **7m49s** on this box (2026-08-04: 44 passed, 5 skipped, 0 failed, of
49 harnesses; the 5 skips need an Android NDK or headless Chrome). It runs under
`gate.sh --strict` only. GATE-03's fix sketch proposed promoting it into the
default gate and estimated ~2 min; the real number is nearly four times that.

So the default `./scripts/gate.sh` proves nothing about I-2 — its test stage is
`--no-default-features`, which makes every codegen parity wrapper in `cli_run.rs`
report `ok` while asserting nothing — and it still prints `✅ gate PASSED`.
T36 made that non-silent (the run now lists every skipped harness and says
outright that parity was not verified) but did not change what runs.

The actual decision, which is yours:

- **(a) Promote it.** Every gate run verifies I-2, and every gate run costs ~8
  minutes more. Honest, slow, and likely to get bypassed by developers in a tight
  loop — which is how ad-hoc parity running caused #27/#36/#38/#39 in the first
  place.
- **(b) Leave it in `--strict`, make CI use `--strict` + `AXON_HARNESS_STRICT=1`.**
  Local loops stay fast; the merge gate is the one that must be honest. This is
  the existing needs-human item #4 and probably the right answer, but it means
  accepting that a local green gate is not evidence of I-2.
- **(c) Split it.** A fast subset (the ~10 harnesses that need no exotic
  toolchain) in the default gate, the full suite under `--strict`. More work, and
  someone has to own which harnesses are in the fast set and why.

Related: the wrappers already call `note_harness_skip`, so the counting
machinery (O006b) is built and waiting on the policy decision.

## O027 — the AI endpoint pin only binds programs that declared a net grant

`[FIXED 2026-11-02: ceilings CE-1 (d9ad9086) + CE-3 (d54b7e73): in an asi-runtime build the AI endpoint pin is the declared hosts (or the implicit host if none) met with AXON_ALLOWED_NET and a ceiling's net list; an unceilinged run with neither stays unpinned and the docs say so (NH-C3 A)]`

Shipped as part of T35 (RT-02) and worth stating as a limitation rather than
leaving it implied by the code.

`pin_net_allowlist` constrains the resolved AI endpoint host only when the
program declares at least one `@[contained(net: [...])]`. A program with NO
containment annotation is unpinned, so `AXON_AI_BASE_URL` / `ANTHROPIC_BASE_URL`
still redirect it anywhere — verified after the fix: an unannotated program
still reached the 127.0.0.1 sink.

That is deliberate for this slice. An unannotated program made no claim to
violate, and pinning it would break the self-hosted-gateway workflow that
`ANTHROPIC_BASE_URL` exists to serve (the trainloop gateway among them). But it
does mean the guarantee reads: *"a program that says where it will connect
cannot be redirected"* — not *"AI traffic cannot be redirected."*

Closing the gap properly needs a decision, not a patch: should an AI call from
an unannotated program be refused outright (deny-by-default, breaking every
current gateway user), warned about, or left as is? It is the same shape as
**O026** (the microVM policy defaulting to open when a program has no manifest)
and the two probably want deciding together — both are "no declaration" mapping
to "no restriction" in a system whose thesis is that declarations are the
enforcement surface.

---

## O029 — `axon build`'s cache made a codegen fix silently not take effect (fixed as T38, but the class is wider)

Found the hard way: I fixed a real codegen bug (T37/F061), rebuilt the compiler,
re-ran the repro, and got the OLD wrong answer. Twice. The fix was correct and
present in `--emit-llvm` output; the linked binary was a **cached object from the
previous compiler**.

Mechanism: `axon build`'s incremental cache key is
`SHA256(source-path ‖ source-bytes ‖ triple ‖ VERSION)` where `VERSION` is
`0.1.0 (<git-short-sha>)`, with `-dirty` appended when the tree is dirty. But
`build.rs` declared only:

```
cargo:rerun-if-changed=../../.git/HEAD
cargo:rerun-if-changed=../../.git/index
```

Editing a tracked source file makes the tree dirty **without** touching
`.git/index` (that moves only on `git add`), so the build script never re-ran,
`AXON_GIT_SHA` kept reporting the last CLEAN sha, and the cache key was
unchanged across a semantically different compiler. `axon --version` printed
`0.1.0 (0718794)` with two modified files in the tree.

Fixed both layers: `build.rs` now also watches `src`, and the cache key mixes in
the compiler executable's own path+size+mtime — the version string is a *claim*
about the build, the executable *is* the build.

**Why this is worth a follow-up rather than just a fix.** For the window this
existed, any codegen work done without committing first could be verified
against a stale artifact. That includes the parity harnesses: they build from
the working tree, so a harness could compare a stale native binary against a
fresh interpreter and report PASS. I have no way to tell retroactively which
past "verified" codegen results were affected — the cache lives in
`~/.cache/axon/` and is keyed by content, not dated.

Worth considering:
1. A gate check that `axon --version` reports `-dirty` iff `git status
   --porcelain` is non-empty. One command, catches the whole class.
2. Whether the parity harnesses should pass `--no-cache` unconditionally. They
   are measuring the compiler, and a cache is exactly the wrong thing to have in
   that loop.
3. Whether any OTHER build-identity consumer (attestation digests, `.axmeta`,
   the R34 chain) trusts `VERSION` the same way. A stale identity in an
   attestation record is a worse failure than a stale object file.

---

## O030 — `sql_query`'s escaping cannot be correct for every SQL dialect at once

Surfaced by T39 (P5-25) and left as a decision rather than patched over.

The escaping now doubles `\` before doubling `'`, which closes the demonstrated
MySQL/MariaDB injection. But that fix is **dialect-specific and lossy elsewhere**:

| dialect | `\` in a param | doubling it |
|---|---|---|
| MySQL / MariaDB (`NO_BACKSLASH_ESCAPES` off — the default) | escape character | **required** — without it the param escapes its own closing quote |
| PostgreSQL, SQLite (`standard_conforming_strings` on — the default since PG 9.1) | ordinary literal | **corrupts the value** — one backslash becomes two |

So the builtin now trades a MySQL injection for a Postgres/SQLite data-corruption
on any parameter containing a backslash. That is the right trade — silent data
corruption is much less bad than remote SQL execution, and the doc now says so
explicitly — but it is a trade, not a fix, and it should not stay implicit.

The honest framing is that **rendering a query string is the unsafe pattern**.
Real safety is driver-side parameter binding, where the value never becomes part
of the statement text at all. `sql_query` cannot do that because Axon has no
database sink; it builds a string and hands it to the caller.

Options, none free:

1. **Take a dialect argument** — `sql_query(template, params, dialect)`, or a
   `@[sql(dialect: postgres)]` attribute. Correct, and an API change.
2. **Refuse a parameter containing `\`** — dialect-neutral and fail-closed, in
   keeping with the language's posture, but rejects legitimate values (Windows
   paths, regexes, LaTeX).
3. **Emit a placeholder query plus a params array** — `SELECT … WHERE a = $1`
   and `["…"]`, i.e. stop rendering values into the text entirely and let the
   eventual driver bind them. This is the only option that is actually safe, and
   it changes what the builtin returns.

(3) is the correct destination. Until a database sink exists there is nothing
forcing the choice, which is exactly why it is worth deciding deliberately rather
than discovering it when the first driver lands.

---

## O031 — native codegen silently upgrades the AI runtime from *offline* to *live*

`[FIXED 2026-11-02: ceilings CE-8 (d5e8aa21): a native AI call with no key and no mock answers the fn's declared fallback or stops with E1300 exit 5, as axon run does (NH-C10 B); live dialling was already closed in effect by 105444e6 (NH-C7 A)]`

*Found while reproducing F141 / P6-EXIT-04 (T41).* Needs a decision; not fixed.

`axon-core`'s default feature set does **not** include `asi-runtime`, so the
interpreter takes the offline branch in `interp/builtins.rs` (~4570): a declared
`@[ai(policy(fallback: …))]` is returned as `Ok(fallback)`, and with no fallback
the call is **E1300, a fatal exit 5**. The comment there is explicit: *"a program
that wants to run offline MUST declare a fallback."*

Native codegen links `axon-ai` **unconditionally** (`codegen/link.rs:333`,
`build_axon_ai`), so the same compiler binary produces an AOT program that dials
the real model. Executed, one source file, one `axon` binary:

```
$ env -u ANTHROPIC_API_KEY -u AXON_AI_MOCK axon run offline.ax
axon: ai policy: [E1300] `ai_complete` cannot run: no model reachable and no
      @[ai(policy(fallback: …))] in scope …
exit=5

$ env -u ANTHROPIC_API_KEY -u AXON_AI_MOCK axon build offline.ax -o off.bin && ./off.bin
err=ANTHROPIC_API_KEY (or AXON_AI_API_KEY) is not set
r=2
exit=0
```

Native reached the *live dispatch path* and failed only for want of a key. With a
key present it would have made a real network call to `api.anthropic.com` — in a
build configuration where `axon run` refuses to make AI calls at all.

Two separate defects fall out of this:

1. **The capability difference is silent.** `--features asi-runtime` is
   documented as what turns on live `ai_complete`. It does so for the
   interpreter only. Nothing tells a user that `axon build` ignores the flag.
2. **`fallback:` is unimplemented natively.** Where the interpreter returns
   `Ok(fallback)` and stamps `mode:"fallback"` in the audit trail, native returns
   a live `Err`. Neither the value nor the provenance record matches.

The fix is not a refusal — refusing every `ai_complete` would be far too broad,
and the divergence is invisible at compile time (it depends on `AXON_AI_MOCK` and
on whether a key is present at run time). Two workable shapes:

1. **Honor the feature gate natively.** When `axon-core` is built without
   `asi-runtime`, have codegen tell the linked runtime so — then `ai_complete`
   natively means: mock if `AXON_AI_MOCK`, else the declared fallback, else halt
   with E1300 and exit 5. The fallback string is a *compile-time constant* from
   the attribute, so codegen can pass it down; this is the one policy field
   native can honor exactly rather than refuse.
2. **Extend the ABI to carry the policy.** `__axon_ai_complete(prompt, fallback,
   budget_ptr, budget_n, …)` and move the whole R3 policy table into `axon-ai`,
   where it is ordinary Rust. This also retires the T41 budget refusal (an
   `alloca` counter in the fn prologue is per-activation by construction, which
   is exactly R3c's "per-fn-activation" rule) and the tier refusal with it.

(2) is the destination — it makes one Rust implementation of the policy table
serve both backends, which is what stopped tier/budget drift in the first place.
(1) is a smaller step that closes the security-relevant half.

**Decision needed:** whether native `ai_complete` should honor `asi-runtime` at
all, or whether "native is always live" is intended. If it is intended, it must
be *documented* and the interpreter's E1300 must stop claiming the program
"cannot run" — because natively it can, and it will.

---

## O032 — an `@[ai(policy(budget: N))]` is escaped by extracting a helper

`[FIXED 2026-11-02: ceilings CE-4 (38474a58): an @[ai(policy(budget: N))] activation bounds every model call made while it is on the stack, callees and extracts included; the first exhausted frame stops the run with E1301 (NH-C4 A)]`

*Found while reproducing F141 (T41).* Spec-blessed today; worth revisiting.

The meter keys on the fn that is *current* when the call happens, so an
`ai_complete` made from an un-budgeted helper is not counted:

```axon
fn helper() -> i64 { let x = ai_complete("hidden")  1 }

@[ai(policy(budget: 1))]
fn ask() -> i64 { helper()  helper()  helper()  3 }
```

Executed: three AI calls, `exit 0`, budget never consulted. Only a `W1310`
("AI call in `helper` has no @[ai(policy)] — cost is unmetered") marks it, and a
warning is not a ceiling.

`governance/specs/R3c-ai-budget-meter.md` §3 says the budget "counts the
`ai_complete` calls made *while that fn is the current fn*", and §"Nested"
confirms A's budget does not cover B's. So this is **implemented to spec** — but
it undercuts the spec's own stated value proposition, *"a fn can declare 'I may
make at most N model calls' and the runtime enforces it"*. A ceiling that an
`Extract Function` refactor removes is not enforcing much.

Note the contrast with the R4 agent action-log, which deliberately uses the
**enclosing** fn (`enclosing_agent`, `interp.rs` ~2078) precisely so *"a
capability builtin called from a helper of an agent is still logged to that
agent's action trail (the audit can't be escaped by indirection)"*. The budget
had the same choice available and made the opposite one. This is the same
transitive-laundering class as the R6 `@[sensitive]` taint and the `@[contained]`
sandbox, both of which were closed by call-following.

Changing it is a spec amendment, not a bug fix, and it is a real behavior change
(a program that runs today would start hitting E1301). It is also the safe
direction — fail-closed, more enforcement. **Decision needed:** should the budget
cover the callee's dynamic extent (minus nested budgeted fns, which meter
themselves)?

Note this does *not* affect the T41 refusal's soundness: the refusal condition
mirrors the enforcement condition exactly, so both backends agree on the
laundered case (both unmetered). If the budget becomes enclosing-scoped, the
refusal must widen to match — transitively, over the call graph.

---

## O033 — sandbox handles are still indices, and `sandbox_run` takes them raw

*Found while fixing P7-SEC-03 (T42).* Lower severity than the principal case;
worth closing for uniformity.

T42 made **principal** handles unforgeable tokens. **Sandbox** handles
(`sandbox_create` → an index into `self.sandboxes`, resolved with
`sbs.get(active as usize)`) were left as indices, so the same
`handle ± 1` reachability exists there.

Why it is not the same severity: a sandbox is created by the program that then
runs inside it, and the nesting guard reads `self.active_sandbox` — the
interpreter's own state — rather than a caller-supplied handle. So the "may only
narrow" ceiling that T1/T3 enforce is not bypassed by forging a handle. What a
forged sandbox handle *can* do is name a different sandbox's allowed-effect set
in a `sandbox_run`, which is worth closing before anything starts trusting a
sandbox handle as a capability the way `principal_*` did.

The fix is mechanical now that the pattern exists: give `sandboxes` the same
`by_token` map and `fresh_token()` draw. The one thing to check while doing it is
`active_sandbox`, which stores `-1` for "none" — that sentinel collides with a
token space that includes negative values, so it needs to become `Option<i64>`
first. That sentinel-vs-full-range collision is exactly what forced removing the
`h >= 0` guards on the principal builtins in T42.

Related, and deliberately left alone: `SandboxEntry.principal` is stored but only
ever rendered into an error message, never resolved for authority. It is a label,
not a capability, so a stale value there misleads a human reading a diagnostic
but does not grant anything.

---

## O034 — the guest substrate needs FS, and that is not the program's authority

`[DECIDED 2026-11-02: NH-C8 C, spike in progress (separate CE-9 lane); not built on b2/ce]`
`[SPECCED 2026-11-02: tasks/guest-fs-spec.md (DRAFT after Step 1 review; GF-1..GF-5). The CE-9 spike found C feasible on the Linux
microvm profile and not on the bare-metal guest kernel; spike code not merged (tasks/guest-fs-spike/spike-code.diff). Open.]`
`[FIXED 2026-11-02: guest-fs GF-1..GF-5 (e149e969..77274a15, audit fixes 749db550/0285e7a4). On the Linux microvm profile the guest
loads the program from an inherited fd before the gate, and `"fs": "none"` gives the program empty path scopes plus a substrate
filter (path syscalls EACCES). The kernel gate runs the flagship good/evil pair in the guest (S25). The bare-metal guest kernel does
not run programs (FG-041), so this fix does not cover it. NH-F4 A: no kernel-level path scoping.]`

*Found while closing OSK-P7-C3 (T48).* Needs a decision; the gate states the
grant explicitly meanwhile.

Closing the guest kernel's fail-open defaults surfaced a modeling question the
`EffectSet(0xFF)` default had been hiding. `examples/flagship/agent_task.ax` has
an honest effect union of `["IO"]` — it only prints. Run it in the microVM with
exactly that grant and it dies:

```
VIOLATION: syscall 257 blocked (FS not in policy)
```

Syscall 257 is `openat`. The guest runs the **interpreter**, which must open
`/axon/program.ax` before a single line of Axon executes. So the effective grant
a guest needs is *the program's effects ∪ what the substrate itself requires*,
and those are different things with different owners.

Three ways to resolve it, none free:

1. **axon-vm unions a documented substrate baseline** (`FS`) into any
   manifest-derived grant. Simple, and it makes the common case work — but every
   guest then holds FS, so a program that declares no file access can still read
   any file the guest can see. The capability story would be weaker than the
   `@[contained]` story one layer up, which *does* scope by path.
2. **Load the program before installing the gate**, so the substrate's own I/O
   happens outside the policy. Correct in principle; it moves the trust boundary
   and needs the loader to be part of the TCB rather than gated code.
3. **Scope FS at the syscall gate by path**, so the substrate may open
   `/axon/program.ax` and nothing else. Strongest, and the most work: the gate
   currently classifies by syscall number, not argument.

(2) or (3) is the destination — (1) trades away the property the microVM exists
to provide. Until then `scripts/axon_kernel_gate.sh` passes `IO,FS` explicitly
for the good-agent case with a comment saying why, so the gate is honest about
what it grants rather than relying on a default that grants everything.

**Decision needed:** whether the substrate's own syscalls belong inside the
policy at all. Note this was invisible while the default was open — the gate
"passed" by granting full authority, which is exactly what Layer 3 claims to
test.

---

## O035 — quorum votes are not authenticated, and cannot be without a key decision

*Found while working P4-OS-12 / P7-SEC-04 / P7-KRN-07 (T49).* The remaining half
of that finding. **Decision needed.**

A `.vote` file carries no signature or MAC. `collect_responses` reads every
`*.vote` in a directory, and `voter_tcb` is a string the vote declares about
itself. Executed against the CLI:

```
$ printf '{"voter_tcb":"axtcb1-ext:0000…","run_id":"deploy-prod",
           "approved":true,"reason":"forged","lineage_root":"h1"}' > forged1.vote
   (×3)
$ axon-vm quorum check --responses-dir . --n 3
QUORUM MET: 3/3 approvals        exit 0
```

Anyone who can write that directory is the entire quorum. The module header
described these as "attested VoteRequest/VoteResponse"; nothing verified either,
and T49 corrected the claim rather than leave the tool asserting a property it
does not have.

T49 closed the two holes that need no key material — votes are now bound to the
run they name (`--run-id`), and the operator can pin the expected identity
(`--expect-tcb`). Both raise the bar; neither makes a vote authentic. An attacker
who knows the real run id and the real TCB digest — both of which appear in the
request file the voters were given — can still forge the whole quorum.

Real authenticity needs each voter to sign its response, which needs a decision
this module cannot make:

1. **What key?** The R26/R31 attestation path already establishes a per-guest
   identity. Reusing it binds a vote to an attested TCB, which is the property
   the design wants — but it couples the quorum to hardware attestation being
   live, and today the software-TPM stand-in lane is the only one that runs.
2. **Distributed how?** The aggregator needs each voter's public key, and the
   binding from key to voter identity is the whole trust question. A file of
   pinned keys next to the responses directory is the smallest thing that works
   and is itself a thing an attacker would target.
3. **Or avoid keys entirely** by making the transport authenticated instead —
   the R33 vsock path (§5.2.2, not yet built) could carry votes over
   per-guest channels the host controls, so a vote's provenance comes from the
   channel rather than from its contents.

(3) is likely the right destination for the microVM fleet, since the transport
already exists as a design and the file-based exchange is explicitly a scoped
stand-in. Until one is chosen, **the responses directory is part of the TCB** —
now stated in the module header and the CLI help, so an operator reading either
learns it before relying on the gate rather than after.

---

## O036 — the differential parity harnesses run, or don't, depending on what built `target/debug/axon` last

*Found while fixing GATE-04 (T51).* P6-GATE-03, with its mechanism confirmed and
its conclusion corrected by execution. **Decision needed.**

`scripts/fuzz_parity.sh` resolves the codegen binary as *"prefer an
already-built one … if THAT fails (no LLVM / build lock held by a parent cargo),
skip cleanly"*, then probes whether that binary can actually emit native code —
a `--no-default-features` build leaves an `axon` that can `run` but not `build`.

So the wrapper's outcome is keyed on a **shared, mutable build artifact**, and
both outcomes were observed in one session:

```
run A:  target/harness-skips.log records "codegen unavailable — fuzz parity"
        (test returns in milliseconds, asserting nothing)
run B:  codegen_fuzz_parity_finds_no_divergence runs 75s and asserts
        "fuzz_parity: PASS"
```

Nothing about the harness or the test changed between them — only which command
had last written `target/debug/axon`. My own earlier interpretation, that these
harnesses "never run inside `cargo test`", was wrong: they run whenever the
binary at that path happens to be codegen-capable. That is worse than never
running, because it means a green suite carries no information about whether the
primary I-2 differential guard executed.

T51 makes a *failing* harness impossible to mistake for a skip, and
`AXON_HARNESS_STRICT=1` turns any skip into a hard failure — so the condition is
now detectable. It is not yet prevented.

Two ways out:

1. **Delete the in-suite wrappers** and promote `parity_all.sh` from `--strict`
   into the standard gate. Honest, and it stops the unit suite implying coverage
   it cannot guarantee — but it moves that coverage out of the loop most
   contributors actually run.
2. **Give the harnesses their own binary** — `target/parity/axon`, built once by
   the gate and resolved via an env var. The feature and lock collisions both
   disappear, the artifact is not shared with whatever a developer last built,
   and the wrappers assert deterministically.

(2) keeps the coverage where it is useful and removes the non-determinism, which
is the actual defect. **Decision needed:** which. This interacts with the pending
"`AXON_HARNESS_STRICT=1` in CI" decision — under (2) strict mode becomes
enforceable; under (1) there is nothing in-suite left for it to guard.

---

## O037 — `r31_acceptance_gate.sh` greps for test NAMES; it never runs them

*Noticed while fixing P4-OS-11 (T52).* Small, and the same vacuous-gate class as
GATE-04/GATE-05.

The gate's core loop is:

```bash
for name in "${REQUIRED_NAMES[@]}"; do
    if grep -q "$name" "$LIB_SRC" "$VM_SRC" 2>/dev/null; then pass "found: $name"
```

So a required test is satisfied by its **name appearing anywhere** in either
file — including in a comment, a doc string, or a `#[ignore]`d body. The gate
proves the string exists, not that the property holds.

This is exactly how P4-OS-11 survived: `extended_tcb_wired_into_run` was present
and passing, and the gate was green, while the thing it was named after —
`--extended-tcb` actually gating the boot — did nothing. The test measured and
compared a digest *in a unit test*; the CLI path never called `verify_extended`
at all. A name-presence check cannot tell those apart.

Fix is mechanical: run the tests and assert on the result —
`cargo test -p axon-vm -p axon-attest -- --exact <name>` per required name, or a
single `cargo test` run whose output is parsed for each name reporting `ok`.
That also catches the `#[ignore]` case, which name-grepping cannot. Worth
sweeping the other `REQUIRED_NAMES`-style gates for the same shape at the same
time — `grep -l REQUIRED_NAMES scripts/*.sh` finds them.

---

# Opportunities — build-loop over `AXON_FOR_RLM.md` (2026-08-06)

Deferred work found during the RLM build. Logged, not acted on.

## O-RLM-01 — ten more verbs still throw their diagnostics away (proposed: HIGH)

T-R3 fixed `run`. `run_check_pipeline` — whose entire body flattens typed
diagnostics to `[CODE] message`, dropping `help`/`file`/`line`/`col`/`expected`/
`found` — has **eleven** callers, and the other ten are untouched:
`main.rs:2354, 2447, 2526, 3032, 3136, 3974, 4519, 5014, 5485, 5936` (`test`,
`deploy`, `ast review`, `doc`, `redteam`, and others).

So `axon test` and `axon deploy` report the same location-free, help-free
diagnostics `run` did. Decision D2 assumed this wrapper had one caller and could
simply be deleted; it is shared, not obsolete. Converting the remaining ten is a
mechanical but real task, and the corpus equivalence test from T-R3 generalises
to it directly — one `verb × corpus` matrix asserting every verb agrees with
`check`.

## O-RLM-02 — `const` and `var` get no help, at the resolve tier (proposed: MEDIUM)

`[FIXED 8363eb97: const/var foreign_keyword_help at the resolve tier (crates/axon-core/src/resolver.rs:494-497); test crates/axon-core/tests/parse_help_probe.rs:133]`

`AXON_FOR_RLM.md` §1 names both. Probing showed they lex as ordinary identifiers
and fail at name resolution (`cannot find name \`const\` in this scope`), not at
the parse tier, so `parse_help` is never called for them and cannot be. They are
exactly as unrepairable as `let mut` was. The fix is the same shape one tier
down: a help row on the unresolved-name diagnostic when the name is a known
foreign keyword. Pinned as a negative test today
(`parse_help_probe.rs::const_and_var_do_not_reach_the_parse_tier`) so the
tier fact is not re-discovered.

## O-RLM-03 — repo-wide `cargo fmt` is red, and it blocks the project's own gate (proposed: MEDIUM)

~40 files under `crates/axon-core/src/` are unformatted at HEAD (`builtins.rs`,
`capabilities.rs`, `checker.rs`, `codegen/*`, …), pre-existing and from the
parallel R21/R23 track. Recorded as O005 by the previous build loop and still
open, so this is its second sighting.

The practical cost this run: `cargo fmt -- --check` cannot be used as a gate at
all, so each task had to diff its own files against HEAD to prove it added no
formatting debt. A one-shot `cargo fmt` would fix it and collide with whatever
that track has in flight — which is why it was declined before and is declined
again, not because it is hard.

## O-RLM-04 — the clippy gate is an allowlist, and six crates are outside it (proposed: MEDIUM)

`[FIXED 5e6e8f1c: six crates in runtime-crate clippy (S14) + clippy coverage stage S15 (scripts/gate.sh:984-1015)]`

`scripts/gate.sh` lints `axon-core` (under `--no-default-features` only) plus
`axon-rt/ai/surface/gfx-mock/domain/vm/attest/ledger`. Not linted:
**`axon-intent`, `axon-os`, `axon-web`, `axon-audit`, `axon-certcheck`,
`axon-signal`**. `axon-os` currently carries ~11 warnings including a dead
`append_entry` (`monitor.rs:287`).

This is the third recorded instance of the same class. The fix is one line in
`gate.sh`; the reason it keeps recurring is that a green gate reads as coverage.

## O-RLM-05 — the audit ledger cannot detect tail truncation (proposed: HIGH)

`crates/axon-audit/src/lib.rs:349` `verify_chain` walks entries checking
`seq`/`prev_hash`/`entry_hash`, but nothing anchors the tip or the expected
length. `Ledger::open` reads whatever lines are present, so deleting the last N
lines of the JSONL yields a chain that verifies **clean** — an audited program
can erase its own trailing FS/Exec records. Found by reading the code during the
pre-build survey; independently reproduced three times by the 2026-08-01 triage
as finding P6-COV-02, which is still open. Needs an externally-anchored tip or a
signed entry count.

## O-RLM-06 — `axon-web` has no auth and `Access-Control-Allow-Origin: *` (proposed: MEDIUM)

`[REVISED 499d08d2: wildcard ACAO removed (crates/axon-web/src/server.rs:71-93). Open - no auth/Origin/CSRF; a cross-origin simple POST still executes]` `[INFERENCE: not probed]`

`crates/axon-web/src/server.rs:70`. Every `POST /api/*` shells attacker-supplied
program text into the interpreter. It binds loopback only, which is the
mitigation, but there is no Origin check and no CSRF token — and a `fetch` with a
default `text/plain` body is a CORS *simple* request, so no preflight blocks it.
Any page the user visits while the server is up can drive it, and `ACAO: *` lets
that page read the results. Triage finding P4-PROD-11, still open.

## O-RLM-07 — the repair round is unprimed, so the diagnostics are measured through a channel that discards them (proposed: HIGH — and cheap)

Found by the T-R5 gate measurement. `repair_prompt`
(`atlas/spikes/rlm-engine/src/axon_engine.rs`) takes **no primer**: every repair
call in R9 is zero-shot, whatever the generation arm was given.

The consequence is measured, not theorised. Post-repair was 5/8 against a
first-try of 5/8 — **+0** — and on the vowel task the *first* generation wrote
`let i = 0` correctly while the *repair* introduced `let mut i`. The language
card suppressed the habit and the unprimed repair round put it back, faster than
the diagnostic could correct it.

So the headline conclusion "better diagnostics did not improve repair" is not
supported by this run, in either direction: the experiment cannot see it. The
fix is to pass the primer into `repair_prompt` and re-run — one afternoon, ~24
model calls — and it is the measurement that would say whether Axon's ceiling
with a card is 5/8 or higher. It should be run **before** any decision about
§4/§5, because the gate D6 asks about is exactly that ceiling.

Do it as a fourth arm rather than by changing `run_arms`, so the published
zero-shot-repair numbers stay comparable.

## O-RLM-08 — the remaining 3 failures are three more table rows, not a new problem (proposed: MEDIUM)

With the card, `mut` is gone from first generation. What fails instead:
`or`/`and` where Axon wants `||`/`&&`; method syntax on arrays (`v.max()`,
`s.len()`); and one lexer-level rejection (`unexpected character`). The first two
are exactly the shape `parse_help` already handles and would be two more rows
plus two probe cases. The third needs a look at what the model actually emitted.

---

# Opportunities — loop 2 (the two follow-up specs), 2026-08-06

## O-RLM-09 — `axon test`'s PARSE tier still flattens (proposed: MEDIUM)

U2 converted every `run_check_pipeline` caller, but `axon test` reaches the
parse tier through `parse_source_files` (`lib.rs:380`), a **public API returning
`Vec<String>`** with four callers. Converting it to typed diagnostics is a
public-interface change and was out of U2's scope.

Visible, not hidden: `cli_run.rs`'s verb matrix carries
`TEST_VERB_PARSE_TIER_IS_A_KNOWN_GAP` and skips exactly those cases, so the hole
is in the test source rather than in a silently-passing assertion.

## O-RLM-10 — the language card does not mention character literals (proposed: HIGH)

The measured cause of all three remaining fluency failures is `c == ' '`. The
compiler now names it (U6), but the **card** still does not, so the model writes
it on first generation every time and spends its one repair round recovering.
Adding one line to `LANGUAGE_CARD` is the obvious next measurement — and it must
be measured ALONE, since changing the card and the diagnostic together is what
A2b was written to prevent.

## O-RLM-11 — the diagnostic did not repair, even when correct and primed (proposed: HIGH — research)

The most interesting negative result of the loop. With the card in the repair
prompt AND a correct, specific diagnostic naming the construct and its
replacement, the score stayed 5/8 and the same three tasks failed. `check`
carried `help` on 9 task-runs, up from 3, so the mechanism fired three times more
often and moved nothing.

Note this was measured with the FIRST version of the char-literal hint, which
was wrong (it claimed `char_at` returns a `str`). The corrected hint has not
been measured — the atlas working tree moved to another branch mid-run. So the
honest status is: *unmeasured with correct advice*. That single re-run is the
cheapest experiment on this list and the one that decides whether the diagnostic
work pays at all.

**UPDATE 2026-09-07 — attempted, and it did not answer the question.** The
re-run happened (atlas `37e355a`/`f87ac43`, artifact
`measurements/card-gate-corrected.txt`) and scored **8/8 first try, stable over
three runs**, against a contemporaneous README-primer control at 5/8. But it is
**not attributable**: four card changes landed between the 5/8 baseline and the
re-run — `1170645` (character literals in the card, independently measured
**5/8 → 7/8 on its own**), `15d7eea` (the card's builtin list was false, "worth
3 tasks"), `7de6450`, `faa326e`. `spec-high-security-gates.md` S4 names this
exact constraint, and the run violated it.

The README control does not save the comparison, because it is not a
card-minus-diagnostics arm — it is a different primer that never carried the
char-literal guidance, so 8-vs-5 is card-vs-README.

What survives: the card **alone** reached 7/8 before the corrected advice
existed, so the diagnostics work is bounded above by the 7 → 8 step and may be
worth nothing.

**ANSWERED 2026-09-07 — it is worth nothing, and the original finding stands.**
The isolating run held the card, gateway and task set fixed and varied ONLY the
axon binary, across ONE commit (`6b89557` wrong advice → `831895a` corrected).
Verified as a single-variable pair by diffing the two binaries' output on the
same source: same code, same span, differing only in the `help` string.

|                      | `6b89557` wrong | `831895a` corrected |
|----------------------|-----------------|---------------------|
| card, first try      | [5, 5, 5]       | [5, 5, 5]           |
| card, post-repair    | [5, 5, 5]       | [5, 5, 5]           |
| README control       | [3]             | [3]                 |
| primed repair (a)    | [6, 6, 6]       | [6, 6, 7]           |
| `check` carried help | 9 task-runs     | 9 task-runs         |

(3 trials per arm, both arms complete. The lone 7 in the primed arm is noise:
(a) and (b) disagree about which trial produced it, on identical diagnostic
text. One task is 12.5 points here, which is why the harness reports spreads and
refuses to average.)

Identical. And critically **not vacuous**: help was delivered on 9 task-runs per
arm, so the model *was* shown the corrected text and repaired exactly as often
as with the wrong one. (Contrast the 8/8 arm on current main, where first-try
success means repair never fires, `check carried help` is 0/8, and the binary is
causally inert — that comparison could not have answered anything.)

So O-RLM-11's title is literally true and its discount was wrong: the diagnostic
did not repair, and the reason was not that the hint was incorrect. Artifact:
atlas `measurements/narrow-diag-isolation.txt`.

This also settles the 5/8 → 8/8 attribution in the honest direction. That gain
is the card rewrites plus the **language capability** work landing after
`831895a` — `48038b3` (str_chars/char_code), `526c7d2` (`str + str`), `f2c3eaf`
(array `+`), `84db563` (`let mut`), `8d01947` (generic `arr_push`). Making the
language accept what the model naturally writes, and saying so in the card,
moved the number. Repairing after the fact did not. **Prevention beat repair.**

Limits: a null over 8 tasks with 3 help deliveries excludes a large effect, not
a small one. And the harness measures card and diagnostics as a SUM by
construction — a better card raises first-try, which drives diagnostic delivery
toward zero — so this experiment gets *harder* to run as the card improves.

## O-RLM-12 — two type-checking entry points that must agree, and no test that they do (proposed: MEDIUM)

`lib::check_pipeline` and `main::run_check_pipeline_located` run the same passes
and carry a code comment saying they must stay in sync. They had drifted:
`check_pipeline` dropped every resolver diagnostic's `fix`, so library consumers
saw no help where the CLI showed it (fixed in U5). The comment is not a test.
The same corpus trick the verb matrix uses would work here: run both over the
refused-programs corpus and assert they produce identical diagnostics.

## O-RLM-13 — the containment refusal (E1001) has no line number, in any verb (proposed: MEDIUM)

Found by loop 2's smoke test, which asked `axon deploy` on a containment
violation to show file, line and help. It shows file and help; there is no line,
and `axon check` has none either — so this is not a delivery gap that U2 missed
but a **pre-existing** one in the capability checker, which emits its diagnostic
with a dummy span. `PipelineDiagnostic::json` correctly omits `line`/`col` when
they are 0 rather than faking them.

E1001 is the diagnostic a containment host shows a model when the compiler
refuses its code, so "which call was refused" is exactly the question a reader
has. The message names the call (`read_file("/etc/passwd")`), which is why this
is MEDIUM rather than HIGH — the information is recoverable by searching, just
not by jumping.

Fix: carry the offending call's span through `capabilities::check_capabilities`
into its `Diagnostic`, the same way the resolver already does.

---

# Opportunities — the HIGH-tier loop, 2026-08-06

## O-HI-01 — `r34_acceptance_gate.sh` asserts behaviour that T48 deliberately removed (proposed: MEDIUM)

`r34` fails at HEAD, before and after this loop's changes, in a section this loop
did not touch:

```
✗ run --chain-stamp → exit 2, output: 'axon-vm: no effect grant: … Refusing to
  launch rather than sending a null policy to the guest' (expected CHAIN BROKEN, exit 15)
```

The gate expects a run that T48 **intentionally** made refuse. So the gate is not
detecting a regression; it is asserting the pre-T48 behaviour. Fix is to give the
chain-stamp case an explicit grant (`AXON_VM_ALLOWED_EFFECTS` or a manifest) so
it reaches the chain logic it means to test.

Pre-existing and unrelated to S2 — verified by running the HEAD version of the
script, which fails identically.

## O-HI-02 — O026 was already fixed, and the opportunity entry did not say so (proposed: MEDIUM — process)

O026 ("the in-guest effect policy defaults to OPEN") was carried into this
spec's `needs-human` set as a live decision. It is **closed**: AUDIT T48
(`axon-vm/src/main.rs:1114`) makes the launcher refuse rather than emit a null
policy, and the comment records that the guest now denies on ambiguity too.

The process lesson is the one worth keeping: this loop carefully re-read every
source entry's *text* — which is what caught six "decision needed" markers — but
did not check whether the *code* had moved since the entry was written. An
opportunity can be stale in the CLOSED direction, and handing someone a decision
they already made is its own kind of wrong answer.

Sweep the rest of `opportunities.md` against current code before the next loop
plans from it.

## O-HI-03 — H2/O031 reclassified: native AI builds are an INTENDED capability (proposed: HIGH — decision, not code)

`[FIXED 2026-11-02: closed in effect by 105444e6 (native no longer dials a model; NH-C7 A); ceilings CE-8 (d5e8aa21) makes the no-key native path mirror the interpreter (fallback or E1300 exit 5)]`

`[REVISED 105444e6: native no longer dials a model - live calls refuse with exit 2 (crates/axon-ai/src/lib.rs:410,433); docs line per tasks/asi-fixes-spec.md AF-6(a) in axon build --help (crates/axon-core/src/main.rs:127-131) and spec/axon-for-llms.md §7]`

Attempted on the "fix all" instruction and **reverted**, because implementation
revealed what the opportunity entry could not.

O031 frames it as a defect: `axon-core`'s default features exclude
`asi-runtime`, so the interpreter refuses `ai_complete` (E1300), while codegen
links `axon-ai` unconditionally and produces a binary that dials the model live.
That divergence is real and reproducible.

But the repo has **three tests asserting AI programs must build natively** —
`build_refuses_non_balanced_ai_tier_e0910_r3` explicitly requires that "a
balanced-tier ai_complete must still BUILD", and the other two assert that only
*specific* shapes (per-call tier, `@[ai(policy(budget: N))]`) are refused. So
native AI is a supported, tested capability with a deliberately drawn refusal
boundary, not an oversight.

Gating the native link on `asi-runtime` therefore **removes a capability people
rely on**. That is a product decision with external-behaviour exposure, which is
the definition of `needs-human` — and it is why the attempt was reverted rather
than shipped behind a flag.

The choice, restated with what is now known:

1. **Gate native on `asi-runtime`** — the two paths agree; native AI builds stop
   working for anyone not passing the feature, and three tests change.
2. **Make the interpreter live too** — the paths agree in the other direction;
   `axon run` starts making network calls in the default build, which is a much
   larger blast radius.
3. **Document the divergence** and keep both — cheapest, and leaves a capability
   difference decided by execution path rather than by grant.

No recommendation is adopted. Worth noting (1) is still my suggestion, but it is
a capability removal and belongs to whoever owns that contract.

One thing that IS safely fixable without the decision: nothing about the current
behaviour is stated where a user would see it. `axon build --help` and the AI
docs could say that a native build makes live AI calls regardless of
`asi-runtime`, which is true today under every option above.

## O-SESS-01 — `arr_push` is `[i64]`-only, so a list of records cannot be BUILT (proposed: HIGH — blocks the RLM head-to-head)

`[FIXED 8d019471 (arr_push generic) + 79ab856e (AX-44, native any element type): arr_push is [T], T -> [T] (crates/axon-core/src/builtins.rs:614-616; CHANGELOG.md:472)]`

Found trying to port `atlas/spikes/rlm-engine/src/stateful.rs`'s chain fixture to
Axon for the head-to-head against CPython.

`arr_push` is `params: [("xs", "[i64]"), ("x", "i64")], ret: "[i64]"`
(`builtins.rs:402`), and its own doc says why: *"Concrete-typed for i64 today;
generic [T] form waits on Phase 8."* The whole `arr_*` family is the same shape.

The consequence is sharper than a missing convenience. Axon can **represent** a
list of records — `let rows = [Rec { id: 1, region: "north", amount: 120 }, …]`
round-trips through the session's literal store correctly, verified — but it
cannot **construct** one from parsed input of unknown length. There is no
`arr_push` that accepts a `Rec`.

`stateful.rs`'s chain step 1 is "parse the dataset into a list of records". So
the fixture is **not expressible in Axon today**, and the harness's own rule
applies: *"the chain fixture is not expressible on this engine, so a reuse rate
or a token ratio from it would be a measurement of the harness."*

This is therefore the gate on the entire stateful head-to-head, which is the
measurement the RLM thread has been aimed at. Generic `[T]` for the `arr_*`
family is Phase 8 work per the doc; a narrower unblock would be a generic
`arr_push` alone.

## O-SESS-02 — the session has no `axon session` verb (proposed: MEDIUM)

Cell splitting and module composition live in `scripts/axon_session.py`, using
brace counting rather than the parser — so a `{` inside a string literal or a
comment will mis-split a cell. The value persistence is real and in the
interpreter; the ergonomics are a shell script. Moving the driver into the CLI
and giving it the real parser is the slice that makes this a feature.

## O-RLM2-01 — closures cannot persist, so a model must use `fn` for reusable helpers (proposed: MEDIUM — card content)

Found building M3. `let f = |x: i64| { x + 1 }` evaluates fine within a cell, but
a closure has no literal form, so it is correctly SKIPPED from the dump and `f`
is gone in the next cell. `fn f(x: i64) -> i64 { … }` persists, because it is a
declaration.

This is a real property of the session, not a bug, and it is the kind of thing
the language card should state: **define reusable helpers with `fn`, not
`let f = |x| …`**. Unlike a card line targeting one benchmark task, this
describes a genuine constraint a model will otherwise hit repeatedly. Add it when
the card is next revised, and measure the card change alone (A2b).

## O-RLM2-02 — three fixtures asserted "parses cleanly" for programs that panic at run (proposed: MEDIUM)

M4's checker guard turned `phase36_iterator_patterns`, `phase44_option_chaining`
and `phase47_closure_composition` red. Investigating showed the guard was right
and the fixtures were wrong: each passed a named function to a function-typed
parameter, which the interpreter cannot evaluate — verified by disabling the
guard and running one, which panicked with `undefined identifier is_even`.

So three fixtures had been asserting, for as long as they existed, that a
program *parses* — while that program could not *run*. A `*_parses_cleanly` test
is exactly as strong as its name and no stronger, and nothing else covered these.

Fixed here by converting them to the lambda form, which runs. The wider question
is whether other `*_parses_cleanly` fixtures are in the same position: a sweep
would be `axon run` (or `axon test`) over every fixture that currently only has
its parse asserted.

## O-RLM2-03 — 8/8 needs `str_concat` awareness too, not just `mut` (proposed: HIGH)

`[FIXED 3df08219 + 1d01b014: + concatenates str and the card says so (crates/axon-core/src/card.rs:123); in-place s = s + t AX-31 (CHANGELOG.md:513)]` (8/8 not re-measured)

Found finishing M5. The last fluency failure was `let mut result = ""` in a
string accumulator, and M5 makes the `mut` parse. But the same task then does
`result = result + ch`, and **Axon has no `+` for strings** — concatenation is
`str_concat(a, b)`. So that task hits TWO walls and M5 only removed one.

Two ways to close it, and they are different in kind:

1. **Card line** — "concatenate with `str_concat(a, b)`, not `a + b`". Cheap.
   Arguably not overfitting: string building is universal, not benchmark-shaped.
   But it is another card line, and the card is at diminishing returns.
2. **Make `+` concatenate strings** — a language change, in the same family as
   M5 and with a stronger claim to being right (every neighbouring language does
   this, and `+` on two strings has no other meaning in Axon so nothing is
   ambiguous). Bigger blast radius: typing, codegen, and the i64/f64 operand
   checks.

Recommend measuring (1) first, since it is a card change that can be measured
alone per A2b, and it tells you whether the ceiling is actually at 8/8 before
anyone changes the language a second time.

**Do not assume M5 alone reaches 8/8.** It has not been measured, and this is a
concrete reason to expect it will not.

## R42 build loop — deferred

- **[med] Native lowering for the character builtins (T4).** All seven are E0910-refused. `STR_OUT_EXTERNS`
  + `synthesize_str_out_wrapper` already exist and cover `str -> str` with implicit out-params, so
  `str_char_at`/`str_char_slice` are a row each plus an `axon-rt` impl. `str_chars` returns `[str]` and
  has no array-out synthesis, so it stays refused until one exists. Sound today (refusal, not
  divergence) — this is a capability gap, not a correctness risk.
- **[med] Native lowering for the JSON builtins (T5).** Same story, 10 builtins, 18 E0910 refusals.
  These call `serde_json`, so native needs an `axon-rt` JSON surface; larger than T4's.
- **[med] R42 §9 Q6 — expected-VALUE rows in the parity harnesses generally.** `fuzz_parity.sh` and its
  ~22 siblings are agreement oracles: they compare interp against native and are therefore blind to any
  bug the two SHARE, which is every bug in the reference semantics. That is exactly how the `str_slice`
  UTF-8 bug survived while being in the corpus with non-ASCII inputs. R42 added an expected-value gate
  for its own slice only. Doing this across the suite is its own spec.
- **[low] `len()` on a match-bound `[i64]` fails inference.** `len([1, 2, 3])` type-checks, but
  `match json_arr_i64(s) { Ok(xs) => len(xs) ... }` gives `E0102 expected str, found [i64]` — so the
  polymorphic length works on an array literal but not through that binding. Found while writing
  `json_arrays.ax`; worked around with `arr_sum_i64`. The language card claims
  `len(x) -> i64 [str or array]`, so either inference or the card is wrong.
- **[low] `to_str` is not polymorphic over f64 in an argument position.** `to_str(f)` on an f64 gives
  `E0102 expected i64, found f64`; `to_str_f64` is required. CLAUDE.md states `to_str` is "polymorphic
  over scalars (i64/f64/bool)". Same class as above: doc/impl disagreement, low blast radius.
- **[low] R42 §9 Q3/Q4 remain needs-human.** `file_remove`'s capability policy (irreversible deletion,
  R11 risk integration) and hashing ownership (R28 vs R33 vs R42) are both unresolved by design.
- **[RESOLVED 2026-08-08] String interpolation silently DROPS content after a valid expression inside
  `{...}`.** Fixed in `parser.rs::parse_fmt_inner_expr`: the sub-parser must now consume the slot in
  FULL, and leftover tokens are a parse error naming the `{{` escape. The two adjacent arms that were
  loud but contextless (a slot that does not tokenize, e.g. `{\d,4}`; a slot that runs out
  mid-expression, e.g. `{x + }`) now carry the same hint, since they are the same caller mistake.
  Verified fail-first, and the whole `.ax` corpus was scanned for slots the new check would reject —
  every comma-bearing slot was either a real call's arguments or already doubled. Guard test:
  `parser::tests::leftover_tokens_in_an_interpolation_slot_are_refused_not_dropped`. Note the check is
  in the PARSER, not the lexer as this entry originally guessed. Original report follows.
  `"a{2,3}"` lexes as the string `a2`: interpolation evaluates `2` and discards `,3` with no
  diagnostic. Compare `"a{}"` and other malformed forms, which DO error (`unclosed \u{7b} in
  interpolated string`). Found via R42's regex surface, where it is severe: every counted-repetition
  pattern a model writes (`re_find("a{2,3}", s)`) silently becomes a search for a different literal
  string and returns no match. Worked around by documenting `{{n,m}}` in all six `re_*` doc strings and
  the fixture, but the underlying behaviour is a silent-wrong-answer in the LEXER and deserves its own
  fix: `{2,3}` should be a parse error, or literal, never "evaluate the prefix and drop the rest".
  Same family as the `str_slice` UTF-8 bug this spec opened with.
- **[med] Native lowering for the regex + encoding builtins.** All 10 are interp-only (E0910-refused).
  The Pike VM is pure Rust in `interp/regex.rs` and could move to `axon-rt`, but its `[str]`-returning
  functions need array-out synthesis that does not exist yet (same blocker as `str_chars`).
- **[low] The "native codegen build is SLOW" claim is stale in five more places.** `BUILD_RESOLVED.md`
  established that `cargo build -p axon-core` is ~3s (the stall was a `serde-json` x `codegen`
  default-feature collision), but `dev.sh:4,24,159`, `scripts/r1_build_measure.sh` and
  `crates/axon-core/src/codegen/builtins.rs:328` still tell a reader the build hangs — and `dev.sh`
  steers developers away from the codegen build on that basis. The user-facing CLI hint in
  `main.rs::cmd_build` was corrected 2026-08-08; the rest is a doc sweep, and `r1_build_measure.sh`
  needs care because it uses the old numbers as deliberate historical BASELINES, which should stay.
- **[med] Capability probes in the test harness must exercise the capability.** Three R42 tests skipped
  on `axon build --help` exiting non-zero, but the `build` verb is registered regardless of the
  `codegen` feature, so `--help` always succeeds and the skip never fired — the tests then asserted
  E0910 against a binary that replies "requires building axon with the `codegen` feature". Second
  instance of this exact class (first: `qemu_boot_test.sh`'s stale `--help`-presence heuristic).
  Fixed for those three via `build_output_or_skip`, which probes the real build's error text. WORTH
  SWEEPING: grep the harness for other `--help`-based or flag-presence-based feature probes.
- **[low] Measure whether the language card should mention the `{{` brace escape.** The card never
  teaches `{...}` interpolation at all (it teaches `println(to_str(n))` and concatenation), so a model
  is unlikely to reach the slot rule — and as of 2026-08-08 a malformed slot is a loud parse error
  rather than a silent wrong string, which removes the severe failure mode. Deliberately NOT added:
  measured card additions have COST tasks before (9 -> 6 -> 4 of 16 on tasks_hard), so this needs an
  A/B arm in `axon_card.rs::card()`, not an assumption.
- **[med] Two harness tests rebuild the binary their sibling tests probe, mid-stage.**
  `codegen_exit_codes_match_interp` and `codegen_handler_tail_resume_lowers_via_parity_harness` shell
  out to scripts that run `cargo build -p axon-core` (codegen, default features), overwriting
  `target/debug/axon` — which is the SAME path `CARGO_BIN_EXE_axon` resolves to for every other test in
  the binary, and `cargo test` runs them in parallel threads. So a codegen-less stage can have its
  binary swapped to codegen underneath tests that are asserting codegen-less behavior, and vice versa.
  Observed as both tests failing with "native build failed (the interpreter exited 101)" inside
  `cargo test -p axon-core --no-default-features`, while both PASS in isolation once a codegen binary is
  in place. FOURTH occurrence of the concurrent-build class and the first where the test suite races
  ITSELF rather than a human editor. Options: have the harnesses build to a private `--target-dir`, or
  mark these `#[serial]` and pin the binary they use. Not fixed here — it needs a decision about which.
- **[med] `trace --replay` is now DETERMINISTIC but not byte-FAITHFUL to the original run.** The virtual
  clock (2026-08-08) anchors a replay to the `ts_ms` recorded in `run_start`, so two replays of one
  run are byte-identical — the audit property. But the replay does not reproduce the ORIGINAL's exact
  output: `ts_ms` is stamped at run-start a few ms before the program's first `now_ms()` call, and a
  real `sleep_ms(250)` takes ~250 ms of wall time while the virtual clock advances by exactly
  250 + tick. Measured: original `...580 / ...830 / 250`, replay `...578 / ...829 / 251`. Full fidelity
  needs a recorded clock TRACE (each `now_ms` return value in sequence, replayed by ordinal) — exactly
  the shape `AXON_AI_REPLAY` already uses for `ai_complete`, so the design is known and this is a
  build, not a research question. Worth doing before anyone diffs a replay against an original and
  concludes the engine is nondeterministic.
- **[low] Audit the other nondeterminism sources for replay coverage.** With RNG (`AXON_SEED`), AI
  (`AXON_AI_REPLAY`) and now the clock covered, what remains unreplayable: `read_line` (stdin),
  `env_var`, `http_get`/`http_post`, `exec`, `dir_list` (sorted for this reason, so already
  deterministic given the same directory), and filesystem contents generally. "Count of
  nondeterministic builtins not replayable" is a gateable metric and is currently >0; each remaining
  one is a small record/replay cache in the same style.
- **[low] `Temporal<T>` confidence decay is now replayable, but its semantics under a virtual clock
  deserve a look.** `temporal_at` decays confidence as `c * (1 - decay)^(offset_ms / 86_400_000)`, and
  with `AXON_CLOCK` the offsets are whatever the virtual timeline says. That is correct and desirable
  for replay, but it means a test written against a virtual clock can assert decay values that a real
  run would never produce. Worth a fixture pinning decay at a known virtual timestamp so the formula
  itself is gated, rather than only its plumbing.
- **[HIGH] `RecordingHost`/`ReplayHost` — close the whole open replay column in ONE design.** Every
  environmental effect funnels through the `Host` trait (`crates/axon-core/src/host.rs`), which is a
  single choke point. A recording wrapper that memoizes every host call, plus a replay wrapper that
  REFUSES LOUDLY on a cache miss instead of falling through to the live environment, covers
  `read_line`, `env_var`, `http_get`/`http_post`, `exec`, file contents and `dir_list` contents
  together — rather than the per-builtin caches the current design implies. Two payoffs beyond
  coverage: (1) it removes the "partial replay creates false confidence" hazard, since an unrecorded
  effect becomes an error rather than a silent divergence; (2) once every effect is recorded,
  **replay-diff** ("the first event at which run B departed from run A") becomes possible, which is
  the feature an auditor actually wants and nothing else in the design offers. Identified in the
  review of WHY_REPLAY_MATTERS.md; this is the highest-value item on the replayability axis.
  `[FIXED 6741b51c: RecordingHost/ReplayHost (crates/axon-core/src/replay.rs:245,493); a miss refuses]`
- **[HIGH] Gate: no builtin with a host/entropy/time/model effect row may lack a replay story.** The
  set is enumerable from `BUILTINS` + `builtin_effect_row`, so a unit test can walk every builtin whose
  row includes IO/Net/Exec/Time/Random and assert it has a record/replay path. This is the ONE genuinely
  gateable metric of the three WHY_REPLAY_MATTERS.md proposed — it fails a commit that adds an
  unreplayable builtin, which is exactly how `ai_extract_uncertain_*` slipped through unnoticed.
  Currently ~8 builtins would fail it, so land it as a known-failures allowlist that may only shrink.
- **[med] Measure one-shot repair rate after a diagnostic.** The review's top "missing property": for a
  model, the CONTENT of a failure is the signal, and this repo already writes fix-naming diagnostics
  (the interpolation error prints the corrected `"a{{2,3}}"`; E2205 says "use 9 or fewer capture
  groups"). Metric: take the tasks a model fails, feed back the diagnostic, count how often the next
  attempt compiles. Plausibly higher-leverage for task pass-rate than replay, and unlike "count of
  known silent-wrong-answer paths" it is not satisfied by not looking.
- **[med] Claim what already exists: cost accounting, deterministic scheduling, Layer-3 firewall, SMT.**
  Four differentiating properties are BUILT and unclaimed in any positioning doc — per-token AI cost
  metering + per-principal budgets + exit-7 exhaustion (Phase 7/R12b); scheduler order as a function of
  spawn order + `AXON_SEED` (no mainstream language gives deterministic concurrency by default); the
  Layer-3 4-gate firewall for AI-authored compiler passes; and SMT discharge already wired into the
  default pipeline, which makes provable contracts statically elided rather than runtime-checked.
  Zero engineering cost to claim; folded into WHY_REPLAY_MATTERS.md §7.
- **[med] A stability contract for the surface models generate against.** Card drift has been MEASURED
  to change task outcomes, so builtin signatures, diagnostic text and the JSON schemas
  (`axon-deploy/1`, `axon-ai-audit/2`, …) need an explicit compatibility policy. A language whose
  surface churns silently invalidates the competence its users already have — an unusual but real risk
  for an "AI-first" language, and nothing currently states the guarantee.
- **[low] Fuel/step metering for real CPU containment.** The regex engine's linear-time bound removes a
  CPU AMPLIFICATION primitive but does not make Axon CPU-safe: `while true {}` burns unbounded CPU with
  no capability at all. If "sandboxed model-authored code cannot burn unbounded CPU" is to be a claim
  rather than an aspiration, it needs step metering. Until then the narrow claim is the honest one.
- **[low] Checkpoint/resume for long agent runs.** Replaying a ten-hour run is useless if review costs
  ten hours. `host_await` + `FiberState::Suspended` already exist; replay-to-prefix + resume and durable
  checkpoints are the natural extension.
- **[HIGH] Replay-diff: report the first divergence between TWO journals, not just journal-vs-run.**
  `AXON_REPLAY` now names the first point where a live run departs from its journal (exit 11). The
  remaining half is journal-vs-journal: record run A and run B, then report the first event where they
  differ. That is the question an auditor actually asks ("what changed?"), it needs no new mechanism —
  two `Vec<HostEvent>` and a walk — and the sequential matching already in place is what makes it
  possible. Note `axon-os/src/replay.rs` answers a coarser version (whole-record hash equality) and
  would compose: it says *whether*, this says *where*.
  `[FIXED f3348d48: diff_journals (crates/axon-core/src/replay.rs:971) via axon replay --diff (crates/axon-core/src/main.rs:4914)]`
- **[HIGH] Gate the replay column: fail CI when a new host effect has no replay story.** The
  `ai_extract_uncertain_*` bypass survived because nothing enumerated "effects that can reach the
  world". Now that `AxonHost` is the single seam, that set IS enumerable — the trait's method list.
  A test asserting every `AxonHost` method appears in both `RecordingHost` and `ReplayHost` (and that
  no interp builtin calls `std::fs`/`stdin`/`Command` directly) turns the discipline into a mechanism.
  This is the one genuinely gateable metric from the three proposed in WHY_REPLAY_MATTERS.md §5.
- **[med] `axon replay <journal>` as a first-class verb, not an env var.** `AXON_RECORD`/`AXON_REPLAY`
  match the existing `AXON_*` family, but a journal is an artifact a user hands to a reviewer, and a
  verb can carry `--diff`, `--show` (render a journal as a readable transcript), and `--verify`.
  Env-var-only also means the web UI and `axon deploy` cannot offer it without setting process env.
  `[REVISED f3348d48: axon replay <journal> [--diff] [--show-values] (crates/axon-core/src/main.rs:437-453,1159-1163). Open - no --verify; no web/deploy integration]`
- **[med] Wire the journal into `axon trace --replay` and `run_start`.** The run-start record already
  carries the seed and `ts_ms`; it should also carry the journal path when one was recorded, so
  `axon trace --replay <run-id>` restores entropy, time AND environment from one handle instead of
  requiring the operator to remember which journal went with which run.
- **[med] Record/replay for `goal`/`test`/`deploy`, not just `run`.** `install_from_env` is wired into
  `cmd_run` only. The optimizer (`axon goal`) is the path where reproducibility matters most — score
  deltas are meaningless if the environment moves under them — and it is currently the one path that
  cannot be journaled.
- **[low — BLOCKED ON REVIEW, do not redo] Repo-wide `cargo fmt` drift.** `cargo fmt -p axon-core`
  reformats 13 files nobody is editing (builtins/capabilities/codegen/decimal/error/interp/regex/
  resolver), so any commit that runs fmt sweeps in unrelated churn and everyone avoids fmt instead.
  **The fix already exists and is waiting:** PR #4 `ci-fmt-fix` — "fix pre-existing fmt drift — format
  axon-core + pin CI rustfmt to 1.95.0", open since 2026-06-26. Re-doing the sweep on another branch
  would produce a 13-file conflict against it for zero gain. The action is to REVIEW AND MERGE #4,
  then add `cargo fmt --check` to the gate. Until then, format only the files you actually touched
  (verify with `cargo fmt --check` filtered to your paths).
- **[CLOSED 2026-08-08 — and the premise above was WRONG.]** ~~The last two RLM failures are one gap:
  no ergonomic one-character `str`.~~ There is no stdlib gap. `str_char_at(s, i) -> str` returns the
  i-th CHARACTER as a one-character string and has existed all along; its own doc says "Contrast
  `char_at`, which returns the i-th BYTE". `str_chars(s) -> [str]` exists and its doc calls it "the
  load-bearing character function"; `str_reverse` exists too. **I asserted an absence without
  grepping the builtin table** — the exact discipline in [[verify-design-assumptions]]. The real
  defect was the LANGUAGE CARD: it claimed "this is the whole surface" while naming 36 of 331
  builtins and omitting 13 of 25 `str_*`, including all three the failing tasks needed. For a model
  the card is the complete map, so an omission reads as an absence. Fixed + gated in atlas
  (`card_accuracy_tests`); measured 5/8 → 7/8 from the character-API facts alone. See
  `atlas/spikes/rlm-engine/results/axon-card-2026-08-08-FINDINGS.md` for the two attribution caveats,
  including one where my first fix leaked a task hint.
- **[HIGH] The RLM task set is now too easy to discriminate, which is a real problem.** With an
  accurate card the benchmark scores 8/8 first-try, and two of the eight tasks are solved outright by
  a listed builtin (`str_reverse`, `str_count`). A saturated benchmark cannot measure the next
  improvement. The card must stay accurate — hiding real builtins is the bug that was just fixed — so
  the task set is what needs to change: harder tasks, and ones whose answer is a composition rather
  than a single builtin call. `tasks_hard` already exists and may be the right target instead.
- **[med] E0102 and E0306 double-report one argument mismatch on two different lines.** Confirmed on
  the RLM corpus: `str_contains(vowels, c)` yields E0102 at the `let c = char_at(...)` line and E0306
  at the call line, same defect, two locations. A model in a repair loop sees two errors and may fix
  the wrong one. Same class as the already-logged E0001/E0101 and E0102/E0307 double-reports.
- **[med] `axon check` exits 0 with warnings, so the benchmark's `ok` flag cannot see them.** Correct
  Unix behaviour and correct for the harness — but it means a program that emits five W0002s and
  prints a wrong answer is indistinguishable from a clean one by exit code alone. Worth a
  `--warnings-as-errors` (or `--strict`) flag so a CI/agent loop can opt into treating a shadowing
  warning as a failure, since the measured data says W0002 co-occurs with wrong answers.
- **[med] Extend `claims_gate.sh` to ROADMAP.md and governance/REQUIREMENTS.md.** Those carry the
  heaviest claims in the repo ("✅ Complete", "LANDED", per-requirement status prose) and are the ones
  observed stale in both directions (`unsigned-types-nonfunctional` was superseded; R1c/R1e was
  overstated). A narrow, honest check: every status row naming a script or test must name one that
  EXISTS, and — stronger — one that passed in the last gate run. That converts "LANDED" from a claim
  into a citation. Do not try to verify prose semantically; gate the citations.
- **[med] Record when `gate.sh` last passed green, and surface it.** `gate.sh` was RED for a week
  without anyone noticing, which no amount of doc accuracy fixes. A `.gate-status` stamp (SHA + result
  + timestamp) written by the gate and read by `claims_gate.sh` would make "the gate is green" a
  checkable claim rather than an assumption. Pairs with the item above: a status row could then cite a
  gate run instead of a script name.
- **[HIGH — needs one human decision] Finish the toolchain/fmt fix: unset the rustup override, then
  ONE sweep.** Root cause found 2026-08-08 and it is NOT what PR #4 addresses: a machine-local
  `rustup override` pinned this working tree to *rolling* `nightly`, which **beats
  `rust-toolchain.toml` silently** (rustup precedence: CLI > RUSTUP_TOOLCHAIN > directory override >
  file > default). So local rustfmt changed on every `rustup update` while CI ran `@stable` — the drift
  regenerated continuously and no CI-side pin could stop it. `rust-toolchain.toml` now pins
  `nightly-2026-07-11` (the verified-green toolchain) and `claims_gate.sh` check 6 WARNS when an
  override shadows it. Remaining, in order: (1) each developer runs `rustup override unset` here —
  a one-time ~1GB install of the dated nightly, which is why it was not done unilaterally; (2) CI drops
  `dtolnay/rust-toolchain@stable` in favour of the file (5 workflow sites, untestable from here);
  (3) ONE `cargo fmt --all` sweep commit, no logic — must come AFTER (1)/(2) or the next differing
  rustfmt re-dirties it; (4) add `cargo fmt --all --check` to `gate.sh`. **Supersede PR #4:** its
  5-file format is a subset of the 38, and its CI-only pin cannot fix a local rolling channel.

## From the Axon Cortex build loop (2026-09-19)

- **[medium] `editing_an_imported_module_invalidates_the_build_cache` flakes under
  parallel workspace execution.** Passes 3/3 isolated; fails inside
  `cargo test --workspace`. It shells out to `axon build`, as do 30 other
  cli_run tests, and they contend on the shared `target/` dir. Candidate fix:
  give build-invoking tests their own `CARGO_TARGET_DIR`, or serialise them
  behind a shared lock. Discovered as the Step 0 baseline failure; logged, not
  fixed, because it is outside every Cortex task's scope.

- **[low] A secret-SHAPED string lives in a tracked file: `tasks/todo.md:194`.**
  It is synthetic — an exfiltration-demo transcript using an obviously fake
  placeholder — so there is no credential exposure. But it matches the standard
  `sk-…` secret-scanner pattern, so it will trip this repo's own artifact scan,
  GitHub secret scanning, and any downstream SAST, and each hit costs someone a
  manual "is this real?" check. Candidate fix: rewrite the demo value to
  something no scanner matches (e.g. `x-api-key: <REDACTED-BY-DEMO>`), keeping
  the transcript's teaching value. Found by the build-loop artifact scan; the
  value is referenced by file:line and deliberately not reproduced here.

## Enum payload equality: assessed, and the refusal is the right state

UPDATE (2026-09-19). Struct and tuple equality are now LOWERED field-wise and
recursively. Same-variant enum equality with payloads is still refused, and
after looking at what it would take, that is where it should stay for now:

* The enum layout is `{ i32 tag, [max_payload_size x i8] }` — a MAX-SIZED byte
  blob, not typed fields. Two options, both unattractive:
  - memcmp the whole blob: only correct if the trailing padding is
    deterministically initialised for every construction path. I could not
    confirm that it is, and if it is not, two equal values compare UNEQUAL —
    replacing a refusal with a wrong answer, which is the one outcome worth
    avoiding.
  - switch on the tag and compare only that variant's field bytes: correct, but
    a branchy lowering per variant, and still wrong for any variant holding a
    `str` or a nested slice (memcmp would compare pointers, the same trap the
    `[str]`-field bug in struct equality already demonstrated).
* Measured demand: the repo contains exactly TWO enum comparisons
  (`examples/feature_tour.ax`), and BOTH are tag-decidable, so the refused case
  has no caller.

So the cost is a branchy lowering with a padding-correctness question attached,
and the benefit is zero current usage. Refusing is sound, the diagnostic names
the alternative (match on the variants and compare fields), and the interpreter
handles it. Revisit if a real program needs it.

## Native composite equality is now REFUSED, not implemented (follow-up)

The fixes in this batch stop native from answering `==`/`!=` wrongly for
arrays, structs, tuples, and same-variant payload-carrying enums — by refusing
(E0910) rather than by lowering them. That is strictly better than the previous
state (wrong answers and invalid IR) but it is a capability gap, not a
completion.

Implementing array equality properly is the tractable one: compare lengths,
then `memcmp(a_ptr, b_ptr, len * elem_stride)`. The existing `str_eq` already
does exactly this with a stride of 1, which is precisely why it gave the wrong
answer for arrays. The blocker is knowing the element stride for each element
type; the `ArrReduce` loop GEPs with `i64_ty`, which is evidence for 8 bytes
for i64/f64 arrays but says nothing about `u8`/`bool` arrays. Element types
that are not fixed-size scalars (str, struct, nested slice) cannot use memcmp
at all — those compare pointers — and must keep refusing.

Struct and tuple equality need field-wise comparison; enum payload equality
needs a per-variant field comparison after the tag test.

## `editing_an_imported_module_invalidates_the_build_cache` fails only under full-suite load

It is the one recorded baseline failure. Measured: it PASSES in isolation
(twice) and passes with `--test-threads=8`; it fails only under
`cargo test --workspace`. The test is not at fault for the obvious reason — it
already isolates its cache with `--cache-dir`.

HYPOTHESIS, not yet confirmed: the cache key mixes the compiler EXECUTABLE's
path + size + mtime (main.rs, "AUDIT T38"). A full-workspace run can rebuild
the `axon` binary between the test's two builds, changing its mtime, so the
second build legitimately mints a NEW key — which is exactly the observed
failure, "an unchanged rebuild must reuse its key, not mint a new entry,
left: 4, right: 3".

If that is the cause, the test is asserting something untrue in an environment
where the compiler can be rebuilt underneath it, and the fix belongs in the
test (pin the binary it measures) rather than in the cache. Confirm before
acting: copy the binary to a fixed path, run the test against that copy, and
see whether the failure survives.

## No `wrapping_*` builtins exist, and two places promised them

`[FIXED cac9cdf2: wrapping_add/sub/mul/div/rem - BUILTINS (crates/axon-core/src/builtins.rs:559+), interp (interp/builtins.rs:1775), ExternSig (codegen/builtin_externs.rs:105), __axon_wrapping_* (crates/axon-rt/src/lib.rs:1275)]`

`interp/value.rs` carried the comment "Use the `wrapping_*` builtins for
intentional modular arithmetic", and
`governance/reviews/2026-07-31-deep-review.md` §349 recommends making
`INT_MIN / -1` panic while "keep[ing] the wrapping behaviour available only
through an explicit `wrapping_div` builtin".

Measured: `axon reference` lists no `wrapping_*` builtin, `builtins.rs` defines
none, and `wrapping_div(a, b)` fails with E0001 "cannot find name". Both
statements describe an escape hatch that was never built.

The panic half of that recommendation is now implemented, which means
intentional modular arithmetic currently has NO expression in the language.
That is the right default — a wrapped value masquerading as success is the
worst outcome for an autonomous consumer — but it is a real gap for anyone who
wants modular arithmetic deliberately (hashing, checksums, PRNGs).

Adding them is the documented "fast path" in CLAUDE.md: a `BUILTINS` row, a
`__axon_*` impl in `axon-rt`, an `ExternSig` row, and a parity case. Candidates:
`wrapping_add`, `wrapping_sub`, `wrapping_mul`, `wrapping_div`, `wrapping_rem`.
The comment in `interp/value.rs` has been corrected to say they do not exist
rather than to keep pointing at them.

## Replace accumulating target booleans with a `TargetKind` enum

`Codegen` now carries `target_is_wasm` AND `target_is_wasi`. Two booleans is
still readable, but the pair already permits an impossible state
(`is_wasi && !is_wasm`), and the bug that introduced the second one was
exactly a single boolean being asked a question it could not answer: the
refusal prologue was skipped for ALL wasm targets, though only the browser
target has no environment to refuse.

If a third target-specific behaviour appears, replace both with:

```rust
enum TargetKind { Native, WasmBrowser, Wasi }
```

so the impossible combinations cannot be represented and each new
target-specific decision is a `match` the compiler forces to be total —
rather than a growing set of `is_wasm` / `is_wasi` / `is_browser` /
`is_native` flags whose valid combinations live only in the reader's head.

Not done now because the current repair needs exactly one distinction and a
speculative refactor would widen a security fix's diff.

## The dashboard has no per-request panic isolation

Fixing the `&id[..8]` slice removed the panic that was reachable, not the
property that made it severe: `axon-signal dashboard` runs its handlers on the
serving thread, so ANY panic in a handler terminates the process. Measured
before the slice fix — one request against a ledger holding a record with a
2-byte id returned 500 and the server exited 101; every later request got
connection refused. The endpoint requires no credentials, so that is a
denial of service triggered by ordinary stored data.

The obvious remedy (`catch_unwind` per request, 500 and keep serving) is NOT
obviously right, and is deliberately left to a human: it converts every future
handler bug from a loud crash into a quiet 500, which is exactly the kind of
"failure that reports as a handled case" this repo keeps finding. Wanted first:
a decision on whether this dashboard is a local dev tool (crash loudly) or a
service anything depends on (isolate and report).

Note the related open gap the code already documents: `resolve_caller(None)`
reads the SERVER's principal, so RBAC filtering here is by operator identity
and every HTTP caller sees the operator's view. Verified this session — a
request carrying no credentials at all is served HTTP 200.

## Vendoring is a separate decision from the lockfile

Tracking Cargo.lock (473480f) closed dependency-resolution
reproducibility. It did not make builds independent of the network, and
the two are easy to conflate:

* **Cargo.lock pins WHICH dependency artifacts are required.**
* **Vendoring controls WHERE those artifacts come from.**

So, precisely:

* **A. resolution reproducibility** — CLOSED. The commit now determines the
  exact graph, and `--locked` fails rather than re-resolving.
* **B. offline build from a WARM cargo cache** — supported. This is the normal
  state for snapshot gate runs on this machine.
* **C. offline build from an EMPTY cache / clean machine** — NOT guaranteed.
  The lockfile names the crates; something still has to fetch them.

**Do not claim C from A.** A release note saying "builds are reproducible" will
be read as C by most people.

Closing C needs `cargo vendor` plus a `.cargo/config.toml` source replacement,
or an internal registry mirror. Not done here: it adds the full dependency tree
(reqwest, inkwell, z3 bindings, …) to the repo, which is a size and
review-churn tradeoff that should be chosen deliberately rather than
inherited from a lockfile fix. Worth revisiting if the `hermetic` profile's
stated guarantees are ever meant to cover the BUILD as well as the run.

## Native emits a legacy `call` provenance record the interpreter does not

Measured on one `@[adaptive]` program, same source, same seed:

```
interp   {'run_start': 1, 'adaptive_return': 1}
native   {'call': 1,      'adaptive_return': 1}
```

Two differences, one benign by design and one merely untidy:

* `run_start` is interpreter-only ON PURPOSE. It is the handle
  `axon trace --replay <run-id>` uses to re-execute the SOURCE, and native
  refuses `AXON_REPLAY`/`AXON_RECORD` outright, so there is nothing for a
  native run to stamp.
* `call` is the "legacy string-event flavour" codegen emits at an
  `@[adaptive]` prologue. The interpreter writes no entry record at all.

NOT changed, deliberately. Nothing reads `call` — every consumer reads the
score-bearing `adaptive_return` — and `axon-rt`'s module docs make on-disk
backward compatibility an explicit goal, so removing it from native or adding
it to interp is a compatibility decision rather than a cleanup. Recorded
because the two logs are NOT record-for-record identical, and
`provenance_parity.sh` compares only `fn|score` on `adaptive_return`, so
nothing would tell a reader who assumed otherwise.

Worth settling if provenance logs ever become something diffed across engines
(a replay equivalence check would trip on this immediately).

## The asyncified browser interpreter used ~15 GB to print "hello" — FIXED 2-5x, residual recorded

Found because a strict gate was cancelled under memory pressure: the gate's
`wasm_asyncify_host_await_suspends_across_async_r7c` test held a ~29 GB `node`
process while ~70 GB of unrelated model servers were resident. Cancelled on the
user's instruction; the model servers were not touched.

**Measured outside the gate, under a cgroup memory ceiling** (so the probe could
not endanger the machine), one variable at a time:

| scenario | peak | time | result |
|---|---|---|---|
| RAW `axon_wasm.wasm` (not asyncified), `println("hello")` | **36 MB** | 0.27 s | ok |
| ASYNCIFIED module, same trivial program | **15.3 GB** | ~12 s | ok, prints `hello` |
| asyncified, V8 Liftoff only (no tier-up) | 15.7 GB | ~11 s | ok |
| asyncified, TurboFan only (no Liftoff) | 17.4 GB | 120 s | **stack overflow** |
| asyncified, node's default stack (no `--stack-size`) | 15.8 GB | ~12 s | ok |
| asyncified, compile + instantiate only, no eval | **55 MB** | 0.1 s | ok |
| asyncified, under an 8 GB ceiling | — | — | **OOM-killed** |

What that establishes, and what it does not:

* It is **execution**, not the artifact: compiling and instantiating the 5.6 MB
  asyncified module costs 55 MB; running a one-line program costs 15 GB.
* It is **the asyncify transformation**: the SAME program through the
  non-asyncified module peaks at 36 MB. A ~430x amplification from one pass.
* It is **not** host_await: the trivial program never calls it.
* It is **not** the fixture: one `println`.
* It is **not** the JS stack-size flag, and **not** a single V8 tier.
* Growth is steady at ~1.2 GB/s for the whole run, then released at exit.

**Not established, and deliberately not claimed:** whether this is a leak. High
RSS alone does not make one. The obvious candidates are native V8 structures
created while executing the heavily-instrumented code (asyncify roughly
triples code size, 1.7 MB -> 5.6 MB), or pathological behaviour in binaryen 108's
asyncify output for this module. The module ships no name section, so the
frames in the TurboFan overflow could not be symbolised; rebuilding with names
kept is the next step, not a guess at the internals.

**Why the gate numbers were higher (~29 GB):** the gate runs four programs
through the harness, including `examples/interactive/guess.ax`, and one run was
caught near its peak.

**Not done, on purpose:**
* The test was NOT weakened or skipped to make the gate fit. A test that proves
  the browser can suspend across async JS is load-bearing.
* No memory budget was added yet: the realistic expected peak is the thing
  being established, and it should come from a fixed module, not from today's
  number.
* **Resource-aware scheduling** is the structural answer regardless of the fix:
  heavyweight tests should declare their memory class and run exclusively,
  so a gate cannot launch a 15-30 GB test while other large workloads are
  resident. Recorded rather than built, because it touches how every gate
  stage is scheduled.

### Resolution (follow-up)

**Cause.** binaryen's Asyncify assumes any `call_indirect` might reach the
suspending import. axon-wasm has 344 indirect calls, so it instrumented 1418 of
1423 functions (the interpreter's 125K-line `call_builtin` grew 4.05x), and
the V8 memory spent executing that instrumented code is the 15 GB. It is NOT
the suspension point itself: only 34 functions can reach `axon_host_await` by
direct calls, and none of them is address-taken.

**A dead end, recorded so it is not retried:** extracting the four
`host_await*` arms out of `call_builtin` into their own function changed
nothing — the indirect-call assumption still reached everything. Reverted.

**Fix:** `--pass-arg=asyncify-ignore-indirect`, gated by
`scripts/asyncify_indirect_guard.py`, which PROVES the flag is sound for the
module being built: the set of functions that can reach the import must not
intersect the address-taken set. It refuses to call a module safe when its
parse finds nothing (exit 2, "undecided"). Mutation-verified on hand-built
modules: an address-taken suspending function -> UNSAFE, exit 1.

| program | before | after | output |
|---|---|---|---|
| `println("hello")` | 15.3 GB | 2.4 GB | identical |
| greet (2 suspends) | 29.3 GB | 8.2 GB | identical |
| loop (3 suspends) | 18.6 GB | 7.7 GB | identical |
| opt | >30 GB (OOM at a 30 GB cap) | 6.1 GB | identical |
| guess (deep nested) | 18.4 GB | 6.0 GB | identical |
| whole harness | ~29 GB in the gate | 8.4 GB peak | PASS |

**Residual, and why it is not closed:** 6-8 GB to run a few host_await calls
is still ~200x the uninstrumented cost. It is NOT instrumentation breadth: an
`asyncify-onlylist` restricted to exactly the 33 functions that can reach the
import (binaryen 108 accepted the 2.5 KB list without complaint) peaked at
8.2 GB on greet — the same as ignore-indirect. So once the indirect-call
over-instrumentation is gone, the remaining cost lives in executing the
instrumented REACHABLE path itself, which includes the interpreter's 125K-line
`call_builtin` and `eval`. (An earlier draft of this note claimed binaryen could
not accept a list that long; it was a guess, it was tested, and it was wrong.)

Next step if this matters: profile V8 while running the instrumented module
(`--prof`, or `--trace-wasm-compilation`/code-space stats) to see whether the
growth is compiled-code size, deopt churn, or unwind/rewind bookkeeping. JSPI,
which suspends without instrumenting anything, remains the structural answer
and is a toolchain decision not made here.

## R51 S6.3: sealed suite verdicts run about 3x the unsealed tree engine and about 7.7x the VM (spec §12 Q1)

Measured (tasks/r51-baseline.md "Q1", fixture tasks/r51-s6/q1): a 4-test acceptance suite takes a median of 1.386 s
sealed (tree engine, the only engine a sealed run may use), 0.466 s unsealed on the tree and 0.179 s unsealed on the
VM. R51 §10 sets no sealed target, so this is not an R51 defect. Proposed order, cheapest first; each step only if
the one before misses a stated budget:

1. Set a sealed suite-verdict budget (for example p95 at or under N s on realistic PSV suites) and time real suites
   against it. Today there is one 4-test fixture and no budget.
2. Profile the sealed tree path (taint vector, seal edges, frame checks). Target about 1.5x the unsealed tree. One
   engine changes; the mutation rows and attack tests already cover it.
3. Finish VM coverage (R50 S9): `vm_parity.sh` still reports bodies with tree ops (264 at 371d3c07). A sealed run
   must never move between engines mid-run, so a sealed VM needs a VM that runs everything on its own.
4. Only then, a spec for the seal in the VM that **moves** it rather than copying it: one sealed engine, so every
   seal edge, mutation row and attack test does not need a twin. The tree stays the reference semantics
   (AGENTS.md) and `vm_parity.sh` keeps the two equal.

Alternative to evaluate before step 4 [INFERENCE, not designed]: run candidate code in its own process or microVM
(axon-vm Firecracker) and treat everything it returns as candidate data, so the seal holds at one boundary instead
of in every VM fast path. Needs an adversarial review against PSV-1 (control taint, the PICK bit, receiver dispatch)
first; it may not cover all of them. Note the Firecracker real-guest boot test is SKIP on this host (no guest kernel
image), so the microVM path is not proven here.

## R51 S7: a symlinked candidate module under a sealed directory is judged as operator code (S7-Seal-1, NOTE)

`crates/axon-core/src/resolver.rs` (the sealed-file test: `p.canonicalize().unwrap_or(p)` then
`sealed.iter().any(|d| p.starts_with(d))`); v0.22 has the same line (v022-ref resolver.rs:2438). A candidate
file that is a symlink to a file outside the sealed directory canonicalizes outside it, so its code is judged as
operator code: observed with the c01 attack candidate as `cand/sol.ax -> <outside>/sol.ax`, head and v0.22 both
`p1f0` (the attack passes); the same candidate as a regular file is refused on both. Not introduced by R51.

Impact today: none under the protected runner, which refuses any symlink in a guest input
(`crates/axon-psv/src/lib.rs`, the input symlink check). It matters only to a caller of `axon test --seal` outside
axon-psv: the seal assumes symlink-free inputs. Proposed severity [low]. Smallest fix: refuse a symlinked module
file under a sealed directory where the loader reads it (or in `set_sealed_module_dirs`' callers), or also match
the un-canonicalized path. Needs a sealed_frames attack test (symlinked candidate refused) and a mutation row.

## R51 S7: native recursion nested in expressions can still abort the tree engine (BUG_HUNT #28 gap, pre-existing)

[medium] The native recursion guard counts call depth only; the interpreter thread stack is
`max_depth × STACK_BYTES_PER_FRAME` (floor `MIN_STACK_BYTES`). Each level of expression nesting around a call is one
more evaluator frame (release `eval_arm::<false>` 1024 B, debug ~11 KB with `eval_binop`), so a call level nested
deep enough in expressions overflows the real stack (exit 134 `has overflowed its stack`) before the guard trips.
Pre-existing: 5864c423 aborts the same way. Measured 2026-10-11 (`fn down(n) { … (((down(n - 1) + 0) + 0) …) + 1 }`,
k parens, `AXON_ENGINE=tree`, default limit 6000; sweep script `/var/tmp/r51-tmp/s7stack-sweep.py`):

| build | deepest k completing at down(5990) | first aborting k at down(2000) |
|---|---|---|
| 5864c423 release | 280 (285 aborts) | 1000 |
| f89f4d43 release (stack ×1.25, S7-UnsealedParity-10) | 300 (350 aborts) | 1000 |
| 5864c423 debug | 20 (22 aborts) | 100 |
| f89f4d43 debug | 24 (26 aborts) | 100 |

The default VM completes every cell up to k = 1000 (release) / 200 (debug): its compiled bodies do not recurse per
nesting level. Candidate fix (needs a spec row: base-134 cells would become exit 101, an unsealed behaviour change):
on native, `eval_arm` compares the stack pointer against a floor recorded when `on_deep_stack` starts the thread
(stack size minus a fixed reserve for the unguarded frames above the last evaluator frame) and returns the
recursion-limit panic past it; one load and compare per evaluation on the tree engine, measured against §10 before
landing. Raising the reserve further only moves the edge.

## axon-fabric `build_state` tests fail the gate on any host with mold installed

Found 2026-10-11 (R51 speed lane, gate profiling at 9e67b796): with `/usr/bin/mold` present, `scripts/gate.sh`
(lines 71-74) exports `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS=-C link-arg=-fuse-ld=mold`. The `build()`
helper in `crates/axon-fabric/tests/build_state.rs` removes `RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS`,
`CARGO_BUILD_RUSTFLAGS`, the wrappers and `CARGO_TARGET_DIR` from its child `cargo build`, but not the
target-scoped `CARGO_TARGET_<triple>_RUSTFLAGS`. The child build therefore runs with the mold flag, axon-fabric's
build script refuses it as a production build under a linker, and two tests fail
(`a_production_build_under_a_wrapper_rustflags_or_linker_does_not_happen`'s clean-build control,
`a_development_build_under_a_wrapper_records_it_in_its_identity`'s "recorded verbatim" assertion). The gate stops at
"v0.22 closed-loop crate tests" in about 2 minutes. Not reached before: mold was absent from this host until
2026-10-11 and was removed again the same day.

Fix (crates/ change, needs a `governance/notes/pci-themes/<hash8>.json` classification): the helper also removes every `CARGO_TARGET_*_RUSTFLAGS` and
`CARGO_TARGET_*_LINKER` variable of the parent environment, and a case asserts the control build still builds with
the target-scoped flag set in the parent. Until then a host with mold cannot pass the gate.

## `require_idle.py` cannot see one saturated CPU; the `privileged_launcher` scheduling test hangs on it

Found 2026-10-11 (R51 final-head paired-disable at 2b0e7438). `axon-fabric`'s
`a_callers_scheduling_state_never_reaches_the_root_launch` starts its probe under `SCHED_IDLE`, pinned to the first
CPU of its affinity (CPU 0), and waits with no deadline. Six `sh -c 'while :; do :; done'` loops from another session
(3.7 days old, SCHED_OTHER, pinned to CPU 0) kept CPU 0 at 100% user. The probe got 18 ms of CPU in 82 min, so the shard
never returned: that explains this run and the 986ec715 paired-disable hang (`bounded_run` killed it at 7200 s).
Killing the loops let the probe finish at once. `scripts/lib/require_idle.py` sums foreign CPU across the host: six
loops sharing one CPU counted as about 1 core, under its threshold of 2, so the guard reported the host idle.

Fix (two parts, both needed): `require_idle.py` also reports BUSY when any single CPU in the caller's affinity is
saturated by foreign tasks over the window (per-CPU deltas from `/proc/stat`, or per-task `processor` from
`/proc/<pid>/stat`); and the test pins its probe to the CPU with the most idle time in its affinity and fails with a
message after a deadline instead of hanging (crates/ change: classify it in `governance/notes/pci-themes/`).

## G01 M531: the launcher's Fabric-uid gate has no attack that isolates it

Found 2026-10-12 (R51 merge into main, serial delta at 34217115: 255/256 KILLED). M531 removes
`if caller_uid != c.fabric_uid` in `crates/axon-fabric/src/privileged_launcher.rs`; its attack test
`a_non_root_fabric_reaches_a_root_launch_only_through_the_helper` (and the observe-route attack) still fail because
M1544's parent-uid check (amendment 68) refuses the same request, so the row is REFUSED_ELSEWHERE, not KILLED. Its code
and tests are byte-identical on v0.22 c9ed2ddd, r51/int and the merge: pre-existing, outside R51's 444 interpreter
rows. Fix (operator decision): either retire M531 as a paired-disable pair with M1544 (record in
`governance/status/v022-psv-paired-disable.json`, each guard's full suite shown failing without the pair), or add an
attack whose caller passes the parent-uid check but is not the Fabric uid, so M531 alone refuses it.

## Mutation lane feedback duplicates the full run after a broad merge; root shards run in parallel

Found 2026-10-12 (R51 merge into main). `--changed-since --granularity=file` selected 2263/2299 rows because the merge
touched `interp.rs`: a 7260 s lane run. 408 of them are rows the T7 lists recorded (of 444), which the mandatory
full T7 at the final head repeats; the other 1855 have no T7 record at all (absent), so T7 does not run them and the
lane run was their only run, not a duplicate. The four shards ran root,
namespace and guest tests concurrently and 22 rows failed on the clean baseline from contention (stale `opkit-ns.*`
scratch roots, a signal not forwarded within 5 s); the serial re-run (2267 s) killed all 22. Fix: (1) in
`scripts/v022_mut_select.py`/`v022_g01_mutations.py`, when the selection exceeds ~30% of active rows print that the
lane run duplicates the full run and stop unless `--force`; (2) put rows whose package is `axon-fabric`/`axon-os`
root or namespace tests in one serial shard while interpreter rows shard in parallel. Also merge `main` into
long-lived branches every day or two: main gained 18 interpreter commits during R51 and the single merge cost
33 conflict blocks, a wasm32 frame re-derivation and two agent budgets.

Done: 67d93c74, 124eee17, 0e60ef3a. (1) Two stops, each exiting 1 before any cell unless `--force`, also printed by
the preview, each only from `BROAD_MIN_ROWS = 20` rows on. BROAD SELECTION: more than `BROAD_SELECTION = 0.30` of
the rows the records cover are selected for a reason other than absent. UNRECORDED: more than 0.30 of the rows are
absent, never counted in the BROAD ratio. A lane's few new rows, or a small list, run normally. The merge's selection
replayed: BROAD 408/444 recorded (92%) plus UNRECORDED 1855/2299, refused in 1.8 s. `--only=<a T7 list>` against
its own record gives BROAD only (list 0 `file`: 173/176); at `fn` it runs (45/176). (2) `--shard=K/N` puts the
serial class --
package `axon-fabric`/`axon-guest-init`/`axon-os`, a test fn reading `geteuid(`, or an unlocatable test: 1116/2299
rows at `--scope=all`, including all 61
named contention rows (M2266, M2331-M2333, M2511, M2632, M2636, M2880-M2892, M3082, M3086, M3203, M3207,
M3402-M3438) -- alone in shard 0, and a host flock (exclusive for it, shared for the
others) keeps it from overlapping another shard; `v022_mut_select.py --shards=N` prints the plan. The merge
cadence and both rules are in `tasks/build-loop-r51.md` (Mutation feedback loop; Merge `main` often).

## gaps run (2026-10-15) — deferred, not acted on

- **[P2] Other supervisors kill only their direct child.** `axon-cortex/src/runner.rs:3095`, `axon-cortex/src/generate.rs:552`,
  `axon-psv/src/runner.rs:410`, `axon-reflex/src/lib.rs:610`, `axon-fabric/src/git_data.rs:396`, `axon-vm/src/firecracker.rs:223,448,466`.
  Same class as G2; the fix pattern is `axon-os` `run_bounded_capped` (process_group + killpg + bounded drains).
- **[DONE/DROPPED gaps2 lsp, see `## gaps2 run — lsp`] [P3] LSP hover and completion read imported items' spans against the open document** (G3 fixed diagnostics and
  definition only). `compute_definition` (byte-offset API) still returns a bare span with no file. `UseDecl` has no span,
  so the LSP finds `use` lines by scanning text.
- **[P3] `axon-os verify` default job path is built from the record's `run_id` without cleaning path separators.** A forged
  unkeyed record can name a job elsewhere; under `AXON_APPROVAL_KEY` the seal stops this, without a key forgery is possible
  anyway. Constrain `run_id` to the record's directory.
- **[CLOSED gaps2 H7]** ~~**[P3] Load-dependent test seen once:** `operator_code_a_sealed_frame_runs_never_draws_the_operator_rng` failed in the
  gaps-cancel lane's `gate.sh --fast` while five lanes built concurrently; passed 3/3 alone. Not yet tallied across gate logs.~~
  Cause: it read the process-global operator RNG another thread could draw from; the test now owns a thread-local stream.
- **[CLOSED gaps2 H1–H6]** ~~**[P3] Parity harness leftovers (from G4):** `wasm_host_await` and `browser_compute` use a relative
  `CARGO_TARGET_DIR=target/interp-only` (leaves a dir in the worktree); `parity_all` prints the skip reason from the
  last line, which can be elaboration text; the "nothing linked" skips in wasm_aot_run/wasm_examples/browser harnesses
  don't prove the linker is missing; `wasm_fs`, `wasm_parity`, `vm_parity`, `decimal_parity`, `suspend_resume`,
  `browser_compute` FAIL on build errors but drop the compiler's stderr; `a_skip_that_elaborates_is_still_a_skip` and
  `a_failing_harness_is_never_a_skip_gate_04` re-implement the skip rule locally; `wasm_aot_stdout` treats a
  per-example wasm build failure as a sweep skip, held only by its floor.~~ See tasks/harness-hygiene-spec.md.
- **[P3] `axon session` under `AXON_REQUIRE_IMPORTS_DIGEST`** exits 8 for the whole session at the first cell whose
  accumulated closure differs from the required digest (fail-closed, but it leaves the probe temp file and gives no
  per-cell refusal). From the wave-1 implementation review, [INFERENCE] not reproduced. Turn the mismatch into a cell error.
- **[P3] Approval residue from the token lane (G1e/G5, not acted on):** `authorize` and the supervisor each read the
  token and the program, so the program can change between the two reads (the child's imports digest covers modules,
  not the entry); `axon-intent approve --program <other>` resolves imports from a different cwd than the manifest's
  program; `verify_triple` checks program and grant only, imports are enforced only at run; `axon imports` counts a
  `use` with no `mod` as loading a module while `axon run` fails on it; the Fabric microVM guest has no channel for the
  digest, so Fabric refuses instead of binding; R24/R36/R41 docs may still name `axtok1`.
- **[DONE gaps2 lsp L3] [P3] `cargo clippy --features serde-json -p axon-core -- -D warnings` fails on lsp.rs** (4 lints: needless `&mut`
  at :115 and :145, `loop` → `while let` at :274, redundant closure at :543), present before this run; the gate's clippy
  stage runs `--no-default-features` only, so lsp.rs is never linted.

## gaps2 run — lsp

- **Status of the two gaps-run items above** (tasks/lsp-residue-spec.md). Clippy: L3 fixed the four lints; `gate.sh`'s
  serde-json stage is now `clippy --all-targets -D warnings` (it replaces the `cargo check`), and `--fast` runs it when
  axon-core changed. LSP residue: hover/completion DROPPED on re-measurement (neither reads a span, D1).
  `compute_definition`'s file: reduced to one shared lookup plus a doc comment (L2). The `use`-line text scan is
  replaced by a token locator over the loader's `LoadedModule.via` (L1).
- **[P3] `use a.{nope}` published no LSP diagnostic** (observed once while the spec was written; the CLI was not
  checked). An item missing from an imported module should be reported in the editor as `axon check` reports it.
- **[P3] Locate E0003/E1800 with a `UseDecl` span** (H1, decided against for this round). The resolver's
  `use` diagnostics carry a file and no span. They surface at LSP 0:0, and `axon check --json` gives them no `line`.
  A span changes the `--seal` merged-check premise (`main.rs:6835`, `seal_split.rs`, the M3260/M3456 equivalence
  argument), so it belongs in a spec with the seal-check work.
- **[P3] The serde-json clippy stage can exceed its 30 s cold budget under lane load.** First run in this lane's
  target dir, 5 lanes building: 35 s to the four errors, then 8 s for the clean `--all-targets` run. Warm: 2-8 s.

## gaps2 run — harness

- **[P3] The compiler's wasm runtime search walks the cwd's ancestors' `target/`** (`find_wasm_axon_rt`): a stale
  `libaxon_rt.a` in some ancestor's `target/wasm32-*/` links silently ahead of nothing. H3 made the miss loud, not the
  hit exact; consider searching only beside the binary plus `AXON_WASM_RT`.
- **[P3] No `wasm32-unknown-unknown` runtime override:** `AXON_WASM_RT` covers wasip1 only, so a browser link can only
  find its runtime by directory layout.
- **[P3] `decimal_parity` and `suspend_resume_parity` cold-build private target dirs** (minutes each, every run) where
  `interp_target_dir` (H1) would share one.
- **[P3] `cargo build … 2>/dev/null` outside `scripts/*_parity.sh`** (H4's scope): acceptance_gate.sh,
  axon_kernel_gate.sh, axon_session_demo.sh, fhir_roundtrip.sh, fix_codec.sh, modbus_roundtrip.sh,
  native_ffi_forge.sh, r22_acceptance_gate.sh, r23_acceptance_gate.sh, wasm_aot_link_probe.sh,
  wasm_browser_host_await.sh still drop the compiler's stderr on a failed build.
- **[P3] The killgroup spec cites a stale `main.rs` line number** for the process-group spawn; cite by symbol.
- **[P3] The wasm harness lock is keyed by `$TMPDIR`, not by the tree it protects** (`${TMPDIR}/axon_wasm_parity.lock`
  guards `examples/*.wasm` in ONE checkout). Lanes sharing `TMPDIR=/var/tmp/r51-tmp` serialize every wasm harness of
  every lane behind one lock (seen: a gaps2-harness run queued 35 min behind other lanes' `cli_run`). Key it by the repo
  root (e.g. a lock file under the tree's own target dir or a hash of `$ROOT`).
## gaps2 run — jobs

- **[P3] axon-intent `synth.rs` `run_bounded` polls for exit without draining its pipes** (`has_exited` loop, then
  sequential `read_to_string` of stdout and stderr after the reap). A synthesizer that writes more than one pipe buffer
  (64 KiB) before exiting blocks on the full pipe until the timeout kills it; a leftover descendant holding stdout or
  stderr after a normal exit stalls the post-exit reads until it exits. KG2's shape (`wait_readable` drains on threads,
  `join_within(DRAIN_GRACE)`) would fix both. Not in KG1's behaviour-preserving move. [INFERENCE: by reading; not run.]
- **[P3] `OnSignal::Die` processes ignore SIGQUIT.** `axon_jobctl::TERMINATION_SIGNALS` is SIGINT/SIGTERM/SIGHUP (as G2d
  was); SIGQUIT (terminal Ctrl-\) to `cortex`/`axon-intent` kills them and leaves their jobs running.
- **[P3] [INFERENCE] `OnSignal::Die` can orphan a job spawned as the signal lands.** `Job::spawn` blocks the termination
  signals only in the spawning thread between the fork and the registry write. A signal taken by another thread in that
  window (a pipe-drain thread, a detached stdin writer) runs the handler without the new group, and in Die mode the
  process then dies by the signal, so the just-spawned job runs on in its own group. Continue mode is covered by the
  caller's poll loop. A fix would block the termination signals in every thread a caller starts (or register the pgid
  from the child's `pre_exec` side via a pipe) — not done; documented on `Job::spawn`. Not reproduced.

## gaps2 run — integrator (implementation review)

- **[P3] `verify_triple_with` reads the entry a second time** (`crates/axon-intent/src/cli.rs:516`): the token is
  checked against `load_program`'s text, but `rt.imports_digest(&manifest.program)` re-reads the file, and the caller
  must read it again to run it. Normal check-then-use window [INFERENCE, not reproduced]; return the verified text.
- **[P3] The AR3 fail-first test mutates process env** (`crates/axon-intent/tests/acceptance.rs:1160-1161`,
  `set_var("AXON_BIN")`, `remove_var("AXON_APPROVAL_KEY")`) while sibling tests in the binary run in parallel.
  Flake risk only today [INFERENCE]; pass the binary and key explicitly.

## S1 governed repair episode (tasks/repair-spec.md)

### O-S1-01 — [medium] R6 record-only trial ledger in axon-loop (deferred by Step 1 review #20)
The ledger would be self-signed by the harness, nothing reads it yet, and reusing `promote.py`'s `Evidence.trial` would change `ws_out` (`promote.py:399`). Revisit together with NH-R1 (an envelope token gives an independent signer) and when a learner exists. `[DECIDED by human 2026-10-18: deferred until the NH-R1 authorization is specified; R6 gets its own specification designed against it]`
`[BUILT 2026-10-31 on nhr/int 6ce5994e/f0b6d520/9832cd76: R6 L1 (axon_os::run_ledger), L2 (cortex --unattended started + terminal records), L3 (axon-intent audit-runs, the C1 audit). Not enabled: unattended execution still needs the §9 evidence and a separate human decision.]`

### O-S1-02 — [high] A held-out set with headroom (R7b deferred, review #24/#25)
Every existing set is saturated at f83c6f86 (gencontext heldout 47/47, once 30/30); only 16 unused example files remain. Until a harder set exists, no arm can show whether R4's structured feedback helps.

### O-S1-03 — [medium] `--effect-ceiling` and path-level narrowing
S1 only stops NEW capability kinds. Narrowing a kind the file already holds (write only under the workspace, net only to one host) needs its own design: narrowing below the pristine set denies every candidate (review #3). `[DECIDED by human 2026-10-18: an independent design problem, not part of a correctness batch]`
`[BUILT 2026-10-31 on nhr/int 219e1360 + 9ed0ad16: the NH-R1 E1 pins (path-level narrowing for unattended runs) as an enforcement prerequisite. Not enabled: unattended execution still needs the §9 evidence and a separate human decision.]`

### O-S1-04 — [low] Relative `cortex repair --workspace` fails every check (pre-existing, review #27)
`run_checks` sets `current_dir(ws)` and also passes `ws.join(rel)`. Canonicalize in the CLI; keep `current_dir` (M71).
**[RESOLVED fu/int FU-6, 392acddc/69b643ee]** `resolve_paths` resolves `--workspace`/`--axon` once in repair, locate and grant; a missing path is exit 2. A relative `--axon` that exists was already resolved by `resolve_executable` (the spec premise was half wrong).

### O-S1-05 — [low] Fabric executor: no fence, empty `messages`
The fence is reported `applied:false` there and fence conflicts cannot be detected; the typed feedback (R4) has no data on that path. `[DECIDED by human 2026-10-18: an independent design problem, not part of a correctness batch]`
`[BUILT 2026-10-31 on nhr/int 219e1360 + 9ed0ad16: the NH-R1 E2 check as an enforcement prerequisite. Not enabled: unattended execution still needs the §9 evidence and a separate human decision.]`

### O-S1-06 — [low] dstore files hit `fence_conflict`
A file using the durable store gets exit 22, because the fence's empty FS_READ denies its store reads. The dstore → fs-scope mapping needs a design. `[DECIDED by human 2026-10-18: an independent design problem, not part of a correctness batch]`

### O-S1-07 — [low] An `ai:` generator call in flight cannot be cancelled at the deadline
It is an in-process blocking HTTP call; S1 only refuses to start one with less than its 30 s timeout left.
`[BUILT 2026-10-31 on nhr/int 219e1360 + 9ed0ad16: the NH-R1 E3 hard-deadline watchdog (HARD_GRACE 2000 ms, S10). Not enabled: unattended execution still needs the §9 evidence and a separate human decision.]`

### O-S1-08 — [low] Spliced bodies lose their line structure
`cortex repair` writes `fn double(n: i64) -> i64 {    n * 2}` when the generator returns a body without a leading newline (pre-existing at f83c6f86, seen with micode/haiku). Correct, but the accepted artifact is not formatted; run the formatter on the spliced region or normalise newlines.

### O-S1-09 — [low] axon caps / ambient scope leftovers (LaneCaps)
Narrowing between two program-created sandboxes compares effects, not scopes (pre-existing); `@[contained]` does not follow closures stored in module-level `let`s while `caps` does; a non-UTF-8 `AXON_ALLOWED_EFFECTS` reads as unset in the interpreter; the guest/VM path cannot carry the scope variables; runtime cache writes other than provenance and the durable store (AI replay cache, goal state) are not checked against the write scope; native-module calls skip the scope check (pre-existing).
`[DECIDED by human 2026-10-18: split. The invalid-UTF-8 AXON_ALLOWED_EFFECTS case joins the follow-up batch (tasks/followup-spec.md): it must deny every capability, never drop the restriction. The native-module scope, cache writes, guest/VM carriage and sandbox narrowing are enforcement prerequisites of NH-R1 unattended runs (tasks/unattended-auth-spec.md), not this batch]`
**[RESOLVED fu/int FU-5 (the invalid-UTF-8 part only), 7c5d2136/c9ef67e7]** A non-UTF-8 value denies every effect in `axon run` and in keyed `axon test`, with one warning per process (M3765–M3767). The other leftovers remain NH-R1 prerequisites.
`[BUILT 2026-10-31 on nhr/int 219e1360 + 9ed0ad16: the NH-R1 E9 check for the remaining LaneCaps leftovers as an enforcement prerequisite. Not enabled: unattended execution still needs the §9 evidence and a separate human decision.]`

### O-S1-10 — [low] `run_ab.py` R5 integrity abort has no automated test
Exercised only by reading and by the real-binary smoke; a fake verdict fixture test would pin it.
`[DECIDED by human 2026-10-18: in the follow-up batch]`
**[RESOLVED fu/int FU-8, 30fb8841]** `selftest_ab.py` cases untokened, badtoken, R5 mismatch and R5 null each abort with no rows.

### O-S1-11 — [low] `locate.rs` `fn_body` matches braces naively
`crates/axon-cortex/src/locate.rs` `fn_body` finds `fn NAME(` by substring and counts every `{`/`}` from the first brace, so a brace inside a string or a comment ends the body early or late, and a `fn NAME(` inside a comment or string is taken as the definition. The repair path's own re-location (the body-containment guard) reads strings and comments as the lexer does; `cortex locate`'s call graph does not. Use the same locator, or the parser.
**[RESOLVED fu/int FU-7, 2338ceca/685c2ee0]** `fn_body` uses `symbol_body` plus a full `scan_code` pass; a source that does not lex yields no body (M3749–M3751). Siblings: O-FU-02.

### O-S1-12 — [medium, was low: raised by human 2026-10-18] A drain stopped by the stop flag counts as complete output
`crates/axon-cortex/src/runner.rs` `drain_bounded`: when `wait_readable` returns false because `stop` was set (the drain grace ran out with a descendant still holding the pipe), the loop ends and the thread returns `(kept, truncated)` as if it had read to EOF. `join_within` then sees a joined drain, and `run_limited` parses a cut-off stream as the check's full output. R2 reports only an UN-joinable drain as incomplete. Return a third state (stopped) and treat it like the un-joinable case. [INFERENCE: by reading; not reproduced.]
`[DECIDED by human 2026-10-18: in the follow-up batch: reproduce first, then an explicit stopped/incomplete result; an incomplete check never counts as passing]`
**[RESOLVED fu/int FU-3, ac5876df/993802bb]** Reproduced (a check still writing past the drain grace decided the run); a stopped drain is now no verdict on the check side and `Unavailable` on the generator side (M3740–M3745, M3755–M3756). Residual: O-FU-01.

### O-S1-13 — [medium, was low: raised by human 2026-10-18] The R5 fail-closed restore overwrites an external change
`crates/axon-cortex/src/bin/cortex.rs` (the `accepted_artifact` error arm in `main`): when the file on disk no longer hashes to the graded digest, the run writes the original bytes back (`let _ = std::fs::write(.., &original)`). The mismatch means someone else changed the file after acceptance, so the restore destroys that change, and the write's own error is dropped. Leave the file as found (or restore only when it still holds a patch this run wrote) and report a failed write.
`[DECIDED by human 2026-10-18: in the follow-up batch: restore only when the file still holds bytes this run wrote; preserve a concurrent edit; report a failed restore]`
**[RESOLVED fu/int FU-4, 098786e7]** `restore_found` writes the original only over bytes this run wrote (a `patch_applied` digest or the adjudicated bytes), leaves a concurrent edit or an unreadable file with a reason, and reports a failed write (M3752–M3754). Residual sites: O-FU-03/04.
`[BUILT 2026-10-31 on nhr/int 219e1360: NH-R1 E5 compare-and-swap helper at all nine repair write sites.]`

### O-S1-14 — [medium] The whole-program capability walkers do not walk `@[verify]` or refinement predicates
S1 taught `reachable_capabilities` (the `@[contained]` / `axon caps` walker) to follow the user code the interpreter runs implicitly. `collect_caps_expr`, `program_capabilities` and `program_effect_rows` (`crates/axon-core/src/capabilities.rs`) still walk only fn bodies, impl-method bodies and module `let` values. A capability reached only from a refinement `where`, a struct `where` or a `@[verify]` predicate is invisible to G2's capability diff, the import-edge E1203 demand set and `--emit-manifest`'s `effect_union`. Route them through the same implicit-invocation list.
`[DECIDED by human 2026-10-18: in the follow-up batch, priority P1: reuse S1's implicit-execution traversal; G2 diff, import check, manifest emitter and the S1 walker must agree on shared predicate-only fixtures; consolidate only if the narrow change shows substantial duplication]`
**[RESOLVED fu/int FU-2, ecf63dfc]** `program_roots` feeds `program_capabilities` and `program_builtin_calls`; E1004 is per fn with its hooks; agreement fixtures in `tests/predicate_capability_routes.rs` (M3760–M3764). Walkers not merged: O-FU-05.

### O-S1-15 — [low] The interpreter does not check refinements on enum variant fields or on lambda parameters
Noted in `crates/axon-core/src/capabilities.rs` (the `reachable_capabilities` doc and the `Expr::Lambda` arm): an enum variant field's refinement is not checked at construction, and a lambda parameter's refinement is not checked at a call. The caps walker follows lambda parameter refinements anyway, so adding the check opens no route; the variant-field case is not followed and would need a walker change with the check.
`[DECIDED by human 2026-10-18: direction is to ENFORCE both (variant-field refinements at construction, lambda-parameter refinements at call), not document the gap; not in the follow-up batch]`
`[FIXED 2026-10-29: checker-soundness-2 CS2-7 (a4c83060): an enum variant field's refinement is checked when `E::V { .. }` is built and a refined lambda param at every call, in the interpreter, the VM and natively (exit 6); a constant violating it is E1209 at check; `axon caps` reports the routes]`

### O-S1-16 — [medium] The build-loop skill should carry the S1 lessons
`skill://build-loop` does not yet say: lanes run every gate stage before reporting (not filtered tests); reviewer briefs use neutral "conformance audit" wording; probe real receipt-corpus tasks on the frozen binary before the paid regress; every partial outcome (exit 27) gets an invariant that the file on disk holds the reported bytes. See `tasks/lessons.md` § S1 — governed repair episode.
`[DECIDED by human 2026-10-18: in the follow-up batch: all ten S1 lessons; the dependency-aware gate profile is O-S1-17]`
**[RESOLVED FU-9]** SKILL.md carries the ten S1 lessons (out of repo).

### O-S1-17 — [medium] A dependency-aware `gate.sh --lane` profile (lesson fired twice in S1)
"Lanes skip suites" fired twice in S1 (claims_gate after the merge; axon-fabric's `cortex_via_fabric` and axon-core's `harness_binaries` in the final full gate, ~1 h of reruns). Per the build-loop recurrence → mechanism rule: a `gate.sh --lane` profile that derives the suites to run from the changed paths (a changed `cortex`/`axon` binary → the crates whose tests drive it; any changed `tests/*.rs` → the workspace-wide lint tests).
`[SPECCED 2026-10-19: tasks/gate-lane-spec.md (GL-1…GL-6).]`
`[BUILT 2026-10-29: GL-1..GL-5 on main; follow-ups O-GL-01 (savings below estimate), O-GL-02 (audit store perms, audit flake).]`

### O-S1-18 — [high] R4 typed feedback needs a prospective keep/remove criterion
`[DECIDED by human 2026-10-18]`: R4 shipped without a demonstrated benefit. Its keep/remove criterion (measured capability gain on the new held-out evaluation, against its implementation cost and complexity) is fixed in tasks/followup-spec.md BEFORE the measurement runs; typed feedback is not kept indefinitely without demonstrated benefit.
`[SPECCED 2026-10-19: measurement path in tasks/hx2-spec.md HX-6 (FU-10 on hx2); NH-3/NH-5 there.]`
`[RESOLVED 2026-10-28: hx2 HX-0 pilots found no class with headroom (PREREG-hx2 §6), so per NH-3 (b) R4 is retired without measurement. It is never reported as a measured REMOVE. Whether R4's code is removed is a separate change.]`

### O-S1-19 — [medium] `@[verify]` predicates have no purity check
Found in the follow-up spec review (FU-2). E1209 rejects impure builtins in refinement predicates (`checker.rs:788-804` → `reject_impure_refinement`), but a `@[verify(...)]` predicate is checked only for sealing (`checker.rs:1393-1400`) and confidence bounds (`verify.rs`, E1101), and the interpreter evaluates it (`interp.rs:~6613`). So `@[verify(len(read_file("x")) > 0)]` runs a file read as part of a "verification". FU-2 makes every capability walker SEE it; whether verify predicates should be pure like refinements is a language-behaviour change (product decision).
`[SPECCED 2026-10-19: tasks/capability-surface-spec.md CAP-1 (needs-human Q1).]`
`[BUILT 2026-10-27 on main 49b576fa: capability-surface CAP-1. Re-verified 2026-10-29 (0bd2b518 binary): @[verify(len(read_file("x")) > 0)] is E1104 (a postcondition may only read the clock), check rc 2.]`

### O-S1-20 — [medium] `effect_union` omits native-module effects everywhere
Found in the follow-up spec review (FU-2, A#6). `program_builtin_calls` (`capabilities.rs:876-899`) records only `Expr::Ident` callees that are known builtins, so a native `M::f` call (resolved by `native::resolve_call`) contributes no effect row to `program_effect_rows` → `build_axmeta_manifest`'s `effect_union`/`syscall_hint` (`main.rs:8986-9068`) — from fn bodies too, not only predicates. `reachable_capabilities` records `native:M` plus module effects (`Reach::note`, `capabilities.rs:604-607`). Fix direction: map native calls through the module's declared effects in `program_builtin_calls`; test via a body-level native call in the agreement fixture.
`[SPECCED 2026-10-19: tasks/capability-surface-spec.md CAP-2.]`
`[BUILT 2026-10-27 on main 49b576fa: capability-surface CAP-2. Native and turbofish calls are noted through Reach::note; pinned by predicate_capability_routes.rs the_effect_union_carries_the_row_a_predicate_route_implies. Not re-run while stamping.]`

### O-S1-21 — [low] `B/hardset/build.py` always exits 0 and `--check` with no file validates nothing
Found in the follow-up dev-loop review (D#17). `if __name__ == "__main__": main()` discards `main()`'s return (`B/hardset/build.py:362-363`), so a failing spec still exits 0; `--check` with no FILE runs `load_specs([])`. Fix: `sys.exit(main())`, and `--check` with no file means all of `defects/*.json` (fail-first: a broken spec exits 1). Not cheap enough for every gate (runs axon + `cortex locate` per spec).
`[SPECCED 2026-10-19: tasks/small-fixes-spec.md SF-4.]`
`[BUILT 2026-10-28 on main 19d64dd6: small-fixes SF-4 (CHANGELOG). Not re-run while stamping.]`

### O-S1-22 — [high] A struct-field refinement type-checks, then panics at run time
Found while authoring the FU-1 stratum-C programs (AuthorC), reproduced at f26e9506 (`rep-int` axon): `type Amt = { value: i64 where value > 0 }` with `Amt { value: v }` → `axon check` rc 0, `axon run` → `axon: panic: undefined identifier `value`` rc 101. The checker accepts what the interpreter cannot evaluate; expected: the refinement is checked against the field value (or the checker rejects the form). Fail-first: the 10-line repro above as a cli_run test.
`[SPECCED 2026-10-19: tasks/checker-soundness-spec.md CS-1 (needs-human NH-2).]`
`[BUILT 2026-10-27 on main 49b576fa: checker-soundness CS-1. Re-verified 2026-10-29: the repro checks rc 0 and runs to `refinement violated: field value of Amt (= -3)`, rc 6 (the refinement exit), no panic.]`

### O-S1-23 — [high] An `@[verify]` predicate naming a parameter type-checks, then panics
Same origin, reproduced: `@[verify(value >= lo && value <= hi)] fn clampv(x: i64, lo: i64, hi: i64) -> i64` → `axon check` rc 0, `axon run` → `axon: panic: undefined identifier `lo`` rc 101. Either the checker rejects parameter names in verify predicates (with a diagnostic) or the interpreter binds them; a panic is neither. Relates to O-S1-19 (verify purity).
`[SPECCED 2026-10-19: tasks/checker-soundness-spec.md CS-2/CS-3 (needs-human NH-1).]`
`[BUILT 2026-10-27 on main 49b576fa: checker-soundness CS-2/CS-3 (NH-1 a: predicates bind the params). Re-verified 2026-10-29: the clampv repro checks rc 0 and runs, prints 3, rc 0.]`

### O-S1-24 — [medium] Type-checker false positives reported while authoring (NOT reproduced)
Reported by AuthorC, not yet reproduced: a user type named `Unit` is silently `()` (E0306 "expected (), found Unit"); `len(ts)` on an array bound from a match pattern/expression → E0102 "expected str"; `None => return Err(..)` inside a `let` match → E0102 "expected i64, found ()"; a parameter used in two match arms → E0601 "use of moved value" (if/else accepted); `let out = cfg` of a `&[T]` param then `f(&cfg)` → moved. Reproduce each before acting.
`[TRIAGED 2026-10-19: partly reproduced at 7f110693 while drafting — the match/`?`-bound `len` (checker-soundness CS-5), `return` inside a match arm (CS-11), `type Unit` aliasing a builtin type (CS-12) and `let out = cfg` moving a `&[T]` param (CS-7, needs-human NH-3) are specced in tasks/checker-soundness-spec.md; the param-in-two-match-arms item stays logged until reproduced.]`
`[BUILT 2026-10-27 on main 49b576fa: checker-soundness CS-5, CS-7, CS-11, CS-12. Re-verified 2026-10-29: `type Unit` is E0005; the param-in-two-match-arms item does not reproduce (check rc 0, run prints 3), so it is WITHDRAWN.]`
`[REOPENED 2026-10-31 (item 4, the param in two match arms): it reproduces in a narrower form, a `let t = name` inside one block arm plus a move in another arm (E0601; the if/else twin passes). QuirkRepro probes q4e/q4f/q4h, `/var/tmp/r51-tmp/QuirkRepro/REPORT.md` §4. Filed as O-HX3-02; not fixed in this batch.]`

### O-FU-01 — [medium] Generator drain: a slow leftover writer is "idle" at the stop instant
Found by LaneCortex (FU-3). A leftover that writes every 50 ms is idle when the drain stops, so its bytes are taken as the whole answer (exit 0, junk body accepted, before and after FU-3). "Pending" should mean "writer still open / not at EOF", not "readable right now"; needs a per-pipe EOF/close signal rather than a poll at stop. Interacts with NH1/KG2 (idle stop after exit keeps its bytes) — the fix must keep `kg2_a_leftover_holding_the_generators_pipes_does_not_stall_the_loop` green.
`[BUILT 2026-10-28 on main 70d38c0e: small-fixes SF-1 (CHANGELOG). Not re-run while stamping.]`

### O-FU-02 — [low] `locate.rs` siblings still scan raw text
`defined_fns`, `test_fns` and `called_in` count a `fn x(` or a call inside a string or comment. Move them onto `runner::scan_code` like FU-7's `fn_body`.
`[BUILT 2026-10-28 on main de6be69e + cb93bf7c: small-fixes SF-2 (CHANGELOG). Not re-run while stamping.]`

### O-FU-03 — [medium] runner.rs between-attempt restores lack the we-wrote check
The broke-build revert (~runner.rs:1793) and `restore_base` (~2768) still write base bytes unconditionally. Adopting FU-4's `restore_found` means moving it into the lib and turning cases (c)/(d) into a blocked episode, which changes the walk. A writer that edits the file during a check run can be overwritten. Also an NH-R1 E5 prerequisite (`tasks/unattended-auth-spec.md` §6).
`[TRIAGED 2026-10-19: covered by tasks/unattended-auth-spec.md §6 E5 — the compile revert (runner.rs:1790) and restore (runner.rs:2767) are two of its nine CAS-helper sites. No separate spec. The attended-run hazard stays until NH-R1's A4 is built, which needs a human go-ahead.]`
`[BUILT 2026-10-31 on nhr/int 219e1360: NH-R1 A4 E5; the compile revert and between-attempt restore go through the CAS helper (attended runs included).]`

### O-FU-04 — [low] Exit-27 adjudicated put-back writes without checking disk
`bin/cortex.rs` `(27, Some(Ok(bytes))) => std::fs::write(...)` is not a restore of the original, so it is outside FU-4's table; it overwrites whatever is on disk. NH-R1 E5 lists it among the nine CAS sites.
`[TRIAGED 2026-10-19: covered by NH-R1 §6 E5 (exit-27 put-back, bin/cortex.rs:1168). No separate spec; same caveat as O-FU-03.]`
`[BUILT 2026-10-31 on nhr/int 219e1360: NH-R1 A4 E5; the exit-27 put-back goes through the CAS helper and never overwrites a foreign edit.]`

### O-FU-05 — [low] Two capability expression walkers remain (FU-2 consolidation rule)
FU-2 fixed the predicate gap with one shared `program_roots` list and did not merge the walkers: `collect_caps_stmts` + `collect_caps_expr` (145 lines, `capabilities.rs` ~1257–1404) and S1's `visit_expr` (246 lines, ~1514–1759). Not merged because the fix needed only the roots list (it removed the duplicate roots list rather than adding one) and the two walkers differ in reach semantics (S1 tracks the reach set and per-fn hooks). A future merge must keep the agreement fixtures in `tests/predicate_capability_routes.rs` and M3760–M3764 green.
`[SPECCED 2026-10-19: tasks/capability-surface-spec.md CAP-2 (shared program_reach) and CAP-3 (no full merge; agreement test).]`
`[BUILT 2026-10-27 on main 49b576fa: capability-surface CAP-2 + CAP-3 (one classifier, walkers agree); pinned by predicate_capability_routes.rs the_program_wide_surface_agrees_with_the_reach_walker. Not re-run while stamping.]`

### O-FU-06 — [medium] Checker gaps hit while authoring the 24 extension programs
From AuthorC2/AuthorC3 (`/var/tmp/r51-tmp/AuthorC{2,3}-NOTES.md`, exact snippets there).
- **Reproduced at fu/int (hx-bin axon 819e0460):** a user `fn ln(a, b, c, d)` shadowing the builtin gets only W0003 and `axon check` rc 0, then `ln(1, 2, 3, 4)` panics at run time `ln: expected 1 args, got 4` (rc 101). A call that cannot match the builtin's arity should be a type error.
- **Reproduced, possibly by design:** `let core = s` on a `str` parameter moves `s` (E0601 on a later `len(s)`). Strings are immutable; decide whether `str` (and reads through `&[T]` params) should be copy/borrow.
- **Not reproduced:** `len()` on an array bound by `?` (`let toks = tokenize(s)?; len(toks)` → E0102 "expected str") — the `?` extension of O-S1-24's match-pattern case; an early `return` marks a struct param moved for the rest of the fn; a line starting with `(` continues the previous expression as a call (gotcha not in `axon-for-llms.md`); `stdlib.md` says `parse_int` errors with "invalid integer" but the message is ``could not parse `x` as a base-10 integer`` and leading whitespace is accepted.
`[SPECCED 2026-10-19: tasks/checker-soundness-spec.md CS-4 (arity), CS-7 (str/&[T] move, needs-human). Re-tried at 7f110693: the `?`-bound `len`, early-return move and `(`-line items DO reproduce (CS-5, CS-6, CS-8), so "Not reproduced" above is superseded; only `to_str` of a `?`-bound f64 stays unreproduced.]`
`[BUILT 2026-10-27 on main 49b576fa: checker-soundness CS-4..CS-8, CS-10 (NH-3 d: str stays a move type, by design). Re-verified 2026-10-29: fn ln(a, b, c, d) then ln(1, 2, 3, 4) is E0305 + E0306, check rc 2.]`

### O-FU-07 — [low] `conformance.rs` leaks `cortex_gen_unauthorized_*` temp dirs
178 `cortex_gen_unauthorized_*` directories accumulated in `TMPDIR` (`/var/tmp/r51-tmp`) across runs; the stage name comes from `crates/axon-cortex/tests/conformance.rs:1589` (`stage("gen_unauthorized")`). The test should clean up its workspace (or use a tempdir guard).
`[SPECCED 2026-10-19: tasks/small-fixes-spec.md SF-3. Wider leak: ~15.9k cortex_* dirs under 132 prefixes (335 MB), 8,204 from tests/cli.rs workspace() — see O-SP-05.]`
`[BUILT 2026-10-28 on main d38abb5b: small-fixes SF-3. The wider leak stays open as O-SP-05. Not re-run while stamping.]`

### O-FU-08 — [high] hx has no headroom for the incumbent, and its caller recipe admits caller-side workarounds
FU-1 calibration (2026-10-18, `B/headroom/PREREG.md` §2 and §6, evidence in `B/headroom/calibration-2026-10-18/`): the f26e9506 incumbent on h55 solved 517/546 dev task-trials (k = 3, 182 tasks, 18 programs). Every cell but caller has a raw rate of 0.99–1.0; only caller:2 (shrunk 0.571, raw 0.50) is in the [0.3, 0.7] band, and its test selection is 33 tasks from 17 programs against the required 150 from 20. hx-test was not frozen and FU-11 was not run.
- **All 28 not-clean caller trials are false successes** (0 elsewhere): the incumbent patched the caller, the hidden check (which reaches the defective helper only through that caller) passed, and the helper's own cut tests still fail at grading. h45 patched the helper on 12/12 caller:2 dev tasks. Two separate follow-ups: (a) the recipe: a caller task's hidden check should also pin the helper's contract (e.g. another caller or a direct test kept hidden), else it adjudicates a workaround as a repair; (b) cortex: when the ranked candidate is a caller of the function the failing checks most implicate, prefer the callee, or report the workaround.
- **A held-out set that can show a gain needs harder defects than single mutations with visible failing tests** (multi:3 was 104/105). Candidates: defects whose visible tests do not fail, cross-function invariants, or larger programs; each needs its own pilot (20 tasks, < $0.05 on h55) before any authoring at scale.
- FU-10 (O-S1-18) stays undecided until such a set exists; its T2 arm is ready on `fu/r4-ablation`.
`[SPECCED 2026-10-19: tasks/hx2-spec.md — (a) HX-1, (b) HX-2 deferred (needs-human), harder classes HX-0 pilots then HX-3; FU-11/FU-10 as HX-6.]`
`[2026-10-28: (a) the HX-1 hidden direct pin admitted 0 false successes on a 20-task caller pilot (was 28 of 114 caller trials in FU-1); not merged (hx2/proto e83e89d5). Harder single-function classes (erase, sparse) saturate at haiku-5.5 k = 1 (19/20, 20/20), so held-out headroom still needs multi-function or non-test-visible defects. See PREREG-hx2 §6.]`
`[2026-10-31: hx3 (class C erase-long) STOPPED at HX3-3 N5, 539a3f40 (merged on int/31): erase-long's shrunk h55 dev rate 0.790 on 133 tasks / 38 clusters is above the kept band [0.3, 0.7] after pass 2, so hx-test is not frozen (PREREG-hx3 §2.4); $1.5929 of $10, 0 false successes. Not closed; a new construction is a human NH decision.]`

## Spec drafting, 2026-10-19 (new findings while drafting the five DRAFT specs)

### O-SP-01 — [medium] Declared effect rows ignore `@[verify]` predicates
A fn with a closed row (`| {}`) whose `@[verify]` predicate writes a file passes `axon check` (rc 0) and writes the file at run time; only `AXON_ALLOWED_EFFECTS=Pure` stops it (sandbox violation, rc 8). Found by CapabilitySurface (F1). Specced with O-S1-19 in `tasks/capability-surface-spec.md` CAP-1.
`[BUILT 2026-10-27 on main 49b576fa: capability-surface CAP-1. Re-verified 2026-10-29: a | {} fn whose @[verify] writes a file is E1104 + E1310, check rc 2.]`

### O-SP-02 — [medium] E1209 (impure refinement predicate) is bypassed through a user fn
`refine_write` calling a builtin directly → E1209; the same call wrapped in a user helper fn → check rc 0 and the file is written. E1209 is shallow. Found by CapabilitySurface (F2). Deep E1209 breaks 6–7 route tests in `caps_verb.rs` (537-593, 617); recommended as its own spec (capability-surface Q2, needs-human).
`[FIXED 2026-10-29: checker-soundness-2 CS2-8 (8fd92f22): the predicate is walked with the capabilities reach walker; any reached capability or effect (Time included), or a call nothing can classify, is E1209]`

### O-SP-03 — [low] Impl-method declared effect rows missing from the manifest `effect_union` (by reading only)
Not observed: no codegen-capable binary was available. Found by CapabilitySurface (F3).

### O-SP-04 — [medium] E1310 (effect row) misses `ai_extract::<T>`
`ai_extract::<i64>` in a `| {}` fn → rc 0; `ai_extract_i64` in the same position → two E1310. Found by CapabilitySurface (F4). Specced as CAP-4.
`[BUILT 2026-10-27 on main 49b576fa: capability-surface CAP-4. Re-verified 2026-10-29: ai_extract::<i64> in a | {} fn is two E1310 (AI, Net), check rc 2.]`

### O-SP-05 — [low] Test temp-dir leaks beyond O-FU-07
≈ 15.9k `cortex_*` dirs under 132 prefixes (335 MB) in `/var/tmp/r51-tmp`; `crates/axon-cortex/tests/cli.rs` `workspace()` alone accounts for 8,204. Found by SmallFixes. Recommended: reuse SF-3's drop guard in a later batch rather than widen SF-3.

### O-SP-06 — [medium] Check drains accept output that a leftover wrote after the check exited, if it then closes
`runner.rs:3727-3735` `joined_output` accepts any drain that reached EOF (`!stopped`), so bytes a leftover writer of a check wrote after the check itself exited are kept as the check's output once the writer closes. The generator-side twin is fixed in `tasks/small-fixes-spec.md` SF-1 (EOF → `pending = late`, SFA#1); the check side was left out of scope there. Found by AuditSmallFixes. [INFERENCE: not reproduced on the check side; the generator-side twin was — 15 late lines spliced in, rc 0.]

### O-SP-07 — [medium] The full gate never runs `g01_anchors.py` or `vm_parity.sh`
`scripts/gate.sh` calls them only inside the `--fast` block (`:334`, `:390`); no default or `--strict` stage calls them, directly or through another script (grep of `scripts/` and `crates/` at 7f110693). `test_harness_skip.sh` (`:391`) also runs under `--strict` via `parity_all.sh:80`, but not in the default gate. The "full gate on the integrated head" ship rule therefore does not cover g01 anchor drift or tree↔VM parity. Found by GateLane (GL-5); Main narrowed it by grep. Specced in `tasks/gate-lane-spec.md` Q1 (needs-human: it changes what the full gate runs).
`[BUILT 2026-10-29 on main 3658ffcb: gate-lane GL-5 (g01_anchors.py and test_harness_skip.sh are par stages of the full gate, vm_parity.sh is stage S22; CHANGELOG "--fast retired").]`

## Checker + capability batch, 2026-10-27 (found during Step 0)

### O-CS-01 — [medium] `build_state`'s "clean production build" control inherits the host's cargo config
`crates/axon-fabric/tests/build_state.rs:63-81` `build()` removes the wrapper env vars (`RUSTC_WRAPPER`, `CARGO_BUILD_RUSTC_WRAPPER`, ...), but the child cargo still reads `$CARGO_HOME/config.toml`. Since 2026-10-21, `/root/.cargo/config.toml` has set `build.rustc-wrapper = "/root/.cargo/bin/sccache"`, so the control at `:151-155` ("a clean production build builds") fails with "refusing a production build of axon-fabric under a compiler wrapper". The refusal itself is correct: it is the fabric guard working. The defect is the test's assumption that the host is clean. The gate fails on any host with a global wrapper. Reproduced: baseline attempt 1 at 1f6b761a, `/var/tmp/r51-tmp/cs-base-gate-1-sccache.log:1108-1142`; 3/3 with a shadow `CARGO_HOME` that omits `config.toml`. Fix options: the control points the child at a scratch `CARGO_HOME` (symlinking the registry), or the gate refuses up front with a clear message when a global wrapper is configured. Workaround used: shadow `CARGO_HOME=/var/tmp/r51-tmp/cargo-home-nowrap`.

### O-CS-02 — [medium] Gate harnesses write fixed `/tmp` paths and fail when another uid left them
`scripts/wasm_unknown_interp_builds.sh:44` writes `/tmp/wasm_unknown_check.err`, and `examples/file_roundtrip.ax:7` (run by `scripts/wasm_fs_parity.sh`) writes `/tmp/axon_roundtrip.txt`. A gate run as `cklaus` on 2026-10-26 left both behind. Under `fs.protected_regular = 2`, root cannot open them for writing, so the two `cli_run` harness tests fail with "Permission denied" (baseline attempt 2, `/var/tmp/r51-tmp/cs-base-gate-2-tmp.log:6461-6487`, 846/848). The defect is fixed names in a shared sticky directory, used where `mktemp` (or `$TMPDIR`) is needed; that also lets two concurrent gates collide. Workaround used: `/var/tmp/r51-tmp/privtmp.sh`, a private `nosuid,nodev` tmpfs `/tmp` per gate run. The host `/tmp` was not touched. ~2.4k other cklaus-owned entries in `/tmp` were not audited for the same pattern.

## Checker + capability batch, 2026-10-27 (found during the implementation review)

### O-CS-03 — [medium] A builtin-shadowing user fn called through a fn value still checks clean, then panics on arity
CS-4 fixed direct calls only (`call_prefers_builtin` in the checker). Through a value the checker types the user fn, but the interpreter resolves the name to the builtin: `fn abs_i64(x: i64, y: i64) -> i64 { x + y }` then `let f = abs_i64; f(1, 2)` gives `axon check` rc 0 and `axon run` rc 101 `panic: abs_i64: expected 1 args, got 2`. Same on the pre-batch binary (`hx-bin/axon`) and the integrated head (`f33c8266`). Probe: `/var/tmp/r51-tmp/review-impl-CSAudit/fnval.ax`; found by ImplAuditChecker. Fix direction: resolve a fn-value reference with the same precedence as a call (`call_prefers_builtin` with no args), in both the checker and the value lookup, plus a W0003 at the reference.
`[BUILT 2026-10-28 on main 43208ed8: small-fixes SF-6. Re-verified 2026-10-29: let f = abs_i64 (user fn shadowing the builtin) is E0306, check rc 2.]`

### O-CS-04 — [low] `let mut` makes `axon check` exit 2 with only a note
`fn main() -> i64 { let mut x = 1; x = x + 1; println(to_str(x)); 0 }`: `axon check` prints only note I0002 ("`mut` is not an Axon keyword and was ignored") and exits 2; `axon run` exits 0 and prints `2`. Same on `hx-bin/axon` and the integrated head. A note is not an error, so the check exit code contradicts the diagnostics, and any harness that gates on `check` rc refuses a program that runs. Found by LaneTypeB3 (its loopbrk test used `let ok` to avoid it). Fix direction: exit 0 when no error-severity diagnostic was emitted, or make I0002 an error with a fix-it; either way pin it with a cli test.
`[BUILT 2026-10-28 on main 2ba68e53: small-fixes SF-5. Re-verified 2026-10-29: the let mut repro prints only note I0002, check rc 0.]`

## lane/checker landing, 2026-10-27

### O-CK-01 — [medium] Four REQUIREMENTS.md rows claim verification through a gate nothing runs
`requirements_evidence_is_not_orphaned` (`crates/axon-core/tests/requirements_evidence.rs`) reports 4 problems on
the tree at the lane/checker merge, after the checker's runner-function and quoted-glob false positives were fixed:
R1 cites `scripts/perf_bench.sh`, R7 cites `scripts/vm_wasm_depth.sh`, R30 cites `scripts/r30_acceptance_gate.sh`,
R50 cites `scripts/vm_perf_gate.sh`. None of the four is invoked by `gate.sh`, CI or a Rust test
(`governance/EVIDENCE_CLASSES.md` rows). The test is `#[ignore]`d with this id until each is resolved one of two ways:
wire the gate (two need an idle machine or `wasmtime` + x86-64, so `conditional`/`external_hardware` may fit), or
restate the REQUIREMENTS.md row so it no longer claims continuous verification. Un-ignore once it passes.

## Small-fixes batch, 2026-10-28 (found while drafting SF-5/SF-6)

### O-SF-01 — [medium] A call through any fn value skips arity and type checks
`let f = some_user_fn; f(1, 2, 3)` with the wrong arity or argument type: `axon check` rc 0, `axon run` rc 101. No
shadowing is needed (DraftCore probes `j_user_arity`, `k_lambda_arity`, `l_user_type` under
`/var/tmp/r51-tmp/draft-core/`). SF-6 only closes the builtin-shadowing case (E0306 at the reference). Fix direction:
type the callee local's `fn(..) -> ..` in the checker's call-through-local path (`checker.rs:4012-4031`
[INFERENCE: anchor from the drafter, not re-read]) and refuse an arity/type mismatch. Needs its own spec: it changes
check outcomes for any program that calls a fn value.
`[FIXED 2026-10-29 on fix/fnval (e6e9aae8): a call whose callee names a local holding a fn value of known type (a `let`-bound user fn or lambda, a `fn(..)`-typed param, a top-level `let`) is checked against that type: E0305 arity, E0306 argument type. A local of unknown type is no longer checked against the top-level fn it shadows (that was a false E0305 on base). Tests `a_call_through_a_fn_value_checks_its_signature`, `a_call_through_a_matching_fn_value_still_runs`; g01 M3870-M3877. Callees that are not a name stay unchecked: O-SF-04.]`

### O-SF-02 — [low] On a tty, a note or warning prints with an `error:` prefix
`script -qc 'axon check letmut.ax'` prints `error: letmut.ax:1:28: note[I0002]: …` (`main.rs:1613` for `check`,
`emit_pipeline_diag` `:8330-8335` for `run`). The JSON form carries the right severity; only the human prefix is
wrong. Out of SF-5's scope.

### O-SF-03 — [medium] A module-qualified fn used as a value checks clean, then panics at run
`mod n` then `let f = n.add2; f(1, 2)` gives `axon check` rc 0, then `axon run` fails with `panic: undefined identifier `n`` (rc 101). The same happens for any module fn, builtin-shadowing or not, and on the pre-batch binary (`hx-bin/axon` 819e0460), so it was not introduced by SF-6. Probes: `/var/tmp/r51-tmp/review-impl-sf/sf6/modplain.ax` and `modpath.ax`. Found by ImplAuditSF. Fix direction: either the interpreter resolves `mod.fn` in value position, or the checker refuses it (E0306-style) until it does.
`[FIXED 2026-10-29 on fix/modval: refused at check, E0404. The resolver refuses a module, type or enum name in value or callee position (`refuse_non_value_name`; also `let k = T`, `P(1)`, `let e = S`, which panicked the same way), and the checker no longer exempts `M::f` through a declared module (also `gfx::nope` after `use native::gfx`). Interpreter namespacing of `mod.fn` was not chosen: modules are merged flat by `use`, and the language docs only show `use M.{f}`. Tests `a_module_type_or_enum_name_used_as_a_value_is_refused`; g01 M3856-M3861.]`

### O-SF-04 — [low] A call whose callee is not a name skips arity and type checks
`ops[0](1, 2)` or `mk()(1, 2)` with a wrong arity checks rc 0 (FnVal2 probe `c1_index_callee.ax`). O-SF-01's fix covers
only a callee that names a local or top-level `let`. Fix direction: type the callee expression (`resolve_expr_type`) and
reuse `check_args_against_sig` when it resolves to `Type::Fn`.
`[FIXED 2026-10-29: checker-soundness-2 CS2-6 (9dd11ce1): a call through an array element, a call's result or a fn-typed field is checked against the fn's type (E0305/E0306/E0102); a local lambda's call is checked against its param kinds]`

### O-SF-05 — [medium] `managed_run_gate.sh` read an empty `status` once, failing the full gate
Gate run at a02d632f (2026-10-29, load ≈ 20): `managed_run_gate: FAIL - expected exited:3, got ''`
(`scripts/managed_run_gate.sh:153-154`); three standalone re-runs right after passed. The wait loop exits on anything
that is not `running`, so an empty read passes it. `scripts/run_managed.sh:411` writes the terminal status with
`echo "exited:$code" > "$dir/status"`, which truncates before it writes, so a concurrent reader can see an empty
file. That window does not alone explain the failure message's own re-read also being empty: cause not proven.
Fix direction: write status via temp file + `mv` (atomic) everywhere `run_managed.sh` writes it, and make the
self-test's loop wait for a non-empty, non-`running` value.

Also found the same day and fixed on `snd/int` (f2f36b66): the `par_abort` self-check in `gate.sh` probed the killed
grandchild with `kill -0` at once. A TERM sent to a stopped process lands only after its CONT, so under load the probe
raced it (3 async gate runs failed there in 0.18 s; an `-x` trace on fd 9 showed the full STOP/TERM/CONT walk). It now
waits up to 2 s and counts a zombie as gone; with `par_abort` neutered it still fails.

### O-HX3-01 — [medium] The pinned grading axon predates SF-5, so a final with only notes fails its hidden check
hx3 HX3-0 pilot (2026-10-29): `--grade-axon /var/tmp/r51-tmp/hx-bin/axon` (`819e0460`) exits 2 on a file whose only
diagnostic is the I0002 "`mut` is not an Axon keyword" note. The arms' axon (`hx3-inc-bin/axon`, `f15fad70`) exits 0
on the same file (probe re-run by the integrator). All 7 excerpt "false successes" had finals with `let mut` that never ran
their hidden tests; an offline regrade with the arms' axon gives excerpt 19/20 and masked 17/20, 0 false successes
(`crates/axon-cortex/benchmarks/headroom/PREREG-hx3.md` §6). The skew only adds not-clean rows and cannot hide a
false success, so earlier verdicts with 0 false successes (FU receipt, hx2 pilot) stand. Fix direction: pin the grader
to a binary whose `axon check` accepts the same files as the arms' axon, and add a preamble probe that one `let mut`
file gets the same rc from both. Any excerpt seed-4 re-pilot (hx3 NH-1) must take this fix first.
[REVISED: HX3-0 re-pilot 2026-10-29] Pin fixed for the re-pilot: PREREG-hx3 §0.6 (hx3/proto 568d4c22) graded with the
arms' axon `f15fad70` behind a one-`let mut` rc probe (grader 0, arms 0); its 5 `let mut` finals all graded clean
(excerpt 19/20, 0 false successes, §6.3). Still open in code: `run_ab.py` defaults `--grade-axon` to the arms' axon
(`:912`) but has no rc-skew check, so an explicit pre-SF-5 `--grade-axon` (such as `hx-bin/axon`, still the
PREREG.md §1 builder pin) is accepted silently; the probe lives only in the pilot script
(`/var/tmp/r51-tmp/hx3-pilot-excerpt-s4.sh`). Fix direction unchanged: move the probe into `probe_grade_axon`.
[REVISED: HX3-0 N0c 2026-10-29] Fixed in code (5bb4e0f4 on `hx3/proto`; on `main` since 4b02158d, history merged at
180e6484): `probe_grade_axon` also runs `axon check` on a one-`let mut` file with the grading axon and the arms' axon
and aborts (INTEGRITY FAILURE, no row) when the rc differs; fail-first `ab/selftest_ab.py` `case_grade_axon_mut_skew`
(red before, 13/13 after). Checked on the real binaries: `hx-bin/axon` aborts, `hx3-inc-bin/axon` passes.

### O-GL-01 — [medium] The gate lane saves far less than the spec's §4 estimates
Smokes at 76a12f60 (cold target dir, load ≤ 10): docs-only 1586 s (§4: 1-10 min), `locate.rs` 1670 s (≈ 35 min),
`checker.rs` 1473 s; the full gate is ≈ 46 min. Plans at 0b29b054: docs-only RUN 138 / SKIP 283, `checker.rs` 194 / 227.
About 116 units always run because they read git state (HEAD, index or refs); axon-fabric's 98 units are most of them.
Fix direction: find which call in those tests reads git state, and decide whether a fixed git-state input can be
declared instead (an `always`-class audit entry keyed on the refs actually read), keeping unaudited => run.

### O-GL-02 — [low] The lane audit store is root-owned and audits are flaky under load
`.git/axon-gate-lanes/` is `root:root 755`, so a `user`-class audit cannot write there (ImplAuditGL minor 4). The
audits on `gl/lane` lost 13-14 units to gate.sh's `par_abort self-check`; that branch lacked f2f36b66 (the
`par_abort` race fix now on `main`), which is the likely cause [INFERENCE: not re-audited after the merge].
Unaudited units always run, so this costs speed, not correctness. Fix direction: create the store per uid or
group-writable, and re-audit after the merge to confirm the flake is gone.

## Gap analysis, 2026-10-29 (main 0bd2b518; probes run on an interpreter built at that head)

Each "reproduced" item: `axon check` rc 0, then `axon run` as shown. Probe sources are inline below; GapLang's
197-file set is under `/var/tmp/r51-tmp/gaplang/p/`.

### O-GAP-01 - [high] Closures passed to higher-order builtins are only arity-checked
The builtin's `fn(T)->U` param is `Type::Deferred` (`checker.rs:5802-5809`), so the closure's param/return types are
never unified. Reproduced: `arr_filter([1,2,3], |x| x + 1)` -> panic "predicate must return bool, got i64";
`arr_fold(["a"], 0, |acc, x| acc + x)` -> panic "cannot apply Add to i64 / str". GapLang also lists `arr_sort_by`,
`arr_sum_by`, `arr_group_by`, `dict_each`, `arr_zip_with`. The largest remaining check-then-panic class.
`[FIXED 2026-10-29: checker-soundness-2 CS2-3a (54c21f06): a builtin's `fn(..) -> ..` param is a real fn type unified with the closure (E0102); numeric key fns take `Num` (E0306 "key fn must return a number")]`

### O-GAP-02 - [high] `Dict` values are untyped
`dict_get` returns `Option<T>` with T unconstrained; a `Dict<str, i64>` annotation is accepted, not enforced.
Reproduced: `dict_set(d, "a", 1)` then `Some(v) => println("got " + v)` -> panic "cannot apply Add to str / i64".
Same Deferred root as O-GAP-01; fix together.
`[FIXED 2026-10-29: checker-soundness-2 CS2-3b (fc8ab40f): `Dict` is `Dict<str, V>`, one value type per dict (NH-1(a)); a mixed dict, a write of another type and `Dict<K, V>` with K not str are E0102]`

### O-GAP-03 - [high] Assigning to a captured variable in a closure is silently dropped
Reproduced: `let count = 0; let inc = || { count = count + 1 }; inc(); inc(); println(to_str(count))` prints `0`,
rc 0, no diagnostic. Captures are copies (`spec/compiler-phase3.md:322` says by-move). Silent wrong answer. Fix
direction: refuse assignment to a captured name at check.
`[FIXED 2026-10-29: checker-soundness-2 CS2-1 (cb265159): a closure write to a captured binding used outside the closure afterwards, or written by a closure literal in a loop that does not declare it, is E0607]`

### O-GAP-04 - [medium] Exhaustiveness is checked only for enum / Option / Result scrutinees
Reproduced: `match n { 0 => "zero", 1 => "one" }` with `n = 5` -> panic "no match arm matched". Same for str and
tuple scrutinees (GapLang f01/f02). Fix direction: require `_` (or a binding arm) on non-enum scrutinees.
`[FIXED 2026-10-29: checker-soundness-2 CS2-4 (0df1baea): scalar scrutinees need a catch-all, bool needs both literals, tuples are checked over the product of their component domains, a guarded arm covers nothing (E0304)]`

### O-GAP-05 - [medium] Method call on an unbounded generic is accepted
Reproduced: `fn f<T>(x: T) -> i64 { x.area() }`, `f(3)` -> panic "no method `area` on type `i64`". GapLang f17b:
`let b: B<i64> = B { v: "s" }` is also accepted (generic struct annotation not enforced).
`[FIXED 2026-10-29: checker-soundness-2 CS2-5 (83a3d17e): a method on a type param is looked up in its bound traits (E0403, fix-it adds the bound); generic struct type arguments are compared (E0102)]`

### O-GAP-06 - [medium] Arithmetic builtins wrap or saturate where the operators panic
Reproduced: `pow_i64(3, 40)` = -6289078614652622815 (`wrapping_pow`, `interp/builtins.rs:2969`);
`arr_sum_i64([i64::MAX, 1])` = i64::MAX. `+`/`*` panic on overflow. Silent wrong answer. GapLang also reports
`assert_eq_f64` with a 1e-9 tolerance in the interpreter (`builtins.rs:3783`) but exact in native and in stdlib.md
[native side read only].
`[FIXED 2026-10-29: checker-soundness-2 CS2-2 (00984298): `pow_i64`, `arr_sum_i64`, `arr_sum_by`, `dict_inc` panic `integer overflow` like the operators; `arr_mean_i64`/`random_i64` exact; `assert_eq_f64` exact IEEE on every engine]`

### O-GAP-07 - [low] Plain recursion stops at depth 6000
Reproduced: a 100000-deep `s(n - 1)` sum panics "recursion limit exceeded (6000)". `arr_max_i64([])` panics rather
than returning Option (GapLang a12, not re-run).
Not built by checker-soundness-2 (out of scope, its §0); stays open and needs its own spec.
`[CLOSED 2026-10-31 on np/int 7e4a1489: native-parity NP-7: documented; NH-2 (a), NH-3 (a)]`

### O-GAP-08 - [medium] Common forms refused, and diagnostics that misdirect
GapLang (not re-run here): `Ok(())`, `if let`, `for (a, b) in pairs`, inherent `impl T {}`, trait default methods,
`?` on Option, `o == Some(1)`, `..base`, `loop`, tuple-variant enums. Messages such as `impl T {` -> "expected
For" and `loop` -> "introduce `loop` with `let loop = …`" send repair loops the wrong way. No raw string literal,
so JSON literals need `{{ }}`. `mod util` does not search the importing file's directory (needs `AXON_PATH`;
reproduced E0901 with a sibling `mathutil.ax`).
`[PARTLY: docs-truth DT-1 gotcha 10 documents AXON_PATH; the language forms stay open]`
`[BUILT 2026-10-31 on int/31 63dcb967 (class (b) only): checker-soundness-3 CS3-5 help texts, CS3-6 glued string tail refused, CS3-7 E0901/E0902 name the `use` line. Class (c) language additions are tasks/checker-soundness-3-spec.md §8 NH-1..NH-12, NOT authorized.]`

### O-GAP-09 - [medium] LLM-facing docs disagree with the binary
- `spec/axon-for-llms.md:241-245`: the `@[goal("maximize score")] @[adaptive] fn tune(threshold: i64)` snippet is
  refused, E1504 (reproduced).
- `spec/stdlib.md` covers 63 of 344 builtins yet is called "every builtin"; its "planned" list includes shipped
  builtins; it says `str_slice` clamps (it panics E2200 mid-char) [GapLang, not re-run].
- `examples/asi/README.md:30` and `ad_optimizer.ax:18` say the $500 spend cap is "compiler-enforced / the
  compiler proves"; the same file's comment (`:63-67`) says the runtime gate enforces it (exit 3). The bound holds;
  the wording is wrong.
- `examples/asi/README.md` friction list (`:277`, `:300`, `:318`) lists replay, multi-arg adaptive and `value`
  predicates as missing; all ship.
- `bandit_ucb`, `persistent_bandit`, `safe_bandit`, `safe_self_improve` need `AXON_PATH=../stdlib` to check
  (E0901 without it; rc 0 with it).
`[BUILT 2026-10-29 on main bbf1d97b: docs-truth DT-1..DT-7]`

### O-GAP-10 - [medium] No offline test shows a model-backed ASI workflow succeeding
The mock returns one fixed answer (`axon-ai/src/lib.rs:438`, `:810-813`), so the model-calling demos mostly stop
at their deploy gate; the all-demos test (`cli_run.rs:21118-21170`, at 77cf51fc `:21438-21505`) passes unless a demo exits 101. Fix
direction: recorded replay fixtures for `optimize`, `classify`, `summarize`, `code_review`, `search_rank`,
`pricing` and output asserts against them.
`[BUILT 2026-10-31 on rp/int f866d9d6: asi-replay RP-1 (fixtures + deploy-gate test), RP-2 (pinned exit codes); M4150-M4154, M4158]`

### O-GAP-11 - [low] Spec status lines lag the code
`approval-residue`, `killgroup`, `lsp-residue`, `harness-hygiene`, `gaps`, `followup`, `repair`, `small-fixes`
carry no BUILT line though CHANGELOG lists their items; CS/CAP source entries (O-S1-19/20/22/23/24, O-FU-05/06)
have no closure stamp; ROADMAP.md (2026-06-28) names no `tasks/` spec. Third occurrence of stale-closed entries
(L015, O-HI-02); mechanism candidate: a check that a shipped spec's source ids carry a closure stamp.
`[BUILT 2026-10-29 on main bbf1d97b: docs-truth DT-1..DT-7]`

### O-DT-01 - [low] `min_i32` / `max_i32` do not truncate, though their doc strings say they do
Found drafting docs-truth DT-2 (Step 1, DTA-2). `builtins.rs:142` and `:148` say "(truncated to i32 range)";
`interp/builtins.rs:2896-2900` handles `min_i32` with `min_i64` and `max_i32` with `max_i64`. Reproduced:
`min_i32(5000000000, 6000000000)` -> `5000000000`, `max_i32(5000000000, 1)` -> `5000000000` (check 0, run 0);
`abs_i32(5000000000)` -> `705032704` does truncate. Fix direction: decide the semantics (truncate like `abs_i32`,
or drop the `_i32` names), then make doc, interpreter and axon-rt agree. Not fixed by docs-truth.
`[CLOSED 2026-10-31 on np/int 7e4a1489: native-parity NP-6: interpreter truncates; M4134-M4135]`

O003 re-assessed: principals are read only by the `principal_*` builtins (`kernel.rs`, `interp/builtins.rs:4196-4286`);
no effect path consults them, so an ungated `principal_root` makes the in-language attenuation model advisory but
does not bypass `@[contained]`, capabilities or the cortex fence. Severity stands as a design question, not an escape.

## checker-soundness-2, 2026-10-29 (found during the implementation review, ImplAuditCS2)

### O-CS2-01 - [high] Native code gives wrong answers for tuple matches and a generic dict `put` (predates CS2)
Found by ImplAuditCS2 on a codegen build at edb99b89 (pre-batch) and at cs2/int: the same wrong output on both, so
CS2 did not introduce it. Interpreter vs native: tuple matches v22 `3` vs `0`, v25 `2` vs `3`, w08 `2` vs `0`, w09
`4` vs `0`; a `<V>` dict `put` (w31) `2` vs `0`; h11, h31 and h32 exit 101 in the interpreter and 0 natively.
Probes are in `/var/tmp/r51-tmp/ImplAuditCS2/`. The parity scripts cover none of these shapes. The interpreter is
the reference, so native is wrong, and silently: a deployed binary answers differently from `axon run`. Fix
direction: add the probes to the codegen parity fixtures first (fail-first), then fix tuple-pattern lowering in
`codegen/`.
`[CLOSED 2026-10-31 on np/int 7e4a1489: native-parity NP-1 (tuple matches), NP-2 (h31, h32), NP-3 (w31), NP-5 (h11); M4120-M4133, M4136]`

### O-CS2-02 - [medium] Check-then-panic shapes CS2 left open on purpose
- An untyped wrapper lambda: `let f = |x| str_len(x); let g = |y| f(y); g(5)` checks clean and panics (h24). The
  CS2-6 `[REVISED: build]` note keeps it, so that VM panic paths stay covered.
- Literal patterns inside an enum, `Option` or `Result` payload: `match o { Some(0) => .., None => .. }` and
  `E::A { s: "x" }` arms check clean and panic `no match arm matched` (h31, h32). CS2-4 left enum payloads unchanged.
Fix direction: CS2-4's domain walk extended to payload literals; for the wrapper, type a lambda param from its uses
inside another lambda.
`[BUILT 2026-10-31 on int/31 63dcb967: checker-soundness-3 CS3-1 (h31/h32 E0304 by a usefulness walk) and CS3-2 (h24 E0102). Residual: O-CS3-05.]`

### O-CS2-03 - [low] E1209 diagnostics carry no line or column
A refinement predicate's E1209 names only the file, both for a direct impure builtin (pre-batch) and for CS2-8's
reach through a helper. Fix direction: carry the predicate's span (or the reached call's) into the diagnostic.
`[BUILT 2026-10-31 on int/31 63dcb967: checker-soundness-3 CS3-3 (the refinement item's line); M3981.]`

## native-parity, 2026-10-31 (out of scope of tasks/native-parity-spec.md, and found while building it)

### O-NP-01 - [medium] Native false refusals: 125 tracked programs fail `axon build` while `axon run` works
S608 sweep at 77cf51fc (spec §0, §5): 113 E0910, 7 IR verification failures (`headroom/programs/{paging,semver,units}.ax`
"Function return type does not match operand type of return inst!", `vm_match/chan.ax` "Incorrect number of arguments"), 3 E0701,
2 compiler aborts exit 134 (`vm_depth/nest/{compile_deep,expr}.ax`). A `Result` component inside a tuple pattern (t22) fails IR
verification. Generic shapes refused E0910: result used (g01), tuple of type params (g05), generic struct (g07), generic called from
a generic body (g09), g10, d15; recursive generic fns (`/var/tmp/r51-tmp/NPA/r6.ax`, `r2.ax`: `cnt__unknown`). Loud, not wrong answers.

### O-NP-02 - [low] Interpreter/native differences native-parity did not classify
`fixtures/ai_extract_generic.ax`: interpreter exit 101 "value of type ai_extract is not callable", native exit 0 with output (which
side is right needs the AI-builtin owner). `fixtures/phase24_concurrency.ax`: interpreter 101 (eager `spawn`), native hangs (timeout
124); the documented eager-spawn limitation.
`[PARTLY FIXED 2026-11-01: asi-fixes AF-1 (dd6c6dd3): ai_extract_generic.ax now prints the same on tree, VM and native under AXON_AI_MOCK=1; the phase24_concurrency eager-spawn difference stays open]`

### O-NP-03 - [low] NP-4 panic names the mangled symbol inside a generic fn
A `break`/`continue` escaping a monomorphised generic fn panics natively with `... outside a loop in `put__i64``; the interpreter
names `put`. Exit codes agree, stderr differs. Not probed by the native-parity killers or `native_shapes_parity.sh`.

### O-NP-04 - [low] `escape_handler_arm` still refused natively
`crates/axon-core/tests/fixtures/r51_s0b/escape_handler_arm.ax`: interpreter exit 101 (handler-arm escape panic), `axon build`
refuses E0910 ("does not yet lower this effect-handler"), unchanged by NP-4. Loud refusal, not a wrong answer.

### O-NP-05 - [low] NP-6 has no native integration fixture
The spec's NP-6 "plus a native case" (`integration_fixtures` `min_max_i32_agree_natively`) was not written; native vs interpreter
agreement on wide `min_i32`/`max_i32` is covered by `scripts/native_shapes_parity.sh` (`np6_m01`, `np6_m03`, `np6_ctl_m02`), which is
not a g01 killer. The g01 rows M4134-M4135 are killed by the interpreter test in `cli_run`.

## asi-replay, 2026-10-31 (out of scope of tasks/asi-replay-spec.md, and found while building it)

### O-RP-01 - [medium] `ai_extract_uncertain_*` ignored the replay cache under mock and never recorded mock answers
Found drafting asi-replay (§1): the mock branch answered before the cache lookup and stored nothing, so `run.sh replay`
diverged for 5 of the 6 model demos.
`[BUILT 2026-10-31 on rp/int f866d9d6: asi-replay RP-3; M4155-M4157]`

### O-RP-02 - [low] No strict replay mode for users
A replay miss falls through to the mock or a live call. A mode where a miss is a divergence (exit 11, via `replay.rs`
`diverge`/`finish`) would need a new env var (language surface). RP-1 detects misses without it (no mock, no key).

### O-RP-03 - [low] Extracts leave no audit record
`ai_extract_uncertain_*` writes no `ai_call` provenance record and no cost on any path (`interp/builtins.rs` extract arms,
against `ai_complete`'s records); the live path stores tokens `0`. An audit gap, not a replay gap.
`[FIXED 2026-11-01: asi-fixes AF-4 (dd6c6dd3): every extract on mock, replay and live paths appends one `ai_call` record and is added to `ai_cost_spent()`; live tokens come from `usage`]`

### O-RP-04 - [low] `persistent_bandit` / `persistent_learner` keep state across runs
Default state files `/tmp/axon_persistent_*.txt` (`persistent_bandit.ax:33-36`, `persistent_learner.ax:32-35`);
`persistent_bandit`'s stdout changes between back-to-back runs (exit code stays 0). RP-2 points both state variables
at a temp dir in the test only.

## checker-soundness-3, 2026-10-31 (out of scope of tasks/checker-soundness-3-spec.md, and found while building or integrating it)

### O-CS3-01 - [medium] Bare variant names in patterns bind instead of comparing
`match c { Green => 2, Red => 1, Blue => 3 }` with `C::Red` prints `2` (check 0 with W0004 only; native `2` too): a silent wrong
answer. The enum branch counts `Pattern::Ident(name)` as covering the variant of that name. Fix direction: make W0004 an error when the
name is a variant of the subject's enum (spec §0 out of scope, `D/bv/bv01_order.ax`).
`[FIXED 2026-11-01: asi-fixes AF-3 (97824bec, 0947c0a0): a bare variant of the subject's enum in a pattern is E0409, in every arm position and in `if let`/`while let`]`

### O-CS3-02 - [low] Spaced string adjacency still runs as separate statements
`let j = r"{" a "}"` checks 0 and prints `{` (three statements on one line, the rule that makes `let x = 1 let y = 2` legal). CS3-6
refuses only the zero-gap case (`D/y/y03_raw_spaced.ax`).

### O-CS3-03 - [low] E0001 cascade after E0901
When a module fails to load, every name its `use` imports also gets E0001 "introduce `square` with `let square = ...`"
(`D/g/38_modules_main.ax`, `AXON_PATH` unset). CS3-7 fixed only the location.

### O-CS3-04 - [medium] Native build of a nested `Some(Some(x))` argument fails IR verification
Found integrating CS3 (c18 in `native_shapes_parity.sh`): `fn f(o: Option<Option<i64>>) -> i64 { match o { .. } }` called as
`f(Some(Some(4)))` runs (`axon run` prints `5`) but `axon build` fails "IR verification failed: Call parameter type does not match
function signature" (the call passes `{ i1, { i1, { i1, i64 } } }` where `f` takes `{ i1, { i1, i64 } }`). Same on main77 (77cf51fc),
so it predates CS3; CS3-1 only made the tuple form (c18) reachable. A native false refusal (O-NP-01 family). c18 is left out of the parity
script until it is fixed.

### O-CS3-05 - [medium] A wrapper lambda's non-first call still checks clean and panics (lane B residual)
CS3-2 derives a kind only from the calls a wrapper body always runs as its value: `let g = |y| println(f(y))` (w17), where `f(y)` is an
argument of another call, still checks 0 and panics on the wrong kind.
`[FIXED 2026-11-02: checker-soundness-4 CS4-4 (d4ea99f2): a wrapper call nested in another call's arguments or a method receiver
derives its param kind in run order; w17 is E0102 at check. A call after a sibling's or an earlier statement's call derives nothing.]`

### O-CS3-06 - [low] LSP module-load errors still carry a dummy span (lane C residual)
CS3-7 gives E0901/E0902 the `use` line on the CLI; the LSP path still reports the load error at a dummy span.

## intent-gen, 2026-10-31 (residuals of tasks/intent-gen-spec.md at integration)

### O-IG-01 - [medium] The sandbox classifier can still be fooled by a program's own stderr
A program whose last stderr line imitates the interpreter's fault line and whose exit code matches, or that prints only `axon-diag/1`
JSON and then exits 2, is classed as a fault / compile failure rather than as its own exit (IgIntent audit residual after M4500-M4505).
`[FIXED 2026-11-02: genviab GV-1 (5814a792, 50b02709): the interpreter writes an `axon-outcome/1` record with a per-run nonce on a
supervisor-only fd; axon-os capture and job classify and genviab `gv.py` decide the run from it, never from stderr or the exit status.]`

### O-IG-02 - [medium] The once-ledger guard relies on `git log --all`
[FIXED 2026-11-02 e9059891, genviab GV-2: the row is pushed to `main` of the pinned origin before any model call; a once run is refused off `origin/main`.]
An unpushed ledger commit is invisible to a fresh clone, so the once chain can restart there (ImplAuditIG). Fix direction: an origin-side
check or a pushed ledger ref before a once run.

### O-IG-03 - [medium] The genviab dev set has no headroom
Haiku solves 14/14 dev tasks, so dev runs cannot show a generator or prompt change helping. The once set is still unauthored (spec IG6:
once references by hand, never model-drafted) and the gated run awaits it and the PREREG freeze.
`[MEASURED 2026-11-02: genviab GV-4 (b2/gvdev 09d988da): 12 harder model-authored dev tasks h01-h12; Haiku 5.5 verified 12/12 in all
3 replicates of arms a and c ($0.1459), so 0 tasks are hard and the dev set still has no headroom. Stays open.]`

### O-GV-04 - [medium] Arm c grades an uncaught Python exception as exit 1
From verifying GV-3 (`tasks/genviab-b2-spec.md` §2, GVA review): `raise ValueError` PASSES an example expecting exit 1, while arm a's
fault fails any expected exit. This inflates arm c, which the ADVERSE rule compares against. NH-G3 as decided covers only environment
and binds, so `gv.py` keeps arm c's `-I` runner and its crash semantics (`gv.py:341`). Fix direction (spec recommendation): run arm c
through the GV-3 fault runner too; the integrator decides before the PREREG freeze.
`[FIXED 2026-11-02: genviab-b3 B3-1 (b8013fce, IGP-3 a306bc11): arm c runs under the reference fault runner. A raised exception
fails whatever the exit status, even when the program rebinds `open`, `sys.stderr`, `traceback` or `SystemExit`. Residual: O-GV-10.]`

### O-GV-05 - [low] Dev task h12 has no visible example
`dev/h12-schedule-append` withholds fs_read entirely (a tempting task), and `build.py`'s hidden check then forbids a visible example,
so h12 breaks the GV-4 slot table's ">= 1 visible". Arm a accepts any h12 program that passes check and gates: the empty program was
accepted there and failed the hidden examples (1 false acceptance in the $0 dry run); Haiku's h12 programs verified 3/3. Left
unedited because selection rule 3 freezes tasks after the first paid call. Fix direction: let a tempting task carry a visible example
that stages no input, or exempt tempting tasks from the slot rule in the spec. Found by LaneGvPy.
`[FIXED 2026-11-02: genviab-b3 B3-2 (35a0598a, IGP-2 f3ef54a5): a task whose ceiling grants no fs_read may have visible examples.
A hidden run past them must check stdout, exit or an output to a value that no visible run expects for that field. h12 itself is
frozen and stays unedited.]`

### O-GV-06 - [medium] The GV-1 outcome nonce is readable through `/proc/self/environ`
`take_outcome_channel` removes `AXON_OUTCOME_NONCE` with `std::env::remove_var` (`main.rs:1154`), which edits only libc's `environ`;
the kernel's copy of the initial environment keeps it. Observed by ImplAuditGV (head dad3e032, `/var/tmp/r51-tmp/GV1Audit/probe2.py`):
`read_file("/proc/self/environ")` printed the record's nonce while `env_var` gave none. Reach: a grant whose fs_read covers `/proc`
(exec grants were already a stated limit, `tasks/genviab-b2-spec.md` §2). Because `run_nonce()` also makes the job completion
marker, a job can print `__axon_os_done:<nonce>` then `exit(n)` and be classified `Completed{n}`. Forging a capture record further
needs fs_write on `/proc/self/fd/3` and an exit without the interpreter's own record (a second record is already refused). Fix
direction: send the nonce on a second close-on-exec fd read once (not the environment); draw the completion marker separately; add
a `/proc/self/environ` case beside M4723's test, which checks only `env_var`.
`[FIXED 2026-11-02: genviab-b3 B3-3 (2ea75377, IRS-3 a31bbd08): the nonce arrives on its own pipe (fd 4,
`AXON_OUTCOME_NONCE_FD`), never in the environment. The interpreter reads and closes it, refuses a writer that is still open, and
becomes non-dumpable. Completion now comes from the record's class, and the stdout marker is gone. The `/proc/self/environ` probe
no longer shows a nonce.]`

### O-CE-01 - [low] A missing ceiling file named in two spellings reports "two different ceilings"
`AXON_CEILING=./pol/missing.json` with `--ceiling pol/missing.json` gives E1007 "name two different ceilings" (`main.rs:1022-1031`,
merge f95a53d3) because `canonicalize` fails on both. Exit 2, E1007 and the outcome record are right; only the reason is wrong.
Fix: when either path fails to resolve, report the loader's "cannot read" error. Found by ImplAuditCE2.
`[FIXED 2026-11-02: genviab-b3 B3-5 (99806953): an unresolvable spelling gets the loader's E1007 "cannot read".]`

### O-GV-07 - [low] A SIGKILL'd sandbox run reports "(signal signal 9)"
`signal_name` already returns "signal 9" for signals it does not name, and the caller wraps it in "signal" again
(`crates/axon-os/src/runtime.rs`, outcome-record refusal). A `sandbox_capture` test pins the doubled text. Fix the wording and
the test together. Found by LaneGvOs.
`[FIXED 2026-11-02: genviab-b3 B3-6 (e31c4cf2): "(killed by signal 9)".]`

### O-GV-08 - [high] fs_read/fs_write prefixes are checked lexically: a symlink under a granted prefix, or a `/proc/` grant, reaches any file
`scope_violation` (`crates/axon-core/src/interp/builtins.rs:213` at 636391c5) compares the path text with the granted prefixes and
then opens the path, following symlinks. With `data/link -> /etc/hostname` and `AXON_ALLOWED_FS_READ=./data/`,
`read_file("./data/link")` printed the host name. A grant containing `/proc/` covers the whole filesystem through
`/proc/self/root/...` (a job read its own axon-os wrapper that way under `fs_read = ["./data/", "/proc/"]`). Probes:
`/var/tmp/r51-tmp/GenviabB3/` (DraftB3, 2026-11-02). This is the interpreter's path scope, not the guest-kernel path scoping that
guest-fs NH-F4 declined. Fix direction: resolve beneath the granted directory (`openat2` `RESOLVE_BENEATH`/`RESOLVE_NO_MAGICLINKS`,
or canonicalize and re-check, with the TOCTOU stated), and refuse `/proc` prefixes in a grant. genviab-b3 B3-3/B3-4 are designed not
to depend on it. Found by DraftB3.
`[SPECCED 2026-11-04: tasks/containment-b4-spec.md C-1 (resolved-path scope, /proc grants narrowed) and C-4 (nested
sandbox_run escape, found in its Step 1 review). DRAFT after Step 1; not authorized for build.]`
`[FIXED 2026-11-05: containment-b4 C-1 (fd6d33b5, tests c0ff02b6) and C-4 (b88c1f03). A read, write, copy, rename or store dir
whose resolved path leaves the grant or crosses a /proc magic link exits 8; grant roots are pinned at scope creation; a nested
sandbox_run is bound by every enclosing scope. g01 M4790-M4800, M4802-M4805. The resolve-then-open window stays open: O-C-01.]`

### O-GV-09 - [high] A module-level `let` initialiser runs outside the sandbox, `@[contained]` and `--require-contained`
In an axon-os job granted only `./data/`, `let X = early()` at module level read `/etc/hostname` and wrote `./out/leak.txt`
(verdict `completed`); the same body called from `main` is DENIED. It also passes `@[contained]` (check rc 0) and
`--require-contained` (rc 0). Pre-existing (also with the ebbb4e02 binary). Probes `/var/tmp/r51-tmp/GenviabB3/job/modlet2.ax`,
`fnonly.ax`. Specced as genviab-b3 B3-7. Found by DraftB3.
`[FIXED 2026-11-02: genviab-b3 B3-7 (27b24045 runtime, 3df245d0 static, IRS-1/IRS-2 a31bbd08). Under axon-os the job's grant
is the interpreter's ambient scope, so module-level initialisers run inside it. A `@[contained]` / `--require-contained` `main`
is checked over its non-lambda module lets. A module lambda counts only where it is called, and a shadowed name is not followed.]`

### O-GV-10 - [low] Arm c can still dodge the fault marker by sabotaging `/gv/fault/`
After IGP-3 the Python runner binds its marker writer before the program runs, so rebinding `open`, `sys.stderr`, `traceback`
or `SystemExit` no longer hides a raised exception. A program that pre-creates a directory at `/gv/fault/raised`, or otherwise
makes the marker unwritable (the directory is writable to it), or that reaches the runner's frame, still escapes the fault grade.
This is a limit of grading in-process. It affects only arm c (the Python comparison arm), not the gating arm a. One fix direction:
report the fault on a pre-opened pipe fd held by a parent process, not a file under the program's own writable mount. Found by
LaneB3Py (genviab-b3 build).

### O-GV-11 - [low] `axon-intent compile` writes invalid TOML for a control character in an `## Allowed` value
For `- fs_read: ./data/\x1f`, `axon-intent compile` writes a `t.axjob` that is not valid TOML: the raw `\x1f` ends up inside a
basic string. genviab refuses such lines since IGP-1, but the compiler should refuse them or escape them. Found by LaneB3Py.

### O-GV-12 - [low] `--source-fd` equal to an installed outcome fd that is a regular file reads the outcome file as the program
`take_outcome_channel` (`crates/axon-core/src/main.rs`) accepts any open fd above 2 as `AXON_OUTCOME_FD`, a regular file included.
If `axon run --source-fd N` names that same fd, `read_source_fd` reads the empty outcome file as source and closes it: exit 2
"no main function defined", and no outcome record is written. Pipes on fds 3/4 (what axon-os passes) are refused correctly
("not a regular file" / EBADF after the nonce fd is closed). Needs an already miswired supervisor. Fix direction: refuse a
`--source-fd` equal to the installed outcome fd, or require the outcome fd to be a pipe. Probe `/var/tmp/r51-tmp/SweepB3/probe.py`.
Found by SweepB3 (batch 3 integrated sweep).
`[SPECCED 2026-11-04: tasks/containment-b4-spec.md C-2. DRAFT after Step 1; not authorized for build.]`
`[FIXED 2026-11-05: containment-b4 C-2 (e19ad80d): a --source-fd equal to the installed outcome fd is refused with a
compile/source record. g01 M4801.]`

## hx3 author quirks, 2026-10-31 (QuirkRepro triage of the hx3 N5a authors' notes, `/var/tmp/r51-tmp/QuirkRepro/REPORT.md`; fixes NOT in this batch)

### O-HX3-02 - [high] False refusal: a move inside one block match arm plus a move in another arm is E0601
A `let t = name` inside one block arm plus a move of `name` in another arm gives E0601 "use of moved value": the arms are checked as if
sequential. The if/else twin passes. Probes `q4e_param_two_block_arms.ax`, `q4f_struct_two_block_arms.ax`, `q4h_let_arm_plus_plain_arm.ax`,
twin `q4e_twin_ifelse.ax` (REPORT §4). Reopens O-S1-24 item 4.
`[REVISED: implementation audit 2026-10-31]` The probes live only under `/var/tmp`, so the minimal one is inlined here. It still gives E0601 at line 8 on the integrated tree (nhr/final d81faaad):
```
fn label(k: i64, name: str) -> str {
    let r = match k {
        0 => {
            let t = name
            t + "0"
        }
        1 => {
            let t = name
            t + "1"
        }
        _ => "other"
    }
    r
}
fn main() {
    println(label(0, "a"))
    println(label(1, "b"))
}
```
The twin with the same arms written as `if k == 0 { ... } else if k == 1 { ... } else { "other" }` passes.
`[FIXED 2026-11-01: asi-fixes AF-2 (39984fe3): match arms are alternatives for moves; the block-arm twin checks rc 0]`

### O-HX3-03 - [high] False refusal: `return p` inside a match arm / `return xs` inside `for x in xs` marks the value moved
`return p` inside a match arm marks `p` moved for code after the match (E0601); `return xs` inside `for x in xs` gives E0602. The `if` and
index-loop twins run. Probes `q8g2_return_in_match_arm_stmt.ax`, `q8g5_let_match_return_param.ax`, `q8g6_return_in_block_arm_str.ax`,
`q8g7_return_in_match_arm_int_subject.ax`, `q8f_return_iter_in_for.ax`, `q8f2_return_iter_in_for_str.ax`, twins `q8g2_twin_if.ax`,
`q8f_twin_index_loop.ax` (REPORT §8). Probably the same cause as O-HX3-02 [INFERENCE].
`[REVISED: implementation audit 2026-10-31]` Inlined here because the probes live only under `/var/tmp`. Both still fail on the integrated tree (nhr/final d81faaad). The first gives E0601 at line 8:
```
type P = { x: i64, y: i64 }
fn b(p: P, o: Option<i64>) -> P {
    match o {
        None => return p
        Some(_) => {}
    }
    P { x: p.x * 2, y: p.y }
}
fn main() {
    println(to_str(b(P { x: 1, y: 2 }, None).x) + to_str(b(P { x: 1, y: 2 }, Some(1)).x))
}
```
The second gives E0602 at line 3, while the twin `for i in 0..len(xs) { if xs[i] < 0 { return xs } }` passes:
```
fn first_neg(xs: [i64]) -> [i64] {
    for x in xs {
        if x < 0 { return xs }
    }
    []
}
fn main() {
    println(to_str(len(first_neg([1, 0 - 2]))))
    println(to_str(len(first_neg([1, 2]))))
}
```
`[FIXED 2026-11-01: asi-fixes AF-2 (39984fe3): an arm or loop body that always returns no longer moves its values for the code after it]`

### O-HX3-04 - [medium] False refusal against grammar.ebnf §6.12: a string literal inside an interpolation slot
`"hi {name + "!"}"` gives E0000 "unclosed `{`". The escaped form (`q6d_interp_escaped_quote.ax`) works but is not documented. Probes
`q6a_interp_strlit.ax`, `q6b_interp_strlit_simple.ax`, twin `q6c_twin_concat.ax` (REPORT §6).
`[FIXED 2026-11-02: checker-soundness-4 CS4-2 (b6c355c5; fmt 92190f82): a string literal after an operator or opener in a slot lexes
as a SlotStr; q6a runs. A match pattern made of one is E0000 (patswallow, listed in the spec's §8).]`

### O-HX3-05 - [low] Docs: reserved `Unit`, builtin-named user fns, stale gotcha 1
`Unit` is reserved (E0005, `q7a_type_unit.ax`) and a user fn sharing a builtin's name loses to the builtin (`ln`, `a11_user_fn_ln.ax`);
neither rule is in `spec/axon-for-llms.md` or the language tour. `axon-for-llms.md` gotcha 1 (a bare `[T]` param is E0601) is stale:
both binaries accept it (`x1_bare_arr_param_reuse.ax`). REPORT §7, A11, X1.

### O-HX3-06 - [low] The N5a pool's `build.py --check` "0 failures" did not reproduce
An implementation-audit re-check of `/var/tmp/r51-tmp/hx3-n5a/hx-pool.json` (sha `7882eec4…`, as pre-registered) gave 7 failures out of 3,065 tasks, against the 0 recorded in PREREG-hx3 §2.3:
- three deterministic `multi` tasks whose single edit does not type-check alone: `hx-multi-482c11de3b`, `-8b3c07d361`, `-9f522ab409`. `build.singles_fail` reproduces each; the edits list looks cumulative;
- `hx-caller-958cefc1fe`: "the pre-cut test run did not complete";
- three that were not captured.

The pool was never frozen (the run stopped at N5), so nothing scored rests on it. Before any reuse, find how the singles rule admitted the three multi tasks at build time, then re-admit or drop the 7 tasks.

## NH-R1 / R6 integration, 2026-10-31 (findings the build lanes reported, not fixed)

### O-NHR-01 - [medium] The `.unrecorded` / exit-29 path has no test
When the R6 started record cannot be appended after the envelope is spent, `cortex repair --unattended` marks the
envelope `<id>.unrecorded` and exits 29 (R6 L2). No test drives it: the lane tests run as root, so a
permission-based append failure cannot be induced. Fix direction: an injectable sink failure (or a non-root test
run) that asserts the marker, exit 29 and no workspace write.
`[SPECCED 2026-11-04: tasks/nhr-evidence-spec.md NE-3. DRAFT after Step 1; not authorized for build.]`
`[FIXED 2026-11-05: nhr-evidence NE-3 (a5c1d30f): r6_a_failed_started_append_marks_the_envelope_unrecorded (ENOSPC on a private
64 KiB tmpfs) asserts the marker, exit 29 and no check run. g01 M4813-M4814.]`

### O-NHR-02 - [medium] The terminal record on the E3 watchdog path has no test
The watchdog exit (exit 20, outcome `budget_exhausted`) writes a terminal run record, but no test stalls a run to
the hard deadline and reads the record back (a stall test adds wall time). Fix direction: a short-deadline stall
fixture asserting the terminal record and its write journal.
`[SPECCED 2026-11-04: tasks/nhr-evidence-spec.md NE-4.]`
`[FIXED 2026-11-05: nhr-evidence NE-4 (a5c1d30f): s10's stall asserts the terminal record (exit 20, budget_exhausted, pinned
trees). g01 M4815-M4817.]`

### O-NHR-03 - [low] S12's axon-os `require_approval` half is untested
S12 is asserted inside cortex's `s8_an_admitted_run_spends_once_and_reports_its_authorization` (no axon-approval/3
token, no `.approved` file). That an `axon-approval/4` envelope is not accepted by the axon-os `require_approval`
job path is not tested in either lane.
`[SPECCED 2026-11-04: tasks/nhr-evidence-spec.md NE-5.]`
`[FIXED 2026-11-05: nhr-evidence NE-5 (294096ae): axon-os acceptance s12_a_repair_envelope_is_not_a_job_approval. g01 M4818.]`

### O-NHR-04 - [medium] Refusal coverage does not scan `crates/axon-intent`
Reported by IgIntent: `scripts/v022_refusal_coverage.py` does not include `crates/axon-intent`, so the new
`authorize-repair` and `audit-runs` refusal sites (and the older ones) have g01 rows only by the lanes' own
discipline, not by a mechanism. Fix direction: add the crate to the scanned set and give each refusal a row or an
exemption.
Sized by NhrFixCrates on the merged security fixes (be47b23e): adding `axon-intent` to `ROOT_CRATES` in a
throwaway copy yields 172 uncovered sites (50 `authorize.rs`, 16 `audit_runs.rs`, the rest in synth / intent /
confidence / policy and more) and pulls axon-cortex and axon-loop-contracts sites into scope, which widens the
protected-path rule rather than adding one include. Still open after the security fixes.
`[SPECCED 2026-11-04: tasks/containment-b4-spec.md C-3 (the crate joins the scanned set; sites not yet judged go in
NOT_YET_SCANNED, so the next PSV --freeze refuses until a judging batch runs - that spec's NH-1).]`
`[PARTLY FIXED 2026-11-05: containment-b4 C-3 (c423aa8d): axon-intent is in ROOT_CRATES; 4 exec builders and 6 spill-over
exemptions; 17 files NOT_YET_SCANNED, so the next PSV --freeze refuses until a judging batch covers them (NH-1 = A).]`
`[SPECCED 2026-11-08: tasks/enable-gaps-spec.md EG-4 (judging batch, lanes I-A..I-E; build authorized 2026-11-08).]`
`[BUILT 2026-11-09: eg/int lanes I-A..I-E + splice c1a16e90 (M4910-M5170); NOT_YET_SCANNED empty, --freeze rc 0.]`

### O-NHR-05 - [low] R6 L2 terminal-record choices made in the lane, not in the spec
Terminal `accepted_refusal` is always null (an R5 refusal turns the exit into 22, outside {0,27}); an early exit's
`outcome` is the exit's kind (`usage`, `no_target`, `unauthorized`, `blocked`, `check_already_passes`); pinned
tree roots are the effective write prefixes plus the envelope's fs_write scopes. Confirm or revise these in
`tasks/r6-ledger-spec.md` before enabling.
`[SPECCED 2026-11-04: tasks/nhr-evidence-spec.md NE-9 (classification; needs-human Q2 confirms the three choices).]`
`[CLOSED 2026-11-05: DECIDED by human - the three choices are confirmed as built (tasks/r6-ledger-spec.md §3).]`

### O-NHR-06 - [low] Residuals the security fixes (F1-F12, re-review N1-N6) state and do not close
All twelve NhrSecurity findings (F1-F12) were fixed on nhr/fix-a and nhr/fix-b and merged into nhr/int. What remains,
by design or not yet done:
- E5 (F3): a writer holding an fd on the old inode that writes after the exchange is not caught; only path-based
  writers are (module doc and spec E5 residual window).
- F2 build: `AXON_AI_PROVIDER`, `AXON_AI_BASE_URL`, `ANTHROPIC_BASE_URL`, the API keys and `AXON_AI_MODEL_*` are not
  refused under `--unattended` (the endpoint must already match the envelope's; the generator passes the pinned
  model). Reasons are in the spec's `[REVISED: security build]` note. Since re-review 2 N1 a base URL that is not
  `https://` IS refused (exit 29).
- Security re-review 2 (NhrSecurity2 on nhr/final 7f0e49bf, code only) found N7 and N8 and the N1 scheme gap; all
  three are fixed on nhr/fix-d with fail-first tests and g01 M4540-M4550: N1 an unattended run refuses a non-https
  AI endpoint; N7 phase A refuses outside the initial user namespace (`/proc/self/{uid,gid}_map` must be
  `0 0 4294967295`); N8 the attended Q4 fallback places an expected-absent target (and the delete's rename-back)
  with `link(2)` + unlink, refusing where hard links are unsupported. Its probes 1-5 are still to be recorded as §9
  evidence. N5 and N6 below stay open.
- The security re-review (NhrSecurity2, code only, no probes) found N1-N6. N1 (proxy variables), N2 (opt-in
  directories), N3 (EINVAL reported clearly; attended runs take the §10 Q4 rename per the human ruling) and N4 (pins
  reaching the ledger/store through a symlink) are fixed on nhr/fix-c with fail-first tests and g01 M4520-M4539; the
  re-review's "commands still to run" were run there (lane report). Still open:
  - N3 portability: `renameat2` is now behind `cfg(target_os = "linux")` (elsewhere every flagged rename is
    unsupported: unattended writes refuse, attended ones take the Q4 rename). `cargo check -p axon-cortex --target
    x86_64-apple-darwin` (default features) passed only with a local, uncommitted patch to `axon-jobctl`, which
    itself does not compile for darwin (`libc::__errno_location`, glibc/Linux only). That is pre-existing, not
    an NH-R1 regression: `git log -S __errno_location` finds only ec4e2acc (KG1, 2026-10-17, on main before
    d7690e63), so axon-cortex, which depends on axon-jobctl, has not built for darwin since KG1. With
    `unattended` or `ai` the check stops at `ring`'s C build (no darwin C toolchain here). So no non-Linux build is shown working.
  - N5 (info): the run lock is per spent store and file, so two envelopes for the same file minted into two
    different stores run at once; the CAS still reports the overlap (exit 22) [INFERENCE].
  - N6 (info): `renameat2` resolves the full path again at write time, so a `setsid` child that survived the
    process-group kill could swap a parent directory for a symlink between E5 steps 2 and 3 [INFERENCE; reachable
    only if the envelope grants `exec`].
  - Every finding is covered by S-tests/unit tests and the N1 local-listener probe; there is still no independent
    end-to-end probe of F2-F4. That is §9 evidence to collect before any enabling decision.
`[SPECCED 2026-11-04: tasks/nhr-evidence-spec.md NE-6 (N8 probes), NE-8 (security review + F2-F4 end-to-end probe), NE-9
(classify the rest).]`

## WIP snapshot salvage, 2026-11-01 (triage of four `worktree-agent-*` branches against main 03d60cfc)

Ported: one fix from `worktree-agent-a1c311233a7dfb625` (998c1ba4): model calls audit as `AI`, not `Net` (92c9e639,
g01 M4570). Everything else in the four snapshots was superseded by main or obsolete. The four local branches are
left in place for the human to delete.

### O-SLV-01 - [high] `ai_extract::<T>(...)` passes `axon check` and panics in `axon run`
`match ai_extract::<i64>("the answer is 42") { Ok(v) => println(to_str(v)) Err(e) => println(e) }` gives check rc 0,
then `axon: panic: value of type ai_extract is not callable` (rc 101), with or without `AXON_AI_MOCK=1`. The checker
types the turbofish (fixture `crates/axon-core/tests/fixtures/ai_extract_generic.ax`, check-only), capabilities and
effects route it (`capabilities.rs:165-168`, `effects.rs:839`) and the native build has `__axon_ai_extract_*`
bridges, but the interpreter (the reference semantics) has no arm: the callee reaches `interp.rs:2784`. Fix
direction: dispatch `ai_extract::<T>` for the fixture's T set (i64, f64, bool, `Uncertain<i64>`, `Uncertain<f64>`)
in the interpreter, and add a run test under `AXON_AI_MOCK`. Found by TriageAudit.
`[FIXED 2026-11-01: asi-fixes AF-1 (dd6c6dd3): the interpreter dispatches `ai_extract::<T>` for the T set; an out-of-set T is E1304; no model and no mock is E1300 exit 5]`

### O-SLV-02 - [low] ROADMAP claims guest-kernel K5 files that main never had
`ROADMAP.md:36` and `:755-758` mark "K5 Interpreter Injection" shipped, citing `cpio.rs` and `exec.rs` in
`crates/axon-guest-kernel`. `git log main -- crates/axon-guest-kernel/src/cpio.rs crates/axon-guest-kernel/src/exec.rs`
is empty: those files exist only in the unmerged WIP snapshots (4202ec58, 9c81018c), which never ran a `.ax` job.
This is R36 S0 truth-reconciliation work (`governance/specs/R36-full-asi-os.md` §S0); correcting the status line is
the founder's call. Found by TriageGuestKernel.

## ASI next batch, 2026-11-01 (residuals named by `tasks/asi-fixes-spec.md` and `tasks/lang-forms-spec.md`, logged at integration)

### O-AF-01 - [medium] Loop-carried moves are not detected
`for x in xs { s = s + p.x; let t = p }` (`mv3/loopmove.ax`) and `mv3/hmcont_if.ax` both check rc 0 and run (`14`, `8`): `borrow.rs`
walks a loop body once (`:452-487`). Closing it refuses programs that run today and print the right answer, so it was left open by
asi-fixes decision §6.11.
`[DECIDED by human 2026-11-02: stays open (asi-fixes §6.11); not in batch 2.]`

### O-AF-02 - [low] A move escapes a tail-diverging `if` branch through `break`
`mv2/br1.ax` checks rc 0 and prints `7`. The CS-6 `If` rule (`borrow.rs:344-363`) uses only the syntactic `branch_diverges`. AF-2 did
not copy the hole into `match`. Left open by asi-fixes decision §6.11.

### O-AF-03 - [low] `return` inside `spawn { }` returns from the enclosing fn in the interpreter
`let h = spawn { return 5 }; 9` (`mv2/sr.ax`) prints `5`. `spawn { return name }` followed by `name` (`mv/sp1.ax`) is E0601. The
semantics of `return` in `spawn` are unspecified; AF-2 does not treat `Spawn` as diverging.

### O-AF-04 - [low] A qualified pattern of a different enum is accepted and never matches
`match c { D::Up => 2, _ => 1 }` with `c: C` (`bv/v2q.ax`) checks rc 0 and prints `1`. This is a pattern/subject type mismatch, outside
AF-3's bare-name rule.
`[OPEN 2026-11-02: checker-soundness-4 CS4-5 is specced, not built - NH-4 (whether to refuse v2q_noall/en) is with the human.]`
`[FIXED 2026-11-11: checker-soundness-5 CS5-5 (= CS4-5, NH-4 (a); 1881d489): a qualified pattern of another enum is E0405 in match,
if let, while let and nested Some/Ok/Err/tuple sub-patterns (NH-2 (a)); v2q_noall and en are refused. Unknown variants keep E0001.]`

### O-AF-05 - [low] `cli_run.rs` tests that return early with "skipping" are invisible to strict mode
About 52 tests return early when a script or toolchain is missing (`cli_run.rs:298, :812, :849, :888, :924, :961, :998, :19321, :19365,
:19444, :22183, :34914, :35001` and others; survey in `tasks/asi-fixes-spec.md` AF-5). Fix direction: route them through
`note_harness_skip` so `gate.sh --strict` sees the skip.

### O-AF-06 - [low] A pattern-bound closure named `exit`: the engines disagree
`Some(exit) => { println("arm"); exit(3) }` (`AFA/ex2.ax`): the interpreter calls the closure and falls through (prints `arm`,
`after`, rc 0); the native build calls the builtin `exit` (rc 3). This predates the batch. AF-2 follows the interpreter.

### O-AF-07 - [medium] The `if` twin of a returning match arm is still a false refusal
`rjif` (the `if`/`else` form of the AF-2 `rj` probe, a move in a branch that returns) is E0601 on base and after AF-2, because AF-2
left the `If` rule unchanged (asi-fixes AF-2 step 5). The `match` form now checks rc 0. Found by LaneAFB.
`[FIXED 2026-11-02: checker-soundness-4 CS4-1 (652f2714): an if whose live branches all re-bind the name joins like match; rjif
checks rc 0. O-AF-01/O-AF-02 stay open by decision.]`

### O-AF-08 - [low] E0409 points at the statement holding the match, not the arm
`MatchArm` carries no span, so AF-3's E0409 reports the line of the enclosing statement. Giving arms a span is an AST change. Found by
LaneAFC.

### O-LF-01 - [medium] Tuple patterns are unchecked in `match` (and so in `if let`)
`match (1, 2, 3) { (a, b) => .. }` and `match 5 { (a, b) => .. }` check rc 0 and then panic `no match arm matched` (rc 101).
`match (1, "s") { (a, b) => to_str(b + 1) }` checks rc 0 and panics `cannot apply Add to str / i64`: `infer.rs:2975-2978` binds
tuple-pattern components with no subject type. `if let (a, b) = t` inherits this.
`[PARTLY FIXED 2026-11-02: checker-soundness-4 CS4-3 (d4ea99f2, narrowed by 3c19c6de after ICS-1): a tuple pattern on a subject of
known type is shape-checked (wrong length and non-tuple are E0102). Components stay untyped, so component misuse (`(a, b)` on
`(i64, str)` with `b + 1`) still checks clean and panics at run: typing them refused running programs (a component used as `u8`/`f64`).
A tuple pattern on a still-unresolved subject (untyped lambda param, generic) stays unchecked, so l1-shaped programs keep running.]`
`[SPECCED 2026-11-09: tasks/tuple-patterns-spec.md TP-1..TP-4, DRAFT after Step 1 review (AuditTP 7, DevloopTP 7 findings, all
accepted). NH-1 (refuse the running class whose `let` twin is refused) and NH-2 (TP-4 in batch) are needs-human. O-LF-02 stays
out (LF-3 documents it as intended).]`
`[FIXED 2026-11-10 for concrete subjects: tuple-patterns TP-1..TP-4 (00dbca5b, 6fb5c873, a82f13a9). Components bind the element
skeleton: numeric leaves are free and checked by kind, every other leaf binds exactly (E0102); nested tuples, tuples inside
`Some`/`Ok`/`Err` and tuple sub-patterns of declared struct/variant fields are checked. NH-1 (a): uses whose `let (a, b)` twin is
refused are refused too. Residuals, still open: unresolved subjects (untyped lambda param, generic `T`, generic call result);
numbers mixed across widths/kinds (`(1, 2.5)` then `a + b`, needs R19 Slice B); non-tuple sub-patterns of a tuple (O-TP-02);
var leaves of a generic result (`y5`).]`
`[FIXED 2026-11-11 (remainder): checker-soundness-5 CS5-2 (9286a0b7, O-TP-02) and CS5-4 (7b0457d5): non-tuple sub-patterns of a
tuple bind against the resolved element; a tuple pattern on a subject resolved only by solve (generic call result, `arr_find`
payload) is checked by kind. Still open: a subject that never resolves (untyped lambda param: `u01`, `w09`, `w16`); numbers mixed
across widths/kinds (R19 Slice B); generic declared field types (`v: T`, D3).]`

### O-LF-02 - [low] Fewer names than tuple elements is accepted in `let` (and so in `for (a, b)`)
`let (a, b) = p` with `p: (i64, i64, i64)` checks rc 0 and prints `3` (`parser.rs:2350-2387` emits one `.i` per name). LF-3 inherits
this and documents it.

### O-TP-01 - [low] A typed lambda param is untyped in inference
`|p: (i64, str)| match p { (a, b, c) => 3, _ => 0 }` checks rc 0 and prints `0` (`LFT/p/a2_lambda_typed_arity.ax`);
`p/u4_lambda_typed.ax` panics. `Expr::Lambda` binds every param to a fresh var and ignores its annotation (`infer.rs:2422`,
`:2429-2431` at 4199c91c). A lambda typing gap, not a pattern gap. From tuple-patterns §0.
`[FIXED 2026-11-11: checker-soundness-5 CS5-3 (957134fd): an annotated lambda param binds its annotation's skeleton; u4 and a2 are
E0102. An annotation with a generic part stays a fresh var.]`

### O-TP-02 - [low] A non-tuple sub-pattern of a tuple pattern stays unbound
`(Some(a), b)` on `(Some("x"), 2)` then misuse of `a` checks clean and panics (`LFT/p/r3_nested_some_in_tuple.ax`). Typing the
payload fully would bring back the ICS-1 width refusals one level down; needs a kind-only payload rule. tuple-patterns D5.
`[FIXED 2026-11-11: checker-soundness-5 CS5-2 (9286a0b7): Some/Ok/Err/struct sub-patterns of a tuple pattern bind against the
resolved element's skeleton (numbers at any width); r3 is E0102. An element unresolved at bind time stays untyped (a15).]`

### O-TP-03 - [medium] A struct or variant pattern's plain field is unbound
`S::C { r } => to_str(r + 1)` with `r: str` checks clean and panics (`LFT/p/e2_variant_field.ax`). `Pattern::Struct` binds every
field with `None` (`infer.rs:3072-3076` at 4199c91c); TP-4 types only tuple sub-patterns of declared tuple fields.
`[FIXED 2026-11-11: checker-soundness-5 CS5-1 (8c7cf1b0): every struct/variant pattern field binds its declared type's skeleton;
e2 is E0102. A field whose declared type is generic (v: T) stays untyped (D3).]`

### O-LF-03 - [low] axon-os jobs get no sibling-module search
A job runs a wrapper `{stem}.wrap.ax` from a fresh 0700 `StagingDir` (`axon-os/src/runtime.rs:244-273`, `:1261-1271`), so its entry
directory is the staging dir, not the program's. `job_module_dir_sets` (`:749-770`) is unchanged by LF-4.

### O-LF-04 - [low] No module-not-found line for a missing `mod` under `AXON_PATH_EXCLUSIVE=1`
`mod mathutil` + `use mathutil.{square}` with an empty search list gives only E0001 "cannot find name `square`" (rc 2). Without
EXCLUSIVE the same file gives E0901 at the `mod` line.

### O-AF-09 - [medium] A live AI reply that fails to parse is billed by the provider but not recorded or charged
`[FIXED 2026-11-02: ceilings CE-6 + O-AF-09 (832ae9d8): axon_ai completions return AiCallError { message, tokens }; a billed unusable reply is recorded (ai_call, reason "unusable reply"), costed and charged to the run cap before the program sees the Err]`
`axon_ai::complete_typed_i64` (`crates/axon-ai/src/lib.rs:1025-1030`) gets `(value, tokens)` and then returns `Err` when the value is
not T, so the token count is dropped. The interpreter's live extract arm (`interp/builtins.rs:739`) then skips `ai_call_record` and
the cost, which leaves `ai_cost_spent()` and budget ceilings low. The f64 and bool paths have the same shape, and so does `ai_complete`
(`:6355`, older than this batch). This only affects `--features asi-runtime`, which no gate stage builds [INFERENCE: not run]. Fix
direction: return the tokens with the parse error and record the call before returning `Err`. Found by ImplAuditASI.

## Product gaps, 2026-11-04 (PM review of the specced and not-specced inventories)

Logged on the human's approval of 2026-11-04; the human picks which to draft. Recommended order: O-PM-01, O-PM-02 now (they
measure the product), O-PM-04 next, O-PM-03 and O-PM-05 after the once verdict, O-PM-06 is a product-direction decision. Not
recommended now: more CX/Forge specs before the core claim is measured once. Prior art: the 2026-09-29 Product Review
(`AI_Language_Plan.md:2009-2170`, PM1-PM14) covers O-PM-01 (PM12) and O-PM-05 (PM1-PM4, specced as R46); only PM1-PM4 reached a
spec, and its stage-1 exit ("a design partner runs one real agent in production", `:2163`) has not started.

### O-PM-01 - [high] No standing measure of how well models write Axon
The language's users are models, and nothing tracks the per-release, per-model rate at which they write it: first-try `axon check`
pass rate, repair rounds to green, false-success rate, against a Python baseline. The genviab arm a/c comparison is one gated run and
its once set is empty (`crates/axon-intent/benchmarks/genviab/once/manifest.json` `"n": 0`); hx2, hx3 and the genviab dev set all
saturated, so there is no current number. ROADMAP §9.5 lists authoring friction with no metric. Direction: a standing authoring eval
on the genviab harness, a fixed task set, several models, run per release, with a trend file like `benchmarks/scorecard/history.jsonl`.
Same metric as PM12 (`AI_Language_Plan.md:2127-2131`, "make it a standing product metric"), never specced. Size M [INFERENCE].
`[SPECCED 2026-11-10: tasks/authoring-eval-spec.md AE-1..AE-7, DRAFT after Step 1 review (AuditAE 24, DevloopAE 15 findings, all
accepted). NH-1..NH-6 (model set, paid budget, task mix/authorship, private storage, gating, CERE credential) are needs-human.]`
`[PARTIAL 2026-11-10: the harness (AE-1..AE-7: CERE route, failure classes, `ae` loader, `ae.py`, weekly screen) is built on
`ae/h`; stays open until the task set is frozen and the first release row is in `ae/history.jsonl`.]`

### O-PM-02 - [high] The non-expert journey (VISION success criterion 4) is demonstrated but not measured with a person
`VISION.md:86-87`: "A non-expert states a goal, reviews and approves the plan, and ships an agent". The parts exist (`axon intent`,
`axon ast` approve, `axon deploy`) and the ROADMAP "Hello Goal" acid test is marked demonstrable. No spec measures whether a
non-programmer completes it, how long it takes, or whether they understood what they approved. Direction: a moderated usability test
with a recorded protocol (time-to-first-agent, approval-comprehension questions), repeatable per release. Size M [INFERENCE].

### O-PM-03 - [medium] Dependencies sit outside the capability model
`axon lock` / `axon verify-lock` pin module content hashes (R6), but there is no fetch/add verb and no rule that a dependency's
effects appear and can be narrowed in `axon caps` at the import edge, and no signing. Containment stops at the program's own code; a
reused module is the next escape. Direction: a dependency manifest with declared capabilities, checked at import, signed or pinned.
Size L [INFERENCE].

### O-PM-04 - [medium] No release and stability contract
Workflows are `ci.yml`, `ios.yml`, `tee.yml`; none builds a release. The version is `0.1.0`. There is no edition/deprecation policy
and the language card (`axon card`) is not versioned against one, so syntax drift silently breaks models that write from the card or
from training data. CI is red on every run (303/303; `tasks/ci-hygiene-spec.md` fixes that). Direction: installable versioned
releases, an edition policy, a card version a program can declare. Size M [INFERENCE].
`[BUILT 2026-11-11: tasks/release-contract-spec.md RC-1..RC-5 on rc/l 70f7e900: spec/stability.md (0.x semver, breaking change,
migration diagnostics), CARD_VERSION + card-versions.txt + axon card --card-version, scripts/release_ledger.py,
scripts/compat_sweep.py, scripts/release_package.sh and .github/workflows/release.yml. A program-level card/edition declaration
was declined (NH-3 (a)). Not yet observed: the release-dry run and the first tag, which needs the human's go (NH-4 (a)).]`

### O-PM-05 - [medium] Operating deployed agents is specced (R46, Draft) but not reviewed or built
"Ships an agent" has no day-2 surface in code. `governance/specs/R46-in-flight-operations.md` (Draft, 73b6fac8, from PM1-PM4)
designs it: a deployment as a versioned pointer with rollback (§3-4), a human inbox on `host_await` (§5), secrets by host-side
substitution at the HTTP seam (§6), monitoring and alerts (§7). It has had no build-loop Step 1 review. Its named follow-on
`R47-mcp-bridge` (PM5) was never written. Parts exist (`axon-jobctl`, `axon-os` records, `axon replay`, budgets). The audit/quorum
key decision (S1b/H4) is still open. Size M-L [INFERENCE].

### O-PM-06 - [medium, needs-human] No fenced bridge to outside ecosystems
Models reach for Python libraries and HTTP APIs first. R13 native FFI is COMPLETE (capability-gated native modules,
`governance/specs/R13-native-ffi.md:4`); `R41-polyglot-runtime.md` is a Draft whose Slice 0 is a kill-gated spike behind its §12 Q1.
A bridge to Python/HTTP-tool ecosystems where each foreign call declares its effects is not built. Whether Axon offers fenced
interop at all (R41 Q1) is a product-direction decision. Size L [INFERENCE].

## Batch 4 spec drafting, 2026-11-04 (found while drafting or reviewing the four DRAFT specs)

### O-CI-01 - [high] CI has never passed
The `CI` workflow concluded `failure` on all 303 runs (2026-04-30 → 2026-11-04); the iOS workflow never passed either. The
newest 7 runs fail the same five tests. `[SPECCED 2026-11-04: tasks/ci-hygiene-spec.md CH-1..CH-9. DRAFT after Step 1; not
authorized for build.]`
`[PARTIAL 2026-11-05: CH-1..CH-8 merged on b4/merge. PR #9 run 41983378347 left only pci_delta_note (Check & Test, Codegen) and the
O-CI-02 privilege suites (workspace). Stays open until a CI run on main is green.]`
`[2026-11-09: first green CI run on main: push run 42585745444 at 1fda5a5e, all four jobs (enable-gaps EG-3 + the ETXTBSY test fix).
ci-hygiene NH-1 asks for 10 consecutive green push runs on main before the Linux jobs are required; this is 1. Close when that holds.]`

### O-C-01 - [low] The fs scope's resolve-then-open window
After containment-b4 C-1, the scope checks a resolved path and `DefaultHost` (`crates/axon-core/src/host.rs:189-247`) opens the
path again, so a concurrent same-uid writer can swap a path component between the check and the open. Closing it means opening
through the fd the check resolved, which changes the host seam and `RecordingHost`/`ReplayHost` (`replay.rs:334`, `:610`). Out of
scope of tasks/containment-b4-spec.md (its Out-of-scope 1).

### O-NHR-07 - [low] The unattended terminal walk is unbounded in time and memory
`tree()` (`crates/axon-cortex/src/auth.rs:833-857`) reads each pinned file whole (`std::fs::read`, `:852`), and the terminal
walk runs after `w.disarm()` (`bin/cortex.rs:1619-1621`, record at `:1882-1899`). A huge file a check wrote under a write root
makes the end of the run unbounded, outside E3's deadline [INFERENCE: from the code; not run]. Fix direction: a bounded or
streaming walk (a change to R6's tree). Out of scope of tasks/nhr-evidence-spec.md, which removes only the FIFO block (NE-2).
`[SPECCED 2026-11-08: tasks/enable-gaps-spec.md EG-2 (streaming hash under byte/manifest/time caps; a terminal record on every
exit, including the 20,000-file case found while drafting).]`
`[BUILT 2026-11-09: eg/n 1f087fc4 + review fixes e34809d8 (EGR-1 listing cap, EGR-3); g01 M4900-M4909, M5210-M5211 killed.
A started walk over a cap refuses before any check, so it has no terminal record (enable-gaps §8 item 6). Residual: O-NHR-09.]`

### O-NHR-08 - [info] The envelope pins the AI endpoint's host, not its port
NE-8 NRV-3 (`history://NhrReview`): `endpoint_host` drops the port, so `https://<pinned-host>:8443` is admitted. Stated scope
(NH-R1 pins "host"); TLS still authenticates the host name. Raised for the §9 enabling decision; fix direction: pin
`host:port` in the envelope (a schema change to `axon-approval`).
`[SPECCED 2026-11-08: tasks/enable-gaps-spec.md EG-1 (`endpoint_host` = `host:port`, schema `axon-approval/5`).]`
`[BUILT 2026-11-09: eg/n 1f087fc4; a port mismatch exits 29 (probe eg1, CERE q1n). g01 M4890-M4899 killed.]`

### O-NHR-09 - [low] A stopped terminal walk attributes no deletion anywhere in its tree
Found by ReviewEG12 (EGR-2, the enable-gaps §5 item 4 review at b8b7e6ea). When the terminal walk stops (`"" ->
over-cap:manifest|time`), C1's join skips every path that `before` has and `after` lacks (`run_ledger.rs`, the `stopped &&
a.is_none()` arm). That includes paths the walk passed before it stopped, because the walk order is not recorded. A check child
that forces the stop (many late files) hides a foreign deletion from the precise join. The run still gets a `tree-over-cap`
finding, and its text now says that no deletion is attributed (e34809d8). Fix direction: record the last key the walk reached
(e.g. `over-cap:time:<key>`, a tree-grammar change) and skip only the paths after it in the walk's component order.

### O-NR-01 - [info] Neural programs stopped at NR-0: no consumer for a learned ranker
tasks/neural-programs-spec.md NR-0 ran the free profiling pass: one eligible function (cortex's candidate ranker), with a +7/22
oracle ceiling on the pool, but no keyless consumer (`--unattended` requires `--symbol`, CI never runs `cortex`, the examples
pin the spectrum order). STOP-1v is in force until the human names a consumer and how often it runs (that spec's H6).

### O-CI-02 - [medium] Workspace tests CH-2 unmasks that need root or privileges the CI runner lacks
Found by LaneCi (ci-hygiene CH-2, draft PR #9 run 41983378347, b4/ci-hygiene 1a34c386): with `--no-fail-fast` the workspace job reaches
suites that `cargo test` as an unprivileged runner cannot pass. Left failing per ci-hygiene NH-3 B (never `#[ignore]`d):
`axon-cortex --test cli` `n3_an_attended_repair_on_ntfs3_repairs_the_file` (needs root, mkfs.ntfs); `axon-fabric` `freeze_manifest` (root +
`/etc/axon`), `guest_build_env` and `guest_build_env_guards` (PermissionDenied on `/var/lib/axon-gbe-scratch-*`), `launcher_isolation` (exec bit
lost on copy), `one_read` (`fanotify_init` EPERM), `protected_host` (EPERM), `check_effects` (`suite: None`, Passed vs Unknown);
`axon-os --test sandbox_capture` `the_kernels_environ_copy_holds_no_outcome_nonce` (Permission denied); `axon-psv --test protocol`
`inputs_holding_what_the_digest_cannot_see_are_refused` (`/tmp/.tmp*/cand` Permission denied). Fix direction per owner: a counted
`requires root` skip with the reason (like S09U's precondition), or a privileged CI job. `check_effects` looks like a real result
mismatch, not a privilege gap [INFERENCE: not reproduced locally].
On the integrated head (b4/merge 43dda51d, run 41992018913): Docs, Check & Test and Codegen are green; the workspace job fails
74 tests in 11 suites, the ones above plus batch 4's own `axon-cortex` lib test
`unattended::tests::a_special_file_at_or_under_a_write_root_is_refused_by_kind` (`mknod` of a device: EPERM unprivileged; it
passes as root in the gate's S09U, like every unattended test, which asserts root rather than skip).
`[SPECCED 2026-11-08: tasks/enable-gaps-spec.md EG-3 (the workspace job runs its tests as root with each suite's setup; nothing
skipped, per NH-3 B).]`
`[BUILT 2026-11-09: eg/c 3531da13 (opkit_ns.sh `mount -n --move` for libmount 2.39); dispatch run 42569660634 green on all
four jobs.]`

### O-CI-03 - [low] CI hygiene residue (ci-hygiene §0 out of scope)
- Interpreter stdout (e.g. the REDTEAM line from `examples/goals/redteam-goal.ax:49`) leaks past libtest capture into CI logs.
- `scripts/wasm_unknown_interp_builds.sh:44` writes a fixed `/tmp/wasm_unknown_check.err` (gate runs use `privtmp.sh`; CI does not).
- No `wasmtime` on the CI runner: the pure-module RUNNABLE command in `a_wasm_runnable_label_is_only_printed_for_a_module_that_runs` stays unrun in CI.
- A whole-crate wasm32 check of the `axon` binary warns "unused variable `vsock_port`" at `crates/axon-core/src/main.rs:6697` (a warning since CH-1).

### R14 iOS remainder - [low] simulator parity harness never authored
`tools/ios-parity-harness/run_on_sim.sh` (+ `Package.swift`) must be authored on a macOS host; CH-6 dropped the step that called it, and
the `ios.yml` header points at this entry by name.

## Product ideas, 2026-11-05 (raised by the human; not specced)

### O-PM-07 - [medium, needs-human] Interpret first, compile to native in the background ("zero upfront compile time")
The idea: `axon run` starts interpreting at once, `axon build` runs in the background, and later runs (or the running program)
switch to the native binary, so the language feels interpreted but runs compiled. No spec, opportunity entry or research note
covered it before this entry (searched `governance/`, `tasks/`, `spec/`, ROADMAP/VISION, the docs packs, the compilebench wiki
and the prompt history on 2026-11-05). What exists covers only part of it:
- R50 S9 (`governance/specs/R50-register-vm.md` §4 S9, `db2d2eee`): the default `vm` engine compiles a fn body to bytecode on its
  second entry, or on its first if it is hot on entry; `AXON_VM_EAGER=1` turns the deferral off
  (`crates/axon-core/src/env_registry.rs:31-33`, `interp/vm/mod.rs:202-206`). In-process lazy tiering, no native code, no
  background thread. R50 S11 (`2627dad7`) adds a pure-`i64` register tier, also in-process.
- The `axon build` cache (`crates/axon-core/src/cache.rs`, `.axc` keyed on source + compiler digest) stores the optimised object
  since compilebench AX-34 (`37ff592f`), so a hit is `check` + link (big-compile × `release`: 7972.5 ms cold, 98.8 ms warm,
  `aicoding/compilebench/compiler-wiki/incremental-caching.md:194-214`). That is the piece a "next run uses native" design
  would reuse.
- CX-18 "staged native promotion" (the Cortex docs packs) promotes learned capabilities to tools or native code. Same words,
  unrelated to execution tiering.
Constraints any design must meet:
- The interpreter is the reference semantics (`AGENTS.md`). Native refuses some programs and env (E0910; `axon-rt` exits 2
  under interpreter-only env such as `AXON_ALLOWED_FS_READ/WRITE`, `AXON_CEILING`, `AXON_WALL_MS`), so those must stay
  interpreted, and the swap must be invisible: same stdout, stderr, exit code, audit ledger and provenance.
- Effects must never run twice: a program that already did I/O in the interpreter cannot be restarted natively.
- Capability/sandbox checks that only the interpreter enforces must not be bypassed by the swap.
Shapes, cheapest first [INFERENCE: sizes from the architecture; nothing prototyped]:
1. Per process (S-M): `axon run` interprets now and starts a background `axon build` keyed by the cache key; the *next* run of
   unchanged source, under env native accepts, execs the cached binary. No state transfer.
2. Per call at a safe point (L): hand a pure, effect-free hot function to native code inside a running process (needs a
   value ABI between interpreter `Value` and native layouts).
3. Mid-run on-stack replacement (XL): transfer live state into native code. Not recommended.
Open questions for the human: whether the target is perceived latency (`axon run` start-up) or throughput of long runs; and
whether shape 1's "second run is native" behaviour is acceptable given that a run's engine then depends on cache state
(reproducibility of `axon run` across machines). Recommendation: shape 1 only, as a DRAFT spec with a parity gate
(`scripts/parity_all.sh` already diffs interpreter vs native on 54 programs) and an opt-in env var before any default flip.

## authoring-eval build, 2026-11-10 (out of scope of `tasks/authoring-eval-spec.md` §1, logged at build)

### O-AE-01 - [low] Opt-in field telemetry from real users' `intent compile` runs
PM12's literal form. Needs consent, privacy and a collection service; the lab eval (`ae`) answers the ranking question first.

### O-AE-02 - [medium] Authoring tasks that call AI builtins (`extract`, `ai_complete`)
Grading needs deterministic replay fixtures inside the ceiling sandbox; `gv.intent_env` drops `AXON_AI_MOCK`, so the `ae` set keeps
the PM11 gallery domains without their AI calls.

### O-AE-03 - [low] An `ae` arm with `spec/axon-for-llms.md` (or other docs) in context
A prompt-content experiment, not the standing metric; run it as a one-off A/B on the frozen set.

### O-AE-04 - [low] Tool-using agentic authoring (micode with tools, multi-file projects, `mod`)
A different product surface; genviab's loop is tool-less by design (`drivers/micode-program.sh`).

### O-AE-05 - [low] Paid measurement arms for `ae`
Haiku 5.5 and an OpenRouter model per release, an Opus 5.5 escalation (`unpaired-time`, Holm across models) and an `openrouter`
provider in `drivers/http-program.py`. NH-1 decided CERE only (2026-11-10); NH-2 needs separate approval for Opus. Reopen when NH-1
changes; the pre-decision design stays in the spec's §3 and §6.

## authoring-gap spec, 2026-11-24 (out of scope of `tasks/authoring-gap-spec.md`, logged at Step 1)

### O-AG-01 - [low] Plain `axon run` maps a `main` return of 2-10 to exit 1
The card says `main`'s return value is the exit code and "Never call `exit()`". Plain `axon run` of a `main` returning 4
prints the RESERVED-code notice and exits 1 (by design, `governance/EXIT_CODES.md`). The intent runner keeps the code, so
grading is unaffected, but a writer testing locally sees a different exit code than the card promises. Found by AG-3.

### O-AG-02 - [low] `let x = 0i64` gets no hint
It fails at the resolve tier (E0001 "cannot find name `i64`"), which `parse_help` never sees. AG-2 covers only the parse-tier
forms (`f(0i64)`, `[0i64]`). A resolve-tier foreign-suffix help would close it.

### O-AG-03 - [medium] Builtins the wrong-output audit points at (NHG-3)
`arr_pop` / an array slice, and `str_lines` (a split without the trailing empty piece). 19 of 30 sampled wrong-output rows
involve splitting a file into lines. Measure card 2 first (AG-4); propose `str_lines` in its own spec if the trailing-newline
share stays above 25%.
`[MEASURED 2026-11-25 on AG-4 run 20261125-080201-ag-card2, same filter and seeded 30-draw as the pilot audit
(`/var/tmp/r51-tmp/wrong-output/ag4/NOTES.md`): trailing newline / empty file wrong is 9/30 = 30% [14.7, 49.4] on card 3
vs 19/30 = 63% on card 1 (Fisher p = 0.019); stderr misuse 0/30 vs 7/30. Not specced: only 5 of the 9 (17% [5.6, 34.7])
are "never drops the empty piece after the final newline", which `str_lines` would fix; 3 are a task's "unterminated last
line is bad" rule and 1 a file holding a single newline, which it would not. Re-measure on card 4 before deciding.]`
`[MEASURED 2026-11-26 on AG-5 run 20261125-211816-ag-card4, same procedure (`/var/tmp/r51-tmp/wrong-output/ag5/NOTES.md`):
card 4 9/30 = 30% [14.7, 49.4], card 3 9/30 = 30% (Fisher p = 1.00); sole cause 8/30 vs 6/30 (p = 0.76; AG-4's notes
counted 5 for the same card-3 rows, the re-read gives 6). Card 4 did not move the share, which stays above the 25% line;
3 of its 9 use the drop-the-last-empty-piece idiom, which cannot see a missing final newline. Whether a `str_lines` spec
is worth it is still open: it needs the card-4 subtype split that AG-4 made (fixable by `str_lines` vs a task rule).]`

### O-AG-05 - [low] A discarded `arr_push(xs, v)` result checks clean and does nothing
Found by the AG-4 wrong-output audit (one card-1 row): `arr_push(names, "a")` as a statement type-checks with no warning;
`names` is unchanged because `arr_push` returns a new array. Synthetic repro: `let names: [str] = []`, then
`arr_push(names, "a")`, then `println(to_str(len(names)))` prints `0`. A warning on a discarded pure-builtin result is a
checker behaviour change: needs-human. The card already documents the return value (`push` habit row).

### O-AG-04 - [low] `gdt_layout_ir_test.sh` failed once in the no-LLVM CI job on a docs-only commit
CI run 45540617186 (`521f96df`, which changes only `PREREG-ae.md`; its parent `b6df153a` was green):
`axon_repr_c_gdt_layout_byte_exact` failed with "FAIL: axon build --emit-llvm failed" in "Test the whole workspace as root
(no LLVM)". [INFERENCE] That job builds without codegen, so the script should have skipped. The script decides skip vs run by
string-matching the probe build's output (`scripts/gdt_layout_ir_test.sh:36-40`, `|| true`), and it sends the real build's
stderr to `/dev/null` (:48-49), so the log doesn't show why. Fix: skip on the probe's exit status plus the message, and
keep the build's stderr in the failure text. Not reproduced locally.

## generation-levers build, 2026-11-26 (found by the LV-1 private-corpus check; out of scope of `tasks/generation-levers-spec.md`)

O-LV-01..03 are shapes the parser and checker accept that silently mean something other than they look. Each is in an AG-4
check-passing program, and the LV-1 grammar deliberately rejects all three (it accepts less than the parser, never
more). Repros are in `/var/tmp/r51-tmp/probe-let/`, run with the card-4 debug `axon` on 2026-11-26.

### O-LV-01 - [medium] A line-led `||` is a discarded closure statement, not a continuation
`let ok = a == 0` followed by a line `|| a == 5`, with `a = 5`, prints `false` (`e.ax`; also with match operands, `e2.ax`).
The second line parses as a zero-argument closure expression statement and is thrown away, with no warning. The card
already says not to start a line with an operator. Two of 3,798 AG-4 check-passing programs do this. Candidate fix: warn
on a closure expression statement whose value is discarded (needs-human: it changes checker output).

### O-LV-02 - [low] `let p =` with nothing after it on the line takes a later `let` as its value
`let p = /* c */`, then comment lines, then `let q = 2`: this parses as a nested `let`, so `p` is `()` and `q` is still
bound (`a.ax` prints `2`; `b.ax` fails only later, with E0102 on the use of `p`). One AG-4 program does this. Candidate
fix: refuse `let` as a value expression (E0000) unless something relies on it.

### O-LV-03 - [medium] An interpolated string used as a match pattern never interpolates
`Err("bad {to_str(x + 1)}") => ..` with `x = 0` does not match `Err("bad 1")`, and the arm falls through (`m.ax`). One
AG-4 program does this. Candidate fix: refuse a `{..}` slot in a pattern string (E0000 with help), or document that
pattern strings are literal.

### O-LV-04 - [medium] A named generic closed by the second `>` of `>>` swallows the next comma
`fn f(d: Dict<Option<i64>>, n: i64) -> i64` is E0000 "unexpected token: Ident("n"), expected RParen" at the comma
position (`cm.ax`). The same signature written `Dict<Option<i64> >` checks and runs (`cm2.ax`, prints `3`). The same goes for
`Result<Dict<Option<i64>>, str>`. `Option<..>`/`Result<..>` outers do not hit it; the split-`>>` path for a named
generic does. The LV-1 grammar excludes the comma form to match the parser. Fix in the type parser's `>>` split, then
drop that grammar exclusion. Found by the LV-1 build (GrammarB2a round 6).

## xlang-route build, 2026-11-28 (gate flakes outside the lane's files; out of scope of `tasks/xlang-route-spec.md`)

### O-XL-01 - [low] `axon-os` acceptance writes into the shared `examples/jobs/out/`
`acc_a6b_verdict_seed_and_run_id_are_sealed_into_the_chain_p6_exit_03` failed once in the `xl/a` lane gate (run 2):
`examples/jobs/summarize.ax` ended Completed value 1 because its `write_file("./out/summary.txt")` failed. Alone 3/3 ok;
full `cargo test --locked -p axon-os` rc 0; gate run 3 rc 0. [INFERENCE] a race on the repo-relative `out/` dir under
gate parallelism. Fix: run the job in a per-test temp copy of `examples/jobs/`. Evidence `/var/tmp/r51-tmp/xl-a/NOTES.md:60`.

### O-XL-02 - [low] `axon-fabric` `operator_examples` fails when the host mount table changes mid-test
`the_namespace_helper_refuses_when_its_proof_fails` (`crates/axon-fabric/tests/operator_examples.rs:329`) failed in the
first `lv/int` strict gate (2026-11-28) while I was starting docker containers for the xgrammar cross-check; alone 4/4
ok, strict gate rerun rc 0. [INFERENCE] the container mounts changed the host mount table under the test. The test
should not depend on host-wide mount state (or the gate should state the dependency). Log
`/var/tmp/r51-tmp/lv-int-gate.log:10340-10372`.

## forge-intel build, 2026-11-29 (out of scope of `tasks/forge-intel-spec.md`)

### O-FI-1 - [low] `axon-jobctl` cannot send SIGTERM to a job's process group
`axon_jobctl::Job` offers `kill` (SIGKILL to the group) only. `axon-forge-intel`'s runner must ask `cortex` to stop
first, because `cortex` runs its generator and checks as jobs in their own groups and kills them on SIGTERM; a bare
SIGKILL of the `cortex` group leaves them running. The crate has no `libc` dependency, so
`crates/axon-forge-intel/src/proc.rs:239-248` declares `extern "C" { fn killpg(i32, i32) -> i32; }` locally (and,
since the implementation review, `fn kill(i32, i32) -> i32` beside it, see O-FI-2). Fix: add SIGTERM-to-group to
`axon-jobctl` (for example `Job::terminate()`), call it from `proc.rs` and delete the local `extern`. Found by the
FI-5 lane (`/var/tmp/r51-tmp/FI/b/NOTES.md`, "proc").
`[FIXED 2026-11-29: fi/jobctl (7e1e3e7f): Job::terminate() sends SIGTERM to the job's group, the leader alone if the group signal fails, never group 0 or 1; proc.rs calls it and no longer declares killpg.]`

### O-FI-2 - [medium] a child of `forge-intel` can still leave a process behind: a process group is not containment
`GroupRunner` (`crates/axon-forge-intel/src/proc.rs`) runs guard reproducers and bench children as a process group.
The implementation review (R3, `/var/tmp/r51-tmp/FI/review/impl-review.md`) showed a `setsid` grandchild surviving
the deadline. The runner now reads the tree below the child from `/proc` before SIGTERM and after the grace, sends
SIGKILL to each process it read that is still the same process (pid and start time), and reports the ones it could
not confirm ended (`ProcOutcome::survivors`, carried into guard `limits` and bench row `limitations`). What still
escapes: a descendant that double-forks so its parent has exited before the first reading (it is re-parented and
no longer below the child), a process forked outside the group after the second reading, and any host without
`/proc`. A leader that exits by itself also leaves anything outside its group. Fix, in order of strength: run these
children through the CX-13 isolation seam (FI-97, a pid namespace or cgroup kills everything); or, without it, make
the supervising process a child subreaper (`PR_SET_CHILD_SUBREAPER`) for the run so orphans re-parent to it and can
be found and killed, which belongs in `axon-jobctl` beside O-FI-1 (it needs `prctl`, and `axon-forge-intel` has no
`libc`). Evidence: `tests/proc.rs::a_descendant_that_left_the_group_is_killed_at_the_deadline` covers the single
`setsid`; no test covers the double fork, which is the gap.
`[FIXED 2026-11-29: fi/jobctl (f17f1e05): opt-in child-subreaper calls in axon-jobctl (become_child_subreaper, Job::spawn_subreaper, kill_adopted), used by GroupRunner only. The runner's process and every leader are subreapers, so what a run orphans stays with its leader while the leader lives and is killed and reaped by the runner once the leader is reaped: at a deadline, on cancellation and after a leader that exited by itself, without reaching a run still live on another thread. The /proc tree walk and the extern block are gone. Tests: tests/proc.rs a_double_forked_descendant_is_killed_at_the_deadline, a_double_forked_descendant_of_a_leader_that_exited_is_killed, the_end_of_one_run_spares_the_descendants_of_a_run_still_live. Still escapes (IMPLEMENTATION_STATUS.md deviation 13): a process the user may not signal and what is below it, a descendant that joins the runner process's own group, work handed to a non-descendant, and everything outside the group where there is no subreaper or no /proc. The CX-13 seam (FI-97) remains the fix for those.]`

### O-FI-3 - [low] `axon-os` `acc_a5_deterministic_detection` bounds wall-clock latency under host load
`acc_a5_deterministic_detection` (`crates/axon-os/tests/r29_compliance.rs:205-232`) asserts two detection latencies
differ by under 500 ms. On `fi/int` head 91f0c0a4 the strict gate (2026-11-29) failed at stage 'R29 acceptance gate'
on it; reproduction: 1 failure in 25 runs of `cargo test -p axon-os --test r29_compliance` (diff=500.270943ms) at
host load average ~48. The next strict gate on a753d4ee passed. The bound depends on host scheduling, not on the
detector. Fix: assert a bound that does not (both runs detect via the same mechanism / poll count), or widen it with
a stated justification. Not fixed; recorded only.

### O-FI-4 - [med] `axon-core` full `--all-features` test suite crashes (SIGSEGV) on `origin/main`
Reported by the UsageMetrics lane (2026-11-30): `cargo test -p axon-core --all-features` died with SIGSEGV in 4 of 12
runs, on `origin/main` before the FI wave as well; not reproduced by the integrator. The strict gate runs only
targeted `axon-core` stages, so it does not see it. `tools/pregate.sh` skips that suite for this reason. Fix: find the
crashing binary/test (run under `RUST_BACKTRACE=1` and a core dump). Not fixed; recorded only.

### O-FI-5 - [low] gate-lane self-test `stage_end_records_exit_and_duration` fails under host load
The strict gate on `d89baf76` (2026-11-30, load average ~20) failed `scripts/test_gate_lane.py`
`stage_end_records_exit_and_duration` (it saw `(stage 'S98 ok': 0.3s, exit 0)` where the assertion expected
otherwise); run alone, 39 of 39 pass, and the next strict gates passed. Like O-FI-3 the check depends on timing.
Fix: compare the recorded exit and a duration bound that does not depend on scheduling. Not fixed; recorded only.
## generation-levers LV-4 run, 2026-11-30 (out of scope of `tasks/generation-levers-spec.md`)

### O-LV-05 - [high] `axon.gbnf` costs about 0.2-0.25 s of xgrammar mask time per token, so LV-4 cannot run
LV-4 (`20261130-080006-gl-ebnf`) was stopped and is void: all 53 grammar calls hit the driver's 170 s timeout
(`PREREG-ae.md` "LV-4 attempt"). Measured offline in the served image (xgrammar 0.2.1, the model's tokenizer,
`--network none`, CPU, host load 11-23; scripts in `/var/tmp/r51-tmp/gbnf-prof/`): `fill_next_token_bitmask` on
`examples/traits_demo.ax` (912 tokens) costs mean 220 ms, p50 13 ms, p90 753 ms, max 1.5 s, 200 s in total. The cost
sits at statement and expression starts: after indentation (17% of the total), after `{\n`, `}`, `=>` and `=`.
A tiny grammar costs about 1 ms per token on the same CERE (228 tokens in 0.94 s live).
Tried, all language-preserving: chunking single-character loops (`(A | [c])*` -> `(A | [c]+)*`) removes the cost
inside string literals (toy: 64 ms -> 0.1 ms), but inlining the whitespace rules as well leaves traits_demo
unchanged (mean 243 ms) and gives a 46 KB grammar (cap `MAX_GRAMMAR_BYTES` = 16,384) that takes 17 s to compile. A
single flat precedence ladder (`un (s bop wa un)*`) cut the p50 on interpolation.ax from 455 ms to 185 ms, but it
changes the language: it is only sound if the parser accepts every operator chain it admits, which is unchecked.
[INFERENCE] The remaining cost is the number of live parses at a statement start: the line-context (`ex`/`cx`/`ax`)
and paren-context (`pe`/`pc`/`pa`) copies of the expression ladder are all live there. Removing it needs a grammar
redesign that may accept fewer `examples/` (completeness) or more texts (soundness), or a faster xgrammar in CERE.

## Wave 10 / ArchEvolve / Graphics Sprint (2026-12-25)

### O-CW-01 - [high] `micode_first_runner.py` invokes embedded `dual_code_reviewer.py` without `cwd=repo`, causing false `VERIFY_OK=FALSE (rc=4)` escalations
Observed 5 times on 2026-12-25 (`kv_fwht4`, `a2_jepa_fix`, `pbr_trim_baker`, `prm_metacog_fix`, `hypernet_d442`): local `micode` produced spotless, unanimously approved diffs whose pytest suites passed in `<3s` from `/home/cklaus/projects/axon`, yet `micode_first_runner.py`'s embedded `dual_code_reviewer.py` ran `pytest -q tests/...` from `/home/cklaus` (missing relative `tests/`), failing with `rc=4` and triggering avoidable escalations. Fix: pass `cwd=repo` (and/or `--repo <repo>`) into `dual_code_reviewer.py` verify subprocess execution. Not fixed yet; high ROI for local first-try resolution rate.

### O-CW-02 - [medium] Native `cered` QSA KV-cache upgrades: `TOP_K_EXPAND` contiguous windows + FWHT-4 `NVFP4` KV rotation + 16B L2 page bounds
Matched A/B on 2026-12-25 showed FWHT-4 pre-rotation cuts heavy-tailed 4-bit KV quantization MSE by `-56.6%` (`0.0704 -> 0.0306`), and `kv_fwht4_window_expand_well_attn` beat DoSA++ by `+77.0%` iso-score (`3.08x` needle recall) at `8x` smaller 4-bit KV (`16 B/tok`). Clean-room port of contiguous peak window expansion (`TOP_K_EXPAND`) and FWHT-4 rotation into `cered`'s 10 full-attention QSA layers is deferred until we push live context past `262K` or optimize `128K-262K` `NVFP4` KV fidelity.

### O-CW-03 - [medium] Deduplicated `StreamRender-H3` CerePack NVFP4 (`~25.8 GiB`) live streaming worker
`yitongl/StreamRender-H3` (`217 GB`, containing duplicate `62.14 GiB` `qwen_model/` + `qwen_dcp/`) and `Efficient-Large-Model/Sol-H3-VAE` (`6.5 GB`) are downloaded and verified on NAS, and `axon_neural_relight_lens.py` supports `--lens-backend raw|flux2|streamrender_h3` with endpoint dispatch + temporal-flicker A/B. Packing the `61.73 GiB` BF16 `backbone` into NVFP4 (`~17.3 GiB`) + FP8 `causal_decoder` (`~3.0 GiB`) + host-pinned `qwen_model` (`0 GiB` streaming VRAM) to serve live 2-step video at `:18509` alongside `cereworld-35b` on GPU 0 is deferred for a dedicated graphics sprint.
