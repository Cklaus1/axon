# Lessons — build-loop over `governance/reviews/2026-07-31-deep-review.md`

Mistake → rule. Appended only on a correction or failure, so it compounds.

---

## L001 — Never put a long-running job's input files in the session scratchpad

**Mistake:** Step 1's 9 triage agents read their finding batches from
`/tmp/claude-0/<project>/<session-id>/scratchpad/batches/*.md`. The session ended
mid-run; the scratchpad is keyed by session id and was cleared with it. On resume
the workflow relaunched with zero agents cached AND zero input files — the agents
would have read nothing and returned confident verdicts about an empty batch.

**Rule:** Any file a background/subagent job reads as input goes somewhere durable
(repo `.archive/`, or a committed path), never the session scratchpad. The
scratchpad is for outputs this turn consumes, nothing that has to survive a
process boundary. Corollary: after relaunching a resumed workflow, verify its
inputs still exist before assuming the resume is sound.

---

## L002 — A resumed workflow with 0 cached agents is a fresh run, not a resume

**Mistake:** Treated `resumeFromRunId` as if it guaranteed progress. Both stopped
jobs had `journal.jsonl` with zero `{"type":"result"}` lines — every agent was
mid-flight at teardown, so nothing was cached and the "resume" re-ran everything
from scratch at full cost.

**Rule:** Before relaunching, `grep -c '"type":"result"' journal.jsonl`. Zero means
budget for a full re-run and re-verify preconditions (inputs, working tree, branch)
as if starting cold. Non-zero means only the uncached tail re-runs.
---

## L003 — Background workflows do not survive `/compact`; a partial-build baseline is not a baseline

**Mistake (two parts, same root):**

1. Relaunched the 9-agent triage Workflow after it died with the session, then
   `/compact` ended the process and killed it *again*. Two full re-runs paid for,
   zero results. Workflows are process-bound; a long fan-out cannot straddle a
   compaction.
2. Recorded "2 baseline failures" from a run against a stale `target/`. The clean
   full-workspace run has **1**. Treating the partial number as the baseline would
   have permanently widened the gate — every later task would have been allowed to
   leave `wasm_browser_examples_run_identically_via_js_host` broken.

**Rule:** For work that must survive a process boundary, prefer many small
foreground/async `Agent` calls that persist each result to a durable path as it
finishes, over one long `Workflow` whose value only materialises at the end. Cost
of a kill then scales with one agent, not the whole fan-out.

And: a baseline is only valid from a **clean, complete** run. Never adopt gate
numbers from a partial or interrupted run — a too-loose gate is worse than no
gate, because it silently licenses regressions for the rest of the loop.
---

## L004 — `git stash pop` is not the inverse of `git stash push <pathspec>`

**Mistake:** Used `git stash push <one-file>` … `git stash pop` repeatedly to
verify fails-before. On one iteration the pop applied a DIFFERENT, pre-existing
stash (another session's 374-line WIP), leaving 34 conflict markers in
`crates/axon-vm/src/main.rs` — a file this run never touched — and reporting a
conflict on a file I had not stashed.

Nothing was lost: `pop` retains the entry on conflict, so the other session's
work stayed in `stash@{0}`, and restoring the file to HEAD undid only what my
own command had done.

**Rule:** `pop` always takes `stash@{0}`, which is NOT necessarily the entry you
just pushed — any repo with pre-existing stashes can hand you someone else's
work. For the fails-before check, don't use the stash at all:

```
git diff <file> > /tmp/fix.patch     # save
git apply -R /tmp/fix.patch          # revert, run the test, expect FAIL
git apply  /tmp/fix.patch            # restore
```

That is idempotent, names the exact change, and cannot collide with an unrelated
stash. Corollary: `git stash list` before any pop in a shared/long-lived repo,
and treat a conflict in a file you never edited as a signal to STOP and inspect
rather than resolve.

---

# Lessons — build-loop over `AXON_FOR_RLM.md` (2026-08-06)

## L010 — `git commit -m "…"` with backticks executes them

**Mistake:** Committed a Step-1 review message written as `git commit -m "…the
\`help\` field…"`. Bash ran `help` and `message` as commands inside the
double-quoted string and spliced its own builtin-help table into the middle of
the commit message. The commit succeeded, so nothing failed loudly — the damage
was only visible by reading the message back. The one visible signal was a
stray `bash: message: command not found` in the tool output, easily read as
noise from an unrelated step.

**Rule:** Never pass a prose commit message via `-m` in double quotes. Prose
about code contains backticks by nature. Always
`git commit -F - <<'MSGEOF' … MSGEOF` with the delimiter QUOTED, which disables
substitution entirely. And after any commit whose message was assembled by a
shell, read it back with `git log -1 --format=%B` before moving on — a mangled
message is silent.

---

## L011 — a test can encode the very divergence you are removing

**Mistake:** T-R2/T-R3 made `axon run` emit the same diagnostics as `axon check`.
The tier-1 full-suite gate then failed `parse_error_prefix_is_not_doubled`, which
asserted `run`'s output contains `parse error:`. That prefix came from
`AxonError::Parse`'s Display, on the path `run` used and `check` did not — so the
test was pinning one of the divergences the task existed to remove. Per-task
tests all passed; only the full suite saw it.

The trap is that the obvious readings are both wrong. "It's just a stale test,
update it" risks deleting a real regression signal. "It's a regression, restore
the prefix" would have restored the divergence and quietly undone the task.

**Rule:** When a pre-existing test fails after a unification change, separate the
test's *intent* from the *incidental behaviour it happens to observe*. Here the
intent was bug #7 — the prefix appearing TWICE — and that is still assertable and
still asserted. What changed is only where the error's class is carried: prose
`parse error:` became `code: E0000`, which is strictly more machine-readable.
Rewrite the assertion to the intent, and say in the test why the observation
moved. If you cannot state the intent separately from the observation, treat it
as a real regression, not a stale test.

## L012 — a fix hint is advice someone will act on, so test that it compiles

**Mistake:** Shipped a `parse_help` row telling the reader that `char_at(s, i)`
returns a `str` and to compare with `str_eq(c, " ")`. It returns the BYTE VALUE
as an `i64`. A model that followed the hint got a fresh type error — strictly
worse than no hint, because it spent the repair round going the wrong way.

Every test passed. They asserted which WORDS the help contained
(`contains("str_eq")`), never that the advice was true. It was caught only by
reading a program the model produced *after* being given the hint, in a
measurement run that happened to exist.

**Rule:** Help text is code, not prose. For any hint that recommends a concrete
construct, add a test that writes that construct and asserts it type-checks —
`the_character_literal_advice_actually_compiles`. A word-presence assertion
tests the wording; only compiling the recommendation tests the advice. And
verify a builtin's signature in `builtins.rs` before describing it, however
obvious the return type seems: I was most confident about the row I was most
wrong about.

## L013 — `git checkout <file>` to undo a mutation destroys uncommitted work

**Mistake:** Reverted a mutation with `git checkout <file>` while that same file
held a NEW, uncommitted test. The checkout restored HEAD, taking the test with
it. Nothing warned; the test count silently dropped from 11 to 10.

**Rule:** To undo a mutation, invert the exact edit (a scripted replace back, or
`git apply -R` of a saved patch — see L004), never `git checkout <file>`. The
mutation is a small known change; the file may contain large unknown ones. Same
family as L004: a coarse git command aimed at a fine-grained undo.

## L014 — rebuilding `axon` with `--no-default-features` poisons the shared test binary

**Mistake:** Throughout the loop I rebuilt the CLI with
`cargo build -p axon-core --no-default-features --bin axon` for fast smoke
checks. That writes `target/debug/axon` — the SAME path the parity harnesses
invoke. `scripts/fuzz_parity.sh` needs the codegen build, so it reported
`FAIL … native build failed` for ~20 cases and the full suite went red.

It read exactly like a regression from the 10-caller conversion I had just made,
and `axon build` was one of the converted call sites — the most plausible
possible culprit. It was not: `axon build` worked when run directly, and the
harness passed in isolation.

**Rule:** Before treating a `*_parity.sh` failure as a regression, check which
`axon` binary is on disk (`axon build` on a trivial program: if codegen is
missing it fails immediately). The standing "isolated rerun first" rule for this
repo's harnesses exists for flakes; this is a second, sharper reason for it —
the shared artifact path means a fast local build and the full suite are
fighting over one file. Prefer `cargo build -p axon-core --bin axon` (default
features) before any full-suite run, or accept that the run is measuring
whatever was built last.

---

# Lessons — the HIGH-tier loop (2026-08-06)

## L015 — an opportunity entry can be stale in the CLOSED direction

**Mistake:** Carried O026 ("the in-guest effect policy defaults to OPEN — a
fail-open capability boundary") into a spec as a live `needs-human` decision,
with options and a recommendation. It was already fixed: AUDIT T48
(`axon-vm/src/main.rs:1114`) makes the launcher refuse rather than emit a null
policy, and its comment records that the guest denies on ambiguity too. I would
have handed someone a decision they had already made.

The loop did read every source entry's **text** carefully — that is what caught
six "decision needed" markers the one-line summaries had lost. What it did not
do was check whether the **code** had moved under the entry since it was written.

**Rule:** A backlog entry states what was true when someone wrote it. Before
planning from one, re-verify the defect against current code — the same
verify-first rule already applied to done-claims, in the other direction. Cheap
test: grep for the specific mechanism the entry describes and confirm it still
behaves as described. Applied to the other five here, four were still live and
one was not, so the check is not ceremonial.

## L016 — a gate's own expectations can go stale when the behaviour is deliberately changed

**Observed, not a mistake this run:** `r34_acceptance_gate.sh` fails at HEAD
because its chain-stamp section expects a run that T48 *intentionally* made
refuse. The gate is not detecting a regression; it is asserting the pre-fix
behaviour and calling the fix a failure.

**Rule:** When a fix changes a refusal boundary, grep the gate scripts for the
old behaviour in the same commit. A test suite is searched for this
automatically; `scripts/*.sh` is not, and a gate that fails for a stale reason
trains everyone to ignore it — which is how a real failure gets missed later.

## L017 — a one-way agreement assertion misses the drift that actually happened

**Mistake:** Wrote a test pinning two check pipelines together as "if the
library carries help, the CLI must too". Mutation-testing it — re-introducing
the exact historical drift — **passed**. The drift ran the other way: the
LIBRARY dropped help the CLI had, so `help.is_some()` was false and the
assertion never fired.

Made bidirectional (`assert_eq!(lib_has, cli_has)`), it failed immediately and
exposed a SECOND, live drift nobody knew about: the checker pass was dropping
`expected`/`found`/`fix` too, not just the resolver pass U5 had fixed.

**Rule:** For any "these two must agree" test, assert equality in both
directions, never implication in one. An implication is satisfied whenever its
antecedent is false, which is exactly the state a regression puts you in. And
when a mutation survives, suspect the test's PREMISE before its assertions —
here the premise was a direction, and it was the wrong one.

## L018 — "fix the defect" can be a capability removal in disguise

**Mistake:** Took O031 (native codegen links the AI runtime unconditionally, so
`axon build` makes live calls `axon run` refuses) as a defect to fix, on a
"fix all" instruction, and implemented the refusal. Three existing tests then
failed — and reading them showed they assert that AI programs MUST build
natively, with a deliberately drawn boundary around which shapes are refused.

So the "fix" removed a supported, tested capability. Reverted.

**Rule:** Before fixing a divergence between two paths, check whether the
behaviour on either side is *asserted by a test*. A test asserting the current
behaviour is a contract, and changing it is a product decision however
defect-shaped the divergence looks. The tests are where the intent lives when
the opportunity entry only records the observation.

## R42 build loop

- **A review's "blast radius zero" is a claim about what it searched, not about the repo.** Step 1's
  review answered R42 Q1 by counting `str_slice` callers in `.ax` files and integration tests, and
  concluded no caller depends on the buggy behaviour. It missed a **Rust unit test in `axon-rt`** that
  asserted the bug verbatim ("str_slice unicode mid-codepoint must match", pinning `""`). Worse than a
  failing test: the new refusal is `process::exit(101)`, so that one test killed the whole 70-test
  binary after 20 tests. **Rule:** when a change alters a builtin's behaviour, grep the runtime crate's
  own unit tests too, not just the language-level corpus — and remember a process-exiting path cannot
  be asserted in-process, so its contract has to live at the subprocess/.ax level.
- **Check for an existing harness before writing a new one.** I wrote `utf8_boundary_parity.sh`
  without noticing `str_utf8_parity.sh` already existed. It turned out to be genuinely complementary
  (different builtins, and agreement-only vs expected-value), but I found that out *after* writing it.
  **Rule:** `ls scripts/*_parity.sh` before adding one, and if a near-neighbour exists, state in the
  header why both should exist.
- **`cmd | tail` masks the exit code — again.** Mutation-testing the new gate, I read `GATE_EXIT=0`
  from `./gate.sh | tail -5; echo $?` and nearly concluded the gate failed to fail. It had exited 1
  correctly; `tail` reported its own status. **Rule:** when the exit code IS the result, redirect to a
  file and check `$?` directly. (Second occurrence — already in memory as `tail-pipe masks exit code`.)
- **Never `{:?}` an arbitrary interpreter `Value` in an error message.** `dict_to_json`'s "value has no
  JSON form ({other:?})" **stack-overflowed** on a closure: a closure's Debug rendering walks its
  captured environment, which can contain the very dict being serialized. The error path crashed harder
  than the error it was reporting. **Rule:** diagnostics naming an arbitrary value use a short type TAG
  (`value_type_tag`), never a rendering. Found only because the fixture exercised the Err branch — a
  fixture covering just the happy path would have shipped it.
- **Do not edit or rebuild while a tier-gate suite is running — it invalidates the gate, and the
  failures look exactly like regressions.** The T7 gate reported
  `all_examples_native_match_interp_under_mock` and `codegen_fuzz_parity_finds_no_divergence` FAILED. I
  had backgrounded the suite and then kept working: editing `builtins.rs`, rebuilding
  `target/debug/axon` repeatedly, and at one point deliberately mutating base64 padding. Both harnesses
  shell out to the binary they find on disk, so they tested a moving target. Re-run in isolation: both
  PASS. **Rule:** a gate run is a barrier — either wait for it, or work only on files no harness reads
  (and remember every `*_parity.sh` reads `target/debug/axon`, so "no shared files" is almost never
  true). Third occurrence of the concurrent-build trap; the first two were `--no-default-features`
  poisoning the same binary.
- **A test that names the edge case it covers can still not exercise it.** `date.ax`'s
  `test_pre_epoch_round_trip` asserted a 1969 date to prove the floor-division branches mattered, and
  said so in a comment. Mutating both era branches to plain `/` left all 7 tests GREEN. The premise was
  wrong: for 1969 the shifted year `ys` is 1969 and the shifted day `z` is ~719303 — both POSITIVE, so
  truncation and flooring agree. The branches only diverge for years ≤ 0 in the proleptic calendar.
  **Rule:** when a test exists to cover a branch, pick the input from the branch's CONDITION (`ys < 0`),
  not from the domain concept you associate with it ("before the epoch"). Confirmed by re-mutating after
  the fix — now both branches fail the test. This is the "suspect the premise before the assertions"
  case, and mutation testing is the only thing that finds it.
- **A sub-parser must be required to consume its whole input, or it silently truncates.**
  `parse_fmt_inner_expr` handed a `{...}` slot's contents to `Parser::parse_expr` and returned the
  result without checking `pos == tokens.len()`. `parse_expr` stops at the first token it cannot
  continue with, so `"a{2,3}"` compiled to the string `a2` — the `,3` discarded with no diagnostic
  anywhere in the pipeline. This is the worst failure shape available: not a crash, not an error, a
  DIFFERENT correct-looking answer. It mattered because every counted regex repetition (`\d{2,4}`) is
  exactly this shape, so a pattern searched for something other than what was written. **Rule:** any
  time a parser is invoked on a substring — format slots, attribute arguments, embedded DSLs, prose
  lifting — assert the input was consumed in FULL. "It parsed" is not "it parsed all of it". Worth
  grepping for other `Parser::new(...)` sub-parses that never check the position afterwards.
- **A capability probe must exercise the capability, not something adjacent that is cheaper to check.**
  Three R42 tests skipped when `axon build --help` exited non-zero — but the `build` verb and its flags
  are registered by the arg parser regardless of the `codegen` feature, so `--help` ALWAYS succeeds. The
  skip never fired; the tests instead asserted `E0910` against a binary replying "requires building axon
  with the `codegen` feature", which reads exactly like a parity regression. Second and third-through-
  fifth instances of one class: `qemu_boot_test.sh` had already been bitten and its fix comment already
  explained why, while `zephyr_qemu_gate.sh`, `atomic_ir_test.sh` and `gdt_layout_ir_test.sh` still
  carried the stale form (the latter two harmlessly, having a real probe behind it). **Rule:** probe by
  attempting the operation and matching its specific refusal text. A flag's PRESENCE describes the CLI
  surface; only behavior describes the build. Corollary: when you fix an instance of a class, grep for
  siblings in the same commit — the fix comment sitting in one file taught nobody.
- **"That was just my wrong config" was itself the wrong conclusion — the config I picked by accident is
  the config the GATE uses.** I verified the interpolation fix with `cargo test --workspace
  --no-default-features`, three `native_refuses_*` tests failed, and I wrote it off as my own
  mis-invocation because the R42 baseline (1835/0) was measured with codegen ON. Then I read
  `scripts/gate.sh:68`: the gate's own test stage is `cargo test -p axon-core --no-default-features`,
  and `axon()` resolves `CARGO_BIN_EXE_axon`, which is built in the TEST's feature config. So those
  three tests had been failing **gate.sh** ever since T4/T7 landed, and my R42 end-of-run report —
  which cited `cargo test --workspace` and the individual parity harnesses — never covered that stage.
  The report was accurate about what it measured and silent about what it did not.
  **Rules, in order of importance:**
  1. Before dismissing a failure as an artefact of how you invoked the tests, check what the GATE
     invokes. "I ran it wrong" and "the gate runs it that way" are indistinguishable from the failure
     text alone, and only one of them is harmless.
  2. State the configuration next to every pass/fail figure, and enumerate the configurations you did
     NOT run. A green number in one config says nothing about another.
  3. When a suite passes in the config you chose, that is the moment to run the config you didn't.
- **The concurrent-build trap has a self-inflicted form: a test that rebuilds the binary its siblings
  probe.** Two parity tests shell out to scripts running `cargo build -p axon-core`, which overwrites
  `target/debug/axon` — the exact path `CARGO_BIN_EXE_axon` gives every other test in the same binary,
  running in parallel threads. Inside `cargo test --no-default-features` both failed with "native build
  failed"; both PASS in isolation. **Rule:** when a harness test builds a toolchain artifact, ask what
  else reads that path concurrently. And when verifying, follow `gate.sh`'s ORDER (codegen-less tests,
  then `cargo build -p axon-core`, then harnesses) rather than inventing an order — the sequence in a
  gate script is usually load-bearing, not incidental. Fourth occurrence of this class overall.
- **Check the error-code ledger BEFORE writing a spec's header, not after.** R43's draft reserved
  E2210–E2214 while R42 explicitly held E2205–E2212 — a three-code overlap, caught only because I
  grepped the specs directory afterwards. This repo has been bitten by exactly this before (R21/R22/R23
  dual-claimed under parallel development, and the Phase-6 effect codes collided with AI-policy
  E1300–E1302, forcing the E131x block). **Rule:** reserving a code range is a WRITE to shared state.
  Grep `governance/specs/` and `error.rs` for the range first, state in the header which ranges
  neighbours hold, and when you allocate one mid-session go back and mark it allocated in the spec that
  reserved it — a range recorded as "unallocated, held" that is silently in use is worse than no ledger.
- **A "determinism" feature can silently change what programs COMPUTE — check the obvious
  implementation isn't the wrong one.** The obvious virtual clock freezes time: `now_ms()` always
  returns the same value. `tests/fixtures/io_builtins.ax` does `t = now_ms(); sleep_ms(1); t2 =
  now_ms(); if t2 > t { 1 } else { 0 }` — under a frozen clock `t2 == t`, the program takes the other
  branch, and a feature sold as "makes runs reproducible" would have quietly altered results. The fix
  is a MONOTONIC virtual clock (advance by `tick` per read, and let `sleep_ms` advance the timeline
  rather than block), which is both deterministic and faithful — and makes replaying a run that slept
  ten seconds instant. **Rule:** before implementing a determinism/mocking control, grep for programs
  that OBSERVE the thing being controlled and check they still compute the same answers. Determinism is
  a constraint on the run, not a licence to change semantics.
- **When you virtualize a resource, find EVERY reader of it — the second reader is the dangerous one.**
  I virtualized the clock via the `now_ms` builtin and declared the replay hole closed. Three more
  builtins were reading the real clock directly through the crate's private helper: `temporal_now`,
  `temporal_new` (which stamps `created_ms`) and `temporal_is_valid`. The consequence was worse than the
  gap I set out to fix: a program mixing `now_ms()` with `temporal_*` observed TWO DISAGREEING
  TIMELINES — one virtual, one real — so a `created_ms` compared against a `now_ms()` was arbitrary,
  and nothing reported it. Found by grepping `now_ms()` in the builtin table (5 hits, only 2 of which
  I had touched), not by reasoning. **Rule:** after adding an interception point, grep for the
  underlying primitive across the whole crate and route every caller through the new single resolution
  point — then add a harness check that two different readers agree, because that is the property a
  future fifth reader would break. Corollary: a doc comment naming the one legitimate remaining caller
  (here, the provenance log's real timestamp) is what stops the next person "fixing" it wrongly.
- **Put a harness's cheap checks BEFORE its expensive/skippable ones.** `clock_parity.sh` ran its
  interp-only checks after the native-build section, whose codegen-absent path exits early — so on a
  codegen-less build only 3 of 7 checks ran and it still printed a clean skip. The gate looked fine
  while testing less than half of what it claimed. **Rule:** order harness sections by what can skip:
  unconditional checks first, toolchain-dependent ones last. And when a harness reports "N passed",
  compare N across configurations — a silently smaller N is the tell.
- **A positioning document is a technical artifact and must be reviewed against the code like one.** I
  wrote a paper arguing "loud failure beats quiet wrongness", and its first draft was quietly wrong in
  five ways: it misnamed the function carrying its central design claim (`classify_call` vs
  `classify_call_paths`); it asserted Python's `re.sub` silently drops a bad group reference when Python
  actually RAISES (so the competitor comparison was backwards, in the section about correctness); its
  flagship anecdote was an unsourced statistic that in-repo data partly contradicted; its coverage table
  omitted two LIVE holes in the very property it claimed was closed; and two of its three "gateable"
  metrics were not gateable — one ("count of known silent-wrong-answer paths") is satisfied by not
  looking. **Rules:** (1) every factual claim in a doc gets a file:line, and claims about OTHER
  languages get an actual execution, not a memory; (2) a metric that counts what you know is a measure
  of search effort, not of the property — prefer process metrics (oracle-test coverage, found→closed
  latency) that cannot be gamed by looking away; (3) when a doc claims a property is closed, enumerate
  the property's surface and check every member, because the draft's own table was where both live bugs
  were hiding. Two real code bugs were found by reviewing prose, which is a good argument for writing
  the prose.
- **"The seam already exists, just wrap it" — verify the seam is REACHABLE, not just present.** A
  review handed me a clean design: every environmental effect funnels through `AxonHost`, so one
  `RecordingHost` closes the whole column. The trait was real (15 methods, save/restore guard,
  `dir_list` already sorted for reproducibility) and the conclusion was still wrong in two ways I
  found only by running code. (1) `HOST` was a `thread_local!` while `interp::on_deep_stack` runs
  every program on a freshly-spawned thread — so an installed host was invisible to the program it
  was installed for, and the seam **had never worked for its actual use case**. A 15-line probe
  printed `REAL-HOST-ERR` instead of the fake host's answer. Nothing caught it because every existing
  test called `with_host` on the installing thread; the shape that matters, "install a host, then run
  a program", had no test. (2) `read_line` called `std::io::stdin()` directly from the builtin, so
  "every effect goes through one trait" was false by one member — and stdin is exactly the channel an
  interactive agent run depends on. **Rules:** for any "just wire it up" premise, write the smallest
  program that exercises the END-TO-END path before designing on top of it; and when a doc claims a
  seam is universal, grep for the underlying primitive (`stdin`, `std::fs`, `Command::new`) rather
  than trusting the trait's method list. Sixth instance of this class.
- **A test that HANGS on regression is worse than one that fails.** My first version of the
  seam-reaches-the-program test probed `read_line`. With the seam broken, `DefaultHost::read_line`
  blocks on the real stdin — so the test wedged a `cargo test` run for ten minutes and looked like a
  slow suite rather than a caught bug. I initially misread it as host contention. Rewrote it to probe
  `read_file` (missing path → immediate Err → clean failure in 0.00s) and moved stdin coverage to the
  gate script, which replays with stdin CLOSED and is therefore strictly stronger AND hang-free.
  **Rule:** when choosing what a regression test probes, ask what the BROKEN path does — if the
  fallback blocks, waits, or retries, pick a different probe. Verify by mutating the source and
  confirming the failure is fast and specific.
- **A diagnostic that is confidently WRONG costs more than one that says nothing.** Measured, not
  reasoned: for six runs the RLM benchmark's repair round gained exactly zero tasks (5/8 → 5/8).
  Two diagnostic fixes took it to 5/8 → 6/8 across three runs with zero spread, first-try unchanged —
  so the gain is the repair round, and the task that moved is precisely the one whose diagnostic was
  fixed. The old text for an `i64` argument where `str` was expected read "change the argument's type
  or cast with `as str` if compatible". There is no such cast. The model spent its single repair
  round following that advice into a dead end. Same for a shadowing warning whose help said "drop the
  `let`" when the shadowed name was a BUILTIN — assigning to `len` is not the repair, and I shipped
  that wrong advice myself before catching it on the very next run. **Rule:** when writing a `help`,
  check the suggested fix actually compiles for the case that triggers it; a generic
  "cast/convert/change the type" tail is where wrong advice hides. For an agent in a repair loop the
  cost of a wrong hint is a whole iteration, which is worse than silence — this is the
  silent-wrong-answer class wearing a different hat.
- **The warning path is a diagnostic path, and it was the quiet one.** AXON_FOR_RLM §2 fixed `run`
  emitting bare prose where `check` emitted located JSON. The identical defect survived in the
  WARNING path of every command: resolver warnings have a span and (now) a fix, and both were dropped
  by an `eprintln!("warning: [{code}] {message}")`. So the benchmark's most-hit diagnostic reached the
  model with no file, no line, and nothing to repair toward. **Rule:** when auditing an output
  channel, enumerate it by SEVERITY as well as by command — "errors are structured" is not "diagnostics
  are structured". Also: warnings could not simply be pushed into the existing diagnostic list,
  because a non-empty list means exit 2 and an `error:` prefix — so the fix has to respect severity,
  not just reuse the emitter.
- **For a model, a language card is not documentation — it is the complete map, so an omission reads
  as an absence.** The RLM card said "this is the whole surface; there is no import and no standard
  library beyond it" while naming 36 of Axon's 331 builtins. It omitted 13 of 25 `str_*` functions,
  including `str_chars` (whose own doc calls it "the load-bearing character function"), `str_char_at`
  (the i-th CHARACTER as a one-character string) and `str_reverse`. So the model reached for `char_at`
  — which returns a BYTE — and wrote code that could not typecheck, in every task needing
  per-character work. Correcting the list alone moved first-try 5/8 → 7/8. **Rules:** (1) never let a
  card or primer claim completeness unless it IS complete, because the reader cannot discover
  otherwise and will treat a gap as a missing feature; (2) gate it — a test that every name the card
  mentions exists in the real compiler (probe it, don't parse a table) catches the inverse error too.
  And I reached the wrong diagnosis first: I claimed "there is no ergonomic one-character `str`" and
  cited R42's admission test to argue against adding a builtin, when `str_char_at` had existed the
  whole time. I asserted an absence without grepping the builtin table — the seventh instance of
  [[verify-design-assumptions]], this time against my own analysis rather than someone else's.
- **When a card change moves a benchmark, test whether you leaked a task hint.** My first corrected
  card ended "…or to build a string up one character at a time" and scored 8/8; stripped back to pure
  type facts it scored 7/8. That clause was a usage hint aimed at the string-reversal task, so ~1 of
  the 8 was measuring my prompt, not the language. **Rule:** after any primer edit that improves a
  score, run the minimal variant that states only facts and compare — the delta between them is the
  hint you accidentally gave. Related and unresolved: an accurate card must list `str_reverse`, but
  one task IS "reverse a string", so card accuracy and benchmark discrimination genuinely conflict.
  Fix the task set, not the card.
- **`CLAUDE.md` is the agent's language card, and the card lesson applies to it directly.** Measured
  the same session: a language card asserting "this is the whole surface" while naming 36 of 331
  builtins cost 3 of 8 RLM tasks, because for a reader who cannot check, an omission is
  indistinguishable from an absence. `CLAUDE.md` is that artifact for an agent working in this repo —
  read once, acted on at speed, not independently re-derived. So it gets the same treatment:
  `scripts/claims_gate.sh` checks the mechanically-checkable claims (every `axon <verb>` exists, every
  documented `AXON_*` var is actually read, every path/script named exists, and the doc may not IMPLY
  completeness). It found real staleness on its first run — `codegen.rs` named three times after it
  became a directory — and every check is mutation-verified. **Rules:** (1) gate the direction that is
  unambiguously a bug (a name promised that the code lacks); leave the omission direction ungated
  because it is a judgement call about length, and neutralise it by refusing to imply completeness
  instead; (2) when a doc states paths relative to a documented root, resolve them against that root —
  my first version flagged the correct `codegen/mod.rs` as missing, which would have taught the next
  person to weaken the check.
- **TOTAL-IFY a needlessly partial function; never invent an answer to make one "total".** `to_str(s)`
  where `s` was already a `str` was E0102 — the single most common first error on the `tasks_hard` set
  (9 of 36 attempts). That is a program failing for a reason that is not a bug: "the string form of a
  string" has exactly one sensible answer, and `to_string` is total in essentially every language, so
  the restriction was an accident rather than a design. Widened at all four sites (interp, infer,
  checker, codegen) with native==interp verified through a fn boundary and inside interpolation.
  **The boundary that stops this becoming "accept everything":** `parse_int("abc")` must NOT be
  total-ified to `0` — there is no sensible integer, so returning one would be a silent wrong answer,
  the worst outcome. It is total in its TYPE (`Result<i64,str>`) rather than in its value. **Rule:** if
  the rejected inputs have exactly ONE obvious answer, widen the domain; if they do not, keep it
  partial and widen the RETURN type. Axon is already inconsistent here — `str_char_at` returns `""`
  out of range (total) while `char_at` returns `-1` (total via sentinel) — so a per-builtin audit of
  "partial for a real reason, or by accident?" is the systematic version of this fix.
- **For an AI-targeted language, prefer a repair GRADIENT over a lookup table of anticipated
  mistakes.** Tempting conclusion from the failure data: alias the Python spellings (`not`/`and`/`or`,
  `'x'`) so the model succeeds first try. Rejected as the LOWEST-value tier, for reasons that
  generalise: (1) aliases only cover mistakes already observed, while a diagnostic that names the fix
  works on mistakes nobody pre-registered — and 5/8→6/8 was measured coming entirely from the repair
  round, so the diagnostic already recovers most of the value; (2) the mass was elsewhere — 27 of 36
  failures were SEMANTIC (to_str 9, invented `type_of` 6, dropped Result 6, array-indexed-by-string 6)
  vs 6 for spellings; (3) `and`/`or`/`not` are VALID IDENTIFIERS today (`let and = 1` compiles), so
  promoting them is a breaking change; (4) every alias enlarges the language card for zero added power,
  and the card is the artifact measured at 3-of-8 tasks. **Sharpened rule:** alias only when the
  CANONICAL form is the accident, not when the model's habit is. `!` is defensible (C-family); `'x'` is
  borderline-yes only because `'` steals no identifier.
- **The DEFAULT path of a diagnostic is where the help text must work — and demoting a severity can
  silently delete it.** E0302 (unused `Result`) was changed to a warning by default with
  `AXON_STRICT=1` to promote it back to an error. The change looked complete and the behaviour was
  right, but the check-phase WARNING printer was `eprintln!("warning: [{code}] {msg}")` — it dropped
  the span AND the `fix`. So the help naming `let _ = call()`, which is the entire reason a
  strict-by-default policy can be relaxed safely, was being thrown away *precisely on the path that
  had just become the default*. Caught only because the test asserted on the help text rather than on
  the code. **Rule:** when changing a diagnostic's severity, re-verify its OUTPUT on the new path, not
  just its classification — a severity change moves the diagnostic to a different printer, and this
  repo has now had three printers that dropped structured fields (errors, resolver warnings, check
  warnings). Enumerate output channels by severity, not just by command.
- **A test that writes a relative path litters the repo, because `cargo test`'s CWD is the crate
  dir.** My E0302 fixture ran `write_file("./e0302_probe.txt", …)` and left two stray files in the
  working tree — noticed only when `git status` showed them right before a commit. **Rule:** any
  fixture that exercises a WRITE must write into `std::env::temp_dir()` and remove it afterwards;
  interpolate the absolute path into the generated source rather than using a relative one. A stray
  file is minor on its own, but it is the same failure as a harness that leaves state behind — the
  next run is no longer starting from where you think.

## A forged fixture can make a vacuous check look tested (C11/C12, cortex)

`Runner::snapshot` returned the literal `snapshot_id: "s1"`. The
`StaleSnapshot` refusal compared grant-id to current-id — and the two could
never differ, because every snapshot had the same id. The check was
decoration. My negative gate passed anyway, because it built the "stale"
grant by hand-writing `"s0"`, a value the production path cannot produce.

**Rule:** when a test needs a "wrong" version of some state, produce it
the way production produces it (take a second real snapshot after a real
edit), not by constructing the literal. A hand-forged input proves the
comparison executes; it says nothing about whether the two sides can ever
differ. The mutation `content_digest(...)` → `"s1"` now kills the gate,
which is the property that was missing.

Same family as [[fixture-stops-exercising-its-invariant]] and
[[mutate-one-side-of-a-differential]]: the assertion ran, the invariant
didn't.

## Fail-closed is not the same as observed-and-failed

`verify` used `out.map(|o| o.status.success()).unwrap_or(false)`. The
VERDICT was right — a check that cannot run must not pass. But the recorded
evidence said `FAILED` for both a real failing test run and a binary that
never launched, so a reviewer reading the episode could not tell "the repair
is wrong" from "the verifier is broken." Those call for opposite responses.

**Rule:** a fail-closed default settles the verdict, not the record. Where a
result is written down for someone else to act on, keep three outcomes —
passed / failed / did-not-run — even when two of them share a verdict.

## A gate that only fails in-suite is measuring the harness, not the code

`claims_gate` reported two failures under `cargo test --workspace` and passed
every time I ran it by hand. Both were false positives with environmental
causes:

- It warned that `RUSTUP_TOOLCHAIN` was shadowing the pin. But **cargo exports
  that variable into every process it spawns**, set to the pinned toolchain
  with the host triple appended — so the check fired on presence when it meant
  to fire on disagreement. It could never have been quiet in-suite.
- Its bare-filename fallback ran `find .` with `-not -path ./target/*`, which
  FILTERS but still DESCENDS into `target/` — a directory being rewritten
  continuously by the very suite the gate runs inside. The race made an
  existing file read as missing, in-suite only.

**Rule:** when a check disagrees with itself between a manual run and a suite
run, the difference is the finding. Don't re-run hoping for green, and don't
label it flaky — reproduce the suite's environment (here: one env var, and a
concurrently-written build dir) and the cause is usually immediate.

**And the corollary that paid:** tightening the search to real source roots
exposed a defect the loose one had been hiding. Both cited documents live in
`.archive/` — the old `find .` was satisfying the claim from copies sitting in
stale agent worktrees under `.claude/`. A check with too wide a search space
passes for reasons unrelated to the claim. Same family as
[[example-sweep-is-not-the-corpus]].

## A lesson fixed in one gate does not propagate to its siblings

`r28_acceptance_gate.sh` carries a comment recording that `grep -r "$check"`
"passed on the name appearing anywhere, including in a comment or an
`#[ignore]`d body" — and it fixed itself by running the suite and requiring
each named check to REPORT ok. Three sibling gates written from the same
template still used the loose `grep -rqs "fn $name"`.

**Rule:** when a gate's own comment records a defect it hit, grep for the
broken pattern across every sibling before considering it closed. The comment
is evidence the pattern was once wrong everywhere it appears, not just where
someone noticed.

## A guard that names a different binary than the command it protects

`acceptance_gate.sh` step 5 tested `[ -x target/debug/axon ]` and then ran
`target/debug/axon-os`. Both directions were wrong: with `axon` absent a
runnable check was skipped as "interpreter absent", and with a custom
`CARGO_TARGET_DIR` the hardcoded path did not exist, both runs failed, and the
`diff` that followed reported "records are NOT byte-identical (A5 violation)"
— a reproducibility failure that never happened, attributed to the wrong
cause. Related: [[no-default-features-fakes-codegen-failures]],
[[skip-must-prove-its-own-reason]].

**Rule:** a guard must test the exact path the protected command invokes, and
a command whose failure would be misread downstream must be checked for its
own failure first.

## Two types with the same machine layout will be confused, silently

Three native-codegen defects found in one sweep, all the same shape: a value
reached a `match` arm meant for a DIFFERENT type that happens to share its
representation.

- An array is `{ i64 len, ptr data }` — byte-identical in LLVM to a `str` — so
  array `==` was handed to `str_eq`, which compared `len` BYTES of the element
  data. `[1,2] == [1,3]` answered `true` (both start with the low bytes of the
  integer 1) where the interpreter answers `false`.
- A struct hit the same arm; `P{x,y}` would have `y` read as a POINTER.
- An enum hit it too — and was caught, because its LLVM type differs enough to
  FAIL IR VERIFICATION. Someone noticed and added an arm.

That last point is the lesson. The enum case was found because the wrong type
crashed the verifier; the array case shipped because the wrong type was
*plausible*. **A layout collision that verifies is more dangerous than one that
crashes**, and the crashing sibling is evidence the collision class exists.
When you fix a "wrong arm" bug, enumerate every other type with that same
machine layout before closing it.

Related: [[golden-ir-shape-vs-content-gap]], [[probe-element-size-must-differ]].

## The test that should have caught it was oracle-only and used an equal pair

`struct_and_array_equality` existed and passed throughout. It could not have
caught the array bug for two independent reasons: it runs only `axon run` (the
interpreter IS the oracle, so it can never see a native divergence), and its
only array case is `[1,2] == [1,2]` — an EQUAL pair, where the broken code is
right by accident.

**Rule:** a test named for a feature is not coverage of that feature. For an
equality primitive the minimum is a pair that differs, differing in a position
the suspected wrong implementation would not examine — here, anywhere but the
first element. A pair differing in the first element would ALSO have passed
against the broken codegen. Direct instance of
[[probe-element-size-must-differ]].

## Refusing the type is easier than refusing the case, and usually wrong

Native enum `==` compares tags, which is exact unless both sides are the same
payload-carrying variant. The easy fix — refuse `==` on any enum with a payload
variant — would have rejected `Op::Zero == Op::Zero` and `Op::Add{..} !=
Op::Zero`, both correct under tag-compare and both real code in
`examples/feature_tour.ax`.

**Rule:** when a lowering is exact for some inputs and not others, the guard
belongs on the CASE, not the type. Measure the real usage first — grepping the
repo took one command and found exactly two call sites, both of which the
blunt fix would have broken.

## Read the repo's own review archive before probing for defects

I found `i64::MIN / -1` silently wrapping by differential probing, wrote the
fix, and only then discovered
`governance/reviews/2026-07-31-deep-review.md` §349 had logged it — same
defect, same severity assessment, and a recommendation naming the exact
mechanism I had just used (`is_trap` → `emit_arith_guard`). An hour of probing
reproduced a document already in the repo.

The archive also holds `2026-08-01-triage/full-185.json`: 338 findings, 261
confirmed, with NO open/closed status field. So the backlog cannot be read as
a work queue without re-verifying each item — which is itself the highest-yield
task available, because most have been silently closed by the AUDIT T-series
and the few that remain are invisible among them.

**Rule:** before hunting, check `governance/reviews/` and grep the finding's
cited file:line. Probing is for what nobody has written down yet.

## A grep of a condition is not an observation of a behaviour

I reported §317 (zero-budget optimizer runs unbounded) as OPEN because
`goal.rs:137` reads `let unlimited = max_evals <= 0;`. The line says exactly
that. Running it says the opposite: a zero-budget principal gets exit 7 after
ZERO evaluations, because a guard upstream never lets 0 reach that line. I
checked two optimizer strategies in case the guard was strategy-specific.

Same mistake shape as [[ambient-controls-were-inert]] — which was the reverse
error, a documented control that nothing enforced — and the fix is the same
one: **diff outcomes, don't read conditions.** A reachable-looking line is not
a reached line.

Related: my first probe for this used `to_f64`, which does not exist
(`as_f64` does), and reported "0 evaluations" — the right answer for the wrong
reason. A broken probe that agrees with your hypothesis is the most dangerous
kind. [[prove-the-probe-reached-its-target]]

## The warning above the verdict does not undo the verdict

`axon_safety_gate.sh` already printed "⚠ INCOMPLETE: N stage(s) SKIPPED" and
already set `complete:false` in its JSON — and then ended with
"✓ ALL STAGES PASSED — safe to deploy" regardless. Both statements were
emitted by the same run, in that order.

The last line is the one a human quotes, screenshots and remembers, and it
directly contradicted the warning four lines above it. That is worse than
having no warning at all: it teaches the reader that the warning is noise.

**Rule:** when a run is partial, the CONCLUDING claim has to carry it, not just
an advisory earlier in the stream. Fixing the machine-readable field
(`complete:false`) and leaving the human-readable verdict alone fixes the half
nobody reads. Same family as [[reporter-omits-the-enforced-field]] and
[[fix-the-reporter-miss-the-readers]].

## An array cannot cross an env-var prefix

`SKIPPED_STAGES=(A B) bash -c '…'` does not pass a 2-element array — the child
sees the single STRING "(A B)", so `${#SKIPPED_STAGES[@]}` is 1. My first
version of the acc_a7 self-test did exactly this and printed "1 stage(s) did
NOT run: (BUILD R26)": the assertion it made would have passed while the array
under test was never constructed.

**Rule:** in a shell test that depends on a COUNT, assert the count the code
actually saw, not just the branch it took. The corrected test pins
`*"2 stage(s)"*` for that reason.

## Verify the restore, do not assume it

My mutation sweep raised a `FileNotFoundError` on the restore path mid-loop,
leaving the FIRST mutation applied in the working tree. The follow-up
`bash -n` printed "syntax OK" — because a mutated script is still valid shell.
Only `grep -c` for the mutation text, and then `diff -q` against the backup,
showed the true state.

**Rule:** end every mutation sweep with an explicit `diff` against a
known-good copy, and treat a syntax check as no evidence at all about content.

## An indirection that resolves to the same value as what it replaces is untested by construction

I added a recorded pointer (`<run>.chan`) so `kill`/`status` would stop
re-deriving `<store>/<run-id>.kill` by naming convention. Three mutations died
immediately. The fourth — breaking the pointer PARSE entirely, so the resolver
always fell through to the convention — SURVIVED every test.

It had to. In the default layout the pointer and the convention resolve to the
same path, so no assertion could tell "followed the pointer" from "guessed and
got lucky". The mechanism I had just added was scaffolding with no evidence it
was ever consulted.

The fix was a test that forces them APART: a live latch at a NON-conventional
path, a decoy at the conventional one, and an assertion that the decoy stays
clear. That mutation now dies.

**Rule:** when you introduce an indirection to replace a derivation, the two
agree in the common case — that is the point of it. So a test exercising only
the common case proves nothing about the indirection. Construct the case where
they DISAGREE, or you have shipped a mechanism whose only evidence is that it
compiles. Same family as [[caller-check]] in the build loop: existence is not
use.

## The record is written at the end; a live command cannot read it

The decision said to persist the kill-file path "in the run record". The run
record is written when the run COMPLETES — so `axon-os kill`, which by
definition acts on a job that is still running, could never have read it.

The intent (one recorded location, not a convention re-derived by every reader)
was right; the storage had to move to a sidecar written at run START.

**Rule:** before storing state for a consumer, check WHEN each side runs. An
artifact produced at the end of a lifecycle cannot serve a consumer that acts
during it, however natural the place looks.

## Splicing a test in front of another displaces its attribute

Three times now: inserting a new `#[test] fn` immediately before an existing one
landed BETWEEN that function's doc comment and its `#[test]`, leaving the
original attached to no attribute — so it silently stopped running — while the
new one carried two.

The suite stays green throughout. `cargo test` reports a plausible count, and
nothing says a test vanished. Clippy's `duplicated attribute` is what catches
it, which means it is only caught if the lint gate runs.

**Rule:** when inserting a test, anchor on the `#[test]` line of the neighbour,
not on its `fn` line or its doc comment — and afterwards assert that the number
of `#[test]` annotations equals the number of tests the runner lists. A count
that matches is the only cheap proof nothing was orphaned.

## Deduplicating a blind insert can keep the wrong copy

Adding a field to a struct, I patched the literals with a regex, which also hit
`pub struct Grant {` and `impl Grant {` — inserting a field INITIALIZER into a
type declaration. Cleaning that up, a dedup pass kept the FIRST
`reproducible:` line in each literal and dropped the rest.

In `intersect` the first was the blindly-inserted `false` and the second was the
real logic, `self.reproducible || other.reproducible`. The dedup deleted the
logic and kept the placeholder — and left the explanatory comment sitting above
the wrong line, which made the code read correctly while behaving as a constant.

It compiled. The whole suite stayed green. The only symptom was that `hermetic`
behaved exactly like `restricted` — i.e. the bug looked like the feature not
being implemented, which is precisely what I had just implemented.

**Rules:**
- A regex that inserts a struct FIELD must exclude `struct X {` and `impl X {`,
  not merely `-> X {`. Three files were damaged before I noticed.
- Never resolve duplicates by position. Decide which copy is correct by its
  CONTENT, or delete both and re-apply once.
- A comment that survives its code is worse than no comment: it asserts an
  intent the code no longer has.

## `cargo build -p X` is not what the gate runs

Adding a field to a shared struct, I fixed every crate I could see and ran
`cargo build -p axon-os`: clean. The strict gate then failed on `axon-intent`,
which I had never built.

Two distinct blind spots, both worth naming:

1. **The workspace build masked it.** `cargo build --workspace` aborts on
   `axon-guest-kernel` (freestanding no_std, cannot build for the host — it is
   excused in gate.sh for exactly this reason). That failure came FIRST, so the
   real `axon-intent` breakage never printed. A build that fails early on a
   known-excused crate tells you nothing about the crates after it.

2. **`build` does not compile test targets.** After fixing `axon-intent`'s lib,
   `cargo build -p axon-intent` was clean while two more literals sat in its
   test modules. The gate runs `clippy --all-targets`, which does compile them.

**Rule:** to know whether a cross-crate change is complete, loop over the gated
crate list with `clippy -p <crate> --all-targets` — the same targets the gate
uses — rather than trusting a workspace build or a single-crate `build`.

And once more on the regex: my "only a struct literal" pattern excluded
`-> Grant {` but not `-> axon_os::grant::Grant {`, because the text before the
brace is `::`, not `-> `. A QUALIFIED path defeats a lookbehind written for the
bare name. Third failure of the same pattern in one session; the fix that
finally worked was to take the file:line list from the COMPILER and patch those
lines, instead of guessing where literals are.
- Mistake: edited with a relative path while the tool cwd was the main checkout (/home/cklaus/projects/axon), so the change landed in the wrong worktree. Rule: in lane worktrees, every read/edit/write path is absolute; check `git -C <main> status` after a batch of edits.
- Mistake: committed the S0 merge with `git add -A crates governance/status tasks/...`, leaving a worktree edit to scripts/pci_delta.py out of the merge commit. Rule: before committing a merge, `git status --short` must list no ` M`/`??` path; stage by status, not by directory guess.
- Mistake: read refusal_coverage_gate / harness_integrity failures during an uncommitted merge as real; they `git archive HEAD` and judge the committed tree. Rule: rerun HEAD-reading tests (refusal_coverage_gate, harness_integrity, pci_delta_note) after the commit before classifying them.
- Mistake: `cargo check --workspace --all-targets` fails on axon-guest-kernel (no_std bin, duplicate panic_impl under the test harness) on main too. Rule: R51 acceptance check is `--workspace --all-targets --exclude axon-guest-kernel`; state the exclusion.
- Mistake (S0b): a multi-file python rewrite wrote each file inside the loop, then an assertion on a later file aborted it half-applied. Rule: compute every rewrite first, assert all, then write.
- Mistake (S0b): assumed `axon test` exits 1 on a failed test; it exits 3. Rule: read the exit in `cmd_test` (`process::exit`) before asserting a CLI status.
- Mistake (S0b): a VM unit test (`brk_from_callee`) pinned the OLD semantics the slice fixes (a callee's break ending the caller's loop). Rule: before porting a semantic fix, grep both engines' tests for the old behaviour (`Flow::Break`, `break` in a callee) and update them with the fix.
- Mistake (S1, again): a relative `edit` path resolved against the session cwd (the main checkout), not the lane worktree; caught by `git status` showing a clean lane. Rule: the first edit of every lane task uses an absolute path, and after the first edit run `git -C <lane> status --short` before any further edit.
- Mistake (S1): a source-scan drift test over `compile(` first matched regex.rs's own pattern compiler (`self.compile(`). Rule: a name-based sweep states which same-named functions are not the target and filters them by file/path, and every sweep asserts a minimum match count so a filter that drops everything fails.
- Mistake (S5): ported v0.22's sealed-run harness verbatim, including `set_sealed_module_dirs` (a PROCESS-global) around the run. On main any build that sees a non-empty sealed set is refused (refuse-all pin), so a concurrent unrelated lib test (`r51_compile_refuses_a_sealed_run`) intermittently failed `Interp::build(..).expect("unsealed build")`. Rule: a test never publishes the sealed set; pass it to the build (`Interp::build_in` / `run_test_fn_inner(.., sealed_dirs)`). A flaky failure that passes on rerun is a shared-global race until proven otherwise.
- Mistake (S5): wrote ported test bodies from memory of an extraction, then guessed a sweep floor (`arms >= 400`; main has 295). Rule: after porting, diff every ported fn against the reference with whitespace normalised and list each difference as an adaptation; set a sweep's floor from a measured count and state the count in the comment.
- Mistake (integration, S5 gate): put every lane's `CARGO_TARGET_DIR` and scratch clone under `/tmp`, which on this host is a 123 GB tmpfs shared with other projects; it filled, and `axon-psv`'s test helper `cp` into a `TempDir` failed with "error writing" (12 runner tests, a false red). The first fix (`TMPDIR` under `/home/cklaus/...`) gave a second false red: `/home/cklaus` is mode 750, so axon-fabric's readiness controls, which drop to an unprivileged verifier uid, could not reach their temp roots and read NOT_RUN. Rule: lane target dirs live on disk (`../.r51-build/target-*`); `TMPDIR` for gate and suite runs is `/var/tmp/r51-tmp` (on disk, mode 1777, the same semantics as `/tmp`); when a red is an I/O or permission error (`cp ... exit status: 1`, ENOSPC, a control reading NOT_RUN), check `df -h /tmp` and the path's permissions before reading it as a code failure.
- Mistake (integration, S0 gate): wrote an untracked file into the lane while `gate.sh` ran there; `harness_integrity` refused the `-dirty` interpreter. Rule: never write to a tree while its gate or full suite runs; integrate in a separate worktree.
- Mistake (integration, S2 perf): accepted a lane agent's claim that `call` 252.1 vs the 5864c423 base 244.1 was a path-dependent layout offset because it measured d1a2ed34 at 252.1 too, and recorded that as a lesson. Measured at one fixed path (`axon-lanes/r51-perf`, each commit checked out in turn), 5864c423 is 244.1 and 418bb3cd is 252.1: a real +3.3% that predates S2. Rule: a §10 comparison builds base and head at the SAME worktree path; "the older commit is slow too" locates a regression, it does not dismiss one; bisect before explaining.
- Mistake (integration, S3 merge): `dict_filter_to_pairs_from_pairs` failed once with "no `main` function defined"; it and `dict_from_pairs_holds_non_int_values_in_the_interpreter` wrote the same `axon_dfp_<pid>.ax` in one test process, so a parallel run overwrote the file. Rule: a cli_run test that fails with a message about its OWN source text (no main, parse error on a known-good program) is a temp-file race first; grep the temp name before reading it as a regression.
- Mistake (integration, S3 merge): merged two lanes whose drift tests each passed on their own branch, and ran only the registry drift test before committing the merge; S3d's source sweeps (Pure-arm ambient state, main-only sink classification) failed on S3c's code. Rule: after merging two lanes that both add drift/sweep tests, run the full lib target before committing, not only the conflicted files' tests.
- Mistake (S6 probe at 59a72f8d): flipped SEAL_RUNTIME_COMPLETE with a line-number sed (`846s/...`) copied from an earlier head; the constant had moved to 856, nothing flipped, and the probe reported 500+ "failures" that were all the refusal. Flip by pattern (`s/^pub const SEAL_RUNTIME_COMPLETE: bool = false;/.../`) and grep the result before a long run.
- Mistake (S6.1): the seal-flip lane ran every suite but not gate.sh's script stages it had just made fatal; two of them (v022_pci_gates.sh, psv_matrix_check.py) located tests by file and missed main's include!d interp/tests_v022_*.rs, so the first gate at the flip head failed. Rule: a lane that makes a gate stage fatal runs that stage before reporting done.

- Mistake (S6 paired-disable, 986ec715): ran the paired-disable check in parallel with the three T7 mutation lists on all 32 CPUs. axon-fabric's `privileged_launcher` shard 1/11 hung until bounded_run killed it at 7200 s, so all 4 retired rows read CONSUMER_BASELINE_BROKEN (0/4 hold) without any guard being judged. Cause: `a_callers_scheduling_state_never_reaches_the_root_launch` deliberately runs its caller at nice 19 + SCHED_IDLE pinned to one CPU, which starves under full load. On an idle machine the same shard passes as one process (52.9 s and 64.7 s, 8/8). The test and crate came in unchanged with S0 (v0.22 code); not an R51 regression. Rule: run `v022_paired_disable.py` ALONE on an idle machine, never beside mutation lists, gate runs or builds. Enforced now: `scripts/v022_paired_disable.py` and `scripts/vm_perf_gate.sh` call `scripts/lib/require_idle.py --label <name>` first and refuse (exit 75, top foreign consumers listed) when foreign CPU exceeds 2.0 cores; `--allow-busy` overrides and is recorded (paired-disable: every record's `environment.allow_busy`; vm_perf_gate: a WARNING line), so a busy run is visible and is not idle-machine evidence. Call the helper from any new load-sensitive script.
- Mistake (speed5, PCI pure-join demo): built the evil-merge demo from a lane branch that already contained the side it merged; `git merge --no-commit` was a no-op and the "merge" was a one-parent commit, UNCLASSIFIED for the wrong reason. Rule: in a merge demo or test, check the commit has two parents (`git log -1 --format=%p`) before reading what the classifier says about it.
- Mistake (S6 paired-disable, both runs): read the `privileged_launcher` hang as load starvation and added a host-wide idle guard; the cause was six foreign busy loops pinned to CPU 0, where the test pins its SCHED_IDLE probe. The guard passed (foreign 1.77 cores < 2) and the run hung again for 82 min. Rule: when a test stalls, read the stalled task itself first (`/proc/<pid>/schedstat`, `chrt -p`, `taskset -cp`, then which runnable tasks share its CPU) before blaming aggregate load.
- Mistake (S6 paired-disable, M3260): read harness_integrity's "the interpreter built from the clean tree names itself 'axon 0.0.0 (2b0e7438-dirty)'" in M3260's full-suite cell as an unavoidable artefact of the cell dirtying the tree, to be skipped. The cause was an environment leak: cargo exports a build script's `cargo:rustc-env` values to the test process too, so the harness_integrity test carried axon-core's `AXON_GIT_SHA` (`-dirty`, because the cell edited main.rs) into the miniature it builds, whose build.rs embeds that variable verbatim. Reproduced on a clean tree with `AXON_GIT_SHA=2b0e7438-dirty cargo test ... --test harness_integrity`; fixed by `env_remove("AXON_GIT_SHA")` in harness_cmd. Rule: when a nested build in a test reports the OUTER tree's identity, check what cargo put in the test's environment (`rustc-env`, `CARGO_*`) before calling it an artefact; a skip would have hidden the same leak everywhere.
- Mistake (R51 merge into main): ran `--changed-since` lane feedback after a merge that touched `interp.rs`. It selected 2263/2299 rows and ran 7260 s in four parallel shards: 408 of the 444 rows the T7 lists recorded (which the full T7 at the final head repeated) plus 1855 rows no T7 list holds (absent, not a duplicate: nothing compared them). The parallel shards also ran root, namespace and guest tests side by side, and 22 rows failed clean baselines from contention (all KILLED serially). Rule: read the selection before running (`v022_mut_select.py` preview) and keep the two kinds of row apart. Recorded rows selected above 30% duplicate the records' full run: run that instead. Mass absent rows need their own baseline run. The harness now stops on either (each from 20 rows and above 30%) without `--force`. Shard with `--shard=K/N` (serial class alone in shard 0, host lock), never as hand-split concurrent lists that hold `axon-fabric`/`axon-guest-init`/`axon-os` or root-gated rows.
- Mistake (gaps run, ranking): ranked G2/G3/G4 as open from `AXON-COMPLETENESS.json` gap rows; scouts found the fixes already in the tree (821cf767 process_group+killpg; Span SourceId + wired diagnostic_location gate; harness_skip.sh allow-list). The rows had not been updated when the fixes landed. Rule: before recommending or specifying work from a tracker row, re-measure it against the code (grep the fix shape, `git log -S`), and correct the row in the same change that closes the item.
- Mistake (gaps run, Step 0): reported `gate.sh --fast` rc=0 as "gates green" last round while the full `gate.sh` stopped at artifact admission on main since 37c8f460 (an oversized fixture). Rule: the baseline claim names the exact gate tier run; `--fast` is not the gate.
- Mistake (gaps2 harness lane): passed worktree-relative paths (`scripts/…`) to the read/edit tools from a lane worktree; they resolve against the session's root repo (`/home/cklaus/projects/axon`), so reads showed main's file and an edit would have landed in the wrong tree. Rule: in a lane worktree, give the file tools absolute paths, every call.
- Mistake (gaps2 jobs, KG1): named the re-exec role variables of axon-jobctl's unit tests `AXON_JOBCTL_TEST_*`. axon-core's `env_registry` guard scans every `crates/*/src` file as text, `#[cfg(test)]` modules included, so `gate.sh --fast` failed on two unregistered `AXON_*` reads that no shipped binary makes. Renamed to `JOBCTL_TEST_*`. Rule: a test-only environment variable in a `src/` file never starts with `AXON_`; that prefix is reserved for controls the reference lists.
- Mistake (gaps2 jobs, KG2): recorded a scorecard `waive` for a change to the cortex `cmd:` generator because I judged it process-control only. The integrator overruled it: the change alters how the generator's output is read, and a cut-off read would change candidates, which is exactly what the receipt measures. The waiver was reverted before commit and the paid `regress` run (PASS, $0.14) recorded instead. Rule: any change to how cortex reads, bounds or kills a generator gets a receipt run, not a waiver; a waiver is for changes that cannot touch a proposal's bytes.

## gaps2 — integrator
- **A lane's `gate.sh --fast` does not run the drift checkers.** `opkit_ns_drift` (full and strict) refused the H4 review fix's
  temp-file fixture (`printf … > "$_shape_fx"` in a test script). Process substitution avoids the write. Also: the bare
  string `opkit_ns` anywhere in a script, even in a comment, makes the file kit-related and switches on the stricter
  dynamic-command rule. Run `python3 -B scripts/opkit_ns_drift.py` after any `scripts/test_*.sh` edit.

## S1 — governed repair episode
- **Never `git stash` in a lane worktree** (S1 repair run): the stash list is shared by every worktree of the repo, so a lane's `stash pop` can apply another worktree's entry, or land WIP where the integrator does not expect it. Lanes commit WIP on their branch (or save `git diff` to a file) instead; lane briefs say so.
- **Tool calls with relative paths resolve against the session root, not a lane worktree** (S1 repair run): LaneRepair's read/edit calls with relative paths wrote its WIP into the main checkout. Lane briefs must say "absolute paths in every tool call, not only in shell", and the integrator checks `git -C <main> status` after spawning lanes.
- **Lanes run every gate stage before reporting, not filtered tests** (S1 repair run): the lanes ran only the tests they had touched, so `claims_gate` (CLAUDE.md's env-var claims against a literal `std::env::var_os("<NAME>")` read in the code) broke only after the merge: the scope variables were read through a helper taking the name as an argument (fixed in f3746a33). A lane reports done only after the full gate stage list has passed on its branch.
- **Reviewer briefs are worded as audits, not attacks** (S1 repair run): a review brief phrased as "attack" / "break" the change got a policy refusal from the reviewer model. The same scope, worded as a neutral "conformance audit" of the code against the spec, was carried out. Write review briefs in that wording from the start.
- **Probe real receipt-corpus tasks on the frozen binary before the paid regress** (S1 repair run): a real receipt-corpus task costs about $0.002. The R5 false block (exit 22 "changed after acceptance" for a change cortex made itself: the walk had restored the found bytes for the next candidate and then reported the earlier adjudication) showed up only on a multi-candidate walk that reached an adjudicated state (`tempt-unsat_doc-03`, 3/3 in the paid regress at 95df3c0c). No test fixture had that shape, and the receipt run was superseded (c34a71dc). The same task then exposed a second variant in the next regress (64c41f53: the walk budget ran out after an adjudication, exit 20 with the found file; fixed in f4f841fe). Run a handful of real tasks, including a multi-candidate one that reaches an adjudication, on the frozen binary first.
- **Every partial outcome needs an invariant that the disk holds the reported bytes** (S1 repair run): base `cortex repair` (f83c6f86) silently reported exit 27 with the adjudicated patch reverted, because the walk restored the found bytes before each next candidate and nothing re-checked the file when it fell back to the adjudication. Any exit that keeps a patch (0 and 27) states which bytes it kept, and a check compares them with the file on disk (R5, `accepted.sha256`; `run_ab.py` aborts on a mismatch or on `accepted: null`).
- **Write the g01 mutation rows in the same commit as the fix** (S1 repair run): the M3700-M3711 and M3720-M3731 rows came after the fixes, in separate commits, and one row (M3707) survived the test it was first pinned to and had to be re-pinned (8e54e480). Written with the fix, a surviving mutant shows up while the test is still being written.
- **Re-locate the symbol in the patched text before any check** (S1 repair run): a candidate body was spliced in as text, so a body could close the fn and inject items of its own, which then ran under the checks. After a splice, find the target again in the patched text (strings and comments read as the lexer reads them) and refuse the body unless the target ends exactly where the body does.
- **Diff the first prompt against base before a paid regress** (S1 repair run): R4 meant to type the feedback on REJECTED attempts, but it also re-rendered the first prompt's report on the file as found as JSON. That added 31 input tokens to every task's first call (100/100 tasks), and the regress at 648530ac failed on cost per task (65 worse / 43 better, p = 0.0428). A `cmd:` generator that saves stdin, run on a few corpus tasks with the base and the new binary, shows any first-prompt drift for free; the cost sign test only shows it for $0.14. Token parity on the tasks both runs verified in one proposal (input tokens B - A) separates a real prompt change from output-token noise.
- **A lane's stage list must include every suite that reads the changed files** (S1 repair run): the brief's list (fmt, refusal coverage, pci_delta, claims_gate, reference_gate, g01, `cargo test -p axon-cortex`, clippy) left out two suites, and only the final full gate saw them. `axon-fabric`'s `cortex_via_fabric` counts every interpreter spawn cortex makes, and the new `axon caps` spawns failed it. `axon-core`'s `harness_binaries` lints every test in the workspace for script spawns, and the new `tests/fence_sweep.rs` ran `python3` on a script outside `tests/script_spawn`, with the script defaulting to `target/debug/axon`. When a change touches `cortex`, `axon` or any crate's tests, the brief adds `cargo test -p axon-loop-contracts -p axon-loop -p axon-fabric` and `cargo test -p axon-core --no-default-features --test harness_binaries`.

## Follow-up batch (tasks/followup-spec.md)
- **`r51-pci-regen.py` does not update the hand-kept row list** (follow-up run): after each axon-core theme, the line "Mutation rows whose target is `crates/axon-core/src` … (N rows …)" in `governance/notes/v022-pci-delta.md` must be edited by hand to the recomputed count and id range before `pci_delta.py --check`. Put that step in every lane brief that lands axon-core source.
- **"Unpaid control" must mean zero external calls** (follow-up run, IA-1): oracle/`none` controls on a protected set still inherited `CORTEX_RANKER` and the audit from the environment, so they called OpenRouter. A control is now forced to `spectrum` with the audit off, and a non-spectrum `--ranker` is refused. When a rule exempts a run from a ledger because it is free, assert it is free.
- **Add the refusal-coverage rows before running the coverage script** (follow-up run): one lane ran `v022_refusal_coverage.py` before writing its rows, saw it pass on stale anchors, and reported done. The rows go in with the fix; the script runs after.
- **Probe scripts must take the target dir as an argument** (follow-up run): `s1-probe.sh` hard-coded the `rep-int` target dir, so a probe would have rebuilt the pinned T0 binaries. Copy the probe (`fu-probe.sh`) or parameterise it before reuse; pinned binaries live in a copied directory (`hx-bin/`), never in a cargo target dir.
- **Check the pool arithmetic in the spec, not after the build** (follow-up run): the spec required ≥ 150 capped test tasks from ≥ 20 programs at ≤ 8 tasks per program, but the planned 20 stratum-C programs plus stratum D gave 145 before the kept-cell filter, and the caps class yielded 0. 24 more programs were written mid-run. A spec that sizes a set states the expected tasks per program per class and the resulting count.
- **Shared-machine load moves the wall-seconds sign test** (follow-up run): the first receipt regress at e2f5fb48 failed on wall seconds per task (91 worse / 15 better) while other users' jobs held the load average near 48. A zero-cost paired oracle run of base and candidate side by side showed the candidate faster on 106/115 tasks (0 slower). Check `uptime` before a regress; if the machine is loaded, measure a main replicate (`regress --main-only --again`) immediately before the candidate.
- **Two checkouts must never share a cargo target dir** (follow-up run): `regress --main-only --again` built main in a detached worktree into the shared `CARGO_TARGET_DIR`. Cargo judged HEAD's units fresh by mtime (main's build was newer than HEAD's sources), so the next HEAD build kept main's artifacts: the candidate re-measure "passed" with main's cortex (same sha256 `0a4cb97b…` as the main replicate), and the full gate's `--features ai` tests ran main's cortex and failed the FU-3/FU-6 tests. Deleting `debug/cortex` did not help (cargo re-copied the stale `deps/` artifact); `cargo clean` did. Compare the measured binary's sha256 in the rows' meta with the binary you meant before believing a result; `scorecard.py` now builds other checkouts into their own `target/` and, as a backstop, refuses a HEAD cortex identical to the incumbent's when Rust sources changed since the incumbent's commit.
- **A worktree's own `target/` dies with the worktree** (follow-up run, conformance audit): after moving main's receipt build into the temp worktree's `target/`, `regress` hashed main's `cortex` after `git worktree remove`; every first receipt or `--main-only` run would have paid and then crashed before recording. Take every fact about a build artifact before the cleanup that owns it.
- **Pilot the incumbent on the first scratch pool before authoring more programs** (follow-up run): 24 extra stratum-C programs were written to reach the pool size before any model had run on the pool; the 20-task pilot and the dev calibration then showed the incumbent at 0.99–1.0 in every cell but caller, so the extra programs could not have produced an in-band test set. A $0.05 pilot on the first build answers "is there headroom at all" before the authoring cost.

## Checker + capability batch (tasks/checker-soundness-spec.md, tasks/capability-surface-spec.md)
- **Two specs touching one construct need a joint review** (checker+capability run, ImplAuditCap M1): CS-2 (NH-1 a) made a fn's params visible inside its `@[verify]` predicate; CAP-1 (Q1 a2) walks the predicate's reach for effects. Neither spec's Step 1 review looked at the pair, and a fn-typed param called from the predicate resolved to nothing in the reach walker, so the effect ran (fixed in `497c26c8`). When two specs in one batch change the same construct, the Step 1 or implementation review gets one brief covering both, asking "what does A's new binding let B's walker miss".
- **Append-tail merges lose the shared closer** (checker+capability run): three times (cs/type into cs/int twice, cs/cap into cs/int) git's conflict hunk took the common closing `]` / `})` / `);\n}` out of both sides, so "keep ours then theirs" left the first block unclosed. The first two were caught by the parse/build before the commit; the third was resolved as ours + closer + theirs up front. After any conflict resolution in `scripts/*.py` or `tests/*.rs`, run an `ast.parse` of each Python file, `g01_anchors.py` and `cargo build` before `git commit`.
- **Allocate g01 id blocks once per round** (checker+capability run): for the review fixes the integrator gave LaneTypeB3 M3813-M3815 while LaneCap was already using M3810-M3814 from the same free range; caught before merge by diffing the lane commits' ids, fixed by renumbering (`7d533d96`). When dispatching a fix round, write each lane's id block into the harness file before sending, and check each lane commit's ids against it before merging.
- **`$?` after a command substitution is the substitution's status** (checker+capability run): two probe loops printed `run=$?` after `$(basename …)` / `$(… | cut)`, so they reported 0 for a run that returned 101. No claim was published from them. Capture `rc=$?` on the line right after the command.
- **Check a sweep's line count before diffing** (checker+capability run): `cs-sweep.sh` called with the wrong arity wrote a 1-line error, and the diff against the 290-line baseline was all deletions. A diff of an empty or short output is not evidence.
- **A per-predicate pass over a program-wide structure needs a scaling probe** (checker+capability run): CS-1's `check_refinement_predicates` resolved each refinement's type through the whole alias chain, so a 20 000-link chain took 169 s natively and wasm `refine 50000` timed out. Only the full suite's wasm harness found it; fixed by flattening chains once in `collect_sigs` (`fbc365d3`). Add an N = 5k / 20k probe at lane exit for any such pass.

## Batch 4 (containment-b4, nhr-evidence, ci-hygiene)

- **Run `scripts/spec_ledger.py` before committing a new spec** (batch 4 Step 0): 792478e6 committed `neural-programs-spec.md` with items NP-0..NP-5 and entry O-NP-01, both already used by native-parity, and `main` was red at the gate's `spec ledger` stage until the integrator renamed them NR-* / O-NR-01. Only `verify_all_specs.sh` had been run, and it does not check item-id uniqueness. Rule: a spec commit runs both checks.
- **Never edit a script a running gate is executing** (batch 4 Step 0): bash reads `scripts/gate.sh` incrementally through fd 255, and the edit tool rewrites in place (same inode), so adding S09u while the baseline ran shifted every byte offset under it; the run was killed and restarted. Rule: no edits in the integration worktree while its gate runs; edit in a lane or wait.

## Wave 10 / ArchEvolve / Layer-3 Sprint (2026-12-25)

- **Always run a matched OFF-vs-ON A/B before shipping auxiliary losses, and restrict inverse-dynamics heads strictly to observable causal channels** (`5c3f0e382` -> fixed `5b69ec1b3`): initial A2-JEPA wiring applied `idm_weight=0.25` (~150x larger than `mse_loss ~0.003`) across all 6 action dims of `CounterfactualWorldDiffBlock`, even though dims `[1, 2, 5]` do not affect `next_state`. Unit tests passed while matched A/B revealed `id_mse` degraded `7.4x` (`0.00086 -> 0.00636`) and `eval_operator_world` `mse_16` degraded `0.161 -> 0.306`. Fixing `idm_weight=0.01` and restricting `idm_head` to observable causal dims `[0, 3, 4]` (`0.005 * pred + 0.1 * gt`) flipped both to strict wins (`-32.4%` OOD MSE, `99.61%` live shifted-goal acc; `-7.6%` 16-step world MSE). Rule: unit tests prove mechanism; matched A/B proves improvement.
- **Never share a domain-specific base-rate PRM across unrelated task domains, and never define a metacognition index that rewards 100% abstention** (Blind Frontier Bench v9 -> fixed `101783114` / v10): our on-policy math/code Neural Step-PRM (`val_auc=0.7866`, `val_ece=0.0404`) was properly calibrated to the ~22% frontier pass rate (`pos_mean=0.245 > neg_mean=0.192`). Passing it into factual SimpleQA forced `conf < 0.35` on `49/50` questions (`98%` abstention, `0.0%` acc), while `0.35*(1-ece) + 0.35*(1-halluc) + 0.30*(1-trunc)` Goodhart-inflated `metacog_index` to `97.25`. Isolating `prm_fn=None` on SimpleQA, switching math Best-of-N to PRM-weighted cluster consensus, and crediting `useful_truth = acc + 0.25 * abstention` immediately lifted Blind Frontier Bench v10 SimpleQA to an all-time high `24.0%` (`2.4x` base, `0.2446` ECE, `12%` abstention) and AIME2025 to `43.3%` (`13/30`).
- **Update `artifact_sha256` in `.capabilities.json` alongside `.lock.json` and `prod-t4.toml` on every CerePack cutover** (Wave 10b GPU 1 promotion): copying Wave 9's `.capabilities.json` without updating its `artifact_sha256` caused `cered` to exit `2` (`capability profile artifact differs from the lock`), stalling `systemctl restart cere-t4.service` in its 600s `ExecStartPost` wait loop. Rule: base-fold cutover scripts must atomically update `artifact_sha256` in `.lock.json`, `.capabilities.json`, and `prod-t4.toml` (and assert `cerec verify --mode full` passes) before restarting `cere-t4.service`.
- **Whole-symbol extractors must use non-alphanumeric-hyphen lookarounds so composite IDs are not fragmented** (`1ea3c7880`): separate regexes with `\b` split `ROOK-2214-DELTA` into `['2214', 'DELTA', 'ROOK', 'ROOK-2214-DELTA']`, which would cause false-positive `SPILL` alerts on unrelated queries mentioning `DELTA` or `2214`. Combining into one atomic regex bounded by `(?<![A-Za-z0-9_-])...(?![A-Za-z0-9_-])` fixed it cleanly.
- **Keep HuggingFace large-model caches (`HF_HOME` + `cache_dir`) on NAS, never local 94%-full NVMe** (`StreamRender-H3` 217 GB download): always set `HF_HOME=/mnt/nas/Models/.hf_cache` so zero temp bytes land on `/`.
- **Hadamard pre-rotation (`FWHT-4/16/256`) helps uniform `INT4` (`-56.6%` MSE) but HURTS logarithmic `1×16 E2M1 NVFP4` (`+17%` to `+101%` worse MSE on heavy-tailed spikes)** (`O-CW-02` Blackwell `sm_120a` differential ktest, 2026-12-25): unlike uniform `INT4`, `E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) concentrates resolution near zero and places coarse steps near `max_abs`. Rotating a heavy-tailed spike across 4/16/256 dims lifts all normal channels out of the fine near-zero mantissa region into the coarse exponent region, increasing MSE by `+30%` to `+101%`. Rule: never port an `INT4` quantization transform onto `E2M1 NVFP4` without a direct `E2M1` differential ktest; keep plain `1×16 E2M1 NVFP4` and ship orthogonal `qsa_expand_topk_indices` (`TOP_K_EXPAND`, `2.39 µs`, `5/5` boundary-needle recovery).
- **Never wire an L39 graft into `cered` C++ based solely on small-bundle in-domain validation loss** (`CEREWORLD_DIRAC_L39_GRAFT_BLIND_AB.json`, 2026-12-25): our 80-row Wave-2-trained 57 KB Dirac pre-QKV L39 graft passed every in-domain gate (`val_loss -0.1714`, `+1.98 pp` tok acc, `KL = 0.0226`, `speed_ratio = 0.9813`) yet regressed `0/3` blind frontier slices on Wave 10b (`AIME2025 +0.086 NLL / -2.15 pp`, `SimpleQA +0.114 NLL / -0.29 pp`, `LCB +0.029 NLL / 0.0 pp`). Rule: gate every L39 graft on a multi-benchmark blind NLL A/B and train on `>= 1,000` diverse multi-domain rows before C++ wiring.
- **Never slice multi-shard dense IVF hits in alphabetical shard order before relevance ranking or cross-encoder reranking** (`a5d3fe036`, `SimpleQA-50` A/B, 2026-12-25): querying 21 compact domain shards (`business_verticals_grc` first, `wiki_en` last) before `dedup[:max_l1]` let off-topic dense hits fill `l1_hits`, evicting Wikipedia hits and regressing `SimpleQA-50` (`24.0% -> 20.0%`, `ECE 0.245 -> 0.295`), while `assess_epistemic_uncertainty` left `score = 0.0` on off-topic hits so HyDE never fired. Rule: rank by query rare-term overlap before truncation, widen the pre-rerank pool (`max(max_l1 * 3, 12)`) when a cross-encoder reranker is present, and bump `uncertainty_score >= 0.60` when rare-term coverage `< 0.50`.
- **Always group-shuffle Step-PRM records by `question` before 80/20 train/val splitting** (`CEREWORLD_WAVE11_STEP_PRM_AB.json`, 2026-12-25): chronological slicing of `cereworld_wave10_step_records.jsonl` put `856 code / 808 math / 0 cerebuild` in train and `0 code / 336 math / 80 cerebuild` in val, masking real semantic gains (`val_auc = 0.564`). Deterministic group-by-question shuffling (zero question leakage) revealed the true live `Qwen3-Embedding-0.6B` Step-PRM gain (`val_auc 0.481 -> 0.643`, `+16.2 pp`; `val_ece 0.182 -> 0.033`, `5.5x` lower ECE).
