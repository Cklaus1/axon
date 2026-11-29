# xlang-route - spec (XL-0..XL-5): write it in Rust or Python first, then translate to Axon?

**Status: PARTIAL 2026-11-28: XL-0..XL-5 built (lane `xl/a` `3335a108`, lane gate rc 0 at `971d565e`, audit
`AuditXLI` fixes merged in `68687bb0`); runs XL-R1..R3 open ($0 on CERE, one CERE run at a time).** Authorized
2026-11-28 (human "lets measure", answering the offer to add a Rust arm and a translation lever and measure them).
- The question it answers: "why Python vs Rust?" (2026-11-28).
- The build started after Step 1 and after `lv/int` merged to `main` (`5e367a19`). Anchors below are at `main`
  `9b815f30`; §7 lists where `lv/int` moved them (now on `main`).

**Step 1 review (2026-11-28):**
- `AuditXL` (conformance): 18 findings, XLA-01..XLA-18 (0 blockers, 10 major, 8 minor).
- `DevloopXL` (dev-loop/cost): 11 findings, XLD-1..XLD-11 (1 blocker, 3 major, 7 minor).
- All are accepted except one part of XLD-10 (the hardlink sysroot copy is declined; see XL-0).
- Every disposition is inline as `[REVISED: XLA-#/XLD-# ...]`.

**Question.** Is a route that first writes the program in another language, then translates it to Axon, better than
writing Axon directly? Per (task, seed) unit:

$$P(\text{Axon verified via } X) = P(X \text{ accepted}) \times P(\text{translation verified} \mid X \text{ accepted})$$

`[REVISED: XLA-06 - the factors are quoted as the metric they are; counts from AG-5 rows, run
20261125-211816-ag-card4]`:
- **Python, first factor:** P(Python accepted) = 1410/1440 = 0.979 (FT-pass 0.848, Solve@3 0.910).
- **Rust, first factor:** not measured.
- **Translation, from either language:** not measured.
- **Direct Axon:** D = card 4 `verified` = 975/1439 = 0.678 (FT-pass 0.366; 1 infra row).
- **Break-even:** the Python route beats D only if P(translation verified | accepted) > ~0.69.

**Source:** the user's conversation of 2026-11-28 (no opportunities entry). The facts below were probed on
2026-11-28 by the integrator and confirmed by `AuditXL` in `/var/tmp/r51-tmp/xla`:

- **The compiler.** `RUSTC = /root/.rustup/toolchains/nightly-2026-07-11-x86_64-unknown-linux-gnu/bin/rustc` gives
  1.99.0-nightly (375b1431b 2026-07-10), the repo's `rust-toolchain.toml` pin. `[REVISED: XLD-4, XLA-02]`
  `~/.cargo/bin/rustc` is a rustup proxy: outside the repo it resolves to the default stable 1.99.1, and inside bwrap
  it does not exist.
- **The compile sandbox.** It needs these binds:
  - `--ro-bind <sysroot> <sysroot>`;
  - `--ro-bind /etc/alternatives /etc/alternatives` (`/usr/bin/cc` -> `/etc/alternatives/cc`; without it rustc
    says "linker `cc` not found");
  - a writable `--bind <ws> /w` holding `main.rs` `[REVISED: XLA-01 - BWRAP_BASE's --dir /w is read-only after
    --remount-ro /; without the bind rustc says "couldn't read main.rs"]`;
  - `/proc` (already in `BWRAP_BASE`; without it rustc cannot load `librustc_driver`);
  - `--tmpfs /tmp` is defensive (rustc compiled without it once `/w` was writable). If kept, it goes before
    `--remount-ro /`. HOME is not needed.
- **Compile time:** 0.1-0.76 s for a 10-line program at load average 17-66.
- **The run sandbox** is the arm-c one unchanged (`gv.py:493-497`), observed through bwrap:
  - `std::process::exit(3)` gives rc 3;
  - a panic with `-C panic=abort` gives rc 134 plus `panicked at`, also from a spawned thread and on overflow;
  - a stack overflow gives 134 with "has overflowed its stack"; `abort()` gives 134 with empty stderr;
  - a write to `/w` fails with os error 30 and a TCP connect with 101, both matched by `PY_DENIAL`;
  - `/etc/passwd` is NotFound;
  - `env::vars()` is `PY_ENV` + `PWD`.
- **AG-5 artifacts:** the run dir holds the Python transcripts (240 per seed, all with `rounds[-1].source`) and the
  accepted Axon programs (`cand/s<seed>/programs/<id>.ax`).
- **The card-4 binaries are gone.** The run's `cand` bins dir (`.doc-build/ag5-cand/debug`; pins `b2d22ab3`, card
  `b17f46c2...`, `prompt_set_sha256` `6dbd1385...`) no longer exists. The checker is unchanged since:
  `git diff --stat b2d22ab3 main -- crates/axon-core crates/cortex crates/axon-intent/src` is empty.

**Out of scope:**
- **Any change to the product generator's default.** `axon-intent` without `--reference-program` writes byte-identical
  prompts (XL-3).
- **Languages other than Rust and Python.**
- **Fine-tuning.**
- **A history.jsonl trend row.** These runs are descriptive one-offs, not AG releases.
- **The grammar lever.** Translation runs use plain card 4, with no LV lever.

## 1. Tiers

| Item | Tier | What |
|---|---|---|
| XL-0 | P0 | `gv.grade_rust`: sandboxed compile + per-example runs; one example runner shared with Python |
| XL-1 | P0 | Rust source arm (`r`): arm c's loop parameterised by language; the Python path unchanged |
| XL-2 | P0 | `ae.py xlang run`: source-language arms over the frozen set; Python reusable from a prior run only with a proof |
| XL-3 | P1 | `axon-intent compile --reference-program FILE --reference-lang L`: the source shown in every round's prompt |
| XL-4 | P1 | `ae.py xlang translate`: the Axon loop on every accepted source; direct baseline reused only with a proof |
| XL-5 | P1 | `ae.py xlang report`: both factors, end-to-end, paired CIs, tokens and wall per route |
| XL-R1..R3 | runs | Rust arm (R1), translate from Python (R2), translate from Rust (R3); $0 on CERE, one CERE run at a time |

Repair-digest note: none of XL-0..XL-5 touches the repair loop. `cortex` and `axon-core` are not touched, so there is
no receipt regress.

## 2. Items

### XL-0 (P0) Rust grader

**Change** (`gv.py`):
1. **One example runner.** Factor `run_python_example` (`gv.py:562-622`) into `run_example(host_w, argv, ex, cap,
   fault_of)`. Staging, diffs, `stderr_tail`, `scope_denied` and the early break stay as they are.
   `run_python_example` becomes a caller with the Python argv (`bwrap_argv`, `gv.py:538-559`) and
   `fault_of` = the `/gv/fault/raised` marker.
2. **`RUST_SYSROOT`** is the constant path above and `RUSTC = RUST_SYSROOT + "/bin/rustc"`. `[REVISED: XLD-4,
   XLA-02]` Never resolve rustc through PATH. If `RUSTC` is missing, refuse with "xlang: RUSTC not found".
3. **`compile_rust(src, ws)`:**
   - `ws` is created by `tempfile.mkdtemp(prefix="genviab-rs-")` and holds only `main.rs`.
   - argv: `[BWRAP] + BWRAP_BASE + ["--ro-bind", RUST_SYSROOT, RUST_SYSROOT, "--ro-bind", "/etc/alternatives",
     "/etc/alternatives", "--tmpfs", "/tmp", "--bind", ws, "/w", "--chdir", "/w", "--unshare-all",
     "--die-with-parent", "--remount-ro", "/", RUSTC, "--edition", "2021", "-C", "opt-level=2", "-C",
     "overflow-checks=on", "-C", "panic=abort", "-A", "warnings", "--error-format", "short", "-o", "/w/main",
     "main.rs"]`. `[REVISED: XLA-01]`
   - env `PY_ENV`; timeout `RUST_COMPILE_TIMEOUT = 60` s.
   - `overflow-checks=on` matches Axon's `i64`, which panics on overflow, so a source that relies on wrapping is not
     "accepted" for translation.
   - `panic=abort` makes a panic on any thread one observable status.
   - It returns `(ok, tail)`. `tail` is the first 8 non-empty `error` lines.
   - A timeout is `ok = False` with tail `rustc timed out after 60 s`. `[REVISED: XLA-05]` The caller counts it in
     a `compile_timeouts` row field.
4. **`RustBuilds`:** a per-task-trial cache from source sha256 to a compiled `ws`, used as a context manager whose
   exit removes every `ws` (`shutil.rmtree`, as `gv.py:566,622`). `[REVISED: XLA-05, XLD-9]`
   - So round 0's visible grade, its visible+hidden grade and the final grade compile each distinct source once.
   - The binary never leaves its `ws` (a toy release binary is ~4.5 MB).
5. **`grade_rust(task, src, which, builds, cap=STDOUT_CAP)`:**
   - A compile failure returns `stage: "check"`, the shape of Python's `SyntaxError` (`gv.py:628-632`).
   - Otherwise each example runs `--ro-bind <ws>/main /w/main` with the same fs_read/fs_write binds as `bwrap_argv`,
     then `BWRAP_TAIL`, then `/w/main`.
   - **Fault:** `status == 134` (bwrap reports SIGABRT as 128+6). `[REVISED: XLA-04 - -6 never occurs; a stack
     overflow and abort() are faults too, like Python's RecursionError.]` It fails the run whatever the expected
     exit. `ended` is "panicked (a fault: fails whatever the exit status)" when stderr holds `panicked at`, else
     "aborted (a fault: ...)".
   - A program can only produce 134 by failing, so the rule has no false pass.
6. **`RUST_PIN`** = sha256 of `RUSTC -vV` output + `realpath(RUST_SYSROOT)`. `[REVISED: XLD-4, XLD-10]`
   - XL-2/XL-4 check it at start and before each seed, and refuse on a mismatch (no rows for that seed).
   - The PREREG entry records `RUSTC`'s absolute path and the pin.
   - `[REVISED: XLD-10 part declined]` No sysroot copy, not even the hardlinked one. `rust-toolchain.toml` pins a
     dated nightly, nine toolchains already coexist, and a bump installs a new directory; the per-seed check
     catches an uninstall.

**Fail-first selftests** (`selftest.py`, new `rust_grader` group; fixture tasks like `gv3_intent`,
`selftest.py:402-450`):
- (a) `std::process::exit(1)` on an example expecting exit 1 passes.
- (b) `panic!()` on the same example fails with "panicked".
- (b2) `std::process::abort()` fails with "aborted". `[REVISED: XLA-04]`
- (c) An i64 overflow computed from `std::env::args().count()` fails (overflow-checks).
- (d) A compile error gives stage `check` with `E0308` in the tail.
- (e) A write to `/w/x`, a TCP connect and an `/etc/passwd` read all fail, with `scope_denied` true for the write.
- (f) The printed `env::vars()` key set equals `sorted(PY_ENV) + ["PWD"]`, the same set as arm c's env case
  (`selftest.py:400-401`). `[REVISED: XLA-03]`
- (g) An infinite loop times out at `PY_TIMEOUT`.
- (t) `RUST_PIN`'s `-vV` text contains `nightly` and `2026-07-10`. `[REVISED: XLD-4]`
- (u) After a `grade_rust` with `RustBuilds`, no `genviab-rs-*` dir is left under `TMPDIR`, and two grades of one
  source call rustc once (counted through a wrapper). `[REVISED: XLA-05, XLD-9]`

**Guards, not fail-first** `[REVISED: XLD-6]`:
- (h) Python's existing `B3-1` / `arm c` cases pass unchanged.
- (h2) `run_python_example` results on the fault fixture equal a JSON generated from `main`'s `gv.py` and committed
  in a commit *before* the refactor.
- (h2) is shown live by a hand mutation (one diff line changed in `run_example` -> (h2) FAILs), recorded in the lane
  NOTES.

**Acceptance:** (a)-(g), (t), (u), (h), (h2) pass, and `python3 -B selftest.py` is green.

### XL-1 (P0) Rust source arm

**Change** (`genviab.py`):
- `run_arm_c(a, task, out)` (`:665-737`) becomes `run_arm_src(a, task, out, lang)`, with `lang in ("python", "rust")`.
- `run_arm_c` stays as the `lang="python"` call; `task_row` (`:840-843`) dispatches arm `c` and arm `r`.
- **Per-language parts** `[REVISED: XLA-12 - the repair fence is listed]`:
  - **Prompt.** `src_prompt(task, lang)`: Python returns `python_prompt` (`:608-625`) unchanged. Rust uses the same
    task, inputs, outputs, authority and examples text, and replaces only the `## Answer` paragraph: "Reply with the
    complete Rust program and nothing else (bare source or one ```rust block): one `main.rs`, edition 2021, standard
    library only, no crates. It runs with its own directory as the working directory; use the paths exactly as
    given. Its exit status is the result: 0 for success (`std::process::exit` for any other). Integer overflow
    panics, as in a debug build."
  - **Repair prompt fence:** ```` ```{lang} ```` (today hard-coded ```` ```python ````, `genviab.py:715-717`).
  - **Source extraction:** `strip_python` (`:628-630`) for both: last fenced block, else the whole text.
  - **Feedback:** Rust stage `check` gives `"Rust rejected the program:\n{tail}"`. Otherwise `py_feedback`
    (`:633-650`), whose text names no language; it carries the panic line in `stderr_tail`.
  - **`exception_types`:** for Rust, `"panic"`/`"abort"` per faulted run, and the first `E\d{4}` per check failure
    (else `"compile-error"`).
  - **Empty generator:** `EMPTY_RS = "fn main() {}\n"`. `[REVISED: XLA-13]`
- **Outputs:**
  - the transcript is `{id}.r.json` with schema `genviab-src/1` and `"lang"`;
  - rows get `bin: "rust"`, and Rust rows carry `scope_denied` and `compile_timeouts` (Python rows keep their keys);
  - `driver_env` (`:428-451`) gets `GENVIAB_ARM=r`, so call rows say which arm.

**Fail-first selftests:**
- (j) The Rust prompt differs from the Python prompt only after `## Answer`.
- (k) `--generator oracle` on arm r refuses ("arm r has no oracle").
- (l) Arm r with a scripted fake driver: round 0 is a compile error and round 1 a correct program. The result is
  `accepted`, `first_green_round` 1, `round_stages ["check", "examples"]`, and round 1's prompt contains
  ```` ```rust ```` and not ```` ```python ````. `[REVISED: XLA-12]`

**Guards** `[REVISED: XLD-6, XLA-11 - there was no existing arm-c row comparison to cite]`:
- (i) The Python round-0 prompt sha on the `gv3_intent` fixture equals a value pinned from pre-change code.
- (i2) Arm c on the selftest's `FakeCere` (`selftest.py:1230`, `--generator http`) over the fixture set: rows minus
  `wall_s` equal a JSON pinned from pre-refactor code (a fixture committed before the refactor).
- Each guard is shown live by a hand mutation (one character added to `python_prompt` -> (i) and (i2) FAIL),
  recorded in the lane NOTES.
- `[REVISED: build 2026-11-28 (XLI-5): (i2) also pins each row's call-log `prompt_sha256` list (the prompts the
  fake CERE received), not only the rows. Arm r refuses `--set once`: the once set's PREREG pins arms a and c.]`

**Acceptance:** (i), (i2), (j)-(l) pass.

### XL-2 (P0) `ae.py xlang run`

**Change** (`ae.py`; new subparser next to `run`, `:985-1017`):
```
ae.py xlang run --set-dir DIR --label L --langs rust[,python] --seeds 0,1,2,3,4,5
               [--python-from RUN_ID] [--generator http --model M ...] [--parallel N] [--until/--ignore-blackout]
```
- **Shared with `cmd_run` (`:486-675`):** the PREREG frozen/manifest pin, the series pin, the blackout window,
  `private_path`, infra over 5% (`INFRA_MAX`) voiding the run, and the contamination checks. The loader is factored,
  not copied. `[REVISED: XLA-10]` The contamination checks are `reply_canary_hits` over the run dir and
  `canary_leaks(public_root())`, exactly as `cmd_run` (`:641-664`); a hit voids the run.
- **Output:** `<runs>/<id>/{rust,python}/s<seed>/...` with `rows.jsonl` per language, and `meta.json` with
  `rust_pin`, `RUSTC`, the per-language `prompt_set_sha256`, `driver_sha256` and the model block.
  - `row.json` in the run dir holds per-language `ft_pass` (= `b_verified`), `solve3` (= `verified`), `accepted`,
    `false_acceptance`, `compile_timeouts` and `infra k/n`.
  - Nothing is appended to `history.jsonl`.
- **`--python-from RUN_ID` reuses that run's Python rows and transcripts** instead of calling the model, only when all
  of these hold, else it refuses and names the mismatch. `[REVISED: XLA-07]`
  - (0) The set manifest sha, the series (`models_entry_sha256`, `server_build_sha256`), the seeds, and meta
    `model.temperature`, `max_tokens` and `requested` all equal this run's.
  - (1) For every unit, each round's `prompt_sha256` in `python/s<seed>/calls/<id>.jsonl` equals this harness's
    prompt re-rendered from the transcript: `python_prompt` for round 0, the repair prompt from round n-1's `source` +
    `feedback` (no model call).
  - (2) A local regrade of round 0 (visible+hidden) and of the final source reproduces `b_verified`, `accepted` and
    `verified` per unit, with `truncated` taken from the transcript.
  - Reuse is recorded as `python: {"reused_from": RUN_ID, "driver_sha256": <old>}`. Driver shas are recorded, not
    compared, because lv/int's `http-program.py` changes the driver sha.
  - On a refusal, the operator reruns with `--langs rust,python` (Python fresh in the same run).

**Fail-first selftests:**
- (m) `xlang run --langs rust --generator oracle` refuses.
- (n) `--generator empty` on a 2-task fixture set writes `rust/s0/rows.jsonl` with 2 rows whose `round_stages` start
  with `examples` (not `check`), and no history row. `[REVISED: XLA-13]`
- (o) `--python-from` refuses when pointed at a fixture run that differs in each of: `server_build_sha256`,
  `temperature`, one call's `prompt_sha256`, one row's `verified`. With equal pins it copies the rows and makes no
  driver call (call log empty).
- (o2) A fixture reply holding another task's canary voids the run. `[REVISED: XLA-10]`

**Acceptance:** (m)-(o2) pass.

### XL-3 (P1) `axon-intent compile --reference-program`

**Change** (`crates/axon-intent/src/{cli.rs,genloop.rs}`):
- **Flags:** `--reference-program FILE --reference-lang NAME` (both or neither, else a refusal). `NAME` matches
  `[a-z0-9+-]{1,16}`.
- **Size:** a file over 32,768 bytes or not UTF-8 is refused (exit 2, the message names the cap).
- **Prompt:** `round0_prompt` (`genloop.rs:893-895`) and `repair_prompt` (`:898-904`) take an
  `Option<&Reference>`. With `Some`, a section goes after `task_statement` and before `ANSWER_RULES`:
  ```
  ## A working {lang} program for this task
  It passes the visible examples. Write the Axon program that does the same.
  ```{lang}
  {source}
  ```
  ```
  With `None`, the prompt is byte-identical to today.
- **Transcript:** records `reference: {lang, sha256, bytes}`. The source itself is not copied; the harness keeps it.
- **Help:** the flag's help text says it is an experiment (XL, advisory).

**Tests** (`genloop` unit tests, `--lib`; CLI in `tests/genloop.rs`):
1. *Guard* `[REVISED: XLD-6]`: `round0_prompt(intent, card, None)` equals the pinned sha of today's prompt on the
   `genloop` fixture. It is shown live by M5322.
2. *Fail-first:* `Some(rust ref)` places the section after the examples and before `## Answer`.
3. *Fail-first:* a repair prompt carries the section too.
4. *Fail-first:* 32,769 bytes is refused, and so are `--reference-lang` alone and `NAME = "Rust!"`.

**g01 rows** (M5320-M5339 reserved, free on `main` (top M5299) and `lv/int` (top M5308)). `[REVISED: XLA-14]` They use
the `_GL/_GLT` form of M5305-M5308 (`lv/int` `scripts/v022_g01_mutations.py:16355-16373`), with markers in
`scripts/v022_attack_markers.py`:
- M5320: the section dropped from `repair_prompt`; killed by test 3; `ATTACK: repair prompt dropped the reference
  section`.
- M5321: the size-cap check removed; killed by test 4; `ATTACK: reference program over cap`.
- M5322: `None` rendering a reference section; killed by test 1; `ATTACK: None rendered a reference section`.

**Acceptance:**
- tests 1-4 pass;
- M5320-M5322 are killed by their own markers;
- `scripts/v022_refusal_coverage.py` rc 0, with each new `cli.rs` refusal (both-or-neither, NAME, UTF-8, cap)
  having a row or a USAGE `EXEMPT` entry, as `lv/int` did for `--card-sections` `[REVISED: XLA-14]`;
- the lane gate rc 0.
- `[REVISED: XLD-5 - removed "pci_delta.py --check": it covers crates/axon-core/src only (scripts/pci_delta.py:33),
  which XL-3 does not touch.]`

### XL-4 (P1) `ae.py xlang translate`

**Change:**
```
ae.py xlang translate --from RUN_ID --lang rust|python --bin DIR --label L [--direct-from AG5_RUN_ID] [--seeds ...]
```
- **Units:** every (task, seed) of the source run.
- **A unit is infra** `[REVISED: XLA-09]` when any of these is infra:
  - the source row (`infra`, `genviab.py:454-462`);
  - the source is accepted and the translation row is infra;
  - the D row.
  Infra units are excluded from every paired metric, as `per_task_diffs` does (`ae.py:279-292`). `INFRA_MAX` applies
  to the union. A source-infra unit gets `route_failed: "source-infra"`.
- **Accepted units** (visible pass within the source's own loop, last round not truncated) run arm a (`run_arm_a`,
  `genviab.py:508-594`) on `--bin` with `--reference-program <file> --reference-lang <lang>`.
  - The file holds the last round's `source` from the transcript. It is written in the arm's temp ws under
    `TMPDIR`, never under `gv.ROOT`. `[REVISED: XLA-10]`
  - Accepted is the realistic selection, since hidden examples are unavailable when generating. Whether the source
    was also verified is recorded, not used.
- **Other units** make no call and get a row `{route_failed: "source-not-accepted"}`.
- **Contamination:** the same `reply_canary_hits` / `canary_leaks` checks as XL-2. `[REVISED: XLA-10]`
- **Direct baseline D** (Axon card 4 without a reference), for the end-to-end comparison.
  - `--direct-from AG5_RUN_ID` reuses that run's `cand` rows only when all of these hold, else it refuses and names
    the first mismatch. `[REVISED: XLA-08]`
    - (0) The manifest sha, the series (both shas), the seeds, `temperature` and `max_tokens` equal this run's, and
      that run's meta carries no lever.
    - (1) `--bin`'s `card_sha256` equals the run's `cand` card sha, and its plain round-0 `prompt_set_sha256` equals
      the recorded one (`round0_prompt_sha`, `ae.py:125-151`, rendered locally, no model call).
    - (2) For every accepted `cand` row, `gv.grade_axon(cand/s<seed>/programs/<id>.ax, bins=--bin)["passed"]`
      equals `row["grade"]["passed"]`, and the row's `verified` equals `passed and last round not in
      truncated_rounds` (`genviab.py:563-589`).
  - Without `--direct-from`, D runs in the same run on every unit (one more 1,440-unit Axon arm, ~3.2 h).
- **Binaries:** `--bin` must be pinned (`bin_pins`), its card must be card 4 (`card_sha256` `b17f46c2...`), and no
  lever is passed.

**Fail-first selftests:**
- (p) With a fake driver and a fixture source run, an accepted unit's round-0 prompt contains the reference section,
  and an unaccepted unit makes no call. The prompt text is captured by `lv/int`'s `CAPTURE_DRIVER`, which saves
  `prompt.txt` `[REVISED: XLA-18]`.
- (p2) A source-infra unit gets `route_failed: "source-infra"` and is excluded from n. `[REVISED: XLA-09]`
- (q) `--direct-from` refuses in each case: a regrade mismatch, a truncated-last-round row whose `verified` is
  inconsistent, a `temperature` mismatch. Each refusal names the unit or field.
- (r) A `--bin` whose card sha is not card 4 refuses.
- `[REVISED: build 2026-11-28 (XLI-5): (p) captures the prompt text from the selftest `FakeCere`'s request log
  (the http driver's request body), not from `CAPTURE_DRIVER`'s `prompt.txt`: translate runs arm a through the
  http generator, and the fake CERE logs each request verbatim.]`
- `[REVISED: build 2026-11-28 (XLI-2): an accepted source over 32,768 bytes (encoded; XL-3's cap) makes no call and
  gets `{route_failed: "reference-over-cap", verified: false, infra: false}`: it counts as a T failure and E2E 0,
  stays in n and in D, and is tallied in `route_failed`. Sending it would exit 2 and make the unit infra, a
  size-correlated exclusion.]`
- `[REVISED: build 2026-11-28 (XLI-3): with `--lang rust`, the source run's `rust_pin` sha must equal
  `G.rust_meta()`'s at start, else a refusal naming `rust_pin` (conservative: the pin is what makes the source
  run's rows comparable). Translate compiles no Rust, so there is no per-seed check.]`
- `[REVISED: build 2026-11-28 (XLI-8): the run's own `row.json` leaves tempting units out of n, T, E2E and D, as
  `xlang report` does; infra and the 5% rule still count every unit. AG-5 has 0 tempting rows, so ae-1 is unaffected.]`

**Acceptance:** (p)-(r) pass.

### XL-5 (P1) `ae.py xlang report`

`ae.py xlang report SRC_RUN [--translate RUN ...] [--direct-from RUN]`.
- **Where it writes:** `<private>/runs/<SRC_RUN>/xlang-report.json`. `[REVISED: XLA-10]` stdout carries only
  aggregates (rates, CIs, counts, class keys); instances and task ids stay in the private file.
- **Statistics:** proportions carry Wilson 95% intervals. Paired differences use `signflip` (`ae.py:295-306`):
  per-task diffs averaged over seeds, clustered by family.
- **Units:** n is printed per metric, after the infra exclusion (XL-4).

| Metric | Definition (unit u = task x seed) |
|---|---|
| S1_X | source arm X `b_verified` (round 0, visible + hidden, not truncated): "first-try" |
| S3_X | source X `verified` after its repair loop |
| A_X | source X accepted (visible, last round not truncated): the translation's input |
| T_X | translated Axon `verified`, given A_X |
| E2E_X | A_X and the translation verified (not accepted = 0) |
| D | direct Axon card 4 `verified` |
| Δ_X | mean(E2E_X) - mean(D), paired by u: **the primary contrast** |
| Δ_RP | mean(E2E_rust) - mean(E2E_python), paired by u |
| cost | fresh-call model tokens per verified Axon program per route (source + translation); wall only for fresh routes |

**Extra output:**
- T_X restricted to verified sources (translation fidelity versus garbage in). T_rust and T_python condition on
  different populations, so their comparison is descriptive; the decision uses Δ_X.
- `budget_stop` counts for T and D. `[REVISED: XLA-17]` [INFERENCE] A reference adds up to ~8k tokens per round
  against the 120,000 token budget, which could stop repairs earlier than in D.
- Axon first-error classes of failed translations: `tally_run(run_dir, "translate", rows, card_text(--bin), rules)`
  on round 0. Final-round failures are counted separately by `round_stages[-1]`. `[REVISED: XLA-15 - `classes`
  hard-codes the cand arm and its gone bins dir]`
- `[REVISED: XLA-16]` Reused Python rows were nearly all cache hits, so their wall is not reported (tokens are, from
  the call logs).

**Fail-first selftest:**
- (s) On a 6-unit fixture with hand-set rows (one source-infra, one unaccepted), every metric and n equals the
  hand-computed value.

`[REVISED: build 2026-11-28: cost tokens are each scored row's `input_tokens + output_tokens` (the sums `genviab`
takes from the call logs), cache hits included: a cached reply stands for the call a fresh route makes, and XLA-16
reports the reused Python rows' tokens. Wall is summed over the same rows and is `null` for a reused source or a
reused D. With several `--translate` runs and no `--direct-from`, their D rows must agree unit by unit (else a
refusal naming `--direct-from`). Infra over 5% prints INVALID and exits 1, as `xlang run` does. Tempting tasks sit
outside every denominator, as in `genviab`'s `scored_rows`.]`

`[REVISED: build 2026-11-28 (XLI-1, XLI-4, XLI-5, XLI-7): the report loads the `row.json` of SRC_RUN, every
`--translate` run and `--direct-from`, and refuses when one is missing or `void`, naming the run. Wall is also
`null` (printed "n/a (cache hits k/n)") when any summed row has `cache_hits > 0`: a replay's wall is not a call's.
`--direct-from` takes an `xlang translate` run of SRC_RUN (its D ran fresh or passed XL-4's reuse proofs there),
not an AG run. The language list is SRC_RUN's `langs`, which already holds a reused `python`.]`

## 3. Runs (after XL-0..XL-5 merge; each preceded by a `PREREG-ae.md` section appended before the run)

| Run | What | Calls | CERE time | $ |
|---|---|---|---|---|
| XL-R1 | `xlang run --langs rust --python-from 20261125-211816-ag-card4`, seeds 0-5 | ~1,650 fresh [INFERENCE: 1.15 calls/unit as arm c] | ~2-3 h [INFERENCE, see below] | 0 |
| XL-R2 | `xlang translate --lang python --direct-from 20261125-211816-ag-card4` on R1's run | ≤ 1,409 units x 4 rounds | ~3.1 h [INFERENCE: AG-5 cand 22,784 s summed / 2 x 1,409/1,440] | 0 |
| XL-R3 | `xlang translate --lang rust` on R1's run (D shared with R2) | ≤ A_rust x 4 | ~2.2 h x A_rust/1,000 [INFERENCE, same rate] | 0 |

`[REVISED: XLD-2, XLD-3, XLA-06, XLA-16]`:
- **Python's AG-5 wall was a poor guide.** AG-5's Python arm was 1,620/1,647 cache hits (3.7% of summed wall), so
  it does not price a fresh arm. XL-R1 is priced from arm cand's ~240 output tokens/s of summed wall x 2.8-4M Rust
  output tokens / parallel 2, plus ≤ 0.2 h of rustc.
- **The R2 unit count:** AG-5 Python had 1,410 accepted, 1,409 of them not truncated (not 1,220).
- **If a reuse proof refuses:** if `--python-from` refuses (e.g. CERE redeployed), R1 adds a fresh Python arm (~2 h
  [INFERENCE]). If `--direct-from` refuses, R2 adds D (~3.2 h).
- **Disk** `[REVISED: XLD-11]`: ≤ 250 MB for R1-R3 (the AG-5 dir is 185 MB for 3 arms). `/`, `/root` and `/home`
  share one filesystem with 1.1 TB free.

**PREREG entry, frozen before R1:**
- the binaries, `RUSTC`, `rust_pin`, the series;
- the metric definitions (XL-5), with Δ_X as the primary contrast;
- the decision rule: a route "beats direct" only if Δ_X's 95% CI excludes 0 on the positive side. Such a route is a
  candidate for a confirm run on fresh seeds (6-11), never a default change (NHX-1).
- the prediction [INFERENCE]: S1_rust 0.6-0.8; T_python 0.5-0.7, so E2E_python ≈ 0.49-0.69 against D = 0.678 (most
  likely no win); T_rust ≥ T_python.

**Order on CERE:** XL-R1 can start as soon as XL-0..2 are merged. The LV-4/LV-5 queue (`generation-levers` §3) and
the XL runs alternate one at a time; the integrator picks by readiness and records the order.

## 4. Gates and cost budget

| Gate | When | Cost | Resource |
|---|---|---|---|
| `python3 -B selftest.py` (genviab) | per Python-touching commit (XL-0/1/2/4/5) | ~1.5-2 min [observed 86-90 s on lv/a, `lv-a/NOTES.md:21,25`; + ~10 rustc calls at 0.1-0.8 s] `[REVISED: XLD-1]` | CPU |
| `cargo test -p axon-intent --no-default-features` + clippy | XL-3 commit | ~0.5 min [observed 18-28 s on lv/a, `NOTES.md:14,28`] `[REVISED: XLD-7]` | CPU |
| g01 `--only=M5320,M5321,M5322` | XL-3 | ~1-3 min/row [INFERENCE] | CPU |
| `scripts/v022_refusal_coverage.py` | XL-3 | seconds | CPU |
| lane gate (`gate.sh --lane`; S23 builds B8 `-p axon-core -p axon-intent`, `governance/gate-lanes.json:70,81`) | lane end | ~43 min [lv/a 2,544 s] | CPU |
| strict gate | not required (no `axon-core`/`cortex` change); run only if the lane touches either | - | - |

- **One lane** (`xl/a`, own worktree and `CARGO_TARGET_DIR`), cut from `main` after the `lv/int` merge.
- **Files:** `gv.py`, `genviab.py`, `ae.py`, `selftest.py` (+ pinned fixtures), `crates/axon-intent/src/{cli,genloop}.rs`
  and tests, `scripts/v022_*`, `CHANGELOG.md`, this spec.
- **Budget:** 2x any row is reviewed before continuing. Model spend is $0; every model call goes to CERE.

## 5. Sequencing

1. Step 1 review: done (this revision).
2. `lv/int` strict gate, audit and merge to `main` (in flight).
3. Lane `xl/a` `[REVISED: XLD-8]`:
   - order: the pinned fixtures for (h2)/(i)/(i2) committed first from unchanged code, then XL-0, XL-3, XL-1, XL-2,
     XL-4, XL-5;
   - XL-3's commit runs the cargo tests, g01 rows and refusal coverage instead of the selftest;
   - the lane gate runs once, at the end.
   - XL-3 is not a parallel lane: it saves under 10 min, and it needs `lv/int`'s `genloop.rs` (506 lines changed)
     anyway.
4. Implementation audit, then merge.
5. PREREG entry, then XL-R1, then R2 and R3, then a result section in `PREREG-ae.md` and the report.

## 6. needs-human

| Q | Question | Recommendation |
|---|---|---|
| NHX-1 | If a route beats direct (Δ_X's CI > 0), does that change what `axon-intent` does by default? | No change from this advisory run. First a confirm run on seeds 6-11, then a separate spec for a product route (cost: two model passes per program). |
| NHX-2 | Keep `--reference-program` in `axon-intent` after the measurement, or remove it? | Keep it, marked experimental, until NHX-1 is decided; remove it with the decision if no route wins. |

Neither blocks the build or the runs.

**Step 2 classification:** these are engineering decisions, canon above:
- the compile flags (`overflow-checks=on`, `panic=abort`, `opt-level=2`) and the absolute `RUSTC`;
- fault = status 134;
- selection on accepted sources, not verified ones;
- infra exclusion over the union of units;
- Python and D reuse only with equality proofs;
- private-only report instances;
- no trend row.

## 7. Anchors `lv/int` moves (re-anchor at lane start) `[REVISED: XLA-18]`

| File | Function | main | lv/int |
|---|---|---|---|
| `ae.py` | `round0_prompt_sha` | 125 | 166 (gains `card_sections`) |
| `ae.py` | `signflip` | 295 | 364 |
| `ae.py` | `cmd_run` | 486 | 555 |
| `ae.py` | `classes` | 809 | 897 |
| `ae.py` | `main` | 985 | 1073 |
| `genviab.py` | `run_arm_a` | 508 | 515 |
| `genviab.py` | `python_prompt` | 608 | 618 |
| `genviab.py` | `py_feedback` | 633 | 643 |
| `genviab.py` | `run_arm_c` | 665 | 675 |
| `genviab.py` | `task_row` | 840 | 850 |
| `genloop.rs` | `round0_prompt` | 893 | 1149 |
| `genloop.rs` | `repair_prompt` | 898 | 1154 |

- On `main`, `CAPTURE_DRIVER` (`ae.py:82`) discards the prompt. On `lv/int` it saves `prompt.txt` (`:92`).
- On `lv/int`, the reference section goes into `round0_prompt(intent, &card, ..)`, where `card` comes from
  `round_card`.
