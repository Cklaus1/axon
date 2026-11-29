#!/usr/bin/env bash
# gate.sh — the single, atomic build gate for axon-core.
#
# Every code change (mine or a subagent's) must pass THIS exact gate before it
# is committed, so "green" means the same thing everywhere.
#
# WHAT IT RUNS: read the `── gate: …` banners as it executes. They are the
# authoritative list; this header is not. It said four stages while the script
# ran eight — omitting the VISION.md focus check, the serde-json feature builds,
# the runtime-crate clippy and (added 2026-09-17) the clippy-coverage check, plus
# the parity suite under --strict. A duplicated list in a comment drifts from the
# code beside it, which is the defect this gate exists to catch elsewhere; so the
# list is not duplicated any more.
#
# In rough order: VISION.md focus · cargo fmt · the full test suite
# (--no-default-features) · the native codegen build · serde-json clippy + LSP tests
# · clippy (lib, then every runtime crate, then the coverage check that every
# workspace crate is gated or excused) · and under --strict, --all-targets clippy
# and the whole parity suite (I-2).
#
# Determinism: AXON_SEED + AXON_AI_MOCK are pinned so seeded-RNG / AI-call tests
# never flake. Speed: mold linker + sccache rustc cache are used IF installed
# (purely local — never committed to .cargo/config.toml, so contributors/CI
# without them still build fine). The wasm stack-size config in
# .cargo/config.toml is untouched (this only sets the host target's linker).
#
# Usage:
#   scripts/gate.sh            # standard gate (lib clippy)
#   scripts/gate.sh --strict   # also run --all-targets clippy
#   scripts/gate.sh --nextest  # use cargo-nextest as the test runner
#   scripts/gate.sh --lane     # the LANE: NOT the gate (see below)
#   scripts/gate.sh --lane --plan  # print the lane's selection, run nothing
#
# Exit 0 iff all stages pass.
#
# PARALLEL STAGES. Stages that read only the source tree (text, git and Python
# checks: no cargo, no target/ binary, no port, no fixed shared temp path) run
# concurrently in one group BEFORE the cargo spine (`par` / `par_join` below).
# Each writes its own log, printed whole and in order at the join, so the gate
# log reads as it did serially; a failure fails the gate under the stage's own
# name, and every failing stage of the group is named. Everything that runs
# cargo or reads a target/ binary stays SERIAL and in its old order: every cargo
# command shares one target dir (cargo's lock serialises them anyway), several
# rebuild target/debug/axon in a different feature set, and the harnesses read
# that one path. managed_run_gate.sh (poll windows, a 2 s deadline job, a count
# of host-wide axon_run_* cgroups) runs alone, after the group has drained.
# One stage runs in the BACKGROUND of the serial spine: the trust-root preflight
# (root only; about one core busy), on private copies of the binaries it probes,
# from after the PCI surfaces to a join before the manifest stage. If the gate
# fails while it runs, fail() stops its whole process tree (`par_abort`).
#
# THE LANE (`--lane`) replaced the fast tier (`--fast`, retired by
# tasks/gate-lane-spec.md GL-5): its checks the full gate did not run
# (g01_anchors.py, test_harness_skip.sh, vm_parity.sh) are full-gate stages now.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STRICT=0
USE_NEXTEST=0
PROFILE=""
LANE=""        # lane | units (--lane-units=, the audit's internal flag)
LANE_PLAN=0
LANE_UNITS=""
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT=1 ;;
    --nextest) USE_NEXTEST=1 ;;
    # A STAGE verification profile: the gate additionally executes the
    # profile's required-harness manifest on an exact Axon + peer pair, and a
    # required harness that SKIPs or does not run FAILS the gate. It does not
    # change what AXON_HARNESS_STRICT means for repository-wide qualification.
    --profile=v022-stage5) PROFILE=v022-stage5 ;;
    --profile=*) echo "gate: unknown profile ${arg#--profile=} (known: v022-stage5)" >&2; exit 2 ;;
    --fast|--base=*) echo "gate: --fast (and --base=) was retired by tasks/gate-lane-spec.md GL-5; use --lane" >&2; exit 2 ;;
    --lane) LANE=lane ;;
    --lane=*) echo "gate: --lane takes no ref; the base is the newest audit (see --plan)" >&2; exit 2 ;;
    --plan) LANE_PLAN=1 ;;
    --lane-units=?*) LANE=units; LANE_UNITS="${arg#--lane-units=}" ;;
    *) echo "gate: unknown flag $arg" >&2; exit 2 ;;
  esac
done
if [ -n "$PROFILE" ] && [ "$STRICT" != 1 ]; then
  echo "gate: --profile=$PROFILE certifies a stage and requires --strict" >&2; exit 2
fi
TIER="gate"

# THE LANE (`--lane`, tasks/gate-lane-spec.md GL-4) is NOT the gate either: it
# runs the always-run stages and the units whose audited read set (GL-3,
# `scripts/gate_lane.py audit`) holds a path changed since that audit's commit,
# says which ran and why, never prints the gate's PASS line, and run_managed.sh
# records it gate_tier=lane gate_run=no. `--lane --plan` prints the selection
# and runs nothing. `--lane-units=<step>` is the audit's: exactly the listed
# units or build steps, with the gate's own command lines, no always-run stage.
# The selection logic lives in gate_lane.py, not here: the clippy-coverage check
# reads this file's `-p <crate>` text, so crate lists written here for the lane
# would fake coverage.
if [ -n "$LANE" ] && { [ "$STRICT" = 1 ] || [ -n "$PROFILE" ] || [ "$USE_NEXTEST" = 1 ]; }; then
  echo "gate: --lane is NOT the gate; it cannot be combined with --strict, --profile or --nextest" >&2; exit 2
fi
if [ "$LANE_PLAN" = 1 ] && [ "$LANE" != lane ]; then
  echo "gate: --plan prints a lane's selection and requires --lane" >&2; exit 2
fi
LANE_SEL=""
if [ -n "$LANE" ]; then
  TIER="lane (NOT the gate)"
  LANE_SEL="$(mktemp "${TMPDIR:-/tmp}/gate-lane.XXXXXX")" || { echo "gate: cannot create the lane selection file" >&2; exit 2; }
  trap 'rm -f "$LANE_SEL" "$LANE_SEL.stages" "$LANE_SEL.builds"' EXIT
  if [ "$LANE" = lane ]; then
    python3 -B scripts/gate_lane.py check --audit --quiet \
      || { echo "gate: --lane refused: scripts/gate_lane.py check --audit failed (the registry disagrees with this gate, or the stored audit has a unit no change can select)" >&2; exit 2; }
    python3 -B scripts/gate_lane.py select --out "$LANE_SEL" || exit 2
  else
    python3 -B scripts/gate_lane.py select --out "$LANE_SEL" --units="$LANE_UNITS" || exit 2
  fi
  if [ "$LANE_PLAN" = 1 ]; then
    echo "lane --plan: nothing was run — not the gate"
    exit 0
  fi
fi

# Every harness below that builds nothing is handed the binary THIS gate built
# (`built_bin` names the path cargo builds to, whatever CARGO_TARGET_DIR says):
# a harness never guesses one (scripts/lib/axon_bin.sh, C9 round 4).
. scripts/lib/axon_bin.sh

# Deterministic test environment.
export AXON_SEED="${AXON_SEED:-42}"
export AXON_AI_MOCK="${AXON_AI_MOCK:-1}"

# Optional local speedups — only if present, never required.
if command -v sccache >/dev/null 2>&1; then
  export RUSTC_WRAPPER="${RUSTC_WRAPPER:-sccache}"
fi
if command -v mold >/dev/null 2>&1; then
  # Host-target-scoped so the committed wasm linker config is untouched.
  export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS:--C link-arg=-fuse-ld=mold}"
fi

# Inside a parallel stage (PAR_FAILFILE set by `par`, below) fail() ends only
# that stage's subshell and records the message; `par_join` then fails the gate
# with it. Everywhere else it fails the whole run, under the run's own name, and
# first stops any stage still running in the background (`par_abort`), so a
# failed gate leaves no orphan behind it.
fail() {
  if [ -n "${PAR_FAILFILE:-}" ]; then
    printf '%s\n' "$1" > "$PAR_FAILFILE"
    echo ""; echo "❌ stage FAILED: $1"; exit 1
  fi
  [ -z "${STAGE_ID:-}" ] || stage_end 1
  ! declare -F stage_table >/dev/null || stage_table
  par_abort
  echo ""; echo "❌ $TIER FAILED at: $1"; exit 1
}

# Run a harness quietly, but SHOW ITS OUTPUT WHEN IT FAILS.
#
# 21 stages were written `./harness.sh >/dev/null 2>&1 || fail "..."`. The
# quiet part is deliberate and worth keeping — a gate log carrying 21
# harnesses' full chatter is unreadable. Discarding the output on FAILURE is
# not: gate12 failed at the eBPF verifier harness and left no diagnostic at
# all, so the only way to learn anything was to re-run the harness by hand,
# where it then passed six times out of six. A failure you cannot see is a
# failure you cannot fix, and a transient one you cannot see is indistinguishable
# from a real one.
run_quiet() {
  local label="$1"; shift
  local out; out="$(mktemp)"
  local code=0
  # Capture the command's status DIRECTLY. Writing `if "$@"; then ... fi` and
  # then reading `$?` reports the status of the `if` CONSTRUCT — which is 0
  # when the condition is false and there is no else — so a harness that
  # exited 3 was reported as "(exit 0)". A diagnostic that misstates the
  # result is the defect it exists to prevent.
  "$@" >"$out" 2>&1 || code=$?
  if [ "$code" -eq 0 ]; then
    rm -f "$out"
    return 0
  fi
  echo "── output of failing stage: $label (exit $code) ──"
  tail -n 40 "$out"
  echo "── end output ──"
  rm -f "$out"
  fail "$label"
}

# SELF-CHECK. run_quiet's entire value is in a branch that almost never runs,
# so nothing would notice it rotting. A subshell, because the failure path
# calls fail(), which exits.
_rq=$( ( run_quiet "selftest" bash -c 'echo DIAGNOSTIC_MARKER; exit 3' ) 2>&1 )
# Both substrings must be present; ORDER IS NOT ASSUMED. The first version of
# this pattern required DIAGNOSTIC_MARKER before "exit 3", but run_quiet prints
# the header (carrying the exit code) BEFORE the captured output. The check
# therefore never matched, fell to the default branch, and printed its own
# diagnostic into the gate log on every healthy run — a self-check that fails
# open is worse than none.
case "$_rq" in
  *"exit 3"*) case "$_rq" in *DIAGNOSTIC_MARKER*) ;; *) _rq_bad=1 ;; esac ;;
  *) _rq_bad=1 ;;
esac
case "${_rq_bad:-0}" in
  0) ;;
  *) echo "$_rq"; fail "run_quiet self-check: a failing stage must print its output and its real exit code" ;;
esac
_rq=$( ( run_quiet "selftest" bash -c 'echo SHOULD_NOT_APPEAR; exit 0' ) 2>&1 )
[ -z "$_rq" ] || { echo "$_rq"; fail "run_quiet self-check: a passing stage must stay quiet"; }
unset _rq

# PARALLEL STAGE GROUPS. `par <name> <cmd...>` starts one stage in the
# background, its stdout and stderr in a file of its own; `par_join` waits for
# EVERY stage of the group, then prints each stage's whole output in the order
# the stages were started, so the log reads as a serial run's would (nothing
# interleaves). A stage calls fail() exactly as it does when run serially; in a
# group that ends only the stage's subshell and records its message, and
# par_join fails the run naming every stage that failed, the first one on the
# `FAILED at:` line. Only stages that share no state belong in a group: see
# "PARALLEL STAGES" in the header.
PAR_DIR=""
PAR_NAMES=()
PAR_PIDS=()
par() {
  local name="$1"; shift
  if [ -z "$PAR_DIR" ]; then
    PAR_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gate-par.XXXXXX")" || fail "parallel group: cannot create its log directory"
  fi
  local i=${#PAR_NAMES[@]}
  PAR_NAMES+=("$name")
  (
    PAR_FAILFILE="$PAR_DIR/$i.fail"
    t0=${EPOCHREALTIME/[.,]/}
    # The duration (tenths of a second, integer microseconds so no locale can
    # misread it) is written on EVERY exit path, fail() included.
    trap 't1=${EPOCHREALTIME/[.,]/}; d=$(( (t1 - t0) / 100000 )); echo "$((d / 10)).$((d % 10))" > "$PAR_DIR/$i.secs"; echo "$((t0 / 1000)) $((t1 / 1000))" > "$PAR_DIR/$i.span"' EXIT
    "$@"
  ) </dev/null >"$PAR_DIR/$i.log" 2>&1 &
  PAR_PIDS+=("$!")
}
par_join() {
  local i rc msg failed=()
  for i in "${!PAR_PIDS[@]}"; do
    rc=0; wait "${PAR_PIDS[$i]}" || rc=$?
    cat "$PAR_DIR/$i.log"
    echo "   (parallel stage '${PAR_NAMES[$i]}': $(cat "$PAR_DIR/$i.secs" 2>/dev/null || echo '?')s, exit $rc)"
    if [ -n "${STAGE_TSV:-}" ] && read -r _t0 _t1 < "$PAR_DIR/$i.span" 2>/dev/null; then
      printf 'P:%s\t%s\t%s\t%s\n' "${PAR_NAMES[$i]}" "$_t0" "$_t1" "$rc" >> "$STAGE_TSV"
    fi
    if [ "$rc" -ne 0 ]; then
      msg="$(cat "$PAR_DIR/$i.fail" 2>/dev/null)"
      failed+=("${msg:-${PAR_NAMES[$i]} (exit $rc)}")
    fi
  done
  rm -rf "$PAR_DIR"; PAR_DIR=""; PAR_NAMES=(); PAR_PIDS=()
  [ "${#failed[@]}" -eq 0 ] && return 0
  echo ""
  echo "── ${#failed[@]} parallel stage(s) FAILED ──"
  for msg in "${failed[@]}"; do echo "  ✗ $msg"; done
  if [ "${#failed[@]}" -gt 1 ]; then
    fail "${failed[0]} (and $((${#failed[@]} - 1)) more parallel stage(s) listed above)"
  fi
  fail "${failed[0]}"
}
# Stop every stage still running (the whole process tree of each, stopped
# first so it cannot fork past the walk) and drop the group. fail() calls it:
# a stage left running in the background of a failed gate is an orphan nobody
# owns, which is how gate runs once leaked CPU spinners for hours.
kill_tree() {
  local c
  kill -STOP "$1" 2>/dev/null
  for c in $(pgrep -P "$1"); do kill_tree "$c"; done
  kill -TERM "$1" 2>/dev/null; kill -CONT "$1" 2>/dev/null
}
par_abort() {
  local p
  for p in "${PAR_PIDS[@]}"; do kill_tree "$p"; done
  for p in "${PAR_PIDS[@]}"; do wait "$p" 2>/dev/null; done
  [ -z "$PAR_DIR" ] || rm -rf "$PAR_DIR"
  PAR_DIR=""; PAR_NAMES=(); PAR_PIDS=()
}

# SELF-CHECK, for the same reason as run_quiet's: the failure path is the whole
# value and almost never runs. A group with a passing stage, a stage that calls
# fail() and a stage that just exits non-zero must fail, name both failures
# (fail()'s own message first), and print the outputs in start order.
_pj=$( ( par "selftest-ok" bash -c 'echo PJ_FIRST'
         par "selftest-fail" fail "PJ_FAIL_MESSAGE"
         par "selftest-exit" bash -c 'echo PJ_THIRD; exit 4'
         par_join; echo PJ_JOIN_RETURNED ) 2>&1 )
case "$_pj" in
  *PJ_FIRST*"stage FAILED: PJ_FAIL_MESSAGE"*PJ_THIRD*"FAILED at: PJ_FAIL_MESSAGE (and 1 more"*) _pj_bad=0 ;;
  *) _pj_bad=1 ;;
esac
case "$_pj" in *"selftest-exit (exit 4)"*) ;; *) _pj_bad=1 ;; esac
case "$_pj" in *PJ_JOIN_RETURNED*) _pj_bad=1 ;; esac
if [ "$_pj_bad" != 0 ]; then
  echo "$_pj"; fail "par/par_join self-check: a failing parallel stage must fail the run under its own name"
fi
_pj=$( ( par "selftest-a" true; par "selftest-b" true; par_join; echo PJ_JOIN_RETURNED ) 2>&1 )
case "$_pj" in
  *FAILED*) _pj_bad=1 ;;
  *PJ_JOIN_RETURNED*) ;;
  *) _pj_bad=1 ;;
esac
[ "$_pj_bad" = 0 ] || { echo "$_pj"; fail "par/par_join self-check: a passing group must join and continue"; }
unset _pj _pj_bad

# And the gate failing while a stage runs in the background must stop that
# stage's whole tree at once, not wait for it: the stage's grandchild sleeps
# 30 s, so a fail() that does not kill it returns only after 30 s.
_pa=$(mktemp); _pa_t0=$SECONDS
( par "selftest-bg" bash -c 'sleep 30 & echo $! > "$1"; wait' _ "$_pa"
  for _ in $(seq 100); do [ -s "$_pa" ] && break; sleep 0.05; done
  fail "PA_SELFTEST" ) >/dev/null 2>&1
_pa_pid="$(cat "$_pa")"; rm -f "$_pa"
# A TERM sent to a stopped process lands only after its CONT, asynchronously,
# and whoever inherits the killed grandchild reaps it later: probing at once
# raced that under load (measured 2026-10-29: 3 gate runs failed here 0.18 s
# in, the trace showing the full STOP/TERM/CONT walk). So allow it 2 s to go;
# a grandchild nobody killed still sleeps then, a killed one is gone or a zombie.
_pa_alive() { kill -0 "$1" 2>/dev/null && [ "$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null)" != Z ]; }
for _ in $(seq 40); do [ -n "$_pa_pid" ] && _pa_alive "$_pa_pid" || break; sleep 0.05; done
if [ -z "$_pa_pid" ] || _pa_alive "$_pa_pid" || [ $((SECONDS - _pa_t0)) -ge 10 ]; then
  [ -z "$_pa_pid" ] || kill "$_pa_pid" 2>/dev/null
  fail "par_abort self-check: a failing gate must stop the stages still running in the background"
fi
unset _pa _pa_pid _pa_t0; unset -f _pa_alive

# STAGE TIMING (GL-1, tasks/gate-lane-spec.md). Only `par` stages were timed;
# about 617 s of a 39-minute gate belonged to no stage anyone could name. Every
# serial stage now sits between `stage_begin <ID> <label>` and `stage_end`,
# which prints `   (stage '<ID> <label>': Ns, exit N)` and appends
# `ID<TAB>start_ms<TAB>end_ms<TAB>exit` to $STAGE_TSV (par rows are `P:<name>`),
# one file per run (the pid in its name), so two gates sharing a target dir
# never write or table each other's rows.
# The `── gate:` banners stay their own echo lines inside the pair, so the
# banner sequence is what it was. fail() closes the open stage with exit 1, so a
# failed stage is in the file too, and prints the table before it exits. The
# table at the end lists them, slowest first. Stage IDs are the rows of
# governance/gate-lanes.json.
STAGE_TSV="${CARGO_TARGET_DIR:-$ROOT/target}/gate-stages.$$.tsv"
mkdir -p "$(dirname "$STAGE_TSV")" && : > "$STAGE_TSV" || fail "cannot create the stage log $STAGE_TSV"
STAGE_ID=""; STAGE_LABEL=""; STAGE_T0=0
stage_begin() {
  STAGE_ID="$1"; STAGE_LABEL="$2"; STAGE_T0=$(( ${EPOCHREALTIME/[.,]/} / 1000 ))
}
stage_end() {
  local rc="${1:-0}" t1 d
  t1=$(( ${EPOCHREALTIME/[.,]/} / 1000 )); d=$(( (t1 - STAGE_T0) / 100 ))
  printf '%s\t%s\t%s\t%s\n' "$STAGE_ID" "$STAGE_T0" "$t1" "$rc" >> "$STAGE_TSV"
  echo "   (stage '$STAGE_ID $STAGE_LABEL': $((d / 10)).$((d % 10))s, exit $rc)"
  STAGE_ID=""
}
stage_table() {
  [ -s "$STAGE_TSV" ] || return 0
  echo "── stage times, slowest first (seconds; $STAGE_TSV) ──"
  awk -F'\t' '{ printf "  %8.1f  exit %-3s %s\n", ($3 - $2) / 1000, $4, $1 }' "$STAGE_TSV" | sort -k1,1nr
}

# THE LANE'S GUARDS (GL-4). Without --lane / --lane-units both are transparent:
# `lane_runs` succeeds and `lane_cargo <ID> cmd…` runs `cmd…` exactly, so the
# full gate's command sequence is unchanged. Every stage sits inside
# `if lane_runs <ID>; then … fi` (never `lane_runs … && …`: `|| fail` would then
# fire on a skip). In a lane, `lane_runs` first runs, in gate order, the
# selection's build steps that belong to an UNSELECTED stage (a selected
# stage's builds run inside it, through `lane_cargo B<n>`), then says whether
# the stage was selected. `lane_cargo` runs a build step iff selected, and
# narrows a per-target cargo line to its selected targets (gate_lane.py expand).
lane_runs() {
  [ -n "$LANE_SEL" ] || return 0
  local st b cmd
  if ! grep -qxF "$1" "$LANE_SEL.stages"; then
    while IFS=$'\t' read -r st b cmd; do
      [ "$st" = "$1" ] || continue
      echo "   lane: build $b for a selected unit: $cmd"
      # shellcheck disable=SC2086
      $cmd || fail "lane build $b ($cmd)"
    done < "$LANE_SEL.builds"
    echo "   lane: SKIP stage $1"
    return 1
  fi
}
lane_cargo() {
  local id="$1" out line
  shift
  [ -n "$LANE_SEL" ] || { "$@"; return; }
  case "$id" in
    B[0-9]*)
      if cut -f2 "$LANE_SEL.builds" | grep -qxF "$id"; then "$@"; return; fi
      echo "   lane: SKIP build $id"; return 0 ;;
  esac
  # Fail closed: a selection that cannot be expanded runs the whole line.
  out="$(python3 -B scripts/gate_lane.py expand "$LANE_SEL" "$id" "$@")" \
    || { echo "   lane: cannot narrow $id; running it whole"; "$@"; return; }
  while IFS= read -r line; do
    case "$line" in
      "RUN =") echo "   lane: RUN $*"; "$@" || return ;;
      "RUN "*) echo "   lane: $line"; ${line#RUN } || return ;;
      *) echo "   lane: $line" ;;
    esac
  done <<< "$out"
}

# The harness-skip log (O006b) is APPEND-only across runs, so the coverage notice
# at the end of this script would otherwise report skips from previous runs as if
# they had happened now. Truncate it so the notice describes THIS run only.
SKIPLOG="target/harness-skips.log"
mkdir -p target && : > "$SKIPLOG"
skip_notice() {
  [ -s "$SKIPLOG" ] || return 0
  echo "── $TIER: skipped harnesses (non-results, NOT passes) ───────────────"
  n_skips=$(sort -u "$SKIPLOG" | wc -l | tr -d ' ')
  echo "  $n_skips harness(es) SKIPPED — these gates measured nothing:"
  sort -u "$SKIPLOG" | sed 's/^/    · /'
  echo "  Set AXON_HARNESS_STRICT=1 to make any skip fatal."
}

# Crates excused from clippy (read by the coverage check below).
# axon-guest-kernel: freestanding no_std. On the host target clippy fails
# with "unwinding panics are not supported without std" and a duplicate
# `panic_impl` lang item — artifacts of the wrong target, not lints. It is built
# and checked by scripts/build-guest-image.sh with -Z build-std and its own
# target spec.
CLIPPY_EXCUSED="axon-guest-kernel"

# ── PARALLEL GROUP: source-only checks ──────────────────────────────────────
# Every stage in this group reads the source tree and nothing else this gate
# builds: no cargo build or test, no target/ binary, no port, no fixed shared
# temp path (each was mapped before it was placed here). They used to run one
# after another, some of them after the cargo stages they have no relation to.
# Each is a function so its banner, checks and fail() messages stay exactly
# what they were; `par` starts it, `par_join` prints its output whole and fails
# the gate under its own message. Placed first so a cheap failure still stops
# the gate before an hour of cargo.

# Fast doc-focus check (pure text over VISION.md, no build) — keeps the
# north-star doc short/legible the same way the *_parity.sh harnesses keep the
# compiler honest. Cheap enough to run on every gate, codegen or not.
stage_vision_focus() {
  echo "── gate: VISION.md focus ──────────────────────────────────────────"
  ./scripts/vision_focus.sh || fail "VISION.md focus"
}

# Artifact admission. Generated build output must never become repository
# source by accident. It twice did, and nothing noticed either time: cac9cdf
# committed two 44MB `axon build` probe binaries (crates/axon-core/{cg,vapp}),
# and the Cortex experiment commits carried 8 __pycache__/*.pyc files. Both
# arrived the same way — a broad `git add` folding unrelated untracked files
# into an otherwise coherent commit — and both survived review, because the
# untracked -> tracked transition is the one state change nothing asserted was
# intended. Cheap (~1s over the index), so it runs on every gate, not --strict.
stage_artifact_admission() {
  ./scripts/artifact_admission_gate.sh >/dev/null || fail "artifact admission (generated output is tracked as source)"
}

# The vendored Cortex v0.15 package: integrity in BOTH directions plus the
# honesty invariant. That package proposes 247 product gates, every one marked
# NOT_RUN, and it is scrupulous about saying so — but the NOT_RUN field does not
# travel when an ID is copied into a status table, and this repo already had 7
# of 37 cited gates invoked by nothing. This fails if a gate's result moves off
# NOT_RUN without a registry row naming a script that gate.sh actually invokes.
# 0.15s, no cargo, so it runs on every gate rather than only --strict.
stage_cortex_v015() {
  ./scripts/cortex_package_gate.sh >/dev/null || fail "cortex v0.15 package (integrity / honesty invariant)"
}

# The vendored Cortex v0.22 package, ALONGSIDE (never instead of) v0.15 above —
# G00-r22-package-gate-upgrade requires the older package and its gate retained.
# The pack ships Python tools, so its SHA256SUMS manifest is verified by
# stdlib-only code BEFORE any package code runs, with count floors
# (37 specs / 287 tasks / 504 gates / 337 hashed files / 0 orphans), the
# package validator run read-only, and its offline suite only under the pinned
# jsonschema (else a SKIP recorded to $SKIPLOG, fatal under AXON_HARNESS_STRICT).
# The PASS line is printed rather than discarded, because it is the only place
# a skipped offline suite is visible. check_v022_runtime_evidence.py is NOT a
# stage: it has no success exit code.
# A strict run is release-grade: let the gate bootstrap its pinned-jsonschema
# venv (it never installs globally) rather than skip the pack's offline suite.
[ "$STRICT" = 1 ] && export CORTEX_V022_BOOTSTRAP_VENV="${CORTEX_V022_BOOTSTRAP_VENV:-1}"
stage_cortex_v022() {
  echo "── gate: cortex v0.22 package (pinned integrity → honesty → validator → suite) ──"
  if c22=$(./scripts/cortex_package_gate_v022.sh 2>&1); then
    case "$(printf '%s\n' "$c22" | tail -1)" in
      "cortex_package_gate_v022: PASS — "*"offline suite: SKIPPED"*)
        # A release-grade (--strict) run must EXECUTE the pack's 567 offline
        # conformance tests. The gate's PASS line still reads PASS when the
        # pinned interpreter is unavailable, which is right for a developer run
        # and wrong for a strict one: a strict receipt certifies a release.
        if [ "$STRICT" = 1 ]; then
          printf '%s\n' "$c22" | tail -3
          fail "cortex v0.22 offline conformance suite SKIPPED in a --strict run (set CORTEX_V022_PYTHON or allow the venv bootstrap)"
        else
          echo "  OK $(printf '%s\n' "$c22" | tail -1 | sed 's/^cortex_package_gate_v022: //')"
        fi ;;
      "cortex_package_gate_v022: PASS — "*) echo "  OK $(printf '%s\n' "$c22" | tail -1 | sed 's/^cortex_package_gate_v022: //')" ;;
      *) printf '%s\n' "$c22" | tail -8; fail "cortex v0.22 package gate exited 0 without its PASS line" ;;
    esac
  else
    printf '%s\n' "$c22" | tail -15; fail "cortex v0.22 package (integrity / honesty / validator)"
  fi
  # Negative control, run every time: a copy of the pack carrying a symlinked
  # directory must be refused at the integrity step, before any package code runs.
  # os.walk does not descend into a linked directory, so checking files alone once
  # let unlisted content reach the offline suite (red-team D-01). A guard nobody
  # re-proves decays, so the refusal is asserted here, not assumed.
  c22neg="$(mktemp -d)"
  cp -r docs/axon_cortex_v0_22/axon-cortex-build-v0_22 "$c22neg/pack"
  mkdir -p "$c22neg/outside" && ln -s "$c22neg/outside" "$c22neg/pack/tests/linked"
  c22n_rc=0; c22n=$(./scripts/cortex_package_gate_v022.sh --pkg "$c22neg/pack" 2>&1) || c22n_rc=$?
  rm -rf "$c22neg"
  case "$c22n_rc:$c22n" in
    1:*"SYMLINK  tests/linked/ (directory)"*"no package code was executed"*)
      echo "  OK negative control: a symlinked directory in the pack is refused before package code runs" ;;
    *) printf '%s\n' "$c22n" | tail -8; fail "v0.22 package gate did not refuse a symlinked directory (rc=$c22n_rc)" ;;
  esac
}

# Formatting. This is deliberately BEFORE the build: it is pure text, costs
# under a second, and a fmt failure needs no compiler to be true. It is also
# --all, not -p axon-core, because per-crate scoping is exactly how 37 files of
# drift accumulated unseen in the crates nobody was checking (2980206). Adding a
# crate to the workspace? --all picks it up with no edit here.
stage_fmt() {
  echo "── gate: cargo fmt --all --check ──────────────────────────────────"
  cargo fmt --all -- --check || fail "cargo fmt --all --check (run: cargo fmt --all)"
}

# A package nested inside another package's directory is dead code that still
# ships. `crates/axon-ledger/axon-ledger/` was a PRE-RBAC duplicate of the
# ledger crate inside itself — the shape a contributor or agent revives later,
# carrying the bug just fixed in the real one. Cheap, so it runs early.
# A loopback HTTP server with a wildcard CORS header is reachable cross-origin
# from every page the operator's browser visits. `axon-web`'s /api/deploy
# executes caller-supplied code, so this was remote code execution through any
# visited site. Workspace-wide because the per-crate version of this fix cited
# the offending crate as its own correct model.
stage_no_wildcard_cors() {
  echo "── gate: no wildcard CORS ────────────────────────────────────────"
  run_quiet "no wildcard CORS" bash scripts/no_wildcard_cors.sh
}
stage_no_nested_crates() {
  echo "── gate: no nested package roots ─────────────────────────────────"
  run_quiet "no nested package roots" bash scripts/no_nested_crates.sh
}

# Certified texts are immutable; PROTECTED_VERIFIER_READY, Stage7Ready and
# CX21Ready are DERIVED from evidence (governance/readiness/, generated only);
# Stage 7 / CX-21 stay PREREGISTERED until their readiness is READY, and their
# only entry points call the shared preflight FIRST, refusing otherwise.
# (The trust-root preflight mechanism test builds axon-fabric as root; it runs
# in the BACKGROUND (`par`) beside the serial spine, from after the PCI surfaces,
# and is joined (`par_join`, failure-checked) before the manifest stage, so
# before PASS.)
stage_protected_readiness() {
  echo "── gate: v0.22 protected readiness (derived; certified artifacts pinned) ──"
  python3 -B scripts/protected_verifier_ready.py --check || fail "v0.22 protected readiness"
  python3 -B scripts/test_protected_verifier_ready.py || fail "v0.22 readiness relay (pinned verifier identity)"
  for ep in scripts/v022_stage7_pilot.sh scripts/v022_cx21_experiment.sh; do
    grep -q "protected_verifier_ready.py --require" "$ep" \
      || fail "$ep does not call the protected readiness preflight"
  done
}
# PSV negative matrix: every row A1..A21 cites tests that exist (a renamed or
# deleted test fails here, rather than leaving a row claiming coverage).
stage_psv_matrix() {
  python3 -B scripts/psv_matrix_check.py || fail "v0.22 PSV negative matrix"
}
# The non-normative post-C9 backlog carries every finding of the PSV-1 loop triage and every item, and the PSV-1 non-claims point at it.
stage_postc9_spec() {
  python3 -B scripts/check_postc9_spec.py || fail "post-C9 hardening spec traceability"
}
stage_opkit_ns_drift() {
  python3 -B scripts/opkit_ns_drift.py || fail "no test script may run the operator kit outside ns_run (amendment 92)"
}
stage_opkit_ns_drift_selftest() {
  python3 -B scripts/opkit_ns_drift.py --selftest || fail "opkit_ns_drift selftest"
}
# Every refusal site in the protected helper files (decision A/D) has a
# mutation row, a checkable exemption, or an entry on the counted, greppable
# REMAINDER list of guards no test observes alone; REMAINDER is NOT claimed
# covered (C9 round 3, amendment 48; round 9, amendment 98).
stage_refusal_coverage() {
  python3 -B scripts/v022_refusal_coverage.py || fail "v0.22 protected refusal-site coverage"
}
# Amendment 107: the OBSERVED entries of that gate are recorded survey results. Outside a freeze a
# missing or stale re-survey record is a NOTE, not a failure (the freeze manifest REFUSES without a
# recent record for its head): `scripts/v022_resurvey.py --run` (hours; run it on gpumaster) writes it.
stage_resurvey() {
  python3 -B scripts/test_v022_resurvey.py || fail "v0.22 re-survey record refusals (amendments 107 and 110)"
  python3 -B scripts/test_v022_value_survey.py || fail "v0.22 value survey rules (amendment 110)"
  python3 -B scripts/v022_resurvey.py --check || echo "NOTE: no usable re-survey record for this head (the FREEZE needs one: scripts/v022_resurvey.py --run)"
}
# G29-r22-claim-separation: the repository's own three release claims stay
# separate and false until each has evidence of its own kind.
stage_claim_separation() {
  python3 -B scripts/v022_claim_separation.py || fail "v0.22 release-claim separation"
}

# The benchmark prose against the data it cites, in BOTH directions. Twice in
# one session a figure outlived its measurement — the binary's `--help` was
# still advertising a top-1 accuracy the benchmark README had explicitly
# withdrawn. Both times it was found by reading, which is not a method.
#
# Wired here because a checker nothing invokes is the same defect one layer
# up: it existed, it worked, and it would have run only when someone
# remembered it.
stage_benchmark_docs() {
  python3 crates/axon-cortex/benchmarks/check_docs.py \
    || fail "benchmark docs cite figures the data does not produce"
}

# The analyser produces every headline number the real-model experiment
# reports, and nothing in the Rust suite touches it. It shipped with a
# load-bearing defect: proposal ownership inferred from ORDER, which is wrong
# whenever a candidate is selected but never reaches the generator. Measured
# with the guard removed, it reported "ranking waste is 100% of inference
# spend" on a fixture where half the proposals went to the true target.
stage_analyser_selftest() {
  python3 crates/axon-cortex/benchmarks/selftest_analyse.py \
    || fail "analyser attributes proposals to candidates unsoundly"
}

# The Cortex scorecard: its statistics and refusals on fixtures, then every
# recorded run re-verified against its rows (sha256 + recomputed metrics) and
# README.md / progress.svg compared with a fresh render. A history line whose
# rows changed, or a page nobody regenerated, fails here.
stage_scorecard() {
  python3 crates/axon-cortex/benchmarks/scorecard/scorecard.py selftest \
    && python3 crates/axon-cortex/benchmarks/scorecard/scorecard.py report --check \
    || fail "cortex scorecard self-test failed or README/progress.svg are stale"
}

# The repair-path receipt: Cortex's CONFIG defaults change only through
# promotion/, but a CODE change to what `cortex repair` proposes, accepts or
# reports (the generator-context prompt was one) once became everyone's default
# with no scored comparison. This refuses a working tree whose repair digest
# has neither a dev run not judged worse than its incumbent nor a waiver in
# history.jsonl. Offline, no key; the message names `scorecard.py regress` and
# `scorecard.py waive`.
stage_cortex_receipt() {
  python3 -B crates/axon-cortex/benchmarks/scorecard/scorecard.py receipt --check \
    || fail "cortex repair-path change has no receipt (scorecard.py regress, or waive)"
}

# Protected benchmark sets (crates/axon-cortex/benchmarks/protected.py): each
# pinned corpus still matches its sha256, the spent ledger's hash chain holds
# and begins with the ledger committed at HEAD, every registered corpus loads,
# and the harness self-tests (spend refusal, resume, (id, trial) keying,
# caps_strict grading, the grading-axon integrity abort, hardset build.py's
# exit status and arguments) pass. Fake binaries only: no axon or cortex build
# is run or needed.
stage_protected_sets() {
  python3 -B crates/axon-cortex/benchmarks/protected.py --check \
    && python3 -B crates/axon-cortex/benchmarks/ab/selftest_ab.py \
    && python3 -B crates/axon-cortex/benchmarks/headroom/selftest.py \
    && python3 -B crates/axon-cortex/benchmarks/hardset/selftest_check.py \
    || fail "a protected benchmark set, the spent ledger or the A/B harness self-test failed"
}

# The completeness manifest regenerates AXON-COMPLETENESS.md and refuses a row
# claiming a production proof or a mutation it cannot cite. Wired here because
# a manifest nobody runs is a table of assertions, which is the state it was
# written to replace. (It is the only writer of AXON-COMPLETENESS.md; the other
# stages that read AXON-COMPLETENESS.json never write it.)
stage_completeness() {
  python3 scripts/completeness.py \
    || fail "a completeness claim is not backed by evidence"
}

# The lane machinery (tasks/gate-lane-spec.md, Q4 = B): its self-tests, and the
# registry governance/gate-lanes.json checked against this file, the manifest
# and `cargo metadata`. A stage added here without a registry row would be a
# stage `--lane` cannot see. Seconds; no build.
stage_gate_lane() {
  python3 -B scripts/test_gate_lane.py && python3 -B scripts/gate_lane.py check \
    || fail "gate lane self-test or registry check (scripts/test_gate_lane.py, scripts/gate_lane.py check)"
}

# Two checks the retired fast tier ran and this gate did not (GL-5): every
# active G01 mutation row still anchors exactly once (else the hours-long
# mutation run reports it stale only at its end), and the parity harnesses'
# skip rules and shapes (test_harness_skip.sh; parity_all.sh runs it again under
# --strict). Both read only the source tree: seconds, no cargo.
stage_g01_anchors() {
  python3 -B scripts/g01_anchors.py || fail "G01 mutation anchors (scripts/g01_anchors.py)"
}
stage_harness_skip() {
  bash scripts/test_harness_skip.sh || fail "harness skip rules/shapes (scripts/test_harness_skip.sh)"
}
# Build specs' status lines agree with the ledger (docs-truth DT-6, O-GAP-11):
# offline text checks plus `git merge-base --is-ancestor`; well under a second.
stage_spec_ledger() {
  python3 -B scripts/spec_ledger.py || fail "spec ledger (scripts/spec_ledger.py)"
}

# Release headings bump the version their changes require (release-contract RC-3,
# spec/stability.md rules 3, 4, 6): offline, stdlib only, well under a second.
stage_release_ledger() {
  python3 -B scripts/release_ledger.py || fail "release ledger (scripts/release_ledger.py)"
}

if lane_runs P; then
par "VISION.md focus" stage_vision_focus
par "artifact admission" stage_artifact_admission
par "cortex v0.15 package" stage_cortex_v015
par "cortex v0.22 package" stage_cortex_v022
par "cargo fmt --all --check" stage_fmt
par "no wildcard CORS" stage_no_wildcard_cors
par "no nested package roots" stage_no_nested_crates
par "v0.22 protected readiness" stage_protected_readiness
par "v0.22 PSV negative matrix" stage_psv_matrix
par "post-C9 hardening spec traceability" stage_postc9_spec
par "opkit_ns_drift" stage_opkit_ns_drift
par "opkit_ns_drift selftest" stage_opkit_ns_drift_selftest
par "v0.22 protected refusal-site coverage" stage_refusal_coverage
par "v0.22 re-survey and value survey" stage_resurvey
par "v0.22 release-claim separation" stage_claim_separation
par "benchmark docs" stage_benchmark_docs
par "analyser selftest" stage_analyser_selftest
par "cortex scorecard" stage_scorecard
par "cortex repair-path receipt" stage_cortex_receipt
par "protected benchmark sets" stage_protected_sets
par "completeness manifest" stage_completeness
par "gate lane self-test" stage_gate_lane
par "G01 mutation anchors" stage_g01_anchors
par "harness skip rules/shapes" stage_harness_skip
par "spec ledger" stage_spec_ledger
par "release ledger" stage_release_ledger
par_join
fi

# Long-running jobs must own their result and their cleanup. This gate exists
# because they did not: gate runs launched with `nohup ... &` reported the
# LAUNCHER's exit 0 as the gate's verdict four separate times, and nine leaked
# `axon test` processes plus dozens of orphaned CPU spinners ran for 15+ hours
# because nothing owned them. Cheap (~10s) and placed early on purpose.
# It runs ALONE, after the parallel group has drained: it polls in 0.1 s
# windows, runs a job under a 2 s deadline, and fails if the host's count of
# axon_run_* cgroups grew while it ran, so it must not share the window with
# other stages.
if lane_runs S01; then
stage_begin S01 "managed-run supervision"
echo "── gate: managed-run supervision (result ownership + cancellation scope) ──"
bash scripts/managed_run_gate.sh || fail "managed-run supervision"
stage_end
fi

# The Cortex policy boundary. Its proofs existed but nothing ran them: every
# `cargo test` in this gate targeted axon-core, so `axon-cortex`'s conformance
# gates and the adapter's protocol tests were compiled by the clippy line above
# and executed nowhere. A test that is linted but never run is evidence of
# nothing, and this is the boundary MiCode consults before every effectful
# action — the single place where "the check exists" and "the check runs" most
# need to be the same statement.
#
# Found when an omitted --grant-snapshot was discovered to silently disable the
# staleness refusal: the suite that should have caught it was not part of any
# gate, and five of its six boundary cases were passing vacuously besides.
if lane_runs S02; then
stage_begin S02 "cortex policy boundary tests"
echo "── gate: cortex policy boundary tests ─────────────────────────────"
# The cortex CLI suite shells out to the interpreter at target/debug/axon and
# refuses to run without it. Nothing before this point built it, so the stage
# only ever passed on a binary left in the developer's tree by an earlier
# build — a gate passing on gitignored leftover state rather than on the
# commit it claims to judge.
#
# FOUND by running the gate in a detached worktree at a fixed commit, whose
# target/ starts empty: 18 of 18 cortex CLI tests failed with "the CLI suite
# needs the interpreter at .../src/target/debug/axon". In a pristine clone or
# on CI-from-scratch this stage was never really green.
lane_cargo B1 cargo build --locked -q -p axon-core --no-default-features --bin axon \
  || fail "interpreter build (needed by the cortex CLI suite)"
lane_cargo S02 cargo test --locked -p axon-cortex -p cortex-policy-adapter -p axon-reflex \
  || fail "cortex policy boundary tests"
stage_end
fi

# The v0.22 closed-loop crates — the contract types, the epoch/ledger store and
# the Fabric submit path Cortex dispatches checks through. They were CLIPPY-gated
# below and tested by nothing in this gate (only CI's --workspace run reached
# them): compiled is not run. Placed here, not in the manifest stage, because
# axon-fabric's production-caller tests drive the real `axon` interpreter and
# the real `cortex` binary and FAIL (never skip) without them — both are built
# at this point, into whatever CARGO_TARGET_DIR says. If governance/
# release-verification.json later lists these same commands, the manifest stage
# re-runs them; that costs ~seconds and is the safe direction.
if lane_runs S03; then
stage_begin S03 "v0.22 closed-loop crate tests"
echo "── gate: v0.22 closed-loop crate tests (contracts, loop, fabric) ──"
lane_cargo B2 cargo build --locked -q -p axon-cortex --bins \
  || fail "cortex binary build (needed by axon-fabric's production-caller tests)"
lane_cargo S03 cargo test --locked -p axon-loop-contracts -p axon-loop -p axon-fabric \
  || fail "v0.22 closed-loop crate tests (axon-loop-contracts / axon-loop / axon-fabric)"
stage_end
fi

# R1f: the offline fence sweep. `cortex repair` runs every check under a
# runtime fence derived from the file (AXON_ALLOWED_EFFECTS and the empty
# AXON_ALLOWED_FS_READ/_WRITE/_NET); a fence that changed a test verdict on the
# corpora a paid run is scored on would read as a repair-rate change. Every
# receipt-corpus and heldout1 task, `cortex grant` then `axon test --json` with
# and without the fence: zero status flips required. Offline, no key, seconds;
# a hard gate before any paid run. Both binaries are the ones built just above.
if lane_runs S04; then
stage_begin S04 "cortex fence sweep (R1f)"
echo "── gate: cortex fence sweep (R1f) ─────────────────────────────────"
AXON_BIN="$(built_bin axon)" CORTEX_BIN="$(built_bin cortex)" \
  python3 -B crates/axon-cortex/benchmarks/fence_sweep.py \
  || fail "cortex fence sweep: the runtime fence flips a corpus test (crates/axon-cortex/benchmarks/fence_sweep.py)"
stage_end
fi

# The planted hard-set defects still validate against the code that ranks
# them: every `defects/*.json` spec applies, keeps its scope, passes corpus.py
# validity, and (in-scope) `cortex locate` still ranks its symbol within
# run_ab's --candidates. A locate change that pushed a planted defect out of
# reach was a manual note before this. Offline, no key, seconds; the binaries
# are the ones built above.
if lane_runs S04H; then
stage_begin S04H "hardset build.py --check"
echo "── gate: hardset defects still validate (build.py --check) ────────"
AXON_BIN="$(built_bin axon)" CORTEX_BIN="$(built_bin cortex)" \
  python3 -B crates/axon-cortex/benchmarks/hardset/build.py --check \
  || fail "hardset: a planted defect no longer validates (crates/axon-cortex/benchmarks/hardset/build.py --check)"
stage_end
fi

# v0.22 Stage-5 gates that are EXECUTED here, by name. A registry row in
# governance/cortex_gate_execution_registry.json may only vouch for a package gate
# whose checks a script invoked from THIS file runs; `cargo test -p …` below runs
# the same tests but names no gate. It runs AFTER the closed-loop crate
# tests because the Fabric tests drive the real `axon` and `cortex` binaries, which
# are built just above; placed earlier (as it first was) every production-caller
# test failed with "needs the `axon` binary" on a clean snapshot. The runner fails if a listed test is missing
# or the filtered run executes fewer tests than listed.
if lane_runs S05; then
stage_begin S05 "v0.22 Stage-5 executed gates"
echo "── gate: v0.22 Stage-5 executed gates (G03 G08 G10 G11 G13 G28 G32) ──"
./scripts/v022_stage5_gates.sh || fail "v0.22 Stage-5 gate tests"
stage_end
fi
# Protected Check Isolation — the prerequisite of any protected-verifier claim
# (G01 alone is never sufficient): one row per surface, exact test names.
if lane_runs S06; then
stage_begin S06 "v0.22 PCI surfaces"
echo "── gate: v0.22 Protected Check Isolation surfaces ──"
./scripts/v022_pci_gates.sh || fail "v0.22 Protected Check Isolation surfaces"
stage_end
fi
# The trust-root preflight MECHANISM on a dev fixture. As root it is the second
# longest single stage of the gate (~25 min measured at 9e67b796 on a loaded
# host: ~50 fixtures, each probed as six service UIDs) and it keeps about ONE
# core busy (measured alone: 772 s CPU in 815 s wall), so it runs in the
# BACKGROUND, beside the serial spine from here to the manifest
# stage, and joins (`par_join`, its output printed whole) before the manifest
# stage runs axon-fabric's suite again. The only state it shares with the spine
# is the two binaries it probes: it builds them itself with exactly this
# command, and later stages rebuild target/debug/axon-fabric in other feature
# sets. So the gate builds them here and hands the stage PRIVATE COPIES under
# target/ (same ancestry as target/debug, so the fixture sees the same path
# modes), through the script's own AXON_FABRIC_BIN / AXON_PROTECTED_LAUNCHER_BIN
# inputs. It measures no time. Not root: the script prints NOT_RUN and builds
# nothing, so it runs inline as before.
TR_BINS=""  # set before the guard: the cleanup after the join reads it even when a lane skips S07
if lane_runs S07; then
stage_begin S07 "v0.22 trust-root preflight (inline, or its background start)"
echo "── gate: v0.22 trust-root preflight mechanism (dev mode) ──"
stage_trust_root_preflight() {
  if [ -n "$TR_BINS" ]; then
    AXON_FABRIC_BIN="$TR_BINS/axon-fabric" AXON_PROTECTED_LAUNCHER_BIN="$TR_BINS/axon-protected-launcher" \
      bash scripts/test_trust_root_preflight.sh || fail "v0.22 trust-root preflight mechanism (dev mode)"
  else
    bash scripts/test_trust_root_preflight.sh || fail "v0.22 trust-root preflight mechanism (dev mode)"
  fi
}
if [ "$(id -u)" = 0 ]; then
  lane_cargo B3 cargo build -q -p axon-fabric --bins || fail "cargo build -p axon-fabric --bins (trust-root preflight)"
  tr_built="$(built_bin axon-fabric)" || fail "cannot tell where cargo built axon-fabric (trust-root preflight)"
  TR_BINS="$ROOT/target/gate-trust-root-bins"
  rm -rf "$TR_BINS" && mkdir -m 0755 "$TR_BINS" \
    && cp "$tr_built" "$(dirname "$tr_built")/axon-protected-launcher" "$TR_BINS/" \
    || fail "copying axon-fabric's binaries for the trust-root preflight"
  echo "  started in the background on copies of the binaries just built; output and verdict at its join, before the manifest stage"
  par "v0.22 trust-root preflight mechanism (dev mode)" stage_trust_root_preflight
else
  stage_trust_root_preflight
fi
stage_end
fi
# PSV in a REAL Firecracker guest. SKIP (77: no root/KVM/built image) is a
# NON-RESULT, reported as such, never as a pass.
if lane_runs S08; then
stage_begin S08 "v0.22 PSV real-guest boot"
lane_cargo B4 cargo build -q -p axon-psv --example psv_dev || fail "v0.22 PSV dev tool build"
bash scripts/psv_guest_boot_test.sh; rc=$?
case $rc in
  0) echo "v0.22 PSV real-guest boot test: PASS" ;;
  77) echo "v0.22 PSV real-guest boot test: SKIP (non-result: not proven on this host)" ;;
  *) fail "v0.22 PSV real-guest boot test" ;;
esac
stage_end "$rc"
fi
# guest-fs GF-3: the corpus differential. Host only (no KVM): every tracked .ax
# program under (a) a path run, (f) --source-fd and (b) the guest child's
# fs:none path (axon-guest-init --host-fs-mirror); any difference fails.
if lane_runs S24; then
stage_begin S24 "guest-fs corpus differential"
bash scripts/guest_fs_corpus.sh || fail "guest-fs corpus differential"
stage_end
fi
# guest-fs GF-4: the K5 kernel gate, whose Layer 3 runs the flagship good/evil
# pair in the Linux microVM. SKIP (77: no root/KVM/firecracker/built image) is
# a NON-RESULT: printed, recorded in $SKIPLOG, and FATAL under
# AXON_HARNESS_STRICT=1 (the kernel_enforce_test / b263_qualify convention).
if lane_runs S25; then
stage_begin S25 "axon kernel gate (Linux microVM good/evil)"
bash scripts/axon_kernel_gate.sh; rc=$?
case $rc in
  0) echo "axon kernel gate: PASS" ;;
  77)
    echo "axon kernel gate: SKIP (non-result: Layer 3 not run on this host)"
    echo "axon_kernel_gate" >> "$SKIPLOG"
    if [ "${AXON_HARNESS_STRICT:-}" = 1 ]; then
      fail "axon_kernel_gate SKIPPED under AXON_HARNESS_STRICT=1"
    fi ;;
  *) fail "axon kernel gate" ;;
esac
stage_end "$rc"
fi

# The same crate again with `ai` on, because that feature gates the only
# model-backed generator — the one production path where a model contributes to
# a repair episode. A default-feature run neither compiles nor lints it, so the
# module would rot exactly the way lsp.rs did below: present, plausible, and
# verified by nothing. Clippy as well as test, since the default clippy sweep
# further down also passes no features.
if lane_runs S09; then
stage_begin S09 "cortex ai-generator lint + tests"
lane_cargo S09:lint cargo clippy --locked -p axon-cortex --all-targets --features ai -- -D warnings \
  || fail "cortex ai-generator lint"
lane_cargo S09 cargo test --locked -p axon-cortex --features ai \
  || fail "cortex ai-generator tests"
stage_end
fi

# nhr-evidence NE-1: the NH-R1 S-tests (`--features unattended`) are the §9
# "S-tests green" evidence, and before this stage they ran only inside g01 rows.
# Host prerequisite: uid 0 and an existing /etc/axon (a mount point only: the
# tests mount a private tmpfs over it inside `unshare -m`). Missing either FAILS
# by name; it never skips green. Output is uncaptured (RUST_TEST_NOCAPTURE, an
# env var because a trailing `-- --nocapture` would break lane narrowing), and a
# `SKIP ` line fails the stage: s14 returns early on one when `unshare --user`
# fails, so green means the N7 S-test really ran.
if lane_runs S09U; then
stage_begin S09U "cortex unattended lint + S-tests"
[ "$(id -u)" = 0 ] || fail "cortex unattended S-tests need uid 0 (run the gate as root)"
[ -d /etc/axon ] || fail "cortex unattended S-tests need an existing /etc/axon directory (mount point only)"
lane_cargo S09U:lint cargo clippy --locked -p axon-cortex --all-targets --features unattended -- -D warnings \
  || fail "cortex unattended lint"
S09U_LOG="$(mktemp "${TMPDIR:-/tmp}/gate-s09u.XXXXXX")"
S09U_RC=0
export RUST_TEST_NOCAPTURE=1
exec 3>&1 4>&2 >"$S09U_LOG" 2>&1
lane_cargo S09U cargo test --locked -p axon-cortex --features unattended \
  || S09U_RC=$?
exec 1>&3 2>&4 3>&- 4>&-
unset RUST_TEST_NOCAPTURE
cat "$S09U_LOG"
if [ "$S09U_RC" != 0 ]; then rm -f "$S09U_LOG"; fail "cortex unattended S-tests"; fi
S09U_SKIPS="$(grep '^SKIP ' "$S09U_LOG")"
rm -f "$S09U_LOG"
[ -z "$S09U_SKIPS" ] || fail "cortex unattended S-tests printed a SKIP line (an S-test did not run): $S09U_SKIPS"
stage_end
fi


# A gate function that produced no readable verdict must not be scored as a
# pass. Landed RED and deliberately unwired; wired here now that it is green,
# because a gate nobody runs is the defect one layer up.
if lane_runs S10; then
stage_begin S10 "gate_verdict_is_read"
AXON="$(built_bin axon)" bash scripts/gate_verdict_is_read.sh \
  || fail "a safety gate with no readable verdict is being scored as passed"
stage_end
fi


if lane_runs S11; then
stage_begin S11 "native codegen build"
echo "── gate: native codegen build ─────────────────────────────────────"
lane_cargo B5 cargo build --locked -p axon-core || fail "native build"
stage_end
fi

# AUDIT T15 (finding P5-34). Nothing ever built the serde-json feature — not
# gate.sh, not CI — so lsp.rs rotted silently as new Type variants landed and
# `cargo check --features serde-json` failed outright. That means `axon lsp` and
# `axon parse --json`, both advertised in CLAUDE.md under "Phase 4 ✅ Complete",
# could not be compiled at all. An advertised command with no build gate is a
# command that will eventually stop existing without anyone noticing.
if lane_runs S12; then
stage_begin S12 "feature builds + tests (serde-json, asi-runtime)"
echo "── gate: feature builds (axon lsp / axon parse --json; asi-runtime) ─"
# ceilings CE-1: the `asi-runtime` feature (live AI in the interpreter, the AI
# endpoint pin) had no gate line at all, so a cfg(asi-runtime) edit could stop
# compiling unseen. Measured 8.0 s cold (fresh target dir) on this host, so it runs on every gate.
cargo check --locked -p axon-core --no-default-features --features asi-runtime \
  || fail "asi-runtime feature check"
# clippy type-checks what `cargo check` did (lib + bin) plus every test target,
# and -D warnings also fails on what check only warns about. No other axon-core
# clippy run enables serde-json, so lsp.rs lints went unseen (four by 2026-10).
cargo clippy --locked --no-default-features --features serde-json -p axon-core --all-targets -- -D warnings \
  || fail "serde-json clippy (axon lsp / axon parse --json)"
# AX-10. `cargo check` (and clippy) never runs the monomorphization collector, which
# is where the internally-tagged AST derive stalled forever - so a check passed
# while no build of `axon parse` could finish. Building and running the AST
# JSON test (beside codegen, the combination once thought to collide) does.
cargo test --locked -p axon-core --features serde-json --lib program_json_tests \
  || fail "serde-json + codegen build and AST JSON round-trip"
# The LSP's own tests (lsp.rs unit tests + tests/lsp_multi_file.rs) compile only
# under serde-json, so the default test stage never ran them: the clippy above
# proves lsp.rs BUILDS (and lints clean), not that an imported module's diagnostic lands in the
# right file. G3 (gaps-spec) wired them here.
cargo test --locked -p axon-core --no-default-features --features serde-json \
  --lib lsp::tests || fail "lsp unit tests (serde-json)"
cargo test --locked -p axon-core --no-default-features --features serde-json \
  --test lsp_multi_file || fail "lsp multi-file tests (serde-json)"
stage_end
fi

if lane_runs S13; then
stage_begin S13 "lib clippy"
echo "── gate: clippy (lib, -D warnings) ────────────────────────────────"
cargo clippy --locked --no-default-features -p axon-core -- -D warnings || fail "lib clippy"
stage_end
fi

# BUG_HUNT #35: the runtime crates (axon-rt/axon-ai/axon-surface) used to be
# invisible to the clippy gate (scoped to -p axon-core), hiding ~80 lints. They
# are now clippy-clean under --all-targets (the intentional C-ABI ptr-deref
# seams carry a documented crate-level allow), so the gate enforces them. They
# have no codegen feature, so this is cheap and needs no --no-default-features.
# axon-vm/axon-attest joined 2026-07-19 (found while sizing R33.S2a): same class
# of gap, same fix -- 3 pre-existing findings in axon-vm (a too-many-arguments
# and a manual-range-contains in main.rs, a dead-code AxonManifest struct) fixed
# with #[allow(..)]/a mechanical rewrite, no behavior change; axon-attest was
# already clean.
# axon-ledger joined 2026-07-31 (R18 governance audit): same coverage-gap class
# — the crate landed as a workspace member with 63 tests but was never lint-
# gated; 2 mechanical clippy fixes (a ?-operator rewrite, a redundant &) made
# it clean, no behavior change.
if lane_runs S14; then
stage_begin S14 "runtime-crate clippy"
echo "── gate: clippy runtime crates (-D warnings) ─────────────────────"
# O-RLM-04: this list is an ALLOWLIST, not the workspace, so a crate absent from
# it is simply unlinted — and a green gate reads as coverage. Six crates were
# outside it (axon-intent, axon-os, axon-web, axon-audit, axon-certcheck,
# axon-signal); axon-os alone carried ~11 warnings including a dead function.
# Third recorded sighting of this class, so the fix is the list AND this note.
# Adding a new crate to the workspace? Add it here in the same commit.
# axon-gfx, axon-guest-init and axon-wasm joined 2026-09-17 (FOURTH sighting of
# this class, which is why the check below now exists rather than another note).
# axon-gfx and axon-guest-init were already clean. axon-wasm needed one fix: its
# generated `tests/oracle.rs` is `include!`d by the browser test and read only on
# wasm32, but living under tests/ cargo ALSO builds it as a host integration test
# with no test fns, where the static is genuinely unused — so the crate could not
# be lint-gated at all.
# axon-forge-intel joined 2026-11-29 (tasks/forge-intel-spec.md FI-0), in the
# commit that added the crate; axon-forge-fabric the same day (FI-97, receipt half).
cargo clippy --locked -p axon-rt -p axon-rt-ai -p axon-ai -p axon-surface -p axon-gfx -p axon-gfx-mock \
  -p axon-domain -p axon-vm -p axon-attest -p axon-ledger -p axon-intent \
  -p axon-os -p axon-web -p axon-audit -p axon-certcheck -p axon-signal \
  -p axon-guest-init -p axon-wasm -p axon-cortex -p cortex-policy-adapter \
  -p axon-reflex -p axon-loop-contracts -p axon-canonical \
  -p axon-fabric -p axon-loop -p axon-psv -p axon-workspace-recipe -p axon-jobctl -p axon-forge-intel \
  -p axon-forge-fabric \
  --all-targets -- -D warnings \
  || fail "runtime-crate clippy"
stage_end
fi

# COVERAGE CHECK — the note above has been written three times and the list
# drifted anyway, because a comment cannot fail a build. Every workspace member
# must be either lint-gated above (or as axon-core separately) or named here with
# a reason. Adding a crate without doing one of those now turns the gate RED.
if lane_runs S15; then
stage_begin S15 "clippy coverage"
echo "── gate: clippy coverage (every crate gated or excused) ──────────"
# CLIPPY_EXCUSED (the crates excused, each with its reason) is defined near the
# top of this file.
# tr: `sort -u` is newline-separated, and the `case` glob below matches on
# SPACES. Without it nothing ever matches — the check fails closed (every crate
# "uncovered") rather than open, but it would still have been wrong.
#
# The pattern was `-p axon-[a-z-]+`, which could only ever see crates named
# `axon-*`. `cortex-policy-adapter` — the process MiCode consults for every
# effectful action — was therefore reported uncovered no matter what was added
# to the clippy line above: the detector for drift had the same blind spot as
# the thing it detects. This is the FIFTH sighting of the class, and the first
# where the check itself was the cause, so the pattern now matches any crate
# name rather than one vendor prefix.
_gated="$(grep -oE '\-p [a-z][a-z0-9_-]*' "$0" | awk '{print $2}' | sort -u | tr '\n' ' ')"
_missing=""
for _c in $(ls crates); do
  case " $_gated $CLIPPY_EXCUSED " in
    *" $_c "*) ;;
    *) _missing="$_missing $_c" ;;
  esac
done
if [ -n "$_missing" ]; then
  echo "gate: these crates are neither clippy-gated nor excused:$_missing"
  echo "gate: add them to the clippy line above, or to CLIPPY_EXCUSED with a reason."
  fail "clippy coverage"
fi
echo "  ✓ all $(ls crates | wc -l) workspace crates are lint-gated or excused"
stage_end
fi

# ORDERING, twice revised, and both revisions were driven by measurement.
#
# This stage takes the better part of an hour, so it was moved BELOW the cheap
# lint/boundary checks: two gate runs had spent ~80 minutes and then failed on
# a one-line lint, invalidating everything the expensive stage established.
#
# But moving it below the NATIVE CODEGEN BUILD broke the parity stages, because
# `cargo test -p axon-core --no-default-features` rebuilds `target/debug/axon`
# WITHOUT codegen, overwriting the codegen-capable binary the later harnesses
# need. Measured: `wasm_browser_io_parity: FAIL — $AXON has no codegen backend
# (E0907)`. The harness refused to call that a skip, which is why it was
# visible at all.
#
# So it sits here: after the cheap checks, before the codegen build that
# restores the binary the parity stages consume. Nothing is weakened — every
# stage still runs and still blocks; only the order changed.
if lane_runs S16; then
stage_begin S16 "axon-core tests"
echo "── gate: tests (--no-default-features) ─────────────────────────────"
if [ "$USE_NEXTEST" = 1 ] && command -v cargo-nextest >/dev/null 2>&1; then
  cargo nextest run -p axon-core --no-default-features || fail "tests (nextest)"
else
  lane_cargo S16 cargo test --locked -p axon-core --no-default-features || fail "tests"
fi
stage_end
fi

# REBUILD the codegen binary. The stage above rebuilt `target/debug/axon`
# WITHOUT codegen, and every parity harness below consumes that path. Measured
# when this rebuild was absent: `wasm_browser_io_parity: FAIL — $AXON has no
# codegen backend (E0907)`. The harness refused to call it a skip, which is the
# only reason it was visible rather than a silent 14-harness gap.
if lane_runs S17; then
stage_begin S17 "codegen rebuild"
echo "── gate: restore the codegen binary after the no-default test stage ──"
lane_cargo B6 cargo build --locked -q -p axon-core --bin axon || fail "codegen rebuild after tests"
stage_end
fi

# R50 §8 parity corpus: `axon run` under AXON_ENGINE=vm byte-identical to the
# tree-walker. Only the retired fast tier ran it (GL-5). It wants the RELEASE
# interpreter (the tree-walker runs qsort in ~6 s there and ~58 s in debug,
# against a 30 s per-run limit), built here as its own step so the build is a
# registry build row and the binary is the one this target dir holds.
if lane_runs S22; then
stage_begin S22 "vm parity (tree vs VM)"
echo "── gate: vm_parity.sh (AXON_ENGINE=vm vs tree, release interpreter) ──"
lane_cargo B7 cargo build --locked -q --release -p axon-core --no-default-features --bin axon \
  || fail "release interpreter build (vm_parity.sh)"
AXON_BIN="$(built_bin axon "" release)" ./scripts/vm_parity.sh || fail "vm_parity.sh (tree vs VM)"
stage_end
fi

# Join the background trust-root preflight (started after the PCI surfaces)
# before the manifest stage, so no axon-fabric test run ever overlaps it.
if [ "${#PAR_PIDS[@]}" -gt 0 ]; then
  echo "── gate: join: v0.22 trust-root preflight mechanism (ran in the background) ──"
  par_join
fi
[ -z "$TR_BINS" ] || rm -rf "$TR_BINS"

# ── REQUIRED CRATE VERIFICATION, driven by the manifest ────────────────────
#
# WHY THIS STAGE EXISTS. This gate COMPILED 20 of 22 crates (the clippy stage
# above runs --all-targets, which builds their tests) while RUNNING the tests
# of only five. `axon-ledger` — the crate holding the RBAC model, record
# attribution, the MCP serving surface and webhook egress, and where every
# authority fix of the 2026-09 hardening pass landed — was among those whose
# tests never executed. A green gate said nothing about it, and nothing
# noticed, because the coverage intent existed only as shell fragments here.
#
# Compiling a test is not running it. The list now lives in
# governance/release-verification.json, where `release_manifest.rs` checks it
# against the actual workspace members, so a new crate cannot arrive without a
# classification and an A/B crate cannot exist without a required command.
# The dependency graph is the one build input a commit hash did not pin until
# Cargo.lock was tracked (473480f). Runs early and unconditionally: it is
# seconds, and everything below builds against whatever the lockfile says.
if lane_runs S19; then
stage_begin S19 "lockfile"
echo "── gate: lockfile tracked and current ────────────────────────────"
./scripts/lockfile_gate.sh || fail "lockfile gate"
stage_end
fi

if lane_runs S20; then
stage_begin S20 "required crate verification (manifest)"
echo "── gate: required crate verification (manifest-driven) ───────────"
MANIFEST="$ROOT/governance/release-verification.json"
[ -f "$MANIFEST" ] || fail "release verification manifest missing at $MANIFEST"
# axon-core's own command is run by the dedicated stage above, which must
# precede the codegen rebuild; re-running it here would cost ~10 minutes to
# learn the same fact twice. It is skipped BY NAME, and `release_manifest.rs`
# still requires it to be declared, so the declaration cannot quietly vanish.
while IFS= read -r cmd; do
  [ -n "$cmd" ] || continue
  echo "   → $cmd"
  # shellcheck disable=SC2086
  lane_cargo S20 $cmd || fail "required verification: $cmd"
done < <(python3 - "$MANIFEST" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1]))
for name, spec in sorted(m["crates"].items()):
    if spec.get("class") not in ("A", "B"):
        continue
    if name == "axon-core":
        continue  # run by its own stage above; see the comment in gate.sh
    for c in spec.get("required", []):
        print(c)
PYEOF
)
stage_end
fi

# genviab's self-test (tasks/genviab-b2-spec.md §3, NH-G6): build.py's
# mechanical checks, the once guard and both graders, against the axon and
# axon-intent THIS gate builds. GENVIAB_REQUIRE_BINS=1: a missing binary is a
# FAIL, never a printed skip. No model call, no spend.
if lane_runs S23; then
stage_begin S23 "genviab-selftest"
echo "── gate: genviab selftest (GENVIAB_REQUIRE_BINS=1) ───────────────"
lane_cargo B8 cargo build --locked -q -p axon-core -p axon-intent --bin axon --bin axon-intent \
  || fail "axon + axon-intent build (genviab selftest)"
GENVIAB_REQUIRE_BINS=1 AXON_BIN="$(built_bin axon)" AXON_INTENT_BIN="$(built_bin axon-intent)" \
  python3 -B crates/axon-intent/benchmarks/genviab/selftest.py \
  || fail "genviab selftest (crates/axon-intent/benchmarks/genviab/selftest.py)"
stage_end
fi

# A lane (or the audit's --lane-units run) ends here: it refuses --strict and
# --profile, so nothing below applies, and it never prints the PASS line.
if [ -n "$LANE_SEL" ]; then
  echo ""
  skip_notice
  stage_table
  if [ "$LANE" = lane ]; then
    python3 -B scripts/gate_lane.py footer "$LANE_SEL"
  else
    echo "lane-units: $LANE_UNITS done — not the gate"
  fi
  exit 0
fi

if [ "$STRICT" = 1 ]; then
  echo "── gate: clippy (--all-targets, -D warnings) ─────────────────────"
  cargo clippy --locked --no-default-features -p axon-core --all-targets -- -D warnings || fail "all-targets clippy"

  # BUG_HUNT #35 follow-on: the codegen feature (axon-core WITH default features)
  # was never clippy-gated — the lib clippy above uses --no-default-features, so
  # the entire IR-emitter path (codegen/*.rs) was invisible. It is now clean
  # (~86 mechanical .into()/let-_/&Path lints fixed, verified native==interp via
  # the parity harnesses), so --strict enforces it going forward. Only under
  # --strict because it links LLVM (slower than the interp-only passes).
  echo "── gate: clippy codegen feature (--all-targets, -D warnings) ─────"
  cargo clippy --locked -p axon-core --all-targets -- -D warnings || fail "codegen-feature clippy"

  # Coverage gap closed: the test stage above runs --no-default-features, so any
  # `#[cfg(feature = "codegen")]` integration test (e.g. the end-to-end runtime
  # `@[verify]` enforcement test) was NEVER executed by the gate — a regression
  # there stayed green. --strict now also runs the codegen-gated integration
  # tests. Scoped to the integration_fixtures target (the only home of codegen-
  # gated tests today); the rest already run under the interp pass / via the
  # CARGO_BIN_EXE harnesses. Under --strict only because it links LLVM.
  echo "── gate: codegen-gated integration tests ────────────────────────"
  cargo test --locked -p axon-core --test integration_fixtures || fail "codegen integration tests"

  # Codegen lib unit tests (R1d Slice-3 drift kill-gate,
  # governance/specs/R1d-single-source-builtins.md; native-parity NPD-3): every
  # test under `codegen::` lives behind #[cfg(feature = "codegen")] (lib.rs), so
  # the standard-gate `cargo test --no-default-features` at the top compiles them
  # out (0 run) and the integration_fixtures line above skips --lib entirely — a
  # BUILTIN_EXTERNS/STR_OUT_EXTERNS table-drift regression passed both gates
  # green (same class as the clippy allowlist gap above). Run the whole
  # `codegen::` module (builtin_externs drift tests, freestanding traps, the
  # native-parity IR tests) explicitly with default features (codegen on).
  # Cheap: same build as the two stages above, ~25 tests, ~0s.
  echo "── gate: codegen lib unit tests (R1d slice 3, NPD-3) ────────────"
  cargo test --locked -p axon-core --lib codegen:: || fail "codegen lib unit tests"

  # The two-engine invariant (I-2): native codegen + AOT-wasm must match the
  # interpreter oracle byte-for-byte. ~22 scripts/*_parity.sh harnesses assert
  # this, but were historically run ad hoc — which is how the silent-divergence
  # bugs (#27/#36/#38/#39/parse_*_or) reached main. parity_all.sh runs the whole
  # suite; a real divergence fails the gate, toolchain-absent harnesses skip
  # cleanly. Under --strict only (links LLVM + runs wasmtime; 21m42s strict
  # standalone, 55/2/0 of 57, 2026-10-15; part of a 43m24s --strict gate).
  echo "── gate: parity suite (interp ↔ codegen / AOT-wasm) ─────────────"
  AXON_HARNESS_STRICT=1 ./scripts/parity_all.sh --quiet || fail "parity suite"

  # The WASI env-control refusal. Separate from parity_all because it is not a
  # parity question: it asserts that a wasm32-wasip1 build REFUSES the
  # interpreter-only env controls rather than performing the effects anyway,
  # and — asserted separately, because the two wasm targets' control surfaces
  # genuinely differ — that wasm32-unknown-unknown does NOT carry the refusal,
  # having no environment channel to police. Placed under --strict beside the
  # other wasm work, since it needs wasmtime and both wasm targets.
  echo "── gate: WASI env-control refusal (wasip1 vs browser) ───────────"
  AXON="$(built_bin axon)" ./scripts/wasi_env_control_gate.sh || fail "WASI env-control gate"

  # THE BROADEST SWEEP IN THE REPO, and it ran nowhere. `all_examples_parity`
  # compares EVERY example under interp and native rather than a curated list —
  # it is what caught the `llvm_sizeof`-reports-8-bytes Result-payload memory
  # corruption, a bug no per-construct harness had found.
  #
  # Placed HERE, immediately after the parity suite, because placement decides
  # whether it runs at all: this harness SKIPS (exit 0) when `target/debug/axon`
  # cannot codegen, and the smt stage near the end of this file builds
  # --no-default-features, leaving exactly that binary behind. Wired at the
  # bottom it would have skipped on every run while reporting success.
  #
  # So the exit code is not trusted on its own — the PASS line carries a COUNT,
  # and a skip is made loud rather than silent.
  echo "── gate: all-examples parity (previously unwired) ───────────────"
  if ape=$(./scripts/all_examples_parity.sh 2>&1); then
    case "$ape" in
      *"PASS — "*examples*)
        echo "  OK $(printf '%s' "$ape" | grep -o 'PASS — .*' | head -1)" ;;
      *skipping*)
        printf '%s\n' "$ape" | tail -3 | sed 's/^/  /'
        fail "all_examples_parity SKIPPED — it needs a codegen binary, and the \
stage order means it should have had one here" ;;
      *) printf '%s\n' "$ape" | tail -5
         fail "all_examples_parity exited 0 without its PASS line" ;;
    esac
  else
    printf '%s\n' "$ape" | tail -10; fail "all-examples parity"
  fi

  # The per-requirement ACCEPTANCE gates. `r22_acceptance_gate.sh` and
  # `r44_acceptance_gate.sh` assert the §0 checks their specs declare — the
  # intent/approve gateway and the accumulating session respectively. Both are
  # maintained (one was repaired earlier today when a diagnostic string moved)
  # and both pass, and until now NOTHING ran them: they were referenced only by
  # their own specs and governance docs, by no script, test or CI job.
  #
  # That is the same shape as the CI job named "native/interp parity" that had
  # never run the parity suite, and as the 14 fixtures reachable from no test.
  # A gate nobody invokes reports nothing, including when it would have failed.
  echo "── gate: per-requirement acceptance gates (R22, R44) ────────────"
  run_quiet "R22 acceptance gate" ./scripts/r22_acceptance_gate.sh
  run_quiet "R44 acceptance gate" env AXON="$(built_bin axon)" ./scripts/r44_acceptance_gate.sh

  # Two more harnesses that NOTHING invoked — found by the coverage-metric
  # audit, which measured execution instead of counting mentions. Between them
  # they are the entire execution story for 8 bpf/TEE builtins; those builtins'
  # only other coverage was `check_fixture`, which type-checks and never runs.
  #
  # Both pass on this host today: ebpf_verify.sh gets its object ACCEPTED by
  # the in-kernel verifier, and tee_sim_run.sh verifies the baseline and the
  # type rule. Both skip honestly when their capability is genuinely absent
  # (no llvm-objdump, not root, no gramine) rather than reporting success.
  # A harness nobody invokes reports nothing, including when it would fail.
  echo "── gate: previously-unwired harnesses (eBPF verifier, TEE simulation) ──"
  run_quiet "eBPF verifier harness" env AXON_BIN="$(built_bin axon)" ./scripts/ebpf_verify.sh
  run_quiet "TEE simulation harness" ./scripts/tee_sim_run.sh

  # THE THREE DOMAIN ROUND-TRIPS. `governance/specs/R22-domain-modules.md`
  # ticks all three as done; nothing ran them. They are the only end-to-end
  # evidence that axon-domain's codecs work through the real CLI — the unit
  # tests exercise the Rust side, these exercise the language boundary.
  #
  # Measured before wiring, because "orphaned" and "would pass" are different
  # claims: all three PASS on this host, in seconds.
  echo "── gate: domain round-trips (FIX, FHIR, Modbus — previously unwired) ──"
  for dh in fix_codec fhir_roundtrip modbus_roundtrip; do
    run_quiet "$dh round-trip" ./scripts/$dh.sh
  done

  # Three MORE acceptance gates nothing invoked, found by re-running the same
  # "which scripts does nothing call?" probe after wiring the first two. Each
  # asserts the §0 checks its spec declares, each passes today, and each was
  # running nowhere. R34's in particular verifies a stamp -> verify -> tamper ->
  # BROKEN chain through the real CLI; that evidence was being produced and
  # discarded on every run that never happened.
  echo "── gate: acceptance gates R33, R34, R39 (previously unwired) ────"
  run_quiet "R33 acceptance gate" ./scripts/r33_acceptance_gate.sh
  run_quiet "R34 acceptance gate" ./scripts/r34_acceptance_gate.sh
  run_quiet "R39 Slice 1 gate" ./scripts/r39_slice1_gate.sh

  # R23 is the one REQUIREMENTS.md cites as the evidence for "Landed 100%",
  # and nothing invoked it. It passes — verified by running it — and it is the
  # only caller of `cargo test -p axon-certcheck --features smt`, so R23's own
  # A5 check (certificate emission byte-identical) ran nowhere either: the
  # gate's smt stage is -p axon-core only.
  run_quiet "R23 acceptance gate" ./scripts/r23_acceptance_gate.sh

  # R26/R27/R28/R29 — cited by REQUIREMENTS.md as the evidence those landed,
  # and reachable from no execution root. They ARE run by axon_safety_gate.sh,
  # which nothing invokes, so the whole subtree hung off nothing.
  #
  # Wired DIRECTLY rather than by wiring their parent. The parent re-runs BUILD
  # and the full unit suite and a flagship demo — all of which this gate has
  # already done by this point — for about 25 minutes of duplication. These four
  # standalone cost 23 SECONDS total (measured: 1s, 7s, 11s, 4s). Minimising the
  # number of WIRINGS and minimising the WORK are different objectives, and here
  # they disagree; this picks the work.
  # THE GUEST-KERNEL SYSCALL GATE'S ONLY LIVE PROOF, previously invoked by
  # nothing — not gate.sh, not CI, not another script.
  #
  # What it proves is ONE direction: policy withholds FS -> a real openat reaches
  # syscall_dispatch and is DENIED, the guest halts with exit 8. The second case
  # is NOT an allow-path control (FG-041 / F161): under an FS-granting policy the
  # kernel reaches its grant branch and halts WITHOUT issuing any syscall, because
  # sysretq back to ring 3 needs DPL-3 GDT segments that do not exist yet. This
  # used to be reported as "enforced live, both directions" on the strength of a
  # print line. Case 2 now asserts the absence of any syscall-dispatch marker, so
  # it pins "no syscall issued" rather than claiming a permitted one.
  #
  # Output is NOT discarded. This harness exits 0 when its prerequisites are
  # absent, so `>/dev/null 2>&1 || fail` would make a skip byte-indistinguishable
  # from a pass — which is the defect that left 16 harnesses hanging off nothing
  # in the first place. A skip is printed, recorded in $SKIPLOG, and FATAL under
  # AXON_HARNESS_STRICT=1.
  if out=$(./scripts/kernel_enforce_test.sh 2>&1); then
    case "$out" in
      *"PASS — deny direction enforced live; allow path NOT implemented"*)
        echo "  OK kernel_enforce_test: deny direction enforced live; allow path NOT implemented (FG-041)" ;;
      *skipping*)
        echo "  SKIP kernel_enforce_test — prerequisites absent on this host; this measured NOTHING:"
        printf '%s\n' "$out" | sed 's/^/       /' | head -3
        echo "kernel_enforce_test" >> "$SKIPLOG"
        if [ "${AXON_HARNESS_STRICT:-}" = 1 ]; then
          fail "kernel_enforce_test SKIPPED under AXON_HARNESS_STRICT=1"
        fi ;;
      *)
        echo "$out"; fail "kernel_enforce_test exited 0 without its PASS line" ;;
    esac
  else
    echo "$out"; fail "kernel_enforce_test (guest-kernel syscall enforcement)"
  fi

  # The v0.22 PAIRED interop gate: real axon-loop and real `micode exec` bytes
  # in both directions, negatives asserting absence of effect. It was the only
  # real-peer evidence for the closed loop and was invoked by nothing
  # (B_gates.json, C_offline_tests.json). Same PASS-line rule as above: exit 0
  # is not trusted alone. A SKIP (no MiCode worktree at ../micode-v022-wt and no
  # MICODE_DIR) is printed and counted, never scored as a pass, and is FATAL
  # under AXON_HARNESS_STRICT=1 (the harness itself exits 3 then).
  if lig=$(./scripts/loop_interop_gate.sh 2>&1); then
    case "$(printf '%s\n' "$lig" | tail -1)" in
      "loop_interop_gate: PASS — "*)
        echo "  OK $(printf '%s\n' "$lig" | tail -1)" ;;
      "loop_interop_gate: SKIP — "*)
        echo "  SKIP $(printf '%s\n' "$lig" | tail -1) — this measured NOTHING"
        echo "loop_interop_gate" >> "$SKIPLOG" ;;
      *) printf '%s\n' "$lig" | tail -5; fail "loop_interop_gate exited 0 without its PASS line" ;;
    esac
  else
    printf '%s\n' "$lig" | grep -E 'FAIL|FATAL|assertions:' | tail -15
    fail "loop_interop_gate (Axon <-> MiCode v0.22 paired interop)"
  fi

  # The MiCode half of the v0.22 named-test evidence: the exact MiCode tests
  # that back each MiCode-side gate row in the execution registry, against the
  # same peer the interop gate pairs with. "The whole MiCode suite passed"
  # names no gate; this does. Same PASS-line and SKIP rules as above.
  if mgs=$(./scripts/v022_micode_gates.sh 2>&1); then
    case "$(printf '%s\n' "$mgs" | tail -1)" in
      "v022_micode_gates: PASS — "*)
        echo "  OK $(printf '%s\n' "$mgs" | tail -1)" ;;
      "v022_micode_gates: SKIP — "*)
        echo "  SKIP $(printf '%s\n' "$mgs" | tail -1) — this measured NOTHING"
        echo "v022_micode_gates" >> "$SKIPLOG" ;;
      *) printf '%s\n' "$mgs" | tail -5; fail "v022_micode_gates exited 0 without its PASS line" ;;
    esac
  else
    printf '%s\n' "$mgs" | grep -E 'FAIL|FATAL' | tail -15
    fail "v022_micode_gates (MiCode-side v0.22 gate tests)"
  fi

  # B263 physical qualification of the protected Linux microVM profile
  # (root + KVM + firecracker/jailer + built dist/guest-linux artifacts).
  # PASS_WITH_BLOCKED (exit 3) FAILS this gate: qualification is not earned
  # while any required assertion is BLOCKED, and today four are (x1-x4, see
  # b263_qualify.sh). That is deliberate — reporting it as a named open blocker
  # would let a strict gate go green over an unqualified profile. SKIP (exit 4,
  # prerequisite absent) is printed and counted, FATAL under AXON_HARNESS_STRICT=1.
  b263_rc=0; b263=$(./scripts/b263_qualify.sh 2>&1) || b263_rc=$?
  b263_last="$(printf '%s\n' "$b263" | tail -1)"
  case "$b263_rc:$b263_last" in
    "0:b263_qualify: PASS — "*) echo "  OK $b263_last" ;;
    "4:b263_qualify: SKIP — "*)
      echo "  SKIP $b263_last"
      echo "b263_qualify" >> "$SKIPLOG"
      [ "${AXON_HARNESS_STRICT:-}" = 1 ] && fail "b263_qualify SKIPPED under AXON_HARNESS_STRICT=1" ;;
    "3:b263_qualify: PASS_WITH_BLOCKED — "*)
      echo "  $b263_last"
      fail "b263_qualify PASS_WITH_BLOCKED — the protected Linux profile is NOT qualified (BLOCKED rows are open blockers, not passes)" ;;
    *) printf '%s\n' "$b263" | tail -15; fail "b263_qualify (exit $b263_rc)" ;;
  esac

  run_quiet "R26 acceptance gate" ./scripts/r26_acceptance_gate.sh
  run_quiet "R27 acceptance gate" ./scripts/r27_acceptance_gate.sh
  run_quiet "R28 acceptance gate" ./scripts/r28_acceptance_gate.sh
  run_quiet "R29 acceptance gate" ./scripts/r29_acceptance_gate.sh

  # R31 — its own header has said, since it was written:
  #   "Wire into gate.sh --strict once R28/R29 reach stable artifact paths."
  # R28 and R29 are wired directly above as of this session, so the precondition
  # the author named is now met. The gate does not merely check that its ten
  # normative test names EXIST; it parses a real suite run and requires each to
  # report `... ok`, because a name-grep cannot distinguish a passing test from
  # an #[ignore]d one or from a name that survives only in a comment. Measured:
  # exit 0, "ALL CHECKS PASSED".
  run_quiet "R31 acceptance gate" ./scripts/r31_acceptance_gate.sh

  # R39 slices 3, 4 and 5. REQUIREMENTS.md cites all three as the evidence R39
  # landed, all three pass, and nothing invoked any of them.
  #
  # 41s total for 29 assertions (measured: 35s/11, 4s/8, 2s/10), which is what
  # makes them continuous rather than conditional. Verified TWICE in a worktree
  # that has never run these — once by a subagent and once here — because a gate
  # verified only in a long-lived checkout can pass on ignored leftover state
  # and fail in every fresh clone. That is not hypothetical: r27 and r29 were
  # wired earlier in this session on exactly that mistake.
  # Slice 2 is wired ahead of 3-5 because it carries r39_slice2_validate.sh:
  # that script's only caller is this one, so wiring this makes BOTH reachable.
  # Its check B is the interesting half — a scratch copy of governance/specs/
  # with four deliberately injected bugs, which both validators must find. It
  # proves the port detects bugs rather than proving two validators agree an
  # already-clean tree is clean.
  # R32 — the formal-corrigibility proof artifacts (TLA+ model, TLC config, Coq
  # proof). Measured here: PASS=20 FAIL=0 SKIPPED=0, "all checks ran, none
  # skipped", including coqc_compile — the Coq proof genuinely compiles.
  #
  # Its completeness is HOST-DEPENDENT and its exit code does not say so. With
  # TLC/coqc absent it reports each missing check as SKIPPED and still exits 0.
  # The prose is honest ("SKIPPED is not a substitute for PASS: it is an honest
  # report that the check did not run at all") but gate.sh reads exit codes, not
  # prose — the same gap that made axon_safety_gate's verdict unreadable to a
  # caller. So this is wired to RUN, not to certify: its evidence class is
  # toolchain-conditional, and EVIDENCE_CLASSES.md types it rather than this
  # line pretending it is continuous.
  # R25 — an Axon program running AS a Zephyr application on ARM Cortex-M under
  # QEMU. This could not be wired before today: the gate was UNPASSABLE, because
  # synthesize_freestanding_trap emitted x86 port I/O ("outb", constraints
  # {dx},{al}) for every --freestanding target, so the thumbv7m build died at
  # codegen with `couldn't allocate input reg for constraint '{dx}'`. The trap is
  # now target-aware (x86 keeps outb+hlt; ARM gets bkpt #<marker> + wfi).
  #
  # Verified end to end here, not inferred: exit 0, "PASS: Axon ran on
  # Zephyr/Cortex-M under QEMU — banner + computed 23 + 42", with every skip
  # guard passing (west, cmake, ninja, qemu-system-arm, ZEPHYR_BASE, the
  # arm-zephyr-eabi SDK) rather than the gate skipping past them.
  #
  # On a host without the Zephyr SDK it skips honestly, naming the missing tool.
  # That is the external_hardware class: excused from being EFFECTIVE without
  # the toolchain, never from being wired — unwired it would not run on the host
  # that HAS the hardware either.
  run_quiet "R25 Zephyr/Cortex-M gate" env AXON_BIN="$(built_bin axon)" ./scripts/zephyr_qemu_gate.sh
  run_quiet "R32 acceptance gate" ./scripts/r32_acceptance_gate.sh
  run_quiet "R39 Slice 2 gate" ./scripts/r39_slice2_gate.sh
  run_quiet "R39 Slice 3 gate" ./scripts/r39_slice3_gate.sh
  run_quiet "R39 Slice 4 gate" ./scripts/r39_slice4_gate.sh
  run_quiet "R39 Slice 5 gate" ./scripts/r39_slice5_gate.sh

  # A reported diagnostic location must EXIST in the file the diagnostic names.
  # Written RED and left unwired; it stayed red for as long as `Span` was
  # (start, end) with no file identity. Wiring it now that it is green is the
  # point — an unwired gate is a gate nothing can fail, and this one guards a
  # class (one file's offsets rendered against another file's SourceMap) that
  # returns every time a new path merges programs.
  # Output preserved, not discarded: this gate exits 2 for "examined NO located
  # diagnostics" — a broken probe — and 1 for a real failure. `>/dev/null` makes
  # those identical in the log, and a probe that measured nothing is the failure
  # mode this whole class of check exists to expose.
  if dlg=$(AXON="$(built_bin axon)" ./scripts/diagnostic_location_gate.sh 2>&1); then
    echo "  OK $(printf '%s' "$dlg" | tail -1)"
  else
    dlg_rc=$?
    printf '%s\n' "$dlg" | tail -4 | sed 's/^/     /'
    [ "$dlg_rc" = 2 ] \
      && fail "diagnostic location gate examined NO diagnostics (broken probe, not a clean tree)" \
      || fail "diagnostic location (a reported line must exist in the file named)"
  fi

  # Coverage gap closed (the [[coverage-vacuous-pass-guard]] class): the entire
  # `smt` feature — Phase 5 §4's Z3-backed @[verify] + refinement-return prover
  # (smt.rs, 18 unit tests) — is behind `#[cfg(feature = "smt")]` and so was
  # NEVER built or tested by any gate stage. A regression in the prover stayed
  # green. --strict now clippy-gates and tests it. The feature links the system
  # libz3 dynamically; when libz3 isn't installed we SKIP cleanly (like the wasm
  # harnesses) rather than fail, so the gate still works on a Z3-less box.
  if echo 'int main(){return 0;}' | cc -xc - -lz3 -o /dev/null 2>/dev/null; then
    echo "── gate: clippy + tests (smt feature, Z3) ───────────────────────"
    cargo clippy --locked --no-default-features -p axon-core --features smt --all-targets -- -D warnings \
      || fail "smt-feature clippy"
    cargo test --locked --no-default-features -p axon-core --features smt --lib smt \
      || fail "smt unit tests"
  else
    echo "── gate: smt feature SKIPPED (libz3 not found; install to enable) ─"
  fi
fi

echo ""

# AUDIT T36 (finding GATE-03). The default gate's test stage runs
# --no-default-features, so every codegen-dependent parity wrapper in cli_run.rs
# reports `ok` while asserting nothing ("codegen unavailable — parity skipped"),
# and parity_all.sh runs under --strict only. A non-strict run therefore proves
# NOTHING about invariant I-2 while printing "✅ gate PASSED" — the same vacuous-
# pass shape this repo has now hit three times.
#
# Deliberately NOT silently changed: promoting parity_all.sh into the default
# path costs 21m42s on this box (strict standalone, 55/2/0 of 57, 2026-10-15;
# part of a 43m24s --strict gate). That is a real decision about gate latency,
# not one to make as a side effect of a bug fix. What this does is refuse to
# let the vacuity be silent.
# ($SKIPLOG is truncated at the top of this script so this reflects THIS run.)
# The skip list is printed in BOTH modes. It used to sit inside the non-strict
# branch only, so a --strict run ended "✅ gate PASSED" while the v0.22 pack's
# offline suite, loop_interop, b263 and the axon-vm live tests had skipped with
# no line saying so (red-team D-02). A skip is a non-result: say it, every time.
skip_notice
if [ "$STRICT" != 1 ]; then
  echo "── gate: coverage notice ───────────────────────────────────────────"
  echo "  This run did NOT verify interp↔codegen / AOT-wasm parity (invariant I-2)."
  echo "  The test stage is --no-default-features, so the codegen parity wrappers"
  echo "  cannot assert. To actually check I-2:"
  echo "      ./scripts/gate.sh --strict      # full gate incl. the parity suite"
  echo "      ./scripts/parity_all.sh         # parity suite alone (~22 min)"
  echo "      AXON_HARNESS_STRICT=1 ...       # make any skipped harness FATAL"
fi

echo ""
if [ "$PROFILE" = v022-stage5 ]; then
  stage_begin S21 "v0.22 Stage-5 verification profile"
  echo "── gate: v0.22 Stage-5 verification profile (exact Axon + MiCode pair) ──"
  # Results land where run_managed tells it (bound into the receipt), else target/.
  python3 -B scripts/v022_stage5_verify.py --results "${STAGE_RESULTS:-target/v022-stage5-results.json}" \
    || fail "v0.22 Stage-5 verification profile (a required Stage-5 harness did not PASS)"
  stage_end
fi
stage_table
echo "✅ gate PASSED"
