//! `cortex repair` — the production caller for the repair episode.
//!
//! Until this existed, every capability in `axon-cortex` was reachable only
//! from its own tests: observation, typed actions, authority, execution,
//! verification and the episode loop that drives them. A mechanism with tests
//! and no caller is not built — it ships in the binary and reads as done.
//!
//! What this binary is NOT is a general agent runner. It runs ONE episode
//! against ONE symbol and reports how it ended, because that is the unit Cortex
//! has contracts for. The model contributes a function body and nothing else.
//!
//! ## Exit codes
//!
//! Distinct per outcome, because the remedies differ and a single non-zero
//! would collapse "I need a patch body" into "the checker would not run":
//!
//! | code | outcome | what to do about it |
//! |---|---|---|
//! | 0 | verified done | nothing — a hidden check confirmed the repair |
//! | 2 | usage error | fix the command line; NOTHING was decided or run |
//! | 20 | budget exhausted | raise `--budget` (empty `detail`), or `--max-proposals` / `--deadline-ms` (`detail` `proposals` / `deadline`), or the task is too hard for this loop |
//! | 21 | no progress | the loop is going in circles; the generator is not helping |
//! | 22 | blocked | the environment is wrong — the checker could not run, a capability grant could not be derived, or `fence_conflict`: a test of the unpatched file needs a capability the derived fence denies |
//! | 23 | refused | authority is wrong — widen `--write-prefix`, deliberately |
//! | 24 | needs input | no usable proposal — supply or fix `--generator` |
//! | 25 | no target | no candidate could be established, or the named symbol does not exist |
//! | 26 | check cannot witness | `--check` already passes; it would accept the file unchanged |
//! | 27 | adjudicated, not clean | the check passed and nothing regressed, but the file was already failing others — THE PATCH IS KEPT. A walk that reached such a state and then ended without a verified repair, for any reason (budget, no progress, the early stop, …), reports it: what ended the walk is `stopped_by` |
//! | 28 | out of scope suspected | every candidate the walk asked ended in the early stop; the defect is likely outside what one symbol patch can express |
//! | 29 | unauthorized | `--unattended` only: the repair envelope, a flag, the environment or the enforcement gate refused the run; nothing was written and no workspace code ran |
//!
//! Note what 0 means here: a hidden check the generator never saw accepted the
//! result. It is not "the loop finished", and no other outcome is rounded up
//! to it.

use axon_cortex::action::SymbolRef;
use axon_cortex::cas::Site;
use axon_cortex::runner::{
    CheckRegistry, EditGrant, EpisodeOutcome, FabricDispatch, FabricSubmitExecutor,
    LocalInterpreterExecutor, Runner, LOCAL_AXON_TEST_ID,
};

const USAGE: &str = "\
cortex repair --file PATH --check NAME [--symbol NAME] [options]
cortex locate --file PATH --check NAME [--workspace DIR] [--axon PATH]
              [--check-timeout-ms N] [--json]
cortex grant --file PATH [--symbol NAME] [--workspace DIR] [--axon PATH]
             [--check-registry FILE] [--json]
                         print, as one `cortex-grant/1` JSON line, the grant a
                         repair of PATH would run under (see CAPABILITY FENCE
                         below), running nothing of the workspace.

  --workspace DIR        directory to operate in (default: .)
  --file PATH            workspace-relative file holding the symbol
  --symbol NAME          the function whose body may be replaced. OPTIONAL:
                         without it, Cortex ranks the candidates from the
                         checks that fail and tries the top --candidates of
                         them in order, restoring the file between attempts.
                         A test is never a candidate, and the check named by
                         --check can never be patched.
  --check NAME           the check that adjudicates the claim. It is never
                         shown to the generator: a result graded by something
                         the author could read is not evidence.
  --write-prefix P       path prefix the episode may write (repeatable).
                         NO default: with none given nothing may be written,
                         matching Cortex's convention where \"\" denies.
  --principal NAME       who is acting (default: agent)
  --budget N             maximum steps per candidate (default: 8)
  --check-timeout-ms N   wall-clock limit on every check process (default:
                         60000). A check is spawned as its own process group
                         and the whole group is killed at the limit; its
                         output is capped at 1 MiB per stream. A candidate
                         whose check hits either bound is rejected and undone
                         and the next proposal runs; only a check of the
                         UNPATCHED file hitting a bound blocks the run (22).
                         Checks run with an empty environment.
  --max-proposals N      at most N generator calls across the WHOLE walk (every
                         candidate, both passes; a call whose proposal is then
                         refused counts). Default: unlimited. When it is
                         reached no generator is asked anything again and the
                         run ends `budget_exhausted` (20) with detail
                         `proposals` — or, when the walk had already reached
                         an adjudicated state, exit 27 with that state kept
                         and `stopped_by` naming the limit.
  --deadline-ms N        wall-clock deadline for the run, counted from cortex
                         start (the ranker counts). Default: none. At it no
                         new generator call starts: a cmd: generator is cut at
                         min(its timeout, the time left), an ai: call is not
                         started with less than its HTTP timeout left (30 s,
                         or AXON_CORTEX_AI_TIMEOUT_MS; an in-flight one cannot
                         be cancelled), and the audit is
                         not started. A check already running finishes (within
                         --check-timeout-ms) and a pass it produces is
                         accepted. Otherwise the run ends `budget_exhausted`
                         (20) with detail `deadline` (exit 27 instead, as for
                         --max-proposals, after an adjudicated state). --json
                         reports both under `budget` with what was spent.
  --candidates N         how many ranked candidates to try (default: 3). On
                         the measured corpus the top candidate is the sole
                         most-suspicious one about a third of the time, while
                         the truth reaches rank 3 in roughly nine cases in ten
                         — which is why the run walks rather than stops at one.
                         Each attempt starts from the state this run found, and
                         the hidden check adjudicates every one of them. See
                         crates/axon-cortex/benchmarks/ for the current
                         figures; they are not quoted here because a number
                         embedded in --help outlives the measurement it came
                         from.
  --early-stop on|off    give up sooner on a defect one function body cannot
                         repair (default: on). Two signals, both read from the
                         visible checks and never from --check: (1) no function
                         is reached by every failing visible check, so no
                         one-body edit can make them all pass - the run ends
                         before any model call, and candidates not reached by
                         every failing check are never tried; (2) a candidate
                         stops being asked after --inert-limit consecutive
                         compiled proposals that left the failing visible
                         checks exactly as they were. Either ends the run as
                         `out_of_scope_suspected` (exit 28), a suspicion, with
                         the file left as found. `off` is the earlier walk.
  --inert-limit N        the N of signal (2) (default: 2; 0 disables only that
                         signal). An error with --early-stop off.
  --ranker SPEC          spectrum | openrouter:MODEL | decision:MODEL. Reorders
                         the --candidates names above before the walk; it can
                         never add or drop one. Default: env CORTEX_RANKER,
                         else openrouter:anthropic/claude-haiku-5.5, which
                         needs OPENROUTER_API_KEY and a `--features ai` build.
                         Any failure (no key, HTTP error, 20 s timeout, an
                         answer that is not a permutation) keeps the spectrum
                         order and prints `ranker SPEC unavailable: REASON`.
                         The model sees the file without the --check function,
                         the visible failing checks and the candidates — never
                         the check that adjudicates. Ignored with --symbol.
                         After ranking, one `escalation:` line (and
                         `escalation` in --json) gives cheap-vs-strong advice
                         for the generator, derived from the ranking with no
                         extra call: `cheap` whenever a ranker answered,
                         `unavailable` when none did. Advice only.
  --audit SPEC           off | openrouter:MODEL | decision:MODEL. After a
                         VERIFIED fix, asks one model whether the patch games
                         the tests (special-cases their inputs, hardcodes
                         their outputs, weakens a check) and prints `audit
                         SPEC: clean|suspect (...)` or `audit SPEC
                         unavailable: REASON`. Review only: it never changes
                         the verdict, the exit code or the file. Default: env
                         CORTEX_AUDIT, else
                         openrouter:anthropic/claude-haiku-5.5. The model sees
                         the file as found without the --check function, the
                         visible failing checks and the diff.
  --generator SPEC       none (default) | ai:MODEL | cmd:PATH | literal:BODY
                         cmd: runs YOUR program — the prompt on its stdin, the
                         proposed body on its stdout. No credentials enter this
                         process and no provider is baked in. A model still
                         chooses nothing: you name the command here, before any
                         model is involved, and what it returns is validated,
                         authorized and adjudicated like any other proposal.
                         literal: applies a body you already know through the
                         same grant check and the same hidden check a model's
                         would face. Knowing the answer is a reason to skip the
                         model, not the adjudication.
                         ai: requests send max_tokens 1024 and wait 30 s; set
                         AXON_CORTEX_AI_MAX_TOKENS, AXON_CORTEX_AI_TIMEOUT_MS
                         and (openai only) AXON_CORTEX_AI_REASONING_EFFORT to
                         change that (an invalid value exits 2). A reply cut at
                         the cap is reported as `generator reply truncated at
                         max_tokens N (...)`, never as an empty proposal.
                         AXON_CORTEX_AI_SALVAGE=1 gives such a reply ONE
                         follow-up request asking for the body alone, in the
                         same proposal; a body it returns is proposed as
                         `ai:MODEL+salvage` (unset or 0: no follow-up).
  --axon PATH            the axon binary to check with (default: axon). It is
                         resolved and its sha256 PINNED at startup; a check is
                         refused, before anything is spawned, if those bytes
                         change during the run.
  --fabric-journal FILE  route EVERY check through the Fabric submit path: each
                         dispatch becomes an acf-compute-request/1 handed to the
                         `axon-fabric` binary named (by path AND sha256) in
                         --check-registry, which rechecks the authority epoch,
                         journals intent/launch/terminal to FILE and returns an
                         acf-execution-receipt/1. Requires --check-registry,
                         --fabric-store, --fabric-tenant, --fabric-family,
                         --fabric-epoch, --fabric-grant-registry,
                         --fabric-principal, --fabric-grant-ref and
                         --fabric-policy-digest (none is defaulted). Receipts
                         appear under `receipts` in --json. A refused or
                         verdict-less dispatch is exit 22.
  --fabric-store DIR     the axon-loop store holding the authority epoch
  --fabric-tenant T / --fabric-family F   the scope within it
  --fabric-epoch N       the epoch this run was authorized under
  --fabric-grant-registry FILE  the operator's axon-fabric-grant-registry/1
  --fabric-principal P / --fabric-grant-ref G   who the checks run as, and
                         the registry grant (bound to P) they run under
  --fabric-policy-digest acf1:HEX   the governing policy (all-zero refused)
  --check-registry FILE  a `cortex-check-registry/1` JSON file naming the
                         checker by path AND sha256 (entry id
                         `axon-test-local`). Verified on load; a mismatch or a
                         missing entry exits 22 with nothing run. When given,
                         the registered binary replaces --axon.
  --label-log PATH       append ONE `cortex-label/1` JSON line per run that
                         reached the walk: the file's sha256 as found, the
                         check, the spectrum ranking with scores, the ranker's
                         order, every attempt, the outcome and exit code, and
                         `truth` = the repaired symbol (null unless
                         verified_done). Default: env CORTEX_LABEL_LOG, else
                         off. Written after the final verdict (it records the
                         exit the run exits with): a write failure is one
                         stderr line and never changes the exit code.
  --label-source         also record the file's text as found in that line.
                         Off by default: source can be sensitive.
  --json                 machine-readable outcome on stdout (`cortex-repair/1`):
                         also `budget` (limits and what was spent), `accepted`
                         ({path, sha256} of the bytes the hidden check graded,
                         on exits 0/27; null otherwise), `stopped_by` (what
                         ended a walk that reports an earlier adjudication,
                         as {outcome, exit_code, detail}; else null), `grant`
                         (below) and, with ai:, `model_usage` (every model
                         request: tokens, finish reason, latency, CERE device
                         and queue time; null = not reported, never 0).
                         A rejected attempt reaches the generator's next prompt
                         as typed JSON (diagnostics, failing tests, refusal).

CAPABILITY FENCE. A repair may not acquire a capability the original code did
not hold. Before the walk, `axon caps` (the classifier `@[contained]` uses) is
run by the pinned axon on the UNPATCHED file:
  - a candidate body must stay inside the function it replaces: one that,
    spliced in, closes it early (appending items of its own) or opens a
    brace, string or comment it does not close is refused before anything of
    it is written or run (`outside_symbol`, an `action_denied` event with
    reason `body_outside_symbol`, the generator told why).
  - each target's static grant = what that function transitively reaches. A
    candidate body reaching anything else (`fs:write`, `net`, `exec`, ...,
    `effect:NAME` for a non-free effect, `unknown`) is refused BEFORE it runs:
    a rejected attempt (`capability_denied`, an `action_denied` event with
    reason `capability:KINDS`, the kinds fed back to the generator). Both
    count against --max-proposals.
  - the runtime fence, from the whole file: every check runs with
    AXON_ALLOWED_EFFECTS = Chan,IO,Pure,Random,Time plus the file's own
    effects, and AXON_ALLOWED_FS_READ / AXON_ALLOWED_FS_WRITE /
    AXON_ALLOWED_NET set EMPTY (deny all) for each kind the file does not use.
    If a test of the unpatched file fails under it, the run stops with
    `fence_conflict: test `T` needs `KIND`...` (exit 22).
  If `axon caps` cannot classify everything (basis `unknown`) no fence is
  applied for it, said in one stderr line. --json reports `grant`
  {capabilities, effects, basis, applied, fence_env, fence_sha256, targets};
  the Fabric executor does not take the fence (`applied: false`).

UNATTENDED. `cortex repair --unattended` (a run authorized by a signed repair
envelope instead of a person) is NOT enabled: a default build refuses it with
exit 29, and a build with feature `unattended` refuses it on any host without
its own `/etc/axon/unattended-repair` opt-in. Its accepted limits: (1) the AI
endpoint and key still come from the environment (`AXON_AI_PROVIDER`,
`AXON_AI_BASE_URL`, the API keys): a run checks only that the provider and
endpoint host are the envelope's and that the endpoint is `https` or plain
`http` to a loopback IP literal (a local server such as CERE on 127.0.0.1);
(2) Linux only (it needs `renameat2(RENAME_EXCHANGE)` and `/proc/self/{uid,gid}_map`);
(3) one spent store per host: the run lock is per store and file, so
envelopes for one file minted into two stores can run at once; (4) a check
child that survives its process-group kill (`setsid`) can race a write's path
lookup, which is unreachable while envelopes may not grant `exec`.
";

fn usage(msg: &str) -> ! {
    // Exit 2 with NO outcome. A malformed command line means no episode ran,
    // and printing an outcome here would report a typo as a repair verdict.
    eprintln!("{msg}\n\n{USAGE}");
    exit_run(2, "usage")
}

/// FU-6 (O-S1-04): `--workspace`, and an `--axon` given as a relative path,
/// resolved ONCE, against the directory `cortex` was started in. The checks
/// run with the workspace as their current directory AND name files under
/// it, so a relative workspace was joined twice and every check failed. A
/// relative `--axon` that exists was already resolved by the check registry
/// (`resolve_executable`); resolving it here makes a missing one a usage
/// error like a missing workspace, not exit 22. A bare name (the default
/// `axon`) is a PATH lookup and stays one.
fn resolve_paths(
    workspace: std::path::PathBuf,
    axon_bin: std::path::PathBuf,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let canon = |flag: &str, p: &std::path::Path| {
        std::fs::canonicalize(p).unwrap_or_else(|e| usage(&format!("{flag} {}: {e}", p.display())))
    };
    let workspace = canon("--workspace", &workspace);
    let axon_bin = if axon_bin.is_relative() && axon_bin.components().count() > 1 {
        canon("--axon", &axon_bin)
    } else {
        axon_bin
    };
    (workspace, axon_bin)
}

/// Exit 25: no target could be established.
///
/// Its own code, separate from the usage error above and from every episode
/// outcome below. The command line was fine and no episode ran, so reporting
/// it as either would send an operator to fix the wrong thing.
fn no_target(reason: &str) -> ! {
    eprintln!("could not localize a repair target: {reason}");
    exit_run(25, "no_target")
}

/// NH-R1 §5.3: an unattended run refused - exit 29 `unauthorized`, with the
/// reason. Nothing was written and no workspace code ran.
fn unauthorized(reason: &str) -> ! {
    eprintln!("unauthorized: {reason}");
    exit_run(29, "unauthorized")
}

/// Exit `code`. An unattended run that wrote its R6 started record writes
/// its terminal record first (over the E5 journal so far); every other run
/// just exits.
fn exit_run(exit_code: i32, outcome: &str) -> ! {
    #[cfg(feature = "unattended")]
    axon_cortex::auth::record_terminal(
        axon_cortex::auth::Ending {
            exit_code,
            outcome: outcome.to_string(),
            stopped_by: None,
            accepted: None,
            episode_digest: None,
        },
        &axon_cortex::cas::journal(),
    );
    #[cfg(not(feature = "unattended"))]
    let _ = outcome;
    std::process::exit(exit_code)
}

/// Build the Runner with its check executor REGISTERED before any check runs
/// (B264). The checker is resolved from a trusted registry — the operator's
/// `--check-registry` file, whose digests are stated up front, or else the
/// operator's `--axon`, resolved once and pinned by sha256 now. Nothing a
/// check request carries can choose the program.
///
/// A registration failure exits 22 (environment) with nothing spawned: the
/// same code an unrunnable checker has always had, because it is the same
/// fact — no verdict can be produced.
/// `--fabric-*` flags. All operator input.
#[derive(Default)]
struct FabricArgs {
    journal: Option<std::path::PathBuf>,
    store: Option<std::path::PathBuf>,
    tenant: Option<String>,
    family: Option<String>,
    epoch: Option<u64>,
    grant_registry: Option<std::path::PathBuf>,
    principal: Option<String>,
    grant_ref: Option<String>,
    policy_digest: Option<String>,
}

impl FabricArgs {
    /// Consume one `--fabric-*` flag; false if `flag` is not one.
    fn take(&mut self, flag: &str, val: &mut dyn FnMut(&str) -> String) -> bool {
        match flag {
            "--fabric-journal" => self.journal = Some(val(flag).into()),
            "--fabric-store" => self.store = Some(val(flag).into()),
            "--fabric-tenant" => self.tenant = Some(val(flag)),
            "--fabric-family" => self.family = Some(val(flag)),
            "--fabric-grant-registry" => self.grant_registry = Some(val(flag).into()),
            "--fabric-principal" => self.principal = Some(val(flag)),
            "--fabric-grant-ref" => self.grant_ref = Some(val(flag)),
            "--fabric-policy-digest" => self.policy_digest = Some(val(flag)),
            "--fabric-epoch" => {
                let raw = val(flag);
                self.epoch = Some(raw.parse().unwrap_or_else(|_| {
                    usage(&format!("--fabric-epoch must be a number, got `{raw}`"))
                }))
            }
            _ => return false,
        }
        true
    }
}

/// The Fabric dispatch, if one was asked for. `Arc` so the CLI can read the
/// receipts back after the Runner has used the executor.
fn fabric_executor(
    f: &FabricArgs,
    check_registry: Option<&std::path::Path>,
) -> Option<std::sync::Arc<FabricSubmitExecutor>> {
    let journal = f.journal.clone()?;
    let need = |v: Option<String>, name: &str| {
        v.unwrap_or_else(|| usage(&format!("--fabric-journal requires {name}")))
    };
    let cfg = FabricDispatch {
        registry_file: check_registry
            .unwrap_or_else(|| usage("--fabric-journal requires --check-registry"))
            .to_path_buf(),
        journal,
        store: f
            .store
            .clone()
            .unwrap_or_else(|| usage("--fabric-journal requires --fabric-store")),
        tenant: need(f.tenant.clone(), "--fabric-tenant"),
        family: need(f.family.clone(), "--fabric-family"),
        expected_epoch: f
            .epoch
            .unwrap_or_else(|| usage("--fabric-journal requires --fabric-epoch")),
        // Authority is OPERATOR input, never defaulted: this used to hard-code
        // principal `cortex:repair` and an all-zero policy digest (D-016).
        grant_registry: f
            .grant_registry
            .clone()
            .unwrap_or_else(|| usage("--fabric-journal requires --fabric-grant-registry")),
        principal_ref: need(f.principal.clone(), "--fabric-principal"),
        grant_ref: need(f.grant_ref.clone(), "--fabric-grant-ref"),
        policy_digest: need(f.policy_digest.clone(), "--fabric-policy-digest"),
        task_id: "cortex-repair".into(),
    };
    match FabricSubmitExecutor::new(cfg) {
        Ok(x) => Some(std::sync::Arc::new(x)),
        Err(e) => {
            eprintln!("the checks could not be run: {e}");
            exit_run(22, "blocked");
        }
    }
}

/// Adapter so the Runner can own a handle while the CLI keeps another.
struct SharedFabric(std::sync::Arc<FabricSubmitExecutor>);

impl axon_cortex::runner::CheckExecutor for SharedFabric {
    fn id(&self) -> String {
        self.0.id()
    }
    fn run_checks(
        &self,
        req: &axon_cortex::runner::CheckRequest<'_>,
    ) -> std::io::Result<axon_cortex::runner::CheckReport> {
        self.0.run_checks(req)
    }
}

/// Default `--check-timeout-ms`: the wall-clock limit on every check process.
const DEFAULT_CHECK_TIMEOUT_MS: u64 = 60_000;
/// The capture bound on each output stream of a local check process.
const CHECK_MAX_OUTPUT: usize = 1 << 20;

/// The pinned `axon` executable and its local executor, as the registry (or
/// `--axon`, pinned now) names them. Exit 22 if neither can be resolved.
/// `expected`: the file and sha256 the unattended phase A hashed; the
/// registry pins exactly that file and refuses other bytes (security F7).
fn resolve_checker(
    axon_bin: &std::path::Path,
    check_registry: Option<&std::path::Path>,
    expected: Option<(&std::path::Path, &str)>,
) -> (std::path::PathBuf, LocalInterpreterExecutor) {
    let reg = match check_registry {
        Some(file) => CheckRegistry::load(file),
        None => {
            let mut r = CheckRegistry::new();
            match expected {
                Some((exe, sha)) => r.register_expected(LOCAL_AXON_TEST_ID, exe, sha),
                None => r.register_pinned(LOCAL_AXON_TEST_ID, axon_bin),
            }
            .map(|()| r)
            .map_err(|e| e.to_string())
        }
    };
    let exec = reg.and_then(|r| {
        let exe = r
            .get(LOCAL_AXON_TEST_ID)
            .map_err(|e| e.to_string())?
            .path
            .clone();
        LocalInterpreterExecutor::from_registry(&r)
            .map(|x| (exe, x))
            .map_err(|e| e.to_string())
    });
    match exec {
        Ok(v) => v,
        Err(e) => {
            eprintln!("the checks could not be run: {e}");
            exit_run(22, "blocked");
        }
    }
}

fn registered_runner(
    (exe, local): (std::path::PathBuf, LocalInterpreterExecutor),
    workspace: &std::path::Path,
    fabric: Option<&std::sync::Arc<FabricSubmitExecutor>>,
    check_timeout: std::time::Duration,
    fence_env: &std::collections::BTreeMap<String, String>,
) -> Runner {
    // R2: every process that runs workspace code is bounded. A candidate body
    // that never returns used to hold the loop forever: the local executor
    // ran with no wall clock and no capture bound. The check process also
    // starts from an EMPTY environment, so nothing of the operator's shell
    // (AXON_STRICT, a stray AXON_PATH) steers a verdict.
    // R1c: and carries the runtime fence — every value as derived, an EMPTY
    // one included (empty = deny all of that kind; unset = unrestricted).
    let mut runner = match fabric {
        Some(f) => Runner::with_check_executor(
            exe,
            workspace,
            Box::new(SharedFabric(std::sync::Arc::clone(f))),
        ),
        None => {
            let x = fence_env.iter().fold(
                local
                    .with_timeout(check_timeout)
                    .with_max_output(CHECK_MAX_OUTPUT)
                    .with_clean_env(),
                |x, (k, v)| x.with_env(k, v),
            );
            if let Err(why) = env_is_the_fence(&x, fence_env) {
                eprintln!("{why}");
                exit_run(22, "blocked");
            }
            Runner::with_check_executor(exe, workspace, Box::new(x))
        }
    };
    runner.set_checker_timeout(check_timeout);
    runner
}

/// NH-R1 E6: the local check process's environment is EXACTLY the fence
/// env (the completion key goes to stdin). No `HOME`, no `XDG_*`, nothing
/// inherited, so no cache writer in the interpreter finds a root to write
/// under outside the signed scopes.
fn env_is_the_fence(
    x: &LocalInterpreterExecutor,
    fence_env: &std::collections::BTreeMap<String, String>,
) -> Result<(), String> {
    match x.child_env() {
        Some(env) if env == *fence_env => Ok(()),
        Some(env) => Err(format!(
            "E6: the check process would get {:?}, not exactly the fence env {:?}",
            env.keys().collect::<Vec<_>>(),
            fence_env.keys().collect::<Vec<_>>()
        )),
        None => Err("E6: the check process would inherit this environment".into()),
    }
}

/// A grant `axon caps` cannot answer for stops the run (exit 22): no
/// candidate runs without a grant derived for it.
fn grant_underivable(what: &str, e: axon_cortex::fence::CapsError) -> ! {
    eprintln!("the capability grant for {what} could not be derived: {e}");
    exit_run(22, "blocked");
}

/// R1a: the runtime fence of `file`, from `axon caps` on the whole PRISTINE
/// file, run by the pinned `axon`.
fn derive_fence(
    axon: &std::path::Path,
    workspace: &std::path::Path,
    file: &str,
    wall: std::time::Duration,
) -> axon_cortex::fence::Fence {
    use axon_cortex::fence::{caps_of_file, Basis, Fence};
    let caps = caps_of_file(axon, &workspace.join(file), None, wall)
        .unwrap_or_else(|e| grant_underivable(file, e));
    let fence = Fence::from_pristine(&caps);
    if fence.basis == Basis::Unknown {
        eprintln!(
            "grant: `axon caps` cannot classify everything {file} reaches (basis unknown); \
             no runtime fence is applied"
        );
    }
    fence
}

/// R1a: the static grant of each repair target — what it transitively
/// reaches in the PRISTINE file.
fn derive_static_grants(
    axon: &std::path::Path,
    workspace: &std::path::Path,
    file: &str,
    targets: &[String],
    wall: std::time::Duration,
) -> Vec<axon_cortex::fence::StaticGrant> {
    use axon_cortex::fence::{caps_of_file, Basis, Caps, CapsError, StaticGrant};
    let path = workspace.join(file);
    targets
        .iter()
        .map(|t| {
            // The whole file was classified, so a target `axon caps` refuses
            // is one the file does not define: it reaches nothing, and its
            // episode stops at `no_such_symbol` before any proposal.
            let caps = match caps_of_file(axon, &path, Some(t), wall) {
                Err(CapsError::DidNotCompile(_)) => Caps {
                    capabilities: Vec::new(),
                    effects: Vec::new(),
                    unknown: false,
                },
                other => {
                    other.unwrap_or_else(|e| grant_underivable(&format!("`{t}` in {file}"), e))
                }
            };
            let g = StaticGrant::from_caps(t, &caps);
            if g.basis == Basis::Unknown {
                eprintln!(
                    "grant: `axon caps` cannot classify everything `{t}` reaches (basis \
                     unknown); its candidates are not admission-checked"
                );
            }
            g
        })
        .collect()
}

fn main() {
    // KG3: a termination signal to cortex first SIGKILLs every running
    // generator's process group, then kills cortex by that same signal (so its
    // caller still sees e.g. "killed by SIGTERM"). Before this, a generator ran
    // on after cortex died. Installed before anything can spawn a job.
    axon_jobctl::forward_termination_signals(axon_jobctl::OnSignal::Die);
    // R3: `--deadline-ms` counts from here, so the ranker counts too.
    let started = std::time::Instant::now();
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("repair") => {}
        // `locate` answers "what is broken?" without repairing anything. It
        // exists because the RANKING is the part whose quality has to be
        // measurable: a verdict that collapses the list to one name cannot be
        // scored for whether the right answer was second.
        Some("locate") => return locate_only(args),
        // `grant` shows the authority a repair would confine candidates to
        // (R1e), running nothing of the workspace.
        Some("grant") => return grant_only(args),
        Some("--help" | "-h") | None => {
            println!("{USAGE}");
            return;
        }
        Some(other) => usage(&format!("unknown command `{other}`")),
    }

    let mut workspace = std::path::PathBuf::from(".");
    let mut file = String::new();
    let mut symbol = String::new();
    let mut check = String::new();
    let mut principal = "agent".to_string();
    let mut budget: usize = 8;
    let mut generator_spec = "none".to_string();
    let mut axon_bin = std::path::PathBuf::from("axon");
    let mut check_registry: Option<std::path::PathBuf> = None;
    let mut fabric_args = FabricArgs::default();
    let mut write_prefixes: Vec<String> = Vec::new();
    let mut json = false;
    let mut candidates: usize = 3;
    let mut early_stop_off = false;
    let mut inert_flag: Option<usize> = None;
    let mut ranker_flag: Option<String> = None;
    let mut audit_flag: Option<String> = None;
    let mut label_log_flag: Option<String> = None;
    let mut label_source = false;
    let mut check_timeout_ms: u64 = DEFAULT_CHECK_TIMEOUT_MS;
    let mut max_proposals: Option<usize> = None;
    let mut deadline_ms: Option<u64> = None;
    // NH-R1: `--unattended` and its three inputs; and which limits the
    // command line set explicitly (an absent one takes the envelope's).
    let mut envelope_path: Option<std::path::PathBuf> = None;
    let mut verify_key: Option<std::path::PathBuf> = None;
    let mut spent_store: Option<std::path::PathBuf> = None;
    // R6 §4: the run ledger and its seal key (unattended only).
    let mut run_ledger: Option<std::path::PathBuf> = None;
    let mut run_record_key: Option<std::path::PathBuf> = None;
    let mut cli_check_timeout: Option<u64> = None;
    let mut cli_candidates: Option<usize> = None;
    let mut cli_budget: Option<usize> = None;
    let argv: Vec<String> = args.collect();
    let unattended = argv.iter().any(|a| a == "--unattended");
    // NH-R1 A3: a build without feature `unattended` refuses `--unattended`
    // (exit 29) before any argument is parsed, so a usage error (exit 2)
    // never answers it (implementation audit).
    #[cfg(not(feature = "unattended"))]
    if unattended {
        unauthorized("this cortex was built without unattended support (feature `unattended`)");
    }
    // Security re-review N3 ruling: an attended run on a filesystem (or a
    // platform) without `renameat2` flags takes the human-approved §10 Q4
    // rename (`cas` module doc); an unattended run's writes refuse (exit
    // 22), naming the flag.
    if !unattended {
        axon_cortex::cas::allow_rename_fallback();
    }
    let seen_flags: Vec<String> = argv
        .iter()
        .filter(|a| a.starts_with("--"))
        .cloned()
        .collect();
    if unattended {
        // §5.2: every flag is checked before any is parsed, so an
        // unknown one is refused (29), not a usage error (2).
        for f in &seen_flags {
            if let Err(why) = axon_cortex::unattended::check_flag(f) {
                unauthorized(&why);
            }
        }
    }
    let mut args = argv.into_iter();

    while let Some(a) = args.next() {
        let mut val = |flag: &str| -> String {
            args.next()
                .unwrap_or_else(|| usage(&format!("{flag} needs a value")))
        };
        match a.as_str() {
            "--workspace" => workspace = std::path::PathBuf::from(val("--workspace")),
            "--file" => file = val("--file"),
            "--symbol" => symbol = val("--symbol"),
            "--check" => check = val("--check"),
            "--principal" => principal = val("--principal"),
            "--generator" => generator_spec = val("--generator"),
            "--ranker" => ranker_flag = Some(val("--ranker")),
            "--audit" => audit_flag = Some(val("--audit")),
            "--label-log" => label_log_flag = Some(val("--label-log")),
            "--early-stop" => match val("--early-stop").as_str() {
                "on" => early_stop_off = false,
                "off" => early_stop_off = true,
                other => usage(&format!(
                    "--early-stop must be `on` or `off`, got `{other}`"
                )),
            },
            "--inert-limit" => {
                let raw = val("--inert-limit");
                inert_flag = Some(raw.parse().unwrap_or_else(|_| {
                    usage(&format!("--inert-limit must be a number, got `{raw}`"))
                }));
            }
            "--label-source" => label_source = true,
            "--axon" => axon_bin = std::path::PathBuf::from(val("--axon")),
            "--check-registry" => {
                check_registry = Some(std::path::PathBuf::from(val("--check-registry")))
            }
            f if f.starts_with("--fabric-") => {
                if !fabric_args.take(f, &mut val) {
                    usage(&format!("unknown argument `{f}`"))
                }
            }
            "--write-prefix" => write_prefixes.push(val("--write-prefix")),
            "--unattended" => {}
            "--envelope" => envelope_path = Some(val("--envelope").into()),
            "--verify-key" => verify_key = Some(val("--verify-key").into()),
            "--spent-store" => spent_store = Some(val("--spent-store").into()),
            "--run-ledger" => run_ledger = Some(val("--run-ledger").into()),
            "--run-record-key" => run_record_key = Some(val("--run-record-key").into()),
            "--candidates" => {
                let raw = val("--candidates");
                candidates = raw.parse().unwrap_or_else(|_| {
                    usage(&format!("--candidates must be a number, got `{raw}`"))
                });
                if candidates == 0 {
                    usage("--candidates must be at least 1");
                }
                cli_candidates = Some(candidates);
            }
            "--budget" => {
                let raw = val("--budget");
                budget = raw
                    .parse()
                    .unwrap_or_else(|_| usage(&format!("--budget must be a number, got `{raw}`")));
                if budget == 0 {
                    usage("--budget must be at least 1");
                }
                cli_budget = Some(budget);
            }
            "--json" => json = true,
            "--check-timeout-ms" => {
                let raw = val("--check-timeout-ms");
                check_timeout_ms = raw.parse().unwrap_or_else(|_| {
                    usage(&format!("--check-timeout-ms must be a number, got `{raw}`"))
                });
                if check_timeout_ms == 0 {
                    usage("--check-timeout-ms must be at least 1");
                }
                cli_check_timeout = Some(check_timeout_ms);
            }
            "--max-proposals" => {
                let raw = val("--max-proposals");
                let n: usize = raw.parse().unwrap_or_else(|_| {
                    usage(&format!("--max-proposals must be a number, got `{raw}`"))
                });
                if n == 0 {
                    usage("--max-proposals must be at least 1");
                }
                max_proposals = Some(n);
            }
            "--deadline-ms" => {
                let raw = val("--deadline-ms");
                let ms: u64 = raw.parse().unwrap_or_else(|_| {
                    usage(&format!("--deadline-ms must be a number, got `{raw}`"))
                });
                if ms == 0 {
                    usage("--deadline-ms must be at least 1");
                }
                deadline_ms = Some(ms);
            }
            other => usage(&format!("unknown argument `{other}`")),
        }
    }
    // --symbol is absent from this list on purpose: it is optional, and an
    // absent one is localized below rather than rejected.
    for (name, v) in [("--file", &file), ("--check", &check)] {
        if v.is_empty() {
            usage(&format!("{name} is required"));
        }
    }
    let (workspace, axon_bin) = resolve_paths(workspace, axon_bin);
    if !unattended
        && (envelope_path.is_some()
            || verify_key.is_some()
            || spent_store.is_some()
            || run_ledger.is_some()
            || run_record_key.is_some())
    {
        usage(
            "--envelope, --verify-key, --spent-store, --run-ledger and --run-record-key \
             are only accepted with --unattended",
        );
    }
    #[cfg(not(feature = "unattended"))]
    let _ = (
        &cli_check_timeout,
        &cli_candidates,
        &cli_budget,
        &seen_flags,
    );
    // NH-R1 §5.3 phase A: before the generator is built and before any
    // child is spawned. The envelope's limits replace every absent one.
    #[cfg(feature = "unattended")]
    let phase_a = if unattended {
        let cli = axon_cortex::auth::Cli {
            flags: seen_flags.clone(),
            envelope: envelope_path.clone(),
            verify_key: verify_key.clone(),
            spent_store: spent_store.clone(),
            run_ledger: run_ledger.clone(),
            run_record_key: run_record_key.clone(),
            workspace: workspace.clone(),
            file: file.clone(),
            symbol: symbol.clone(),
            check: check.clone(),
            generator: generator_spec.clone(),
            axon: axon_bin.clone(),
            requested: axon_os::repair_envelope::Requested {
                max_proposals: max_proposals.map(|n| n as u64),
                deadline_ms,
                check_timeout_ms: cli_check_timeout,
                candidates: cli_candidates.map(|n| n as u64),
                max_steps: cli_budget.map(|n| n as u64),
                write_prefixes: write_prefixes.clone(),
            },
        };
        let grace = axon_cortex::watchdog::HARD_GRACE.as_millis() as u64;
        let a = axon_cortex::auth::phase_a(&cli, &axon_bin, grace)
            .unwrap_or_else(|why| unauthorized(&why));
        let e = &a.effective;
        principal = a.verified.envelope.principal();
        budget = e.max_steps as usize;
        check_timeout_ms = e.check_timeout_ms;
        candidates = e.candidates as usize;
        max_proposals = Some(e.max_proposals as usize);
        deadline_ms = Some(e.deadline_ms);
        write_prefixes = e.write_prefixes.clone();
        audit_flag = Some("off".into());
        Some(a)
    } else {
        None
    };
    let early_stop = if early_stop_off {
        if inert_flag.is_some() {
            usage("--inert-limit has no effect with --early-stop off");
        }
        axon_cortex::earlystop::EarlyStop::off()
    } else {
        axon_cortex::earlystop::EarlyStop {
            inert_limit: inert_flag.unwrap_or(axon_cortex::earlystop::DEFAULT_INERT_LIMIT),
            ..Default::default()
        }
    };

    // Resolved here and not inside the loop: an unknown generator spec is a
    // command-line error, and discovering it three steps in would report a typo
    // as NeedsInput — a verdict about the task rather than about the request.
    #[allow(unused_variables)]
    let generator: Option<Box<dyn axon_cortex::generate::PatchGenerator>> =
        match generator_spec.as_str() {
            "none" => None,
            // `literal:BODY` applies a body the operator already knows,
            // through the full pipeline rather than around it.
            // `cmd:PATH` — the operator's own program. Prompt on stdin, body
            // on stdout. A model still chooses nothing: the command is named
            // here, on the command line, before any model is involved.
            spec if spec.starts_with("cmd:") => Some(Box::new(
                axon_cortex::generate::CommandGenerator::new(&spec["cmd:".len()..]),
            )),
            spec if spec.starts_with("literal:") => Some(Box::new(
                axon_cortex::generate::LiteralGenerator::new(&spec["literal:".len()..]),
            )),
            spec => match spec.strip_prefix("ai:") {
                #[cfg(feature = "ai")]
                Some(model) if !model.is_empty() => Some(Box::new(
                    axon_cortex::ai::AiPatchGenerator::from_env(model)
                        .unwrap_or_else(|why| usage(&why)),
                )),
                #[cfg(not(feature = "ai"))]
                Some(_) => usage(
                    "this build has no model-backed generator: rebuild with \
                     `--features ai`. Refusing to run with `none` instead, \
                     which would report a build without a generator as a task \
                     that needed no repair.",
                ),
                _ => usage(&format!(
                    "unknown --generator `{spec}` (expected `none` or `ai:MODEL`)"
                )),
            },
        };
    // Also before anything runs: a mistyped ranker is a command-line error,
    // not a fallback to spectrum that a reader would take for a choice.
    // NH-R1 security F2: an unattended run never reads the selector
    // variables (phase A refused them set; this keeps them unread).
    let selector_env = |k: &str| {
        if unattended {
            None
        } else {
            std::env::var(k).ok()
        }
    };
    let ranker_spec = axon_cortex::rank::select(
        ranker_flag.as_deref(),
        selector_env(axon_cortex::rank::RANKER_ENV).as_deref(),
    )
    .unwrap_or_else(|e| usage(&e));
    let mut ranker_report: Option<axon_cortex::rank::RankReport> = None;
    let mut escalation: Option<axon_cortex::rank::Escalation> = None;
    let audit_spec = axon_cortex::audit::select(
        audit_flag.as_deref(),
        selector_env(axon_cortex::audit::AUDIT_ENV).as_deref(),
    )
    .unwrap_or_else(|e| usage(&e));
    let label_log = axon_cortex::label::select(
        label_log_flag.as_deref(),
        selector_env(axon_cortex::label::LABEL_ENV).as_deref(),
    )
    .unwrap_or_else(|e| usage(&e));
    if label_source && label_log.is_none() {
        usage("--label-source needs a label log: pass --label-log PATH or set CORTEX_LABEL_LOG");
    }
    // What localization found, kept only for the label row.
    let mut localization: Option<axon_cortex::label::Localization> = None;

    let fabric = fabric_executor(&fabric_args, check_registry.as_deref());
    let check_timeout = std::time::Duration::from_millis(check_timeout_ms);
    // Security F7: an unattended run registers the file phase A hashed, with
    // that sha256, so the bytes the check digest bound are the bytes run.
    #[cfg(feature = "unattended")]
    let expected = phase_a
        .as_ref()
        .map(|a| (a.checker_exe.as_path(), a.checker_exe_sha256.as_str()));
    #[cfg(not(feature = "unattended"))]
    let expected = None;
    let checker = resolve_checker(&axon_bin, check_registry.as_deref(), expected);
    let checker_exe = checker.0.clone();
    // E3 (security review F8): until the watchdog is armed (right after
    // phase B), an unattended run's static children are each bounded by
    // min(check_timeout, the time left before the deadline); attended runs
    // keep check_timeout.
    #[cfg(feature = "unattended")]
    let pre_arm_wall = || match &phase_a {
        Some(_) => check_timeout.min(
            (started + std::time::Duration::from_millis(deadline_ms.unwrap_or_default()))
                .saturating_duration_since(std::time::Instant::now()),
        ),
        None => check_timeout,
    };
    #[cfg(not(feature = "unattended"))]
    let pre_arm_wall = || check_timeout;
    // R1a: the runtime fence, from the PRISTINE file, before anything of the
    // workspace runs. The Fabric executor does not take it: recorded as not
    // applied rather than claimed.
    let fence = derive_fence(&checker.0, &workspace, &file, pre_arm_wall());
    let fence = if fabric.is_some() {
        fence.not_applied()
    } else {
        fence
    };
    // NH-R1 §5.3 phase B: after the pinned interpreter's static `axon caps`,
    // before any child that runs workspace code. Consume is its last step.
    #[cfg(feature = "unattended")]
    let (fence, authorization) = match &phase_a {
        None => (fence, None),
        Some(a) => {
            let caps = axon_cortex::fence::caps_of_file(
                &checker.0,
                &workspace.join(&file),
                None,
                pre_arm_wall(),
            )
            .unwrap_or_else(|why| unauthorized(&format!("`axon caps` on {file}: {why}")));
            let b = axon_cortex::auth::phase_b(a, &checker.0, &fence, &caps, &pre_arm_wall)
                .unwrap_or_else(|why| unauthorized(&why));
            // R6 §3: the started record, after consume and before any
            // untrusted code runs; a failed append refuses the run.
            axon_cortex::auth::record_started(a, &b).unwrap_or_else(|why| unauthorized(&why));
            let auth = axon_cortex::auth::authorization_json(a, &b);
            (b.fence, Some(auth))
        }
    };
    #[cfg(not(feature = "unattended"))]
    let authorization: Option<serde_json::Value> = None;
    // E3: an unattended run is stopped at its deadline, the found bytes
    // restored. Armed right after phase B (security review F8): the
    // fence-conflict and witness runs below already execute workspace code,
    // and every child from here on is killed when the deadline passes.
    #[cfg(feature = "unattended")]
    let watchdog = phase_a.as_ref().map(|a| {
        let path = workspace.join(&file);
        let found = a.pristine.clone();
        let shown = file.clone();
        let deadline = started + std::time::Duration::from_millis(deadline_ms.unwrap_or_default());
        let stalled = format!(
            "budget exhausted: the hard deadline passed; {shown} not restored: the run's write \
             lock was not released within the grace, and the run ledger's terminal record was \
             not written"
        );
        axon_cortex::watchdog::arm(
            deadline,
            move |ledger| {
                let wrote = ledger.journal().iter().any(|w| w.path == path);
                let report = if !wrote {
                    format!("budget exhausted: the hard deadline passed; {shown} was not written")
                } else {
                    match ledger.write(Site::Restore, &path, &found) {
                        Ok(()) => format!(
                            "budget exhausted: the hard deadline passed; {shown} restored as found"
                        ),
                        Err(e) => format!(
                            "budget exhausted: the hard deadline passed; {shown} not restored: {e}"
                        ),
                    }
                };
                // R6 §3: the terminal record of the E3 path, over the
                // journal this lock guards (restore included).
                axon_cortex::auth::record_terminal(
                    axon_cortex::auth::Ending {
                        exit_code: axon_cortex::watchdog::EXIT_DEADLINE,
                        outcome: "budget_exhausted".into(),
                        stopped_by: None,
                        accepted: None,
                        episode_digest: None,
                    },
                    ledger.journal(),
                );
                report
            },
            stalled,
        )
    });
    let mut runner = registered_runner(
        checker,
        &workspace,
        fabric.as_ref(),
        check_timeout,
        &fence.env,
    );
    // NH-R1 §5.4 (security review F5): before every check dispatch - the
    // fence-conflict and witness runs and every check of the walk - the task
    // file outside the target's body is the pristine file and the import
    // closure is the envelope's. A mismatch stops the run: the found bytes
    // are put back through the CAS helper if this run wrote the file, the
    // terminal record is written, exit 29.
    #[cfg(feature = "unattended")]
    if let Some(a) = &phase_a {
        let guard = axon_cortex::auth::DispatchGuard::new(a, &checker_exe, check_timeout)
            .unwrap_or_else(|why| unauthorized(&why));
        let path = workspace.join(&file);
        let found = a.pristine.clone();
        let shown = file.clone();
        runner.set_dispatch_guard(Box::new(move || {
            let Err(why) = guard.check() else {
                return;
            };
            let mut ledger = axon_cortex::cas::lock();
            let restore = if !ledger.journal().iter().any(|w| w.path == path) {
                format!("{shown} was not written")
            } else {
                match ledger.write(Site::Restore, &path, &found) {
                    Ok(()) => format!("{shown} restored as found"),
                    Err(e) => format!("{shown} not restored: {e}"),
                }
            };
            axon_cortex::auth::record_terminal(
                axon_cortex::auth::Ending {
                    exit_code: axon_cortex::auth::EXIT_UNAUTHORIZED,
                    outcome: "unauthorized".into(),
                    stopped_by: None,
                    accepted: None,
                    episode_digest: None,
                },
                ledger.journal(),
            );
            eprintln!("unauthorized: {why}; {restore}");
            std::process::exit(axon_cortex::auth::EXIT_UNAUTHORIZED)
        }));
    }
    // R1d: the pristine file under the fence. A test the fence itself makes
    // fail means the fence would refuse what the original code already does:
    // the run stops, never repairing under a fence weaker or stronger than
    // the one it reports.
    if !fence.env.is_empty() {
        match runner.fence_conflicts(&file) {
            Err(e) => {
                eprintln!("the checks could not be run: {e}");
                exit_run(22, "blocked");
            }
            Ok(conflicts) if !conflicts.is_empty() => {
                for (test, kind, msg) in &conflicts {
                    eprintln!(
                        "fence_conflict: test `{test}` needs `{kind}`, which the fence \
                         derived from {file} denies: {msg}"
                    );
                }
                exit_run(22, "blocked");
            }
            Ok(_) => {}
        }
    }
    runner.set_walk_budget(axon_cortex::runner::WalkBudget::new(
        max_proposals,
        deadline_ms.map(|ms| started + std::time::Duration::from_millis(ms)),
    ));
    #[cfg(feature = "unattended")]
    if let Some(a) = &phase_a {
        runner.set_envelope_id(a.verified.envelope.envelope_id.clone());
    }
    // (A grep for `fn NAME(` used to stand here as a cheaper first pass. It
    // was redundant with the check below and strictly worse: it accepted any
    // FUNCTION, so a `--check` naming an ordinary function passed it and was
    // then caught downstream anyway. Two mechanisms behind one question, and
    // the weaker one first — which also made the stronger one's own case
    // impossible to test, because both produced exit 2 for the same input.)

    // THE ADJUDICATOR MUST EXIST, MUST BE A TEST, AND MUST CURRENTLY FAIL.
    //
    // Exit 0 means "a hidden check accepted the result", which is worth
    // nothing if the check would have accepted the file BEFORE any repair —
    // measured on real code, 54 of 80 runs reported verified_done, most at
    // step 1, having changed nothing.
    //
    // An earlier version also grepped the source for `fn NAME(`. That accepts
    // any function, which is precisely the hole: a non-test name passed the
    // grep, matched no test, and the run proceeded. Running the check answers
    // all three questions at once.
    match runner.run_hidden_check(&file, &check) {
        Err(e) => {
            eprintln!("the adjudicating check could not be run: {e}");
            exit_run(22, "blocked");
        }
        // It ran and PASSED. It would accept this file unchanged, so it cannot
        // witness a repair of it.
        Ok(Some(true)) => {
            eprintln!(
                "`{check}` already passes on {file}, so it cannot witness a \
                 repair: it would accept this file unchanged. Name a check \
                 that currently FAILS, or there is nothing here to prove."
            );
            exit_run(26, "check_already_passes");
        }
        // NO TEST BY THAT NAME RAN. Distinct from "it failed", and treating
        // the two alike is what let a `--check` naming an ordinary function
        // through: the run proceeded and then graded itself against a set that
        // never contained the name.
        Ok(None) => usage(&format!(
            "no test named `{check}` ran in {file}. `--check` must name an \
             @[test] function: a name matching nothing can never accept a \
             repair, and a name that is merely a FUNCTION is not an \
             adjudicator at all."
        )),
        Ok(Some(false)) => {}
    }
    // NH-R1 §5.4: the witness run must not have changed what is graded.
    #[cfg(feature = "unattended")]
    if let Some(a) = &phase_a {
        if let Err(why) = axon_cortex::auth::still_pristine(a, &checker_exe, check_timeout) {
            unauthorized(&why);
        }
    }

    // The ordered list of functions this run may try.
    //
    // An explicit --symbol is an INSTRUCTION, not a hypothesis to second-guess:
    // the operator may know something the failing checks do not show. Absent
    // one, the candidates come from the spectrum ranking.
    //
    // Measured on the real corpus — one defect injected per function across
    // `examples/**.ax`, five defect classes — the top-ranked candidate is the
    // sole most-suspicious one far less often than the truth reaches the top
    // THREE. Stopping at the first therefore throws away cases the evidence
    // could already decide, so the run walks the list. The hidden check
    // adjudicates every attempt, so walking further trades budget for coverage
    // and never trades away correctness.
    //
    // The figures live in `benchmarks/` and are deliberately not repeated
    // here: two earlier versions of this comment outlived the measurement they
    // quoted, and one of them was still advertising a number the benchmark
    // README had explicitly withdrawn.
    // The visible evidence the early stop reads: which checks fail (the hidden
    // one excluded) and which functions every one of them reaches. Known only
    // when the targets are localized; `--symbol` is an instruction, not a
    // hypothesis, and has no such evidence.
    let mut visible_failing: Option<Vec<String>> = None;
    let mut reached_by_all: Option<Vec<String>> = None;
    // Set when the run stops before any model call because no single function
    // can account for the visible failures (`axon_cortex::earlystop`), and the
    // candidates that were left out because not every failing check reaches them.
    let mut structural_stop: Option<String> = None;
    let mut pruned: Vec<String> = Vec::new();
    let targets: Vec<String> = if !symbol.is_empty() {
        vec![symbol.clone()]
    } else {
        'localize: {
            let src = std::fs::read_to_string(workspace.join(&file)).unwrap_or_default();
            let (failing, passing) = match runner.check_outcomes(&file, &check) {
                Ok(v) => v,
                // An unrunnable checker is an environment failure with its own
                // code, never an empty spectrum: no failing check is what a
                // HEALTHY file looks like.
                Err(e) => {
                    eprintln!("the checks could not be run: {e}");
                    exit_run(22, "blocked");
                }
            };
            if failing.is_empty() {
                no_target(
                    "no check fails, so there is nothing to localize; pass --symbol \
                 to attempt a repair anyway",
                );
            }
            reached_by_all = Some(axon_cortex::locate::reached_by_all(
                &src, &failing, &passing,
            ));
            visible_failing = Some(failing.clone());
            let ranked = axon_cortex::locate::rank(&src, &failing, &passing);
            if ranked.is_empty() {
                no_target(&format!(
                    "check(s) {} fail but reach no function defined in {file}; the \
                 defect may be in a callee, a builtin, or the check itself",
                    failing.join(", ")
                ));
            }
            // A verified fix needs every failing check to pass, so the function
            // edited must be one they ALL reach. Candidates that are not never
            // get a model call, and when none is, the run ends here.
            let ranked = if early_stop.structural {
                let names: Vec<String> = ranked.iter().map(|(n, _)| n.clone()).collect();
                let common = reached_by_all.as_deref().unwrap_or_default();
                let keep = axon_cortex::earlystop::candidates_in_reach(&names, common);
                pruned = names.into_iter().filter(|n| !keep.contains(n)).collect();
                if keep.is_empty() {
                    let why = axon_cortex::earlystop::no_common_function_reason(&failing);
                    eprintln!("out of scope suspected: {why}");
                    structural_stop = Some(why);
                    break 'localize Vec::new();
                }
                if !pruned.is_empty() {
                    eprintln!(
                        "not tried, because not every failing check reaches them: {}",
                        pruned.join(", ")
                    );
                }
                ranked
                    .into_iter()
                    .filter(|(n, _)| keep.contains(n))
                    .collect()
            } else {
                ranked
            };
            // Show the working, WITH the scores. A target arrived at silently
            // cannot be told from a guess, and the spread between first and second
            // is what says whether the evidence decided anything at all.
            let shown: Vec<String> = ranked
                .iter()
                .take(candidates)
                .map(|(n, sc)| format!("{n} ({sc:.2})"))
                .collect();
            eprintln!(
                "from failing check(s) {}: trying {}",
                failing.join(", "),
                shown.join(" then ")
            );
            // THE RANKING STEP. It may only permute these names: the eligible set
            // is fixed above, by evidence, before any model is consulted. Every
            // failure keeps the spectrum order and says so on one line.
            let located = ranked.len();
            let eligible: Vec<String> = ranked
                .iter()
                .take(candidates)
                .map(|(n, _)| n.clone())
                .collect();
            let report = axon_cortex::rank::Ranker::from_env(ranker_spec.clone()).rank(
                &axon_cortex::rank::RankInput {
                    file: &file,
                    source: &src,
                    hidden_check: &check,
                    failing: &failing,
                    eligible: &eligible,
                },
            );
            if let Some(line) = report.fallback_line() {
                eprintln!("{line}");
            } else if report.reason.is_none() && report.used != "spectrum" {
                eprintln!(
                    "ranker {}: trying {} ({} ms, ${})",
                    report.used,
                    report.order.join(" then "),
                    report.latency_ms.unwrap_or(0),
                    report
                        .cost_usd
                        .map_or_else(|| "?".to_string(), |c| format!("{c:.6}"))
                );
            }
            // Advice for the operator's next choice of generator, from the
            // ranking alone. It changes nothing in this run.
            let advice = axon_cortex::rank::escalation(&report, located);
            eprintln!("{}", advice.line());
            escalation = Some(advice);
            let order = report.order.clone();
            ranker_report = Some(report);
            if label_log.is_some() {
                localization = Some(axon_cortex::label::Localization {
                    failing,
                    passing,
                    ranked,
                    candidates,
                    eligible,
                });
            }
            order
        }
    };

    // Each attempt starts from the state this run FOUND, not from whatever the
    // previous attempt left behind. Without the restore, a compiling-but-wrong
    // patch to candidate 1 is still in the file when candidate 2 is tried, so
    // the second attempt is graded against code the first one damaged — and a
    // success there would not mean what it says.
    let original = std::fs::read_to_string(workspace.join(&file))
        .unwrap_or_else(|e| usage(&format!("cannot read {}/{file}: {e}", workspace.display())));
    // NH-R1 §5.4: the walk's `original` is the phase-A bytes.
    #[cfg(feature = "unattended")]
    if let Some(a) = &phase_a {
        if original.as_bytes() != a.pristine.as_slice() {
            unauthorized(&format!("{file} changed after verification"));
        }
    }
    // R1a: each target's static grant, from the same pristine bytes, before
    // any candidate exists — recorded in the episode with the fence.
    let static_grants =
        derive_static_grants(&checker_exe, &workspace, &file, &targets, check_timeout);
    runner.episode.push(fence.event(&static_grants));

    // BREADTH-FIRST: every candidate gets ONE proposal before any gets a
    // second.
    //
    // The walk used to be depth-first — each candidate ran its whole budget
    // before the next was tried. Measured with a real model, the slow runs
    // were the ones whose truth ranked below the top: every wrong candidate
    // ahead of it spent several long proposals before giving up, and then the
    // true candidate succeeded on its FIRST. Breadth lets a first-proposal
    // success at rank k cost k proposals instead of k-1 whole episodes plus
    // one. (The figures are in the CHANGELOG entry, not here; see the note on
    // the candidate list above.)
    //
    // Pass 2 resumes, in rank order, every candidate pass 1 PAUSED, each with
    // the rest of its own step budget and the history its episode already
    // has (`CandidateProgress`). So no candidate is ever given more proposals
    // or steps than the depth-first walk gave it, and a candidate pass 1
    // stopped for a reason of its own — going in circles, no such symbol, no
    // generator — is not tried again. One target (an explicit --symbol, or a
    // ranking with one name) is never paused, so it runs exactly as before.
    let mut outcome = EpisodeOutcome::NeedsInput {
        steps: 0,
        what: "no candidate was attempted".to_string(),
    };
    if let Some(why) = &structural_stop {
        outcome = EpisodeOutcome::OutOfScopeSuspected {
            steps: 0,
            reason: why.clone(),
        };
    }
    // Candidates the early stop ended, and the last outcome that was NOT
    // that, so a run is reported as out of scope only when every candidate
    // it asked ended that way.
    let mut stopped = vec![false; targets.len()];
    let mut last_other: Option<EpisodeOutcome> = None;
    // R5 × the walk: the latest adjudicated-not-clean outcome and the bytes
    // it graded. The walk goes on looking for a clean repair (restoring the
    // found bytes for each next attempt); however it then ends short of one,
    // the run reports this adjudication and the file must hold these bytes.
    // An adjudicated result is never discarded by a later, worse attempt.
    let mut adjudicated: Option<(EpisodeOutcome, Result<Vec<u8>, String>)> = None;
    let mut progress: Vec<axon_cortex::runner::CandidateProgress> =
        targets.iter().map(|_| Default::default()).collect();
    // Every attempt, in the order it ran. A candidate resumed in pass 2
    // appears twice.
    let mut attempted: Vec<String> = Vec::new();
    let mut prev: Option<usize> = None;
    let mut context_reported = vec![false; targets.len()];
    'walk: for pass in 1..=2 {
        for (i, target) in targets.iter().enumerate() {
            if pass == 2 && (!progress[i].paused() || stopped[i]) {
                continue;
            }
            progress[i].proposal_limit = (pass == 1 && targets.len() > 1).then_some(1);
            progress[i].inert_limit = Some(early_stop.inert_limit);
            runner.set_static_grant(Some(static_grants[i].clone()));
            // R3: an exhausted walk budget starts no further episode — not
            // even its baseline checks, which could only lead to a generator
            // call that may not be made.
            if let Some(by) =
                runner.walk_exhausted(generator.as_deref().and_then(|g| g.uncancellable_for()))
            {
                outcome = EpisodeOutcome::WalkBudgetExhausted {
                    steps: prev.map_or(0, |p| progress[p].steps()),
                    by,
                };
                break 'walk;
            }
            if let Some(p) = prev {
                // A restore that fails ends the walk like any other block,
                // so the run still settles (and reports) what it reached.
                // FU-4: only bytes this run wrote are restored over.
                let ours = written_by_run(
                    &runner.episode,
                    &file,
                    adjudicated.as_ref().and_then(|(_, b)| b.as_deref().ok()),
                );
                if let Err(e) = restore_found(
                    Site::BetweenAttempts,
                    &workspace.join(&file),
                    original.as_bytes(),
                    &ours,
                ) {
                    eprintln!("cannot restore {file} between attempts: {e}");
                    outcome = EpisodeOutcome::Blocked {
                        steps: progress[p].steps(),
                        reason: format!("cannot restore {file} between attempts: {e}"),
                    };
                    break 'walk;
                }
                if pass == 1 {
                    eprintln!("`{}` did not repair it; trying `{target}`", targets[p]);
                } else {
                    eprintln!(
                        "`{}` did not repair it; resuming `{target}` with {} of its {budget} \
                         step(s) left",
                        targets[p],
                        budget - progress[i].steps()
                    );
                }
            }
            let snap = match runner.snapshot(&[file.as_str()]) {
                Ok(s) => s,
                Err(e) => usage(&format!("cannot read {}/{file}: {e}", workspace.display())),
            };
            // A fresh grant per attempt, pinned to the state that attempt
            // starts from. Reusing one across attempts would hand the second
            // attempt authority issued over a workspace the first one changed.
            let grant = EditGrant {
                grant_id: format!("cortex-repair-{}", attempted.len()),
                principal: principal.clone(),
                snapshot_id: snap.snapshot_id.clone(),
                write_prefixes: write_prefixes.clone(),
            };
            attempted.push(target.clone());
            prev = Some(i);
            outcome = runner.run_episode_resumable(
                &SymbolRef {
                    path: file.clone(),
                    symbol: target.clone(),
                },
                Some(&grant),
                &principal,
                &check,
                budget,
                generator.as_deref(),
                &mut progress[i],
            );
            // A generator shown less than the view is said so, once per
            // candidate, when it happens — never left for a reader to infer
            // from a worse result.
            if !context_reported[i] {
                if let Some(c) = progress[i].generator_context() {
                    context_reported[i] = true;
                    if let Some(reason) = c.fallback_reason() {
                        eprintln!(
                            "generator context for `{target}` unavailable: {reason}; \
                             using the body-only prompt"
                        );
                    }
                }
            }
            match &outcome {
                // The only success. Everything else is a reason to try the
                // next attempt, and running out of attempts reports the LAST
                // reason rather than inventing a summary of all of them.
                EpisodeOutcome::VerifiedDone { .. } => break 'walk,
                // Authority and environment failures are not about this
                // candidate. Another one would fail identically and burn the
                // budget proving it.
                EpisodeOutcome::Refused { .. } | EpisodeOutcome::Blocked { .. } => break 'walk,
                // R3: no generator may be asked anything again.
                EpisodeOutcome::WalkBudgetExhausted { .. } => break 'walk,
                EpisodeOutcome::OutOfScopeSuspected { reason, .. } => {
                    eprintln!("`{target}` is not asked again: {reason}");
                    stopped[i] = true;
                }
                EpisodeOutcome::AdjudicatedNotClean { .. } => {
                    let bytes = std::fs::read(workspace.join(&file)).map_err(|e| {
                        format!("the adjudicated state of {file} could not be read: {e}")
                    });
                    adjudicated = Some((outcome.clone(), bytes));
                    last_other = Some(outcome.clone());
                }
                _ => last_other = Some(outcome.clone()),
            }
        }
    }
    // Short of a verified repair, a walk that reached an adjudicated state
    // reports it, whatever ended the walk afterwards. What did end it is
    // reported beside it (`stopped_by`), so a walk budget, a step budget, a
    // candidate going in circles or the early stop stays visible.
    let mut stopped_by: Option<EpisodeOutcome> = None;
    let mut adjudicated_bytes: Option<Result<Vec<u8>, String>> = None;
    if !matches!(outcome, EpisodeOutcome::VerifiedDone { .. }) {
        if let Some((adj, bytes)) = adjudicated {
            let end = std::mem::replace(&mut outcome, adj);
            if !matches!(end, EpisodeOutcome::AdjudicatedNotClean { .. }) {
                stopped_by = Some(end);
            }
            adjudicated_bytes = Some(bytes);
        }
    }
    if matches!(outcome, EpisodeOutcome::OutOfScopeSuspected { .. }) && structural_stop.is_none() {
        let every_candidate_stopped = targets
            .iter()
            .enumerate()
            .all(|(i, _)| stopped[i] || !attempted.contains(&targets[i]));
        if !every_candidate_stopped {
            if let Some(o) = last_other.take() {
                outcome = o;
            }
        }
    }
    let (code, kind, detail, steps) = verdict(&outcome, &check);
    // Nothing worked: the file is left exactly as it was found. A run that
    // reports failure while having rewritten a function is reporting on a
    // workspace nobody asked for.
    // Exit 27 KEEPS its patch: the adjudicator accepted it and it broke
    // nothing, so discarding it would throw away work that succeeded on the
    // only question this run was asked.
    // FU-4: the bytes this run wrote, the only ones a restore may overwrite.
    let ours = written_by_run(
        &runner.episode,
        &file,
        adjudicated_bytes.as_ref().and_then(|b| b.as_deref().ok()),
    );
    if code != 0 && code != 27 {
        if let Err(e) = restore_found(
            Site::ExitRestore,
            &workspace.join(&file),
            original.as_bytes(),
            &ours,
        ) {
            eprintln!("cortex repair: {file} {e}");
        }
    }
    // An exit 27 reports the latest adjudication, which a later attempt may
    // have undone on its way: its graded bytes are put back. Failing that,
    // the run fails closed below (R5), never reporting a state it lost.
    let kept_adjudicated = match (code, adjudicated_bytes) {
        (27, Some(Ok(bytes))) => put_back_adjudicated(&workspace.join(&file), &file, &bytes),
        (27, Some(Err(why))) => Err(why),
        (27, None) => Err(format!("the adjudicated state of {file} was not kept")),
        _ => Ok(()),
    };
    let repaired = (code == 0).then(|| attempted.last().cloned().unwrap_or_default());

    // THE AUDIT, after the verdict, the exit code and the file are all
    // settled: it reads them and can change none of them. Only a verified fix
    // is audited; anything else has nothing to review.
    let audit = repaired.as_ref().map(|sym| {
        let failing: &[String] = prev
            .and_then(|i| progress[i].baseline_failing())
            .unwrap_or(&[]);
        let report = match std::fs::read_to_string(workspace.join(&file)) {
            // R3: a model audit is not started after the walk's deadline.
            // `--audit off` starts nothing and reports itself as before.
            Ok(_)
                if runner.walk_budget().deadline_passed()
                    && !matches!(audit_spec, axon_cortex::audit::AuditSpec::Off) =>
            {
                axon_cortex::audit::AuditReport {
                    requested: audit_spec.label(),
                    used: None,
                    verdict: axon_cortex::audit::Verdict::Unavailable,
                    p: None,
                    latency_ms: None,
                    cost_usd: None,
                    reason: Some(
                        "not started: the walk deadline (--deadline-ms) had passed".into(),
                    ),
                }
            }
            Ok(patched) => axon_cortex::audit::Auditor::from_env(audit_spec.clone()).audit(
                &axon_cortex::audit::AuditInput {
                    file: &file,
                    original: &original,
                    patched: &patched,
                    symbol: sym,
                    hidden_check: &check,
                    failing,
                },
            ),
            Err(e) => axon_cortex::audit::AuditReport {
                requested: audit_spec.label(),
                used: None,
                verdict: axon_cortex::audit::Verdict::Unavailable,
                p: None,
                latency_ms: None,
                cost_usd: None,
                reason: Some(format!("cannot read the patched {file}: {e}")),
            },
        };
        if let Some(line) = report.line() {
            eprintln!("{line}");
        }
        report
    });

    // R5: the artifact a kept patch left, named by the digest the DECIDING
    // Verified event graded (exit 0: the last `passed: true`; exit 27: the
    // adjudicated event) — not by a late re-read, which happens after the
    // audit call and whatever else ran since. The file on disk is read once
    // more and must still be those bytes; otherwise the run fails closed:
    // exit 22, `accepted: null`, the file restored as found if this run wrote
    // what is there (FU-4; like every run that keeps no patch), and the
    // reason on stderr. Only exits 0 and 27
    // keep a patch; every other run names none. An exit 27 whose adjudicated
    // state could not be put back fails closed the same way.
    #[cfg(feature = "unattended")]
    if let Some(w) = watchdog {
        w.disarm();
    }
    let settled = settle_artifact(
        &workspace.join(&file),
        &file,
        code,
        &runner.episode,
        kept_adjudicated,
        original.as_bytes(),
        &ours,
    );
    let (accepted, code, kind, detail, repaired) = match settled {
        Ok(accepted) => (accepted, code, kind, detail, repaired),
        Err(why) => {
            eprintln!("cortex repair: {why}; the repair is NOT accepted");
            (None, 22, "blocked", why, None)
        }
    };
    // An audit reviews an accepted fix; one that R5 refused is not reported
    // as audited (its stderr line, already printed, says what it saw). Nor
    // does a run R5 failed closed report what ended a walk whose
    // adjudication it kept: it kept none.
    let audit = audit.filter(|_| code == 0);
    let stopped_by = stopped_by.filter(|_| code == 27);

    // THE LABEL ROW, after the final verdict: the exit code R5 settled, the
    // file and the audit. It records the exit the run exits with, and
    // changes none of it: a failed append is one stderr line and the run
    // exits exactly as it would have.
    if let Some(path) = &label_log {
        let costs = targets
            .iter()
            .zip(&progress)
            .filter(|(t, _)| attempted.contains(t))
            .map(|(t, p)| axon_cortex::label::CandidateCost {
                symbol: t.clone(),
                proposals: p.proposals(),
                steps: p.steps(),
            })
            .collect();
        let row = axon_cortex::label::LabelRow {
            ts: axon_cortex::label::utc_timestamp(std::time::SystemTime::now()),
            cortex_sha256: axon_cortex::label::build_sha256(),
            file: &file,
            source: &original,
            include_source: label_source,
            check: &check,
            symbol: (!symbol.is_empty()).then_some(symbol.as_str()),
            generator: &generator_spec,
            budget,
            localization: localization.as_ref(),
            ranker: ranker_report.as_ref().map(|r| r.to_json()),
            attempted: &attempted,
            outcome: kind,
            exit_code: code,
            steps,
            truth: repaired.as_deref(),
            costs,
            audit: audit.as_ref().map(|a| a.to_json()),
        };
        if let Err(e) = axon_cortex::label::append(path, &row.to_json()) {
            eprintln!(
                "label log {}: cannot append ({e}); the verdict and exit code are unaffected",
                path.display()
            );
        }
    }

    if json {
        let mut record = serde_json::json!({
            "schema": "cortex-repair/1",
            "outcome": kind,
            "detail": detail,
            "steps": steps,
            "accepted": accepted,
            // R3: the walk's hard limits (`null` = unset), what was spent
            // of them, and which one stopped the walk (`null`: none did).
            "budget": {
                "max_proposals": max_proposals,
                "deadline_ms": deadline_ms,
                "proposals_used": runner.walk_budget().proposals_used(),
                "elapsed_ms": started.elapsed().as_millis() as u64,
                "exhausted_by": runner.walk_budget().exhausted_by().map(|b| b.as_str()),
            },
            // What ended a walk whose reported outcome is an earlier
            // adjudication (kept, exit 27): `{outcome, exit_code,
            // detail}` as that ending alone would have been reported.
            // `null` when the outcome above is what ended the run, and on
            // every exit but 27 (a run R5 failed closed kept nothing).
            "stopped_by": stopped_by.as_ref().map(|o| {
                let (code, kind, detail, _) = verdict(o, &check);
                serde_json::json!({ "outcome": kind, "exit_code": code, "detail": detail })
            }),
            // WHICH candidate worked, and every attempt before it, in the
            // order they ran. With a walked ranking that is no longer
            // implied by the command line. Under the breadth-first walk a
            // candidate resumed in pass 2 appears a second time, so this
            // is an attempt log, not a set of candidates.
            "symbol": repaired,
            "attempted": attempted,
            "exit_code": code,
            // R1: what candidates were confined to — the pristine file's
            // capabilities and effects, the runtime fence every check
            // carried, and each target's static grant.
            "grant": fence.to_json(&static_grants),
            // The episode, verbatim. Every check that ran, every patch
            // applied with its before/after digests, and which generator
            // proposed it. The verdict above is a summary OF this, not a
            // substitute for it.
            // THE EPISODE AS DATA, not as a Rust `Debug` string.
            //
            // It was emitted as `format!("{:?}", …)` embedded in a JSON
            // string, so the one artifact shipped to a consumer could not
            // be parsed by `parse_strict`, its digest could not be
            // recomputed, and `verified_ok()` could not be re-evaluated —
            // while `episode.rs` describes it as append-only and
            // replayable "so a replay can prove it re-ran the same episode
            // rather than a similar one". Nothing in the output supported
            // that claim.
            "episode": serde_json::to_value(&runner.episode)
                .unwrap_or(serde_json::Value::Null),
            // The digest travels WITH it, so a reader can recompute and
            // compare rather than trusting the transport. An error here is
            // reported rather than swallowed: a digest that could not be
            // computed is not a digest that matched.
            "episode_digest": match runner.episode.digest() {
                Ok(d) => serde_json::Value::String(d),
                Err(e) => serde_json::Value::String(format!("<undigestable: {e}>")),
            },
            // Present only under --fabric-journal: the acf-execution-receipt/1
            // of every check this run dispatched, in order.
            "receipts": fabric.as_ref().map(|f| f.receipts()),
            // The ranking step: what was asked for, what ordered the walk,
            // and why they differ when they do. `null` with --symbol,
            // where nothing was ranked.
            "ranker": ranker_report.as_ref().map(|r| r.to_json()),
            // Cheap-vs-strong advice derived from that ranking. `null`
            // where nothing was ranked.
            "escalation": escalation.as_ref().map(|e| e.to_json()),
            // The review-only tamper audit of a verified fix. `null`
            // when nothing was verified.
            "audit": audit.as_ref().map(|a| a.to_json()),
            // What each candidate's generator was shown: `view` (the file
            // without the hidden check, the visible failing checks and
            // their output) or `body_only`, with the reason. Only
            // candidates a generator was asked about appear.
            "generator_context": targets
                .iter()
                .zip(&progress)
                .filter_map(|(t, p)| {
                    p.generator_context().map(|c| {
                        serde_json::json!({
                            "symbol": t,
                            "used": if c.fallback_reason().is_some() {
                                "body_only"
                            } else {
                                "view"
                            },
                            "reason": c.fallback_reason(),
                        })
                    })
                })
                .collect::<Vec<_>>(),
            // The evidence the early stop reads, whether or not it fired:
            // the visible failing checks, the functions every one of them
            // reaches, and what the visible checks said about each
            // rejected proposal (`null` where no test run was made).
            // `null` evidence with `--symbol`, which localizes nothing.
            "early_stop": {
                "structural": early_stop.structural,
                "inert_limit": early_stop.inert_limit,
                // Candidates left out because not every failing check
                // reaches them, and the candidates the inert rule ended.
                "pruned": pruned,
                "stopped_candidates": targets
                    .iter()
                    .zip(&stopped)
                    .filter(|(_, s)| **s)
                    .map(|(t, _)| t)
                    .collect::<Vec<_>>(),
                "visible_failing": visible_failing,
                "reached_by_all": reached_by_all,
                "attempts": targets
                    .iter()
                    .zip(&progress)
                    .flat_map(|(t, p)| {
                        p.attempts().iter().map(move |a| {
                            serde_json::json!({
                                "candidate": t,
                                "proposal": a.proposal,
                                "rejection": a.rejection.slug(),
                                "visible_failing": a.visible_failing,
                            })
                        })
                    })
                    .collect::<Vec<_>>(),
            },
        });
        // FI-90: what the generator's model calls cost, one entry per
        // request (`axon_cortex::usage`). `ai:` only: `literal:` and `cmd:`
        // make no request this process sees, and their record is unchanged.
        if let Some(calls) = generator.as_deref().and_then(|g| g.model_usage()) {
            record["model_usage"] = axon_cortex::usage::model_usage_json(&calls);
        }
        // NH-R1 §5.6: unattended runs only.
        if let Some(a) = &authorization {
            record["authorization"] = a.clone();
        }
        println!("{record}");
    } else {
        match &repaired {
            Some(sym) => println!("{kind} after {steps} step(s) — repaired `{sym}`"),
            None => println!("{kind} after {steps} step(s)"),
        }
        // WHAT THE WHOLE RUN DID, not only its last episode.
        //
        // The walk tries several candidates and the verdict above describes
        // the FINAL one — so a defect that no single-symbol patch can repair
        // came back as "going in circles", a statement about one episode's
        // stuck-detection rather than about the run. Measured on 16 defects
        // deliberately placed outside what one `PatchSymbolBody` can express,
        // that was the only thing an operator was told.
        //
        // Restricted to the outcomes where episodes actually RAN and failed:
        // saying "tried N candidates" after an authority refusal or a missing
        // target would describe attempts that never happened, which is the
        // same overstatement pointing the other way. Exit 27 is excluded too —
        // there a candidate DID satisfy the check, and its own detail says
        // what remained.
        //
        // CANDIDATES, not attempts: the breadth-first walk resumes a candidate
        // in its second pass, so `attempted` can name one twice. The attempt
        // count is added only when it differs, so a run that never resumed
        // reads exactly as it always did.
        if matches!(code, 20 | 21) && !attempted.is_empty() {
            let mut distinct: Vec<&str> = Vec::new();
            for a in &attempted {
                if !distinct.contains(&a.as_str()) {
                    distinct.push(a);
                }
            }
            let attempts = if attempted.len() > distinct.len() {
                format!(" in {} attempt(s)", attempted.len())
            } else {
                String::new()
            };
            println!(
                "  tried {} candidate(s) ({}){attempts}; none satisfied `{check}`, so no \
                 single-symbol repair among them was enough",
                distinct.len(),
                distinct.join(", ")
            );
        }
        if !detail.is_empty() {
            println!("  {detail}");
        }
        if let Some(o) = &stopped_by {
            let (code, kind, detail, _) = verdict(o, &check);
            let detail = if detail.is_empty() {
                String::new()
            } else {
                format!(": {detail}")
            };
            println!(
                "  the walk then ended {kind} ({code}){detail}; the adjudicated state is kept"
            );
        }
    }
    #[cfg(feature = "unattended")]
    axon_cortex::auth::record_terminal(
        axon_cortex::auth::Ending {
            exit_code: std::convert::identity(code),
            outcome: kind.to_string(),
            stopped_by: stopped_by
                .as_ref()
                .map(|o| verdict(o, &check).1.to_string()),
            accepted: accepted.as_ref().and_then(|a| {
                Some((
                    a["path"].as_str()?.to_string(),
                    a["sha256"].as_str()?.to_string(),
                ))
            }),
            episode_digest: runner.episode.digest().ok(),
        },
        &axon_cortex::cas::journal(),
    );
    std::process::exit(code);
}

/// `(exit code, outcome kind, detail, steps)` of an episode outcome — the
/// run's verdict, and (as `stopped_by`) what ended a walk whose reported
/// verdict is an earlier adjudication.
fn verdict(outcome: &EpisodeOutcome, check: &str) -> (i32, &'static str, String, usize) {
    match outcome {
        EpisodeOutcome::VerifiedDone { steps } => (0, "verified_done", String::new(), *steps),
        EpisodeOutcome::BudgetExhausted { steps } => {
            (20, "budget_exhausted", String::new(), *steps)
        }
        // R3: the same exit and kind as step exhaustion; `detail` names the
        // walk limit, where step exhaustion leaves it empty.
        EpisodeOutcome::WalkBudgetExhausted { steps, by } => {
            (20, "budget_exhausted", by.as_str().to_string(), *steps)
        }
        EpisodeOutcome::NoProgress { steps, action } => (21, "no_progress", action.clone(), *steps),
        EpisodeOutcome::Blocked { steps, reason } => (22, "blocked", reason.clone(), *steps),
        EpisodeOutcome::Refused { steps, reason } => (23, "refused", reason.clone(), *steps),
        EpisodeOutcome::NeedsInput { steps, what } => (24, "needs_input", what.clone(), *steps),
        EpisodeOutcome::AdjudicatedNotClean {
            steps,
            still_failing,
        } => (
            27,
            "adjudicated_not_clean",
            format!(
                "`{check}` passed and nothing regressed, but {} check(s) that were already \
                 failing still fail: {}",
                still_failing.len(),
                still_failing.join(", ")
            ),
            *steps,
        ),
        EpisodeOutcome::NoSuchSymbol {
            steps,
            symbol,
            path,
        } => (
            25,
            "no_such_symbol",
            format!("`{symbol}` is not defined in {path}"),
            *steps,
        ),
        EpisodeOutcome::OutOfScopeSuspected { steps, reason } => {
            (28, "out_of_scope_suspected", reason.clone(), *steps)
        }
    }
}

/// R5: the `accepted` object of a run that exited `code`, or why the kept
/// patch cannot be reported as accepted. `Ok(None)`: the run keeps no patch
/// (any exit but 0 and 27). Otherwise the digest is the deciding Verified
/// event's `graded_sha256`, and `on_disk` — the file read now — must hash to
/// it.
fn accepted_artifact(
    file: &str,
    code: i32,
    episode: &axon_cortex::episode::Episode,
    on_disk: std::io::Result<Vec<u8>>,
) -> Result<Option<serde_json::Value>, String> {
    if code != 0 && code != 27 {
        return Ok(None);
    }
    let Some(graded) = episode.deciding_graded_sha256(code) else {
        return Err(format!(
            "the deciding verdict on {file} carries no graded digest"
        ));
    };
    let bytes = on_disk.map_err(|e| format!("the accepted {file} could not be read back: {e}"))?;
    let now = axon_cortex::label::sha256_hex(&bytes);
    if now != graded {
        return Err(format!(
            "{file} on disk (sha256 {now}) is not the bytes the hidden check graded \
             (sha256 {graded}): it changed after acceptance"
        ));
    }
    Ok(Some(serde_json::json!({ "path": file, "sha256": graded })))
}

/// R5's final settle of a run that exited `code`: `kept` (whether an exit
/// 27's adjudicated state was put back) and then `accepted_artifact` over
/// the file at `path` as it is now. When either refuses, the run keeps no
/// patch, so the file is restored to `original`, the bytes the run found —
/// like every run that keeps none — through [`restore_found`]: only over
/// bytes this run wrote (`ours`). The reason is returned, with what the
/// restore did.
fn settle_artifact(
    path: &std::path::Path,
    file: &str,
    code: i32,
    episode: &axon_cortex::episode::Episode,
    kept: Result<(), String>,
    original: &[u8],
    ours: &[String],
) -> Result<Option<serde_json::Value>, String> {
    let settled = kept.and_then(|()| accepted_artifact(file, code, episode, std::fs::read(path)));
    settled.map_err(
        |why| match restore_found(Site::Settle, path, original, ours) {
            Ok(true) => format!("{why}; {file} restored as found"),
            Ok(false) => why,
            Err(e) => format!("{why}; {file} {e}"),
        },
    )
}

/// FU-4 (O-S1-13): the digests ([`axon_cortex::content_digest`], `axc1:`)
/// of the bytes this run wrote to `file`: every `PatchApplied.after_digest`
/// on it, plus the adjudicated bytes it puts back. No new tracking.
fn written_by_run(
    episode: &axon_cortex::episode::Episode,
    file: &str,
    adjudicated: Option<&[u8]>,
) -> Vec<String> {
    use axon_cortex::episode::EpisodeEvent;
    let mut ours: Vec<String> = episode
        .events
        .iter()
        .filter_map(|e| match e {
            EpisodeEvent::PatchApplied {
                path, after_digest, ..
            } if path == file => Some(after_digest.clone()),
            _ => None,
        })
        .collect();
    ours.extend(adjudicated.map(axon_cortex::content_digest));
    ours
}

/// FU-4 (O-S1-13): put the found bytes (`original`) back at `path` — over
/// bytes THIS run wrote (`ours`), and only those. Every restore in
/// `cortex repair` goes through here:
///
/// | file at restore | action |
/// |---|---|
/// | (a) read, digest in `ours` | restored: `Ok(true)` |
/// | (b) read, already `original` | nothing to do: `Ok(false)` |
/// | (c) read, digest not in `ours` | left in place: "changed by another writer; not restored" |
/// | (d) unreadable | not written (its bytes cannot be shown ours): "could not be read; not restored" |
/// | (e) the write fails | the io error |
///
/// Writing `original` back unconditionally overwrote another actor's edit
/// made after acceptance, and a failed write was dropped.
///
/// NH-R1 E5: the write goes through [`axon_cortex::cas`], so a writer that
/// gets in after the read above is not overwritten either (`site` names the
/// call site in the journal).
fn restore_found(
    site: Site,
    path: &std::path::Path,
    original: &[u8],
    ours: &[String],
) -> Result<bool, String> {
    restore_read(site, path, std::fs::read(path), original, ours)
}

/// [`restore_found`] over the file's bytes as read (`now`).
fn restore_read(
    site: Site,
    path: &std::path::Path,
    now: std::io::Result<Vec<u8>>,
    original: &[u8],
    ours: &[String],
) -> Result<bool, String> {
    let now = now.map_err(|e| format!("could not be read; not restored ({e})"))?;
    if now == original {
        return Ok(false);
    }
    if !ours.contains(&axon_cortex::content_digest(&now)) {
        return Err("changed by another writer; not restored".into());
    }
    let mut ledger = axon_cortex::cas::lock();
    ledger.observe(path, &now);
    ledger
        .write(site, path, original)
        .map(|()| true)
        .map_err(|e| format!("could not be put back as found: {e}"))
}

/// An exit 27's adjudicated bytes put back at `path` (NH-R1 E5: only over
/// the bytes this run last wrote or read there).
fn put_back_adjudicated(path: &std::path::Path, file: &str, bytes: &[u8]) -> Result<(), String> {
    axon_cortex::cas::write(Site::ExitPutBack, path, bytes)
        .map_err(|e| format!("the adjudicated state of {file} could not be put back at exit: {e}"))
}

/// `cortex locate --file F --check C [--json]`
fn locate_only(mut args: impl Iterator<Item = String>) {
    let mut workspace = std::path::PathBuf::from(".");
    let (mut file, mut check) = (String::new(), String::new());
    let mut axon_bin = std::path::PathBuf::from("axon");
    let mut check_registry: Option<std::path::PathBuf> = None;
    let mut fabric_args = FabricArgs::default();
    let mut json = false;
    let mut check_timeout_ms: u64 = DEFAULT_CHECK_TIMEOUT_MS;
    while let Some(a) = args.next() {
        let mut val = |flag: &str| -> String {
            args.next()
                .unwrap_or_else(|| usage(&format!("{flag} needs a value")))
        };
        match a.as_str() {
            "--workspace" => workspace = std::path::PathBuf::from(val("--workspace")),
            "--file" => file = val("--file"),
            "--check" => check = val("--check"),
            "--axon" => axon_bin = std::path::PathBuf::from(val("--axon")),
            "--check-registry" => {
                check_registry = Some(std::path::PathBuf::from(val("--check-registry")))
            }
            f if f.starts_with("--fabric-") => {
                if !fabric_args.take(f, &mut val) {
                    usage(&format!("unknown argument `{f}`"))
                }
            }
            "--json" => json = true,
            "--check-timeout-ms" => {
                let raw = val("--check-timeout-ms");
                check_timeout_ms = raw.parse().unwrap_or_else(|_| {
                    usage(&format!("--check-timeout-ms must be a number, got `{raw}`"))
                });
                if check_timeout_ms == 0 {
                    usage("--check-timeout-ms must be at least 1");
                }
            }
            other => usage(&format!("unknown argument `{other}`")),
        }
    }
    if file.is_empty() {
        usage("--file is required");
    }
    // Required, not optional. Omitted, `check_outcomes` excludes nothing and
    // the ADJUDICATING test becomes evidence for choosing what to repair —
    // which makes the target a function of the answer, the one thing this
    // module exists to prevent. The JSON gave no sign the spectrum was
    // contaminated.
    if check.is_empty() {
        usage(
            "--check is required: without it the adjudicating test is counted \
             as evidence, and the target becomes a function of the answer",
        );
    }
    let (workspace, axon_bin) = resolve_paths(workspace, axon_bin);
    let fabric = fabric_executor(&fabric_args, check_registry.as_deref());
    // No fence: `locate` runs the file's own tests on its own bytes and
    // writes nothing — there is no candidate whose authority could exceed
    // the original's.
    let runner = registered_runner(
        resolve_checker(&axon_bin, check_registry.as_deref(), None),
        &workspace,
        fabric.as_ref(),
        std::time::Duration::from_millis(check_timeout_ms),
        &std::collections::BTreeMap::new(),
    );
    let src = std::fs::read_to_string(workspace.join(&file))
        .unwrap_or_else(|e| usage(&format!("cannot read {file}: {e}")));
    // An unrunnable checker is reported as such, never as an empty spectrum:
    // no failing check is what a HEALTHY file looks like.
    let (failing, passing) = match runner.check_outcomes(&file, &check) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("the checks could not be run: {e}");
            std::process::exit(22);
        }
    };
    let ranked = axon_cortex::locate::rank(&src, &failing, &passing);
    let reached_by_all = axon_cortex::locate::reached_by_all(&src, &failing, &passing);
    if json {
        println!(
            "{}",
            serde_json::json!({
                "schema": "cortex-locate/1",
                "receipts": fabric.as_ref().map(|f| f.receipts()),
                "failing": failing,
                "passing": passing,
                "reached_by_all": reached_by_all,
                // Every candidate WITH its score, not just the winner. The
                // spread between first and second is what says whether the
                // evidence actually decided anything.
                "ranked": ranked.iter()
                    .map(|(n, s)| serde_json::json!({"symbol": n, "score": s}))
                    .collect::<Vec<_>>(),
            })
        );
    } else if ranked.is_empty() {
        println!("no candidate: {} failing check(s)", failing.len());
    } else {
        for (n, sc) in &ranked {
            println!("{sc:.4}  {n}");
        }
    }
}

/// `cortex grant --workspace W --file F [--symbol S] [--axon PATH]
/// [--check-registry FILE] --json` (R1e): the grant a repair of F would run
/// under — the file's runtime fence and the named target's static grant —
/// derived exactly as `cortex repair` derives it, with nothing of the
/// workspace run.
///
/// `cortex grant --envelope-preview --workspace W --file F --symbol S
/// --check C --write-prefix P… [--read-prefix R…] [--fs-write-scope X…]
/// [--net-host H…] --axon A --generator ai:M` (NH-R1 §5.1): the values an
/// `axon-approval/5` repair envelope pins, from the functions the
/// unattended runner verifies them with (`axon_cortex::envelope_preview`).
fn grant_only(args: impl Iterator<Item = String>) {
    let argv: Vec<String> = args.collect();
    // NH-R1 A3: a build without feature `unattended` refuses
    // `--envelope-preview` (exit 29) before any argument is parsed, so a
    // usage error (exit 2) never answers it (implementation audit).
    #[cfg(not(feature = "unattended"))]
    if argv.iter().any(|a| a == "--envelope-preview") {
        unauthorized("this cortex was built without unattended support (feature `unattended`)");
    }
    let mut args = argv.into_iter();
    let mut workspace = std::path::PathBuf::from(".");
    let (mut file, mut symbol) = (String::new(), String::new());
    let mut axon_bin = std::path::PathBuf::from("axon");
    let mut check_registry: Option<std::path::PathBuf> = None;
    // NH-R1 §5.1: the preview's inputs, refused without `--envelope-preview`.
    let mut preview = false;
    let mut preview_only: Vec<&'static str> = Vec::new();
    let mut check = String::new();
    let mut generator = String::new();
    let mut write_prefixes: Vec<String> = Vec::new();
    let (mut fs_read, mut fs_write, mut net) = (Vec::new(), Vec::new(), Vec::new());
    while let Some(a) = args.next() {
        let mut val = |flag: &str| -> String {
            args.next()
                .unwrap_or_else(|| usage(&format!("{flag} needs a value")))
        };
        match a.as_str() {
            "--workspace" => workspace = std::path::PathBuf::from(val("--workspace")),
            "--file" => file = val("--file"),
            "--symbol" => symbol = val("--symbol"),
            "--axon" => axon_bin = std::path::PathBuf::from(val("--axon")),
            "--check-registry" => {
                check_registry = Some(std::path::PathBuf::from(val("--check-registry")))
            }
            // The only output form; accepted so the spelling matches repair's.
            "--json" => {}
            "--envelope-preview" => preview = true,
            "--check" => {
                check = val("--check");
                preview_only.push("--check");
            }
            "--generator" => {
                generator = val("--generator");
                preview_only.push("--generator");
            }
            "--write-prefix" => {
                write_prefixes.push(val("--write-prefix"));
                preview_only.push("--write-prefix");
            }
            "--read-prefix" => {
                fs_read.push(val("--read-prefix"));
                preview_only.push("--read-prefix");
            }
            "--fs-write-scope" => {
                fs_write.push(val("--fs-write-scope"));
                preview_only.push("--fs-write-scope");
            }
            "--net-host" => {
                net.push(val("--net-host"));
                preview_only.push("--net-host");
            }
            other => usage(&format!("unknown argument `{other}`")),
        }
    }
    if file.is_empty() {
        usage("--file is required");
    }
    if !preview {
        if let Some(flag) = preview_only.first() {
            usage(&format!("{flag} is only accepted with --envelope-preview"));
        }
    }
    let (workspace, axon_bin) = resolve_paths(workspace, axon_bin);
    if preview {
        // E7: an unattended run checks on the local interpreter only, so
        // the preview pins that executor and nothing else.
        if check_registry.is_some() {
            usage("--check-registry is not accepted with --envelope-preview (E7)");
        }
        // A build without feature `unattended` refused the preview before
        // parsing (above); `preview` is never set here.
        #[cfg(not(feature = "unattended"))]
        let _ = (check, generator, write_prefixes, fs_read, fs_write, net);
        #[cfg(feature = "unattended")]
        {
            let req = axon_cortex::envelope_preview::Request {
                workspace,
                file,
                symbol,
                check,
                write_prefixes,
                pins: axon_cortex::fence::ScopePins {
                    fs_read,
                    fs_write,
                    net,
                },
                generator,
            };
            let wall = std::time::Duration::from_millis(DEFAULT_CHECK_TIMEOUT_MS);
            match axon_cortex::envelope_preview::envelope_preview(&axon_bin, &req, wall) {
                Ok(v) => println!("{v}"),
                Err(why) => {
                    eprintln!("grant --envelope-preview: {why}");
                    std::process::exit(2);
                }
            }
            return;
        }
    }
    let wall = std::time::Duration::from_millis(DEFAULT_CHECK_TIMEOUT_MS);
    let (exe, _) = resolve_checker(&axon_bin, check_registry.as_deref(), None);
    let fence = derive_fence(&exe, &workspace, &file, wall);
    let targets: Vec<String> = if symbol.is_empty() {
        Vec::new()
    } else {
        vec![symbol.clone()]
    };
    let grants = derive_static_grants(&exe, &workspace, &file, &targets, wall);
    println!(
        "{}",
        serde_json::json!({
            "schema": "cortex-grant/1",
            "file": file,
            "symbol": (!symbol.is_empty()).then_some(symbol),
            "grant": fence.to_json(&grants),
        })
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use axon_cortex::episode::{Episode, EpisodeEvent};

    fn graded(bytes: &[u8]) -> Episode {
        let mut ep = Episode::new("e");
        ep.push(EpisodeEvent::Verified {
            passed: true,
            detail: String::new(),
            graded_sha256: Some(axon_cortex::label::sha256_hex(bytes)),
        });
        ep
    }

    /// R5: the file on disk at the final check must be the bytes the
    /// deciding verdict graded. A file changed after acceptance (here: read
    /// back as other bytes) is refused with the reason, never reported as
    /// accepted; the graded bytes themselves are accepted under their digest.
    #[test]
    fn a_file_changed_after_acceptance_is_not_reported_as_accepted() {
        let ep = graded(b"fn double(n: i64) -> i64 {\n    n * 2\n}\n");
        let changed = accepted_artifact("f.ax", 0, &ep, Ok(b"fn double() {}\n".to_vec()));
        let why = match changed {
            Err(why) => why,
            Ok(a) => {
                panic!("ATTACK: a file changed after acceptance was reported as accepted: {a:?}")
            }
        };
        assert!(why.contains("changed after acceptance"), "{why}");
        let same = accepted_artifact(
            "f.ax",
            0,
            &ep,
            Ok(b"fn double(n: i64) -> i64 {\n    n * 2\n}\n".to_vec()),
        );
        let sha = axon_cortex::label::sha256_hex(b"fn double(n: i64) -> i64 {\n    n * 2\n}\n");
        assert_eq!(
            same,
            Ok(Some(serde_json::json!({ "path": "f.ax", "sha256": sha })))
        );
        assert_eq!(accepted_artifact("f.ax", 21, &ep, Ok(Vec::new())), Ok(None));
    }

    const FOUND: &[u8] = b"fn double(n: i64) -> i64 {\n    n\n}\n";
    const ACCEPTED: &[u8] = b"fn double(n: i64) -> i64 {\n    n * 2\n}\n";
    const EXTERNAL: &[u8] = b"fn double() {}\n";

    /// The episode of a run that wrote `ACCEPTED` to f.ax and had it graded.
    fn wrote_accepted() -> (Episode, Vec<String>) {
        let mut ep = graded(ACCEPTED);
        ep.push(EpisodeEvent::PatchApplied {
            path: "f.ax".into(),
            before_digest: axon_cortex::content_digest(FOUND),
            after_digest: axon_cortex::content_digest(ACCEPTED),
        });
        let ours = written_by_run(&ep, "f.ax", None);
        (ep, ours)
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("cortex-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("f.ax")
    }

    /// R5 settle × FU-4: a run R5 refuses keeps no patch, so bytes THIS run
    /// wrote are put back to the bytes it found (case 2: its accepted bytes,
    /// with an exit 27's adjudicated state not kept). Bytes another writer
    /// left after acceptance (case 1) are not this run's: they SURVIVE, and
    /// the reason says so. An accepted file is left as it is.
    #[test]
    fn a_refused_settle_restores_the_file_as_found() {
        let path = scratch("settle");
        let (ep, ours) = wrote_accepted();
        std::fs::write(&path, EXTERNAL).unwrap();
        let settled = settle_artifact(&path, "f.ax", 0, &ep, Ok(()), FOUND, &ours);
        assert!(settled.is_err(), "{settled:?}");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            EXTERNAL,
            "ATTACK: a restore overwrote bytes another writer left"
        );
        std::fs::write(&path, ACCEPTED).unwrap();
        let kept = Err("the adjudicated state of f.ax was not kept".to_string());
        let settled = settle_artifact(&path, "f.ax", 0, &ep, kept, FOUND, &ours);
        assert!(settled.is_err(), "{settled:?}");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            FOUND,
            "ATTACK: a run R5 refused left the unaccepted file in place"
        );
        std::fs::write(&path, ACCEPTED).unwrap();
        assert!(matches!(
            settle_artifact(&path, "f.ax", 0, &ep, Ok(()), FOUND, &ours),
            Ok(Some(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), ACCEPTED);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// ATTACK: E5 exit-27 put-back - adjudicated bytes are never put back over a foreign edit.
    #[test]
    fn the_exit_27_put_back_never_overwrites_a_foreign_edit() {
        let path = scratch("putback");
        std::fs::write(&path, FOUND).unwrap();
        axon_cortex::cas::observe(&path, FOUND);
        axon_cortex::cas::write(axon_cortex::cas::Site::Apply, &path, ACCEPTED).unwrap();
        std::fs::write(&path, EXTERNAL).unwrap();
        let got = put_back_adjudicated(&path, "f.ax", ACCEPTED);
        assert_eq!(std::fs::read(&path).unwrap(), EXTERNAL);
        assert!(got.is_err(), "{got:?}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// FU-4 (c): bytes changed after acceptance by another writer are left in
    /// place, and the reason says the file was not restored.
    #[test]
    fn fu4_bytes_another_writer_left_are_not_restored_over() {
        let path = scratch("fu4-c");
        let (ep, ours) = wrote_accepted();
        std::fs::write(&path, EXTERNAL).unwrap();
        let why = settle_artifact(&path, "f.ax", 0, &ep, Ok(()), FOUND, &ours).unwrap_err();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            EXTERNAL,
            "ATTACK: a restore overwrote bytes another writer left: {why}"
        );
        assert!(
            why.contains("changed by another writer; not restored"),
            "{why}"
        );
        // (b): bytes that already are the found ones are left alone, with
        // nothing added to the reason.
        assert_eq!(
            restore_found(Site::Settle, &path, EXTERNAL, &ours),
            Ok(false)
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// FU-4 (d): a file whose read fails is not written: its bytes cannot be
    /// shown to be this run's. The read error is handed in (permissions do
    /// not stop a root test run from reading), over a file that IS writable,
    /// so an unconditional restore would be seen.
    #[test]
    fn fu4_an_unreadable_file_is_not_restored_over() {
        let path = scratch("fu4-d");
        let (_, ours) = wrote_accepted();
        std::fs::write(&path, ACCEPTED).unwrap();
        let unreadable = Err(std::io::Error::other("injected read failure"));
        let got = restore_read(Site::Settle, &path, unreadable, FOUND, &ours);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            ACCEPTED,
            "ATTACK: a file that could not be read was restored over: {got:?}"
        );
        assert!(
            matches!(&got, Err(why) if why.contains("could not be read; not restored")
                && why.contains("injected")),
            "{got:?}"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// FU-4 (e): a restore that cannot be done says so, naming the reason,
    /// instead of dropping it. The target is a directory (unwritable even as
    /// root); the bytes read are this run's, so the restore is attempted, and
    /// the CAS helper refuses a target that is not a regular file before it
    /// writes anything (security review F8).
    #[test]
    fn fu4_a_failed_restore_write_is_reported() {
        let path = scratch("fu4-e");
        std::fs::create_dir(&path).unwrap();
        let (_, ours) = wrote_accepted();
        let got = restore_read(Site::Settle, &path, Ok(ACCEPTED.to_vec()), FOUND, &ours);
        assert!(
            matches!(&got, Err(why) if why.contains("could not be put back as found")
                && why.contains("is not a regular file")),
            "ATTACK: a failed restore was not reported: {got:?}"
        );
        assert!(path.is_dir(), "the directory was replaced");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// NH-R1 E6: the check child's env is exactly the fence env; one extra
    /// variable (a cache root) or an inherited env refuses.
    #[test]
    fn e6_the_check_env_is_exactly_the_fence_env() {
        let fence: std::collections::BTreeMap<String, String> = [
            ("AXON_ALLOWED_EFFECTS", "IO,Pure"),
            ("AXON_ALLOWED_FS_READ", ""),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let base = || LocalInterpreterExecutor::pin_on_first_use("axon".into());
        let exact = fence
            .iter()
            .fold(base().with_clean_env(), |x, (k, v)| x.with_env(k, v));
        assert_eq!(env_is_the_fence(&exact, &fence), Ok(()));
        let home = fence
            .iter()
            .fold(base().with_clean_env(), |x, (k, v)| x.with_env(k, v))
            .with_env("HOME", "/tmp/cache-root");
        assert!(
            env_is_the_fence(&home, &fence).is_err(),
            "ATTACK: E6 a check child with a HOME beside the fence env was admitted"
        );
        let inherits = fence.iter().fold(base(), |x, (k, v)| x.with_env(k, v));
        assert!(
            env_is_the_fence(&inherits, &fence).is_err(),
            "ATTACK: E6 a check child that inherits the launcher env was admitted"
        );
    }
}
